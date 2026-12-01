#!/usr/bin/env python3
"""End-to-end evaluation of guide.py (JEPA+Qwen, 30 s visual memory) on EPIC-KITCHENS-100.

    python eval_epic.py videos/P01_12.MP4 videos/P06_13.MP4 videos/P22_04.MP4
    python eval_epic.py videos/*.MP4 --minutes 3 --guide-args "--memory-seconds 60"

guide.py runs unchanged as a subprocess. This script plays the phone: it streams each EPIC video
in real time on /stream and, at scheduled moments, puts a spoken question on /transcript (cleared
when read, like the app). Answers are read from guide.py's "GUIDE: ..." lines.

Questions come from the EPIC narrations: for an event such as "put cup into cupboard" at time t,
"Where is the cup?" is asked at t + 10 s (inside the 30 s memory) and/or t + 45 s (outside it),
only if the object was not taken or moved again in between.

Scores (keyword based; every answer is in qa.csv for a manual check)
  place correct   the answer names the narrated place (cupboard, drawer, sink…), for narrations
                  that have one
  answered        the answer gives a location instead of "I cannot locate it"
  refused         the answer says it cannot locate the object
  latency         question posted -> GUIDE line (includes waiting for a running NOW/NEXT summary)
All split by delay (inside vs outside the memory window).

Annotations are downloaded from GitHub into --annotations if missing. guide.py opens an OpenCV
window: without a display this script sets QT_QPA_PLATFORM=offscreen (or use xvfb-run).
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import random
import re
import shlex
import statistics
import subprocess
import sys
import threading
import time
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ANN_URL = "https://raw.githubusercontent.com/epic-kitchens/epic-kitchens-100-annotations/master/"
ANN_FILES = ("EPIC_100_train.csv", "EPIC_100_validation.csv")
PUT, TAKE = "1", "0"

PLACE_RE = re.compile(r"\b(?:back\s+)?(?:into|onto|in to|on to|inside|in|on|under|to|in the|on top of|next to|"
                      r"beside|behind|over)\s+(?:the\s+|a\s+)?([a-z][a-z ]*)$")
PLACE_SYNONYMS = [
    {"cupboard", "cabinet", "cupboards", "cabinets"}, {"counter", "countertop", "worktop", "surface", "side"},
    {"fridge", "refrigerator"}, {"hob", "stove", "cooker", "burner"}, {"tap", "faucet"},
    {"bin", "trash", "garbage", "rubbish"}, {"sink", "basin"}, {"drawer", "drawers"},
    {"table", "tablecloth"}, {"shelf", "rack"}, {"pan", "pot", "saucepan", "frying"},
    {"board", "chopping", "cutting"}, {"plate", "dish"}, {"bowl"}, {"oven"}, {"microwave"},
    {"dishwasher"}, {"kettle"}, {"bag"}, {"box"}, {"container", "tub"}, {"mat"}, {"tray"},
]
REFUSAL = re.compile(r"(cannot|can't|can not|couldn't|could not|unable to|not able to) "
                     r"(locate|find|see|determine|identify|tell)|not (visible|shown|present|in (the|any) "
                     r"(images?|view|frames?))|(don't|do not) see|no .{0,20}(is )?visible", re.I)


def ts(value: str) -> float:
    h, m, s = value.split(":")
    return int(h) * 3600 + int(m) * 60 + float(s)


def noun_text(noun: str) -> str:
    parts = noun.split(":")
    return " ".join(reversed(parts)) if len(parts) > 1 else noun


def place_of(narration: str, noun: str) -> str | None:
    m = PLACE_RE.search(narration.lower())
    if not m:
        return None
    place = m.group(1).strip()
    nwords = set(noun_text(noun).split())
    words = [w for w in place.split() if w not in nwords and w not in ("down", "back", "away")]
    return " ".join(words) or None


def place_keywords(place: str) -> set[str]:
    words = set(place.split())
    out = set(words)
    for group in PLACE_SYNONYMS:
        if words & group:
            out |= group
    return {w for w in out if len(w) > 2}


def load_narrations(folder: str, video_id: str) -> list[dict]:
    os.makedirs(folder, exist_ok=True)
    rows = []
    for name in ANN_FILES:
        path = os.path.join(folder, name)
        if not os.path.exists(path):
            print(f"Downloading {name}…", flush=True)
            urllib.request.urlretrieve(ANN_URL + name, path)
        with open(path, encoding="utf-8") as fh:
            for r in csv.DictReader(fh):
                if r["video_id"] == video_id:
                    rows.append({"start": ts(r["start_timestamp"]), "stop": ts(r["stop_timestamp"]),
                                 "verb_class": r["verb_class"], "noun": r["noun"], "narration": r["narration"]})
    return sorted(rows, key=lambda r: r["start"])


def schedule(narr: list[dict], limit: float, delays: list[float], gap: float, max_q: int, seed: int) -> list[dict]:
    cands = []
    for r in narr:
        if r["verb_class"] != PUT:
            continue
        place = place_of(r["narration"], r["noun"])
        for d in delays:
            tq = r["stop"] + d
            if tq > limit - 2:
                continue
            moved = any(x["noun"] == r["noun"] and x["verb_class"] in (PUT, TAKE) and r["stop"] < x["start"] < tq
                        for x in narr)
            if not moved:
                cands.append({"t": tq, "delay": d, "noun": r["noun"], "place": place, "narration": r["narration"],
                              "put_stop": r["stop"]})
    rng = random.Random(seed)
    rng.shuffle(cands)
    cands.sort(key=lambda c: c["place"] is None)  # prefer events with a narrated place
    chosen = []
    for c in cands:
        if len(chosen) >= max_q:
            break
        if all(abs(c["t"] - x["t"]) >= gap for x in chosen) and \
                not any(x["noun"] == c["noun"] and x["delay"] == c["delay"] for x in chosen):
            chosen.append(c)
    return sorted(chosen, key=lambda c: c["t"])


# ---------------------------------------------------------------------------------------
# Fake phone
# ---------------------------------------------------------------------------------------
class Phone:
    def __init__(self):
        self.cond = threading.Condition()
        self.jpeg: bytes | None = None
        self.counter = 0
        self.transcript = ""
        self.tlock = threading.Lock()

    def publish(self, jpeg: bytes):
        with self.cond:
            self.jpeg = jpeg
            self.counter += 1
            self.cond.notify_all()

    def say(self, text: str):
        with self.tlock:
            self.transcript = text

    def handler(self):
        phone = self

        class H(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, *a):
                pass

            def _send(self, code, body: bytes, ctype="application/json"):
                self.send_response(code)
                self.send_header("Content-Type", ctype)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_GET(self):
                path = self.path.split("?")[0]
                if path == "/transcript":  # read-and-clear, like MjpegServer.takeTranscript()
                    with phone.tlock:
                        text, phone.transcript = phone.transcript, ""
                    self._send(200, text.encode(), "text/plain; charset=utf-8")
                elif path == "/status":
                    self._send(200, json.dumps({"streaming": phone.jpeg is not None, "frames": phone.counter}).encode())
                elif path == "/stream":
                    self.send_response(200)
                    self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
                    self.end_headers()
                    last = -1
                    try:
                        while True:
                            with phone.cond:
                                phone.cond.wait_for(lambda: phone.counter != last, timeout=5)
                                last, jpeg = phone.counter, phone.jpeg
                            if jpeg is None:
                                continue
                            self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: "
                                             + str(len(jpeg)).encode() + b"\r\n\r\n" + jpeg + b"\r\n")
                    except OSError:
                        return
                else:
                    self._send(404, b"{}")

        return H


class GuideOutput:
    """Reads guide.py's stdout: tees it to a log and collects GUIDE answers."""

    def __init__(self, proc, log_path):
        self.proc, self.answers, self.summaries = proc, [], 0
        self.log = open(log_path, "w", encoding="utf-8", buffering=1)
        threading.Thread(target=self.run, daemon=True).start()

    def run(self):
        for line in self.proc.stdout:
            self.log.write(line)
            s = line.strip()
            if s.startswith("GUIDE:"):
                m = re.match(r"GUIDE:\s*(.*?)\s*\((\d+(?:\.\d+)?)s\)\s*$", s)
                text, gen = (m.group(1), float(m.group(2))) if m else (s[6:].strip(), None)
                self.answers.append((time.time(), text, gen))
            elif s.startswith("NOW:"):
                self.summaries += 1


def encode(img: np.ndarray, width: int) -> bytes:
    h, w = img.shape[:2]
    img = cv2.resize(img, (width, round(h * width / w)), interpolation=cv2.INTER_AREA)
    return cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 85])[1].tobytes()


def play_video(path: str, phone: Phone, qs: list[dict], out: GuideOutput, args, rows: list[dict]):
    cap = cv2.VideoCapture(path)
    src_fps = cap.get(cv2.CAP_PROP_FPS) or 60.0
    step = max(1, round(src_fps / args.stream_fps))
    limit = args.minutes * 60
    vid = os.path.splitext(os.path.basename(path))[0]
    pending = list(qs)
    asked: list[tuple[dict, float, int]] = []
    t_start = time.monotonic()
    idx = 0
    while True:
        t_video = idx / src_fps
        if t_video > limit or not cap.grab():
            break
        if idx % step == 0:
            ok, img = cap.retrieve()
            if ok:
                delay = t_video - (time.monotonic() - t_start)
                if delay > 0:
                    time.sleep(delay)
                phone.publish(encode(img, args.width))
        while pending and pending[0]["t"] <= t_video:
            q = pending.pop(0)
            text = f"Where is the {noun_text(q['noun'])}?"
            phone.say(text)
            asked.append((q, time.time(), text))
            print(f"  [{vid} {t_video:6.1f}s] asked: {text}  (put {t_video - q['put_stop']:.0f}s ago: "
                  f"{q['narration']!r})", flush=True)
        idx += 1
    lag = time.monotonic() - t_start - idx / src_fps
    # Wait for the remaining answers, holding the last frame.
    deadline = time.monotonic() + args.timeout
    while time.monotonic() < deadline and len(out.answers) < out_base[0] + len(asked):
        time.sleep(0.2)
    answers = out.answers[out_base[0]: out_base[0] + len(asked)]
    out_base[0] += len(answers)
    for i, (q, t_asked, text) in enumerate(asked):
        ans = answers[i] if i < len(answers) else None
        reply = ans[1] if ans else "(timeout)"
        kws = place_keywords(q["place"]) if q["place"] else set()
        refused = bool(ans) and REFUSAL.search(reply) is not None
        rows.append({
            "video": vid, "question": text, "delay_s": q["delay"], "narration": q["narration"],
            "place": q["place"] or "", "reply": reply,
            "place_correct": (bool(ans) and any(re.search(rf"\b{re.escape(k)}", reply, re.I) for k in kws))
            if kws else "",
            "answered": bool(ans) and not refused, "refused": refused,
            "latency_s": round(ans[0] - t_asked, 2) if ans else "", "generate_s": ans[2] if ans else "",
        })
    print(f"  {vid}: {len(asked)} questions, {len(answers)} answers, playback lag {lag:.1f}s", flush=True)


out_base = [0]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("videos", nargs="+", help="EPIC-KITCHENS MP4 files named <video_id>.MP4")
    p.add_argument("--annotations", default="epic_annotations")
    p.add_argument("--out", default="eval_epic_out")
    p.add_argument("--minutes", type=float, default=5.0, help="play only the first N minutes of each video")
    p.add_argument("--delays", type=float, nargs="+", default=[10.0, 45.0],
                   help="ask this many seconds after the object was put down")
    p.add_argument("--gap", type=float, default=15.0, help="min seconds between two questions")
    p.add_argument("--max-questions", type=int, default=12, help="per video")
    p.add_argument("--stream-fps", type=float, default=10.0)
    p.add_argument("--width", type=int, default=640)
    p.add_argument("--port", type=int, default=8080)
    p.add_argument("--guide-args", default="", help='extra guide.py arguments, e.g. "--memory-seconds 60"')
    p.add_argument("--guide-cmd", default=None, help=argparse.SUPPRESS)  # testing: replace guide.py
    p.add_argument("--startup-timeout", type=float, default=1800)
    p.add_argument("--timeout", type=float, default=180, help="max wait for the last answers of a video")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()
    os.makedirs(args.out, exist_ok=True)

    plans = {}
    for v in args.videos:
        vid = os.path.splitext(os.path.basename(v))[0]
        narr = load_narrations(args.annotations, vid)
        if not narr:
            raise SystemExit(f"No EPIC-KITCHENS-100 narrations for {vid}")
        plans[v] = schedule(narr, args.minutes * 60, args.delays, args.gap, args.max_questions, args.seed)
        print(f"{vid}: {len(plans[v])} questions planned "
              f"({sum(q['place'] is not None for q in plans[v])} with a narrated place)")

    phone = Phone()
    server = ThreadingHTTPServer(("127.0.0.1", args.port), phone.handler())
    server.daemon_threads = True
    threading.Thread(target=server.serve_forever, daemon=True).start()
    first = cv2.VideoCapture(args.videos[0]).read()[1]
    phone.publish(encode(first, args.width))

    env = {**os.environ, "PYTHONUNBUFFERED": "1"}
    if not env.get("DISPLAY") and not env.get("WAYLAND_DISPLAY"):
        env["QT_QPA_PLATFORM"] = "offscreen"
    cmd = (shlex.split(args.guide_cmd) if args.guide_cmd else [sys.executable, os.path.join(HERE, "guide.py")]) \
        + [f"127.0.0.1:{args.port}"] + shlex.split(args.guide_args)
    print("Launching:", " ".join(shlex.quote(c) for c in cmd), flush=True)
    proc = subprocess.Popen(cmd, cwd=HERE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                            stdin=subprocess.DEVNULL, env=env)
    out = GuideOutput(proc, os.path.join(args.out, "guide_log.txt"))

    print("Waiting for guide.py (first NOW/NEXT summary = both models running)…", flush=True)
    t0 = time.monotonic()
    while out.summaries == 0 and proc.poll() is None and time.monotonic() - t0 < args.startup_timeout:
        phone.publish(phone.jpeg)
        time.sleep(0.1)
    if proc.poll() is not None or out.summaries == 0:
        raise SystemExit(f"guide.py did not start (see {args.out}/guide_log.txt)")
    load_s = time.monotonic() - t0
    print(f"guide.py ready after {load_s:.0f} s", flush=True)

    rows: list[dict] = []
    black = encode(np.zeros((360, 640, 3), np.uint8), args.width)
    memory_s = 30.0
    m = re.search(r"--memory-seconds\s+([\d.]+)", args.guide_args)
    if m:
        memory_s = float(m.group(1))
    started = time.time()
    for i, v in enumerate(args.videos):
        if i:  # flush the previous video out of the visual memory
            end = time.monotonic() + memory_s + 5
            while time.monotonic() < end:
                phone.publish(black)
                time.sleep(0.1)
        print(f"\n=== {os.path.basename(v)} ===", flush=True)
        play_video(v, phone, plans[v], out, args, rows)
    proc.terminate()

    # ---- summary ----
    def rate(sel, key):
        vals = [r[key] for r in sel if r[key] != ""]
        return sum(vals) / len(vals) if vals else float("nan")

    summary = {"guide_args": args.guide_args, "videos": len(args.videos), "questions": len(rows),
               "model_load_s": round(load_s), "run_minutes": round((time.time() - started) / 60, 1)}
    print(f"\n=== Results: {len(rows)} questions on {len(args.videos)} videos ===")
    print(f"{'delay':<12}{'n':>4}{'place correct':>15}{'answered':>10}{'refused':>9}{'latency med':>13}")
    for d in sorted({r["delay_s"] for r in rows}) + ["all"]:
        sel = rows if d == "all" else [r for r in rows if r["delay_s"] == d]
        lat = [r["latency_s"] for r in sel if r["latency_s"] != ""]
        np_ = sum(r["place_correct"] != "" for r in sel)
        row = {"n": len(sel), "place_correct": rate(sel, "place_correct"), "n_with_place": np_,
               "answered": rate(sel, "answered"), "refused": rate(sel, "refused"),
               "latency_median_s": statistics.median(lat) if lat else None,
               "timeouts": sum(r["reply"] == "(timeout)" for r in sel)}
        summary[f"delay_{d}"] = row
        label = f"{d:g} s" if d != "all" else "all"
        print(f"{label:<12}{len(sel):>4}{row['place_correct']:>11.0%} ({np_:>2}){row['answered']:>10.0%}"
              f"{row['refused']:>9.0%}{(row['latency_median_s'] or float('nan')):>12.1f}s")
    print(f"(memory window = {memory_s:g} s; 'place correct' counts only questions whose narration names a place)")
    with open(os.path.join(args.out, "qa.csv"), "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]) if rows else ["video"])
        w.writeheader()
        w.writerows(rows)
    with open(os.path.join(args.out, "summary.json"), "w") as fh:
        json.dump(summary, fh, indent=2)
    print(f"\nAll answers: {args.out}/qa.csv   guide.py log: {args.out}/guide_log.txt")


if __name__ == "__main__":
    main()
