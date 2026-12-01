#!/usr/bin/env python3
"""End-to-end evaluation of guide.py: the whole pipeline, unchanged, against a scripted fake phone.

    python eval_e2e.py /path/to/DAVIS                       # launches guide.py itself
    python eval_e2e.py /path/to/DAVIS --guide-args "--model Qwen/Qwen3-VL-4B-Instruct"
    python eval_e2e.py /path/to/DAVIS --external            # you start guide.py yourself:
        python guide.py http://127.0.0.1:8080 --memory-dir eval_out/memory --clear-memory

This script plays the phone's role: it streams DAVIS 2017 video on /stream, serves questions on
/transcript (as the glasses mic would) and receives the spoken replies on POST /speak. guide.py
runs as usual: StreamBuffer, V-JEPA + memory recorder, captioner, Qwen live and memory answers.

Phases
  A. live: each sequence is played; about a third of the way in, a live question is asked
     ("What is the main thing in front of me?"). The sequence keeps looping until the reply
     arrives, then "stop" resets the conversation (as a user would), and the next one starts.
  B. captions: the last frame is held until the captioner has described every saved moment.
  C. memory: "Where did I see the <object>?" for objects that were shown, plus objects that
     were never shown (hallucination check).

Scores (keyword based; every reply is in qa.csv for manual checking)
  live accuracy       reply names the sequence's main subject (e.g. dog, camel, car)
  memory recall       for shown objects: reply mentions the object and doesn't say it wasn't seen,
                      split by whether V-JEPA saved any moment during that sequence
  memory rejection    for never-shown objects: reply says it hasn't seen it
  caption accuracy    saved moments whose caption names the subject of their sequence
  moment coverage     sequences with at least one saved moment
  latency             question posted -> reply received at /speak (includes --look-seconds)
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import re
import shlex
import statistics
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))

# DAVIS 2017 val: main subject keywords (regex word prefixes) and, where the subject is a clear
# object, the noun used in memory questions.
SUBJECTS = {
    "bike-packing": (["bike", "bicycl", "cyclist"], "bicycle"),
    "blackswan": (["swan"], "swan"),
    "bmx-trees": (["bmx", "bike", "bicycl", "cyclist"], None),
    "breakdance": (["danc", "breakdanc", "b-boy"], None),
    "camel": (["camel"], "camel"),
    "car-roundabout": (["car", "vehicle", "suv", "jeep"], None),
    "car-shadow": (["car", "vehicle"], None),
    "cows": (["cow", "cattle", "calf", "calves"], "cow"),
    "dance-twirl": (["danc", "twirl", "spin"], None),
    "dog": (["dog", "puppy"], "dog"),
    "dogs-jump": (["dog"], None),
    "drift-chicane": (["car", "vehicle", "drift"], None),
    "drift-straight": (["car", "vehicle", "drift"], None),
    "goat": (["goat"], "goat"),
    "gold-fish": (["fish", "goldfish"], "goldfish"),
    "horsejump-high": (["horse", "equestr", "rider"], "horse"),
    "india": (["people", "person", "woman", "women", "girl", "crowd", "man", "men"], None),
    "judo": (["judo", "martial", "wrestl", "fight", "grappl"], None),
    "kite-surf": (["kite", "surf"], "kite"),
    "lab-coat": (["coat", "people", "person", "man", "woman", "scientist"], None),
    "libby": (["dog", "puppy"], None),
    "loading": (["box", "carry", "load", "person", "man"], None),
    "mbike-trick": (["motorcycl", "motorbike", "bike", "rider"], "motorbike"),
    "motocross-jump": (["motorcycl", "motorbike", "dirt bike", "motocross", "bike"], None),
    "paragliding-launch": (["paraglid", "parachute", "glider", "canopy"], "paraglider"),
    "parkour": (["parkour", "jump", "person", "man", "athlete"], None),
    "pigs": (["pig", "piglet", "hog", "swine"], "pig"),
    "scooter-black": (["scooter"], "scooter"),
    "shooting": (["gun", "shoot", "rifle", "weapon", "pistol"], None),
    "soapbox": (["soapbox", "cart", "kart", "race car", "go-kart"], None),
}
NEVER_SHOWN = ["giraffe", "piano", "umbrella", "laptop", "elephant", "guitar"]
NEGATIVE = re.compile(
    r"\b(haven'?t seen|have not seen|didn'?t see|did not see|don'?t see|do not see|not seen|"
    r"no sign|can'?t find|cannot find|couldn'?t find|could not find|not (in|visible in) any|"
    r"no (saved )?memor|don'?t (have|know)|not sure|i'?m not able|unable to|wasn'?t able|no record|"
    r"haven'?t (noticed|spotted)|not anywhere|nowhere)", re.I)
LIVE_Q = "What is the main thing in front of me right now?"


def mentions(text: str, keywords: list[str]) -> bool:
    return any(re.search(r"\b" + re.escape(k), text, re.I) for k in keywords)


# ---------------------------------------------------------------------------------------
# Fake phone
# ---------------------------------------------------------------------------------------
class Phone:
    def __init__(self):
        self.cond = threading.Condition()
        self.jpeg: bytes | None = None
        self.counter = 0
        self.sequence = "warmup"
        self.transcript = ""
        self.transcript_polls = 0
        self.replies: list[tuple[float, str]] = []
        self.reply_event = threading.Event()
        self.playlog: list[tuple[float, str]] = []

    def publish(self, jpeg: bytes, sequence: str):
        now = time.time()
        with self.cond:
            self.jpeg, self.sequence = jpeg, sequence
            self.counter += 1
            self.cond.notify_all()
        if not self.playlog or self.playlog[-1][1] != sequence:
            self.playlog.append((now, sequence))

    def sequence_at(self, t: float) -> str | None:
        seq = None
        for start, name in self.playlog:
            if start > t:
                break
            seq = name
        return seq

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
                if path == "/status":
                    self._send(200, json.dumps({"streaming": phone.jpeg is not None, "frames": phone.counter,
                                                "sequence": phone.sequence}).encode())
                elif path == "/transcript":
                    phone.transcript_polls += 1
                    self._send(200, phone.transcript.encode(), "text/plain; charset=utf-8")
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

            def do_POST(self):
                if self.path.split("?")[0] != "/speak":
                    self._send(404, b"{}")
                    return
                n = int(self.headers.get("Content-Length", 0))
                try:
                    text = json.loads(self.rfile.read(n) or b"{}").get("text", "").strip()
                except json.JSONDecodeError:
                    text = ""
                phone.replies.append((time.time(), text))
                phone.reply_event.set()
                self._send(200, b'{"ok":true}')

        return H


class Player:
    """Publishes frames at a fixed rate from the main thread."""

    def __init__(self, phone: Phone, davis: str, fps: float):
        self.phone, self.fps = phone, fps
        self.dir = os.path.join(davis, "JPEGImages", "480p")
        self.held: tuple[bytes, str] | None = None

    def frames(self, seq: str) -> list[bytes]:
        files = sorted(f for f in os.listdir(os.path.join(self.dir, seq)) if f.endswith(".jpg"))
        out = []
        for f in files:
            with open(os.path.join(self.dir, seq, f), "rb") as fh:
                out.append(fh.read())
        return out

    def play(self, frames: list[bytes], seq: str, until=None):
        for jpeg in frames:
            t0 = time.monotonic()
            self.phone.publish(jpeg, seq)
            self.held = (jpeg, seq)
            if until is not None and until():
                return True
            time.sleep(max(0.0, 1 / self.fps - (time.monotonic() - t0)))
        return False

    def hold(self, seconds: float, until=None, label: str = "hold"):
        """Keep the stream alive with the last frame (as a still camera would)."""
        jpeg = self.held[0] if self.held else cv2.imencode(".jpg", np.full((480, 854, 3), 128, np.uint8))[1].tobytes()
        end = time.monotonic() + seconds
        while time.monotonic() < end:
            if until is not None and until():
                return True
            self.phone.publish(jpeg, label)
            time.sleep(1 / self.fps)
        return False


# ---------------------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------------------
class Driver:
    def __init__(self, phone: Phone, player: Player, timeout: float):
        self.phone, self.player, self.timeout = phone, player, timeout
        self.rows: list[dict] = []

    def ask(self, text: str, keep_alive) -> tuple[str | None, float]:
        """Post a transcript; keep the video going with keep_alive(until) until the reply."""
        self.phone.reply_event.clear()
        n_before = len(self.phone.replies)
        asked = time.time()
        self.phone.transcript = text
        got = lambda: len(self.phone.replies) > n_before
        deadline = time.monotonic() + self.timeout
        while not got() and time.monotonic() < deadline:
            keep_alive(got)
        if not got():
            return None, time.time() - asked
        t, reply = self.phone.replies[n_before]
        return reply, t - asked

    def reset(self, keep_alive):
        self.ask("stop", keep_alive)


def load_moments(memory_dir: str) -> list[dict]:
    path = os.path.join(memory_dir, "moments.jsonl")
    if not os.path.exists(path):
        return []
    out = []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:
                pass
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("davis", help="DAVIS 2017 folder (with JPEGImages/480p and ImageSets/2017/val.txt)")
    p.add_argument("--sequences", nargs="*", help="default: all 30 val sequences")
    p.add_argument("--max-seqs", type=int, default=None)
    p.add_argument("--fps", type=float, default=10.0)
    p.add_argument("--port", type=int, default=8080)
    p.add_argument("--out", default="eval_out")
    p.add_argument("--external", action="store_true", help="don't launch guide.py; start it yourself")
    p.add_argument("--guide-args", default="", help='extra guide.py arguments, e.g. "--model ... --no-4bit"')
    p.add_argument("--timeout", type=float, default=240, help="max seconds to wait for one reply")
    p.add_argument("--caption-wait", type=float, default=600, help="max seconds to wait for captions")
    p.add_argument("--startup-timeout", type=float, default=1800, help="max seconds for guide.py to load")
    args = p.parse_args()

    if args.sequences:
        seqs = args.sequences
    else:
        with open(os.path.join(args.davis, "ImageSets", "2017", "val.txt")) as fh:
            seqs = [s.strip() for s in fh if s.strip()]
    seqs = [s for s in seqs if s in SUBJECTS][: args.max_seqs]
    os.makedirs(args.out, exist_ok=True)
    memory_dir = os.path.abspath(os.path.join(args.out, "memory"))

    phone = Phone()
    server = ThreadingHTTPServer(("127.0.0.1", args.port), phone.handler())
    server.daemon_threads = True
    threading.Thread(target=server.serve_forever, daemon=True).start()
    player = Player(phone, args.davis, args.fps)
    url = f"http://127.0.0.1:{args.port}"

    proc = None
    if args.external:
        print(f"Start guide.py now:\n  python guide.py {url} --memory-dir {memory_dir} --clear-memory {args.guide_args}")
    else:
        cmd = [sys.executable, os.path.join(HERE, "guide.py"), url, "--memory-dir", memory_dir,
               "--clear-memory", "--speak-on", "glasses"] + shlex.split(args.guide_args)
        log = open(os.path.join(args.out, "guide_log.txt"), "w", encoding="utf-8")
        print("Launching:", " ".join(shlex.quote(c) for c in cmd))
        proc = subprocess.Popen(cmd, cwd=args.out, stdout=log, stderr=subprocess.STDOUT,
                                stdin=subprocess.DEVNULL, env={**os.environ, "PYTHONUNBUFFERED": "1"})

    # Wait until guide.py is in its listening loop (it polls /transcript), streaming a grey frame.
    print("Waiting for guide.py to load the models…", flush=True)
    t0 = time.monotonic()
    ready = lambda: phone.transcript_polls >= 3 or (proc is not None and proc.poll() is not None)
    player.hold(args.startup_timeout, until=ready, label="warmup")
    if proc is not None and proc.poll() is not None:
        raise SystemExit(f"guide.py exited (code {proc.returncode}); see {args.out}/guide_log.txt")
    if phone.transcript_polls < 3:
        raise SystemExit("guide.py did not start listening in time.")
    load_s = time.monotonic() - t0
    print(f"guide.py ready after {load_s:.0f} s. Giving V-JEPA 20 s to warm up…", flush=True)
    player.hold(20, label="warmup")

    drv = Driver(phone, player, args.timeout)
    started = time.time()

    # ---- Phase A: live questions ----
    print(f"\n=== Phase A: {len(seqs)} sequences with a live question each ===", flush=True)
    for i, seq in enumerate(seqs, 1):
        frames = player.frames(seq)
        k = max(1, len(frames) // 3)
        player.play(frames[:k], seq)
        rest = frames[k:]

        def keep_alive(until, frames=frames, rest=rest, seq=seq, state={"first": True}):
            if state["first"]:
                state["first"] = False
                if player.play(rest, seq, until):
                    return
            player.play(frames[::-1] + frames, seq, until)  # ping-pong loop, no jump cut

        reply, latency = drv.ask(LIVE_Q, keep_alive)
        keywords = SUBJECTS[seq][0]
        ok = bool(reply) and mentions(reply, keywords)
        drv.rows.append({"phase": "live", "sequence": seq, "question": LIVE_Q, "reply": reply or "(timeout)",
                         "correct": ok, "latency_s": round(latency, 2)})
        print(f"[{i}/{len(seqs)}] {seq:<20} {'OK ' if ok else 'NO '} {latency:5.1f}s  {reply}", flush=True)
        drv.reset(lambda until: player.play(frames, seq, until))

    # ---- Phase B: captions ----
    print("\n=== Phase B: waiting for captions of saved moments ===", flush=True)
    done = lambda: all(m.get("caption") for m in load_moments(memory_dir))
    player.hold(args.caption_wait, until=lambda: done() and len(load_moments(memory_dir)) > 0)
    player.hold(3)

    moments = load_moments(memory_dir)
    for m in moments:
        m["sequence"] = phone.sequence_at(m["time"])
    covered = {m["sequence"] for m in moments if m["sequence"] in SUBJECTS}

    # ---- Phase C: memory questions ----
    print("\n=== Phase C: memory questions ===", flush=True)
    hold = lambda until: player.hold(1.0, until)
    asked_objects = [(s, SUBJECTS[s][1]) for s in seqs if SUBJECTS[s][1]]
    for seq, obj in asked_objects + [(None, o) for o in NEVER_SHOWN]:
        q = f"Where did I see the {obj}?"
        reply, latency = drv.ask(q, hold)
        text = reply or ""
        if seq is None:
            ok = bool(reply) and (NEGATIVE.search(text) is not None or not mentions(text, [obj]))
            kind = "memory_never_shown"
        else:
            ok = bool(reply) and mentions(text, SUBJECTS[seq][0] + [obj]) and NEGATIVE.search(text) is None
            kind = "memory_shown"
        drv.rows.append({"phase": kind, "sequence": seq or "", "question": q, "reply": reply or "(timeout)",
                         "correct": ok, "latency_s": round(latency, 2),
                         "moment_saved": (seq in covered) if seq else ""})
        print(f"{'OK ' if ok else 'NO '} {latency:5.1f}s  {q}  ->  {reply}", flush=True)
        drv.reset(hold)

    # ---- Scores ----
    def rate(rows):
        return (sum(r["correct"] for r in rows) / len(rows)) if rows else float("nan")

    live = [r for r in drv.rows if r["phase"] == "live"]
    shown = [r for r in drv.rows if r["phase"] == "memory_shown"]
    never = [r for r in drv.rows if r["phase"] == "memory_never_shown"]
    lat = [r["latency_s"] for r in drv.rows if r["reply"] != "(timeout)"]
    in_seq = [m for m in moments if m["sequence"] in SUBJECTS]
    cap_ok = [m for m in in_seq if m.get("caption") and mentions(m["caption"], SUBJECTS[m["sequence"]][0])]
    summary = {
        "guide_args": args.guide_args,
        "sequences": len(seqs),
        "model_load_s": round(load_s, 1),
        "run_minutes": round((time.time() - started) / 60, 1),
        "live_accuracy": rate(live),
        "memory_recall": rate(shown),
        "memory_recall_when_moment_saved": rate([r for r in shown if r["moment_saved"]]),
        "memory_recall_when_no_moment": rate([r for r in shown if not r["moment_saved"]]),
        "memory_rejection_never_shown": rate(never),
        "moments_saved": len(moments),
        "moments_by_trigger": {k: sum(m.get("trigger") == k for m in moments) for k in ("action", "novelty")},
        "sequences_with_moment": f"{len(covered)}/{len(seqs)}",
        "caption_accuracy": (len(cap_ok) / len(in_seq)) if in_seq else float("nan"),
        "captions_done": sum(bool(m.get("caption")) for m in moments),
        "latency_median_s": statistics.median(lat) if lat else None,
        "latency_p90_s": float(np.percentile(lat, 90)) if lat else None,
        "timeouts": sum(r["reply"] == "(timeout)" for r in drv.rows),
    }
    with open(os.path.join(args.out, "qa.csv"), "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=["phase", "sequence", "question", "reply", "correct",
                                           "latency_s", "moment_saved"])
        w.writeheader()
        w.writerows(drv.rows)
    with open(os.path.join(args.out, "moments_scored.json"), "w", encoding="utf-8") as fh:
        json.dump(moments, fh, indent=1)
    with open(os.path.join(args.out, "summary.json"), "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)

    print("\n=== Summary ===")
    for k, v in summary.items():
        print(f"{k:<34} {v:.0%}" if isinstance(v, float) and k.endswith(("accuracy", "recall", "_saved",
                                                                       "_moment", "never_shown"))
              else f"{k:<34} {v}")
    print(f"\nAll replies: {args.out}/qa.csv   guide.py log: {args.out}/guide_log.txt")
    if proc is not None:
        proc.terminate()


if __name__ == "__main__":
    main()
