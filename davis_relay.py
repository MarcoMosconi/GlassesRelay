#!/usr/bin/env python3
"""Pretend to be the Glasses Relay phone app, streaming DAVIS videos instead of the glasses.

guide.py runs unchanged against it:

  Terminal 1:  python davis_relay.py C:\\path\\to\\DAVIS
  Terminal 2:  python guide.py http://127.0.0.1:8080 --record-baseline

What it serves (same as the phone app):
  /stream      MJPEG video: the DAVIS sequences one after another, at --fps
  /status      {"streaming": true, "frames": ..., "sequence": ...}
  /transcript  the last question you typed in this window (stands in for the glasses mic)
  /speak       guide.py's replies: printed here, and spoken on the laptop unless --silent

Type in this window:
  any text     ask guide.py that question
  /next        skip to the next sequence        /seq NAME   jump to a sequence
  /pause       pause or resume the video        /list       list sequences
  /quit        stop

Every frame shown is logged to playback_log.csv (time, sequence, frame) so that
davis_eval.py can score which moments the memory saved, using DAVIS's object masks.
Questions and replies go to qa_log.csv; make_gif.py turns a run into a GIF.

Expected folder layout (standard DAVIS 2017 download):
  DAVIS/JPEGImages/480p/<sequence>/00000.jpg ...
  DAVIS/Annotations/480p/<sequence>/00000.png ...   (only needed for davis_eval.py)
  DAVIS/ImageSets/2017/val.txt                      (optional, for --split)
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer


def find_sequences(root: str, resolution: str, split: str | None, names: list[str] | None) -> tuple[str, list[str]]:
    images = os.path.join(root, "JPEGImages", resolution)
    if not os.path.isdir(images):
        raise SystemExit(f"Can't find {images}. Point this at the DAVIS folder that contains JPEGImages/.")
    available = sorted(d for d in os.listdir(images) if os.path.isdir(os.path.join(images, d)))
    if names:
        missing = [n for n in names if n not in available]
        if missing:
            raise SystemExit(f"Unknown sequence(s): {', '.join(missing)}. Use /list or check {images}.")
        return images, names
    if split:
        for year in ("2017", "2016"):
            path = os.path.join(root, "ImageSets", year, f"{split}.txt")
            if os.path.exists(path):
                with open(path, encoding="utf-8") as fh:
                    wanted = [line.strip() for line in fh if line.strip()]
                chosen = [s for s in wanted if s in available]
                if chosen:
                    return images, chosen
        print(f"(no ImageSets list for split '{split}' found; using all {len(available)} sequences)")
    return images, available


class Player:
    """Plays the sequences in order (looping), keeping the newest JPEG for /stream."""

    def __init__(self, images_dir: str, sequences: list[str], fps: float, log_path: str,
                 loop: bool, max_frames: int | None, append_log: bool = False,
                 keep_minutes: float | None = None):
        self.images_dir, self.sequences, self.fps = images_dir, sequences, fps
        self.loop, self.max_frames = loop, max_frames
        self.lock = threading.Condition()
        self.jpeg: bytes | None = None
        self.counter = 0
        self.seq_index = 0
        self.frame_index = 0
        self.sequence = sequences[0]
        self.paused = False
        self.jump_to: int | None = None
        self.finished = False
        self.log_path, self.keep_minutes = log_path, keep_minutes
        self.last_trim = time.time()
        self.log = None
        if log_path:
            new = append_log is False or not os.path.exists(log_path)
            self.log = open(log_path, "a" if append_log else "w", encoding="utf-8", buffering=1)
            if new:
                self.log.write("epoch,sequence,frame\n")

    def _write_log(self, now: float, seq: str, frame: str):
        if self.log is None:
            return
        self.log.write(f"{now:.3f},{seq},{frame}\n")
        if self.keep_minutes and now - self.last_trim > 60:
            self.last_trim = now
            self._trim(now - self.keep_minutes * 60)

    def _trim(self, cutoff: float):
        """Drop log lines older than `cutoff` (rewrites the file; runs once a minute)."""
        self.log.close()
        with open(self.log_path, encoding="utf-8") as fh:
            lines = fh.readlines()
        kept = [lines[0]] + [l for l in lines[1:] if float(l.split(",", 1)[0]) >= cutoff]
        tmp = self.log_path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as fh:
            fh.writelines(kept)
        os.replace(tmp, self.log_path)
        self.log = open(self.log_path, "a", encoding="utf-8", buffering=1)

    def frames_of(self, sequence: str) -> list[str]:
        folder = os.path.join(self.images_dir, sequence)
        files = sorted(f for f in os.listdir(folder) if f.lower().endswith((".jpg", ".jpeg")))
        if self.max_frames:
            files = files[: self.max_frames]
        return [os.path.join(folder, f) for f in files]

    def run(self):
        period = 1.0 / self.fps
        while True:
            seq = self.sequences[self.seq_index]
            files = self.frames_of(seq)
            print(f"[relay] playing {seq} ({len(files)} frames, {len(files) / self.fps:.0f} s)", flush=True)
            i = 0
            while i < len(files):
                if self.jump_to is not None:
                    break
                if self.paused:
                    time.sleep(0.1)
                    continue
                started = time.monotonic()
                with open(files[i], "rb") as fh:
                    data = fh.read()
                now = time.time()
                with self.lock:
                    self.jpeg, self.sequence, self.frame_index = data, seq, i
                    self.counter += 1
                    self.lock.notify_all()
                self._write_log(now, seq, os.path.splitext(os.path.basename(files[i]))[0])
                i += 1
                time.sleep(max(0.0, period - (time.monotonic() - started)))
            if self.jump_to is not None:
                self.seq_index, self.jump_to = self.jump_to, None
                continue
            self.seq_index += 1
            if self.seq_index >= len(self.sequences):
                if not self.loop:
                    print("[relay] all sequences played; holding the last frame (use /seq or /next).", flush=True)
                    self.finished = True
                    while self.jump_to is None:
                        time.sleep(0.2)
                    self.finished = False
                    self.seq_index, self.jump_to = self.jump_to, None
                    continue
                self.seq_index = 0

    def wait_for_frame(self, last: int, timeout: float = 5.0) -> tuple[int, bytes | None]:
        with self.lock:
            self.lock.wait_for(lambda: self.counter != last, timeout=timeout)
            return self.counter, self.jpeg


class QALog:
    """questions typed here and replies from guide.py, with times (used by make_gif.py)."""

    def __init__(self, path: str, append: bool):
        import csv
        new = not append or not os.path.exists(path)
        self.fh = open(path, "a" if append else "w", newline="", encoding="utf-8", buffering=1)
        self.writer = csv.writer(self.fh)
        self.lock = threading.Lock()
        if new:
            self.writer.writerow(["epoch", "kind", "text"])

    def add(self, kind: str, text: str):
        with self.lock:
            self.writer.writerow([f"{time.time():.3f}", kind, text.replace("\u200b", "")])
            self.fh.flush()


def make_handler(player: Player, state: dict, speak, qa: QALog):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *args):
            pass

        def _send(self, code: int, body: bytes, ctype: str = "application/json"):
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            path = self.path.split("?")[0]
            if path == "/status":
                body = {"streaming": not player.paused and player.jpeg is not None, "frames": player.counter,
                        "source": "DAVIS", "sequence": player.sequence, "frame": player.frame_index}
                self._send(200, json.dumps(body).encode())
            elif path == "/transcript":
                self._send(200, state["transcript"].encode("utf-8"), "text/plain; charset=utf-8")
            elif path == "/stream":
                self.send_response(200)
                self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
                self.send_header("Cache-Control", "no-cache")
                self.end_headers()
                last = -1
                try:
                    while True:
                        last, jpeg = player.wait_for_frame(last)
                        if jpeg is None:
                            continue
                        self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: "
                                         + str(len(jpeg)).encode() + b"\r\n\r\n" + jpeg + b"\r\n")
                except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError, OSError):
                    return
            elif path == "/":
                html = (b"<html><body style='margin:0;background:#000'>"
                        b"<img src='/stream' style='width:100%'></body></html>")
                self._send(200, html, "text/html")
            else:
                self._send(404, b'{"error":"not found"}')

        def do_POST(self):
            if self.path.split("?")[0] != "/speak":
                self._send(404, b'{"error":"not found"}')
                return
            try:
                length = int(self.headers.get("Content-Length", 0))
                text = json.loads(self.rfile.read(length) or b"{}").get("text", "").strip()
            except (ValueError, json.JSONDecodeError):
                self._send(400, b'{"error":"body must be JSON"}')
                return
            if not text:
                self._send(400, b'{"error":"missing text"}')
                return
            print(f"\n[glasses say] {text}\n> ", end="", flush=True)
            qa.add("reply", text)
            speak(text)
            self._send(200, b'{"ok":true}')

    return Handler


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("davis", help="DAVIS folder (the one containing JPEGImages)")
    parser.add_argument("--resolution", default="480p", help="JPEGImages subfolder (480p or Full-Resolution)")
    parser.add_argument("--split", default=None, help="use ImageSets list, e.g. val or train")
    parser.add_argument("--sequences", nargs="*", help="play only these sequences, in this order")
    parser.add_argument("--shuffle", action="store_true", help="random sequence order")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--fps", type=float, default=10.0, help="playback speed (DAVIS is 24 fps)")
    parser.add_argument("--max-frames", type=int, default=None, help="cut each sequence to this many frames")
    parser.add_argument("--no-loop", action="store_true", help="stop after the last sequence")
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--host", default="127.0.0.1", help="0.0.0.0 to allow other machines")
    parser.add_argument("--log", default="playback_log.csv", help="playback log (overwritten each run)")
    parser.add_argument("--no-log", action="store_true",
                        help="don't write playback_log.csv (only davis_eval.py needs it)")
    parser.add_argument("--log-keep-minutes", type=float, default=None,
                        help="keep only the last N minutes in playback_log.csv")
    parser.add_argument("--qa-log", default="qa_log.csv", help="questions and replies (overwritten each run)")
    parser.add_argument("--append-log", action="store_true", help="add to the existing logs instead")
    parser.add_argument("--silent", action="store_true", help="only print replies, don't speak them")
    args = parser.parse_args()

    images_dir, sequences = find_sequences(args.davis, args.resolution, args.split, args.sequences)
    if args.shuffle:
        random.Random(args.seed).shuffle(sequences)
    player = Player(images_dir, sequences, args.fps, None if args.no_log else args.log,
                    loop=not args.no_loop, max_frames=args.max_frames,
                    append_log=args.append_log, keep_minutes=args.log_keep_minutes)
    threading.Thread(target=player.run, daemon=True).start()

    speak_lock = threading.Lock()

    def speak(text: str):
        if args.silent:
            return
        try:
            from guide import speak_on_laptop
        except Exception:
            return
        with speak_lock:  # one reply at a time; guide.py waits for this, like the real phone
            speak_on_laptop(text)

    state = {"transcript": ""}
    qa = QALog(args.qa_log, args.append_log)
    server = ThreadingHTTPServer((args.host, args.port), make_handler(player, state, speak, qa))
    server.daemon_threads = True
    threading.Thread(target=server.serve_forever, daemon=True).start()
    total = sum(len(player.frames_of(s)) for s in sequences)
    print(f"[relay] {len(sequences)} DAVIS sequences, {total} frames, ~{total / args.fps / 60:.1f} min per pass "
          f"at {args.fps:g} fps.")
    print(f"[relay] Serving on http://{args.host}:{args.port}  (open it in a browser to watch)")
    print(f"[relay] Now run:  python guide.py http://{'127.0.0.1' if args.host == '0.0.0.0' else args.host}:{args.port}")
    print("[relay] Type a question and press Enter to ask it. Commands: /next /seq NAME /pause /list /quit")
    try:
        while True:
            print("> ", end="", flush=True)
            line = sys.stdin.readline()
            if not line:
                time.sleep(0.5)  # stdin closed (e.g. started in the background): keep serving
                continue
            text = line.strip()
            if not text:
                continue
            if text == "/quit":
                break
            if text == "/next":
                player.jump_to = (player.seq_index + 1) % len(sequences)
            elif text.startswith("/seq "):
                name = text[5:].strip()
                if name in sequences:
                    player.jump_to = sequences.index(name)
                else:
                    print(f"[relay] unknown sequence {name!r}; /list shows them")
            elif text == "/pause":
                player.paused = not player.paused
                print(f"[relay] {'paused' if player.paused else 'playing'}")
            elif text == "/list":
                print("[relay] " + ", ".join(sequences))
            elif text.startswith("/"):
                print("[relay] commands: /next /seq NAME /pause /list /quit")
            else:
                # guide.py answers each transcript only once, so asking the exact same text
                # twice in a row would be ignored. An invisible zero-width marker keeps a
                # repeated question distinct.
                if state.get("last") == text:
                    state["zw"] = not state.get("zw", False)
                    state["transcript"] = text + ("​" if state["zw"] else "")
                else:
                    state["transcript"] = text
                state["last"] = text
                qa.add("question", text)
                print(f"[relay] asked: {text}  (now playing {player.sequence})")
    except KeyboardInterrupt:
        pass
    print("[relay] bye")
    server.shutdown()


if __name__ == "__main__":
    main()
