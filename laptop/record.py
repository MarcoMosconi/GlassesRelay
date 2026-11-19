#!/usr/bin/env python3
"""
Record the live feed from the Glasses Relay phone app on your laptop.

Watching only needs a browser (open the address the phone app shows).
This script is for when you also want the data saved:

    python3 record.py 192.168.1.42            # saves to ./glasses_<date>_<time>/
    python3 record.py 192.168.1.42 --mp4      # also builds an .mp4 at the end (needs ffmpeg)
    python3 record.py 192.168.1.42 --seconds 60

Each frame is saved as a JPEG, and frames.csv records for every frame:
    file, frame_seq, glasses_pts_us, phone_time_ms, laptop_time_ms

Standard library only; works on Windows, macOS and Linux. Stop with Ctrl+C.
"""
import argparse
import csv
import datetime as dt
import os
import shutil
import subprocess
import sys
import time
import urllib.request


def frames(url, timeout=10):
    """Yield (headers, jpeg_bytes) from an MJPEG multipart stream."""
    resp = urllib.request.urlopen(url, timeout=timeout)
    ctype = resp.headers.get("Content-Type", "")
    if "boundary=" not in ctype:
        raise RuntimeError(f"Unexpected response type: {ctype!r}")
    boundary = ("--" + ctype.split("boundary=")[1].strip().strip('"')).encode()
    while True:
        line = resp.readline()
        if not line:
            return  # stream closed
        if not line.strip().startswith(boundary):
            continue
        headers = {}
        while True:
            h = resp.readline()
            if not h or h in (b"\r\n", b"\n"):
                break
            k, _, v = h.decode("latin-1").partition(":")
            headers[k.strip().lower()] = v.strip()
        n = int(headers.get("content-length", "0"))
        if n <= 0:
            continue
        data = resp.read(n)
        if len(data) < n:
            return
        yield headers, data


def build_mp4(folder, fps):
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        print("ffmpeg not found; skipping .mp4 (frames are saved as JPEGs).")
        return
    out = folder.rstrip("/\\") + ".mp4"
    cmd = [ffmpeg, "-y", "-loglevel", "error", "-framerate", f"{fps:.2f}",
           "-i", os.path.join(folder, "frame_%06d.jpg"),
           "-c:v", "libx264", "-pix_fmt", "yuv420p", "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2", out]
    print("Building", out, "…")
    if subprocess.run(cmd).returncode == 0:
        print("Saved", out)


def main():
    ap = argparse.ArgumentParser(description="Record the Ray-Ban Meta feed from the Glasses Relay app.")
    ap.add_argument("phone", help="phone IP (as shown in the app), e.g. 192.168.1.42, or a full URL")
    ap.add_argument("--port", type=int, default=8080)
    ap.add_argument("--out", help="output folder (default: glasses_<timestamp>)")
    ap.add_argument("--seconds", type=float, help="stop after this many seconds")
    ap.add_argument("--mp4", action="store_true", help="also build an .mp4 when done (needs ffmpeg)")
    args = ap.parse_args()

    base = args.phone if args.phone.startswith("http") else f"http://{args.phone}:{args.port}"
    url = base.rstrip("/") + "/stream"
    folder = args.out or "glasses_" + dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    os.makedirs(folder, exist_ok=True)

    print(f"Connecting to {url}")
    count, start, last_report = 0, None, time.time()
    with open(os.path.join(folder, "frames.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["file", "frame_seq", "glasses_pts_us", "phone_time_ms", "laptop_time_ms"])
        try:
            while True:
                try:
                    for headers, jpeg in frames(url):
                        now = time.time()
                        start = start or now
                        count += 1
                        name = f"frame_{count:06d}.jpg"
                        with open(os.path.join(folder, name), "wb") as img:
                            img.write(jpeg)
                        w.writerow([name, headers.get("x-frame-seq", ""), headers.get("x-glasses-pts-us", ""),
                                    headers.get("x-phone-time-ms", ""), int(now * 1000)])
                        if now - last_report >= 1:
                            fps = count / max(now - start, 1e-6)
                            print(f"\r{count} frames · {fps:.1f} fps avg · {len(jpeg)//1024} KB/frame   ", end="", flush=True)
                            last_report = now
                            f.flush()
                        if args.seconds and now - start >= args.seconds:
                            raise KeyboardInterrupt
                    print("\nStream ended; reconnecting in 2 s…")
                except (OSError, RuntimeError) as e:
                    print(f"\nCan't reach the phone ({e}); retrying in 2 s… (Ctrl+C to quit)")
                time.sleep(2)
        except KeyboardInterrupt:
            pass

    print(f"\nSaved {count} frames to {folder}/")
    if args.mp4 and count > 1 and start:
        build_mp4(folder, count / max(time.time() - start, 1e-6))


if __name__ == "__main__":
    sys.exit(main())
