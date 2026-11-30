#!/usr/bin/env python3
"""Score the glasses memory on DAVIS automatically, using DAVIS's object masks.

After a run with davis_relay.py + guide.py --record-baseline:

  python davis_eval.py C:\\path\\to\\DAVIS

Each played sequence counts as one "visit" to a place, and each annotated DAVIS object
as one thing you might later look for. Every saved moment is matched (by time, via
playback_log.csv) to the DAVIS frame that was on screen, and its masks say which
objects that frame shows. No Qwen is needed, so the scores are objective.

Methods compared with the same frame budget:
  vjepa   moments saved by V-JEPA (action + new-view triggers), from memory/
  timer   the --record-baseline frames from memory_timer/, thinned to the same number
Optionally --random adds a third method: the same number of frames at random times.

Metrics:
  visits covered   share of sequence playthroughs with at least one saved frame
  first save       mean seconds from the start of a visit to its first saved frame
  objects covered  share of annotated objects (sequence, object id) visible, with at
                   least --min-area of the image, in at least one saved frame
"""
from __future__ import annotations

import argparse
import bisect
import csv
import os
import random

import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # find guide.py next to this file
from guide import MemoryStore


def read_log(path: str) -> list[tuple[float, str, str]]:
    rows = []
    with open(path, encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            try:
                rows.append((float(r["epoch"]), r["sequence"], r["frame"]))
            except (KeyError, ValueError):
                continue
    rows.sort()
    return rows


def visits_of(log: list[tuple[float, str, str]], gap: float = 2.0) -> list[dict]:
    """Contiguous runs of one sequence = one visit (a new run starts on change or a pause)."""
    visits = []
    for t, seq, frame in log:
        if visits and visits[-1]["sequence"] == seq and t - visits[-1]["end"] <= gap \
                and frame >= visits[-1]["last_frame"]:
            visits[-1]["end"], visits[-1]["last_frame"] = t, frame
            visits[-1]["frames"].add(frame)
        else:
            visits.append({"sequence": seq, "start": t, "end": t, "last_frame": frame, "frames": {frame}})
    return visits


class Masks:
    """Object ids visible in a DAVIS frame, from Annotations/<res>/<seq>/<frame>.png."""

    def __init__(self, root: str, resolution: str, min_area: float):
        self.dir = os.path.join(root, "Annotations", resolution)
        self.min_area = min_area
        self.cache: dict[tuple[str, str], frozenset] = {}
        self.missing = 0
        if not os.path.isdir(self.dir):
            raise SystemExit(f"Can't find {self.dir}; object scores need the DAVIS annotations.")

    def objects(self, seq: str, frame: str) -> frozenset:
        key = (seq, frame)
        if key not in self.cache:
            path = os.path.join(self.dir, seq, frame + ".png")
            if not os.path.exists(path):
                self.missing += 1
                self.cache[key] = frozenset()
            else:
                from PIL import Image
                mask = np.array(Image.open(path))  # palette PNG: values are object ids
                if mask.ndim == 3:  # saved as RGB: treat each colour as an object
                    flat = mask.reshape(-1, mask.shape[-1])
                    colours, counts = np.unique(flat, axis=0, return_counts=True)
                    ids = [hash(tuple(c)) for c, n in zip(colours, counts)
                           if tuple(c) != (0, 0, 0) and n / flat.shape[0] >= self.min_area]
                else:
                    values, counts = np.unique(mask, return_counts=True)
                    ids = [int(v) for v, n in zip(values, counts)
                           if v not in (0, 255) and n / mask.size >= self.min_area]
                self.cache[key] = frozenset(ids)
        return self.cache[key]


def locate(log: list[tuple[float, str, str]], times: list[float], t: float, tolerance: float = 1.0):
    """The (sequence, frame) on screen at time t, or None if nothing was playing."""
    i = bisect.bisect_right(times, t) - 1
    if i < 0 or t - times[i] > tolerance:
        return None
    return log[i][1], log[i][2]


def evenly(moments: list[dict], n: int) -> list[dict]:
    if n >= len(moments):
        return list(moments)
    if n <= 0:
        return []
    idx = np.unique(np.linspace(0, len(moments) - 1, n).round().astype(int))
    return [moments[i] for i in idx]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("davis", help="DAVIS folder (with Annotations/)")
    parser.add_argument("--resolution", default="480p")
    parser.add_argument("--log", default="playback_log.csv", help="written by davis_relay.py")
    parser.add_argument("--memory", default="memory")
    parser.add_argument("--timer", default=None, help="default: <memory>_timer")
    parser.add_argument("--min-area", type=float, default=0.005,
                        help="an object counts as visible if it covers at least this share of the image")
    parser.add_argument("--random", action="store_true", help="also score frames saved at random times")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    log = read_log(args.log)
    if not log:
        raise SystemExit(f"{args.log} is empty or missing; run davis_relay.py first.")
    times = [r[0] for r in log]
    jepa_store = MemoryStore(args.memory)
    timer_store = MemoryStore(args.timer or args.memory.rstrip("/\\") + "_timer")

    start, end = log[0][0], log[-1][0]
    if len(timer_store):
        t_times = [m["time"] for m in timer_store.moments]
        start, end = max(start, min(t_times) - 5), min(end, max(t_times) + 5)
    in_span = lambda ms: sorted((m for m in ms if start <= m["time"] <= end), key=lambda m: m["time"])
    jepa = in_span(jepa_store.moments)
    methods = {"vjepa": jepa}
    if len(timer_store):
        methods["timer"] = evenly(in_span(timer_store.moments), len(jepa))
    else:
        print("(no timer baseline found; run guide.py with --record-baseline to compare against one)")
    if args.random:
        rng = random.Random(args.seed)
        methods["random"] = [{"time": t, "id": f"random-{i}", "trigger": "random"}
                             for i, t in enumerate(sorted(rng.uniform(start, end) for _ in range(len(jepa))))]

    log_span = [r for r in log if start <= r[0] <= end]
    visits = visits_of(log_span)
    masks = Masks(args.davis, args.resolution, args.min_area)
    all_objects = set()
    for v in visits:
        for frame in v["frames"]:
            all_objects |= {(v["sequence"], o) for o in masks.objects(v["sequence"], frame)}

    minutes = (end - start) / 60
    print(f"Scored span: {minutes:.1f} min, {len(visits)} visits to {len({v['sequence'] for v in visits})} "
          f"sequences, {len(all_objects)} annotated objects.")
    print(f"Frame budget: {len(jepa)} frames per method ({len(jepa) / max(minutes, 1e-9):.1f}/min); "
          f"timer saved {len(in_span(timer_store.moments))} before thinning.\n")
    if not jepa:
        raise SystemExit("V-JEPA saved no moments in this span. Was guide.py running with V-JEPA on?")

    out_rows, results = [], {}
    for name, moments in methods.items():
        covered_visits, first_delays, seen_objects = set(), [], set()
        for m in moments:
            where = locate(log, times, m["time"])
            objs = set()
            if where:
                seq, frame = where
                objs = {(seq, o) for o in masks.objects(seq, frame)}
                seen_objects |= objs
                for vi, v in enumerate(visits):
                    if v["sequence"] == seq and v["start"] - 0.5 <= m["time"] <= v["end"] + 0.5:
                        if vi not in covered_visits:
                            covered_visits.add(vi)
                            first_delays.append(max(0.0, m["time"] - v["start"]))
                        break
            out_rows.append({"method": name, "time": f"{m['time']:.3f}", "trigger": m.get("trigger", ""),
                             "sequence": where[0] if where else "", "frame": where[1] if where else "",
                             "objects": len(objs), "moment_id": m.get("id", "")})
        results[name] = {
            "visits": len(covered_visits) / max(len(visits), 1),
            "delay": float(np.mean(first_delays)) if first_delays else float("nan"),
            "objects": len(seen_objects & all_objects) / max(len(all_objects), 1),
            "n": len(moments),
        }

    print(f"{'method':<8} {'frames':>6} {'visits covered':>15} {'first save':>11} {'objects covered':>16}")
    for name, r in results.items():
        print(f"{name:<8} {r['n']:>6} {r['visits']:>15.0%} {r['delay']:>10.1f}s {r['objects']:>16.0%}")
    if "vjepa" in results:
        triggers = {}
        for m in jepa:
            triggers[m.get("trigger")] = triggers.get(m.get("trigger"), 0) + 1
        print(f"\nV-JEPA moments by trigger: {triggers}")
    if masks.missing:
        print(f"({masks.missing} frames had no annotation PNG and count as showing no objects)")
    out = os.path.join(args.memory, "davis_eval.csv")
    with open(out, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(out_rows[0]))
        writer.writeheader()
        writer.writerows(out_rows)
    print(f"Per-frame details: {out}")


if __name__ == "__main__":
    main()
