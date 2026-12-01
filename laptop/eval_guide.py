#!/usr/bin/env python3
"""Offline evaluation of guide.py (no phone, no glasses, no Qwen needed).

  python eval_guide.py routing                      # question routing + memory search (seconds)
  python eval_guide.py memory /path/to/DAVIS        # V-JEPA memory recorder on DAVIS (minutes)
  python eval_guide.py all /path/to/DAVIS

1. routing: is_memory_question() and MemoryStore.search() on a small hand-labelled set.
2. memory: DAVIS 2017 sequences are replayed with a simulated clock through the REAL
   LiveJepa + MemoryRecorder classes of guide.py. With --pace live, the clock advances by
   the measured V-JEPA inference time (as on the laptop: frames that arrive while V-JEPA is busy
   are never looked at); --pace ideal advances it by 1/jepa_fps. Each sequence = one "visit".
   DAVIS object masks tell which objects every saved frame shows. Compared at the SAME frame
   budget with: timer (evenly spaced frames, like --record-baseline) and random times.

   Metrics: visits covered (share of sequences with >=1 saved frame), first save (seconds
   from the start of a visit to its first saved frame), objects covered (share of annotated
   objects visible, >= --min-area of the image, in >=1 saved frame), plus V-JEPA latency.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
import tempfile
import time

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import guide  # noqa: E402

# ---------------------------------------------------------------------------------------
# 1. Routing and search
# ---------------------------------------------------------------------------------------
MEMORY_Q = [
    "where did I leave my headphones?", "where did i put my keys", "where are my glasses?",
    "where's my phone", "where is my wallet?", "have you seen my charger?", "I can't find my mug",
    "I lost my backpack", "did I leave my laptop in the kitchen?", "when did you last see my pen?",
    "where was the remote", "find my bottle please", "remember where I put the jacket?",
    "do you know where my keys are?", "where have I put my watch?", "I cannot find the cable",
    "where were my earbuds", "where did my phone go?", "any idea where I left the notebook?",
    "help me find my wallet",
]
LIVE_Q = [
    "what is this?", "how many fingers am I holding up?", "what does this label say?",
    "is the stove on?", "what color is this shirt?", "which way is the door?",
    "where is the exit?", "where should I put this box?", "what am I looking at?",
    "read this for me", "is this milk expired?", "where can I sit?", "what's in front of me?",
    "how do I turn this on?", "is there a chair here?", "where is the light switch?",
    "what time does the clock say?", "describe the room", "which button should I press?",
    "is my shoe untied?",
]

# (caption of a saved moment, question, should match?)
SEARCH_CASES = [
    ("black headphones on the bed next to the pillow", "where did I leave my headphones?", True),
    ("black headset on the desk", "where did I leave my headphones?", True),
    ("airpods case on the kitchen counter", "where are my earbuds?", True),
    ("keys on the shelf by the door", "where did I put my keys", True),
    ("keychain hanging on a hook", "where are my keys?", True),
    ("iphone on the sofa armrest", "where's my phone", True),
    ("blue mug on the desk by the laptop", "where is my cup?", True),
    ("brown wallet on the table", "have you seen my purse?", True),
    ("sunglasses on the car seat", "where are my glasses?", True),
    ("backpack under the chair", "I can't find my bag", True),
    ("usb cable plugged in by the bed", "where did I leave my charger?", True),
    ("tv remote on the couch", "where is the controller?", True),
    ("water bottle in the gym bag", "where's my bottle", True),
    ("red pencil on the notebook", "where is my pen?", True),
    ("smartwatch on the nightstand", "where did I leave my watch?", True),
    ("coat on the chair in the hallway", "where did I put my jacket?", True),
    ("television on the wall above the fireplace", "where did I put my phone?", False),
    ("scissors in the drawer", "where are my keys?", False),
    ("notebook and laptop on the desk", "where are my headphones?", False),
    ("plant on the windowsill", "where's my wallet?", False),
    # harder: plural/irregular forms, attribute words, no synonym listed
    ("glasses case on the dresser", "where are my spectacles?", True),
    ("earphones tangled on the floor", "where are my headphones?", True),
    ("passport in the top drawer", "where did I put my passport?", True),
    ("umbrella by the front door", "have you seen my umbrella?", True),
    ("tablet on the bed", "where is my ipad?", True),
    ("sneakers next to the shoe rack", "where are my shoes?", True),
    ("medicine bottle on the bathroom shelf", "where are my pills?", True),
    ("notebook computer on the sofa", "where's my laptop?", True),
]

# Captions of typical saved moments that do NOT show any object asked about above.
DISTRACTORS = [
    "white desk with a monitor and a lamp, office", "kitchen counter with a kettle and a plate",
    "sofa with two cushions, living room", "bed with a grey blanket and a pillow, bedroom",
    "hallway with a door and a coat rack", "bathroom sink with a towel and a mirror",
    "red pencil on the paper notebook", "bookshelf full of books", "dining table with chairs",
    "window with curtains and a plant", "car dashboard and steering wheel", "gym floor with dumbbells",
]


def eval_routing() -> dict:
    print("\n=== 1a. Question routing: is_memory_question() ===")
    tp = sum(guide.is_memory_question(q) for q in MEMORY_Q)
    fp_list = [q for q in LIVE_Q if guide.is_memory_question(q)]
    fn_list = [q for q in MEMORY_Q if not guide.is_memory_question(q)]
    fp = len(fp_list)
    prec = tp / max(tp + fp, 1)
    rec = tp / len(MEMORY_Q)
    acc = (tp + len(LIVE_Q) - fp) / (len(MEMORY_Q) + len(LIVE_Q))
    print(f"memory questions recognised: {tp}/{len(MEMORY_Q)}   live questions wrongly sent to memory: {fp}/{len(LIVE_Q)}")
    print(f"accuracy {acc:.0%}  precision {prec:.0%}  recall {rec:.0%}")
    for q in fn_list:
        print(f"  MISSED (goes to live view): {q!r}")
    for q in fp_list:
        print(f"  WRONGLY ROUTED to memory:   {q!r}")

    print("\n=== 1b. Memory search: MemoryStore.search() caption matching ===")
    hits, errs = 0, []
    with tempfile.TemporaryDirectory() as tmp:
        store = guide.MemoryStore(tmp)
        for caption, question, should in SEARCH_CASES:
            store.moments = [{"id": "x", "time": 0.0, "caption": caption, "frame": ""}]
            _, matched = store.search(question)
            if matched == should:
                hits += 1
            else:
                errs.append((caption, question, should))
    print(f"correct match/no-match: {hits}/{len(SEARCH_CASES)} ({hits / len(SEARCH_CASES):.0%})")
    for caption, question, should in errs:
        print(f"  {'MISSED' if should else 'FALSE MATCH'}: {question!r} vs caption {caption!r}")

    # Ranking: the (oldest) target among newer moments about OTHER objects; it must come first.
    rank_hits, n = 0, 0
    positives = [c for c in SEARCH_CASES if c[2]]
    with tempfile.TemporaryDirectory() as tmp:
        store = guide.MemoryStore(tmp)
        for i, (caption, question, _) in enumerate(positives):
            others = DISTRACTORS
            moments = [{"id": f"d{j}", "time": float(j + 10), "caption": c, "frame": ""} for j, c in enumerate(others)]
            moments.append({"id": "target", "time": 1.0, "caption": caption, "frame": ""})  # oldest
            store.moments = moments
            found, _ = store.search(question, k=4)
            n += 1
            rank_hits += bool(found) and found[0]["id"] == "target"
    print(f"target ranked first among {len(positives)} saved moments: {rank_hits}/{n} ({rank_hits / n:.0%})")
    return {"routing_accuracy": acc, "routing_precision": prec, "routing_recall": rec,
            "search_match_accuracy": hits / len(SEARCH_CASES), "search_top1": rank_hits / n,
            "routing_missed": fn_list, "routing_false": fp_list,
            "search_errors": [list(e) for e in errs]}


# ---------------------------------------------------------------------------------------
# 2. V-JEPA memory on DAVIS
# ---------------------------------------------------------------------------------------
class ReplayBuffer:
    """Stands in for guide.StreamBuffer: frames that have 'arrived' by the simulated time."""

    def __init__(self, frames: list[tuple[float, np.ndarray]]):
        self.all = frames
        self.times = [t for t, _ in frames]
        self.now = 0.0
        self.keep = 12.0

    def _visible(self):
        import bisect
        hi = bisect.bisect_right(self.times, self.now)
        lo = bisect.bisect_left(self.times, self.now - self.keep)
        return self.all[lo:hi]

    def jepa_clip(self, count, interval):
        selected, last = [], None
        for stamp, image in reversed(self._visible()):
            if last is not None and last - stamp < interval:
                continue
            selected.append((stamp, image))
            last = stamp
            if len(selected) == count:
                break
        return list(reversed(selected))

    def sharpest_between(self, start, end):
        items = [f for t, f in self._visible() if start <= t <= end]
        return max(items, key=guide.sharpness).copy() if items else None

    def recent(self, limit=1, min_gap=1.0):
        v = self._visible()
        return [v[-1][1].copy()] if v else []

    def age(self):
        v = self._visible()
        return self.now - v[-1][0] if v else float("inf")


def load_davis(root: str, split: str, max_seqs: int | None, fps: float, seed: int):
    img_root = os.path.join(root, "JPEGImages", "480p")
    split_file = os.path.join(root, "ImageSets", "2017", f"{split}.txt")
    seqs = [s.strip() for s in open(split_file) if s.strip()]
    if max_seqs:
        seqs = random.Random(seed).sample(seqs, min(max_seqs, len(seqs)))
    frames, log, visits = [], [], []
    t = 0.0
    for seq in seqs:
        names = sorted(f[:-4] for f in os.listdir(os.path.join(img_root, seq)) if f.endswith(".jpg"))
        start = t
        for name in names:
            img = cv2.imread(os.path.join(img_root, seq, name + ".jpg"))
            frames.append((t, img))
            log.append((t, seq, name))
            t += 1.0 / fps
        visits.append({"sequence": seq, "start": start, "end": t})
    return frames, log, visits


def objects_in(root, seq, frame, min_area, cache={}):
    key = (seq, frame)
    if key not in cache:
        from PIL import Image
        path = os.path.join(root, "Annotations", "480p", seq, frame + ".png")
        if not os.path.exists(path):
            cache[key] = frozenset()
        else:
            m = np.array(Image.open(path))
            vals, counts = np.unique(m, return_counts=True)
            cache[key] = frozenset((seq, int(v)) for v, c in zip(vals, counts)
                                   if v not in (0, 255) and c / m.size >= min_area)
    return cache[key]


def score(times, log, visits, root, min_area, all_objects):
    import bisect
    log_t = [r[0] for r in log]
    covered, delays, seen = set(), [], set()
    for t in sorted(times):
        i = bisect.bisect_right(log_t, t) - 1
        if i < 0:
            continue
        _, seq, frame = log[i]
        seen |= objects_in(root, seq, frame, min_area)
        for vi, v in enumerate(visits):
            if v["start"] <= t < v["end"]:
                if vi not in covered:
                    covered.add(vi)
                    delays.append(t - v["start"])
                break
    return {"n": len(times), "visits": len(covered) / len(visits),
            "delay": float(np.mean(delays)) if delays else float("nan"),
            "objects": len(seen & all_objects) / max(len(all_objects), 1)}


def eval_memory(args) -> dict:
    print(f"\n=== 2. V-JEPA memory recorder on DAVIS ({args.split}, video at {args.fps:g} fps, pace={args.pace}) ===")
    frames, log, visits = load_davis(args.davis, args.split, args.max_seqs, args.fps, args.seed)
    all_objects = set()
    for _, seq, name in log:
        all_objects |= objects_in(args.davis, seq, name, args.min_area)
    total = frames[-1][0]
    print(f"{len(visits)} sequences, {len(frames)} frames, {total / 60:.1f} min of simulated video, "
          f"{len(all_objects)} annotated objects")

    buf = ReplayBuffer(frames)
    jepa = guide.LiveJepa(buf, device="cpu")
    t0 = time.monotonic()
    jepa._load()
    print(f"V-JEPA loaded in {time.monotonic() - t0:.0f} s")

    tmp = tempfile.mkdtemp(prefix="eval_memory_")
    store = guide.MemoryStore(tmp)
    rec = guide.MemoryRecorder(store, buf, action_confidence=args.action_confidence,
                               novelty_cooldown=args.novelty_cooldown, verbose=False)
    latencies, labels = [], {}
    previous = None
    wall0 = time.monotonic()
    while buf.now <= total + 2:
        clip = buf.jepa_clip(jepa.ctx, 1.0 / jepa.fps)
        stamps = tuple(t for t, _ in clip)
        if len(clip) < jepa.ctx or stamps == previous:
            buf.now += 0.15
            continue
        previous = stamps
        started = time.monotonic()
        hidden, now_logits, _ = jepa._infer([f for _, f in clip])
        ms = (time.monotonic() - started) * 1000
        latencies.append(ms)
        top = jepa._top(now_logits)
        if top:
            labels[top[0][0]] = labels.get(top[0][0], 0) + 1
        rec.on_result({"frame_time": stamps[-1], "now": top, "next": None,
                       "embedding": hidden[0].float().mean(0).cpu().numpy()})
        buf.now += ms / 1000 if args.pace == "live" else 1.0 / jepa.fps
        if len(latencies) % 25 == 0:
            print(f"  sim {buf.now:6.1f}/{total:.0f} s  inferences {len(latencies)}  saved {len(store)}  "
                  f"wall {time.monotonic() - wall0:.0f} s", flush=True)
    rec._flush(float("inf"))

    jepa_times = [m["time"] for m in store.moments]
    n = len(jepa_times)
    rng = random.Random(args.seed)
    methods = {
        "vjepa": jepa_times,
        "timer": list(np.linspace(0, total, n + 2)[1:-1]) if n else [],
        "random": sorted(rng.uniform(0, total) for _ in range(n)),
        "timer_5s": list(np.arange(5.0, total, 5.0)),  # guide's --record-baseline, unthinned
    }
    rand_runs = []
    for s in range(20):
        r = random.Random(s)
        rand_runs.append(score(sorted(r.uniform(0, total) for _ in range(n)),
                               log, visits, args.davis, args.min_area, all_objects))
    results = {k: score(v, log, visits, args.davis, args.min_area, all_objects) for k, v in methods.items()}
    results["random"] = {"n": n, **{m: float(np.nanmean([r[m] for r in rand_runs])) for m in ("visits", "delay", "objects")}}

    print(f"\nV-JEPA saved {n} moments ({n / (total / 60):.1f}/min); triggers: "
          f"{ {k: sum(m['trigger'] == k for m in store.moments) for k in ('action', 'novelty')} }")
    lat = np.array(latencies)
    print(f"V-JEPA latency on CPU: median {np.median(lat):.0f} ms, p90 {np.percentile(lat, 90):.0f} ms "
          f"({len(lat)} clips, {1000 / np.median(lat):.1f} analyses/s)")
    print(f"\n{'method':<9}{'frames':>7}{'visits covered':>16}{'first save':>12}{'objects covered':>17}")
    for k, r in results.items():
        print(f"{k:<9}{r['n']:>7}{r['visits']:>16.0%}{r['delay']:>11.1f}s{r['objects']:>17.0%}")
    print("(random = mean of 20 draws; timer_5s = guide's --record-baseline, NOT budget-matched)")
    print("\nMost frequent V-JEPA top-1 labels:")
    for lab, c in sorted(labels.items(), key=lambda x: -x[1])[:8]:
        print(f"  {c:4d}  {lab}")
    print(f"Saved moments: {tmp}")
    return {"memory": results, "latency_ms_median": float(np.median(lat)),
            "latency_ms_p90": float(np.percentile(lat, 90)), "n_sequences": len(visits),
            "sim_minutes": total / 60, "triggers": {k: sum(m['trigger'] == k for m in store.moments)
                                                     for k in ('action', 'novelty')},
            "top_labels": sorted(labels.items(), key=lambda x: -x[1])[:8], "moments_dir": tmp}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("what", choices=("routing", "memory", "all"))
    p.add_argument("davis", nargs="?", help="DAVIS 2017 folder (with JPEGImages/ and Annotations/)")
    p.add_argument("--split", default="val")
    p.add_argument("--max-seqs", type=int, default=None, help="random subset of sequences (faster)")
    p.add_argument("--fps", type=float, default=10.0, help="playback rate of the DAVIS frames")
    p.add_argument("--pace", choices=("live", "ideal"), default="live")
    p.add_argument("--min-area", type=float, default=0.005)
    p.add_argument("--action-confidence", type=float, default=0.3)
    p.add_argument("--novelty-cooldown", type=float, default=10.0)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--json", default=None, help="also write the results here")
    args = p.parse_args()
    out = {}
    if args.what in ("routing", "all"):
        out.update(eval_routing())
    if args.what in ("memory", "all"):
        if not args.davis:
            p.error("memory evaluation needs the DAVIS folder")
        out.update(eval_memory(args))
    if args.json:
        with open(args.json, "w") as fh:
            json.dump(out, fh, indent=2, default=str)


if __name__ == "__main__":
    main()
