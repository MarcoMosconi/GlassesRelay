# laptop/compare.py   —   pip install "transformers>=4.53" torch opencv-python numpy
# Live side-by-side ACTION RECOGNITION: V-JEPA 2 vs non-JEPA baselines.
#
# Every model was fine-tuned on Something-Something v2 and shares the same 174 labels, and every
# round all selected models classify the SAME frames, so the outputs are directly comparable:
#   vjepa2       V-JEPA 2 ViT-L  — self-supervised by predicting masked LATENTS, frozen encoder + attentive probe
#   timesformer  TimeSformer-B   — standard SUPERVISED video transformer (ImageNet init, fully fine-tuned)
#   videomae     VideoMAE-B      — self-supervised by reconstructing masked PIXELS, fully fine-tuned
#
# Usage: python3 compare.py <phone-ip[:port]> [--models vjepa2 timesformer videomae] [--fps 3] [--no-quant]
import argparse, collections, threading, time, warnings
import cv2, numpy as np, torch
from transformers import AutoVideoProcessor, AutoModelForVideoClassification
from record import frames          # reuse the MJPEG parser that's already in record.py

# name -> (repo, frames per clip, overlay color BGR). TimeSformer/VideoMAE need their trained frame count.
MODELS = {
    "vjepa2":      ("facebook/vjepa2-vitl-fpc16-256-ssv2",     8,  (255, 220, 120)),
    "timesformer": ("facebook/timesformer-base-finetuned-ssv2", 8,  (120, 255, 120)),
    "videomae":    ("MCG-NJU/videomae-base-finetuned-ssv2",     16, (120, 180, 255)),
}
TOP_K = 3

ap = argparse.ArgumentParser()
ap.add_argument("phone")
ap.add_argument("--models", nargs="+", choices=MODELS, default=["vjepa2", "timesformer"])
ap.add_argument("--vjepa-frames", type=int, default=8, help="V-JEPA 2 clip length (even, 2..16; 16 = trained)")
ap.add_argument("--fps", type=float, default=3.0, help="frame sampling rate (~3 fps is close to SSv2 training)")
ap.add_argument("--no-quant", action="store_true", help="skip int8 quantization (slower, slightly more accurate)")
args = ap.parse_args()
assert args.vjepa_frames % 2 == 0 and 2 <= args.vjepa_frames <= 16, "--vjepa-frames must be even, 2..16"
n_frames = {m: (args.vjepa_frames if m == "vjepa2" else MODELS[m][1]) for m in args.models}

host = args.phone.removeprefix("http://").split("/")[0]
url = f"http://{host if ':' in host else host + ':8080'}/stream"
clip = collections.deque(maxlen=max(n_frames.values()))  # newest RGB frames, sampled at --fps
latest = {"img": None}
pred = {m: {"top": [], "ms": 0} for m in args.models}
lock = threading.Lock()

def reader():
    last_sample = 0.0
    while True:
        try:
            for hdr, jpeg in frames(url):
                img = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
                if img is None: continue
                latest["img"] = img
                now = time.monotonic()
                if now - last_sample >= 1.0 / args.fps:
                    last_sample = now
                    with lock:
                        clip.append(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        except OSError as e:
            print(f"stream {url}: {e} — retrying in 2s", flush=True)
            time.sleep(2)

def load(name):
    repo = MODELS[name][0]
    processor = AutoVideoProcessor.from_pretrained(repo, token=False)
    model = AutoModelForVideoClassification.from_pretrained(repo, token=False).eval()
    if not args.no_quant:          # ~1.8x faster on CPU
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model = torch.ao.quantization.quantize_dynamic(model, {torch.nn.Linear}, dtype=torch.qint8)
    return processor, model

def predictor():
    loaded = {m: load(m) for m in args.models}
    print("ready: " + ", ".join(f"{m} {n} frames ({n / args.fps:.1f}s)" for m, n in n_frames.items()), flush=True)

    while True:
        with lock:
            snap = list(clip)
        if len(snap) < clip.maxlen:
            time.sleep(0.1); continue
        line = []
        for m, (processor, model) in loaded.items():
            video = torch.from_numpy(np.stack(snap[-n_frames[m]:])).permute(0, 3, 1, 2)   # T,C,H,W
            t0 = time.monotonic()
            with torch.inference_mode():
                logits = model(**processor(video, return_tensors="pt")).logits
            p = logits.softmax(-1)[0].topk(TOP_K)
            pred[m] = {"top": [(float(v), model.config.id2label[int(i)]) for v, i in zip(p.values, p.indices)],
                       "ms": int((time.monotonic() - t0) * 1000)}
            line.append(f"{m} [{pred[m]['ms']} ms] {pred[m]['top'][0][1]} ({pred[m]['top'][0][0]:.0%})")
        print("  |  ".join(line), flush=True)

threading.Thread(target=reader, daemon=True).start()
threading.Thread(target=predictor, daemon=True).start()

FONT = cv2.FONT_HERSHEY_SIMPLEX

def text(img, s, y, color=(255, 255, 255), scale=0.7):
    """Draw s with its baseline at row y, wrapping words that don't fit the width; returns the next row's y.
    scale is relative to a 1000 px wide frame."""
    scale *= img.shape[1] / 1000
    th = max(1, round(scale * 2))
    line_h = int(cv2.getTextSize("Ag", FONT, scale, th)[0][1] * 1.7)
    fits = lambda t: cv2.getTextSize(t, FONT, scale, th)[0][0] <= img.shape[1] - 16
    lines = [""]
    for word in s.split():
        cand = f"{lines[-1]} {word}" if lines[-1] else word
        if fits(cand) or not lines[-1]: lines[-1] = cand
        else: lines.append("   " + word)          # indent continuation lines
    for line in lines:
        for dx, dy in ((-1, -1), (1, -1), (-1, 1), (1, 1)):   # outline: same thickness, so glyphs line up
            cv2.putText(img, line, (8 + dx, y + dy), FONT, scale, (0, 0, 0), th, cv2.LINE_AA)
        cv2.putText(img, line, (8, y), FONT, scale, color, th, cv2.LINE_AA)
        y += line_h
    return y

cv2.namedWindow("Action recognition", cv2.WINDOW_NORMAL)
cv2.resizeWindow("Action recognition", 600, 800)
while True:
    img = latest["img"]
    if img is None:
        time.sleep(0.01); continue
    view = cv2.resize(img, (600, round(img.shape[0] * 600 / img.shape[1])))   # draw text at display size
    u = view.shape[1] / 1000       # 1 unit = 1/1000 of the frame width, so spacing scales with the text
    y = int(70 * u)
    for m in args.models:
        color = MODELS[m][2]
        if not pred[m]["top"]:
            y = text(view, f"{m}: loading model / filling clip...", y, color, 1.3) + int(20 * u); continue
        y = text(view, f"{m}  ({pred[m]['ms']} ms)", y, color, 1.6)
        for p, label in pred[m]["top"]:
            y = text(view, f"{p:.0%} {label}", y, color, 1.25)
        y += int(30 * u)
    cv2.imshow("Action recognition", view)
    if cv2.waitKey(15) == 27: break  # Esc
