# laptop/vjepa.py   —   pip install "transformers>=4.53" torch opencv-python numpy
# Live action RECOGNITION with V-JEPA 2.
#
# The frozen V-JEPA 2 encoder sees the last N frames from the phone stream and the attentive
# read-out trained on Something-Something v2 classifies the action you're doing (174 classes).
#
# Usage: python3 vjepa.py <phone-ip[:port]> [--frames 8] [--fps 3] [--no-quant]
import argparse, collections, threading, time, warnings
import cv2, numpy as np, torch
from transformers import AutoVideoProcessor, AutoModelForVideoClassification
from record import frames          # reuse the MJPEG parser that's already in record.py

REPO = "facebook/vjepa2-vitl-fpc16-256-ssv2"
TUBELET = 2                        # V-JEPA groups 2 frames into one token "tubelet"
TOP_K = 3

ap = argparse.ArgumentParser()
ap.add_argument("phone")
ap.add_argument("--frames", type=int, default=8, help="frames per clip (even, 2..16). 16 matches SSv2 "
                "training and is most accurate; fewer = faster")
ap.add_argument("--fps", type=float, default=3.0, help="frame sampling rate (~3 fps is close to SSv2 training)")
ap.add_argument("--no-quant", action="store_true", help="skip int8 quantization (slower, slightly more accurate)")
args = ap.parse_args()
assert args.frames % TUBELET == 0 and 2 <= args.frames <= 16, "--frames must be even and between 2 and 16"

host = args.phone.removeprefix("http://").split("/")[0]
url = f"http://{host if ':' in host else host + ':8080'}/stream"
clip = collections.deque(maxlen=args.frames)  # newest RGB frames, sampled at --fps
latest = {"img": None}
pred = {"top": [], "ms": 0}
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

def predictor():
    processor = AutoVideoProcessor.from_pretrained(REPO, token=False)
    model = AutoModelForVideoClassification.from_pretrained(REPO, token=False).eval()
    if not args.no_quant:          # ~1.8x faster on CPU, same top-1 in our tests
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model = torch.ao.quantization.quantize_dynamic(model, {torch.nn.Linear}, dtype=torch.qint8)
    print(f"ready: {args.frames} frames @ {args.fps:g} fps = {args.frames / args.fps:.1f}s per clip", flush=True)

    while True:
        with lock:
            snap = list(clip)
        if len(snap) < args.frames:
            time.sleep(0.1); continue
        video = torch.from_numpy(np.stack(snap)).permute(0, 3, 1, 2)   # T,C,H,W
        t0 = time.monotonic()
        with torch.inference_mode():
            x = processor(video, return_tensors="pt")["pixel_values_videos"]
            logits = model(pixel_values_videos=x).logits
        p = logits.softmax(-1)[0].topk(TOP_K)
        pred.update(top=[(float(v), model.config.id2label[int(i)]) for v, i in zip(p.values, p.indices)],
                    ms=int((time.monotonic() - t0) * 1000))
        print(f"[{pred['ms']} ms] {pred['top'][0][1]} ({pred['top'][0][0]:.0%})", flush=True)

threading.Thread(target=reader, daemon=True).start()
threading.Thread(target=predictor, daemon=True).start()

def text(img, s, y, color=(255, 255, 255), scale=0.8):
    cv2.putText(img, s, (12, y), cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), 5, cv2.LINE_AA)
    cv2.putText(img, s, (12, y), cv2.FONT_HERSHEY_SIMPLEX, scale, color, 2, cv2.LINE_AA)

cv2.namedWindow("V-JEPA 2", cv2.WINDOW_NORMAL)
cv2.resizeWindow("V-JEPA 2", 600, 800)
while True:
    img = latest["img"]
    if img is None:
        time.sleep(0.01); continue
    view = img.copy()
    if not pred["top"]:
        text(view, "loading model / filling clip...", 40)
    else:
        y = 40
        for p, label in pred["top"]:
            text(view, f"{p:.0%} {label}", y, (255, 220, 120)); y += 34
        y += 10; text(view, f"inference {pred['ms']} ms", y, scale=0.6)
    cv2.imshow("V-JEPA 2", view)
    if cv2.waitKey(15) == 27: break  # Esc
