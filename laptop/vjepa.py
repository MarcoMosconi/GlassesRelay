# laptop/vjepa.py   —   pip install "transformers>=4.53" torch opencv-python numpy
# Live action ANTICIPATION with V-JEPA 2.
#
# The encoder sees only the last CTX real frames; V-JEPA's predictor (its world model) then imagines
# the latent tokens of the following frames, and the Something-Something v2 head classifies:
#   NOW  = the real frames you just did
#   NEXT = the imagined future window, i.e. what the model expects you to do in the next few seconds
# A prediction is only useful if its future window is still ahead of the clock when it's ready, so
# the overlay shows how many seconds of the predicted window are left ("+1.2s ahead").
#
# Usage: python3 vjepa.py <phone-ip> [--ctx 6] [--fps 3] [--no-quant]
import argparse, collections, threading, time, warnings
import cv2, numpy as np, torch
from transformers import AutoVideoProcessor, AutoModelForVideoClassification
from record import frames          # reuse the MJPEG parser that's already in record.py

REPO = "facebook/vjepa2-vitl-fpc16-256-ssv2"
CLIP_LEN = 16                      # frames per clip the SSv2 head was trained on
TUBELET = 2                        # V-JEPA groups 2 frames into one token "tubelet"
TOP_K = 3

ap = argparse.ArgumentParser()
ap.add_argument("phone")
ap.add_argument("--ctx", type=int, default=6, help="real frames given to the encoder (even, 2..14); "
                "the remaining 16-ctx frames are predicted. Fewer = faster and further ahead, less context")
ap.add_argument("--fps", type=float, default=3.0, help="frame sampling rate (~3 fps is close to SSv2 training)")
ap.add_argument("--no-quant", action="store_true", help="skip int8 quantization (slower, slightly more accurate)")
args = ap.parse_args()
assert args.ctx % TUBELET == 0 and 2 <= args.ctx < CLIP_LEN, "--ctx must be even and between 2 and 14"
FUT = CLIP_LEN - args.ctx
HORIZON = FUT / args.fps           # seconds of future the predictor fills in

url = f"http://{args.phone}:8080/stream"
clip = collections.deque(maxlen=args.ctx)    # (capture_time, rgb) of the newest real frames
latest = {"img": None}
pred = {"now": [], "next": [], "until": 0.0, "ms": 0}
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
                        clip.append((now, cv2.cvtColor(img, cv2.COLOR_BGR2RGB)))
        except OSError:
            time.sleep(2)

def topk(model, logits):
    p = logits.softmax(-1)[0].topk(TOP_K)
    return [(float(v), model.config.id2label[int(i)]) for v, i in zip(p.values, p.indices)]

def predictor():
    processor = AutoVideoProcessor.from_pretrained(REPO, token=False)
    model = AutoModelForVideoClassification.from_pretrained(REPO, token=False).eval()
    if not args.no_quant:          # ~1.8x faster on CPU, same top-1 in our tests
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model = torch.ao.quantization.quantize_dynamic(model, {torch.nn.Linear}, dtype=torch.qint8)
    enc, wm = model.vjepa2.encoder, model.vjepa2.predictor
    tokens_per_tubelet = (model.config.crop_size // model.config.patch_size) ** 2
    n_ctx = args.ctx // TUBELET * tokens_per_tubelet
    n_all = CLIP_LEN // TUBELET * tokens_per_tubelet
    ctx_mask = [torch.arange(n_ctx).unsqueeze(0)]
    fut_mask = [torch.arange(n_ctx, n_all).unsqueeze(0)]   # token positions of the future frames
    print(f"ready: {args.ctx} real frames -> predicting {FUT} frames = {HORIZON:.1f}s ahead", flush=True)

    while True:
        with lock:
            snap = list(clip)
        if len(snap) < args.ctx:
            time.sleep(0.1); continue
        t_last = snap[-1][0]
        video = torch.from_numpy(np.stack([f for _, f in snap])).permute(0, 3, 1, 2)   # T,C,H,W
        t0 = time.monotonic()
        with torch.inference_mode():
            x = processor(video, return_tensors="pt")["pixel_values_videos"]
            h = enc(pixel_values_videos=x).last_hidden_state                       # real past
            fut = wm(encoder_hidden_states=h, context_mask=ctx_mask, target_mask=fut_mask).last_hidden_state
            now_l = model.classifier(model.pooler(h))                              # what you're doing
            next_l = model.classifier(model.pooler(fut))                           # what comes next
        pred.update(now=topk(model, now_l), next=topk(model, next_l),
                    until=t_last + HORIZON, ms=int((time.monotonic() - t0) * 1000))
        ahead = pred["until"] - time.monotonic()
        print(f"[{pred['ms']} ms, {ahead:+.1f}s ahead] NOW {pred['now'][0][1]}  ->  NEXT {pred['next'][0][1]}",
              flush=True)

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
    if not pred["next"]:
        text(view, "loading model / filling clip...", 40)
    else:
        ahead = pred["until"] - time.monotonic()
        fresh = ahead > 0
        y = 40
        text(view, f"NEXT ({ahead:+.1f}s ahead)" if fresh else "NEXT (stale, waiting...)", y,
             (80, 255, 80) if fresh else (150, 150, 150))
        for p, label in pred["next"]:
            y += 34; text(view, f"{p:.0%} {label}", y, (80, 255, 80) if fresh else (150, 150, 150))
        y += 50; text(view, "NOW", y, (255, 220, 120))
        for p, label in pred["now"]:
            y += 34; text(view, f"{p:.0%} {label}", y, (255, 220, 120))
        y += 44; text(view, f"inference {pred['ms']} ms", y, scale=0.6)
    cv2.imshow("V-JEPA 2", view)
    if cv2.waitKey(15) == 27: break  # Esc
