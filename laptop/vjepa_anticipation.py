# laptop/vjepa_anticipation.py   —   pip install "transformers>=4.53" torch opencv-python numpy
# Live action ANTICIPATION with V-JEPA 2 (CPU int8 or CUDA bf16/fp16).
#
# The encoder sees only the last CTX real frames; V-JEPA's predictor (its world model) then imagines
# the latent tokens of the following frames, and the Something-Something v2 head classifies:
#   NOW  = the real frames you just did
#   NEXT = the imagined future window, i.e. what the model expects you to do in the next few seconds
#
# Usage: python3 vjepa_anticipation.py <phone-ip> [--ctx 6] [--fps 3] [--device auto|cuda|cpu] [--no-quant]
import argparse, collections, threading, time, traceback, warnings
import cv2, numpy as np, torch
from transformers import AutoVideoProcessor, AutoModelForVideoClassification
from record import frames          # your existing MJPEG parser from record.py


REPO = "facebook/vjepa2-vitl-fpc16-256-ssv2"
CLIP_LEN = 16                      # frames per clip the SSv2 head was trained on
TUBELET = 2                        # V-JEPA groups 2 frames into one token "tubelet"
TOP_K = 3


ap = argparse.ArgumentParser()
ap.add_argument("phone")
ap.add_argument("--ctx", type=int, default=6, help="real frames given to the encoder (even, 2..14); "
                "the remaining 16-ctx frames are predicted. Fewer = faster and further ahead, less context")
ap.add_argument("--fps", type=float, default=3.0, help="frame sampling rate (~3 fps is close to SSv2 training)")
ap.add_argument("--no-quant", action="store_true",
                help="CPU only: skip int8 quantization (slower, slightly more accurate)")
ap.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto",
                help="auto = CUDA if available, else CPU")
args = ap.parse_args()
assert args.ctx % TUBELET == 0 and 2 <= args.ctx < CLIP_LEN, "--ctx must be even and between 2 and 14"
FUT = CLIP_LEN - args.ctx
HORIZON = FUT / args.fps           # seconds of future the predictor fills in


if args.device == "cuda" and not torch.cuda.is_available():
    raise SystemExit("--device cuda requested but CUDA is not available")
USE_CUDA = args.device == "cuda" or (args.device == "auto" and torch.cuda.is_available())
DEVICE = torch.device("cuda" if USE_CUDA else "cpu")
if USE_CUDA:
    DTYPE = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
else:
    DTYPE = torch.float32


url = f"http://{args.phone}:8080/stream"
clip = collections.deque(maxlen=args.ctx)    # (capture_time, rgb) of the newest real frames
latest = {"img": None}
result = {"v": None}                         # atomic snapshot: (now, next, until, ms)
status = {"msg": "starting..."}
lock = threading.Lock()


def reader():
    last_sample = 0.0
    while True:
        try:
            status["msg"] = "connecting to phone..."
            for hdr, jpeg in frames(url):
                img = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
                if img is None: continue
                if status["msg"].startswith("connecting"): status["msg"] = ""
                latest["img"] = img
                now = time.monotonic()
                if now - last_sample >= 1.0 / args.fps:
                    last_sample = now
                    with lock:
                        clip.append((now, cv2.cvtColor(img, cv2.COLOR_BGR2RGB)))
        except Exception as e:                  # any stream problem: reconnect
            status["msg"] = f"stream error: {type(e).__name__}"
            print(f"stream error: {type(e).__name__}: {e}", flush=True)
            time.sleep(2)


def topk(model, logits):
    p = logits.float().softmax(-1)[0].topk(TOP_K)
    return [(float(v), model.config.id2label[int(i)]) for v, i in zip(p.values.cpu(), p.indices.cpu())]


def predictor():
    try:
        status["msg"] = "loading model..."
        processor = AutoVideoProcessor.from_pretrained(REPO, token=False)
        model = AutoModelForVideoClassification.from_pretrained(REPO, token=False).eval()
        if DEVICE.type == "cpu":
            if not args.no_quant:      # ~1.8x faster on CPU, same top-1 in our tests
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    model = torch.ao.quantization.quantize_dynamic(model, {torch.nn.Linear}, dtype=torch.qint8)
        else:
            model = model.to(DEVICE, dtype=DTYPE)
        enc, wm = model.vjepa2.encoder, model.vjepa2.predictor
        tokens_per_tubelet = (model.config.crop_size // model.config.patch_size) ** 2
        n_ctx = args.ctx // TUBELET * tokens_per_tubelet
        n_all = CLIP_LEN // TUBELET * tokens_per_tubelet
        ctx_mask = [torch.arange(n_ctx, device=DEVICE).unsqueeze(0)]
        fut_mask = [torch.arange(n_ctx, n_all, device=DEVICE).unsqueeze(0)]   # token positions of the future frames

        def sync():
            if DEVICE.type == "cuda": torch.cuda.synchronize()

        def run(video):
            x = processor(video, return_tensors="pt")["pixel_values_videos"].to(DEVICE, dtype=DTYPE)
            h = enc(pixel_values_videos=x).last_hidden_state                       # real past
            fut = wm(encoder_hidden_states=h, context_mask=ctx_mask, target_mask=fut_mask).last_hidden_state
            if DEVICE.type == "cuda" and not (torch.isfinite(h).all() and torch.isfinite(fut).all()):
                print("WARNING: non-finite activations; try --device cpu or set DTYPE=torch.float32", flush=True)
            return model.classifier(model.pooler(h)), model.classifier(model.pooler(fut))

        if DEVICE.type == "cuda":      # warmup so the first real timing isn't inflated
            status["msg"] = "warming up GPU..."
            with torch.inference_mode():
                run(torch.randint(0, 255, (args.ctx, 3, 256, 256), dtype=torch.uint8))
            sync()
        status["msg"] = ""
        print(f"ready on {DEVICE} ({str(DTYPE).replace('torch.', '')}): {args.ctx} real frames -> "
              f"predicting {FUT} frames = {HORIZON:.1f}s ahead", flush=True)
    except Exception:
        traceback.print_exc()
        status["msg"] = "model load failed - see terminal"
        return

    while True:
        try:
            with lock:
                snap = list(clip)
            if len(snap) < args.ctx:
                time.sleep(0.1); continue
            t_last = snap[-1][0]
            video = torch.from_numpy(np.stack([f for _, f in snap])).permute(0, 3, 1, 2)   # T,C,H,W
            t0 = time.monotonic()
            with torch.inference_mode():
                now_l, next_l = run(video)
            sync()
            ms = int((time.monotonic() - t0) * 1000)
            result["v"] = (topk(model, now_l), topk(model, next_l), t_last + HORIZON, ms)
            now_p, next_p, until, _ = result["v"]
            print(f"[{ms} ms, {until - time.monotonic():+.1f}s ahead] NOW {now_p[0][1]}  ->  NEXT {next_p[0][1]}",
                  flush=True)
        except Exception:
            traceback.print_exc()
            status["msg"] = "inference error - see terminal"
            time.sleep(1)


threading.Thread(target=reader, daemon=True).start()
threading.Thread(target=predictor, daemon=True).start()


def text(img, s, y, color=(255, 255, 255), scale=0.8):
    cv2.putText(img, s, (12, y), cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), 5, cv2.LINE_AA)
    cv2.putText(img, s, (12, y), cv2.FONT_HERSHEY_SIMPLEX, scale, color, 2, cv2.LINE_AA)


cv2.namedWindow("V-JEPA 2", cv2.WINDOW_NORMAL)
cv2.resizeWindow("V-JEPA 2", 600, 800)
try:
    while True:
        img = latest["img"]
        if img is None:
            blank = np.zeros((480, 640, 3), np.uint8)
            text(blank, status["msg"] or "waiting for frames...", 40, scale=0.6)
            cv2.imshow("V-JEPA 2", blank)
            if cv2.waitKey(30) == 27: break
            continue
        view = img.copy()
        res = result["v"]
        if res is None:
            text(view, status["msg"] or "filling clip...", 40, scale=0.7)
        else:
            now_p, next_p, until, ms = res
            ahead = until - time.monotonic()
            fresh = ahead > 0
            col = (80, 255, 80) if fresh else (150, 150, 150)
            y = 40
            text(view, f"NEXT ({ahead:+.1f}s ahead)" if fresh else "NEXT (stale, waiting...)", y, col)
            for p, label in next_p:
                y += 34; text(view, f"{p:.0%} {label}", y, col)
            y += 50; text(view, "NOW", y, (255, 220, 120))
            for p, label in now_p:
                y += 34; text(view, f"{p:.0%} {label}", y, (255, 220, 120))
            y += 44; text(view, f"inference {ms} ms ({DEVICE.type})", y, scale=0.6)
            if status["msg"]:
                y += 30; text(view, status["msg"], y, (80, 80, 255), scale=0.55)
        cv2.imshow("V-JEPA 2", view)
        if cv2.waitKey(15) == 27: break  # Esc
finally:
    cv2.destroyAllWindows()