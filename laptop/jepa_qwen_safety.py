# laptop/jepa_qwen_safety.py
# V-JEPA 2 motion candidates + recent frames -> Qwen2.5-VL acts as a safety monitor:
# risk level, hazard, what could happen next, recommended action. Logs alerts with snapshots.
#
# Usage: python3 jepa_qwen_safety.py <phone-ip | webcam-index> [--context "a kitchen"] [--focus "..."]
import os
os.environ.setdefault("PYTORCH_ALLOC_CONF", "expandable_segments:True")
import argparse, collections, json, re, textwrap, threading, time, traceback, warnings
import cv2, numpy as np, torch
from PIL import Image
from transformers import (AutoProcessor, AutoModelForImageTextToText,
                          AutoVideoProcessor, AutoModelForVideoClassification)

JEPA_REPO = "facebook/vjepa2-vitl-fpc16-256-ssv2"
CLIP_LEN, TUBELET, TOP_K = 16, 2, 3
LEVELS = ["none", "low", "medium", "high"]
DEFAULT_FOCUS = ("falls and trips, a person lying on the floor, fire or smoke, hot liquids and hot surfaces, sharp tools, "
                 "objects falling or tipping over, spills, electrical hazards, collisions")

ap = argparse.ArgumentParser()
ap.add_argument("source", help="phone IP (stream at :8080/stream) or a webcam index like 0")
ap.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
ap.add_argument("--vlm", default="Qwen/Qwen2.5-VL-3B-Instruct")
ap.add_argument("--quant", choices=["4bit", "8bit", "none"], default="4bit")
ap.add_argument("--frames", type=int, default=3, help="frames shown to Qwen (at least 1)")
ap.add_argument("--span", type=float, default=1.0, help="seconds between those frames")
ap.add_argument("--max-pixels", type=int, default=256 * 28 * 28)
ap.add_argument("--max-new-tokens", type=int, default=90)
ap.add_argument("--context", default="", help="where this is, e.g. 'a kitchen where someone is cooking'")
ap.add_argument("--focus", default=DEFAULT_FOCUS, help="what hazards to watch for")
ap.add_argument("--log-dir", default="alerts", help="alert snapshots and alerts.log go here")
ap.add_argument("--log-level", choices=["low", "medium", "high"], default="medium", help="minimum alert level that is logged")
ap.add_argument("--cooldown", type=float, default=10.0, help="seconds between logged alerts")
ap.add_argument("--no-beep", action="store_true")
ap.add_argument("--ctx", type=int, default=6, help="real frames for V-JEPA (even, 2..14)")
ap.add_argument("--fps", type=float, default=3.0, help="V-JEPA frame sampling rate")
ap.add_argument("--no-quant-jepa", action="store_true", help="CPU only: skip int8 quantization of V-JEPA")
ap.add_argument("--next-from", choices=["fut", "full"], default="fut")
ap.add_argument("--ban", default=r"your camera|while filming|turning the camera", help="regex of V-JEPA labels to exclude")
args = ap.parse_args()
assert args.frames >= 1, "--frames must be at least 1"
assert args.ctx % TUBELET == 0 and 2 <= args.ctx < CLIP_LEN, "--ctx must be even and between 2 and 14"
HORIZON = (CLIP_LEN - args.ctx) / args.fps

if args.device == "cuda" and not torch.cuda.is_available():
    raise SystemExit("--device cuda requested but CUDA is not available")
USE_CUDA = args.device == "cuda" or (args.device == "auto" and torch.cuda.is_available())
DEVICE = torch.device("cuda" if USE_CUDA else "cpu")
DTYPE = (torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16) if USE_CUDA else torch.float32

WEBCAM = args.source.isdigit()
if not WEBCAM:
    from record import frames          # your existing MJPEG parser from record.py
    host = args.source.replace("http://", "").replace("https://", "").split("/")[0]
    if ":" not in host: host += ":8080"
    url = f"http://{host}/stream"
    print("stream url:", url, flush=True)
os.makedirs(args.log_dir, exist_ok=True)

clip = collections.deque(maxlen=args.ctx)
pil_buf = collections.deque(maxlen=int(args.frames * args.span * 3) + 8)
latest = {"img": None}
jepa = {"v": None}         # (now_top3, next_top3, until, ms, t)
qwen = {"v": None}         # dict(risk, alert, hazard, prediction, action, conf, raw, ms, t)
status = {"msg": "starting..."}
lock = threading.Lock()

DANGER_RE = re.compile(r"\b(fall|falls|falling|drop|dropping|tipping|tip|spill|spilling|throw|throwing|knock|hit|hitting|"
                       r"poke|poking|pour|pouring|collid\w*|crash\w*|break\w*)\b", re.I)


# ---------------------------------------------------------------- stream reader
def reader():
    last_j, last_q = 0.0, 0.0
    def handle(img):
        nonlocal last_j, last_q
        latest["img"] = img
        now = time.monotonic()
        if now - last_j >= 1.0 / args.fps:
            last_j = now
            with lock: clip.append((now, cv2.cvtColor(img, cv2.COLOR_BGR2RGB)))
        if now - last_q >= args.span / 2:
            last_q = now
            h, w = img.shape[:2]; s = 640 / max(h, w)
            small = cv2.resize(img, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA) if s < 1 else img
            with lock: pil_buf.append((now, Image.fromarray(cv2.cvtColor(small, cv2.COLOR_BGR2RGB))))
    if WEBCAM:
        cap = cv2.VideoCapture(int(args.source))
        while True:
            ok, img = cap.read()
            if ok: handle(img)
            else: time.sleep(0.05)
    while True:
        try:
            status["msg"] = "connecting to phone..."
            for hdr, jpeg in frames(url):
                img = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
                if img is None: continue
                if status["msg"].startswith(("connecting", "stream error")): status["msg"] = ""
                handle(img)
        except Exception as e:
            status["msg"] = f"stream error: {type(e).__name__}"
            print(f"stream error: {type(e).__name__}: {e}", flush=True)
            time.sleep(2)


# ---------------------------------------------------------------- V-JEPA 2
def topk(model, logits):
    p = logits.float().softmax(-1)[0].topk(TOP_K)
    return [(float(v), model.config.id2label[int(i)]) for v, i in zip(p.values.cpu(), p.indices.cpu())]


def jepa_thread():
    try:
        status["msg"] = "loading V-JEPA 2..."
        processor = AutoVideoProcessor.from_pretrained(JEPA_REPO, token=False)
        model = AutoModelForVideoClassification.from_pretrained(JEPA_REPO, token=False).eval()
        labels = model.config.id2label
        ban_re = re.compile(args.ban, re.I) if args.ban else None
        ban = torch.tensor([bool(ban_re and ban_re.search(labels[i])) for i in range(len(labels))], device=DEVICE)
        if DEVICE.type == "cpu":
            if not args.no_quant_jepa:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    model = torch.ao.quantization.quantize_dynamic(model, {torch.nn.Linear}, dtype=torch.qint8)
        else:
            model = model.to(DEVICE, dtype=DTYPE)
        enc, wm = model.vjepa2.encoder, model.vjepa2.predictor
        tpt = (model.config.crop_size // model.config.patch_size) ** 2
        n_ctx, n_all = args.ctx // TUBELET * tpt, CLIP_LEN // TUBELET * tpt
        ctx_mask = [torch.arange(n_ctx, device=DEVICE).unsqueeze(0)]
        fut_mask = [torch.arange(n_ctx, n_all, device=DEVICE).unsqueeze(0)]
        sync = (lambda: torch.cuda.synchronize()) if DEVICE.type == "cuda" else (lambda: None)

        def run(video):
            x = processor(video, return_tensors="pt")["pixel_values_videos"].to(DEVICE, dtype=DTYPE)
            h = enc(pixel_values_videos=x).last_hidden_state
            fut = wm(encoder_hidden_states=h, context_mask=ctx_mask, target_mask=fut_mask).last_hidden_state
            nxt = torch.cat([h, fut], dim=1) if args.next_from == "full" else fut
            return (model.classifier(model.pooler(h)).masked_fill(ban, float("-inf")),
                    model.classifier(model.pooler(nxt)).masked_fill(ban, float("-inf")))

        if DEVICE.type == "cuda":
            with torch.inference_mode(): run(torch.randint(0, 255, (args.ctx, 3, 256, 256), dtype=torch.uint8))
            sync()
        print(f"V-JEPA ready on {DEVICE}: predicts {HORIZON:.1f}s ahead", flush=True)
        status["msg"] = ""
    except Exception:
        traceback.print_exc(); status["msg"] = "V-JEPA load failed - see terminal"; return
    while True:
        try:
            with lock: snap = list(clip)
            if len(snap) < args.ctx: time.sleep(0.1); continue
            t_last = snap[-1][0]
            video = torch.from_numpy(np.stack([f for _, f in snap])).permute(0, 3, 1, 2)
            t0 = time.monotonic()
            with torch.inference_mode(): now_l, next_l = run(video)
            sync()
            jepa["v"] = (topk(model, now_l), topk(model, next_l), t_last + HORIZON,
                         int((time.monotonic() - t0) * 1000), time.monotonic())
        except Exception:
            traceback.print_exc(); time.sleep(1)


# ---------------------------------------------------------------- Qwen safety monitor
def tidy(label): return re.sub(r"\[([^\]]+)\]", r"\1", label)


def build_prompt(n_images):
    p = (f"You are a safety monitor. These {n_images} images are consecutive frames, oldest first, about {args.span:.0f} second(s) apart, "
         "from a phone camera. The camera may move or shake: ignore camera motion and do not describe the filming. ")
    if args.context: p += f"Place: {args.context}. "
    p += f"\nWatch for: {args.focus}."
    jv = jepa["v"]
    if jv:
        now_p, next_p, _, _, _ = jv
        cues = [tidy(l) for _, l in now_p + next_p if DANGER_RE.search(l)]
        p += ("\nA video action model (V-JEPA 2, trained on Something-Something v2) gave NOISY candidate motions. "
              "Generic templates: 'something' means an unspecified object. "
              "\nNow: " + "; ".join(f"{pr:.0%} {tidy(l)}" for pr, l in now_p) +
              f"\nNext ~{HORIZON:.0f}s: " + "; ".join(f"{pr:.0%} {tidy(l)}" for pr, l in next_p))
        if cues: p += "\nMotion cues that may matter for safety: " + "; ".join(dict.fromkeys(cues)) + "."
    p += ("\n\nTask: look at the images. Find any hazard, and any person or object that is about to cause or suffer harm. "
          "Judge only what is actually visible and do not invent hazards. Normal everyday activity is risk 'none'. "
          "'high' = harm is likely within seconds (a person falling or on the floor, fire, an object about to hit someone, "
          "a hand moving into a blade or hot surface). 'medium' = a hazardous situation is developing. "
          "'low' = a minor hazard is present. Ignore candidates that contradict the images. "
          "Reply in exactly this format and nothing else:\n"
          "RISK: none, low, medium or high\nHAZARD: <at most 8 words, or none>\n"
          "PREDICTION: <what could happen in the next few seconds, at most 15 words, or none>\n"
          "ACTION: <recommended action, at most 12 words, or none>\nCONFIDENCE: low, medium or high")
    return p


def load_vlm():
    kw = {}
    if USE_CUDA and args.quant != "none":
        try:
            import bitsandbytes  # noqa: F401
            from transformers import BitsAndBytesConfig
        except ImportError:
            raise RuntimeError("bitsandbytes missing: pip install bitsandbytes, or use --quant none")
        skip = ["visual", "lm_head"]
        q = (BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=DTYPE,
                                bnb_4bit_use_double_quant=True, llm_int8_skip_modules=skip)
             if args.quant == "4bit" else BitsAndBytesConfig(load_in_8bit=True, llm_int8_skip_modules=skip))
        kw = dict(quantization_config=q, device_map={"": 0})
    try: model = AutoModelForImageTextToText.from_pretrained(args.vlm, dtype=DTYPE, **kw)
    except TypeError: model = AutoModelForImageTextToText.from_pretrained(args.vlm, torch_dtype=DTYPE, **kw)
    if not kw: model = model.to(DEVICE)
    return model.eval()


def qwen_thread():
    try:
        status["msg"] = f"loading {args.vlm}..."
        processor = AutoProcessor.from_pretrained(args.vlm, min_pixels=64 * 28 * 28, max_pixels=args.max_pixels)
        model = load_vlm()
        if USE_CUDA: print(f"Qwen ready, GPU memory in use: {torch.cuda.memory_allocated() / 2**30:.1f} GiB", flush=True)
        status["msg"] = ""
    except Exception:
        traceback.print_exc(); status["msg"] = "Qwen load failed - see terminal"; return
    recent, last_logged = collections.deque(maxlen=2), 0.0
    log_min = LEVELS.index(args.log_level)
    while True:
        try:
            if jepa["v"] is None: time.sleep(0.3); continue
            with lock: snap = list(pil_buf)
            if len(snap) < 2: time.sleep(0.3); continue
            picks, t_ref = [snap[-1]], snap[-1][0]
            for k in range(1, args.frames):
                picks.append(min(snap, key=lambda s: abs(s[0] - (t_ref - k * args.span))))
            images = [p[1] for p in sorted({id(p): p for p in picks}.values(), key=lambda s: s[0])]
            messages = [{"role": "user", "content": [{"type": "image"} for _ in images] +
                         [{"type": "text", "text": build_prompt(len(images))}]}]
            text_in = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            inputs = processor(text=[text_in], images=images, padding=True, return_tensors="pt").to(DEVICE)
            t0 = time.monotonic()
            with torch.inference_mode():
                out = model.generate(**inputs, max_new_tokens=args.max_new_tokens, do_sample=False)
            raw = processor.batch_decode(out[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True)[0].strip()
            g = lambda tag: (re.search(tag + r":\s*(.+)", raw, re.I) or [None, None])[1]
            r_txt = (g("RISK") or "none").strip().lower()
            risk = next((l for l in LEVELS[::-1] if r_txt.startswith(l)), "none")
            recent.append(LEVELS.index(risk))
            alert = LEVELS[min(recent)] if len(recent) == recent.maxlen else "none"     # needs two agreeing readings
            res = dict(risk=risk, alert=alert, hazard=g("HAZARD"), prediction=g("PREDICTION"), action=g("ACTION"),
                       conf=(g("CONFIDENCE") or "?").strip().lower(), raw=raw,
                       ms=int((time.monotonic() - t0) * 1000), t=time.monotonic())
            qwen["v"] = res
            print(f"[{alert.upper():6}] risk={risk} | {res['hazard']} | {res['prediction']} | {res['action']} | {res['ms']} ms", flush=True)
            if LEVELS.index(alert) >= log_min and time.monotonic() - last_logged > args.cooldown:
                last_logged = time.monotonic()
                ts = time.strftime("%Y%m%d_%H%M%S")
                path = os.path.join(args.log_dir, f"{ts}_{alert}.jpg")
                images[-1].save(path)
                with open(os.path.join(args.log_dir, "alerts.log"), "a") as f:
                    f.write(json.dumps(dict(time=ts, alert=alert, hazard=res["hazard"], prediction=res["prediction"],
                                            action=res["action"], confidence=res["conf"], image=path)) + "\n")
                if alert == "high" and not args.no_beep: print("\a", end="", flush=True)
            status["msg"] = ""
        except torch.OutOfMemoryError:
            traceback.print_exc(); status["msg"] = "GPU out of memory: lower --frames or --max-pixels"
            torch.cuda.empty_cache(); time.sleep(2)
        except Exception:
            traceback.print_exc(); status["msg"] = "Qwen error - see terminal"; time.sleep(1)


for fn in (reader, jepa_thread, qwen_thread):
    threading.Thread(target=fn, daemon=True).start()


# ---------------------------------------------------------------- display
BANNER = {"none": ((60, 160, 60), "SAFE"), "low": ((0, 200, 230), "LOW RISK"),
          "medium": ((0, 140, 255), "WARNING"), "high": ((0, 0, 230), "DANGER")}


def text(img, s, org, color=(255, 255, 255), scale=0.6):
    cv2.putText(img, s, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), 4, cv2.LINE_AA)
    cv2.putText(img, s, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, 2, cv2.LINE_AA)


def wrapped(img, s, y, color, scale=0.6, width=44, prefix=""):
    for ln in (textwrap.wrap(prefix + s, width) or [prefix]):
        text(img, ln, (12, y), color, scale); y += int(30 * scale + 8)
    return y


cv2.namedWindow("Safety", cv2.WINDOW_NORMAL); cv2.resizeWindow("Safety", 650, 850)
try:
    while True:
        img = latest["img"]
        if img is None:
            blank = np.zeros((480, 640, 3), np.uint8)
            text(blank, status["msg"] or "waiting for frames...", (12, 40))
            cv2.imshow("Safety", blank)
            if cv2.waitKey(30) == 27: break
            continue
        view = img.copy(); q = qwen["v"]
        if q is None:
            text(view, status["msg"] or "waiting for first assessment...", (12, 28))
        else:
            col, label = BANNER[q["alert"]]
            cv2.rectangle(view, (0, 0), (view.shape[1], 44), col, -1)
            text(view, f"{label}   (reading: {q['risk']}, confidence: {q['conf']})", (12, 30), (255, 255, 255), 0.7)
            if q["alert"] == "high":
                cv2.rectangle(view, (0, 0), (view.shape[1] - 1, view.shape[0] - 1), col, 8)
            y = 70
            if q["hazard"] is None and q["prediction"] is None:
                y = wrapped(view, q["raw"], y, (200, 200, 200), 0.55)
            else:
                y = wrapped(view, q["hazard"] or "-", y, (255, 255, 255), 0.65, 38, "HAZARD: ")
                y = wrapped(view, q["prediction"] or "-", y + 4, (80, 200, 255), 0.65, 38, "COULD HAPPEN: ")
                y = wrapped(view, q["action"] or "-", y + 4, (120, 255, 120), 0.65, 38, "ACTION: ")
            text(view, f"{time.monotonic() - q['t']:.1f}s old  Qwen {q['ms']} ms", (12, y + 6), (200, 200, 200), 0.45)
        jv = jepa["v"]
        if jv:
            yb = view.shape[0] - 14
            text(view, f"V-JEPA next: {jv[1][0][0]:.0%} {tidy(jv[1][0][1])[:40]}", (12, yb), (150, 150, 150), 0.45)
            text(view, f"V-JEPA now:  {jv[0][0][0]:.0%} {tidy(jv[0][0][1])[:40]}", (12, yb - 22), (150, 150, 150), 0.45)
        if status["msg"]: text(view, status["msg"], (12, view.shape[0] - 70), (80, 80, 255), 0.5)
        cv2.imshow("Safety", view)
        if cv2.waitKey(1) == 27: break
finally:
    cv2.destroyAllWindows()