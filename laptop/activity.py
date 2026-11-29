# laptop/vlm_activity.py
# YOLO26 pose + objects (as hints and overlay) + a vision-language model that describes
# what the person is doing NOW and what they will most likely do NEXT, in plain language.
#
# pip install -U transformers accelerate bitsandbytes ultralytics opencv-python numpy torch pillow
# Usage: python3 vlm_activity.py <phone-ip | webcam-index> [--quant 4bit|8bit|none] [--model Qwen/Qwen2.5-VL-3B-Instruct]
import os
os.environ.setdefault("PYTORCH_ALLOC_CONF", "expandable_segments:True")   # must be set before CUDA starts
import argparse, collections, re, textwrap, threading, time, traceback
import cv2, numpy as np, torch
from PIL import Image
from ultralytics import YOLO
from ultralytics.cfg import DEFAULT_CFG_DICT
from transformers import AutoProcessor, AutoModelForImageTextToText

ap = argparse.ArgumentParser()
ap.add_argument("source", help="phone IP (stream at :8080/stream) or a webcam index like 0")
ap.add_argument("--model", default="Qwen/Qwen2.5-VL-3B-Instruct", help="any chat VLM supported by transformers")
ap.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
ap.add_argument("--quant", choices=["4bit", "8bit", "none"], default="4bit", help="GPU weight quantization (needs bitsandbytes)")
ap.add_argument("--frames", type=int, default=4, help="frames shown to the VLM")
ap.add_argument("--span", type=float, default=1.0, help="seconds between those frames")
ap.add_argument("--max-pixels", type=int, default=256 * 28 * 28, help="per-frame pixel budget (lower = faster, less memory)")
ap.add_argument("--max-new-tokens", type=int, default=50)
ap.add_argument("--no-hints", action="store_true", help="do not tell the VLM what YOLO sees")
ap.add_argument("--context", default="", help="optional scene description, e.g. 'a person working at a desk with a laptop'")
ap.add_argument("--det-model", default="yolo26n.pt")
ap.add_argument("--pose-model", default="yolo26n-pose.pt")
ap.add_argument("--imgsz", type=int, default=640)
ap.add_argument("--det-conf", type=float, default=0.3)
ap.add_argument("--kp-conf", type=float, default=0.3)
ap.add_argument("--hold-dist", type=float, default=0.8)
args = ap.parse_args()

if args.device == "cuda" and not torch.cuda.is_available():
    raise SystemExit("--device cuda requested but CUDA is not available")
USE_CUDA = args.device == "cuda" or (args.device == "auto" and torch.cuda.is_available())
DEVICE = torch.device("cuda" if USE_CUDA else "cpu")
YDEV = "cuda:0" if USE_CUDA else "cpu"
DTYPE = (torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16) if USE_CUDA else torch.float32
if not USE_CUDA: PREC = {}
elif "quantize" in DEFAULT_CFG_DICT: PREC = {"quantize": 16}
else: PREC = {"half": True}

WEBCAM = args.source.isdigit()
if not WEBCAM:
    from record import frames          # your existing MJPEG parser from record.py
    host = args.source.replace("http://", "").replace("https://", "").split("/")[0]
    if ":" not in host: host += ":8080"
    url = f"http://{host}/stream"
    print("stream url:", url, flush=True)

buf = collections.deque(maxlen=int(args.frames * args.span * 3) + 8)   # (t, PIL image)
latest = {"img": None}
scene = {"v": None}        # (person, objs, held, ms)
vlm = {"v": None}          # dict(now, next, conf, raw, ms, t)
status = {"msg": "starting..."}
lock = threading.Lock()


def reader():
    last = 0.0
    def handle(img):
        nonlocal last
        latest["img"] = img
        now = time.monotonic()
        if now - last >= args.span / 2:                    # store 2 frames per span, pick spaced ones later
            last = now
            h, w = img.shape[:2]; s = 640 / max(h, w)
            small = cv2.resize(img, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA) if s < 1 else img
            with lock: buf.append((now, Image.fromarray(cv2.cvtColor(small, cv2.COLOR_BGR2RGB))))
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


# ---------------------------------------------------------------- YOLO (pose + objects)
NOSE, LSH, RSH, LWR, RWR, LHP, RHP, LKN, RKN, LAN, RAN = 0, 5, 6, 9, 10, 11, 12, 13, 14, 15, 16
SKELETON = [(0, 1), (0, 2), (1, 3), (2, 4), (5, 6), (5, 7), (7, 9), (6, 8), (8, 10),
            (5, 11), (6, 12), (11, 12), (11, 13), (13, 15), (12, 14), (14, 16)]


def angle(a, b, c):
    v1, v2 = a - b, c - b
    return float(np.degrees(np.arccos(np.clip(np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2) + 1e-9), -1, 1))))


def classify_pose(k, c, box):
    ok = lambda i: c[i] >= args.kp_conf
    if not (ok(LSH) and ok(RSH)):
        w, h = box[2] - box[0], box[3] - box[1]
        return "lying" if w > 1.3 * h else "person (partly visible)"
    sh = (k[LSH] + k[RSH]) / 2; sw = np.linalg.norm(k[LSH] - k[RSH])
    hips = [i for i in (LHP, RHP) if ok(i)]
    if hips:
        hip = np.mean([k[i] for i in hips], axis=0); torso = np.linalg.norm(hip - sh); vec = hip - sh
        if abs(vec[0]) > abs(vec[1]): posture = "lying"
        else:
            dys, angs = [], []
            for h, kn, an in ((LHP, LKN, LAN), (RHP, RKN, RAN)):
                if ok(h) and ok(kn):
                    dys.append((k[kn][1] - k[h][1]) / max(torso, 1))
                    if ok(an): angs.append(angle(k[h], k[kn], k[an]))
            if not dys: posture = "upper body"
            elif np.mean(dys) < 0.45: posture = "sitting"
            elif angs and np.mean(angs) < 125: posture = "crouching"
            else: posture = "standing"
    else:
        torso, posture = 1.4 * sw, "upper body"
    scale = max(torso, 1.0); arms = {}
    for name, s_i, w_i in (("left", LSH, LWR), ("right", RSH, RWR)):
        if not ok(w_i): arms[name] = "?"; continue
        dy = k[s_i][1] - k[w_i][1]; dx = abs(k[w_i][0] - k[s_i][0])
        arms[name] = "up" if dy > 0.25 * scale else ("out" if abs(dy) < 0.35 * scale and dx > 0.9 * scale else "down")
    l, r = arms["left"], arms["right"]
    arm_s = ("both arms up" if l == r == "up" else "arms out" if l == r == "out" else
             "left arm up" if l == "up" else "right arm up" if r == "up" else
             "arms down" if l == r == "down" else "arms ?")
    return f"{posture}, {arm_s}"


def point_box_dist(p, b):
    dx = max(b[0] - p[0], 0, p[0] - b[2]); dy = max(b[1] - p[1], 0, p[1] - b[3])
    return float(np.hypot(dx, dy))


def held_object(person, objs):
    if person is None or not objs: return None
    k, c, pbox, _ = person
    sw = np.linalg.norm(k[LSH] - k[RSH]) if (c[LSH] >= args.kp_conf and c[RSH] >= args.kp_conf) else 0
    scale = sw if sw > 5 else 0.35 * (pbox[2] - pbox[0])
    wr = [k[i] for i in (LWR, RWR) if c[i] >= args.kp_conf]
    if not wr or scale <= 5: return None
    ds = [min(point_box_dist(w, b) for w in wr) / scale for b, _, _ in objs]
    i = int(np.argmin(ds))
    return objs[i][2] if ds[i] <= args.hold_dist else None


def yolo_thread():
    try:
        status["msg"] = "loading YOLO26..."
        det, pose = YOLO(args.det_model), YOLO(args.pose_model)
        keep = [i for i, n in det.names.items() if n != "person"]
        z = np.zeros((480, 640, 3), np.uint8)
        det.predict(z, device=YDEV, verbose=False, **PREC); pose.predict(z, device=YDEV, verbose=False, **PREC)
        print("YOLO26 ready", flush=True)
    except Exception:
        traceback.print_exc(); status["msg"] = "YOLO load failed - see terminal"; return
    last_id, last_person = None, None
    while True:
        try:
            img = latest["img"]
            if img is None or id(img) == last_id: time.sleep(0.005); continue
            last_id = id(img); t0 = time.monotonic()
            kw = dict(imgsz=args.imgsz, device=YDEV, verbose=False, **PREC)
            rp = pose.predict(img, conf=args.det_conf, **kw)[0]
            person = None
            if rp.keypoints is not None and len(rp.boxes):
                xy, bx = rp.keypoints.xy.cpu().numpy(), rp.boxes.xyxy.cpu().numpy()
                cf = rp.keypoints.conf.cpu().numpy() if rp.keypoints.conf is not None else np.ones(xy.shape[:2])
                i = int(np.argmax((bx[:, 2] - bx[:, 0]) * (bx[:, 3] - bx[:, 1])))
                person = (xy[i], cf[i], bx[i], classify_pose(xy[i], cf[i], bx[i]))
            now = time.monotonic()
            if person is not None: last_person = (person, now)
            elif last_person and now - last_person[1] < 1.0: person = last_person[0]
            rd = det.predict(img, conf=args.det_conf, classes=keep, **kw)[0]
            objs = []
            if len(rd.boxes):
                for b, cf_, c_ in zip(rd.boxes.xyxy.cpu().numpy(), rd.boxes.conf.cpu().numpy(), rd.boxes.cls.cpu().numpy().astype(int)):
                    objs.append((b, float(cf_), det.names[c_]))
            scene["v"] = (person, objs, held_object(person, objs), int((time.monotonic() - t0) * 1000))
        except Exception:
            traceback.print_exc(); time.sleep(1)


# ---------------------------------------------------------------- VLM
def build_prompt(n):
    p = (f"These {n} images are consecutive frames, oldest first, about {args.span:.0f} second apart, from a phone camera. "
         "The camera itself may move or shake: ignore camera motion and do NOT describe the filming. "
         "Describe what the person in the scene is doing and what they will most likely do next in the next few seconds, "
         "based on the objects and context you can see. Use concrete everyday verbs and name the real objects "
         "(for example 'typing on the laptop', 'taking a sip from the cup').")
    if args.context: p += f" Scene: {args.context}."
    sc = scene["v"]
    if sc and not args.no_hints:
        person, objs, held, _ = sc
        names = sorted({o[2] for o in objs})
        hint = []
        if person: hint.append(f"body pose: {person[3]}")
        if held: hint.append(f"object closest to their hand: {held}")
        if names: hint.append(f"objects detected: {', '.join(names)}")
        if hint: p += " Detector hints (may be wrong): " + "; ".join(hint) + "."
    p += ("\nIf nobody is visible, say so. Reply in exactly this format and nothing else:\n"
          "NOW: <at most 10 words>\nNEXT: <at most 10 words>\nCONFIDENCE: low, medium or high")
    return p


def load_vlm():
    kw = {}
    if USE_CUDA and args.quant != "none":
        try:
            import bitsandbytes  # noqa: F401
            from transformers import BitsAndBytesConfig
        except ImportError:
            raise RuntimeError("bitsandbytes missing: run `pip install bitsandbytes` or use --quant none")
        skip = ["visual", "lm_head"]          # keep the vision tower and output head in bf16
        if args.quant == "4bit":
            q = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=DTYPE,
                                   bnb_4bit_use_double_quant=True, llm_int8_skip_modules=skip)
        else:
            q = BitsAndBytesConfig(load_in_8bit=True, llm_int8_skip_modules=skip)
        kw = dict(quantization_config=q, device_map={"": 0})
    try:
        model = AutoModelForImageTextToText.from_pretrained(args.model, dtype=DTYPE, **kw)
    except TypeError:
        model = AutoModelForImageTextToText.from_pretrained(args.model, torch_dtype=DTYPE, **kw)
    if not kw: model = model.to(DEVICE)
    return model.eval()


def vlm_thread():
    try:
        status["msg"] = f"loading {args.model} ({args.quant if USE_CUDA else 'cpu'})..."
        processor = AutoProcessor.from_pretrained(args.model, min_pixels=64 * 28 * 28, max_pixels=args.max_pixels)
        model = load_vlm()
        if USE_CUDA: print(f"VLM ready, GPU memory in use: {torch.cuda.memory_allocated() / 2**30:.1f} GiB", flush=True)
        status["msg"] = ""
    except Exception:
        traceback.print_exc(); status["msg"] = "VLM load failed - see terminal"; return
    last_print = None
    while True:
        try:
            with lock: snap = list(buf)
            if len(snap) < 3: time.sleep(0.2); continue
            picks, t_ref = [snap[-1]], snap[-1][0]
            for k in range(1, args.frames):
                tgt = t_ref - k * args.span
                picks.append(min(snap, key=lambda s: abs(s[0] - tgt)))
            picks = sorted({id(p): p for p in picks}.values(), key=lambda s: s[0])
            images = [p[1] for p in picks]
            messages = [{"role": "user", "content": [{"type": "image"} for _ in images] +
                         [{"type": "text", "text": build_prompt(len(images))}]}]
            text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            inputs = processor(text=[text], images=images, padding=True, return_tensors="pt").to(DEVICE)
            t0 = time.monotonic()
            with torch.inference_mode():
                out = model.generate(**inputs, max_new_tokens=args.max_new_tokens, do_sample=False)
            raw = processor.batch_decode(out[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True)[0].strip()
            g = lambda tag: (re.search(tag + r":\s*(.+)", raw, re.I) or [None, None])[1]
            now_s, next_s, conf = g("NOW"), g("NEXT"), g("CONFIDENCE")
            vlm["v"] = dict(now=now_s.strip() if now_s else None, next=next_s.strip() if next_s else None,
                            conf=conf.strip().lower() if conf else "?", raw=raw,
                            ms=int((time.monotonic() - t0) * 1000), t=time.monotonic())
            line = f"NOW: {vlm['v']['now']} | NEXT: {vlm['v']['next']} | {vlm['v']['conf']} | {vlm['v']['ms']} ms"
            if line != last_print: print(line, flush=True); last_print = line
            status["msg"] = ""
        except torch.OutOfMemoryError:
            traceback.print_exc(); status["msg"] = "GPU out of memory: lower --max-pixels/--frames"
            torch.cuda.empty_cache(); time.sleep(2)
        except Exception:
            traceback.print_exc(); status["msg"] = "VLM error - see terminal"; time.sleep(1)


threading.Thread(target=reader, daemon=True).start()
threading.Thread(target=yolo_thread, daemon=True).start()
threading.Thread(target=vlm_thread, daemon=True).start()


# ---------------------------------------------------------------- display
def text(img, s, org, color=(255, 255, 255), scale=0.6):
    cv2.putText(img, s, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), 4, cv2.LINE_AA)
    cv2.putText(img, s, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, 2, cv2.LINE_AA)


def wrapped(img, s, y, color, scale=0.6, width=44, prefix=""):
    for ln in (textwrap.wrap(prefix + s, width) or [prefix]):
        text(img, ln, (12, y), color, scale); y += int(30 * scale + 8)
    return y


cv2.namedWindow("VLM", cv2.WINDOW_NORMAL); cv2.resizeWindow("VLM", 650, 850)
try:
    while True:
        img = latest["img"]
        if img is None:
            blank = np.zeros((480, 640, 3), np.uint8)
            text(blank, status["msg"] or "waiting for frames...", (12, 40))
            cv2.imshow("VLM", blank)
            if cv2.waitKey(30) == 27: break
            continue
        view = img.copy(); pose_label = "no person"; held = None
        sc = scene["v"]
        if sc:
            person, objs, held, yms = sc
            for b, cf, name in objs:
                hot = name == held; col = (0, 200, 255) if hot else (255, 200, 80)
                x1, y1, x2, y2 = [int(v) for v in b]
                cv2.rectangle(view, (x1, y1), (x2, y2), col, 3 if hot else 1)
                text(view, f"{name} {cf:.0%}", (x1, max(y1 - 6, 16)), col, 0.5)
            if person:
                k, c, b, pose_label = person
                for p1, p2 in SKELETON:
                    if c[p1] >= 0.3 and c[p2] >= 0.3:
                        cv2.line(view, tuple(int(v) for v in k[p1]), tuple(int(v) for v in k[p2]), (80, 255, 80), 2, cv2.LINE_AA)
                for i in range(17):
                    if c[i] >= 0.3:
                        pt = tuple(int(v) for v in k[i])
                        cv2.circle(view, pt, 5, (0, 0, 255), -1, cv2.LINE_AA); cv2.circle(view, pt, 5, (255, 255, 255), 1, cv2.LINE_AA)
        y = 28
        text(view, f"POSE: {pose_label}   IN HAND: {held or '-'}", (12, y), (80, 255, 80), 0.55); y += 32
        v = vlm["v"]
        if v is None:
            text(view, status["msg"] or "waiting for the first description...", (12, y))
        else:
            age = time.monotonic() - v["t"]
            if v["now"] is None and v["next"] is None:
                y = wrapped(view, v["raw"], y, (200, 200, 200), 0.55)
            else:
                y = wrapped(view, v["now"] or "?", y, (255, 220, 120), 0.7, 36, "NOW: ")
                y = wrapped(view, v["next"] or "?", y + 4, (80, 255, 80), 0.7, 36, "NEXT: ")
            text(view, f"confidence: {v['conf']}   {age:.1f}s old   VLM {v['ms']} ms", (12, view.shape[0] - 12), scale=0.5)
        if status["msg"]: text(view, status["msg"], (12, view.shape[0] - 36), (80, 80, 255), 0.5)
        cv2.imshow("VLM", view)
        if cv2.waitKey(1) == 27: break
finally:
    cv2.destroyAllWindows()