# laptop/vjepa_fusion.py
# YOLO26 pose + YOLO26 objects + V-JEPA 2 next-action prediction, fused into one overlay.
#
# Usage: python3 vjepa_fusion.py <phone-ip | webcam-index> [--ctx 6] [--fps 3] [--device auto|cuda|cpu]
#        [--next-from full|fut] [--min-conf 0.15] [--kp-conf 0.3] [--grace 1.0]
#        [--ban REGEX] [--list-labels]
import argparse, collections, os, re, threading, time, traceback, warnings
import cv2, numpy as np, torch
from ultralytics import YOLO
from ultralytics.cfg import DEFAULT_CFG_DICT
from transformers import AutoVideoProcessor, AutoModelForVideoClassification


REPO = "facebook/vjepa2-vitl-fpc16-256-ssv2"
CLIP_LEN, TUBELET, TOP_K = 16, 2, 3


ap = argparse.ArgumentParser()
ap.add_argument("source", help="phone IP (stream at :8080/stream) or a webcam index like 0")
ap.add_argument("--ctx", type=int, default=6, help="real frames for V-JEPA (even, 2..14)")
ap.add_argument("--fps", type=float, default=3.0, help="V-JEPA frame sampling rate")
ap.add_argument("--no-quant", action="store_true", help="CPU only: skip int8 quantization")
ap.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
ap.add_argument("--det-model", default="yolo26n.pt")
ap.add_argument("--pose-model", default="yolo26n-pose.pt")
ap.add_argument("--imgsz", type=int, default=640)
ap.add_argument("--det-conf", type=float, default=0.3)
ap.add_argument("--kp-conf", type=float, default=0.3)
ap.add_argument("--hold-dist", type=float, default=0.8,
                help="object counts as 'in use' if a wrist is within this many shoulder-widths of its box")
ap.add_argument("--grace", type=float, default=1.0, help="seconds to keep the last person when detection drops out")
ap.add_argument("--next-from", choices=["full", "fut"], default="full",
                help="full = classify real+predicted tokens (matches head training); fut = predicted tokens only")
ap.add_argument("--min-conf", type=float, default=0.15, help="NEXT top-1 below this is shown as uncertain")
ap.add_argument("--ban", default=r"your camera|while filming|turning the camera",
                help="regex (case-insensitive) of V-JEPA labels to exclude, e.g. camera-motion classes; '' = none")
ap.add_argument("--list-labels", action="store_true", help="print all V-JEPA class labels and exit")
args = ap.parse_args()
assert args.ctx % TUBELET == 0 and 2 <= args.ctx < CLIP_LEN, "--ctx must be even and between 2 and 14"
FUT = CLIP_LEN - args.ctx
HORIZON = FUT / args.fps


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


clip = collections.deque(maxlen=args.ctx)
latest = {"img": None}
jepa = {"v": None}          # (now_top3, next_top3, until, ms)
scene = {"v": None}         # (person tuple or None, objects list, held name, target name, ms)
status = {"msg": "starting..."}
lock = threading.Lock()


# ---------------------------------------------------------------- stream reader
def reader():
    last_sample = 0.0
    def handle(img):
        nonlocal last_sample
        latest["img"] = img
        now = time.monotonic()
        if now - last_sample >= 1.0 / args.fps:
            last_sample = now
            with lock: clip.append((now, cv2.cvtColor(img, cv2.COLOR_BGR2RGB)))
    if WEBCAM:
        cap = cv2.VideoCapture(int(args.source))
        while True:
            ok, img = cap.read()
            if ok: status["msg"] = ""; handle(img)
            else: time.sleep(0.05)
    while True:
        try:
            status["msg"] = "connecting to phone..."
            for hdr, jpeg in frames(url):
                img = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
                if img is None: continue
                status["msg"] = ""; handle(img)
        except Exception as e:
            status["msg"] = f"stream error: {type(e).__name__}"
            print(f"stream error: {type(e).__name__}: {e}", flush=True)
            time.sleep(2)


# ---------------------------------------------------------------- pose / object logic
LSH, RSH, LWR, RWR, LHP, RHP, LKN, RKN, LAN, RAN = 5, 6, 9, 10, 11, 12, 13, 14, 15, 16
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
    sh = (k[LSH] + k[RSH]) / 2
    sw = np.linalg.norm(k[LSH] - k[RSH])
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


def inside_frac(obj, person_box):
    ix = max(0, min(obj[2], person_box[2]) - max(obj[0], person_box[0]))
    iy = max(0, min(obj[3], person_box[3]) - max(obj[1], person_box[1]))
    area = max((obj[2] - obj[0]) * (obj[3] - obj[1]), 1)
    return ix * iy / area


held_votes = collections.deque(maxlen=5)


def fuse(person, objs):
    """Returns (held_name, target_name). person=(k,c,box,label); objs=[(box,conf,name)]."""
    if person is None or not objs: held_votes.append(None); return None, None
    k, c, pbox, _ = person
    sw = np.linalg.norm(k[LSH] - k[RSH]) if (c[LSH] >= args.kp_conf and c[RSH] >= args.kp_conf) else 0
    scale = sw if sw > 5 else 0.35 * (pbox[2] - pbox[0])
    wrists = [k[i] for i in (LWR, RWR) if c[i] >= args.kp_conf]
    held_i = None
    if wrists and scale > 5:
        ds = [min(point_box_dist(w, b) for w in wrists) / scale for b, _, _ in objs]
        i = int(np.argmin(ds))
        if ds[i] <= args.hold_dist: held_i = i
    if held_i is None and not wrists:        # no hands visible: object mostly inside the person box
        pc = np.array([(pbox[0] + pbox[2]) / 2, (pbox[1] + pbox[3]) / 2])
        cand = [(np.linalg.norm(np.array([(b[0] + b[2]) / 2, (b[1] + b[3]) / 2]) - pc), i)
                for i, (b, _, _) in enumerate(objs) if inside_frac(b, pbox) >= 0.6]
        if cand: held_i = min(cand)[1]
    held_votes.append(objs[held_i][2] if held_i is not None else None)
    held = collections.Counter(held_votes).most_common(1)[0][0]
    target = None
    if held_i is not None and len(objs) > 1:
        hb = objs[held_i][0]; hc = np.array([(hb[0] + hb[2]) / 2, (hb[1] + hb[3]) / 2])
        others = [(np.linalg.norm(np.array([(b[0] + b[2]) / 2, (b[1] + b[3]) / 2]) - hc), n)
                  for i, (b, _, n) in enumerate(objs) if i != held_i]
        target = min(others)[1]
    return held, target


SLOT = re.compile(r"\[?\bsomething\b\]?", re.I)
def fill(label, held, target):
    """1st 'something' -> held object, 2nd -> nearest other object; unfilled slots -> 'an object'."""
    it = iter((held, target))
    def sub(m):
        n = next(it, None)
        return f"the {n}" if n else "an object"
    return SLOT.sub(sub, label)


# ---------------------------------------------------------------- YOLO thread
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
            elif last_person and now - last_person[1] < args.grace: person = last_person[0]
            rd = det.predict(img, conf=args.det_conf, classes=keep, **kw)[0]
            objs = []
            if len(rd.boxes):
                for b, cf_, c_ in zip(rd.boxes.xyxy.cpu().numpy(), rd.boxes.conf.cpu().numpy(), rd.boxes.cls.cpu().numpy().astype(int)):
                    objs.append((b, float(cf_), det.names[c_]))
            held, target = fuse(person, objs)
            scene["v"] = (person, objs, held, target, int((time.monotonic() - t0) * 1000))
        except Exception:
            traceback.print_exc(); time.sleep(1)


# ---------------------------------------------------------------- V-JEPA thread
def topk(model, logits):
    p = logits.float().softmax(-1)[0].topk(TOP_K)
    return [(float(v), model.config.id2label[int(i)]) for v, i in zip(p.values.cpu(), p.indices.cpu())]


def jepa_thread():
    try:
        status["msg"] = "loading V-JEPA 2..."
        processor = AutoVideoProcessor.from_pretrained(REPO, token=False)
        model = AutoModelForVideoClassification.from_pretrained(REPO, token=False).eval()

        labels = model.config.id2label
        if args.list_labels:
            for i in sorted(labels): print(i, labels[i])
            os._exit(0)
        ban_re = re.compile(args.ban, re.I) if args.ban else None
        banned = [int(i) for i, l in labels.items() if ban_re and ban_re.search(l)]
        ban_mask = torch.zeros(len(labels), dtype=torch.bool, device=DEVICE)
        if banned: ban_mask[banned] = True
        print(f"excluding {len(banned)} labels:", *[labels[i] for i in banned], sep="\n  ", flush=True)

        if DEVICE.type == "cpu":
            if not args.no_quant:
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
            now_l = model.classifier(model.pooler(h)).masked_fill(ban_mask, float("-inf"))
            next_l = model.classifier(model.pooler(nxt)).masked_fill(ban_mask, float("-inf"))
            return now_l, next_l


        if DEVICE.type == "cuda":
            with torch.inference_mode(): run(torch.randint(0, 255, (args.ctx, 3, 256, 256), dtype=torch.uint8))
            sync()
        status["msg"] = ""
        print(f"V-JEPA ready on {DEVICE}: {args.ctx} real frames -> {FUT} predicted = {HORIZON:.1f}s ahead "
              f"(NEXT from {args.next_from})", flush=True)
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
            jepa["v"] = (topk(model, now_l), topk(model, next_l), t_last + HORIZON, int((time.monotonic() - t0) * 1000))
        except Exception:
            traceback.print_exc(); time.sleep(1)


threading.Thread(target=reader, daemon=True).start()
threading.Thread(target=yolo_thread, daemon=True).start()
threading.Thread(target=jepa_thread, daemon=True).start()


# ---------------------------------------------------------------- display
def text(img, s, org, color=(255, 255, 255), scale=0.6):
    cv2.putText(img, s, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), 4, cv2.LINE_AA)
    cv2.putText(img, s, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, 2, cv2.LINE_AA)


cv2.namedWindow("Fusion", cv2.WINDOW_NORMAL); cv2.resizeWindow("Fusion", 650, 850)
last_print, last_print_t = None, 0.0
try:
    while True:
        img = latest["img"]
        if img is None:
            blank = np.zeros((480, 640, 3), np.uint8)
            text(blank, status["msg"] or "waiting for frames...", (12, 40))
            cv2.imshow("Fusion", blank)
            if cv2.waitKey(30) == 27: break
            continue
        view = img.copy()
        held = target = None; pose_label = "no person"
        sc = scene["v"]
        if sc:
            person, objs, held, target, yms = sc
            for b, cf, name in objs:
                is_held = name == held; col = (0, 200, 255) if is_held else (255, 200, 80)
                x1, y1, x2, y2 = [int(v) for v in b]
                cv2.rectangle(view, (x1, y1), (x2, y2), col, 3 if is_held else 1)
                text(view, f"{name} {cf:.0%}" + (" [in use]" if is_held else ""), (x1, max(y1 - 6, 16)), col, 0.5)
            if person:
                k, c, b, pose_label = person
                for a, bb in SKELETON:
                    if c[a] >= 0.3 and c[bb] >= 0.3:
                        cv2.line(view, tuple(int(v) for v in k[a]), tuple(int(v) for v in k[bb]), (80, 255, 80), 2, cv2.LINE_AA)
                for i in range(17):
                    if c[i] >= 0.3:
                        p = tuple(int(v) for v in k[i])
                        cv2.circle(view, p, 5, (0, 0, 255), -1, cv2.LINE_AA); cv2.circle(view, p, 5, (255, 255, 255), 1, cv2.LINE_AA)
        y = 28
        text(view, f"POSE: {pose_label}", (12, y), (80, 255, 80)); y += 26
        text(view, f"IN USE: {held or '-'}" + (f"   near: {target}" if target else ""), (12, y), (0, 200, 255)); y += 34
        jv = jepa["v"]
        if jv is None:
            text(view, status["msg"] or "filling clip...", (12, y), scale=0.6)
        else:
            now_p, next_p, until, jms = jv
            ahead = until - time.monotonic()
            fresh = ahead > 0 and next_p[0][0] >= args.min_conf
            col = (80, 255, 80) if fresh else (150, 150, 150)
            head = (f"NEXT ({ahead:+.1f}s ahead)" if ahead > 0 else "NEXT (stale)") + ("" if next_p[0][0] >= args.min_conf else " - uncertain")
            text(view, head, (12, y), col, 0.7); y += 28
            for p, lab in next_p:
                text(view, f"{p:.0%} {fill(lab, held, target)}", (12, y), col, 0.55); y += 24
            y += 10; text(view, "NOW", (12, y), (255, 220, 120), 0.7); y += 28
            for p, lab in now_p:
                text(view, f"{p:.0%} {fill(lab, held, target)}", (12, y), (255, 220, 120), 0.55); y += 24
            text(view, f"V-JEPA {jms} ms" + (f" | YOLO {sc[4]} ms" if sc else "") + f" ({DEVICE.type})",
                 (12, view.shape[0] - 12), scale=0.5)
            line = (f"{pose_label} | in use: {held or '-'} | NOW {fill(now_p[0][1], held, target)} {now_p[0][0]:.0%}"
                    f" | NEXT {fill(next_p[0][1], held, target)} {next_p[0][0]:.0%}")
            if line != last_print and time.monotonic() - last_print_t > 1.0:
                print(line, flush=True); last_print, last_print_t = line, time.monotonic()
        cv2.imshow("Fusion", view)
        if cv2.waitKey(1) == 27: break
finally:
    cv2.destroyAllWindows()