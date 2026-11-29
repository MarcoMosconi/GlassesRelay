# laptop/vjepa_yolo.py   —   pip install -U ultralytics opencv-python numpy torch
# Live YOLO26 object DETECTION (+ tracking) and optional CLASSIFICATION of each detected crop.
#
# Usage: python3 vjepa_yolo.py <phone-ip | webcam-index> [--model yolo26n.pt] [--cls] [--scene] [--device auto|cuda|cpu]
#        python3 vjepa_yolo.py 192.168.0.105 --device cuda --cls --scene
#        python3 vjepa_yolo.py 0 --only person cup laptop      # webcam, filter classes
import argparse, collections, threading, time, traceback
import cv2, numpy as np, torch
from ultralytics import YOLO

ap = argparse.ArgumentParser()
ap.add_argument("source", help="phone IP (stream at :8080/stream) or a webcam index like 0")
ap.add_argument("--model", default="yolo26n.pt", help="yolo26n/s/m/l/x.pt (bigger = more accurate, slower)")
ap.add_argument("--cls-model", default="yolo26n-cls.pt", help="ImageNet classifier used by --cls / --scene")
ap.add_argument("--cls", action="store_true", help="classify each detected crop with the classifier (finer label)")
ap.add_argument("--scene", action="store_true", help="classify the whole frame and show the top-3 in the HUD")
ap.add_argument("--only", nargs="*", default=None, help="keep only these detector class names, e.g. person cup")
ap.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
ap.add_argument("--imgsz", type=int, default=640)
ap.add_argument("--conf", type=float, default=0.35, help="detection confidence threshold")
ap.add_argument("--no-track", action="store_true", help="plain detection, no persistent IDs")
ap.add_argument("--nms-free", action="store_true", help="use YOLO26's end-to-end NMS-free head (faster, slightly less accurate)")
ap.add_argument("--max-crops", type=int, default=8, help="max objects classified per frame with --cls")
args = ap.parse_args()

if args.device == "cuda" and not torch.cuda.is_available():
    raise SystemExit("--device cuda requested but CUDA is not available")
USE_CUDA = args.device == "cuda" or (args.device == "auto" and torch.cuda.is_available())
DEVICE = "cuda:0" if USE_CUDA else "cpu"

WEBCAM = args.source.isdigit()
if not WEBCAM:
    from record import frames          # your existing MJPEG parser from record.py
    host = args.source.replace("http://", "").replace("https://", "").split("/")[0]
    if ":" not in host: host += ":8080"
    url = f"http://{host}/stream"
    print("stream url:", url, flush=True)

latest = {"img": None}
result = {"v": None}        # (objects, scene_top3, ms); objects = [(box, conf, name, track_id, cls_label)]
status = {"msg": "starting..."}


def reader():
    if WEBCAM:
        cap = cv2.VideoCapture(int(args.source))
        while True:
            ok, img = cap.read()
            if ok: latest["img"] = img; status["msg"] = ""
            else: time.sleep(0.05)
    while True:
        try:
            status["msg"] = "connecting to phone..."
            for hdr, jpeg in frames(url):
                img = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
                if img is None: continue
                status["msg"] = ""
                latest["img"] = img
        except Exception as e:
            status["msg"] = f"stream error: {type(e).__name__}"
            print(f"stream error: {type(e).__name__}: {e}", flush=True)
            time.sleep(2)


def top_labels(r, n=3):
    p = r.probs
    return [(float(p.data[i]), r.names[int(i)].replace("_", " ")) for i in p.top5[:n]]


def predictor():
    try:
        status["msg"] = "loading models..."
        det = YOLO(args.model)
        cls = YOLO(args.cls_model) if (args.cls or args.scene) else None
        keep = None
        if args.only:
            inv = {v: k for k, v in det.names.items()}
            bad = [n for n in args.only if n not in inv]
            if bad: raise SystemExit(f"unknown class names {bad}; valid: {sorted(inv)}")
            keep = [inv[n] for n in args.only]
        blank = np.zeros((480, 640, 3), np.uint8)
        det.predict(blank, device=DEVICE, half=USE_CUDA, verbose=False)      # warmup
        if cls: cls.predict(blank, device=DEVICE, half=USE_CUDA, verbose=False)
        status["msg"] = ""
        print(f"ready on {DEVICE}: detector {args.model}" + (f", classifier {args.cls_model}" if cls else ""), flush=True)
    except BaseException:
        traceback.print_exc(); status["msg"] = "model load failed - see terminal"; return

    last_id = None
    while True:
        try:
            img = latest["img"]
            if img is None or id(img) == last_id:
                time.sleep(0.005); continue
            last_id = id(img)
            t0 = time.monotonic()
            kw = dict(imgsz=args.imgsz, conf=args.conf, device=DEVICE, half=USE_CUDA, verbose=False, classes=keep)
            if args.nms_free: kw["nms"] = False
            r = det.predict(img, **kw)[0] if args.no_track else det.track(img, persist=True, **kw)[0]

            objs = []
            if len(r.boxes):
                xyxy = r.boxes.xyxy.cpu().numpy()
                confs = r.boxes.conf.cpu().numpy()
                clss = r.boxes.cls.cpu().numpy().astype(int)
                ids = r.boxes.id.cpu().numpy().astype(int) if r.boxes.id is not None else [None] * len(xyxy)
                for b, cf, c, tid in zip(xyxy, confs, clss, ids):
                    objs.append([b, float(cf), det.names[c], tid, None])

            if cls and args.cls and objs:
                order = sorted(range(len(objs)), key=lambda i: -(objs[i][0][2] - objs[i][0][0]) * (objs[i][0][3] - objs[i][0][1]))
                crops, idx = [], []
                H, W = img.shape[:2]
                for i in order[:args.max_crops]:
                    x1, y1, x2, y2 = [int(v) for v in objs[i][0]]
                    x1, y1, x2, y2 = max(x1, 0), max(y1, 0), min(x2, W), min(y2, H)
                    if x2 - x1 >= 16 and y2 - y1 >= 16:
                        crops.append(img[y1:y2, x1:x2]); idx.append(i)
                if crops:
                    for i, cr in zip(idx, cls.predict(crops, imgsz=224, device=DEVICE, half=USE_CUDA, verbose=False)):
                        p, lab = top_labels(cr, 1)[0]
                        objs[i][4] = f"{lab} {p:.0%}"

            scene = top_labels(cls.predict(img, imgsz=224, device=DEVICE, half=USE_CUDA, verbose=False)[0]) \
                if (cls and args.scene) else None
            result["v"] = (objs, scene, int((time.monotonic() - t0) * 1000))
        except Exception:
            traceback.print_exc(); status["msg"] = "inference error - see terminal"; time.sleep(1)


threading.Thread(target=reader, daemon=True).start()
threading.Thread(target=predictor, daemon=True).start()


def text(img, s, org, color=(255, 255, 255), scale=0.6):
    cv2.putText(img, s, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), 4, cv2.LINE_AA)
    cv2.putText(img, s, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, 2, cv2.LINE_AA)


def color_for(name):
    h = abs(hash(name)) % 180
    return tuple(int(v) for v in cv2.cvtColor(np.uint8([[[h, 220, 255]]]), cv2.COLOR_HSV2BGR)[0, 0])


cv2.namedWindow("YOLO26", cv2.WINDOW_NORMAL)
cv2.resizeWindow("YOLO26", 700, 800)
try:
    while True:
        img = latest["img"]
        if img is None:
            blank = np.zeros((480, 640, 3), np.uint8)
            text(blank, status["msg"] or "waiting for frames...", (12, 40))
            cv2.imshow("YOLO26", blank)
            if cv2.waitKey(30) == 27: break
            continue
        view = img.copy()
        res = result["v"]
        if res is None:
            text(view, status["msg"] or "waiting for first result...", (12, 40), scale=0.7)
        else:
            objs, scene, ms = res
            for b, cf, name, tid, cl in objs:
                col = color_for(name)
                x1, y1, x2, y2 = [int(v) for v in b]
                cv2.rectangle(view, (x1, y1), (x2, y2), col, 2)
                label = (f"#{tid} " if tid is not None else "") + f"{name} {cf:.0%}"
                text(view, label, (x1, max(y1 - 8, 18)), col, 0.55)
                if cl: text(view, f"-> {cl}", (x1, min(y2 + 18, view.shape[0] - 5)), (255, 255, 255), 0.5)
            counts = collections.Counter(o[2] for o in objs)
            y = 30
            if scene:
                text(view, "SCENE: " + ", ".join(f"{l} {p:.0%}" for p, l in scene), (12, y), (255, 220, 120), 0.55); y += 28
            text(view, ", ".join(f"{n} x{c}" for n, c in counts.most_common()) or "no objects", (12, y), (80, 255, 80), 0.6)
            text(view, f"{ms} ms ({DEVICE})", (12, view.shape[0] - 14), scale=0.5)
            if status["msg"]: text(view, status["msg"], (12, y + 28), (80, 80, 255), 0.55)
        cv2.imshow("YOLO26", view)
        if cv2.waitKey(1) == 27: break  # Esc
finally:
    cv2.destroyAllWindows()