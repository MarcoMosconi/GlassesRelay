# laptop/vjepa_pose.py   —   pip install ultralytics opencv-python numpy torch
# Live person POSE overlay + rule-based pose classification (standing / sitting / lying / arms ...).
#
# Usage: python3 vjepa_pose.py <phone-ip | webcam-index> [--model yolo11n-pose.pt] [--device auto|cuda|cpu]
#        python3 vjepa_pose.py 192.168.0.105 --device cuda
#        python3 vjepa_pose.py 0                      # laptop webcam, handy for testing
import argparse, collections, threading, time, traceback
import cv2, numpy as np, torch
from ultralytics import YOLO

ap = argparse.ArgumentParser()
ap.add_argument("source", help="phone IP (stream at :8080/stream) or a webcam index like 0")
ap.add_argument("--model", default="yolo11n-pose.pt", help="yolo11n/s/m/l/x-pose.pt (bigger = more accurate, slower)")
ap.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
ap.add_argument("--imgsz", type=int, default=640)
ap.add_argument("--det-conf", type=float, default=0.4, help="person detection confidence")
ap.add_argument("--kp-conf", type=float, default=0.5, help="min keypoint confidence used by the classifier")
ap.add_argument("--smooth", type=int, default=5, help="majority-vote window for the main person's label")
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
result = {"v": None}                   # (list of (kpts, conf, box, label), ms)
status = {"msg": "starting..."}

SKELETON = [(0, 1), (0, 2), (1, 3), (2, 4), (5, 6), (5, 7), (7, 9), (6, 8), (8, 10),
            (5, 11), (6, 12), (11, 12), (11, 13), (13, 15), (12, 14), (14, 16)]
NOSE, LSH, RSH, LEL, REL, LWR, RWR, LHP, RHP, LKN, RKN, LAN, RAN = 0, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16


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


def angle(a, b, c):
    """Angle at b (degrees) formed by a-b-c."""
    v1, v2 = a - b, c - b
    cosv = np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2) + 1e-9)
    return float(np.degrees(np.arccos(np.clip(cosv, -1, 1))))


def classify(k, c):
    """k: (17,2) pixel coords, c: (17,) confidences. Returns a label string.
    'left'/'right' are the person's own left/right (COCO convention)."""
    ok = lambda i: c[i] >= args.kp_conf
    if not (ok(LSH) and ok(RSH)):
        return "unknown (shoulders not visible)"
    sh = (k[LSH] + k[RSH]) / 2
    sw = np.linalg.norm(k[LSH] - k[RSH])
    hips = [i for i in (LHP, RHP) if ok(i)]
    if hips:
        hip = np.mean([k[i] for i in hips], axis=0)
        torso = np.linalg.norm(hip - sh)
        vec = hip - sh
        if abs(vec[0]) > abs(vec[1]):
            posture = "lying"
        else:
            dys, angs = [], []
            for h, kn, an in ((LHP, LKN, LAN), (RHP, RKN, RAN)):
                if ok(h) and ok(kn):
                    dys.append((k[kn][1] - k[h][1]) / max(torso, 1))
                    if ok(an): angs.append(angle(k[h], k[kn], k[an]))
            if not dys:
                posture = "upper body"
            elif np.mean(dys) < 0.45:
                posture = "sitting"
            elif angs and np.mean(angs) < 125:
                posture = "crouching"
            else:
                posture = "standing"
    else:
        torso, posture = 1.4 * sw, "upper body"

    scale = max(torso, 1.0)
    arms = {}
    for name, sh_i, wr_i in (("left", LSH, LWR), ("right", RSH, RWR)):
        if not ok(wr_i): arms[name] = "?"; continue
        dy = k[sh_i][1] - k[wr_i][1]                 # >0 means wrist above shoulder
        dx = abs(k[wr_i][0] - k[sh_i][0])
        if dy > 0.25 * scale: arms[name] = "up"
        elif abs(dy) < 0.35 * scale and dx > 0.9 * scale: arms[name] = "out"
        else: arms[name] = "down"
    l, r = arms["left"], arms["right"]
    if l == r == "up": arm_s = "both arms up"
    elif l == r == "out": arm_s = "arms out (T-pose)"
    elif l == "up": arm_s = "left arm up"
    elif r == "up": arm_s = "right arm up"
    elif l == "out" or r == "out": arm_s = "one arm out"
    elif l == r == "down": arm_s = "arms down"
    else: arm_s = "arms ?"
    return f"{posture} | {arm_s}"


def predictor():
    try:
        status["msg"] = "loading pose model..."
        model = YOLO(args.model)
        model.predict(np.zeros((480, 640, 3), np.uint8), device=DEVICE, half=USE_CUDA, verbose=False)   # warmup
        status["msg"] = ""
        print(f"ready on {DEVICE}, model {args.model}", flush=True)
    except Exception:
        traceback.print_exc(); status["msg"] = "model load failed - see terminal"; return
    last_id = None
    while True:
        try:
            img = latest["img"]
            if img is None or id(img) == last_id:
                time.sleep(0.005); continue
            last_id = id(img)
            t0 = time.monotonic()
            r = model.predict(img, imgsz=args.imgsz, conf=args.det_conf, device=DEVICE,
                              half=USE_CUDA, verbose=False)[0]
            people = []
            if r.keypoints is not None and len(r.boxes):
                xy = r.keypoints.xy.cpu().numpy()
                cf = r.keypoints.conf.cpu().numpy() if r.keypoints.conf is not None else np.ones(xy.shape[:2])
                boxes = r.boxes.xyxy.cpu().numpy()
                for k, c, b in zip(xy, cf, boxes):
                    people.append((k, c, b, classify(k, c)))
                people.sort(key=lambda p: -(p[2][2] - p[2][0]) * (p[2][3] - p[2][1]))   # largest first
            result["v"] = (people, int((time.monotonic() - t0) * 1000))
        except Exception:
            traceback.print_exc(); status["msg"] = "inference error - see terminal"; time.sleep(1)


threading.Thread(target=reader, daemon=True).start()
threading.Thread(target=predictor, daemon=True).start()


def text(img, s, org, color=(255, 255, 255), scale=0.7):
    cv2.putText(img, s, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), 4, cv2.LINE_AA)
    cv2.putText(img, s, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, 2, cv2.LINE_AA)


def draw_person(view, k, c, box, label, main):
    col = (80, 255, 80) if main else (255, 200, 80)
    for a, b in SKELETON:
        if c[a] >= 0.3 and c[b] >= 0.3:
            cv2.line(view, tuple(int(v) for v in k[a]), tuple(int(v) for v in k[b]), col, 2, cv2.LINE_AA)
    for i in range(17):
        if c[i] >= 0.3:
            p = tuple(int(v) for v in k[i])
            cv2.circle(view, p, 5, (0, 0, 255), -1, cv2.LINE_AA)
            cv2.circle(view, p, 5, (255, 255, 255), 1, cv2.LINE_AA)
    x1, y1 = int(box[0]), int(box[1])
    cv2.rectangle(view, (x1, y1), (int(box[2]), int(box[3])), col, 1)
    text(view, label, (max(x1, 5), max(y1 - 8, 20)), col, 0.55)


votes = collections.deque(maxlen=args.smooth)
last_printed = None
cv2.namedWindow("Pose", cv2.WINDOW_NORMAL)
cv2.resizeWindow("Pose", 600, 800)
try:
    while True:
        img = latest["img"]
        if img is None:
            blank = np.zeros((480, 640, 3), np.uint8)
            text(blank, status["msg"] or "waiting for frames...", (12, 40), scale=0.6)
            cv2.imshow("Pose", blank)
            if cv2.waitKey(30) == 27: break
            continue
        view = img.copy()
        res = result["v"]
        if res is None:
            text(view, status["msg"] or "waiting for first result...", (12, 40))
        else:
            people, ms = res
            for i, (k, c, b, lab) in enumerate(people):
                draw_person(view, k, c, b, lab, main=(i == 0))
            if people:
                votes.append(people[0][3])
                smooth = collections.Counter(votes).most_common(1)[0][0]
                text(view, smooth, (12, 40), (80, 255, 80), 0.8)
                if smooth != last_printed:
                    print(smooth, flush=True); last_printed = smooth
            else:
                votes.clear(); text(view, "no person detected", (12, 40), (150, 150, 150), 0.8)
            text(view, f"{ms} ms ({DEVICE})  people: {len(people)}", (12, view.shape[0] - 14), scale=0.55)
            if status["msg"]: text(view, status["msg"], (12, 75), (80, 80, 255), 0.55)
        cv2.imshow("Pose", view)
        if cv2.waitKey(1) == 27: break  # Esc
finally:
    cv2.destroyAllWindows()