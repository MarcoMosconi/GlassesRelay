# laptop/detect.py   —   pip install ultralytics opencv-python numpy
import sys, threading, time
import cv2, numpy as np
from ultralytics import YOLO
from record import frames          # reuse the MJPEG parser that's already in record.py

url = f"http://{sys.argv[1]}:8080/stream"
latest = {"jpeg": None, "hdr": None}

def reader():
    # Keep only the newest frame so a slow model never builds up a backlog
    while True:
        try:
            for hdr, jpeg in frames(url):
                latest["jpeg"], latest["hdr"] = jpeg, hdr
        except OSError:
            time.sleep(2)

threading.Thread(target=reader, daemon=True).start()
model = YOLO("yolo11n.pt")          # small and fast; use yolo11s/m for better accuracy

last = None
while True:
    jpeg = latest["jpeg"]
    if jpeg is None or jpeg is last:
        time.sleep(0.005); continue
    last = jpeg
    img = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
    res = model(img, verbose=False)[0]
    for b in res.boxes:
        print(latest["hdr"].get("x-glasses-pts-us"), model.names[int(b.cls)], float(b.conf), b.xyxy[0].tolist())
    cv2.namedWindow("object detection", cv2.WINDOW_NORMAL)
    cv2.resizeWindow("object detection", 600, 800)
    cv2.imshow("object detection", res.plot())
    if cv2.waitKey(1) == 27: break  # Esc
