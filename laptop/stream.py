# laptop/stream.py   —   shared glasses-camera reader for the live scripts
# Reads the phone's MJPEG stream in a background thread and keeps:
#   - the newest decoded frame (BGR, for display)
#   - a rolling buffer of RGB frames sampled at a fixed fps, with timestamps (for the models)
import collections, threading, time
import cv2, numpy as np
from record import frames          # MJPEG parser from record.py


def stream_url(phone):
    """'192.168.1.42', '192.168.1.42:8080' or 'http://…' -> http://host:port/stream"""
    host = phone.removeprefix("http://").split("/")[0]
    return f"http://{host if ':' in host else host + ':8080'}/stream"


class FrameBuffer:
    def __init__(self, phone, fps=3.0, seconds=10.0):
        self.url = stream_url(phone)
        self.fps = fps
        self._buf = collections.deque(maxlen=max(2, int(fps * seconds)))   # (monotonic time, RGB frame)
        self._latest = None
        self._lock = threading.Lock()
        threading.Thread(target=self._run, daemon=True).start()

    def _run(self):
        last_sample = 0.0
        while True:
            try:
                for _, jpeg in frames(self.url):
                    img = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
                    if img is None: continue
                    self._latest = img
                    now = time.monotonic()
                    if now - last_sample >= 1.0 / self.fps:
                        last_sample = now
                        with self._lock:
                            self._buf.append((now, cv2.cvtColor(img, cv2.COLOR_BGR2RGB)))
            except (OSError, RuntimeError) as e:
                print(f"stream {self.url}: {e} — retrying in 2s", flush=True)
            time.sleep(2)

    def latest(self):
        """Newest frame (BGR) or None before the first one arrives."""
        return self._latest

    def clip(self, n):
        """The newest n sampled RGB frames (oldest first), or None if fewer are buffered yet."""
        with self._lock:
            if len(self._buf) < n: return None
            return [f for _, f in list(self._buf)[-n:]]

    def recent(self, k, span):
        """Up to k RGB frames spread evenly over the last `span` seconds (oldest first)."""
        now = time.monotonic()
        with self._lock:
            pool = [f for t, f in self._buf if now - t <= span]
        if len(pool) <= k: return pool
        return [pool[round(i * (len(pool) - 1) / (k - 1))] for i in range(k)] if k > 1 else pool[-1:]
