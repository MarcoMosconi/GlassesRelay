# #!/usr/bin/env python3
# """Monocular spatial mapper for the Glasses Relay MJPEG stream (V-JEPA 2 + Depth Anything V2).

# Division of labour
#   * Depth Anything V2 (METRIC checkpoint) maps the scenery: it gives depth in metres for
#     keyframes. Those depths become (a) 3D landmarks for camera tracking and (b) coloured
#     points fused into a global voxel map.
#   * Camera tracking is a fast loop: LK optical flow on every frame, with the camera pose
#     solved by PnP against the keyframe's metric 3D landmarks. Depth therefore supplies the
#     scale directly and nothing depends on the slow depth model's frame rate.
#   * V-JEPA 2 (SSv2 action head) runs in its own thread and supplies motion context: the top
#     actions, and a camera-motion read-out (SSv2 has classes such as "turning the camera
#     left"). That read-out is cross-checked against the visual-odometry motion over the same
#     time window, shown in the HUD, and used to colour the trajectory by motion type.

# Still monocular VO without loop closure or IMU: the map drifts, and the world frame is the
# first camera frame (not gravity aligned).

# Usage: python3 spatial_mapper.py <phone-ip | webcam-index> [--device auto|cuda|cpu]
# Optional: --calib calib.npz with arrays K (3x3) and dist (N,), plus optional size=(w, h).
# """

# import argparse
# import collections
# import math
# import re
# import threading
# import time
# import traceback

# import cv2
# import numpy as np
# import torch

# JEPA_REPO = "facebook/vjepa2-vitl-fpc16-256-ssv2"
# DEPTH_REPOS = {
#     "indoor": "depth-anything/Depth-Anything-V2-Metric-Indoor-Small-hf",
#     "outdoor": "depth-anything/Depth-Anything-V2-Metric-Outdoor-Small-hf",
# }
# JEPA_FRAMES = 16
# CAM_MIN = 0.12  # minimum probability for a V-JEPA camera-motion class to count

# # SSv2 camera-motion classes (matched against the model's id2label, lower-cased).
# CAM_PATTERNS = {
#     "turn left": r"turning the camera left",
#     "turn right": r"turning the camera right",
#     "tilt up": r"turning the camera up",
#     "tilt down": r"turning the camera down",
#     "approach": r"approaching .* with (your|the) camera",
#     "retreat": r"moving away from .* with (your|the) camera",
# }
# CAM_TAG = {"turn left": 1, "turn right": 1, "tilt up": 2, "tilt down": 2,
#            "approach": 3, "retreat": 3}
# TAG_COLORS = {0: (170, 170, 170), 1: (0, 160, 255), 2: (255, 170, 60), 3: (80, 230, 80)}  # BGR

# LK = dict(winSize=(21, 21), maxLevel=3,
#           criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01))

# args = None
# DEVICE = torch.device("cpu")
# DEPTH_DTYPE = torch.float32
# JEPA_DTYPE = torch.float32
# CALIB = None
# JEPA = None
# TF = {}


# # --------------------------------------------------------------------------- shared state
# class Mailbox:
#     """Single-slot mailbox: newest item wins, readers never block the writer."""

#     def __init__(self):
#         self.cv = threading.Condition()
#         self.item = None

#     def put(self, item):
#         with self.cv:
#             self.item = item
#             self.cv.notify()

#     def take(self, timeout=0.0):
#         with self.cv:
#             if self.item is None and timeout > 0:
#                 self.cv.wait(timeout)
#             item, self.item = self.item, None
#         return item


# class Shared:
#     def __init__(self):
#         self.lock = threading.Lock()
#         self.frame = None
#         self.frame_seq = 0
#         self.K_full = None
#         self.dist = None
#         self.undistort_maps = None
#         self.reset_id = 0
#         self.R = np.eye(3)
#         self.p = np.zeros(3)
#         self.tracking = False
#         self.inliers = 0
#         self.keyframes = 0
#         self.status = "starting"
#         self.depth_status = "loading depth model..."
#         self.depth_preview = None
#         self.depth_ms = 0.0
#         self.path = []  # (position, motion tag)
#         self.pose_hist = collections.deque(maxlen=1500)  # (t, R, p)
#         self.jepa_tag = 0
#         self.jepa = dict(status="loading V-JEPA 2...", top=[], cam={}, best=None,
#                          vo=None, vo_stats=None, agree="n/a")


# S = Shared()


# def rot_angle(R):
#     return math.acos(float(np.clip((np.trace(R) - 1.0) / 2.0, -1.0, 1.0)))


# def wrap_pi(a):
#     return (a + math.pi) % (2 * math.pi) - math.pi


# # --------------------------------------------------------------------------- voxel map
# class VoxelMap:
#     """Global colour voxel map in metres. Fusing keyframes into voxels averages out depth
#     noise and keeps memory bounded, unlike stacking raw per-frame meshes."""

#     OFF = 1 << 20

#     def __init__(self, voxel, max_voxels):
#         self.vs = voxel
#         self.max = max_voxels
#         self.lock = threading.Lock()
#         self.version = 0
#         self._cache = None
#         self.clear()

#     def clear(self):
#         with self.lock:
#             self.key = np.empty(0, np.int64)
#             self.psum = np.empty((0, 3))
#             self.csum = np.empty((0, 3))
#             self.cnt = np.empty(0)
#             self.obs = np.empty(0, np.int32)
#             self.kf = np.empty(0, np.int32)
#             self.version += 1
#             self._cache = None

#     def __len__(self):
#         return len(self.key)

#     def add(self, pts, rgb, kf_id):
#         if len(pts) == 0:
#             return
#         idx = np.floor(pts / self.vs).astype(np.int64) + self.OFF
#         idx = np.clip(idx, 0, (1 << 21) - 1)
#         key = (idx[:, 0] << 42) | (idx[:, 1] << 21) | idx[:, 2]
#         uk, inv = np.unique(key, return_inverse=True)
#         inv = inv.ravel()
#         n = len(uk)
#         psum = np.stack([np.bincount(inv, weights=pts[:, i], minlength=n) for i in range(3)], 1)
#         csum = np.stack([np.bincount(inv, weights=rgb[:, i].astype(np.float64), minlength=n)
#                          for i in range(3)], 1)
#         cnt = np.bincount(inv, minlength=n).astype(np.float64)
#         with self.lock:
#             n_old = len(self.key)
#             allk = np.concatenate((self.key, uk))
#             u2, inv2 = np.unique(allk, return_inverse=True)
#             inv2 = inv2.ravel()
#             m = len(u2)

#             def merge(old, new):
#                 if old.ndim == 1:
#                     return np.bincount(inv2, weights=np.concatenate((old, new)), minlength=m)
#                 return np.stack([np.bincount(inv2, weights=np.concatenate((old[:, i], new[:, i])),
#                                              minlength=m) for i in range(old.shape[1])], 1)

#             self.psum = merge(self.psum, psum)
#             self.csum = merge(self.csum, csum)
#             self.cnt = merge(self.cnt, cnt)
#             obs = np.bincount(inv2, weights=np.concatenate(
#                 (self.obs.astype(np.float64), np.ones(n))), minlength=m).astype(np.int32)
#             kf = np.zeros(m, np.int32)
#             kf[inv2[:n_old]] = self.kf
#             kf[inv2[n_old:]] = kf_id  # newest keyframe id is always the largest
#             self.key, self.obs, self.kf = u2, obs, kf
#             if m > self.max:  # forget the oldest voxels first
#                 sel = np.sort(np.argpartition(-kf, self.max - 1)[:self.max])
#                 self.key, self.psum, self.csum = self.key[sel], self.psum[sel], self.csum[sel]
#                 self.cnt, self.obs, self.kf = self.cnt[sel], self.obs[sel], self.kf[sel]
#             self.version += 1
#             self._cache = None

#     def snapshot(self, min_obs=1, cap=120000):
#         """Return (positions float32 Nx3, colours uint8 RGB Nx3, version)."""
#         with self.lock:
#             if self._cache is not None and self._cache[0] == min_obs and self._cache[1] == cap:
#                 return self._cache[2], self._cache[3], self.version
#             keep = self.obs >= min_obs
#             if keep.sum() < 50:
#                 keep = np.ones(len(self.key), bool)
#             c = np.maximum(self.cnt[keep], 1.0)[:, None]
#             pos = (self.psum[keep] / c).astype(np.float32)
#             col = np.clip(self.csum[keep] / c, 0, 255).astype(np.uint8)
#             if len(pos) > cap:
#                 sel = np.random.default_rng(1).permutation(len(pos))[:cap]
#                 pos, col = pos[sel], col[sel]
#             self._cache = (min_obs, cap, pos, col)
#             return pos, col, self.version


# VOX = None


# # --------------------------------------------------------------------------- frame input
# def undistort(image):
#     if S.undistort_maps is None:
#         K, dist, size = CALIB
#         h, w = image.shape[:2]
#         K = K.copy()
#         if size:
#             K[0] *= w / size[0]
#             K[1] *= h / size[1]
#         S.K_full, S.dist = K, dist
#         S.undistort_maps = cv2.initUndistortRectifyMap(K, dist, None, K, (w, h), cv2.CV_16SC2)
#     return cv2.remap(image, S.undistort_maps[0], S.undistort_maps[1], cv2.INTER_LINEAR)


# def publish_frame(image):
#     if CALIB is not None:
#         image = undistort(image)
#     with S.lock:
#         S.frame = image
#         S.frame_seq += 1
#     if JEPA is not None:
#         JEPA.push(image)


# def stream_reader():
#     if args.source.isdigit():
#         cap = cv2.VideoCapture(int(args.source))
#         while True:
#             ok, image = cap.read()
#             if ok:
#                 publish_frame(image)
#             else:
#                 time.sleep(0.05)
#     else:
#         from record import frames

#         host = args.source.replace("http://", "").replace("https://", "").split("/")[0]
#         if ":" not in host:
#             host += ":8080"
#         url = f"http://{host}/stream"
#         print(f"Connecting to {url}", flush=True)
#         while True:
#             try:
#                 for _headers, jpeg in frames(url):
#                     image = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
#                     if image is not None:
#                         publish_frame(image)
#             except Exception as exc:
#                 with S.lock:
#                     S.status = f"stream reconnecting ({type(exc).__name__})"
#                 time.sleep(1.5)


# def small_image(image):
#     h, w = image.shape[:2]
#     scale = min(1.0, args.max_side / max(h, w))
#     if scale < 1:
#         image = cv2.resize(image, (round(w * scale), round(h * scale)),
#                            interpolation=cv2.INTER_AREA)
#     return image


# def intrinsics(frame_shape, w, h):
#     fh, fw = frame_shape[:2]
#     if S.K_full is not None:
#         K = S.K_full.copy()
#         K[:2] *= w / fw
#         return K
#     f = args.focal_ratio * w
#     return np.array([[f, 0, w / 2], [0, f, h / 2], [0, 0, 1]], dtype=np.float64)


# def lk_track(g0, g1, pts):
#     """Forward-backward checked pyramidal LK. Returns (new points, keep mask)."""
#     p0 = pts.reshape(-1, 1, 2).astype(np.float32)
#     p1, s1, _ = cv2.calcOpticalFlowPyrLK(g0, g1, p0, None, **LK)
#     pb, s2, _ = cv2.calcOpticalFlowPyrLK(g1, g0, p1, None, **LK)
#     fb = np.linalg.norm(p0 - pb, axis=2).ravel()
#     h, w = g1.shape
#     q = p1.reshape(-1, 2)
#     keep = ((s1.ravel() == 1) & (s2.ravel() == 1) & (fb < 1.0) &
#             (q[:, 0] >= 0) & (q[:, 0] < w - 1) & (q[:, 1] >= 0) & (q[:, 1] < h - 1))
#     return q, keep


# # --------------------------------------------------------------------------- tracker
# class Tracker(threading.Thread):
#     """Per-frame camera tracking: LK flow + PnP against the keyframe's metric landmarks."""

#     def __init__(self, depth_box, result_box):
#         super().__init__(daemon=True)
#         self.depth_box, self.result_box = depth_box, result_box
#         self.reset_id = 0
#         self.reset()

#     def reset(self):
#         self.prev_gray, self.prev_seq = None, -1
#         self.obj = self.pts = None
#         self.kf_R, self.kf_p, self.kf_n0, self.kf_z = np.eye(3), np.zeros(3), 1, 2.0
#         self.R, self.p = np.eye(3), np.zeros(3)
#         self.pending, self.last_req, self.lost = False, 0.0, 0
#         self.integrate_next, self.inliers, self.tracking = True, 0, False

#     def run(self):
#         seen = 0
#         while True:
#             with S.lock:
#                 img, seq, rid = S.frame, S.frame_seq, S.reset_id
#             if rid != self.reset_id:
#                 self.reset()
#                 self.reset_id = rid
#             if img is None or seq == seen:
#                 time.sleep(0.004)
#                 continue
#             seen = seq
#             try:
#                 self.step(img, seq)
#             except Exception as exc:
#                 traceback.print_exc()
#                 with S.lock:
#                     S.status = f"tracker error: {type(exc).__name__} (see terminal)"
#                 time.sleep(0.5)

#     # -- keyframes ---------------------------------------------------------------------
#     def request(self, small, gray, K, seq, now):
#         self.depth_box.put(dict(reset_id=self.reset_id, seq=seq, bgr=small, gray=gray, K=K,
#                                 R=self.R.copy(), p=self.p.copy(),
#                                 integrate=self.integrate_next))
#         self.pending, self.last_req = True, now

#     def adopt(self, res):
#         """Turn a depth result into a new set of metric 3D landmarks and keep tracking."""
#         depth, valid, gray_k, K = res["depth"], res["valid"], res["gray"], res["K"]
#         h, w = depth.shape
#         pts = cv2.goodFeaturesToTrack(gray_k, 600, 0.004, 7,
#                                       mask=valid.astype(np.uint8) * 255)
#         if pts is None or len(pts) < 30:
#             return False
#         pts = pts.reshape(-1, 2)
#         xi = np.clip(np.rint(pts[:, 0]).astype(int), 0, w - 1)
#         yi = np.clip(np.rint(pts[:, 1]).astype(int), 0, h - 1)
#         z = depth[yi, xi].astype(np.float64)
#         obj = np.column_stack(((pts[:, 0] - K[0, 2]) * z / K[0, 0],
#                                (pts[:, 1] - K[1, 2]) * z / K[1, 1], z))
#         cur = pts
#         if res["seq"] != self.prev_seq and self.prev_gray is not None:
#             # The keyframe image is a few frames old: carry its landmarks to the newest frame.
#             cur, keep = lk_track(gray_k, self.prev_gray, pts)
#             obj, cur, z = obj[keep], cur[keep], z[keep]
#         if len(obj) < 25:
#             return False
#         self.obj, self.pts = obj, cur.astype(np.float64)
#         self.kf_R, self.kf_p = res["R"].copy(), res["p"].copy()
#         self.kf_n0, self.kf_z = len(obj), float(np.median(z))
#         self.lost, self.tracking, self.integrate_next = 0, True, True
#         with S.lock:
#             S.keyframes += 1
#         return True

#     # -- pose ----------------------------------------------------------------------------
#     def track(self, gray, K):
#         q, keep = lk_track(self.prev_gray, gray, self.pts)
#         obj, pts = self.obj[keep], q[keep].astype(np.float64)
#         if len(obj) < 10:
#             self.obj = self.pts = None
#             return False
#         self.obj, self.pts = obj, pts
#         ok, rvec, tvec, inl = cv2.solvePnPRansac(
#             obj, pts, K, None, iterationsCount=150, reprojectionError=3.0,
#             confidence=0.995, flags=cv2.SOLVEPNP_EPNP)
#         if not ok or inl is None or len(inl) < 10:
#             return False
#         inl = inl.ravel()
#         rvec, tvec = cv2.solvePnPRefineLM(obj[inl], pts[inl], K, None, rvec, tvec)
#         R_ck, _ = cv2.Rodrigues(rvec)
#         t = tvec.reshape(3)
#         # X_cur = R_ck X_kf + t  ->  camera-to-world pose of the current frame.
#         R_wc = self.kf_R @ R_ck.T
#         p_wc = self.kf_p - R_wc @ t
#         if (np.linalg.norm(p_wc - self.p) > 0.6 or rot_angle(self.R.T @ R_wc) > math.radians(35)
#                 or not np.isfinite(p_wc).all()):
#             return False  # implausible jump between consecutive frames: do not trust it
#         self.R, self.p, self.inliers = R_wc, p_wc, len(inl)
#         self.obj, self.pts = obj[inl], pts[inl]
#         return True

#     def step(self, img, seq):
#         small = small_image(img)
#         h, w = small.shape[:2]
#         gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
#         K = intrinsics(img.shape, w, h)
#         now = time.monotonic()

#         res = self.result_box.take()
#         if res is not None and res["reset_id"] == self.reset_id:
#             self.pending = False
#             if res["depth"] is not None:
#                 self.adopt(res)

#         status = ""
#         if self.obj is None:
#             self.tracking = False
#             if not self.pending and now - self.last_req > 0.3:
#                 self.request(small, gray, K, seq, now)
#             status = ("waiting for first depth keyframe" if not S.keyframes
#                       else "tracking lost - relocalizing (map paused)")
#         else:
#             if self.track(gray, K):
#                 self.lost, self.tracking = 0, True
#                 baseline = float(np.linalg.norm(self.p - self.kf_p))
#                 angle = rot_angle(self.kf_R.T @ self.R)
#                 need = (self.inliers < max(30, 0.45 * self.kf_n0) or
#                         baseline > float(np.clip(0.18 * self.kf_z, 0.08, 0.6)) or
#                         angle > math.radians(18))
#                 if need and not self.pending and now - self.last_req > 0.25:
#                     self.request(small, gray, K, seq, now)
#                 status = "TRACKING | metric PnP"
#             else:
#                 self.lost += 1
#                 if self.lost >= 4 or self.obj is None:
#                     self.obj = self.pts = None
#                     self.integrate_next = False  # recovery keyframe starts at a stale pose
#                     self.tracking = False
#                 status = "pose rejected - holding last pose"
#         self.prev_gray, self.prev_seq = gray, seq

#         with S.lock:
#             S.R, S.p, S.tracking, S.inliers, S.status = (
#                 self.R.copy(), self.p.copy(), self.tracking, self.inliers, status)
#             if self.tracking:
#                 S.pose_hist.append((now, self.R.copy(), self.p.copy()))
#                 if not S.path or np.linalg.norm(self.p - S.path[-1][0]) > 0.03:
#                     S.path.append((self.p.copy(), S.jepa_tag))
#                     if len(S.path) > 4000:
#                         S.path = S.path[-3000:]


# # --------------------------------------------------------------------------- depth worker
# class DepthWorker(threading.Thread):
#     def __init__(self, depth_box, result_box):
#         super().__init__(daemon=True)
#         self.depth_box, self.result_box = depth_box, result_box
#         self.kf_counter = 0

#     def load(self):
#         repo = args.depth_model or DEPTH_REPOS[args.scene]
#         self.metric = "metric" in repo.lower()
#         if not self.metric:
#             print("WARNING: relative-depth checkpoint selected. Depth is rescaled per frame, so "
#                   "scale is NOT consistent between keyframes. Use a *Metric* checkpoint.",
#                   flush=True)
#         self.model = TF["depth"].from_pretrained(repo).eval().to(
#             DEVICE, dtype=DEPTH_DTYPE)
#         self.mean = np.array([0.485, 0.456, 0.406], np.float32)
#         self.std = np.array([0.229, 0.224, 0.225], np.float32)
#         self.res = args.depth_res or (518 if DEVICE.type == "cuda" else 392)

#     def infer(self, bgr):
#         h, w = bgr.shape[:2]
#         s = self.res / max(h, w)
#         nw, nh = max(14, round(w * s / 14) * 14), max(14, round(h * s / 14) * 14)
#         rgb = cv2.cvtColor(cv2.resize(bgr, (nw, nh), interpolation=cv2.INTER_CUBIC),
#                            cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
#         x = torch.from_numpy(((rgb - self.mean) / self.std).transpose(2, 0, 1)[None].copy())
#         with torch.inference_mode():
#             out = self.model(pixel_values=x.to(DEVICE, dtype=DEPTH_DTYPE)).predicted_depth
#             out = torch.nn.functional.interpolate(out.unsqueeze(1).float(), size=(h, w),
#                                                   mode="bilinear", align_corners=False)
#         d = out[0, 0].cpu().numpy().astype(np.float32)
#         d = np.nan_to_num(d, nan=0.0, posinf=0.0, neginf=0.0)
#         if self.metric:
#             return np.clip(d, 0.05, 80.0)
#         disp = np.maximum(d, 1e-3 * max(float(d.max()), 1e-6))  # relative model: inverse depth
#         depth = 1.0 / disp
#         c = depth[int(h * 0.15):int(h * 0.9), int(w * 0.15):int(w * 0.85)]
#         return depth * (2.0 / max(float(np.median(c)), 1e-6))

#     @staticmethod
#     def valid_mask(depth):
#         """In-range depth away from depth discontinuities (flying pixels at object edges)."""
#         good = (depth > 0.25) & (depth < args.max_depth)
#         grad = np.hypot(cv2.Sobel(depth, cv2.CV_32F, 1, 0, ksize=3),
#                         cv2.Sobel(depth, cv2.CV_32F, 0, 1, ksize=3)) / 8.0
#         edge = (grad / np.maximum(depth, 1e-3) > 0.04).astype(np.uint8)
#         edge = cv2.dilate(edge, np.ones((3, 3), np.uint8)) > 0
#         return good & ~edge

#     def integrate(self, req, depth, valid):
#         h, w = depth.shape
#         K = req["K"]
#         step = 4
#         uu, vv = np.meshgrid(np.arange(step // 2, w, step), np.arange(step // 2, h, step))
#         ok = valid[vv, uu]
#         uu, vv = uu[ok], vv[ok]
#         z = depth[vv, uu].astype(np.float64)
#         cam = np.column_stack(((uu - K[0, 2]) * z / K[0, 0], (vv - K[1, 2]) * z / K[1, 1], z))
#         world = cam @ req["R"].T + req["p"]
#         rgb = cv2.cvtColor(req["bgr"], cv2.COLOR_BGR2RGB)[vv, uu]
#         self.kf_counter += 1
#         VOX.add(world, rgb, self.kf_counter)

#     def run(self):
#         try:
#             self.load()
#         except Exception as exc:
#             traceback.print_exc()
#             with S.lock:
#                 S.depth_status = f"depth load failed: {type(exc).__name__} (see terminal)"
#             return
#         with S.lock:
#             S.depth_status = f"Depth Anything V2 ready on {DEVICE.type}"
#         while True:
#             req = self.depth_box.take(0.25)
#             if req is None or req["reset_id"] != S.reset_id:
#                 continue
#             try:
#                 t0 = time.monotonic()
#                 depth = self.infer(req["bgr"])
#                 valid = self.valid_mask(depth)
#                 self.result_box.put(dict(req, depth=depth, valid=valid))
#                 if req["integrate"] and req["reset_id"] == S.reset_id:
#                     self.integrate(req, depth, valid)
#                 d8 = np.clip(depth / args.max_depth * 255, 0, 255).astype(np.uint8)
#                 prev = cv2.applyColorMap(d8, cv2.COLORMAP_TURBO)
#                 prev[~valid] = (prev[~valid] * 0.25).astype(np.uint8)
#                 with S.lock:
#                     S.depth_preview = cv2.resize(prev, (240, 150), interpolation=cv2.INTER_AREA)
#                     S.depth_ms = (time.monotonic() - t0) * 1000
#             except Exception as exc:
#                 traceback.print_exc()
#                 self.result_box.put(dict(reset_id=req["reset_id"], depth=None))
#                 with S.lock:
#                     S.depth_status = f"depth error: {type(exc).__name__} (see terminal)"
#                 time.sleep(0.5)


# # --------------------------------------------------------------------------- V-JEPA worker
# def vo_motion_class(st):
#     if st is None:
#         return None
#     cands = []
#     if abs(st["yaw"]) > 10:
#         cands.append((abs(st["yaw"]) / 10, "turn right" if st["yaw"] > 0 else "turn left"))
#     if abs(st["pitch"]) > 8:
#         cands.append((abs(st["pitch"]) / 8, "tilt down" if st["pitch"] > 0 else "tilt up"))
#     if abs(st["forward"]) > 0.3:
#         cands.append((abs(st["forward"]) / 0.3, "approach" if st["forward"] > 0 else "retreat"))
#     return max(cands)[1] if cands else "steady"


# def vo_window_stats(t0, t1):
#     """Net camera motion from tracked poses between two timestamps (camera frame: x right,
#     y down, z forward, so heading = atan2(x, z) and looking down = positive y)."""
#     with S.lock:
#         seg = [h for h in S.pose_hist if t0 <= h[0] <= t1]
#     if len(seg) < 5:
#         return None
#     (_, R0, p0), (_, R1, p1) = seg[0], seg[-1]
#     f0, f1 = R0[:, 2], R1[:, 2]
#     yaw = math.degrees(wrap_pi(math.atan2(f1[0], f1[2]) - math.atan2(f0[0], f0[2])))
#     pitch = math.degrees(math.asin(float(np.clip(f1[1], -1, 1))) -
#                          math.asin(float(np.clip(f0[1], -1, 1))))
#     d = R0.T @ (p1 - p0)
#     return dict(yaw=yaw, pitch=pitch, forward=float(d[2]), right=float(d[0]))


# class JepaWorker(threading.Thread):
#     """V-JEPA 2 runs independently so its latency can never stall camera tracking."""

#     def __init__(self):
#         super().__init__(daemon=True)
#         self.buf = collections.deque(maxlen=JEPA_FRAMES)
#         self.buf_lock = threading.Lock()
#         self.step = args.jepa_span / JEPA_FRAMES
#         self.last_push = 0.0

#     def push(self, image):
#         now = time.monotonic()
#         if now - self.last_push < self.step:
#             return
#         self.last_push = now
#         h, w = image.shape[:2]
#         s = 256.0 / min(h, w)  # keep aspect; the processor centre-crops like in training
#         small = cv2.resize(image, (max(256, round(w * s)), max(256, round(h * s))),
#                            interpolation=cv2.INTER_AREA)
#         with self.buf_lock:
#             self.buf.append((now, cv2.cvtColor(small, cv2.COLOR_BGR2RGB)))

#     def load(self):
#         self.processor = TF["video_processor"].from_pretrained(args.jepa_model)
#         model = TF["video_model"].from_pretrained(args.jepa_model).eval()
#         if DEVICE.type == "cpu":
#             model = torch.ao.quantization.quantize_dynamic(model, {torch.nn.Linear},
#                                                            dtype=torch.qint8)
#         else:
#             model = model.to(DEVICE, dtype=JEPA_DTYPE)
#         self.model = model
#         self.labels = model.config.id2label
#         self.cam_idx = {name: [int(i) for i, lab in self.labels.items()
#                                if re.search(pat, str(lab).lower())]
#                         for name, pat in CAM_PATTERNS.items()}
#         if not any(self.cam_idx.values()):
#             print("WARNING: no camera-motion classes found in this checkpoint's labels; "
#                   "VO/JEPA cross-check disabled.", flush=True)

#     def run(self):
#         try:
#             self.load()
#         except Exception as exc:
#             traceback.print_exc()
#             with S.lock:
#                 S.jepa["status"] = f"V-JEPA load failed: {type(exc).__name__} (see terminal)"
#             return
#         with S.lock:
#             S.jepa["status"] = f"V-JEPA 2 ready on {DEVICE.type}; collecting frames..."
#         last = 0.0
#         while True:
#             now = time.monotonic()
#             with self.buf_lock:
#                 items = list(self.buf)
#             if (len(items) < JEPA_FRAMES or now - last < args.jepa_interval or
#                     now - items[-1][0] > 3 * self.step + 1.0):
#                 time.sleep(0.1)
#                 continue
#             try:
#                 clip = np.stack([f for _, f in items])  # T,H,W,3 uint8
#                 inputs = self.processor(clip, return_tensors="pt")
#                 inputs = {k: (v.to(DEVICE, dtype=JEPA_DTYPE) if v.is_floating_point()
#                               else v.to(DEVICE)) for k, v in inputs.items()}
#                 with torch.inference_mode():
#                     logits = self.model(**inputs).logits.float()[0]
#                 probs = logits.softmax(-1).cpu().numpy()
#                 top = [(str(self.labels[int(i)]), float(probs[i]))
#                        for i in np.argsort(-probs)[:3]]
#                 cam = {n: float(probs[ix].sum()) for n, ix in self.cam_idx.items() if ix}
#                 best = max(cam, key=cam.get) if cam else None
#                 if best is not None and cam[best] < CAM_MIN:
#                     best = None
#                 stats = vo_window_stats(items[0][0], items[-1][0])
#                 vo = vo_motion_class(stats)
#                 agree = "n/a" if (best is None or vo is None) else (
#                     "agree" if vo == best else "differ")
#                 with S.lock:
#                     S.jepa = dict(status="V-JEPA 2 running", top=top, cam=cam, best=best,
#                                   vo=vo, vo_stats=stats, agree=agree)
#                     S.jepa_tag = CAM_TAG.get(best, 0) if best else 0
#                 last = time.monotonic()
#             except Exception as exc:
#                 traceback.print_exc()
#                 with S.lock:
#                     S.jepa["status"] = f"V-JEPA error: {type(exc).__name__} (see terminal)"
#                 time.sleep(2)


# # --------------------------------------------------------------------------- views
# def fill_holes(img, occ, k):
#     m = occ.astype(np.float32)
#     num = cv2.blur(img.astype(np.float32) * m[..., None], (k, k))
#     den = cv2.blur(m, (k, k))
#     new = (occ == 0) & (den > 0.12)
#     fill = num / np.maximum(den, 1e-4)[..., None]
#     img[new] = fill[new].astype(np.uint8)
#     occ[new] = 1


# def topdown_map(pos, col, position, R, path, size=220, radius=4.5):
#     """Heading-up top-down minimap in metres, coloured by height above/below the camera."""
#     canvas = np.full((size, size, 3), (22, 25, 29), np.uint8)
#     cx, cy = size // 2, int(size * 0.80)
#     s = (size * 0.5 - 4) / radius
#     for r in (1, 2, 3, 4):
#         cv2.circle(canvas, (cx, cy), int(r * s), (46, 52, 58), 1, cv2.LINE_AA)
#     if len(pos):
#         local = (pos - position) @ R
#         px = np.rint(cx + local[:, 0] * s).astype(int)
#         py = np.rint(cy - local[:, 2] * s).astype(int)
#         ok = ((px >= 1) & (px < size - 2) & (py >= 1) & (py < size - 2) &
#               (np.abs(local[:, 1]) < 2.5))
#         if ok.any():
#             height = -local[ok, 1]
#             order = np.argsort(height)
#             hh = np.clip((height[order] + 1.5) / 3.0 * 255, 0, 255).astype(np.uint8)
#             colors = cv2.applyColorMap(hh.reshape(-1, 1), cv2.COLORMAP_TURBO).reshape(-1, 3)
#             qx, qy = px[ok][order], py[ok][order]
#             for dx, dy in ((0, 0), (1, 0), (0, 1), (1, 1)):
#                 canvas[qy + dy, qx + dx] = colors
#     if len(path) > 1:
#         pts = (np.array([q[0] for q in path[-600:]]) - position) @ R
#         xy = np.column_stack((cx + pts[:, 0] * s, cy - pts[:, 2] * s))
#         xy = np.clip(xy, -5000, 5000).astype(np.int32)
#         cv2.polylines(canvas, [xy.reshape(-1, 1, 2)], False, (0, 190, 255), 1, cv2.LINE_AA)
#     tri = np.array([[cx, cy - 9], [cx - 5, cy + 5], [cx + 5, cy + 5]], np.int32)
#     cv2.fillConvexPoly(canvas, tri, (40, 255, 100), cv2.LINE_AA)
#     cv2.putText(canvas, "rings: 1 m", (6, size - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.35,
#                 (150, 160, 170), 1, cv2.LINE_AA)
#     cv2.rectangle(canvas, (1, 1), (size - 2, size - 2), (210, 210, 210), 1)
#     return canvas


# EXPLORER_WINDOW = "3D Map Explorer"
# explorer = {"open": False, "focus": np.zeros(3), "yaw": math.pi, "pitch": 0.38, "radius": 5.0,
#             "dragging": False, "mouse": None, "toggle_requested": False}


# def explorer_basis():
#     yaw, pitch, radius = explorer["yaw"], explorer["pitch"], explorer["radius"]
#     offset = radius * np.array([math.sin(yaw) * math.cos(pitch), -math.sin(pitch),
#                                 math.cos(yaw) * math.cos(pitch)])
#     eye = explorer["focus"] + offset
#     fwd = explorer["focus"] - eye
#     fwd /= max(np.linalg.norm(fwd), 1e-6)
#     right = np.cross(fwd, np.array([0.0, -1.0, 0.0]))  # world "up" is -y
#     right /= max(np.linalg.norm(right), 1e-6)
#     up = np.cross(right, fwd)
#     return eye, fwd, right, up


# def render_scene(pos, col, path, position, R, W, H):
#     canvas = np.full((H, W, 3), (16, 20, 25), np.uint8)
#     eye, fwd, right, up = explorer_basis()
#     focal = W * 0.9

#     def project(P):
#         rel = np.atleast_2d(P) - eye
#         z = rel @ fwd
#         zs = np.maximum(z, 0.05)
#         px = np.rint(np.clip(W / 2 + focal * (rel @ right) / zs, -20 * W, 20 * W)).astype(int)
#         py = np.rint(np.clip(H / 2 - focal * (rel @ up) / zs, -20 * H, 20 * H)).astype(int)
#         return px, py, z

#     if len(pos):
#         px, py, z = project(pos)
#         ok = (z > 0.15) & (px >= 0) & (px < W) & (py >= 0) & (py < H)
#         if ok.any():
#             px, py, z = px[ok], py[ok], z[ok]
#             c = col[ok][:, ::-1].astype(np.float32)  # RGB -> BGR
#             order = np.argsort(-z)  # far first, so nearer points overwrite (z-buffer)
#             px, py, z, c = px[order], py[order], z[order], c[order]
#             c = (c * np.clip(1.15 - z * 0.06, 0.45, 1.0)[:, None]).astype(np.uint8)
#             cloud = np.zeros((H, W, 3), np.uint8)
#             occ = np.zeros((H, W), np.uint8)
#             cloud[py, px] = c
#             occ[py, px] = 1
#             for k in (5, 5, 7):
#                 fill_holes(cloud, occ, k)
#             canvas[occ > 0] = cloud[occ > 0]
#     else:
#         cv2.putText(canvas, "Waiting for the first depth keyframes...", (30, H // 2),
#                     cv2.FONT_HERSHEY_SIMPLEX, 0.8, (220, 220, 220), 2, cv2.LINE_AA)

#     if len(path) > 1:  # trajectory coloured by V-JEPA camera-motion class
#         P = np.array([q[0] for q in path[-1500:]])
#         tags = [q[1] for q in path[-1500:]]
#         tx, ty, tz = project(P)
#         for i in range(1, len(P)):
#             if tz[i - 1] > 0.1 and tz[i] > 0.1 and abs(tx[i]) < 4 * W and abs(ty[i]) < 4 * H:
#                 cv2.line(canvas, (int(tx[i - 1]), int(ty[i - 1])), (int(tx[i]), int(ty[i])),
#                          TAG_COLORS.get(tags[i], TAG_COLORS[0]), 2, cv2.LINE_AA)
#     ox, oy, oz = project(position)
#     if oz[0] > 0.1:
#         o = (int(ox[0]), int(oy[0]))
#         cv2.circle(canvas, o, 6, (70, 255, 110), -1)
#         for vec, color in (((0.5, 0, 0), (60, 70, 255)), ((0, 0.5, 0), (60, 255, 90)),
#                            ((0, 0, 0.5), (255, 150, 50))):  # camera X red, Y green, Z blue
#             ax, ay, az = project(position + R @ np.array(vec))
#             if az[0] > 0.1:
#                 cv2.arrowedLine(canvas, o, (int(ax[0]), int(ay[0])), color, 2, tipLength=0.25)
#         half = 0.5 * 0.5 / args.focal_ratio  # frustum drawn at 0.5 m
#         corners = [R @ np.array([sx * half, sy * half * 0.5625, 0.5])
#                    for sx in (-1, 1) for sy in (-1, 1)]
#         for cvec in corners:
#             ax, ay, az = project(position + cvec)
#             if az[0] > 0.1:
#                 cv2.line(canvas, o, (int(ax[0]), int(ay[0])), (200, 200, 200), 1, cv2.LINE_AA)
#     return canvas


# def render_explorer(pos, col, path, position, R, nkf, W=960, H=720):
#     # The cloud is rasterised at 2/3 resolution (about 2x faster) and upscaled; text stays crisp.
#     canvas = cv2.resize(render_scene(pos, col, path, position, R, W * 2 // 3, H * 2 // 3),
#                         (W, H), interpolation=cv2.INTER_LINEAR)
#     cv2.rectangle(canvas, (0, 0), (W - 1, H - 1), (75, 85, 95), 1)
#     cv2.putText(canvas, f"3D MAP | {len(pos)} voxels | {nkf} keyframes | metres",
#                 (18, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (235, 240, 245), 2, cv2.LINE_AA)
#     cv2.putText(canvas, "path: orange=turning  blue=tilting  green=approach/retreat  grey=other",
#                 (18, 54), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (180, 195, 205), 1, cv2.LINE_AA)
#     cv2.putText(canvas, "Drag: orbit  Wheel: zoom  WASD: move  E/C: up/down  F: follow camera  Esc: close",
#                 (18, H - 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (180, 195, 205), 1, cv2.LINE_AA)
#     return canvas


# def follow_camera(position, R):
#     explorer["focus"] = position + R @ np.array([0.0, 0.0, 1.5])
#     fwd = R[:, 2]
#     explorer["yaw"] = float(math.atan2(-fwd[0], -fwd[2]))
#     explorer["pitch"], explorer["radius"] = 0.38, 5.0


# def open_explorer():
#     with S.lock:
#         position, R = S.p.copy(), S.R.copy()
#     follow_camera(position, R)
#     try:
#         cv2.namedWindow(EXPLORER_WINDOW, cv2.WINDOW_NORMAL)
#         cv2.resizeWindow(EXPLORER_WINDOW, 960, 720)
#         cv2.setMouseCallback(EXPLORER_WINDOW, explorer_mouse)
#         explorer["open"] = True
#     except cv2.error as exc:
#         explorer["open"] = False
#         print(f"Could not open 3D map window: {exc}", flush=True)


# def close_explorer():
#     if explorer["open"]:
#         try:
#             cv2.destroyWindow(EXPLORER_WINDOW)
#         except cv2.error:
#             pass
#     explorer.update(open=False, dragging=False, mouse=None)


# def explorer_mouse(event, x, y, flags, _param):
#     if event == cv2.EVENT_LBUTTONDOWN:
#         explorer["dragging"], explorer["mouse"] = True, (x, y)
#     elif event == cv2.EVENT_LBUTTONUP:
#         explorer["dragging"], explorer["mouse"] = False, None
#     elif event == cv2.EVENT_MOUSEMOVE and explorer["dragging"] and explorer["mouse"]:
#         ox, oy = explorer["mouse"]
#         explorer["yaw"] += (x - ox) * 0.008
#         explorer["pitch"] = float(np.clip(explorer["pitch"] + (y - oy) * 0.008, -1.35, 1.35))
#         explorer["mouse"] = (x, y)
#     elif event == cv2.EVENT_MOUSEWHEEL:
#         try:
#             delta = cv2.getMouseWheelDelta(flags)
#         except Exception:
#             delta = 0
#         explorer["radius"] = float(np.clip(explorer["radius"] * (0.88 if delta > 0 else 1.14),
#                                            0.4, 40.0))


# def move_explorer(key):
#     _eye, fwd, _right, _up = explorer_basis()
#     flat = np.array([fwd[0], 0.0, fwd[2]])
#     flat /= max(np.linalg.norm(flat), 1e-6)
#     right = np.array([flat[2], 0.0, -flat[0]])
#     step = max(0.06, explorer["radius"] * 0.035)
#     f = explorer["focus"]
#     if key == ord("w"):
#         f += flat * step
#     elif key == ord("s"):
#         f -= flat * step
#     elif key == ord("a"):
#         f -= right * step
#     elif key == ord("d"):
#         f += right * step
#     elif key == ord("e"):
#         f[1] -= step
#     elif key == ord("c"):
#         f[1] += step


# def put_label(image, label, origin, color=(255, 255, 255), scale=0.48):
#     cv2.putText(image, label, origin, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), 3, cv2.LINE_AA)
#     cv2.putText(image, label, origin, cv2.FONT_HERSHEY_SIMPLEX, scale, color, 1, cv2.LINE_AA)


# def draw_jepa_panel(view, jep, x0, y0):
#     lines = 4 + len(jep["top"])
#     cv2.rectangle(view, (x0, y0), (x0 + 330, y0 + 20 + lines * 17 + 62), (28, 30, 36), -1)
#     cv2.rectangle(view, (x0, y0), (x0 + 330, y0 + 20 + lines * 17 + 62), (140, 150, 160), 1)
#     y = y0 + 16
#     put_label(view, "V-JEPA 2 | motion context", (x0 + 8, y), (140, 220, 255), 0.45)
#     y += 17
#     if not jep["top"]:
#         put_label(view, jep["status"][:50], (x0 + 8, y), (225, 225, 225), 0.4)
#         return
#     for name, prob in jep["top"]:
#         put_label(view, f"{name[:34]} {prob:.0%}", (x0 + 8, y + 3), (235, 235, 235), 0.4)
#         y += 17
#     best, vo = jep["best"] or "none", jep["vo"] or "?"
#     color = {"agree": (100, 255, 140), "differ": (80, 160, 255)}.get(jep["agree"], (200, 200, 200))
#     put_label(view, f"camera: {best} | VO: {vo} | {jep['agree']}", (x0 + 8, y + 4), color, 0.42)
#     y += 20
#     for i, (name, p) in enumerate(jep["cam"].items()):
#         bx, by = x0 + 8 + (i % 2) * 160, y + (i // 2) * 14
#         cv2.rectangle(view, (bx, by), (bx + int(min(1.0, p * 2) * 60), by + 8),
#                       TAG_COLORS[CAM_TAG[name]], -1)
#         put_label(view, f"{name} {p:.0%}", (bx + 64, by + 9), (210, 210, 210), 0.33)


# def video_mouse(event, x, y, _flags, _param):
#     if event == cv2.EVENT_LBUTTONDOWN and 12 <= x <= 190 and 88 <= y <= 126:
#         explorer["toggle_requested"] = True


# def clear_map():
#     global VOX
#     with S.lock:
#         S.reset_id += 1
#         S.R, S.p = np.eye(3), np.zeros(3)
#         S.path.clear()
#         S.pose_hist.clear()
#         S.keyframes, S.inliers, S.tracking = 0, 0, False
#     VOX.clear()
#     print("Map reset", flush=True)


# def main():
#     global args, DEVICE, DEPTH_DTYPE, JEPA_DTYPE, CALIB, JEPA, VOX
#     parser = argparse.ArgumentParser(description="V-JEPA motion context + metric depth map")
#     parser.add_argument("source", help="phone IP / URL using port 8080, or webcam index such as 0")
#     parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
#     parser.add_argument("--scene", choices=("indoor", "outdoor"), default="indoor",
#                         help="selects the metric Depth Anything V2 checkpoint")
#     parser.add_argument("--depth-model", default=None, help="override the depth checkpoint")
#     parser.add_argument("--depth-res", type=int, default=0,
#                         help="long-side depth input size (0 = 518 on CUDA, 392 on CPU)")
#     parser.add_argument("--jepa-model", default=JEPA_REPO)
#     parser.add_argument("--no-jepa", action="store_true", help="debug only: skip V-JEPA")
#     parser.add_argument("--jepa-interval", type=float, default=2.0)
#     parser.add_argument("--jepa-span", type=float, default=3.2,
#                         help="seconds of video covered by the 16 V-JEPA frames")
#     parser.add_argument("--focal-ratio", type=float, default=0.9,
#                         help="focal length / image width when no --calib is given")
#     parser.add_argument("--calib", default=None, help="npz with K, dist and optional size=(w,h)")
#     parser.add_argument("--max-side", type=int, default=512)
#     parser.add_argument("--max-depth", type=float, default=6.0, help="metres kept in the map")
#     parser.add_argument("--voxel", type=float, default=0.06, help="map voxel size in metres")
#     parser.add_argument("--max-voxels", type=int, default=400000)
#     parser.add_argument("--min-obs", type=int, default=1,
#                         help="min keyframes that must see a voxel before it is drawn")
#     parser.add_argument("--render-points", type=int, default=90000)
#     parser.add_argument("--torch-threads", type=int, default=4)
#     args = parser.parse_args()

#     if args.device == "cuda" and not torch.cuda.is_available():
#         raise SystemExit("--device cuda requested but CUDA is unavailable")
#     if min(args.jepa_interval, args.jepa_span, args.focal_ratio, args.voxel) <= 0:
#         raise SystemExit("intervals, spans, focal ratio and voxel size must be positive")
#     use_cuda = args.device == "cuda" or (args.device == "auto" and torch.cuda.is_available())
#     DEVICE = torch.device("cuda" if use_cuda else "cpu")
#     DEPTH_DTYPE = torch.float16 if use_cuda else torch.float32
#     JEPA_DTYPE = (torch.bfloat16 if use_cuda and torch.cuda.is_bf16_supported()
#                   else torch.float16 if use_cuda else torch.float32)
#     torch.set_num_threads(max(1, args.torch_threads))
#     if args.calib:
#         d = np.load(args.calib)
#         CALIB = (d["K"].astype(np.float64), d["dist"].astype(np.float64),
#                  tuple(int(v) for v in d["size"]) if "size" in d.files else None)

#     # transformers' lazy module is not thread-safe: import everything here, before any worker
#     # thread starts, otherwise two loaders importing at once can raise "cannot import name".
#     from transformers import (AutoModelForDepthEstimation, AutoModelForVideoClassification,
#                               AutoVideoProcessor)
#     TF.update(depth=AutoModelForDepthEstimation, video_model=AutoModelForVideoClassification,
#               video_processor=AutoVideoProcessor)

#     VOX = VoxelMap(args.voxel, args.max_voxels)
#     depth_box, result_box = Mailbox(), Mailbox()
#     if not args.no_jepa:
#         JEPA = JepaWorker()
#         JEPA.start()
#     else:
#         S.jepa["status"] = "V-JEPA disabled (--no-jepa)"
#     threading.Thread(target=stream_reader, daemon=True).start()
#     DepthWorker(depth_box, result_box).start()
#     Tracker(depth_box, result_box).start()

#     cv2.namedWindow("JEPA Spatial Mapper", cv2.WINDOW_NORMAL)
#     cv2.setMouseCallback("JEPA Spatial Mapper", video_mouse)
#     cv2.resizeWindow("JEPA Spatial Mapper", 1100, 760)
#     print("OPEN 3D SPACE (or M) | drag orbit | wheel zoom | WASD move | E/C vertical | "
#           "F follow camera | R reset map | Q/Esc quit", flush=True)

#     mini_cache = (-1, 0.0, None)
#     try:
#         while True:
#             with S.lock:
#                 image = S.frame
#                 position, R = S.p.copy(), S.R.copy()
#                 path = list(S.path)
#                 status, depth_status, inliers = S.status, S.depth_status, S.inliers
#                 depth_preview = None if S.depth_preview is None else S.depth_preview.copy()
#                 jep, nkf, depth_ms = dict(S.jepa), S.keyframes, S.depth_ms
#             if image is None:
#                 view = np.zeros((480, 720, 3), np.uint8)
#                 put_label(view, "Waiting for camera frames...", (20, 40))
#             else:
#                 view = image.copy()
#             h, w = view.shape[:2]
#             put_label(view, f"POSITION (m): x={position[0]:+.2f} y={position[1]:+.2f} "
#                             f"z={position[2]:+.2f}", (12, 26), (100, 255, 150), 0.55)
#             put_label(view, f"{status} | inliers {inliers} | kf {nkf} | voxels {len(VOX)}",
#                       (12, 50), (225, 225, 225), 0.45)
#             put_label(view, f"{depth_status} ({depth_ms:.0f} ms)", (12, 74), (200, 200, 200), 0.4)
#             cv2.rectangle(view, (12, 88), (190, 126), (55, 80, 105), -1)
#             cv2.rectangle(view, (12, 88), (190, 126), (190, 210, 225), 1)
#             put_label(view, "CLOSE 3D SPACE" if explorer["open"] else "OPEN 3D SPACE",
#                       (22, 113), (245, 250, 255), 0.48)
#             iw, ih = min(240, w // 3), min(150, h // 4)
#             if depth_preview is not None and iw > 60 and ih > 50:
#                 x0, y0 = w - iw - 12, 88
#                 view[y0:y0 + ih, x0:x0 + iw] = cv2.resize(depth_preview, (iw, ih))
#                 cv2.rectangle(view, (x0, y0), (x0 + iw - 1, y0 + ih - 1), (240, 240, 240), 1)
#                 put_label(view, f"DEPTH (metric, 0-{args.max_depth:.0f} m)", (x0, y0 - 8),
#                           (255, 255, 255), 0.42)
#             ms = min(220, w - 24, h - 24)
#             if ms >= 60:
#                 pos, col, ver = VOX.snapshot(args.min_obs, args.render_points)
#                 now = time.monotonic()
#                 if mini_cache[2] is None or now - mini_cache[1] > 0.2:
#                     mini_cache = (ver, now, topdown_map(pos, col, position, R, path))
#                 mini = cv2.resize(mini_cache[2], (ms, ms), interpolation=cv2.INTER_AREA)
#                 mx, my = w - ms - 12, h - ms - 12
#                 view[my:my + ms, mx:mx + ms] = mini
#                 put_label(view, "TOP-DOWN (heading up)", (mx, my - 8), (255, 255, 255), 0.42)
#             if w >= 700 and h >= 400:
#                 draw_jepa_panel(view, jep, 12, h - 190)
#             if explorer["open"]:
#                 try:
#                     if cv2.getWindowProperty(EXPLORER_WINDOW, cv2.WND_PROP_VISIBLE) < 1:
#                         close_explorer()
#                     else:
#                         pos, col, _ = VOX.snapshot(args.min_obs, args.render_points)
#                         cv2.imshow(EXPLORER_WINDOW,
#                                    render_explorer(pos, col, path, position, R, nkf))
#                 except Exception as exc:
#                     traceback.print_exc()
#                     print(f"3D map preview stopped: {type(exc).__name__}: {exc}", flush=True)
#                     close_explorer()
#             cv2.imshow("JEPA Spatial Mapper", view)
#             key = cv2.waitKey(15) & 0xFF
#             if explorer["toggle_requested"] or key in (ord("m"), ord("M")):
#                 explorer["toggle_requested"] = False
#                 close_explorer() if explorer["open"] else open_explorer()
#             elif explorer["open"] and key in (27, ord("q")):
#                 close_explorer()
#             elif explorer["open"] and key in (ord("w"), ord("a"), ord("s"), ord("d"),
#                                               ord("e"), ord("c")):
#                 move_explorer(key)
#             elif explorer["open"] and key in (ord("f"), ord("F")):
#                 follow_camera(position, R)
#             elif key in (27, ord("q")):
#                 break
#             if key in (ord("r"), ord("R")):
#                 clear_map()
#     finally:
#         close_explorer()
#         cv2.destroyAllWindows()


# if __name__ == "__main__":
#     main()

#!/usr/bin/env python3
"""Monocular spatial mapper for the Glasses Relay MJPEG stream (V-JEPA 2 + Depth Anything V2).

Division of labour
  * Depth Anything V2 (METRIC checkpoint) maps the scenery: it gives depth in metres for
    keyframes. Those depths become (a) 3D landmarks for camera tracking and (b) coloured
    points fused into a global voxel map.
  * Camera tracking is a fast loop: LK optical flow on every frame, with the camera pose
    solved by PnP against the keyframe's metric 3D landmarks. Depth therefore supplies the
    scale directly and nothing depends on the slow depth model's frame rate.
  * V-JEPA 2 (SSv2 action head) runs in its own thread and supplies motion context: the top
    actions, and a camera-motion read-out (SSv2 has classes such as "turning the camera
    left"). That read-out is cross-checked against the visual-odometry motion over the same
    time window, shown in the HUD, and used to colour the trajectory by motion type.

Still monocular VO without loop closure or IMU: the map drifts, and the world frame is the
first camera frame (not gravity aligned).

Usage: python3 spatial_mapper.py <phone-ip | webcam-index> [--device auto|cuda|cpu]
Optional: --calib calib.npz with arrays K (3x3) and dist (N,), plus optional size=(w, h).
"""

import argparse
import collections
import json
import math
import re
import threading
import time
import traceback

import cv2
import numpy as np
import torch

JEPA_REPO = "facebook/vjepa2-vitl-fpc16-256-ssv2"
DEPTH_REPOS = {
    "indoor": "depth-anything/Depth-Anything-V2-Metric-Indoor-Small-hf",
    "outdoor": "depth-anything/Depth-Anything-V2-Metric-Outdoor-Small-hf",
}
JEPA_FRAMES = 16
CAM_MIN = 0.12  # minimum probability for a V-JEPA camera-motion class to count
ACTION_MIN = 0.10  # minimum probability for an action to be logged on the map
START = time.monotonic()

# SSv2 camera-motion classes (matched against the model's id2label, lower-cased).
CAM_PATTERNS = {
    "turn left": r"turning the camera left",
    "turn right": r"turning the camera right",
    "tilt up": r"turning the camera up",
    "tilt down": r"turning the camera down",
    "approach": r"approaching .* with (your|the) camera",
    "retreat": r"moving away from .* with (your|the) camera",
}
CAM_TAG = {"turn left": 1, "turn right": 1, "tilt up": 2, "tilt down": 2,
           "approach": 3, "retreat": 3}
TAG_COLORS = {0: (170, 170, 170), 1: (0, 160, 255), 2: (255, 170, 60), 3: (80, 230, 80)}  # BGR

LK = dict(winSize=(21, 21), maxLevel=3,
          criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01))

args = None
DEVICE = torch.device("cpu")
DEPTH_DTYPE = torch.float32
JEPA_DTYPE = torch.float32
CALIB = None
JEPA = None
TF = {}
SEL = {"label": None, "find": None}  # action currently highlighted on the map


# --------------------------------------------------------------------------- shared state
class Mailbox:
    """Single-slot mailbox: newest item wins, readers never block the writer."""

    def __init__(self):
        self.cv = threading.Condition()
        self.item = None

    def put(self, item):
        with self.cv:
            self.item = item
            self.cv.notify()

    def take(self, timeout=0.0):
        with self.cv:
            if self.item is None and timeout > 0:
                self.cv.wait(timeout)
            item, self.item = self.item, None
        return item


class Shared:
    def __init__(self):
        self.lock = threading.Lock()
        self.frame = None
        self.frame_seq = 0
        self.K_full = None
        self.dist = None
        self.undistort_maps = None
        self.reset_id = 0
        self.R = np.eye(3)
        self.p = np.zeros(3)
        self.tracking = False
        self.inliers = 0
        self.keyframes = 0
        self.status = "starting"
        self.depth_status = "loading depth model..."
        self.depth_preview = None
        self.depth_ms = 0.0
        self.path = []  # (position, motion tag)
        self.events = []  # V-JEPA detections anchored in the map (see JepaWorker.make_event)
        self.kf_times = {}  # keyframe id -> capture time, links voxels to events
        self.pose_hist = collections.deque(maxlen=1500)  # (t, R, p)
        self.jepa_tag = 0
        self.jepa = dict(status="loading V-JEPA 2...", top=[], cam={}, best=None,
                         vo=None, vo_stats=None, agree="n/a")


S = Shared()


def rot_angle(R):
    return math.acos(float(np.clip((np.trace(R) - 1.0) / 2.0, -1.0, 1.0)))


def wrap_pi(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


# --------------------------------------------------------------------------- voxel map
class VoxelMap:
    """Global colour voxel map in metres. Fusing keyframes into voxels averages out depth
    noise and keeps memory bounded, unlike stacking raw per-frame meshes."""

    OFF = 1 << 20

    def __init__(self, voxel, max_voxels):
        self.vs = voxel
        self.max = max_voxels
        self.lock = threading.Lock()
        self.version = 0
        self._cache = None
        self.clear()

    def clear(self):
        with self.lock:
            self.key = np.empty(0, np.int64)
            self.psum = np.empty((0, 3))
            self.csum = np.empty((0, 3))
            self.cnt = np.empty(0)
            self.obs = np.empty(0, np.int32)
            self.kf = np.empty(0, np.int32)
            self.version += 1
            self._cache = None

    def __len__(self):
        return len(self.key)

    def add(self, pts, rgb, kf_id):
        if len(pts) == 0:
            return
        idx = np.floor(pts / self.vs).astype(np.int64) + self.OFF
        idx = np.clip(idx, 0, (1 << 21) - 1)
        key = (idx[:, 0] << 42) | (idx[:, 1] << 21) | idx[:, 2]
        uk, inv = np.unique(key, return_inverse=True)
        inv = inv.ravel()
        n = len(uk)
        psum = np.stack([np.bincount(inv, weights=pts[:, i], minlength=n) for i in range(3)], 1)
        csum = np.stack([np.bincount(inv, weights=rgb[:, i].astype(np.float64), minlength=n)
                         for i in range(3)], 1)
        cnt = np.bincount(inv, minlength=n).astype(np.float64)
        with self.lock:
            n_old = len(self.key)
            allk = np.concatenate((self.key, uk))
            u2, inv2 = np.unique(allk, return_inverse=True)
            inv2 = inv2.ravel()
            m = len(u2)

            def merge(old, new):
                if old.ndim == 1:
                    return np.bincount(inv2, weights=np.concatenate((old, new)), minlength=m)
                return np.stack([np.bincount(inv2, weights=np.concatenate((old[:, i], new[:, i])),
                                             minlength=m) for i in range(old.shape[1])], 1)

            self.psum = merge(self.psum, psum)
            self.csum = merge(self.csum, csum)
            self.cnt = merge(self.cnt, cnt)
            obs = np.bincount(inv2, weights=np.concatenate(
                (self.obs.astype(np.float64), np.ones(n))), minlength=m).astype(np.int32)
            kf = np.zeros(m, np.int32)
            kf[inv2[:n_old]] = self.kf
            kf[inv2[n_old:]] = kf_id  # newest keyframe id is always the largest
            self.key, self.obs, self.kf = u2, obs, kf
            if m > self.max:  # forget the oldest voxels first
                sel = np.sort(np.argpartition(-kf, self.max - 1)[:self.max])
                self.key, self.psum, self.csum = self.key[sel], self.psum[sel], self.csum[sel]
                self.cnt, self.obs, self.kf = self.cnt[sel], self.obs[sel], self.kf[sel]
            self.version += 1
            self._cache = None

    def snapshot(self, min_obs=1, cap=120000):
        """Return (positions Nx3, RGB colours Nx3, last-seen keyframe id N, version)."""
        with self.lock:
            if self._cache is not None and self._cache[0] == min_obs and self._cache[1] == cap:
                return self._cache[2], self._cache[3], self._cache[4], self.version
            keep = self.obs >= min_obs
            if keep.sum() < 50:
                keep = np.ones(len(self.key), bool)
            c = np.maximum(self.cnt[keep], 1.0)[:, None]
            pos = (self.psum[keep] / c).astype(np.float32)
            col = np.clip(self.csum[keep] / c, 0, 255).astype(np.uint8)
            kf = self.kf[keep]
            if len(pos) > cap:
                sel = np.random.default_rng(1).permutation(len(pos))[:cap]
                pos, col, kf = pos[sel], col[sel], kf[sel]
            self._cache = (min_obs, cap, pos, col, kf)
            return pos, col, kf, self.version


VOX = None


# --------------------------------------------------------------------------- frame input
def undistort(image):
    if S.undistort_maps is None:
        K, dist, size = CALIB
        h, w = image.shape[:2]
        K = K.copy()
        if size:
            K[0] *= w / size[0]
            K[1] *= h / size[1]
        S.K_full, S.dist = K, dist
        S.undistort_maps = cv2.initUndistortRectifyMap(K, dist, None, K, (w, h), cv2.CV_16SC2)
    return cv2.remap(image, S.undistort_maps[0], S.undistort_maps[1], cv2.INTER_LINEAR)


def publish_frame(image):
    if CALIB is not None:
        image = undistort(image)
    with S.lock:
        S.frame = image
        S.frame_seq += 1
    if JEPA is not None:
        JEPA.push(image)


def stream_reader():
    if args.source.isdigit():
        cap = cv2.VideoCapture(int(args.source))
        while True:
            ok, image = cap.read()
            if ok:
                publish_frame(image)
            else:
                time.sleep(0.05)
    else:
        from record import frames

        host = args.source.replace("http://", "").replace("https://", "").split("/")[0]
        if ":" not in host:
            host += ":8080"
        url = f"http://{host}/stream"
        print(f"Connecting to {url}", flush=True)
        while True:
            try:
                for _headers, jpeg in frames(url):
                    image = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
                    if image is not None:
                        publish_frame(image)
            except Exception as exc:
                with S.lock:
                    S.status = f"stream reconnecting ({type(exc).__name__})"
                time.sleep(1.5)


def small_image(image):
    h, w = image.shape[:2]
    scale = min(1.0, args.max_side / max(h, w))
    if scale < 1:
        image = cv2.resize(image, (round(w * scale), round(h * scale)),
                           interpolation=cv2.INTER_AREA)
    return image


def intrinsics(frame_shape, w, h):
    fh, fw = frame_shape[:2]
    if S.K_full is not None:
        K = S.K_full.copy()
        K[:2] *= w / fw
        return K
    f = args.focal_ratio * w
    return np.array([[f, 0, w / 2], [0, f, h / 2], [0, 0, 1]], dtype=np.float64)


def lk_track(g0, g1, pts):
    """Forward-backward checked pyramidal LK. Returns (new points, keep mask)."""
    p0 = pts.reshape(-1, 1, 2).astype(np.float32)
    p1, s1, _ = cv2.calcOpticalFlowPyrLK(g0, g1, p0, None, **LK)
    pb, s2, _ = cv2.calcOpticalFlowPyrLK(g1, g0, p1, None, **LK)
    fb = np.linalg.norm(p0 - pb, axis=2).ravel()
    h, w = g1.shape
    q = p1.reshape(-1, 2)
    keep = ((s1.ravel() == 1) & (s2.ravel() == 1) & (fb < 1.0) &
            (q[:, 0] >= 0) & (q[:, 0] < w - 1) & (q[:, 1] >= 0) & (q[:, 1] < h - 1))
    return q, keep


# --------------------------------------------------------------------------- tracker
class Tracker(threading.Thread):
    """Per-frame camera tracking: LK flow + PnP against the keyframe's metric landmarks."""

    def __init__(self, depth_box, result_box):
        super().__init__(daemon=True)
        self.depth_box, self.result_box = depth_box, result_box
        self.reset_id = 0
        self.reset()

    def reset(self):
        self.prev_gray, self.prev_seq = None, -1
        self.obj = self.pts = None
        self.kf_R, self.kf_p, self.kf_n0, self.kf_z = np.eye(3), np.zeros(3), 1, 2.0
        self.R, self.p = np.eye(3), np.zeros(3)
        self.pending, self.last_req, self.lost = False, 0.0, 0
        self.integrate_next, self.inliers, self.tracking = True, 0, False

    def run(self):
        seen = 0
        while True:
            with S.lock:
                img, seq, rid = S.frame, S.frame_seq, S.reset_id
            if rid != self.reset_id:
                self.reset()
                self.reset_id = rid
            if img is None or seq == seen:
                time.sleep(0.004)
                continue
            seen = seq
            try:
                self.step(img, seq)
            except Exception as exc:
                traceback.print_exc()
                with S.lock:
                    S.status = f"tracker error: {type(exc).__name__} (see terminal)"
                time.sleep(0.5)

    # -- keyframes ---------------------------------------------------------------------
    def request(self, small, gray, K, seq, now):
        self.depth_box.put(dict(reset_id=self.reset_id, seq=seq, bgr=small, gray=gray, K=K,
                                R=self.R.copy(), p=self.p.copy(), t=now,
                                integrate=self.integrate_next))
        self.pending, self.last_req = True, now

    def adopt(self, res):
        """Turn a depth result into a new set of metric 3D landmarks and keep tracking."""
        depth, valid, gray_k, K = res["depth"], res["valid"], res["gray"], res["K"]
        h, w = depth.shape
        pts = cv2.goodFeaturesToTrack(gray_k, 600, 0.004, 7,
                                      mask=valid.astype(np.uint8) * 255)
        if pts is None or len(pts) < 30:
            return False
        pts = pts.reshape(-1, 2)
        xi = np.clip(np.rint(pts[:, 0]).astype(int), 0, w - 1)
        yi = np.clip(np.rint(pts[:, 1]).astype(int), 0, h - 1)
        z = depth[yi, xi].astype(np.float64)
        obj = np.column_stack(((pts[:, 0] - K[0, 2]) * z / K[0, 0],
                               (pts[:, 1] - K[1, 2]) * z / K[1, 1], z))
        cur = pts
        if res["seq"] != self.prev_seq and self.prev_gray is not None:
            # The keyframe image is a few frames old: carry its landmarks to the newest frame.
            cur, keep = lk_track(gray_k, self.prev_gray, pts)
            obj, cur, z = obj[keep], cur[keep], z[keep]
        if len(obj) < 25:
            return False
        self.obj, self.pts = obj, cur.astype(np.float64)
        self.kf_R, self.kf_p = res["R"].copy(), res["p"].copy()
        self.kf_n0, self.kf_z = len(obj), float(np.median(z))
        self.lost, self.tracking, self.integrate_next = 0, True, True
        with S.lock:
            S.keyframes += 1
        return True

    # -- pose ----------------------------------------------------------------------------
    def track(self, gray, K):
        q, keep = lk_track(self.prev_gray, gray, self.pts)
        obj, pts = self.obj[keep], q[keep].astype(np.float64)
        if len(obj) < 10:
            self.obj = self.pts = None
            return False
        self.obj, self.pts = obj, pts
        ok, rvec, tvec, inl = cv2.solvePnPRansac(
            obj, pts, K, None, iterationsCount=150, reprojectionError=3.0,
            confidence=0.995, flags=cv2.SOLVEPNP_EPNP)
        if not ok or inl is None or len(inl) < 10:
            return False
        inl = inl.ravel()
        rvec, tvec = cv2.solvePnPRefineLM(obj[inl], pts[inl], K, None, rvec, tvec)
        R_ck, _ = cv2.Rodrigues(rvec)
        t = tvec.reshape(3)
        # X_cur = R_ck X_kf + t  ->  camera-to-world pose of the current frame.
        R_wc = self.kf_R @ R_ck.T
        p_wc = self.kf_p - R_wc @ t
        if (np.linalg.norm(p_wc - self.p) > 0.6 or rot_angle(self.R.T @ R_wc) > math.radians(35)
                or not np.isfinite(p_wc).all()):
            return False  # implausible jump between consecutive frames: do not trust it
        self.R, self.p, self.inliers = R_wc, p_wc, len(inl)
        self.obj, self.pts = obj[inl], pts[inl]
        return True

    def step(self, img, seq):
        small = small_image(img)
        h, w = small.shape[:2]
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        K = intrinsics(img.shape, w, h)
        now = time.monotonic()

        res = self.result_box.take()
        if res is not None and res["reset_id"] == self.reset_id:
            self.pending = False
            if res["depth"] is not None:
                self.adopt(res)

        status = ""
        if self.obj is None:
            self.tracking = False
            if not self.pending and now - self.last_req > 0.3:
                self.request(small, gray, K, seq, now)
            status = ("waiting for first depth keyframe" if not S.keyframes
                      else "tracking lost - relocalizing (map paused)")
        else:
            if self.track(gray, K):
                self.lost, self.tracking = 0, True
                baseline = float(np.linalg.norm(self.p - self.kf_p))
                angle = rot_angle(self.kf_R.T @ self.R)
                need = (self.inliers < max(30, 0.45 * self.kf_n0) or
                        baseline > float(np.clip(0.18 * self.kf_z, 0.08, 0.6)) or
                        angle > math.radians(18))
                if need and not self.pending and now - self.last_req > 0.25:
                    self.request(small, gray, K, seq, now)
                status = "TRACKING | metric PnP"
            else:
                self.lost += 1
                if self.lost >= 4 or self.obj is None:
                    self.obj = self.pts = None
                    self.integrate_next = False  # recovery keyframe starts at a stale pose
                    self.tracking = False
                status = "pose rejected - holding last pose"
        self.prev_gray, self.prev_seq = gray, seq

        with S.lock:
            S.R, S.p, S.tracking, S.inliers, S.status = (
                self.R.copy(), self.p.copy(), self.tracking, self.inliers, status)
            if self.tracking:
                S.pose_hist.append((now, self.R.copy(), self.p.copy()))
                if not S.path or np.linalg.norm(self.p - S.path[-1][0]) > 0.03:
                    S.path.append((self.p.copy(), S.jepa_tag))
                    if len(S.path) > 4000:
                        S.path = S.path[-3000:]


# --------------------------------------------------------------------------- depth worker
class DepthWorker(threading.Thread):
    def __init__(self, depth_box, result_box):
        super().__init__(daemon=True)
        self.depth_box, self.result_box = depth_box, result_box
        self.kf_counter = 0

    def load(self):
        repo = args.depth_model or DEPTH_REPOS[args.scene]
        self.metric = "metric" in repo.lower()
        if not self.metric:
            print("WARNING: relative-depth checkpoint selected. Depth is rescaled per frame, so "
                  "scale is NOT consistent between keyframes. Use a *Metric* checkpoint.",
                  flush=True)
        self.model = TF["depth"].from_pretrained(repo).eval().to(
            DEVICE, dtype=DEPTH_DTYPE)
        self.mean = np.array([0.485, 0.456, 0.406], np.float32)
        self.std = np.array([0.229, 0.224, 0.225], np.float32)
        self.res = args.depth_res or (518 if DEVICE.type == "cuda" else 392)

    def infer(self, bgr):
        h, w = bgr.shape[:2]
        s = self.res / max(h, w)
        nw, nh = max(14, round(w * s / 14) * 14), max(14, round(h * s / 14) * 14)
        rgb = cv2.cvtColor(cv2.resize(bgr, (nw, nh), interpolation=cv2.INTER_CUBIC),
                           cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        x = torch.from_numpy(((rgb - self.mean) / self.std).transpose(2, 0, 1)[None].copy())
        with torch.inference_mode():
            out = self.model(pixel_values=x.to(DEVICE, dtype=DEPTH_DTYPE)).predicted_depth
            out = torch.nn.functional.interpolate(out.unsqueeze(1).float(), size=(h, w),
                                                  mode="bilinear", align_corners=False)
        d = out[0, 0].cpu().numpy().astype(np.float32)
        d = np.nan_to_num(d, nan=0.0, posinf=0.0, neginf=0.0)
        if self.metric:
            return np.clip(d, 0.05, 80.0)
        disp = np.maximum(d, 1e-3 * max(float(d.max()), 1e-6))  # relative model: inverse depth
        depth = 1.0 / disp
        c = depth[int(h * 0.15):int(h * 0.9), int(w * 0.15):int(w * 0.85)]
        return depth * (2.0 / max(float(np.median(c)), 1e-6))

    @staticmethod
    def valid_mask(depth):
        """In-range depth away from depth discontinuities (flying pixels at object edges)."""
        good = (depth > 0.25) & (depth < args.max_depth)
        grad = np.hypot(cv2.Sobel(depth, cv2.CV_32F, 1, 0, ksize=3),
                        cv2.Sobel(depth, cv2.CV_32F, 0, 1, ksize=3)) / 8.0
        edge = (grad / np.maximum(depth, 1e-3) > 0.04).astype(np.uint8)
        edge = cv2.dilate(edge, np.ones((3, 3), np.uint8)) > 0
        return good & ~edge

    def integrate(self, req, depth, valid):
        h, w = depth.shape
        K = req["K"]
        step = 4
        uu, vv = np.meshgrid(np.arange(step // 2, w, step), np.arange(step // 2, h, step))
        ok = valid[vv, uu]
        uu, vv = uu[ok], vv[ok]
        z = depth[vv, uu].astype(np.float64)
        cam = np.column_stack(((uu - K[0, 2]) * z / K[0, 0], (vv - K[1, 2]) * z / K[1, 1], z))
        world = cam @ req["R"].T + req["p"]
        rgb = cv2.cvtColor(req["bgr"], cv2.COLOR_BGR2RGB)[vv, uu]
        self.kf_counter += 1
        with S.lock:
            S.kf_times[self.kf_counter] = req["t"]
        VOX.add(world, rgb, self.kf_counter)

    def run(self):
        try:
            self.load()
        except Exception as exc:
            traceback.print_exc()
            with S.lock:
                S.depth_status = f"depth load failed: {type(exc).__name__} (see terminal)"
            return
        with S.lock:
            S.depth_status = f"Depth Anything V2 ready on {DEVICE.type}"
        while True:
            req = self.depth_box.take(0.25)
            if req is None or req["reset_id"] != S.reset_id:
                continue
            try:
                t0 = time.monotonic()
                depth = self.infer(req["bgr"])
                valid = self.valid_mask(depth)
                self.result_box.put(dict(req, depth=depth, valid=valid))
                if req["integrate"] and req["reset_id"] == S.reset_id:
                    self.integrate(req, depth, valid)
                d8 = np.clip(depth / args.max_depth * 255, 0, 255).astype(np.uint8)
                prev = cv2.applyColorMap(d8, cv2.COLORMAP_TURBO)
                prev[~valid] = (prev[~valid] * 0.25).astype(np.uint8)
                with S.lock:
                    S.depth_preview = cv2.resize(prev, (240, 150), interpolation=cv2.INTER_AREA)
                    S.depth_ms = (time.monotonic() - t0) * 1000
            except Exception as exc:
                traceback.print_exc()
                self.result_box.put(dict(reset_id=req["reset_id"], depth=None))
                with S.lock:
                    S.depth_status = f"depth error: {type(exc).__name__} (see terminal)"
                time.sleep(0.5)


# --------------------------------------------------------------------------- V-JEPA worker
def vo_motion_class(st):
    if st is None:
        return None
    cands = []
    if abs(st["yaw"]) > 10:
        cands.append((abs(st["yaw"]) / 10, "turn right" if st["yaw"] > 0 else "turn left"))
    if abs(st["pitch"]) > 8:
        cands.append((abs(st["pitch"]) / 8, "tilt down" if st["pitch"] > 0 else "tilt up"))
    if abs(st["forward"]) > 0.3:
        cands.append((abs(st["forward"]) / 0.3, "approach" if st["forward"] > 0 else "retreat"))
    return max(cands)[1] if cands else "steady"


def vo_window_stats(t0, t1):
    """Net camera motion from tracked poses between two timestamps (camera frame: x right,
    y down, z forward, so heading = atan2(x, z) and looking down = positive y)."""
    with S.lock:
        seg = [h for h in S.pose_hist if t0 <= h[0] <= t1]
    if len(seg) < 5:
        return None
    (_, R0, p0), (_, R1, p1) = seg[0], seg[-1]
    f0, f1 = R0[:, 2], R1[:, 2]
    yaw = math.degrees(wrap_pi(math.atan2(f1[0], f1[2]) - math.atan2(f0[0], f0[2])))
    pitch = math.degrees(math.asin(float(np.clip(f1[1], -1, 1))) -
                         math.asin(float(np.clip(f0[1], -1, 1))))
    d = R0.T @ (p1 - p0)
    return dict(yaw=yaw, pitch=pitch, forward=float(d[2]), right=float(d[0]))


class JepaWorker(threading.Thread):
    """V-JEPA 2 runs independently so its latency can never stall camera tracking."""

    def __init__(self):
        super().__init__(daemon=True)
        self.buf = collections.deque(maxlen=JEPA_FRAMES)
        self.buf_lock = threading.Lock()
        self.step = args.jepa_span / JEPA_FRAMES
        self.last_push = 0.0

    def push(self, image):
        now = time.monotonic()
        if now - self.last_push < self.step:
            return
        self.last_push = now
        h, w = image.shape[:2]
        s = 256.0 / min(h, w)  # keep aspect; the processor centre-crops like in training
        small = cv2.resize(image, (max(256, round(w * s)), max(256, round(h * s))),
                           interpolation=cv2.INTER_AREA)
        with self.buf_lock:
            self.buf.append((now, cv2.cvtColor(small, cv2.COLOR_BGR2RGB)))

    def load(self):
        self.processor = TF["video_processor"].from_pretrained(args.jepa_model)
        model = TF["video_model"].from_pretrained(args.jepa_model).eval()
        if DEVICE.type == "cpu":
            model = torch.ao.quantization.quantize_dynamic(model, {torch.nn.Linear},
                                                           dtype=torch.qint8)
        else:
            model = model.to(DEVICE, dtype=JEPA_DTYPE)
        self.model = model
        self.labels = model.config.id2label
        self.cam_idx = {name: [int(i) for i, lab in self.labels.items()
                               if re.search(pat, str(lab).lower())]
                        for name, pat in CAM_PATTERNS.items()}
        if not any(self.cam_idx.values()):
            print("WARNING: no camera-motion classes found in this checkpoint's labels; "
                  "VO/JEPA cross-check disabled.", flush=True)

    @staticmethod
    def make_event(t0, t1, top, best, vo):
        """Anchor one V-JEPA detection in the map: where the camera was during its clip."""
        labels = [(n, p) for n, p in top if p >= ACTION_MIN]
        if not labels:
            return None
        with S.lock:
            seg = [h for h in S.pose_hist if t0 <= h[0] <= t1]
        if not seg:
            return None  # no tracked pose during this clip, so nowhere to put it
        span = np.array([h[2] for h in seg])
        if len(span) > 40:
            span = span[np.linspace(0, len(span) - 1, 40).astype(int)]
        return dict(t0=t0, t1=t1, labels=labels, pos=seg[-1][2].copy(), span=span,
                    cam=best, vo=vo)

    def run(self):
        try:
            self.load()
        except Exception as exc:
            traceback.print_exc()
            with S.lock:
                S.jepa["status"] = f"V-JEPA load failed: {type(exc).__name__} (see terminal)"
            return
        with S.lock:
            S.jepa["status"] = f"V-JEPA 2 ready on {DEVICE.type}; collecting frames..."
        last = 0.0
        while True:
            now = time.monotonic()
            with self.buf_lock:
                items = list(self.buf)
            if (len(items) < JEPA_FRAMES or now - last < args.jepa_interval or
                    now - items[-1][0] > 3 * self.step + 1.0):
                time.sleep(0.1)
                continue
            try:
                clip = np.stack([f for _, f in items])  # T,H,W,3 uint8
                inputs = self.processor(clip, return_tensors="pt")
                inputs = {k: (v.to(DEVICE, dtype=JEPA_DTYPE) if v.is_floating_point()
                              else v.to(DEVICE)) for k, v in inputs.items()}
                with torch.inference_mode():
                    logits = self.model(**inputs).logits.float()[0]
                probs = logits.softmax(-1).cpu().numpy()
                top = [(str(self.labels[int(i)]), float(probs[i]))
                       for i in np.argsort(-probs)[:3]]
                cam = {n: float(probs[ix].sum()) for n, ix in self.cam_idx.items() if ix}
                best = max(cam, key=cam.get) if cam else None
                if best is not None and cam[best] < CAM_MIN:
                    best = None
                stats = vo_window_stats(items[0][0], items[-1][0])
                vo = vo_motion_class(stats)
                agree = "n/a" if (best is None or vo is None) else (
                    "agree" if vo == best else "differ")
                event = self.make_event(items[0][0], items[-1][0], top, best, vo)
                with S.lock:
                    S.jepa = dict(status="V-JEPA 2 running", top=top, cam=cam, best=best,
                                  vo=vo, vo_stats=stats, agree=agree)
                    S.jepa_tag = CAM_TAG.get(best, 0) if best else 0
                    if event is not None:
                        S.events.append(event)
                        del S.events[:-2000]
                last = time.monotonic()
            except Exception as exc:
                traceback.print_exc()
                with S.lock:
                    S.jepa["status"] = f"V-JEPA error: {type(exc).__name__} (see terminal)"
                time.sleep(2)


# --------------------------------------------------------------------------- action log
def label_counts(events):
    counts = collections.Counter(n for e in events for n, _ in e["labels"])
    return [n for n, _ in counts.most_common()]


def events_for(events, label):
    return [e for e in events if any(n == label for n, _ in e["labels"])]


def keyframes_for(events, kf_times):
    """Keyframe ids captured inside any of these events' clip windows."""
    ids = [k for k, t in kf_times.items() if any(e["t0"] <= t <= e["t1"] for e in events)]
    return np.array(sorted(ids), np.int32)


def highlight(col, kf, ids):
    """Dim the whole map and tint the voxels last seen during the selected action."""
    out = col.astype(np.float32) * 0.55
    if len(ids):
        m = np.isin(kf, ids)
        out[m] = col[m].astype(np.float32) * 0.35 + np.array([255, 60, 220], np.float32) * 0.65
    return out.astype(np.uint8)


def cycle_label(labels, step):
    if not labels:
        return
    cur = SEL["label"]
    i = labels.index(cur) if cur in labels else (-1 if step > 0 else 0)
    SEL["label"], SEL["find"] = labels[(i + step) % len(labels)], None


def save_events():
    with S.lock:
        events = list(S.events)
    if not events or not args.log:
        return
    data = [dict(time_s=round(e["t1"] - START, 2), window_s=round(e["t1"] - e["t0"], 2),
                 actions=[dict(action=n, prob=round(p, 3)) for n, p in e["labels"]],
                 position_m=[round(float(v), 3) for v in e["pos"]],
                 camera_motion=e["cam"], vo_motion=e["vo"]) for e in events]
    with open(args.log, "w") as f:
        json.dump(data, f, indent=1)
    print(f"Saved {len(data)} action events to {args.log}", flush=True)


# --------------------------------------------------------------------------- views
def fill_holes(img, occ, k):
    m = occ.astype(np.float32)
    num = cv2.blur(img.astype(np.float32) * m[..., None], (k, k))
    den = cv2.blur(m, (k, k))
    new = (occ == 0) & (den > 0.12)
    fill = num / np.maximum(den, 1e-4)[..., None]
    img[new] = fill[new].astype(np.uint8)
    occ[new] = 1


def topdown_map(pos, col, position, R, path, size=220, radius=4.5, marks=()):
    """Heading-up top-down minimap in metres, coloured by height above/below the camera."""
    canvas = np.full((size, size, 3), (22, 25, 29), np.uint8)
    cx, cy = size // 2, int(size * 0.80)
    s = (size * 0.5 - 4) / radius
    for r in (1, 2, 3, 4):
        cv2.circle(canvas, (cx, cy), int(r * s), (46, 52, 58), 1, cv2.LINE_AA)
    if len(pos):
        local = (pos - position) @ R
        px = np.rint(cx + local[:, 0] * s).astype(int)
        py = np.rint(cy - local[:, 2] * s).astype(int)
        ok = ((px >= 1) & (px < size - 2) & (py >= 1) & (py < size - 2) &
              (np.abs(local[:, 1]) < 2.5))
        if ok.any():
            height = -local[ok, 1]
            order = np.argsort(height)
            hh = np.clip((height[order] + 1.5) / 3.0 * 255, 0, 255).astype(np.uint8)
            colors = cv2.applyColorMap(hh.reshape(-1, 1), cv2.COLORMAP_TURBO).reshape(-1, 3)
            qx, qy = px[ok][order], py[ok][order]
            for dx, dy in ((0, 0), (1, 0), (0, 1), (1, 1)):
                canvas[qy + dy, qx + dx] = colors
    if len(path) > 1:
        pts = (np.array([q[0] for q in path[-600:]]) - position) @ R
        xy = np.column_stack((cx + pts[:, 0] * s, cy - pts[:, 2] * s))
        xy = np.clip(xy, -5000, 5000).astype(np.int32)
        cv2.polylines(canvas, [xy.reshape(-1, 1, 2)], False, (0, 190, 255), 1, cv2.LINE_AA)
    for m in marks:  # where the selected action was detected
        lm = (np.asarray(m) - position) @ R
        mx, my = int(cx + lm[0] * s), int(cy - lm[2] * s)
        if 2 <= mx < size - 2 and 2 <= my < size - 2:
            cv2.drawMarker(canvas, (mx, my), (220, 60, 255), cv2.MARKER_DIAMOND, 9, 2)
    tri = np.array([[cx, cy - 9], [cx - 5, cy + 5], [cx + 5, cy + 5]], np.int32)
    cv2.fillConvexPoly(canvas, tri, (40, 255, 100), cv2.LINE_AA)
    cv2.putText(canvas, "rings: 1 m", (6, size - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.35,
                (150, 160, 170), 1, cv2.LINE_AA)
    cv2.rectangle(canvas, (1, 1), (size - 2, size - 2), (210, 210, 210), 1)
    return canvas


EXPLORER_WINDOW = "3D Map Explorer"
explorer = {"open": False, "focus": np.zeros(3), "yaw": math.pi, "pitch": 0.38, "radius": 5.0,
            "dragging": False, "mouse": None, "toggle_requested": False}


def explorer_basis():
    yaw, pitch, radius = explorer["yaw"], explorer["pitch"], explorer["radius"]
    offset = radius * np.array([math.sin(yaw) * math.cos(pitch), -math.sin(pitch),
                                math.cos(yaw) * math.cos(pitch)])
    eye = explorer["focus"] + offset
    fwd = explorer["focus"] - eye
    fwd /= max(np.linalg.norm(fwd), 1e-6)
    right = np.cross(fwd, np.array([0.0, -1.0, 0.0]))  # world "up" is -y
    right /= max(np.linalg.norm(right), 1e-6)
    up = np.cross(right, fwd)
    return eye, fwd, right, up


def render_scene(pos, col, path, position, R, W, H, marks=None):
    labels = []
    canvas = np.full((H, W, 3), (16, 20, 25), np.uint8)
    eye, fwd, right, up = explorer_basis()
    focal = W * 0.9

    def project(P):
        rel = np.atleast_2d(P) - eye
        z = rel @ fwd
        zs = np.maximum(z, 0.05)
        px = np.rint(np.clip(W / 2 + focal * (rel @ right) / zs, -20 * W, 20 * W)).astype(int)
        py = np.rint(np.clip(H / 2 - focal * (rel @ up) / zs, -20 * H, 20 * H)).astype(int)
        return px, py, z

    if len(pos):
        px, py, z = project(pos)
        ok = (z > 0.15) & (px >= 0) & (px < W) & (py >= 0) & (py < H)
        if ok.any():
            px, py, z = px[ok], py[ok], z[ok]
            c = col[ok][:, ::-1].astype(np.float32)  # RGB -> BGR
            order = np.argsort(-z)  # far first, so nearer points overwrite (z-buffer)
            px, py, z, c = px[order], py[order], z[order], c[order]
            c = (c * np.clip(1.15 - z * 0.06, 0.45, 1.0)[:, None]).astype(np.uint8)
            cloud = np.zeros((H, W, 3), np.uint8)
            occ = np.zeros((H, W), np.uint8)
            cloud[py, px] = c
            occ[py, px] = 1
            for k in (5, 5, 7):
                fill_holes(cloud, occ, k)
            canvas[occ > 0] = cloud[occ > 0]
    else:
        cv2.putText(canvas, "Waiting for the first depth keyframes...", (30, H // 2),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (220, 220, 220), 2, cv2.LINE_AA)

    if len(path) > 1:  # trajectory coloured by V-JEPA camera-motion class
        P = np.array([q[0] for q in path[-1500:]])
        tags = [q[1] for q in path[-1500:]]
        tx, ty, tz = project(P)
        for i in range(1, len(P)):
            if tz[i - 1] > 0.1 and tz[i] > 0.1 and abs(tx[i]) < 4 * W and abs(ty[i]) < 4 * H:
                cv2.line(canvas, (int(tx[i - 1]), int(ty[i - 1])), (int(tx[i]), int(ty[i])),
                         TAG_COLORS.get(tags[i], TAG_COLORS[0]), 2, cv2.LINE_AA)
    for mpos, mspan, text in (marks or []):  # selected action: its trail and where it ended
        sx, sy, sz = project(mspan)
        if (sz > 0.1).all() and (np.abs(sx) < 4 * W).all() and (np.abs(sy) < 4 * H).all():
            cv2.polylines(canvas, [np.column_stack((sx, sy)).astype(np.int32).reshape(-1, 1, 2)],
                          False, (220, 60, 255), 3, cv2.LINE_AA)
        mx, my, mz = project(mpos)
        if mz[0] > 0.1 and 0 <= mx[0] < W and 0 <= my[0] < H:
            cv2.drawMarker(canvas, (int(mx[0]), int(my[0])), (220, 60, 255),
                           cv2.MARKER_DIAMOND, 16, 2)
            labels.append((int(mx[0]), int(my[0]), text))
    ox, oy, oz = project(position)
    if oz[0] > 0.1:
        o = (int(ox[0]), int(oy[0]))
        cv2.circle(canvas, o, 6, (70, 255, 110), -1)
        for vec, color in (((0.5, 0, 0), (60, 70, 255)), ((0, 0.5, 0), (60, 255, 90)),
                           ((0, 0, 0.5), (255, 150, 50))):  # camera X red, Y green, Z blue
            ax, ay, az = project(position + R @ np.array(vec))
            if az[0] > 0.1:
                cv2.arrowedLine(canvas, o, (int(ax[0]), int(ay[0])), color, 2, tipLength=0.25)
        half = 0.5 * 0.5 / args.focal_ratio  # frustum drawn at 0.5 m
        corners = [R @ np.array([sx * half, sy * half * 0.5625, 0.5])
                   for sx in (-1, 1) for sy in (-1, 1)]
        for cvec in corners:
            ax, ay, az = project(position + cvec)
            if az[0] > 0.1:
                cv2.line(canvas, o, (int(ax[0]), int(ay[0])), (200, 200, 200), 1, cv2.LINE_AA)
    return canvas, labels


def render_explorer(pos, col, path, position, R, nkf, W=960, H=720,
                    marks=None, sel_text=None):
    # The cloud is rasterised at 2/3 resolution (about 2x faster) and upscaled; text stays crisp.
    scene, labels = render_scene(pos, col, path, position, R, W * 2 // 3, H * 2 // 3, marks)
    canvas = cv2.resize(scene, (W, H), interpolation=cv2.INTER_LINEAR)
    for lx, ly, text in labels:
        put_label(canvas, text, (int(lx * 1.5) + 12, int(ly * 1.5) - 8), (255, 130, 255), 0.45)
    if sel_text:
        put_label(canvas, sel_text, (18, 78), (255, 130, 255), 0.5)
    cv2.rectangle(canvas, (0, 0), (W - 1, H - 1), (75, 85, 95), 1)
    cv2.putText(canvas, f"3D MAP | {len(pos)} voxels | {nkf} keyframes | metres",
                (18, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (235, 240, 245), 2, cv2.LINE_AA)
    cv2.putText(canvas, "path: orange=turning  blue=tilting  green=approach/retreat  grey=other",
                (18, 54), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (180, 195, 205), 1, cv2.LINE_AA)
    cv2.putText(canvas, "Drag: orbit  Wheel: zoom  WASD: move  E/C: up/down  F: follow camera  Esc: close",
                (18, H - 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (180, 195, 205), 1, cv2.LINE_AA)
    return canvas


def follow_camera(position, R):
    explorer["focus"] = position + R @ np.array([0.0, 0.0, 1.5])
    fwd = R[:, 2]
    explorer["yaw"] = float(math.atan2(-fwd[0], -fwd[2]))
    explorer["pitch"], explorer["radius"] = 0.38, 5.0


def open_explorer():
    with S.lock:
        position, R = S.p.copy(), S.R.copy()
    follow_camera(position, R)
    try:
        cv2.namedWindow(EXPLORER_WINDOW, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(EXPLORER_WINDOW, 960, 720)
        cv2.setMouseCallback(EXPLORER_WINDOW, explorer_mouse)
        explorer["open"] = True
    except cv2.error as exc:
        explorer["open"] = False
        print(f"Could not open 3D map window: {exc}", flush=True)


def close_explorer():
    if explorer["open"]:
        try:
            cv2.destroyWindow(EXPLORER_WINDOW)
        except cv2.error:
            pass
    explorer.update(open=False, dragging=False, mouse=None)


def explorer_mouse(event, x, y, flags, _param):
    if event == cv2.EVENT_LBUTTONDOWN:
        explorer["dragging"], explorer["mouse"] = True, (x, y)
    elif event == cv2.EVENT_LBUTTONUP:
        explorer["dragging"], explorer["mouse"] = False, None
    elif event == cv2.EVENT_MOUSEMOVE and explorer["dragging"] and explorer["mouse"]:
        ox, oy = explorer["mouse"]
        explorer["yaw"] += (x - ox) * 0.008
        explorer["pitch"] = float(np.clip(explorer["pitch"] + (y - oy) * 0.008, -1.35, 1.35))
        explorer["mouse"] = (x, y)
    elif event == cv2.EVENT_MOUSEWHEEL:
        try:
            delta = cv2.getMouseWheelDelta(flags)
        except Exception:
            delta = 0
        explorer["radius"] = float(np.clip(explorer["radius"] * (0.88 if delta > 0 else 1.14),
                                           0.4, 40.0))


def move_explorer(key):
    _eye, fwd, _right, _up = explorer_basis()
    flat = np.array([fwd[0], 0.0, fwd[2]])
    flat /= max(np.linalg.norm(flat), 1e-6)
    right = np.array([flat[2], 0.0, -flat[0]])
    step = max(0.06, explorer["radius"] * 0.035)
    f = explorer["focus"]
    if key == ord("w"):
        f += flat * step
    elif key == ord("s"):
        f -= flat * step
    elif key == ord("a"):
        f -= right * step
    elif key == ord("d"):
        f += right * step
    elif key == ord("e"):
        f[1] -= step
    elif key == ord("c"):
        f[1] += step


def put_label(image, label, origin, color=(255, 255, 255), scale=0.48):
    cv2.putText(image, label, origin, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), 3, cv2.LINE_AA)
    cv2.putText(image, label, origin, cv2.FONT_HERSHEY_SIMPLEX, scale, color, 1, cv2.LINE_AA)


def draw_jepa_panel(view, jep, x0, y0):
    lines = 4 + len(jep["top"])
    cv2.rectangle(view, (x0, y0), (x0 + 330, y0 + 20 + lines * 17 + 62), (28, 30, 36), -1)
    cv2.rectangle(view, (x0, y0), (x0 + 330, y0 + 20 + lines * 17 + 62), (140, 150, 160), 1)
    y = y0 + 16
    put_label(view, "V-JEPA 2 | motion context", (x0 + 8, y), (140, 220, 255), 0.45)
    y += 17
    if not jep["top"]:
        put_label(view, jep["status"][:50], (x0 + 8, y), (225, 225, 225), 0.4)
        return
    for name, prob in jep["top"]:
        put_label(view, f"{name[:34]} {prob:.0%}", (x0 + 8, y + 3), (235, 235, 235), 0.4)
        y += 17
    best, vo = jep["best"] or "none", jep["vo"] or "?"
    color = {"agree": (100, 255, 140), "differ": (80, 160, 255)}.get(jep["agree"], (200, 200, 200))
    put_label(view, f"camera: {best} | VO: {vo} | {jep['agree']}", (x0 + 8, y + 4), color, 0.42)
    y += 20
    for i, (name, p) in enumerate(jep["cam"].items()):
        bx, by = x0 + 8 + (i % 2) * 160, y + (i // 2) * 14
        cv2.rectangle(view, (bx, by), (bx + int(min(1.0, p * 2) * 60), by + 8),
                      TAG_COLORS[CAM_TAG[name]], -1)
        put_label(view, f"{name} {p:.0%}", (bx + 64, by + 9), (210, 210, 210), 0.33)


def video_mouse(event, x, y, _flags, _param):
    if event == cv2.EVENT_LBUTTONDOWN and 12 <= x <= 190 and 88 <= y <= 126:
        explorer["toggle_requested"] = True


def clear_map():
    global VOX
    with S.lock:
        S.reset_id += 1
        S.R, S.p = np.eye(3), np.zeros(3)
        S.path.clear()
        S.pose_hist.clear()
        S.keyframes, S.inliers, S.tracking = 0, 0, False
        S.events.clear()
        S.kf_times.clear()
        SEL["label"] = None
    VOX.clear()
    print("Map reset", flush=True)


def main():
    global args, DEVICE, DEPTH_DTYPE, JEPA_DTYPE, CALIB, JEPA, VOX
    parser = argparse.ArgumentParser(description="V-JEPA motion context + metric depth map")
    parser.add_argument("source", help="phone IP / URL using port 8080, or webcam index such as 0")
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    parser.add_argument("--scene", choices=("indoor", "outdoor"), default="indoor",
                        help="selects the metric Depth Anything V2 checkpoint")
    parser.add_argument("--depth-model", default=None, help="override the depth checkpoint")
    parser.add_argument("--depth-res", type=int, default=0,
                        help="long-side depth input size (0 = 518 on CUDA, 392 on CPU)")
    parser.add_argument("--jepa-model", default=JEPA_REPO)
    parser.add_argument("--no-jepa", action="store_true", help="debug only: skip V-JEPA")
    parser.add_argument("--jepa-interval", type=float, default=2.0)
    parser.add_argument("--jepa-span", type=float, default=3.2,
                        help="seconds of video covered by the 16 V-JEPA frames")
    parser.add_argument("--focal-ratio", type=float, default=0.9,
                        help="focal length / image width when no --calib is given")
    parser.add_argument("--calib", default=None, help="npz with K, dist and optional size=(w,h)")
    parser.add_argument("--max-side", type=int, default=512)
    parser.add_argument("--max-depth", type=float, default=6.0, help="metres kept in the map")
    parser.add_argument("--voxel", type=float, default=0.06, help="map voxel size in metres")
    parser.add_argument("--max-voxels", type=int, default=400000)
    parser.add_argument("--min-obs", type=int, default=1,
                        help="min keyframes that must see a voxel before it is drawn")
    parser.add_argument("--render-points", type=int, default=90000)
    parser.add_argument("--find", default=None,
                        help="highlight logged actions whose name contains this text")
    parser.add_argument("--log", default="jepa_events.json",
                        help="where the action log is written on exit (empty = off)")
    parser.add_argument("--torch-threads", type=int, default=4)
    args = parser.parse_args()
    SEL["find"] = args.find.lower() if args.find else None

    if args.device == "cuda" and not torch.cuda.is_available():
        raise SystemExit("--device cuda requested but CUDA is unavailable")
    if min(args.jepa_interval, args.jepa_span, args.focal_ratio, args.voxel) <= 0:
        raise SystemExit("intervals, spans, focal ratio and voxel size must be positive")
    use_cuda = args.device == "cuda" or (args.device == "auto" and torch.cuda.is_available())
    DEVICE = torch.device("cuda" if use_cuda else "cpu")
    DEPTH_DTYPE = torch.float16 if use_cuda else torch.float32
    JEPA_DTYPE = (torch.bfloat16 if use_cuda and torch.cuda.is_bf16_supported()
                  else torch.float16 if use_cuda else torch.float32)
    torch.set_num_threads(max(1, args.torch_threads))
    if args.calib:
        d = np.load(args.calib)
        CALIB = (d["K"].astype(np.float64), d["dist"].astype(np.float64),
                 tuple(int(v) for v in d["size"]) if "size" in d.files else None)

    # transformers' lazy module is not thread-safe: import everything here, before any worker
    # thread starts, otherwise two loaders importing at once can raise "cannot import name".
    from transformers import (AutoModelForDepthEstimation, AutoModelForVideoClassification,
                              AutoVideoProcessor)
    TF.update(depth=AutoModelForDepthEstimation, video_model=AutoModelForVideoClassification,
              video_processor=AutoVideoProcessor)

    VOX = VoxelMap(args.voxel, args.max_voxels)
    depth_box, result_box = Mailbox(), Mailbox()
    if not args.no_jepa:
        JEPA = JepaWorker()
        JEPA.start()
    else:
        S.jepa["status"] = "V-JEPA disabled (--no-jepa)"
    threading.Thread(target=stream_reader, daemon=True).start()
    DepthWorker(depth_box, result_box).start()
    Tracker(depth_box, result_box).start()

    cv2.namedWindow("JEPA Spatial Mapper", cv2.WINDOW_NORMAL)
    cv2.setMouseCallback("JEPA Spatial Mapper", video_mouse)
    cv2.resizeWindow("JEPA Spatial Mapper", 1100, 760)
    print("OPEN 3D SPACE (or M) | drag orbit | wheel zoom | WASD move | E/C vertical | "
          "F follow camera | [ ] browse logged actions | X clear | R reset map | Q/Esc quit", flush=True)

    mini_cache = (-1, 0.0, None)
    sel_cache = (None, np.empty(0, np.int32))
    try:
        while True:
            with S.lock:
                image = S.frame
                position, R = S.p.copy(), S.R.copy()
                path = list(S.path)
                status, depth_status, inliers = S.status, S.depth_status, S.inliers
                depth_preview = None if S.depth_preview is None else S.depth_preview.copy()
                jep, nkf, depth_ms = dict(S.jepa), S.keyframes, S.depth_ms
                events, kf_times = list(S.events), dict(S.kf_times)
            if image is None:
                view = np.zeros((480, 720, 3), np.uint8)
                put_label(view, "Waiting for camera frames...", (20, 40))
            else:
                view = image.copy()
            h, w = view.shape[:2]
            labels = label_counts(events)
            if SEL["find"]:
                hit = [lab for lab in labels if SEL["find"] in lab.lower()]
                SEL["label"] = hit[0] if hit else None
            sel_events = events_for(events, SEL["label"]) if SEL["label"] else []
            ckey = (SEL["label"], len(events), len(kf_times))
            if ckey != sel_cache[0]:
                sel_cache = (ckey, keyframes_for(sel_events, kf_times))
            marks = [(e["pos"], e["span"], f"{SEL['label']} {dict(e['labels'])[SEL['label']]:.0%}")
                     for e in sel_events]
            sel_text = (f"ACTION FILTER: {SEL['label']} | {len(sel_events)} events | "
                        f"{len(sel_cache[1])} keyframes" if SEL["label"] else None)
            put_label(view, f"POSITION (m): x={position[0]:+.2f} y={position[1]:+.2f} "
                            f"z={position[2]:+.2f}", (12, 26), (100, 255, 150), 0.55)
            put_label(view, f"{status} | inliers {inliers} | kf {nkf} | voxels {len(VOX)}",
                      (12, 50), (225, 225, 225), 0.45)
            put_label(view, f"{depth_status} ({depth_ms:.0f} ms)", (12, 74), (200, 200, 200), 0.4)
            cv2.rectangle(view, (12, 88), (190, 126), (55, 80, 105), -1)
            cv2.rectangle(view, (12, 88), (190, 126), (190, 210, 225), 1)
            put_label(view, "CLOSE 3D SPACE" if explorer["open"] else "OPEN 3D SPACE",
                      (22, 113), (245, 250, 255), 0.48)
            put_label(view, sel_text or f"ACTION LOG: {len(events)} events, {len(labels)} actions ([ ] browse)",
                      (12, 146), (255, 130, 255), 0.42)
            iw, ih = min(240, w // 3), min(150, h // 4)
            if depth_preview is not None and iw > 60 and ih > 50:
                x0, y0 = w - iw - 12, 88
                view[y0:y0 + ih, x0:x0 + iw] = cv2.resize(depth_preview, (iw, ih))
                cv2.rectangle(view, (x0, y0), (x0 + iw - 1, y0 + ih - 1), (240, 240, 240), 1)
                put_label(view, f"DEPTH (metric, 0-{args.max_depth:.0f} m)", (x0, y0 - 8),
                          (255, 255, 255), 0.42)
            ms = min(220, w - 24, h - 24)
            if ms >= 60:
                pos, col, kf, ver = VOX.snapshot(args.min_obs, args.render_points)
                if SEL["label"]:
                    col = highlight(col, kf, sel_cache[1])
                now = time.monotonic()
                if mini_cache[2] is None or now - mini_cache[1] > 0.2:
                    mini_cache = (ver, now, topdown_map(pos, col, position, R, path,
                                                         marks=[m[0] for m in marks]))
                mini = cv2.resize(mini_cache[2], (ms, ms), interpolation=cv2.INTER_AREA)
                mx, my = w - ms - 12, h - ms - 12
                view[my:my + ms, mx:mx + ms] = mini
                put_label(view, "TOP-DOWN (heading up)", (mx, my - 8), (255, 255, 255), 0.42)
            if w >= 700 and h >= 400:
                draw_jepa_panel(view, jep, 12, h - 190)
            if explorer["open"]:
                try:
                    if cv2.getWindowProperty(EXPLORER_WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                        close_explorer()
                    else:
                        pos, col, kf, _ = VOX.snapshot(args.min_obs, args.render_points)
                        if SEL["label"]:
                            col = highlight(col, kf, sel_cache[1])
                        cv2.imshow(EXPLORER_WINDOW,
                                   render_explorer(pos, col, path, position, R, nkf,
                                                   marks=marks, sel_text=sel_text))
                except Exception as exc:
                    traceback.print_exc()
                    print(f"3D map preview stopped: {type(exc).__name__}: {exc}", flush=True)
                    close_explorer()
            cv2.imshow("JEPA Spatial Mapper", view)
            key = cv2.waitKey(15) & 0xFF
            if key == ord("]"):
                cycle_label(labels, 1)
            elif key == ord("["):
                cycle_label(labels, -1)
            elif key in (ord("x"), ord("X")):
                SEL.update(label=None, find=None)
            if explorer["toggle_requested"] or key in (ord("m"), ord("M")):
                explorer["toggle_requested"] = False
                close_explorer() if explorer["open"] else open_explorer()
            elif explorer["open"] and key in (27, ord("q")):
                close_explorer()
            elif explorer["open"] and key in (ord("w"), ord("a"), ord("s"), ord("d"),
                                              ord("e"), ord("c")):
                move_explorer(key)
            elif explorer["open"] and key in (ord("f"), ord("F")):
                follow_camera(position, R)
            elif key in (27, ord("q")):
                break
            if key in (ord("r"), ord("R")):
                clear_map()
    finally:
        save_events()
        close_explorer()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()