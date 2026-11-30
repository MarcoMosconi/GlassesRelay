#!/usr/bin/env python3
"""Glasses guide: live questions plus "where did I leave it?" memory.

Run from this directory with: python guide.py http://PHONE_IP:8080

* Live questions ("what is this?", "how many fingers?"): Qwen-VL looks at a short video of
  the last few seconds plus a sharp image of right now.
* Memory ("where did I leave my headphones?"): V-JEPA 2 watches the glasses video all the
  time and saves a moment (sharp frame + time) when it recognises a put-down type action
  or when the view becomes new (e.g. another room). While you're not asking anything, Qwen
  writes a one-line caption per saved moment. When you ask, the best-matching moments are
  shown to Qwen, which answers with place and time. Memory is kept on disk (folder
  "memory") and survives restarts.
* Task coach (--task tasks/shelf.txt): Qwen coaches you through a checklist one step at a time.
  It also gets V-JEPA's timeline of recent actions, so it knows what you did before the frames
  it sees, and marks a step done when the images show it. Say "done"/"fatto", "back"/"indietro"
  or "repeat"/"ripeti" (or type n / b / step here) to move through the steps yourself.
* --lang it: the glasses speak Italian (phone /speak), Whisper listens for Italian.
* For experiments: --record-baseline also saves one frame every 5 s into "memory_timer",
  and typing "m <object> <place>" in this window marks when you put something down.
  compare_memory.py then compares V-JEPA's moments against the timer.

By default you talk through the glasses (press Stop in the phone app); --mic laptop uses
push-to-talk on the laptop microphone. Everything runs locally.
"""
from __future__ import annotations

import argparse
import collections
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import threading
import time
import unicodedata
import warnings
from datetime import datetime
from urllib.parse import urlsplit

import cv2
import numpy as np
import requests

from action_log import ActionTimeline
from task import Task, parse_reply

TRANSFORMERS_IMPORT_LOCK = threading.Lock()  # transformers' lazy imports aren't thread-safe
DEFAULT_QWEN = "Qwen/Qwen3-VL-4B-Instruct"
# The models are public, so don't send a stored login: a stale ~/.cache/huggingface/token makes
# Hugging Face answer 401 even for public repos. Set HF_TOKEN to use a token anyway.
HF_TOKEN = os.getenv("HF_TOKEN") or False


# ---------------------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------------------
def sharpness(frame: np.ndarray) -> float:
    """Higher = less blurry (variance of the Laplacian on a small grey copy)."""
    gray = cv2.cvtColor(cv2.resize(frame, (320, 240)), cv2.COLOR_BGR2GRAY)
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def cosine_distance(a: np.ndarray, b: np.ndarray) -> float:
    denom = float(np.linalg.norm(a) * np.linalg.norm(b)) or 1.0
    return float(1.0 - np.dot(a, b) / denom)


def describe_time(t: float, now: float | None = None) -> str:
    """'about 10 minutes ago (at 14:32)' style phrase for a past timestamp."""
    now = time.time() if now is None else now
    d = max(0.0, now - t)
    when = datetime.fromtimestamp(t)
    if d < 60:
        rel = "less than a minute ago"
    elif d < 3600:
        m = round(d / 60)
        rel = f"about {m} minute{'s' if m != 1 else ''} ago"
    elif d < 86400:
        h = round(d / 3600)
        rel = f"about {h} hour{'s' if h != 1 else ''} ago"
    else:
        days = int(d // 86400)
        return f"{days} day{'s' if days != 1 else ''} ago (on {when:%d %b at %H:%M})"
    return f"{rel} (at {when:%H:%M})"


def to_pil(frame: np.ndarray):
    from PIL import Image
    return Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))


# ---------------------------------------------------------------------------------------
# Video stream, microphone, speech and phone helpers
# ---------------------------------------------------------------------------------------
class StreamBuffer:
    """Continuously read MJPEG and retain only the latest few decoded frames."""

    def __init__(self, base_url: str, seconds: int = 12):
        self.base_url = base_url.rstrip("/")
        self.frames: collections.deque[tuple[float, np.ndarray]] = collections.deque()
        self.lock = threading.Lock()
        self.error: str | None = None
        self.stop_event = threading.Event()
        self.keep_seconds = seconds

    def run(self):
        url = self.base_url + "/stream"
        while not self.stop_event.is_set():
            try:
                with requests.get(url, stream=True, timeout=(4, 20)) as response:
                    response.raise_for_status()
                    data = bytearray()
                    for chunk in response.iter_content(8192):
                        if self.stop_event.is_set():
                            return
                        data.extend(chunk)
                        while True:
                            start = data.find(b"\xff\xd8")
                            end = data.find(b"\xff\xd9", start + 2) if start >= 0 else -1
                            if start < 0 or end < 0:
                                if start > 0:
                                    del data[:start]
                                elif len(data) > 2_000_000:
                                    del data[:-2]
                                break
                            jpeg = bytes(data[start:end + 2])
                            del data[:end + 2]
                            image = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
                            if image is not None:
                                now = time.time()
                                with self.lock:
                                    self.frames.append((now, image))
                                    while self.frames and now - self.frames[0][0] > self.keep_seconds:
                                        self.frames.popleft()
                                self.error = None
            except Exception as exc:
                self.error = str(exc)
                self.stop_event.wait(2)

    def recent(self, limit: int = 2, min_gap: float = 1.0):
        """Return up to `limit` frames, newest last, spaced at least `min_gap` seconds apart.

        Consecutive MJPEG frames are milliseconds apart and nearly identical; sending
        several of them only multiplies vision tokens without adding information.
        """
        with self.lock:
            items = list(self.frames)
        picked: list[np.ndarray] = []
        last_t: float | None = None
        for t, frame in reversed(items):
            if last_t is None or last_t - t >= min_gap:
                picked.append(frame.copy())
                last_t = t
                if len(picked) >= limit:
                    break
        return list(reversed(picked))

    def sharpest_since(self, since: float) -> np.ndarray | None:
        """Least blurry frame that arrived after `since` (None if none arrived)."""
        return self.sharpest_between(since, float("inf"))

    def sharpest_between(self, start: float, end: float) -> np.ndarray | None:
        """Least blurry frame that arrived between `start` and `end` (None if none)."""
        with self.lock:
            items = [frame for t, frame in self.frames if start <= t <= end]
        if not items:
            return None
        return max(items, key=sharpness).copy()

    def age(self) -> float:
        """Seconds since the newest frame arrived (infinite if none yet)."""
        with self.lock:
            return time.time() - self.frames[-1][0] if self.frames else float("inf")

    def sample(self, count: int = 8, seconds: float = 6.0) -> list[np.ndarray]:
        """`count` frames spread evenly over the last `seconds` (oldest first, BGR)."""
        with self.lock:
            items = list(self.frames)
        if not items:
            return []
        newest = items[-1][0]
        window = [frame for t, frame in items if newest - t <= seconds]
        idx = np.unique(np.linspace(0, len(window) - 1, count).round().astype(int))
        return [window[i].copy() for i in idx]

    def jepa_clip(self, count: int, interval: float) -> list[tuple[float, np.ndarray]]:
        """Newest `count` frames spaced at least `interval` seconds apart (oldest first, BGR)."""
        with self.lock:
            items = list(self.frames)
        selected = []
        last = None
        for stamp, image in reversed(items):
            if last is not None and last - stamp < interval:
                continue
            selected.append((stamp, image.copy()))
            last = stamp
            if len(selected) == count:
                break
        return list(reversed(selected))


def record_push_to_talk(sample_rate: int = 16000) -> np.ndarray:
    """Record until Enter is pressed. The caller's prompt already handled 'start'."""
    try:
        import sounddevice as sd
    except (ImportError, OSError):
        return record_with_arecord(sample_rate)
    chunks: list[np.ndarray] = []
    def callback(indata, frames, timing, status):
        if status:
            print(status)
        chunks.append(indata[:, 0].copy())
    try:
        stream = sd.InputStream(samplerate=sample_rate, channels=1, dtype="float32", callback=callback)
    except Exception as exc:  # e.g. PortAudioError: device doesn't support 16 kHz
        print(f"sounddevice could not open the mic ({exc}); trying arecord.")
        return record_with_arecord(sample_rate)
    with stream:
        input("Listening… press Enter when finished: ")
    return np.concatenate(chunks) if chunks else np.zeros(0, dtype=np.float32)


def record_with_arecord(sample_rate: int) -> np.ndarray:
    """Fallback recorder for Linux systems that have arecord but lack PortAudio."""
    arecord = shutil.which("arecord")
    if not arecord:
        raise RuntimeError(
            "Laptop microphone unavailable: install PortAudio for sounddevice, or install "
            "alsa-utils (arecord). To use the glasses transcript instead, run with --glasses-mic."
        )
    chunks: list[bytes] = []
    print("PortAudio unavailable; recording through arecord.")
    proc = subprocess.Popen(
        [arecord, "-q", "-f", "S16_LE", "-r", str(sample_rate), "-c", "1", "-t", "raw"],
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
    )
    def read_audio():
        assert proc.stdout is not None
        while True:
            chunk = proc.stdout.read(4096)
            if not chunk:
                break
            chunks.append(chunk)
    reader = threading.Thread(target=read_audio, daemon=True)
    reader.start()
    time.sleep(0.15)
    if proc.poll() is not None:
        reader.join(timeout=1)
        raise RuntimeError("arecord could not open the microphone; check `arecord -l` and system audio input")
    try:
        input("Listening with laptop mic… press Enter when finished: ")
    finally:
        if proc.poll() is None:
            proc.send_signal(signal.SIGINT)
        try:
            proc.wait(timeout=3)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
        reader.join(timeout=2)
    pcm = b"".join(chunks)
    if not pcm:
        raise RuntimeError("arecord captured no audio; check the selected system microphone")
    return np.frombuffer(pcm[:len(pcm) - len(pcm) % 2], dtype="<i2").astype(np.float32) / 32768.0


def normalize_relay_url(value: str) -> str:
    """Accept a phone IP or URL and clean common shell-escaped/duplicated schemes."""
    value = value.strip().replace("\\", "")
    value = re.sub(r"(?i)^(https?://)(?:(?:https?://))+", r"\1", value)
    if not re.match(r"(?i)^https?://", value):
        value = "http://" + value
    parsed = urlsplit(value)
    if not parsed.hostname:
        raise ValueError(f"Invalid relay address {value!r}; use http://PHONE_IP:8080")
    if parsed.scheme not in ("http", "https"):
        raise ValueError("Relay address must start with http:// or https://")
    return f"{parsed.scheme}://{parsed.netloc}"


def check_relay_connection(base_url: str) -> dict:
    try:
        response = requests.get(base_url + "/status", timeout=(3, 4))
        response.raise_for_status()
        return response.json()
    except ValueError as exc:
        raise SystemExit(
            f"The server at {base_url} did not return relay status. Rebuild/install the current "
            "Glasses Relay app, then retry."
        ) from exc
    except requests.RequestException as exc:
        raise SystemExit(
            f"Can't reach the phone relay at {base_url}: {exc}\n"
            "Check that Glasses Relay is open and streaming, and copy the laptop URL shown in the app. "
            "The phone and laptop must be on the same Wi-Fi or phone hotspot; guest/campus Wi-Fi may "
            "block device-to-device traffic. Verify in the laptop browser with "
            f"{base_url}/status."
        ) from exc


def speak_on_laptop(text: str) -> bool:
    """Speak through the computer's speakers. Returns False if no speech engine works.

    On Windows this uses the built-in System.Speech voice via PowerShell, which needs no
    extra packages and avoids pyttsx3's habit of going silent after the first reply.
    Elsewhere it creates a fresh pyttsx3 engine per reply for the same reason.
    """
    if os.name == "nt":
        script = (
            "Add-Type -AssemblyName System.Speech; "
            "$s = New-Object System.Speech.Synthesis.SpeechSynthesizer; "
            "$s.Speak([Console]::In.ReadToEnd())"
        )
        try:
            result = subprocess.run(
                ["powershell", "-NoProfile", "-Command", script],
                input=text, text=True, capture_output=True, timeout=10 + 0.2 * len(text),
            )
            if result.returncode == 0:
                return True
            print(f"Windows speech failed: {result.stderr.strip()[:200]}")
        except Exception as exc:
            print(f"Windows speech failed: {exc}")
    try:
        import pyttsx3
        engine = pyttsx3.init()
        engine.say(text)
        engine.runAndWait()
        engine.stop()
        return True
    except Exception as exc:
        print(f"Laptop speech unavailable ({exc}); replies are text only.")
        return False


def show_reply(question: str, reply: str):
    line = "─" * 60
    print(f"\n{line}\nYou:   {question}\nGuide: {reply}\n{line}", flush=True)


def speak_on_glasses(base_url: str, text: str, wait: bool = True, lang: str | None = None) -> bool:
    """Ask the phone app to speak `text`; the phone routes audio to the glasses over Bluetooth.

    POST /speak with JSON {"text": ..., "wait": true, "lang": "it"}. With wait=true the phone
    answers only after speech finishes, so the next question isn't recorded over the reply.
    Returns False if the phone can't speak (old app without /speak, or unreachable).
    """
    timeout = (3, 5 + 0.15 * len(text)) if wait else (3, 5)
    body = {"text": text, "wait": wait}
    if lang:
        body["lang"] = lang
    try:
        response = requests.post(base_url.rstrip("/") + "/speak", json=body, timeout=timeout)
    except requests.RequestException as exc:
        print(f"Couldn't send reply to the glasses ({exc}); speaking on the laptop instead.")
        return False
    if response.status_code == 404:
        print("The phone app has no /speak endpoint yet (update Glasses Relay); "
              "speaking on the laptop instead.")
        return False
    if not response.ok:
        print(f"Phone /speak failed (HTTP {response.status_code}: {response.text[:200]}); "
              "speaking on the laptop instead.")
        return False
    return True


class TranscriptPoller:
    """Turn the phone's /transcript into a stream of new questions, each answered once.

    The app keeps the last saved utterance at /transcript. Whatever is there when the
    script starts is treated as old, and after that a question is only sent when the
    text changes. (So saying exactly the same sentence twice in a row is ignored; add a
    word, e.g. "again", to repeat it.)
    """

    def __init__(self, base_url: str, interval: float = 0.25):
        self.url = base_url.rstrip("/") + "/transcript"
        self.interval = interval
        self.last: str | None = None

    def _read(self) -> str:
        response = requests.get(self.url, timeout=(1, 2))
        if response.status_code == 404:
            raise FileNotFoundError("no /transcript endpoint")
        response.raise_for_status()
        return response.text.strip()

    def check(self) -> bool:
        """Remember the current (old) transcript. False if the app has no /transcript."""
        try:
            self.last = self._read()
        except FileNotFoundError:
            return False
        except requests.RequestException as exc:
            print(f"(couldn't read transcript yet: {exc})")
            self.last = None
        return True

    def wait_for_new(self) -> str:
        failures = 0
        while True:
            try:
                text = self._read()
                failures = 0
            except (requests.RequestException, FileNotFoundError) as exc:
                failures += 1
                if failures in (1, 20, 200):
                    print(f"(transcript poll failed: {exc}; retrying…)", flush=True)
                time.sleep(1)
                continue
            if text and text != self.last:
                self.last = text
                return text
            time.sleep(self.interval)


# ---------------------------------------------------------------------------------------
# V-JEPA 2, running continuously
# ---------------------------------------------------------------------------------------
class LiveJepa:
    """V-JEPA 2 running in a background thread on the newest glasses frames.

    Every ~0.3 s it encodes the newest `ctx` frames (sampled at `fps`) and produces:
      * NOW: action labels (Something-Something-v2 attentive probe on encoder features);
      * an embedding (mean of the encoder tokens), used to tell whether a view is new;
      * optionally NEXT (--jepa-next, experimental): the predictor fills in the features of
        the following frames and the same probe labels them.
    Each result is passed to the registered callbacks (the memory recorder).
    """

    MODEL = "facebook/vjepa2-vitl-fpc16-256-ssv2"
    CLIP_LEN = 16
    TUBELET = 2  # V-JEPA 2 groups every 2 frames into one time step

    def __init__(self, buffer, model_name: str = MODEL, ctx: int = 6, fps: float = 3.0,
                 device: str = "auto", predict_next: bool = False, min_confidence: float = 0.1):
        if ctx % self.TUBELET or not 2 <= ctx < self.CLIP_LEN:
            raise ValueError("V-JEPA context must be even and between 2 and 14 frames")
        self.buffer = buffer
        self.model_name = model_name
        self.ctx, self.fps = ctx, fps
        self.requested_device = device
        self.predict_next = predict_next
        self.min_confidence = min_confidence
        self.horizon_seconds = (self.CLIP_LEN - ctx) / fps
        self.callbacks: list = []
        self.latest: dict | None = None
        self.error: str | None = None
        self.lock = threading.Lock()
        self.stop_event = threading.Event()
        self.ready = threading.Event()

    def start(self):
        threading.Thread(target=self.run, daemon=True, name="vjepa2-live").start()

    def close(self):
        self.stop_event.set()

    def _load(self):
        import torch
        with TRANSFORMERS_IMPORT_LOCK:
            from transformers import AutoModelForVideoClassification, AutoVideoProcessor
        if self.requested_device == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but unavailable")
        use_cuda = self.requested_device == "cuda" or (
            self.requested_device == "auto" and torch.cuda.is_available())
        self.torch = torch
        self.device = torch.device("cuda" if use_cuda else "cpu")
        print(f"Loading V-JEPA 2 {self.model_name} on {self.device.type}…", flush=True)
        self.processor = AutoVideoProcessor.from_pretrained(self.model_name, token=HF_TOKEN)
        model = AutoModelForVideoClassification.from_pretrained(self.model_name, token=HF_TOKEN).eval()
        self.dtype = torch.float32
        if use_cuda:
            self.dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
            model = model.to(self.device, dtype=self.dtype)
        else:
            try:  # int8 linear layers: much faster on CPU
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    model = torch.ao.quantization.quantize_dynamic(model, {torch.nn.Linear}, dtype=torch.qint8)
            except Exception as exc:
                print(f"(V-JEPA CPU quantization skipped: {exc})")
        self.model = model
        config = model.config
        n_tubelet = (config.crop_size // config.patch_size) ** 2  # tokens per time step
        n_ctx = self.ctx // self.TUBELET * n_tubelet
        n_total = self.CLIP_LEN // self.TUBELET * n_tubelet
        self.context_mask = [torch.arange(n_ctx, device=self.device).unsqueeze(0)]
        self.target_mask = [torch.arange(n_ctx, n_total, device=self.device).unsqueeze(0)]

    def _infer(self, frames: list[np.ndarray]):
        """Return (encoder tokens or None, NOW logits, NEXT logits or None) for BGR frames."""
        torch, model = self.torch, self.model
        h, w = frames[-1].shape[:2]  # frames can differ in size (e.g. across DAVIS clips)
        video = np.stack([cv2.cvtColor(f if f.shape[:2] == (h, w) else cv2.resize(f, (w, h)),
                                       cv2.COLOR_BGR2RGB) for f in frames])  # T, H, W, C
        pixels = self.processor(video, return_tensors="pt")["pixel_values_videos"].to(self.device, self.dtype)
        if self.predict_next:
            try:
                with torch.inference_mode():
                    hidden = model.vjepa2.encoder(pixel_values_videos=pixels).last_hidden_state
                    future = model.vjepa2.predictor(
                        encoder_hidden_states=hidden,
                        context_mask=self.context_mask,
                        target_mask=self.target_mask,
                    ).last_hidden_state
                    now_logits = model.classifier(model.pooler(hidden))
                    next_logits = model.classifier(model.pooler(future))
                return hidden, now_logits, next_logits
            except Exception as exc:
                self.predict_next = False
                print(f"(V-JEPA NEXT prediction unavailable: {type(exc).__name__}: {exc}; "
                      "using NOW only.)", flush=True)
        with torch.inference_mode():
            out = model(pixel_values_videos=pixels, output_hidden_states=True)
        hidden = out.hidden_states[-1] if getattr(out, "hidden_states", None) else None
        return hidden, out.logits, None

    def _top(self, logits) -> list[tuple[str, float]]:
        if logits is None:
            return []
        probs = logits.float().softmax(-1)[0].cpu().numpy()
        labels = self.model.config.id2label
        return [(labels[int(i)], float(probs[i])) for i in probs.argsort()[::-1][:3]
                if probs[i] >= self.min_confidence]

    def run(self):
        try:
            self._load()
        except Exception as exc:
            self.error = f"{type(exc).__name__}: {exc}"
            print(f"V-JEPA 2 unavailable ({self.error}); memory recording is off.", flush=True)
            return
        self.ready.set()
        print("V-JEPA 2 is running.", flush=True)
        previous = None
        failures = 0
        while not self.stop_event.is_set():
            clip = self.buffer.jepa_clip(self.ctx, 1.0 / self.fps)
            stamps = tuple(t for t, _ in clip)
            if len(clip) < self.ctx or stamps == previous:
                self.stop_event.wait(0.15)
                continue
            previous = stamps
            started = time.monotonic()
            try:
                hidden, now_logits, next_logits = self._infer([f for _, f in clip])
            except Exception as exc:
                failures += 1
                self.error = f"{type(exc).__name__}: {exc}"
                if failures in (1, 10, 100):
                    print(f"(V-JEPA 2 failed on a clip: {self.error})", flush=True)
                self.stop_event.wait(1)
                continue
            failures = 0
            result = {
                "frame_time": stamps[-1],
                "inference_ms": int((time.monotonic() - started) * 1000),
                "now": self._top(now_logits),
                "next": self._top(next_logits) if next_logits is not None else None,
                "embedding": hidden[0].float().mean(0).cpu().numpy() if hidden is not None else None,
            }
            with self.lock:
                self.latest, self.error = result, None
            for callback in self.callbacks:
                try:
                    callback(result)
                except Exception as exc:
                    print(f"(memory recorder error: {type(exc).__name__}: {exc})", flush=True)

    def note(self) -> str:
        """Short text note about the latest result (only used with --jepa-note)."""
        with self.lock:
            latest = dict(self.latest) if self.latest else None
        if not latest:
            return ""
        parts = []
        if latest["now"]:
            parts.append("current motion looks like: " + "; ".join(f"{n} ({p:.0%})" for n, p in latest["now"]))
        if latest.get("next"):
            parts.append(f"experimental guess for the next ~{self.horizon_seconds:.0f} s: "
                         + "; ".join(f"{n} ({p:.0%})" for n, p in latest["next"]))
        return ("V-JEPA 2 video model: " + "; ".join(parts) + ".") if parts else ""


# ---------------------------------------------------------------------------------------
# Memory: saved moments on disk
# ---------------------------------------------------------------------------------------
class MemoryStore:
    """Saved moments in a folder: frames/<id>.jpg, embeddings/<id>.npy, moments.jsonl."""

    def __init__(self, folder: str):
        self.folder = os.path.abspath(folder)
        self.frames_dir = os.path.join(self.folder, "frames")
        self.emb_dir = os.path.join(self.folder, "embeddings")
        self.index_path = os.path.join(self.folder, "moments.jsonl")
        os.makedirs(self.frames_dir, exist_ok=True)
        os.makedirs(self.emb_dir, exist_ok=True)
        self.lock = threading.Lock()
        self.moments: list[dict] = []
        if os.path.exists(self.index_path):
            with open(self.index_path, encoding="utf-8") as fh:
                for line in fh:
                    line = line.strip()
                    if line:
                        try:
                            self.moments.append(json.loads(line))
                        except json.JSONDecodeError:
                            pass

    def __len__(self):
        return len(self.moments)

    def add(self, frame: np.ndarray, t: float, trigger: str, label: str | None = None,
            confidence: float | None = None, novelty: float | None = None,
            embedding: np.ndarray | None = None) -> dict:
        moment_id = datetime.fromtimestamp(t).strftime("%Y%m%d-%H%M%S-%f")[:-3]
        frame_rel = os.path.join("frames", moment_id + ".jpg")
        cv2.imwrite(os.path.join(self.folder, frame_rel), frame, [cv2.IMWRITE_JPEG_QUALITY, 88])
        if embedding is not None:
            np.save(os.path.join(self.emb_dir, moment_id + ".npy"), embedding.astype(np.float32))
        moment = {"id": moment_id, "time": t, "trigger": trigger, "label": label,
                  "confidence": confidence, "novelty": novelty, "caption": None, "frame": frame_rel}
        with self.lock:
            self.moments.append(moment)
            with open(self.index_path, "a", encoding="utf-8") as fh:
                fh.write(json.dumps(moment) + "\n")
        return moment

    def _rewrite(self):
        tmp = self.index_path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as fh:
            for moment in self.moments:
                fh.write(json.dumps(moment) + "\n")
        os.replace(tmp, self.index_path)

    def set_caption(self, moment_id: str, caption: str):
        with self.lock:
            for moment in self.moments:
                if moment["id"] == moment_id:
                    moment["caption"] = caption
            self._rewrite()

    def clear_captions(self):
        with self.lock:
            for moment in self.moments:
                moment["caption"] = None
            self._rewrite()

    def uncaptioned(self) -> list[dict]:
        with self.lock:
            return [m for m in self.moments if not m.get("caption")]

    def frame(self, moment: dict) -> np.ndarray | None:
        return cv2.imread(os.path.join(self.folder, moment["frame"]))

    def embedding(self, moment: dict) -> np.ndarray | None:
        path = os.path.join(self.emb_dir, moment["id"] + ".npy")
        return np.load(path) if os.path.exists(path) else None

    def clear(self):
        with self.lock:
            for sub in (self.frames_dir, self.emb_dir):
                shutil.rmtree(sub, ignore_errors=True)
                os.makedirs(sub, exist_ok=True)
            self.moments = []
            self._rewrite()

    def search(self, text: str, k: int = 4) -> tuple[list[dict], bool]:
        """Best moments for a question: newest caption matches first, else newest moments.

        Returns (moments, matched) where matched says whether any caption matched.
        """
        words = query_terms(text)
        with self.lock:
            moments = list(self.moments)
        scored = []
        for m in moments:
            caption_terms = query_terms(m.get("caption") or "", keep_all=True)
            score = len(words & caption_terms)
            if score:
                scored.append((score, m["time"], m))
        if scored:
            best = max(s for s, _, _ in scored)
            # Prefer the strongest matches, newest first; that's where the object was last seen.
            top = sorted((x for x in scored if x[0] == best), key=lambda x: -x[1])[:k]
            return [m for _, _, m in top], True
        # Nothing matched (or no captions yet): newest uncaptioned first, then newest overall.
        uncaptioned = sorted((m for m in moments if not m.get("caption")), key=lambda m: -m["time"])
        rest = sorted((m for m in moments if m.get("caption")), key=lambda m: -m["time"])
        return (uncaptioned + rest)[:k], False


STOPWORDS = set("""
a an the my your our their his her its i me you we they it is are was were be been am do does did
done have has had where what when which who how why can could would should will shall please help
find look looking search searching for to of in on at by with from into onto up down near next
leave left put placed place drop dropped lose lost last seen see saw time again now any some this
that these those there here just thing things item stuff mine remember know tell show said say
hi hey hello okay ok so well think maybe dont doesnt cant couldnt didnt haven havent im ive id
""".split())

SYNONYMS = [
    {"headphone", "headset", "earphone", "earbud", "airpod", "headphones"},
    {"phone", "mobile", "smartphone", "cellphone", "iphone"},
    {"key", "keychain", "keyring"},
    {"glass", "spectacle", "sunglass", "eyeglass"},
    {"wallet", "purse"},
    {"cup", "mug"},
    {"laptop", "computer", "notebook", "macbook"},
    {"bag", "backpack", "rucksack", "handbag"},
    {"charger", "cable", "cord"},
    {"remote", "controller"},
    {"bottle", "flask"},
    {"pen", "pencil"},
    {"watch", "smartwatch"},
    {"jacket", "coat"},
]


def _stem(word: str) -> str:
    for suffix in ("es", "s"):
        if word.endswith(suffix) and len(word) > len(suffix) + 2:
            return word[: -len(suffix)]
    return word


def query_terms(text: str, keep_all: bool = False) -> set[str]:
    """Content words of `text`, stemmed and expanded with simple synonyms."""
    words = re.findall(r"[a-z]+", text.lower().replace("’", "").replace("'", ""))
    terms = {_stem(w) for w in words if keep_all or w not in STOPWORDS}
    terms.discard("")
    expanded = set(terms)
    for group in SYNONYMS:
        stems = {_stem(g) for g in group}
        if terms & stems:
            expanded |= stems
    return expanded


# Something-Something-v2 labels that mean an object ends up somewhere, e.g. "Putting [something]
# on a surface", "Dropping [something] onto [something]", "Laying [something] on the table on its
# side". Not "Letting [something] roll…", "Pretending to put…" or "Throwing [something] in the air".
PUT_DOWN_RE = re.compile(r"^(putting|placing|dropping|laying|setting|stacking)\b|"
                         r"^throwing \[something\] (onto|on|into|against)\b", re.I)


class MemoryRecorder:
    """Decides, from V-JEPA's results, which moments to save.

    * action: a put-down type label (e.g. "Putting [something] on a surface") with at least
      `action_confidence`. The frame is taken ~0.3-1.3 s later, once the hand has moved away.
    * novelty: the current V-JEPA embedding is far from every recently saved moment. The
      threshold adapts: a value counts as "new" when it's in the top few percent of recent
      values (and above `novelty_min`), so it works without hand-tuning the distance scale.
    """

    def __init__(self, store: MemoryStore, buffer, action_confidence: float = 0.3,
                 novelty_min: float = 0.02, novelty_quantile: float = 0.97,
                 action_cooldown: float = 3.0, novelty_cooldown: float = 10.0,
                 min_gap: float = 2.0, compare_last: int = 50, verbose: bool = True,
                 use_action: bool = True, use_novelty: bool = True):
        self.store, self.buffer = store, buffer
        self.action_confidence = action_confidence
        self.novelty_min, self.novelty_quantile = novelty_min, novelty_quantile
        self.action_cooldown, self.novelty_cooldown, self.min_gap = action_cooldown, novelty_cooldown, min_gap
        self.verbose = verbose
        self.use_action, self.use_novelty = use_action, use_novelty
        self.pending: list[dict] = []
        self.history: collections.deque[float] = collections.deque(maxlen=400)
        self.recent: collections.deque[np.ndarray] = collections.deque(maxlen=compare_last)
        for moment in store.moments[-compare_last:]:
            emb = store.embedding(moment)
            if emb is not None:
                self.recent.append(emb)
        self.last = {"action": 0.0, "novelty": 0.0, "any": 0.0}
        self.last_novelty = None
        self.last_threshold = None
        self.lock = threading.Lock()

    def threshold(self) -> float:
        values = list(self.history)
        if len(values) < 10:
            return max(self.novelty_min, 0.1)
        return max(self.novelty_min, float(np.quantile(values, self.novelty_quantile)))

    def on_result(self, result: dict):
        with self.lock:
            now = result["frame_time"]
            self._flush(now)
            embedding = result.get("embedding")
            for label, p in (result.get("now") or []) if self.use_action else []:
                if (p >= self.action_confidence and PUT_DOWN_RE.match(label)
                        and now - self.last["action"] >= self.action_cooldown):
                    self.last["action"] = now
                    self.pending.append({"kind": "action", "t": now, "due": now + 1.3,
                                         "window": (now + 0.3, now + 1.3), "label": label,
                                         "confidence": p, "embedding": embedding})
                    break
            if embedding is not None:
                novelty = (min(cosine_distance(embedding, e) for e in self.recent)
                           if self.recent else 1.0)
                threshold = self.threshold()
                if self.recent:  # the very first view is always "new"; keep it out of the statistics
                    self.history.append(novelty)
                self.last_novelty, self.last_threshold = novelty, threshold
                if (self.use_novelty and novelty > threshold
                        and now - self.last["novelty"] >= self.novelty_cooldown):
                    self.last["novelty"] = now
                    self.pending.append({"kind": "novelty", "t": now, "due": now + 0.5,
                                         "window": (now - 0.5, now + 0.5), "novelty": novelty,
                                         "embedding": embedding})

    def _flush(self, now: float):
        due = [p for p in self.pending if p["due"] <= now]
        self.pending = [p for p in self.pending if p["due"] > now]
        for p in due:
            if p["t"] - self.last["any"] < self.min_gap and p["kind"] == "novelty":
                continue  # an action moment was just saved; that covers this view too
            frame = self.buffer.sharpest_between(*p["window"])
            if frame is None:
                recent = self.buffer.recent(limit=1)
                if not recent:
                    continue
                frame = recent[0]
            moment = self.store.add(frame, p["t"], p["kind"], label=p.get("label"),
                                    confidence=p.get("confidence"), novelty=p.get("novelty"),
                                    embedding=p.get("embedding"))
            self.last["any"] = p["t"]
            if p.get("embedding") is not None:
                self.recent.append(p["embedding"])
            if self.verbose:
                why = (f"{p['label']} ({p['confidence']:.0%})" if p["kind"] == "action"
                       else f"new view (distance {p['novelty']:.3f})")
                print(f"(memory: saved moment #{len(self.store)} – {why})", flush=True)

    def status(self) -> str:
        nov = "n/a" if self.last_novelty is None else f"{self.last_novelty:.3f}"
        thr = "n/a" if self.last_threshold is None else f"{self.last_threshold:.3f}"
        return f"{len(self.store)} moments saved; last novelty {nov}, current threshold {thr}"


class TimerRecorder:
    """Baseline for experiments: save the sharpest frame of the last second every `interval` s."""

    def __init__(self, store: MemoryStore, buffer, interval: float = 5.0):
        self.store, self.buffer, self.interval = store, buffer, interval
        self.stop_event = threading.Event()

    def start(self):
        threading.Thread(target=self.run, daemon=True, name="timer-baseline").start()

    def run(self):
        while not self.stop_event.wait(self.interval):
            if self.buffer.age() > 2:
                continue  # stream not live
            now = time.time()
            frame = self.buffer.sharpest_between(now - 1.0, now)
            if frame is not None:
                self.store.add(frame, now, "timer")


class Captioner:
    """Writes a one-line Qwen caption for each saved moment while nobody is asking anything."""

    def __init__(self, guide: "Guide", store: MemoryStore, busy: threading.Event, idle_seconds: float = 2.0):
        self.guide, self.store, self.busy, self.idle_seconds = guide, store, busy, idle_seconds
        self.last_activity = time.time()
        self.stop_event = threading.Event()

    def start(self):
        threading.Thread(target=self.run, daemon=True, name="captioner").start()

    def run(self):
        failures = 0
        while not self.stop_event.is_set():
            if self.busy.is_set() or time.time() - self.last_activity < self.idle_seconds:
                self.stop_event.wait(0.5)
                continue
            todo = self.store.uncaptioned()
            if not todo:
                self.stop_event.wait(1.0)
                continue
            moment = todo[0]
            frame = self.store.frame(moment)
            if frame is None:
                self.store.set_caption(moment["id"], "(image missing)")
                continue
            try:
                caption = self.guide.caption(frame)
                failures = 0
            except CaptionInterrupted:
                continue  # a question came in; this moment gets captioned later
            except Exception as exc:
                failures += 1
                if failures in (1, 10):
                    print(f"(captioning failed: {type(exc).__name__}: {exc})", flush=True)
                self.stop_event.wait(5)
                continue
            self.store.set_caption(moment["id"], caption or "(nothing recognisable)")


# ---------------------------------------------------------------------------------------
# Qwen-VL guide
# ---------------------------------------------------------------------------------------
MEMORY_QUESTION_RE = re.compile(
    r"\b(where (did|have|had) i|where('s| is| are| was| were) (my|the)|did i (leave|put|drop|lose)|"
    r"have you seen|you seen my|last (saw|seen|time)|lost my|can ?t find|cannot find|find my|"
    r"remember where|where i (left|put)|left my|put my)\b", re.I)


def is_memory_question(question: str) -> bool:
    text = question.lower().replace("’", "'")
    text = re.sub(r"\b(where|what)'s\b", r"\1 is", text).replace("'", " ")
    return bool(MEMORY_QUESTION_RE.search(text))


class CaptionInterrupted(Exception):
    """A background caption was stopped because a question came in."""


class Guide:
    """Qwen-VL: live answers, memory answers and captions."""

    _FILLER = (r"(?:(?:yes|yeah|yep|ok|okay|great|perfect|nice|cool|thanks|thank you|"
               r"si|va bene|bene|perfetto|ottimo|grazie)\s*)*")
    DONE_RE = re.compile(
        rf"{_FILLER}(?:ive found it|ive found them|(?:i\s+)?(?:found it|found them|have found it|have found them)|"
        r"(?:i\s*am|im)\s+done|done|finished|all done|task complete|thats all|there it is|there they are)"
        rf"\s*{_FILLER}"
    )
    STOP_RE = re.compile(
        rf"{_FILLER}(?:please\s+)?(?:stop|cancel|quit|never ?mind|end task|end the task|basta|ferma|fermati|lascia stare)"
        rf"(?:\s+please)?\s*{_FILLER}"
    )

    def __init__(self, model_name: str = DEFAULT_QWEN, four_bit: bool = True):
        self.model_name = model_name
        self.four_bit = four_bit
        self.goal: str | None = None
        self.history: list[tuple[str, str]] = []
        self.video_ok = True
        self.max_reply_tokens = 80  # replies are 1-3 spoken sentences; fewer tokens = faster
        self.detailed_captions = True
        self.processor = None
        self.model = None
        self.lock = threading.Lock()  # one generation at a time (answers and captions share Qwen)
        self.question_waiting = threading.Event()  # set while a question wants Qwen: stops captions
        self.factor = 32 if "qwen3" in model_name.lower() else 28  # image patch size x merge
        # Task mode (--task): a checklist to coach through, plus V-JEPA's recent action timeline.
        self.task: Task | None = None
        self.timeline: ActionTimeline | None = None
        self.lang: str | None = None  # e.g. "it": fixed replies in that language

    # ---- loading --------------------------------------------------------------------------
    def load_model(self):
        import torch
        with TRANSFORMERS_IMPORT_LOCK:
            from transformers import AutoModelForImageTextToText, AutoProcessor
        print(f"Loading {self.model_name} (first run downloads the model)…", flush=True)
        f = self.factor
        try:  # cap image size: full-size frames cost thousands of tokens each
            self.processor = AutoProcessor.from_pretrained(
                self.model_name, token=HF_TOKEN, size={"shortest_edge": 256 * f * f, "longest_edge": 640 * f * f})
        except Exception:
            self.processor = AutoProcessor.from_pretrained(self.model_name, token=HF_TOKEN)
        kwargs = {"device_map": "auto"}
        if self.four_bit:
            try:
                import bitsandbytes  # noqa: F401
                from transformers import BitsAndBytesConfig
                kwargs["quantization_config"] = BitsAndBytesConfig(
                    load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.float16)
                print("Using 4-bit Qwen (fits in ~3-4 GB of GPU memory).")
            except ImportError:
                print("bitsandbytes isn't installed, so Qwen loads without 4-bit compression "
                      "(pip install bitsandbytes, or use --no-4bit to hide this message).")
        try:
            self.model = AutoModelForImageTextToText.from_pretrained(self.model_name, dtype="auto", token=HF_TOKEN, **kwargs)
        except TypeError:  # older transformers
            self.model = AutoModelForImageTextToText.from_pretrained(self.model_name, torch_dtype="auto", token=HF_TOKEN, **kwargs)
        self.model.eval()
        placement = set(str(v) for v in (getattr(self.model, "hf_device_map", None) or {}).values())
        offloaded = placement & {"cpu", "disk"}
        device = next(self.model.parameters()).device
        if torch.cuda.is_available():
            total = torch.cuda.get_device_properties(0).total_memory / 1e9
            print(f"GPU: {torch.cuda.get_device_name(0)} with {total:.1f} GB memory.")
        if offloaded:
            print("WARNING: Qwen doesn't fit in GPU memory, so part of it runs on the "
                  f"{'/'.join(sorted(offloaded))}. Answers will be slow.", flush=True)
        elif device.type == "cuda":
            print("Qwen is fully on the GPU.")
        else:
            print("WARNING: Qwen is running on the CPU, so answers will be slow.", flush=True)

    # ---- generation -----------------------------------------------------------------------
    def _generate(self, content: list[dict], images=None, videos=None, fps: float | None = None,
                  max_new_tokens: int | None = None, background: bool = False) -> str:
        import torch
        if self.model is None:
            self.load_model()
        messages = [{"role": "user", "content": content}]
        rendered = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        kwargs = {"text": [rendered], "return_tensors": "pt"}
        if images:
            kwargs["images"] = images
        if videos:
            kwargs["videos"] = videos
        max_new_tokens = max_new_tokens or self.max_reply_tokens
        if background and self.question_waiting.is_set():
            raise CaptionInterrupted()
        wait_started = time.monotonic()
        with self.lock:
            waited = time.monotonic() - wait_started
            if waited > 0.3 and not background:
                print(f"(waited {waited:.1f} s for a background caption to finish)", flush=True)
            if videos and fps:
                inputs = self._process_video(kwargs, videos, fps)
            else:
                inputs = self.processor(**kwargs)
            inputs = inputs.to(self.model.device)
            with torch.inference_mode():
                gen_kwargs = {}
                if background:
                    gen_kwargs["stopping_criteria"] = self._stop_when_question()
                output = self.model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False,
                                             **gen_kwargs)
            if background and self.question_waiting.is_set():
                raise CaptionInterrupted()
        return self.processor.batch_decode(
            output[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True)[0].strip()

    def _stop_when_question(self):
        """Stopping criterion that ends a background generation as soon as a question arrives."""
        import torch
        from transformers import StoppingCriteria, StoppingCriteriaList
        flag = self.question_waiting

        class StopOnQuestion(StoppingCriteria):
            def __call__(self, input_ids, scores, **kwargs):
                return torch.full((input_ids.shape[0],), flag.is_set(), dtype=torch.bool,
                                  device=input_ids.device)

        return StoppingCriteriaList([StopOnQuestion()])

    def _process_video(self, kwargs: dict, videos: list[np.ndarray], fps: float):
        """Run the processor on our already-sampled frames, telling it their real timing.

        Newer transformers want video_metadata (otherwise Qwen3-VL assumes 24 fps and gets
        the clip's timestamps wrong) and resample frames unless do_sample_frames=False.
        Older versions don't know these arguments, so fall back step by step.
        """
        n = len(videos[0])
        metadata = [{"fps": fps, "total_num_frames": n, "duration": n / fps,
                     "frames_indices": list(range(n))}]
        attempts = [
            {"video_metadata": metadata, "do_sample_frames": False, "cap_pixels_per_frame": True},
            {"video_metadata": metadata, "do_sample_frames": False},
            {"fps": fps},
            {},
        ]
        last_exc = None
        for extra in attempts:
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    return self.processor(**kwargs, **extra)
            except (TypeError, ValueError, AttributeError, KeyError) as exc:
                last_exc = exc
        raise last_exc

    def _video_clip(self, video: list[np.ndarray]) -> np.ndarray:
        frames = list(video)
        if len(frames) % 2:  # Qwen-VL merges frames in pairs
            frames = frames[1:]
        h, w = frames[0].shape[:2]
        scale = min(1.0, 448 / max(h, w))
        f = self.factor
        size = (max(f, int(w * scale) // f * f), max(f, int(h * scale) // f * f))
        return np.stack([cv2.cvtColor(cv2.resize(fr, size), cv2.COLOR_BGR2RGB) for fr in frames])

    # ---- conversation state ---------------------------------------------------------------
    @staticmethod
    def _normalize(text: str) -> str:
        text = text.lower().replace("’", "").replace("'", "")
        text = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode()  # "sì" -> "si"
        return " ".join(re.sub(r"[^a-z ]+", " ", text).split())

    # Checklist commands (task mode), English and Italian. Matched on _normalize()d text, so
    # accents are dropped ("più" -> "piu") and only whole utterances count.
    TASK_DONE_RE = re.compile(
        rf"{_FILLER}(?:(?:i\s*am|im|its)\s+)?(?:done|finished|step done|next step|next|"
        r"fatto|finito|ho fatto|ho finito|avanti|prossimo|prossimo passo|passo successivo|vai avanti)"
        rf"\s*{_FILLER}")
    TASK_BACK_RE = re.compile(r"(?:go\s+)?back|previous(?: step)?|indietro|torna indietro|passo precedente")
    TASK_REPEAT_RE = re.compile(
        r"(?:repeat|again|what(?: is|s)? the step|which step|current step|"
        r"ripeti|che passo|a che passo sono|a che punto sono|qual e il passo|passo attuale)(?: please| per favore)?")

    def _say_step(self, ack: bool = False) -> str:
        task, it = self.task, (self.lang or "").startswith("it")
        prefix = ("Ok. " if it else "Okay. ") if ack else ""
        if task.done:
            return prefix + (f"Tutti i {len(task.steps)} passi sono fatti: {task.goal}." if it
                             else f"All {len(task.steps)} steps are done: {task.goal}.")
        return prefix + (f"Passo {task.idx + 1} di {len(task.steps)}: {task.steps[task.idx]}" if it
                         else f"Step {task.idx + 1} of {len(task.steps)}: {task.steps[task.idx]}")

    def check_command(self, question: str) -> str | None:
        """Handle 'I found it' / 'stop' and checklist commands. Returns a reply, or None."""
        normalized = self._normalize(question)
        if self.task is not None:
            if self.TASK_DONE_RE.fullmatch(normalized):
                self.task.move(+1)
                self.history = []
                return self._say_step(ack=True)
            if self.TASK_BACK_RE.fullmatch(normalized):
                self.task.move(-1)
                self.history = []
                return self._say_step()
            if self.TASK_REPEAT_RE.fullmatch(normalized):
                return self._say_step()
        if self.STOP_RE.fullmatch(normalized):
            self.goal, self.history = None, []
            return "Okay, I'll stop. Ask me anything when you need me."
        if self.goal is not None and self.DONE_RE.fullmatch(normalized):
            self.goal, self.history = None, []
            return "Great, glad you found it."
        return None

    def _remember_turn(self, question: str, reply: str):
        if self.goal is None:
            self.goal = question
        self.history.append((question, reply))
        self.history = self.history[-4:]

    def _history_text(self) -> str:
        if not self.history:
            return "(This is the first turn.)"
        return "\n".join(f"User: {u}\nAssistant: {a}" for u, a in self.history)

    BASE_RULES = (
        "You are a voice guide speaking through the wearer's smart glasses. The images are "
        "first-person views from a camera on the glasses: they show what the wearer is looking "
        "at, and the wearer never appears in them (at most their own hands at the edge). Talk to "
        "the wearer as 'you'. People visible in the images are other people near the wearer; if "
        "one of them has the requested object (wearing or holding it), say so plainly. Objects "
        "on a screen or phone are pictures, not real locations. Answer in one to three short "
        "spoken sentences, no lists or markdown. Never claim to see something that isn't visible; "
        "if unsure, say so and tell the wearer where to look next. Ground locations in visible "
        "landmarks (for example 'on the table next to the keyboard'). Reply in the language the "
        "wearer speaks."
    )

    TASK_RULES = (
        "You are also coaching the wearer through the checklist below, one step at a time. Give ONE "
        "concrete next action for the current step. 'Recent motion' comes from the V-JEPA 2 video "
        "model watching the glasses all the time: its labels are generic templates ('something' = "
        "some object) and can be wrong, so use it only to know what the wearer did BEFORE the "
        "attached images and trust the images for which objects are involved. Set step_done to true "
        "only if the images show the current step is finished; if so, also tell the wearer the next "
        "step. Return only JSON: {\"say\": \"<what to say aloud>\", \"step_done\": true or false}"
    )

    def _task_block(self) -> str:
        if self.task is None:
            return ""
        timeline = self.timeline.summary() if self.timeline is not None else "(V-JEPA is off)"
        return (f"{self.TASK_RULES}\n{self.task.prompt()}\n"
                f"Recent motion (automatic, oldest first):\n{timeline}\n")

    def _finish_task_reply(self, raw: str) -> str:
        """Task mode: parse Qwen's JSON, advance the checklist if the step is done."""
        say, step_done = parse_reply(raw)
        if step_done and not self.task.done:
            self.task.move(+1)
            print(f"(step done → {self.task.step()})", flush=True)
        self.task.last_instruction = say
        return say

    # ---- live questions ---------------------------------------------------------------------
    def answer_live(self, question: str, current: np.ndarray | None, video: list[np.ndarray] | None,
                    video_seconds: float, jepa_note: str = "") -> str:
        use_video = bool(video) and len(video) >= 2 and self.video_ok and current is not None
        if current is None:
            return "I can't see anything from the glasses right now. Please check the video stream."
        if use_video:
            view = (f"Attached: a first-person video of the last {video_seconds:.0f} seconds (oldest "
                    "first), then one sharp image of what the wearer sees right now. For questions "
                    "about what is in front of the wearer now (counting, reading, gestures), answer "
                    "from that current image. Things seen earlier in the video are still where they "
                    "were: tell the wearer which way to turn to see them again.")
        else:
            view = "Attached: one sharp image of what the wearer sees right now."
        prompt = (
            f"{self.BASE_RULES}\n{view}\n"
            + (f"{jepa_note} Use this only for what is happening over time; trust the images.\n" if jepa_note else "")
            + (self._task_block() or f"Current task: {self.goal or question}\n")
            + "Recent conversation (earlier answers describe earlier moments and may be outdated; "
            f"never repeat an earlier answer, always look again):\n{self._history_text()}\n"
            f"User just said: {question}"
        )
        reply = ""
        # JSON ({"say", "step_done"}) needs a few more tokens than a plain spoken reply
        tokens = self.max_reply_tokens + 30 if self.task is not None else None
        if use_video:
            try:
                content = [{"type": "video"}, {"type": "image"}, {"type": "text", "text": prompt}]
                reply = self._generate(content, images=[to_pil(current)], videos=[self._video_clip(video)],
                                       fps=len(video) / max(video_seconds, 0.1), max_new_tokens=tokens)
            except Exception as exc:
                self.video_ok = False
                print(f"(Qwen video input not supported here: {type(exc).__name__}: {exc}; "
                      "using still images from now on.)", flush=True)
                return self.answer_live(question, current, None, video_seconds, jepa_note)
        else:
            reply = self._generate([{"type": "image"}, {"type": "text", "text": prompt}],
                                   images=[to_pil(current)], max_new_tokens=tokens)
        if self.task is not None and reply:
            reply = self._finish_task_reply(reply)
        reply = reply or "I can't tell from this view. Please slowly look around."
        self._remember_turn(question, reply)
        return reply

    # ---- memory questions -------------------------------------------------------------------
    def answer_memory(self, question: str, current: np.ndarray | None, moments: list[dict],
                      store: MemoryStore, matched: bool) -> str:
        images, content = [], []
        if current is not None:
            content += [{"type": "text", "text": "Current view (right now):"}, {"type": "image"}]
            images.append(to_pil(current))
        now = time.time()
        for i, moment in enumerate(moments, 1):
            frame = store.frame(moment)
            if frame is None:
                continue
            caption = moment.get("caption") or "not described yet"
            content += [{"type": "text", "text": f"Memory {i}: saved {describe_time(moment['time'], now)}. "
                                                 f"Description: {caption}"},
                        {"type": "image"}]
            images.append(to_pil(frame))
        if not images:
            return "I can't see anything right now and I have no saved memories yet."
        search_note = ("These memories were picked because their descriptions mention what the wearer "
                       "is looking for." if matched else
                       "No saved description mentions what the wearer is looking for, so these are just "
                       "the most recent memories.")
        prompt = (
            f"{self.BASE_RULES}\n"
            "The wearer is looking for something. Besides the current view, you get memories: frames "
            f"the glasses saved earlier, each with when it was saved. {search_note}\n"
            "If the object is in the current view, say so first. Otherwise find the most recent memory "
            "where the object is clearly visible and tell the wearer where it was and when, using that "
            "memory's time phrase (for example 'About 10 minutes ago, it was on the bed next to the "
            "pillow'). If it appears in several memories, use the most recent one. If no image shows "
            "it, say you haven't seen it and suggest where to look. Don't mention memory numbers.\n"
            f"Recent conversation:\n{self._history_text()}\n"
            f"User just said: {question}"
        )
        content.append({"type": "text", "text": prompt})
        reply = self._generate(content, images=images, max_new_tokens=self.max_reply_tokens + 20)
        reply = reply or "I couldn't find it in what I've seen so far."
        self._remember_turn(question, reply)
        return reply

    # ---- captions and checks ----------------------------------------------------------------
    def caption(self, frame: np.ndarray) -> str:
        if self.detailed_captions:
            # Detailed: every object incl. small ones, so a later search for e.g. "keys" or
            # "earbuds" can find this moment. Sharper image so small objects survive.
            prompt = ("This is a first-person view from smart glasses. List EVERY object you can "
                      "see, including small ones (keys, phone, earbuds, headphones, glasses, wallet, "
                      "cables, cups, bottles, remote, pens, bags, clothes). For each give its colour "
                      "and exactly where it is, relative to furniture or other objects (e.g. 'black "
                      "over-ear headphones on the bed, next to the white pillow; silver keys on the "
                      "desk, left of the laptop'). Separate objects with semicolons. Start with the "
                      "kind of room or place if clear. No other text.")
            max_side, max_tokens = 896, 150
        else:
            prompt = ("This is a first-person view from smart glasses. In one line, list the main "
                      "movable objects you can see and where each one is, naming the furniture or "
                      "surface (e.g. 'black headphones on the bed next to the pillow; blue mug on the "
                      "desk by the laptop'). Mention the kind of room if clear. No other text.")
            max_side, max_tokens = 448, 40
        h, w = frame.shape[:2]
        scale = min(1.0, max_side / max(h, w))
        small = cv2.resize(frame, (int(w * scale), int(h * scale))) if scale < 1 else frame
        text = self._generate([{"type": "image"}, {"type": "text", "text": prompt}],
                              images=[to_pil(small)], max_new_tokens=max_tokens, background=True)
        return " ".join(text.split())

    def is_visible(self, frame: np.ndarray, obj: str) -> bool:
        prompt = f"Is there a {obj} visible in this image? Answer only yes or no."
        text = self._generate([{"type": "image"}, {"type": "text", "text": prompt}],
                              images=[to_pil(frame)], max_new_tokens=3)
        return text.strip().lower().startswith("yes")


def save_view(folder: str, named_frames: dict[str, np.ndarray]):
    """Overwrite `folder` with the frames Qwen got this turn (for checking answers)."""
    try:
        os.makedirs(folder, exist_ok=True)
        for name in os.listdir(folder):
            if name.endswith(".jpg"):
                os.remove(os.path.join(folder, name))
        for name, frame in named_frames.items():
            if frame is not None:
                cv2.imwrite(os.path.join(folder, name + ".jpg"), frame)
    except OSError as exc:
        print(f"(couldn't save view images: {exc})")


def start_terminal_commands(memory: MemoryStore | None, recorder: MemoryRecorder | None,
                            guide: Guide | None = None):
    """Typed commands while the glasses mic is used (the terminal is free then).

    n / b / step         task mode: next step, previous step, show the current step
    m <object> [place]   mark that you just put something down (for compare_memory.py)
    status               show memory status
    recaption            write all captions again (e.g. after switching to detailed captions)
    clear memory         delete all saved moments
    """
    markers_path = os.path.join(memory.folder if memory is not None else os.getcwd(), "markers.csv")

    def run():
        confirm_clear = False
        for line in sys.stdin:
            cmd = line.strip()
            if not cmd:
                continue
            low = cmd.lower()
            task = guide.task if guide is not None else None
            if low in ("n", "b", "step") and task is not None:
                task.move({"n": +1, "b": -1, "step": 0}[low])
                if low != "step":
                    guide.history = []
                print(f"(step {task.step()})", flush=True)
            elif low.startswith("m "):
                parts = cmd[2:].strip().split(maxsplit=1)
                obj = parts[0] if parts else ""
                place = parts[1] if len(parts) > 1 else ""
                new = not os.path.exists(markers_path)
                with open(markers_path, "a", encoding="utf-8") as fh:
                    if new:
                        fh.write("epoch,time,object,place\n")
                    t = time.time()
                    fh.write(f"{t:.3f},{datetime.fromtimestamp(t):%Y-%m-%d %H:%M:%S},{obj},{place.replace(',', ' ')}\n")
                print(f"(marked: {obj} {place} at {datetime.now():%H:%M:%S})", flush=True)
            elif low == "recaption":
                if memory is None:
                    print("(memory is off)")
                else:
                    memory.clear_captions()
                    print(f"(all {len(memory)} moments will be captioned again in quiet moments)", flush=True)
            elif low == "status":
                print(f"({recorder.status() if recorder is not None else 'memory is off'})", flush=True)
            elif low == "clear memory":
                if memory is None:
                    print("(memory is off)")
                elif confirm_clear:
                    memory.clear()
                    if recorder is not None:
                        recorder.recent.clear()
                    print("(memory cleared)", flush=True)
                    confirm_clear = False
                else:
                    confirm_clear = True
                    print("(type 'clear memory' again to delete all saved moments)", flush=True)
                    continue
            elif low == "help":
                print(start_terminal_commands.__doc__)
            else:
                print("(unknown command; type help)")
            confirm_clear = False

    threading.Thread(target=run, daemon=True, name="terminal-commands").start()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("relay", help="Phone relay base URL, e.g. http://192.168.1.42:8080")
    g = parser.add_argument_group("Qwen")
    g.add_argument("--model", default=os.getenv("QWEN_MODEL", DEFAULT_QWEN),
                   help=f"Qwen-VL model (default {DEFAULT_QWEN}; Qwen2.5-VL models also work)")
    g.add_argument("--no-4bit", action="store_true",
                   help="load Qwen without 4-bit compression (faster if it fits in GPU memory)")
    g.add_argument("--fast", action="store_true",
                   help="faster answers: 0.5 s look, 4 video frames, shorter replies")
    g.add_argument("--max-reply-tokens", type=int, default=None, help="cap on reply length (default 80)")
    g.add_argument("--view", choices=("video", "images"), default="video",
                   help="live questions: short video + sharp current image (default), or the image only")
    g.add_argument("--video-seconds", type=float, default=6.0, help="seconds of video for live questions (max 12)")
    g.add_argument("--video-frames", type=int, default=8, help="frames sampled from that video (more = slower)")
    g.add_argument("--look-seconds", type=float, default=1.5,
                   help="keep watching this long after a question and use the sharpest frame as 'now'")
    j = parser.add_argument_group("V-JEPA and memory")
    j.add_argument("--no-jepa", action="store_true", help="no V-JEPA (and so no memory recording)")
    j.add_argument("--jepa-model", default=os.getenv("JEPA_MODEL", LiveJepa.MODEL))
    j.add_argument("--jepa-device", choices=("auto", "cuda", "cpu"), default="auto")
    j.add_argument("--jepa-note", action="store_true", help="also give Qwen V-JEPA's action labels as text")
    j.add_argument("--jepa-next", action="store_true", help="experimental: predict the next action too")
    j.add_argument("--memory-dir", default="memory", help="where saved moments are kept")
    j.add_argument("--no-memory", action="store_true", help="don't save or use memories")
    j.add_argument("--clear-memory", action="store_true", help="delete all saved moments at startup")
    j.add_argument("--action-confidence", type=float, default=0.3,
                   help="min V-JEPA confidence for a put-down action to save a moment")
    j.add_argument("--triggers", choices=("both", "action", "novelty"), default="both",
                   help="what makes V-JEPA save a moment: put-down actions, new views, or both")
    j.add_argument("--novelty-cooldown", type=float, default=10.0,
                   help="min seconds between 'new view' moments")
    j.add_argument("--no-captions", action="store_true", help="don't caption saved moments")
    j.add_argument("--short-captions", action="store_true",
                   help="shorter, faster captions (main objects only) instead of detailed ones")
    j.add_argument("--caption-idle", type=float, default=5.0,
                   help="only caption after this many quiet seconds (so captions don't delay answers)")
    j.add_argument("--record-baseline", action="store_true",
                   help="experiment: also save a frame every --baseline-interval s into <memory-dir>_timer")
    j.add_argument("--baseline-interval", type=float, default=5.0)
    m = parser.add_argument_group("speech")
    m.add_argument("--mic", choices=("glasses", "laptop"), default="glasses",
                   help="glasses: use the phone app's transcript automatically (default); "
                        "laptop: push-to-talk on the laptop microphone with Whisper")
    m.add_argument("--glasses-mic", action="store_const", const="glasses", dest="mic", help=argparse.SUPPRESS)
    m.add_argument("--whisper", default=os.getenv("WHISPER_MODEL", "small"))
    m.add_argument("--no-tts", action="store_true", help="print replies without speaking them")
    m.add_argument("--speak-on", choices=("glasses", "laptop", "both"), default="glasses",
                   help="where replies are spoken (glasses needs the phone's /speak endpoint)")
    m.add_argument("--lang", default=os.getenv("GUIDE_LANG"),
                   help="language you speak, e.g. it or en: sets the glasses' voice, Whisper's language "
                        "and the fixed replies (default: English voice, Whisper auto-detects)")
    t = parser.add_argument_group("task coach")
    t.add_argument("--task", help="checklist file (see tasks/shelf.txt): coach through it step by step. "
                                  "Say 'done'/'fatto' or 'back'/'indietro' to move, 'repeat'/'ripeti' to hear the step")
    args = parser.parse_args()
    if args.fast:  # only override settings the user left at their defaults
        if args.look_seconds == 1.5:
            args.look_seconds = 0.5
        if args.video_frames == 8:
            args.video_frames = 4
        if args.max_reply_tokens is None:
            args.max_reply_tokens = 50
    try:
        args.relay = normalize_relay_url(args.relay)
    except ValueError as exc:
        parser.error(str(exc))

    print(f"Connecting to {args.relay}; keep the phone streaming.")
    relay_status = check_relay_connection(args.relay)
    if not relay_status.get("streaming"):
        print("Phone relay is reachable, but its camera stream is not live yet. Start streaming in the app.")

    whisper = None
    if args.mic == "laptop":
        try:
            from faster_whisper import WhisperModel
        except ImportError as exc:
            raise SystemExit("Laptop mic needs faster-whisper: pip install faster-whisper") from exc
        print(f"Loading local Whisper '{args.whisper}'…")
        whisper = WhisperModel(args.whisper, device="cpu", compute_type="int8")

    buffer = StreamBuffer(args.relay)
    threading.Thread(target=buffer.run, daemon=True).start()

    guide = Guide(args.model, four_bit=not args.no_4bit)
    if args.max_reply_tokens:
        guide.max_reply_tokens = args.max_reply_tokens
    guide.detailed_captions = not args.short_captions
    guide.lang = args.lang
    if args.task:
        try:
            guide.task = Task(args.task)
        except (OSError, ValueError) as exc:
            parser.error(f"--task: {exc}")
        print(f"Task: {guide.task.goal} ({len(guide.task.steps)} steps)")
    guide.load_model()  # before V-JEPA: two threads importing transformers at once can fail

    memory = recorder = None
    if not args.no_memory:
        memory = MemoryStore(args.memory_dir)
        if args.clear_memory:
            memory.clear()
        print(f"Memory: {len(memory)} saved moments in {memory.folder}")
    jepa = None
    if not args.no_jepa:
        jepa = LiveJepa(buffer, args.jepa_model, device=args.jepa_device, predict_next=args.jepa_next)
        if memory is not None:
            recorder = MemoryRecorder(memory, buffer, action_confidence=args.action_confidence,
                                      novelty_cooldown=args.novelty_cooldown,
                                      use_action=args.triggers in ("both", "action"),
                                      use_novelty=args.triggers in ("both", "novelty"))
            jepa.callbacks.append(recorder.on_result)
        if guide.task is not None:
            # LiveJepa predicts every ~0.3 s, so ask for 3 agreeing predictions (~1 s) per span
            guide.timeline = ActionTimeline(stable=3)
            jepa.callbacks.append(guide.timeline.on_jepa_result)
        jepa.start()
    elif memory is not None:
        print("V-JEPA is off, so no new memories are saved (existing ones can still be used).")
    timer = None
    if args.record_baseline:
        timer_store = MemoryStore(args.memory_dir.rstrip("/\\") + "_timer")
        timer = TimerRecorder(timer_store, buffer, args.baseline_interval)
        timer.start()
        print(f"Baseline: saving a frame every {args.baseline_interval:g} s in {timer_store.folder}")

    busy = threading.Event()
    captioner = None
    if memory is not None and not args.no_captions:
        captioner = Captioner(guide, memory, busy, idle_seconds=args.caption_idle)
        captioner.start()

    glasses_speech = args.speak_on in ("glasses", "both")
    view_dir = os.path.join(os.getcwd(), "last_view")

    def speak(reply: str):
        nonlocal glasses_speech
        if args.no_tts:
            return
        use_laptop = args.speak_on in ("laptop", "both")
        if glasses_speech and not speak_on_glasses(args.relay, reply, lang=args.lang):
            glasses_speech = False  # phone can't speak (e.g. no /speak): use the laptop from now on
            use_laptop = True
            if args.speak_on == "glasses":
                args.speak_on = "laptop"
        if use_laptop:
            speak_on_laptop(reply)

    transcripts = None
    if args.mic == "glasses":
        transcripts = TranscriptPoller(args.relay)
        if not transcripts.check():
            raise SystemExit("The phone app has no /transcript endpoint. Update Glasses Relay, "
                             "or run with --mic laptop to use the laptop microphone.")
        start_terminal_commands(memory, recorder, guide)
    print(f"Each turn, the images Qwen sees are saved in {view_dir}")
    print("\nReady. Ask about what you see, or e.g. \"where did I leave my headphones?\"")
    if transcripts is not None:
        print("Typed commands here: 'm <object> <place>' to mark a put-down, 'status', 'clear memory', 'help'"
              + (", 'n'/'b'/'step' for the checklist." if guide.task is not None else "."))
    if guide.task is not None:
        first = guide._say_step()
        show_reply("(task start)", first)
        speak(first)

    try:
        while True:
            try:
                if transcripts is not None:
                    print("\nListening: speak through the glasses and press Stop in the app (Ctrl+C to quit)…",
                          flush=True)
                    question = transcripts.wait_for_new()
                else:
                    input("\nPress Enter to start speaking (Ctrl+C to quit)… ")
                    audio = record_push_to_talk()
                    if audio.size < 1600:
                        print("No speech captured.")
                        continue
                    segments, _ = whisper.transcribe(audio, language=args.lang or "en", vad_filter=True)
                    question = " ".join(segment.text.strip() for segment in segments).strip()
                if not question:
                    print("I didn’t catch that.")
                    continue
                busy.set()
                guide.question_waiting.set()  # stops a running background caption right away
                try:
                    reply = handle_question(question, args, guide, buffer, memory, jepa, view_dir)
                finally:
                    busy.clear()
                    guide.question_waiting.clear()
                    if captioner:
                        captioner.last_activity = time.time()
                show_reply(question, reply)
                speak(reply)
            except KeyboardInterrupt:
                raise
            except Exception as exc:
                print(f"Error: {type(exc).__name__}: {exc}")
                time.sleep(0.5)
    except KeyboardInterrupt:
        print("\nBye.")
    finally:
        buffer.stop_event.set()
        if jepa:
            jepa.close()
        if timer:
            timer.stop_event.set()
        if captioner:
            captioner.stop_event.set()


def handle_question(question: str, args, guide: Guide, buffer: StreamBuffer,
                    memory: MemoryStore | None, jepa: LiveJepa | None, view_dir: str) -> str:
    print(f"You said: {question}", flush=True)
    command_reply = guide.check_command(question)
    if command_reply:
        return command_reply
    asked_at = time.time()
    live = buffer.age() <= 3
    if live and args.look_seconds > 0:
        # Keep watching briefly, so Qwen sees what you show while or right after asking.
        print(f"Looking for {args.look_seconds:g} s…", flush=True)
        time.sleep(args.look_seconds)
        live = buffer.age() <= 3
    current = None
    if live:
        current = buffer.sharpest_since(asked_at)
        if current is None:
            recent = buffer.recent(limit=1)
            current = recent[0] if recent else None
    print("Thinking…", flush=True)
    started = time.monotonic()
    named = {"now": current}
    use_memory = memory is not None and len(memory) > 0 and is_memory_question(question)
    if use_memory:
        moments, matched = memory.search(f"{question} {guide.goal or ''}", k=4)
        print(f"(memory: using {len(moments)} saved moment(s){'' if matched else ', none matched by description'})")
        for i, moment in enumerate(moments, 1):
            named[f"memory_{i}"] = memory.frame(moment)
        save_view(view_dir, named)
        reply = guide.answer_memory(question, current, moments, memory, matched)
    elif not live:
        age = buffer.age()
        print(f"(stream problem: {buffer.error or 'no new frames'})")
        if age == float("inf"):
            return "I'm not getting any video from the glasses yet. Please check the stream."
        return (f"The video from the glasses stopped {age:.0f} seconds ago, so I can't see what's in "
                "front of you. Please check the stream.")
    else:
        video = None
        seconds = min(args.video_seconds, buffer.keep_seconds)
        if args.view == "video" and guide.video_ok:
            video = buffer.sample(max(2, args.video_frames), seconds) or None
            for i, frame in enumerate(video or [], 1):
                named[f"video_{i}"] = frame
        save_view(view_dir, named)
        jepa_note = jepa.note() if (jepa and args.jepa_note) else ""
        if jepa_note:
            print(f"({jepa_note})")
        reply = guide.answer_live(question, current, video, seconds, jepa_note)
    print(f"(Qwen answered in {time.monotonic() - started:.1f} s)")
    return reply


if __name__ == "__main__":
    main()
