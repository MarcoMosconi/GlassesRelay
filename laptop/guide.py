#!/usr/bin/env python3
"""Local voice guide for the Glasses Relay stream.

Run from this directory with: python3 guide.py http://PHONE_IP:8080
Hold-to-talk is implemented as two Enter presses (start, then stop). Audio is
transcribed locally with faster-whisper; Qwen2.5-VL runs locally via Transformers.
"""
from __future__ import annotations

import argparse
import collections
import io
import os
import threading
import time

import cv2
import numpy as np
import requests


class StreamBuffer:
    """Continuously read MJPEG and retain only the latest few decoded frames."""

    def __init__(self, base_url: str, seconds: int = 8):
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

    def recent(self, limit: int = 4):
        with self.lock:
            return [frame.copy() for _, frame in list(self.frames)[-limit:]]


class Guide:
    """Stateful, checklist-bounded controller for the first stream setup workflow."""

    STEPS = [
        "Open Glasses Relay on the phone and start streaming.",
        "Open the relay address on the laptop and point the glasses at the screen that shows the address.",
        "Confirm that the laptop receives live frames. Finish only when /status reports streaming and at least one frame has arrived.",
    ]

    def __init__(self, base_url: str, model_name: str):
        self.base_url = base_url.rstrip("/")
        self.goal = "Set up the glasses stream and confirm the laptop receives video."
        self.steps = self.STEPS
        self.step_index = 0
        self.completion_criteria = "The laptop received an MJPEG frame and relay status is streaming."
        self.last_instruction = ""
        self.processor = None
        self.model = None
        self.model_name = model_name

    def load_model(self):
        import torch
        from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration
        print(f"Loading local vision model {self.model_name} (first run downloads model weights)…")
        self.processor = AutoProcessor.from_pretrained(self.model_name)
        self.model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            self.model_name, torch_dtype="auto", device_map="auto"
        )

    def answer(self, question: str, frames: list[np.ndarray], status: dict):
        from PIL import Image
        import torch

        if self.model is None:
            self.load_model()
        step = self.steps[min(self.step_index, len(self.steps) - 1)]
        visible = [Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)) for frame in frames]
        prompt = (
            "You are a concise glasses-based setup guide. Use only the provided recent images and "
            "relay status. Never claim unseen laptop-side facts from an image. If the relay status "
            "does not prove video arrived, say you cannot verify it yet. Give one short spoken reply. "
            "Do not invent or skip checklist steps.\n"
            f"Goal: {self.goal}\nChecklist step {self.step_index + 1}/{len(self.steps)}: {step}\n"
            f"Completion criteria: {self.completion_criteria}\n"
            f"Relay /status: {status}\nLast instruction: {self.last_instruction or '(none)'}\n"
            f"User said: {question}"
        )
        messages = [{"role": "user", "content": ([{"type": "image", "image": im} for im in visible]
                                                       + [{"type": "text", "text": prompt}])}]
        rendered = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = self.processor(text=[rendered], images=visible or None, return_tensors="pt").to(self.model.device)
        with torch.inference_mode():
            output = self.model.generate(**inputs, max_new_tokens=100, do_sample=False)
        response = self.processor.batch_decode(output[:, inputs.input_ids.shape[1]:], skip_special_tokens=True)[0].strip()
        self.last_instruction = response
        # Model never advances the procedure. Status is the objective evidence for the final step.
        if status.get("streaming") is True and status.get("laptop_received_frames") is True:
            self.step_index = len(self.steps)
            if question.strip():
                response = "The laptop is receiving video. You’re ready."
                self.last_instruction = response
        return response or "I can’t verify that yet. Please try again."


def record_push_to_talk(sample_rate: int = 16000) -> np.ndarray:
    try:
        import sounddevice as sd
    except ImportError as exc:
        raise RuntimeError("Install sounddevice to use laptop microphone push-to-talk") from exc
    chunks: list[np.ndarray] = []
    print("Press Enter to start speaking; press Enter again to stop.")
    input()
    def callback(indata, frames, timing, status):
        if status:
            print(status)
        chunks.append(indata[:, 0].copy())
    with sd.InputStream(samplerate=sample_rate, channels=1, dtype="float32", callback=callback):
        input("Listening… press Enter when finished: ")
    return np.concatenate(chunks) if chunks else np.zeros(0, dtype=np.float32)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("relay", help="Phone relay base URL, e.g. http://192.168.1.42:8080")
    parser.add_argument("--model", default=os.getenv("QWEN_MODEL", "Qwen/Qwen2.5-VL-3B-Instruct"))
    parser.add_argument("--whisper", default=os.getenv("WHISPER_MODEL", "small"))
    parser.add_argument("--glasses-mic", action="store_true",
                        help="use the Android app's on-glasses transcript instead of laptop push-to-talk")
    parser.add_argument("--no-tts", action="store_true", help="print replies without speaking them")
    args = parser.parse_args()
    try:
        from faster_whisper import WhisperModel
    except ImportError as exc:
        if not args.glasses_mic:
            raise SystemExit("Install laptop requirements first: pip install -r requirements.txt") from exc
        WhisperModel = None

    buffer = StreamBuffer(args.relay)
    thread = threading.Thread(target=buffer.run, daemon=True)
    thread.start()
    print(f"Connecting to {args.relay}; keep the phone streaming.")
    whisper = None
    if not args.glasses_mic:
        print(f"Loading local Whisper '{args.whisper}'…")
        whisper = WhisperModel(args.whisper, device="cpu", compute_type="int8")
    guide = Guide(args.relay, args.model)
    speaker = None
    if not args.no_tts:
        try:
            import pyttsx3
            speaker = pyttsx3.init()
        except Exception as exc:
            print(f"TTS unavailable ({exc}); replies will be printed.")
    while True:
        try:
            if args.glasses_mic:
                input("\nSpeak through the glasses, then press Enter (Ctrl+C to quit)… ")
                try:
                    question = requests.get(args.relay.rstrip("/") + "/transcript", timeout=3).text.strip()
                except Exception as exc:
                    print(f"Could not read glasses transcript: {exc}")
                    continue
            else:
                input("\nEnter to ask (Ctrl+C to quit)… ")
                audio = record_push_to_talk()
                if audio.size < 1600:
                    print("No speech captured.")
                    continue
                segments, _ = whisper.transcribe(audio, language="en", vad_filter=True)
                question = " ".join(segment.text.strip() for segment in segments).strip()
            if not question:
                print("I didn’t catch that.")
                continue
            try:
                status_response = requests.get(args.relay.rstrip("/") + "/status", timeout=3)
                status = status_response.json()
            except Exception as exc:
                status = {"streaming": False, "frames": 0, "error": str(exc)}
            frames = buffer.recent()
            status["laptop_received_frames"] = bool(frames)
            reply = guide.answer(question, frames, status)
            print(f"You: {question}\nJEPA: {reply}")
            if speaker:
                speaker.say(reply)
                speaker.runAndWait()  # microphone is closed before speech, preventing self-transcription
        except KeyboardInterrupt:
            print("\nBye.")
            buffer.stop_event.set()
            break


if __name__ == "__main__":
    main()
