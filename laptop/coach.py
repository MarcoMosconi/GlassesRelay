# laptop/coach.py   —   voice task coach: glasses camera + V-JEPA 2 action timeline + Qwen2.5-VL
#
#   you ask (push-to-talk) ─▶ Whisper ─▶ question ─┐
#   glasses frames ─▶ V-JEPA 2 ─▶ action timeline ─┼─▶ Qwen2.5-VL ─▶ short instruction ─▶ speech
#   checklist (goal, current step) ────────────────┘                 (+ "step done?" → next step)
#
# V-JEPA runs all the time and remembers WHAT MOTION happened in the last ~2 minutes; Qwen only sees a
# few frames from the moment you ask, so the timeline gives it the history ("you inserted it, twisted,
# pulled it out, now it won't go back in").
#
# Setup (CPU laptop):
#   pip install -r ../requirements.txt                    # includes faster-whisper
#   ollama pull qwen2.5vl:3b                               # https://ollama.com — fastest way on CPU
# Usage:
#   python3 coach.py <phone-ip[:port]> --task tasks/shelf.txt [--lang it]
# Keys in the window: SPACE start/stop talking · n / b next / previous step · Esc quit
# You can also type a question in the terminal and press Enter (handy without a mic).
import argparse, base64, json, re, shutil, subprocess, sys, threading, time, urllib.request
import cv2, numpy as np
from stream import FrameBuffer
from action_log import ActionLog

SYSTEM = """You are a hands-on task coach. You see through the camera of the user's smart glasses \
(first-person view, their hands are usually in frame) and they talk to you while they work.
Rules:
- Answer in 1-2 short sentences that will be read aloud. Give ONE concrete next action.
- Base what you say on the images. If you can't see or verify something, say so and tell them how \
to show you (e.g. "hold the part closer to your face").
- "Recent motion" comes from an automatic action recognizer. Its labels are generic templates \
("something" = some object) and can be wrong. Use it to understand what the user did BEFORE these \
frames; trust the images for which objects are involved.
- Follow the checklist. Set step_done to true only if the images show the current step is finished.
- Reply in the same language as the user's question.
Return only JSON: {"say": "<what to say>", "step_done": true or false}"""


# ---------------------------------------------------------------- task controller
class Task:
    """Checklist file: '# Goal: …' on the first line, then one step per line."""
    def __init__(self, path):
        lines = [l.strip() for l in open(path, encoding="utf-8") if l.strip()]
        self.goal = lines[0].lstrip("#").removeprefix(" Goal:").strip() if lines[0].startswith("#") else "(unspecified)"
        self.steps = [l for l in lines if not l.startswith("#")]
        assert self.steps, f"{path}: no steps"
        self.idx = 0
        self.last_instruction = ""

    def move(self, d): self.idx = min(max(self.idx + d, 0), len(self.steps))
    @property
    def done(self): return self.idx >= len(self.steps)
    def step(self): return "(all steps done)" if self.done else f"{self.idx + 1}/{len(self.steps)}: {self.steps[self.idx]}"

    def prompt(self):
        marks = "\n".join(f"  [{'x' if i < self.idx else '>' if i == self.idx else ' '}] {i + 1}. {s}"
                          for i, s in enumerate(self.steps))
        return f"Goal: {self.goal}\nChecklist:\n{marks}\nCurrent step: {self.step()}\n" \
               f"Your last instruction: {self.last_instruction or '(none yet)'}"


# ---------------------------------------------------------------- speech to text
class Mic:
    """Push-to-talk recorder (arecord, 16 kHz mono) + faster-whisper transcription."""
    def __init__(self, model_size, lang):
        from faster_whisper import WhisperModel
        if not shutil.which("arecord"): sys.exit("arecord not found (sudo apt install alsa-utils)")
        self.model = WhisperModel(model_size, device="cpu", compute_type="int8",
                                  use_auth_token=False)   # public model; skip any stale HF token
        self.lang, self.proc, self.data = lang, None, bytearray()

    @property
    def recording(self): return self.proc is not None

    def start(self):
        self.data = bytearray()
        self.proc = subprocess.Popen(["arecord", "-q", "-f", "S16_LE", "-r", "16000", "-c", "1", "-t", "raw"],
                                     stdout=subprocess.PIPE)
        threading.Thread(target=self._drain, args=(self.proc,), daemon=True).start()  # pipe must not fill up

    def _drain(self, proc):
        while chunk := proc.stdout.read(4096): self.data += chunk

    def stop(self):
        """Returns (text, language)."""
        self.proc.terminate(); self.proc.wait(); self.proc = None
        time.sleep(0.05)
        audio = np.frombuffer(bytes(self.data), np.int16).astype(np.float32) / 32768
        if len(audio) < 16000 * 0.3: return "", self.lang
        segments, info = self.model.transcribe(audio, language=self.lang, vad_filter=True)
        return " ".join(s.text.strip() for s in segments).strip(), info.language


# ---------------------------------------------------------------- Qwen2.5-VL
def jpeg_b64(rgb, width):
    h, w = rgb.shape[:2]
    small = cv2.resize(rgb, (width, round(h * width / w))) if w > width else rgb
    ok, buf = cv2.imencode(".jpg", cv2.cvtColor(small, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 85])
    return base64.b64encode(buf.tobytes()).decode()


class OllamaQwen:
    def __init__(self, model, host, width):
        self.model, self.url, self.width = model, host.rstrip("/") + "/api/chat", width

    def ask(self, prompt, images):
        body = {"model": self.model, "stream": False, "format": "json", "keep_alive": "30m",
                "options": {"temperature": 0.2, "num_predict": 160},
                "messages": [{"role": "system", "content": SYSTEM},
                             {"role": "user", "content": prompt, "images": [jpeg_b64(i, self.width) for i in images]}]}
        req = urllib.request.Request(self.url, json.dumps(body).encode(), {"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=600) as r:
            return json.load(r)["message"]["content"]


class HFQwen:
    """Fallback without Ollama: plain transformers on CPU (slow, ~8 GB RAM for the 3B model)."""
    def __init__(self, repo, width):
        import torch
        from PIL import Image
        from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration
        self.Image, self.width = Image, width
        self.proc = AutoProcessor.from_pretrained(repo)
        self.model = Qwen2_5_VLForConditionalGeneration.from_pretrained(repo, dtype=torch.bfloat16).eval()

    def ask(self, prompt, images):
        pics = []
        for rgb in images:
            h, w = rgb.shape[:2]
            pics.append(self.Image.fromarray(cv2.resize(rgb, (self.width, round(h * self.width / w)))))
        messages = [{"role": "system", "content": [{"type": "text", "text": SYSTEM}]},
                    {"role": "user", "content": [*({"type": "image", "image": p} for p in pics),
                                                 {"type": "text", "text": prompt}]}]
        inputs = self.proc.apply_chat_template(messages, add_generation_prompt=True, tokenize=True,
                                               return_dict=True, return_tensors="pt")
        out = self.model.generate(**inputs, max_new_tokens=160, do_sample=False)
        return self.proc.batch_decode(out[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True)[0]


def parse_reply(text):
    m = re.search(r"\{.*\}", text, re.S)
    try:
        d = json.loads(m.group(0)) if m else {}
        return str(d.get("say", "")).strip() or text.strip(), bool(d.get("step_done", False))
    except json.JSONDecodeError:
        return text.strip(), False


# ---------------------------------------------------------------- text to speech
def speak(text, lang, engine):
    if engine == "spd-say" and shutil.which("spd-say"):
        subprocess.run(["spd-say", "-w", "-l", lang or "en", text])   # -w: wait until spoken


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description="Voice task coach for the glasses stream")
    ap.add_argument("phone")
    ap.add_argument("--task", required=True, help="checklist file (see tasks/shelf.txt)")
    ap.add_argument("--lang", default=None, help="speech language, e.g. it / en (default: auto-detect)")
    ap.add_argument("--backend", choices=["ollama", "hf"], default="ollama")
    ap.add_argument("--model", default=None, help="ollama tag (default qwen2.5vl:3b) or HF repo "
                    "(default Qwen/Qwen2.5-VL-3B-Instruct)")
    ap.add_argument("--ollama", default="http://localhost:11434")
    ap.add_argument("--images", type=int, default=3, help="frames sent to Qwen per question")
    ap.add_argument("--image-width", type=int, default=448, help="frames are resized to this width for Qwen")
    ap.add_argument("--whisper", default="small", help="faster-whisper model size (tiny/base/small/medium)")
    ap.add_argument("--tts", choices=["spd-say", "none"], default="spd-say")
    ap.add_argument("--frames", type=int, default=8, help="V-JEPA clip length (even, 2..16)")
    ap.add_argument("--fps", type=float, default=3.0, help="frame sampling rate for the models")
    ap.add_argument("--no-quant", action="store_true", help="skip int8 quantization of V-JEPA")
    ap.add_argument("--no-mic", action="store_true", help="questions only from the terminal")
    args = ap.parse_args()

    task = Task(args.task)
    cam = FrameBuffer(args.phone, fps=args.fps, seconds=max(10, args.frames / args.fps + 2))
    actions = ActionLog(cam, n_frames=args.frames, quant=not args.no_quant)
    if args.backend == "ollama":
        qwen = OllamaQwen(args.model or "qwen2.5vl:3b", args.ollama, args.image_width)
    else:
        print("loading Qwen (transformers)…", flush=True)
        qwen = HFQwen(args.model or "Qwen/Qwen2.5-VL-3B-Instruct", args.image_width)
    mic = None if args.no_mic else Mic(args.whisper, args.lang)
    ui = {"status": "idle", "question": "", "answer": ""}
    busy = threading.Lock()

    def handle(question, lang):
        if not busy.acquire(blocking=False):
            print("(still answering the previous question)", flush=True); return
        try:
            ui.update(status="thinking", question=question, answer="")
            images = cam.recent(args.images, span=4.0)
            timeline = actions.summary()
            prompt = f"{task.prompt()}\n\nRecent motion (automatic, oldest first):\n{timeline}\n\n" \
                     f"User asks: \"{question}\""
            print(f"\n--- prompt ({len(images)} images) ---\n{prompt}", flush=True)
            actions.paused.set()                      # let Qwen have the CPU
            t0 = time.monotonic()
            try:
                say, step_done = parse_reply(qwen.ask(prompt, images))
            except Exception as e:                    # keep the coach alive if the backend hiccups
                say, step_done = f"Sorry, I couldn't think ({type(e).__name__}).", False
                print(f"Qwen error: {e}", flush=True)
            finally:
                actions.paused.clear()
            print(f"--- Qwen ({time.monotonic() - t0:.1f}s){' [step done]' if step_done else ''}: {say}", flush=True)
            if step_done and not task.done: task.move(+1)
            task.last_instruction = say
            ui.update(status="speaking", answer=say)
            speak(say, lang, args.tts)                # mic stays off while speaking
        finally:
            ui["status"] = "idle"; busy.release()

    def ask_async(question, lang):
        if question: threading.Thread(target=handle, args=(question, lang), daemon=True).start()

    def stdin_loop():
        for line in sys.stdin: ask_async(line.strip(), args.lang or "en")
    threading.Thread(target=stdin_loop, daemon=True).start()

    def transcribe():
        ui["status"] = "transcribing"
        text, lang = mic.stop()
        print(f"you ({lang}): {text or '(nothing heard)'}", flush=True)
        ui["status"] = "idle"
        ask_async(text, lang)

    print(f"goal: {task.goal} · {len(task.steps)} steps · SPACE talk, n/b step, Esc quit, or type a question", flush=True)
    win = "Task coach"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(win, 600, 800)
    while True:
        img = cam.latest()
        view = np.zeros((800, 600, 3), np.uint8) if img is None else \
            cv2.resize(img, (600, round(img.shape[0] * 600 / img.shape[1])))
        draw(view, task, actions, mic, ui)
        cv2.imshow(win, view)
        key = cv2.waitKey(15) & 0xFF
        if key == 27: break
        elif key == ord("n"): task.move(+1)
        elif key == ord("b"): task.move(-1)
        elif key == ord(" ") and mic:
            if mic.recording: threading.Thread(target=transcribe, daemon=True).start()
            elif ui["status"] == "idle": mic.start(); ui["status"] = "listening"


FONT = cv2.FONT_HERSHEY_SIMPLEX

def text(img, s, y, color=(255, 255, 255), scale=0.55, max_w=None):
    """Outlined text, word-wrapped to the image width. Returns the next y."""
    max_w = max_w or img.shape[1] - 16
    lines = [""]
    for word in s.split():
        cand = f"{lines[-1]} {word}" if lines[-1] else word
        if cv2.getTextSize(cand, FONT, scale, 1)[0][0] <= max_w or not lines[-1]: lines[-1] = cand
        else: lines.append(word)
    for line in lines:
        cv2.putText(img, line, (8, y), FONT, scale, (0, 0, 0), 4, cv2.LINE_AA)
        cv2.putText(img, line, (8, y), FONT, scale, color, 1, cv2.LINE_AA)
        y += int(26 * scale / 0.55)
    return y


def draw(view, task, actions, mic, ui):
    y = text(view, f"STEP {task.step()}", 28, (120, 255, 120), 0.6)
    if not actions.ready:
        y = text(view, "V-JEPA: loading…", y + 4, (255, 220, 120))
    elif actions.current:
        p, label = actions.current[0]
        y = text(view, f"now: {label} ({p:.0%}) · {actions.ms} ms", y + 4, (255, 220, 120))
    for s in actions.spans()[-3:]:
        y = text(view, f"  {s.label}", y, (200, 180, 120), 0.45)
    colors = {"idle": (200, 200, 200), "listening": (80, 80, 255), "transcribing": (80, 200, 255),
              "thinking": (80, 200, 255), "speaking": (255, 160, 80)}
    hint = " (SPACE to talk)" if mic and ui["status"] == "idle" else " (SPACE to stop)" if ui["status"] == "listening" else ""
    y = text(view, f"[{ui['status']}]{hint}", y + 8, colors.get(ui["status"], (255, 255, 255)), 0.6)
    if ui["question"]: y = text(view, f"Q: {ui['question']}", y + 4, (230, 230, 230), 0.5)
    if ui["answer"]: text(view, f"A: {ui['answer']}", y + 4, (120, 220, 255), 0.6)


if __name__ == "__main__":
    main()
