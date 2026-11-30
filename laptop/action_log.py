# laptop/action_log.py   —   V-JEPA 2 predictions turned into a timeline of actions
#
# Single V-JEPA predictions are noisy, so a label only enters the timeline once it wins `stable`
# predictions in a row; repeats of the same label are merged into one time span. When the user asks
# for help, summary() goes to Qwen so it knows what happened BEFORE the frames it gets to see.
#
#   ActionTimeline   just the timeline: feed it predictions from any V-JEPA (guide.py feeds LiveJepa's)
#   ActionLog        loads its own V-JEPA 2 and feeds a timeline (used by coach.py)
import collections, threading, time, warnings
from dataclasses import dataclass

REPO = "facebook/vjepa2-vitl-fpc16-256-ssv2"


@dataclass
class Span:
    label: str
    start: float          # time.monotonic()
    end: float
    conf_sum: float
    n: int

    @property
    def conf(self): return self.conf_sum / self.n


class ActionTimeline:
    def __init__(self, stable=2, min_conf=0.25, merge_gap=6.0, history=120.0):
        self.stable, self.min_conf, self.merge_gap, self.history = stable, min_conf, merge_gap, history
        self._window = collections.deque(maxlen=stable)   # (time, label, p) of the last predictions
        self._spans = []
        self._lock = threading.Lock()

    def add(self, label, p, now=None):
        now = time.monotonic() if now is None else now
        self._window.append((now, label, p))
        w = self._window
        if len(w) < self.stable or len({l for _, l, _ in w}) > 1: return
        conf = sum(q for _, _, q in w) / len(w)
        if conf < self.min_conf: return
        with self._lock:
            last = self._spans[-1] if self._spans else None
            if last and last.label == label and now - last.end <= self.merge_gap:
                last.end = now; last.conf_sum += p; last.n += 1
            else:
                self._spans.append(Span(label, w[0][0], now, conf, 1))
            self._spans = [s for s in self._spans if now - s.end <= self.history]

    def on_jepa_result(self, result):
        """Callback for guide.LiveJepa: result["now"] is [(label, p), …], best first."""
        if result.get("now"):
            self.add(*result["now"][0])

    def spans(self):
        with self._lock:
            return list(self._spans)

    def summary(self, max_items=8):
        """Timeline as text for the prompt, e.g. '-45s → -20s  Twisting something (71%)'."""
        now = time.monotonic()
        spans = [s for s in self.spans() if now - s.end <= self.history][-max_items:]
        if not spans:
            return "(no clear action detected recently)"
        lines = []
        for s in spans:
            end = "now" if now - s.end < 3 else f"-{now - s.end:.0f}s"
            lines.append(f"-{now - s.start:.0f}s → {end}  {s.label} ({s.conf:.0%})")
        return "\n".join(lines)


class ActionLog(ActionTimeline):
    """Runs its own V-JEPA 2 on the last `n_frames` of a stream.FrameBuffer, every ~1-2 s."""
    def __init__(self, frames, n_frames=8, quant=True, stable=2, min_conf=0.25,
                 merge_gap=6.0, history=120.0):
        assert n_frames % 2 == 0 and 2 <= n_frames <= 16, "n_frames must be even, 2..16"
        super().__init__(stable, min_conf, merge_gap, history)
        self.frames, self.n_frames, self.quant = frames, n_frames, quant
        self.current = []                          # raw top-3 of the last prediction: [(p, label)]
        self.ms = 0
        self.ready = False
        self.paused = threading.Event()            # set while Qwen runs, to give it the CPU
        threading.Thread(target=self._run, daemon=True).start()

    def _run(self):
        import numpy as np, torch
        from transformers import AutoVideoProcessor, AutoModelForVideoClassification
        processor = AutoVideoProcessor.from_pretrained(REPO, token=False)
        model = AutoModelForVideoClassification.from_pretrained(REPO, token=False).eval()
        if self.quant:                             # ~1.8x faster on CPU
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                model = torch.ao.quantization.quantize_dynamic(model, {torch.nn.Linear}, dtype=torch.qint8)
        self.ready = True
        while True:
            snap = None if self.paused.is_set() else self.frames.clip(self.n_frames)
            if snap is None:
                time.sleep(0.1); continue
            video = torch.from_numpy(np.stack(snap)).permute(0, 3, 1, 2)   # T,C,H,W
            t0 = time.monotonic()
            with torch.inference_mode():
                x = processor(video, return_tensors="pt")["pixel_values_videos"]
                p = model(pixel_values_videos=x).logits.softmax(-1)[0].topk(3)
            self.ms = int((time.monotonic() - t0) * 1000)
            self.current = [(float(v), model.config.id2label[int(i)]) for v, i in zip(p.values, p.indices)]
            self.add(*self.current[0][::-1])
