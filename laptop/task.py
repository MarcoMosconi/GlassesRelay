# laptop/task.py   —   step-by-step checklist shared by guide.py (--task) and coach.py
#
# Checklist file: '# Goal: …' on the first line, then one step per line (see tasks/shelf.txt).
import json, re


class Task:
    def __init__(self, path):
        lines = [l.strip() for l in open(path, encoding="utf-8") if l.strip()]
        if not lines:
            raise ValueError(f"{path}: empty checklist")
        self.goal = lines[0].lstrip("#").strip().removeprefix("Goal:").strip() \
            if lines[0].startswith("#") else "(unspecified)"
        self.steps = [l for l in lines if not l.startswith("#")]
        if not self.steps:
            raise ValueError(f"{path}: no steps")
        self.idx = 0
        self.last_instruction = ""

    def move(self, d): self.idx = min(max(self.idx + d, 0), len(self.steps))

    @property
    def done(self): return self.idx >= len(self.steps)

    def step(self): return "(all steps done)" if self.done else f"{self.idx + 1}/{len(self.steps)}: {self.steps[self.idx]}"

    def next_step(self):
        return None if self.idx + 1 >= len(self.steps) else self.steps[self.idx + 1]

    def prompt(self):
        marks = "\n".join(f"  [{'x' if i < self.idx else '>' if i == self.idx else ' '}] {i + 1}. {s}"
                          for i, s in enumerate(self.steps))
        return f"Goal: {self.goal}\nChecklist:\n{marks}\nCurrent step: {self.step()}\n" \
               f"Your last instruction: {self.last_instruction or '(none yet)'}"


def parse_reply(text):
    """Qwen's task reply {"say": ..., "step_done": bool} -> (say, step_done). Plain text is kept as is."""
    m = re.search(r"\{.*\}", text, re.S)
    try:
        d = json.loads(m.group(0)) if m else {}
    except json.JSONDecodeError:
        return text.strip(), False
    say = str(d.get("say", "")).strip()
    done = d.get("step_done", False)
    done = done if isinstance(done, bool) else str(done).strip().lower() in ("true", "yes", "1")
    return say or text.strip(), done
