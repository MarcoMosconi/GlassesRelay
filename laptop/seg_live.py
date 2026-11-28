#!/usr/bin/env python3
# laptop/seg_live.py  —  pip install -U "transformers>=4.53" peft torch opencv-python numpy
# Live OBJECT SEGMENTATION on the Ray-Ban Meta feed with YOUR fine-tuned V-JEPA 2
# (LoRA adapter + segmentation heads from the Kaggle checkpoint), optionally with an LLM description.
#
# Put this file next to record.py (it reuses its MJPEG parser). Usage:
#   python3 seg_live.py <phone-ip> --ckpt path/to/checkpoint                # LoRA model
#   python3 seg_live.py <phone-ip> --ckpt path/to/checkpoint --mode both    # frozen | LoRA side by side
#   python3 seg_live.py <phone-ip> --ckpt path/to/checkpoint --caption      # + one-sentence description
#   add  --save run1  to keep every annotated result as a JPEG (for GIFs / slides).   Esc quits.
#
# --ckpt is the folder that contains head_lora.pt, head_frozen.pt, summary.json (and lora_adapter/,
# or lora_adapter/ next to it). Speed: a GPU does a clip in well under a second; on a laptop CPU expect
# several seconds per update. Faster: --frames 4, --short 192 (lower quality), --mode lora (not both).
import argparse, collections, contextlib, json, os, textwrap, threading, time, warnings
import cv2, numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from record import frames          # MJPEG parser from record.py

REPO = "facebook/vjepa2-vitl-fpc64-256"    # the base model the LoRA adapter was trained on
P, TUB = 16, 2                             # patch size, frames per tubelet
MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)

ap = argparse.ArgumentParser()
ap.add_argument("phone")
ap.add_argument("--ckpt", required=True, help="checkpoint folder from the Kaggle results zip")
ap.add_argument("--mode", choices=["lora", "frozen", "both"], default="lora")
ap.add_argument("--frames", type=int, default=8, help="frames per clip (even, 2..16); training used 16")
ap.add_argument("--fps", type=float, default=12.0, help="frame sampling rate (training clips ~12-24 fps)")
ap.add_argument("--short", type=int, default=256, help="short image side fed to the model (training: 256)")
ap.add_argument("--caption", action="store_true", help="also describe the clip with the LLM (forces 16 frames)")
ap.add_argument("--no-quant", action="store_true", help="CPU only: skip int8 quantization")
ap.add_argument("--save", help="folder to save every annotated result as a JPEG")
args = ap.parse_args()
if args.caption: args.frames = 16          # the captioner's position embeddings expect 8 tubelet steps
assert args.frames % TUB == 0 and 2 <= args.frames <= 16, "--frames must be even, 2..16"
if args.save: os.makedirs(args.save, exist_ok=True)
DEV = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")

def find_ckpt(path):
    for d in (path, os.path.join(path, "checkpoint")):
        if os.path.exists(os.path.join(d, "head_lora.pt")): return d
    raise SystemExit(f"no head_lora.pt in {path} or {path}/checkpoint")
CK = find_ckpt(args.ckpt)
ADAPTER = next((d for d in (os.path.join(CK, "lora_adapter"), os.path.join(os.path.dirname(CK), "lora_adapter"))
                if os.path.isdir(d)), None)
if args.mode != "frozen" and ADAPTER is None: raise SystemExit("lora_adapter/ folder not found next to the heads")
SUMMARY = json.load(open(os.path.join(CK, "summary.json"))) if os.path.exists(os.path.join(CK, "summary.json")) else {}

class SegHead(nn.Module):                   # identical to the notebook (LayerNorm + Linear per token)
    def __init__(self, D):
        super().__init__(); self.norm = nn.LayerNorm(D); self.lin = nn.Linear(D, 1)
    def forward(self, tok): return self.lin(self.norm(tok.float())).squeeze(-1)

class VideoProjector(nn.Module):            # identical to the notebook (captioner)
    def __init__(self, D, H, n_tok):
        super().__init__()
        self.norm = nn.LayerNorm(D); self.pos = nn.Parameter(torch.zeros(1, n_tok, D))
        self.mlp = nn.Sequential(nn.Linear(D, H), nn.GELU(), nn.Linear(H, H))
    def forward(self, z): return self.mlp(self.norm(z.float()) + self.pos)

url = f"http://{args.phone}:8080/stream"
clip = collections.deque(maxlen=args.frames)   # (capture_time, rgb, bgr) of the newest sampled frames
latest = {"img": None}
out = {"view": None, "status": "loading models..."}
lock = threading.Lock()

def reader():
    last_sample = 0.0
    while True:
        try:
            for _, jpeg in frames(url):
                img = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
                if img is None: continue
                latest["img"] = img
                now = time.monotonic()
                if now - last_sample >= 1.0 / args.fps:
                    last_sample = now
                    with lock: clip.append((now, cv2.cvtColor(img, cv2.COLOR_BGR2RGB), img))
        except OSError:
            time.sleep(2)

def text(img, s, y, color=(255, 255, 255), scale=0.7):
    cv2.putText(img, s, (12, y), cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), 5, cv2.LINE_AA)
    cv2.putText(img, s, (12, y), cv2.FONT_HERSHEY_SIMPLEX, scale, color, 2, cv2.LINE_AA)

def model_size(h, w):                      # short side -> args.short, keep aspect, multiples of 16
    s = args.short / min(h, w)
    return max(P, int(round(h * s / P)) * P), max(P, int(round(w * s / P)) * P)

def to_input(rgbs, H, W):                  # same normalisation as the notebook's to_input
    x = np.stack([cv2.resize(f, (W, H), interpolation=cv2.INTER_AREA) for f in rgbs]).astype(np.float32) / 255
    return torch.from_numpy((x - MEAN) / STD).permute(0, 3, 1, 2)[None].to(DEV)   # (1, T, 3, H, W)

def overlay(bgr, mask, prob_max, label):
    v = bgr.copy(); tint = np.zeros_like(v); tint[mask] = (0, 140, 255)          # orange (BGR)
    v = cv2.addWeighted(v, 1.0, tint, 0.45, 0)
    cnts, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(v, cnts, -1, (0, 200, 255), 2)
    text(v, f"{label}  ({mask.mean():.0%} object, max p {prob_max:.2f})", 32)
    return v

def worker():
    from transformers import AutoModel
    try:                                    # same fix as on Kaggle for old torchao installs
        import peft.tuners.lora.torchao as _pt; _pt.is_torchao_available = lambda: False
    except Exception: pass
    from peft import PeftModel
    names = ["frozen", "lora"] if args.mode == "both" else [args.mode]
    encs, heads = {}, {}
    for n in names:
        enc = AutoModel.from_pretrained(REPO, token=False)
        if n == "lora": enc = PeftModel.from_pretrained(enc, ADAPTER).merge_and_unload()   # W + B·A baked in
        enc.eval()
        if DEV == "cpu" and not args.no_quant:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                enc = torch.ao.quantization.quantize_dynamic(enc, {nn.Linear}, dtype=torch.qint8)
        encs[n] = enc.to(DEV)
        D = encs[n].config.hidden_size
        heads[n] = SegHead(D); heads[n].load_state_dict(torch.load(os.path.join(CK, f"head_{n}.pt"), map_location="cpu"))
        heads[n] = heads[n].to(DEV).eval()

    if args.caption:
        from transformers import AutoTokenizer, AutoModelForCausalLM
        llm_repo = SUMMARY.get("llm", "Qwen/Qwen2.5-0.5B-Instruct")
        prompt = SUMMARY.get("prompt", "Describe what happens in the video in one sentence:")
        pool = tuple(SUMMARY.get("pool_grid", (4, 7)))
        tokz = AutoTokenizer.from_pretrained(llm_repo, token=False)
        llm = AutoModelForCausalLM.from_pretrained(llm_repo, token=False).to(DEV).eval()
        emb_layer = llm.get_input_embeddings()
        proj = VideoProjector(D, llm.config.hidden_size, (16 // TUB) * pool[0] * pool[1])
        proj.load_state_dict(torch.load(os.path.join(CK, "video_projector.pt"), map_location="cpu"))
        proj = proj.to(DEV).eval()
        prompt_ids = torch.tensor(tokz(prompt, add_special_tokens=False).input_ids, device=DEV)
        cap_src = "frozen" if "frozen" in encs else "lora"   # captioner was trained on frozen latents

        def describe(tok, steps, gh, gw):
            g = tok.reshape(steps, gh, gw, -1).permute(0, 3, 1, 2)
            g = F.adaptive_avg_pool2d(g, pool).permute(0, 2, 3, 1).reshape(1, -1, tok.shape[-1])
            vis = proj(g); e = torch.cat([vis, emb_layer(prompt_ids)[None].to(vis.dtype)], 1)
            g_ids = llm.generate(inputs_embeds=e, attention_mask=torch.ones(e.shape[:2], dtype=torch.long, device=DEV),
                                 max_new_tokens=24, do_sample=False, no_repeat_ngram_size=3,
                                 eos_token_id=tokz.eos_token_id,
                                 pad_token_id=tokz.pad_token_id or tokz.eos_token_id)
            return tokz.decode(g_ids[0], skip_special_tokens=True).strip()

    amp = (lambda: torch.autocast("cuda", dtype=torch.float16)) if DEV == "cuda" else contextlib.nullcontext
    out["status"] = f"ready on {DEV}: {args.mode}, {args.frames} frames @ {args.fps:g} fps"
    print(out["status"], flush=True)
    last_done, n_saved = None, 0
    while True:
        with lock: snap = list(clip)
        if len(snap) < args.frames or snap[-1][0] == last_done:
            time.sleep(0.02); continue
        last_done = snap[-1][0]
        bgr = snap[-1][2]; oh, ow = bgr.shape[:2]
        H, W = model_size(oh, ow); gh, gw, steps = H // P, W // P, args.frames // TUB
        x = to_input([f for _, f, _ in snap], H, W)
        t0 = time.monotonic(); panels, toks = [], {}
        with torch.inference_mode(), amp():
            for n in encs:
                tok = encs[n](pixel_values_videos=x, skip_predictor=True).last_hidden_state[0].float()
                toks[n] = tok
                logit = heads[n](tok).reshape(steps, 1, gh, gw)[-1:]          # newest tubelet = newest frames
                prob = torch.sigmoid(F.interpolate(logit.float(), size=(oh, ow), mode="bilinear",
                                                   align_corners=False))[0, 0].cpu().numpy()
                panels.append(overlay(bgr, prob > 0.5, prob.max(), "LoRA" if n == "lora" else "frozen"))
            caption = describe(toks[cap_src], steps, gh, gw) if args.caption else None
        ms = int((time.monotonic() - t0) * 1000)
        view = np.concatenate(panels, 1)
        lag = time.monotonic() - last_done
        text(view, f"inference {ms} ms | shown {lag:.1f}s after capture", view.shape[0] - 16, scale=0.6)
        if caption:
            y = 70
            for line in textwrap.wrap(f"{cap_src} latents: {caption}", 42):
                text(view, line, y, (120, 255, 120)); y += 30
        out["view"] = view
        print(f"[{ms} ms] object {(prob > 0.5).mean():.0%} of frame" + (f" | {caption}" if caption else ""),
              flush=True)
        if args.save:
            cv2.imwrite(os.path.join(args.save, f"result_{n_saved:05d}.jpg"), view); n_saved += 1

threading.Thread(target=reader, daemon=True).start()
threading.Thread(target=worker, daemon=True).start()

cv2.namedWindow("V-JEPA 2 segmentation", cv2.WINDOW_NORMAL)
cv2.resizeWindow("V-JEPA 2 segmentation", 600 * (2 if args.mode == "both" else 1), 800)
while True:
    view = out["view"]
    if view is None:
        img = latest["img"]
        if img is None:
            time.sleep(0.01); continue
        view = img.copy(); text(view, out["status"], 40)
        if len(clip) < args.frames: text(view, f"filling clip {len(clip)}/{args.frames}", 75)
    cv2.imshow("V-JEPA 2 segmentation", view)
    if cv2.waitKey(15) == 27: break        # Esc
