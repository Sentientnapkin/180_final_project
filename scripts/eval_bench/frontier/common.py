"""Shared helpers for the Track 1 frontier baselines (Lucy-Edit 1.1, Ditto) on the beach / cal / tex tasks.

Both editors are whole-clip, instruction-driven video-to-video editors: they see the task's raw 832x480 source window
(no locks, keyframes, masks or reference images) plus ONE edit instruction. A single instruction cannot express a
timed schedule, so "gradual transformation" is the honest ask. For the round-trip beach task
(runner -> lion -> runner) the instruction cannot ask for the return; that limitation is recorded, not worked around.

Pure helpers here (prompt text, frame-count / resize, Ditto LoRA key mapping) are unit-tested in
tests/test_frontier_runners.py.
"""
import json
import re
from pathlib import Path

import numpy as np

OUT = Path("/data/backups/rganapa/Sebastian/morph_runs/eval_framework/credibility_run/frontier_baselines")
SEEDS = (0, 1, 2, 3)
SIZE = (832, 480)  # (w, h): the task resolution; both models support it natively
FPS = 16

# One edit instruction per task, written to Lucy's guide (trigger word + 20-30 descriptive words). The same text is
# given to Ditto (instruction-based editor), so both arms get an identical ask.
EDIT_PROMPTS = {
    "beach": ("Transform the hooded runner gradually into a lion: first human, then tawny fur, golden mane and "
              "large paws emerge, ending as a lion running along the wet beach."),
    "cal": ("Transform the football player in the navy number 15 jersey gradually into a golden-brown bear: fur "
            "and snout emerge mid-run, ending as a bear galloping across the sunny green turf."),
    "tex": ("Replace the football player in the white number 16 jersey with a burnt-orange longhorn steer at "
            "first, which gradually transforms back into the same player running across the stadium field."),
}

LIMITATIONS = {
    "beach": ("round trip runner->lion->runner requested by the task; a single whole-clip edit instruction cannot "
              "request the return to the runner, so only the outbound gradual transformation is asked"),
    "cal": "single instruction cannot specify the task's h2a:14,52 timing; 'gradually ... ending as' is the ask",
    "tex": "single instruction cannot specify the task's a2h:18,60 timing; 'at first ... gradually transforms back'",
}

ARMS = {"T1_lucy11": "Lucy-Edit 1.1 Dev (5B, Wan2.2-TI2V base), diffusers LucyEditPipeline",
        "T1_ditto_local": "Ditto ditto_local LoRA on Wan2.1-VACE-14B (diffusers port of the DiffSynth recipe)",
        "T1_ditto_global": "Ditto ditto_global LoRA on Wan2.1-VACE-14B (diffusers port of the DiffSynth recipe)"}


def edit_prompt(task):
    return EDIT_PROMPTS[task]


def word_count(text):
    return len(re.findall(r"[A-Za-z0-9'-]+", text))


def model_frames(n):
    """Largest Wan-valid (4k+1) frame count <= n (49 and 81 are already valid)."""
    if n < 1:
        raise ValueError(n)
    return n - ((n - 1) % 4)


def fit_frames(frames, n):
    """Pad (repeat last) or trim model output to exactly n frames."""
    frames = np.asarray(frames)
    if len(frames) >= n:
        return frames[:n]
    return np.concatenate([frames, np.repeat(frames[-1:], n - len(frames), 0)], 0)


def resize_frames(frames, size=SIZE):
    """Resize uint8 RGB frames [T,H,W,3] to size=(w, h); no-op if already there."""
    import cv2
    frames = np.asarray(frames)
    if frames.shape[2] == size[0] and frames.shape[1] == size[1]:
        return frames
    interp = cv2.INTER_AREA if frames.shape[2] > size[0] else cv2.INTER_CUBIC
    return np.stack([cv2.resize(f, size, interpolation=interp) for f in frames])


def to_uint8(frames):
    return np.rint(np.clip(np.asarray(frames, np.float32), 0, 1) * 255).astype(np.uint8)


# DiffSynth VACE-block LoRA key -> diffusers WanVACETransformer3DModel module path
_DS2DIFF = {"self_attn.q": "attn1.to_q", "self_attn.k": "attn1.to_k", "self_attn.v": "attn1.to_v",
            "self_attn.o": "attn1.to_out.0", "cross_attn.q": "attn2.to_q", "cross_attn.k": "attn2.to_k",
            "cross_attn.v": "attn2.to_v", "cross_attn.o": "attn2.to_out.0", "ffn.0": "ffn.net.0.proj",
            "ffn.2": "ffn.net.2"}


def ditto_key_map(key):
    """'vace_blocks.3.self_attn.q.lora_A.default.weight' -> ('vace_blocks.3.attn1.to_q', 'A')."""
    m = re.fullmatch(r"(vace_blocks\.\d+)\.(.+)\.lora_([AB])\.default\.weight", key)
    if not m or m.group(2) not in _DS2DIFF:
        raise KeyError(key)
    return f"{m.group(1)}.{_DS2DIFF[m.group(2)]}", m.group(3)


def ditto_pairs(keys):
    """Group LoRA keys into {diffusers_module: (A_key, B_key)}; every module needs both halves."""
    out = {}
    for k in keys:
        mod, ab = ditto_key_map(k)
        out.setdefault(mod, {})[ab] = k
    bad = [m for m, v in out.items() if set(v) != {"A", "B"}]
    if bad:
        raise ValueError(f"unpaired LoRA halves: {bad[:3]}")
    return {m: (v["A"], v["B"]) for m, v in out.items()}


def run_dir(task, arm, seed):
    return OUT / task / f"{arm}_s{seed}"


def load_source(task):
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from eval_bench.baselines.tasks import TASKS
    t = TASKS[task]
    with np.load(t["task"]) as z:
        src = z["source"]
    assert len(src) == t["n"] and src.shape[1:3] == (SIZE[1], SIZE[0]), src.shape
    return t, src


def write_mp4(path, frames, fps=FPS):
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from eval_bench.common import write_clip
    write_clip(Path(path), np.asarray(frames, np.uint8), fps=fps)


def finish(d, frames, log):
    d.mkdir(parents=True, exist_ok=True)
    write_mp4(d / "out.mp4", frames)
    (d / "log.json").write_text(json.dumps(log, indent=1, default=str))
    print(json.dumps({k: log.get(k) for k in ("task", "arm", "seed", "render_sec", "peak_vram_gb")}), flush=True)


def parse_jobs(spec):
    out = []
    for j in spec.split(","):
        t, s = j.split(":")
        out.append((t, int(s)))
    return out
