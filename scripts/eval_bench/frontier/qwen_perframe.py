#!/usr/bin/env python3
"""Track 1 naive lower bound: per-frame Qwen-Image-Edit (arm T1_qwen_perframe).

Every source frame of the task window is edited INDEPENDENTLY (no temporal model, no masks, no composite) with an
edit instruction whose wording follows the task's requested schedule g(t) (0 = human, 1 = animal; beach ramps back
to the runner). Model: local Qwen-Image-Edit + lightx2v Lightning 8-step LoRA (fused, true_cfg 1), the same offline
load as scripts/football/fb_keyframes.py, but the plain (non-inpaint) QwenImageEditPipeline. One fixed seed per clip:
the generator is re-seeded with that seed for every frame (the most temporally consistent naive choice).

  qwen_perframe.py --gpu 2 --jobs beach:0,beach:1,cal:0     (run from scripts/ after `source env_gpu.sh 2`)
Output: frontier_baselines/<task>/T1_qwen_perframe_s<seed>/out.mp4 + log.json (+ prompts.json). Existing skipped.
"""
import argparse
import json
import os
import sys
import time
import traceback
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
SCRIPTS = HERE.parents[1]
FRONTIER = Path("/data/backups/rganapa/Sebastian/morph_runs/eval_framework/credibility_run/frontier_baselines")
ARM = "T1_qwen_perframe"
QWEN_HF_HOME = "/data/backups/rganapa/Sebastian/.cache/hf_new"
STEPS = 8
SIZE = (832, 480)

# ------------------------------------------------------------------------------------------- pure prompt ramp
SUBJECTS = {
    "beach": dict(human="the running person", scene="on the wet sandy beach",
                  animal="lion", animal_desc="photorealistic adult lion with a golden mane",
                  early="a hint of tawny fur on the arms and a slightly wider, lion-like nose",
                  mid="a lion head with a golden mane on a human body, tawny fur over the shoulders and arms, hands "
                      "thickening into paws",
                  late="a lion body with four legs and a golden mane, only a faint trace of human posture left"),
    "cal": dict(human="the Cal football player in the navy number 15 jersey and gold helmet",
                scene="on the college football field", animal="golden bear",
                animal_desc="photorealistic golden-brown grizzly bear",
                early="a little golden-brown fur on the arms and slightly bear-like hands",
                mid="a bear head and golden-brown fur over the shoulders and arms on a football player's body, "
                    "dropping lower",
                late="a golden-brown bear body galloping on four legs, only a faint trace of the uniform left"),
    "tex": dict(human="the Texas football player in the white number 16 jersey and white helmet",
                scene="on the indoor stadium football field", animal="longhorn",
                animal_desc="photorealistic Texas longhorn steer with a burnt-orange and white hide and very long "
                            "curved horns",
                early="small longhorn horns on the helmet and a little burnt-orange hide on the arms",
                mid="a longhorn head with long curved horns and burnt-orange hide over the shoulders and arms on a "
                    "football player's body, leaning forward",
                late="a longhorn steer body on four legs with long curved horns, only a faint trace of the uniform "
                     "left"),
}
LEVEL_EDGES = (0.1, 0.35, 0.65, 0.9)  # g < 0.1 -> level 0 ... g >= 0.9 -> level 4
KEEP = "Keep the background, camera framing, lighting, pose and running direction unchanged."


def level_of(g):
    """Requested morph amount g in [0,1] -> discrete wording level 0..4 (monotone in g)."""
    return int(np.searchsorted(LEVEL_EDGES, float(g), side="right"))


def level_prompt(task, level):
    s = SUBJECTS[task]
    h, a = s["human"], s["animal"]
    if level == 0:
        return f"Keep this photo as it is: {h} running {s['scene']}. Do not change the person. {KEEP}"
    if level == 1:
        return (f"Edit {h} so they are just beginning to turn into a {a}: {s['early']}, still clearly a person. "
                f"One single body. {KEEP}")
    if level == 2:
        return (f"Edit {h} into a half-human, half-{a} creature in the middle of transforming: {s['mid']}. "
                f"One single continuous body, nobody riding it. {KEEP}")
    if level == 3:
        return (f"Edit {h} into a creature that is almost completely a {a}: {s['late']}. One single body, no "
                f"person. {KEEP}")
    if level == 4:
        return f"Replace {h} with a {s['animal_desc']} running in the same place. One single animal, no person. {KEEP}"
    raise ValueError(level)


def schedule_g(task):
    from eval_bench.baselines.tasks import TASKS
    from eval_bench.timing import parse_schedule
    t = TASKS[task]
    return parse_schedule(t["schedule"], t["n"])[0]


def ramp_prompts(task, g):
    """Per-frame prompts for requested schedule g (array of per-frame morph amounts) -> (prompts, levels)."""
    levels = [level_of(x) for x in g]
    return [level_prompt(task, lv) for lv in levels], levels


# ------------------------------------------------------------------------------------------- GPU worker
def lightning_edit_pipeline():
    import math
    import torch
    from diffusers import FlowMatchEulerDiscreteScheduler, QwenImageEditPipeline
    sys.path.insert(0, str(SCRIPTS / "football"))
    from fb_keyframes import LIGHTNING
    snaps = Path(QWEN_HF_HOME) / "hub" / "models--Qwen--Qwen-Image-Edit" / "snapshots"
    path = sorted(snaps.iterdir(), key=lambda p: p.stat().st_mtime)[-1]
    pipe = QwenImageEditPipeline.from_pretrained(str(path), torch_dtype=torch.bfloat16, local_files_only=True)
    pipe.scheduler = FlowMatchEulerDiscreteScheduler.from_config({  # Lightning's shift-3 schedule (fb_keyframes)
        "base_image_seq_len": 256, "base_shift": math.log(3), "invert_sigmas": False, "max_image_seq_len": 8192,
        "max_shift": math.log(3), "num_train_timesteps": 1000, "shift": 1.0, "shift_terminal": None,
        "stochastic_sampling": False, "time_shift_type": "exponential", "use_beta_sigmas": False,
        "use_dynamic_shifting": True, "use_exponential_sigmas": False, "use_karras_sigmas": False})
    pipe.load_lora_weights(LIGHTNING)
    pipe.fuse_lora()
    pipe.unload_lora_weights()
    pipe.to("cuda")
    pipe.set_progress_bar_config(disable=True)
    return pipe, path.name + "+lightning8"


def edit(pipe, frame, prompt, seed):
    import torch
    from PIL import Image
    original = torch.Tensor.prod

    def shape_prod(tensor, *a, **k):  # Qwen grid metadata hits a broken CUDA JIT kernel on this host (bkq.run_edit)
        if tensor.is_cuda and tensor.dtype == torch.int64 and tensor.numel() <= 64:
            return original(tensor.cpu(), *a, **k).to(tensor.device)
        return original(tensor, *a, **k)
    torch.Tensor.prod = shape_prod
    try:
        img = pipe(image=Image.fromarray(frame), prompt=prompt, negative_prompt=" ", true_cfg_scale=1.0,
                   num_inference_steps=STEPS, generator=torch.Generator("cuda").manual_seed(seed)).images[0]
    finally:
        torch.Tensor.prod = original
    return np.asarray(img.convert("RGB").resize(SIZE, Image.Resampling.LANCZOS)), img.size


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpu", required=True)
    ap.add_argument("--jobs", required=True, help="task:seed,...")
    a = ap.parse_args()
    if os.environ.get("CUDA_VISIBLE_DEVICES") != str(a.gpu):
        raise SystemExit("source scripts/env_gpu.sh <gpu> first")
    sys.path.insert(0, str(SCRIPTS))
    import torch
    from eval_bench.baselines.tasks import TASKS
    from eval_bench.common import write_clip
    t0 = time.monotonic()
    pipe, snap = lightning_edit_pipeline()
    load = round(time.monotonic() - t0, 1)
    print(json.dumps({"ready": True, "load_sec": load, "model": snap}), flush=True)
    for job in a.jobs.split(","):
        task, seed = job.split(":")
        seed = int(seed)
        d = FRONTIER / task / f"{ARM}_s{seed}"
        if (d / "out.mp4").exists():
            continue
        try:
            t = TASKS[task]
            with np.load(t["task"]) as z:
                src = z["source"]
            g = schedule_g(task)
            assert len(src) == len(g) == t["n"]
            prompts, levels = ramp_prompts(task, g)
            torch.cuda.reset_peak_memory_stats()
            tj = time.monotonic()
            out, gen_size = [], None
            for f in range(len(src)):
                im, gen_size = edit(pipe, src[f], prompts[f], seed)
                out.append(im)
            torch.cuda.synchronize()
            sec = round(time.monotonic() - tj, 1)
            d.mkdir(parents=True, exist_ok=True)
            write_clip(d / "out.mp4", np.stack(out), fps=16)
            uniq = {str(lv): level_prompt(task, lv) for lv in sorted(set(levels))}
            log = dict(task=task, arm=ARM, seed=seed, gpu=a.gpu, model=snap, steps=STEPS, true_cfg_scale=1.0,
                       negative=" ", res=list(SIZE), gen_res=list(gen_size), frames=len(out),
                       schedule=t["schedule"], render_sec=sec, sec_per_frame=round(sec / len(out), 2),
                       worker_load_sec=load, peak_vram_gb=round(torch.cuda.max_memory_reserved() / 2 ** 30, 1),
                       seed_policy="generator re-seeded with the clip seed for every frame",
                       masks=None, composite=None, level_edges=list(LEVEL_EDGES), levels=levels, prompts=uniq)
            (d / "log.json").write_text(json.dumps(log, indent=1))
            print(json.dumps({k: log[k] for k in ("task", "seed", "render_sec", "sec_per_frame", "peak_vram_gb")}),
                  flush=True)
        except Exception:
            traceback.print_exc()
            print(json.dumps({"job": job, "error": traceback.format_exc()[-600:]}), flush=True)


if __name__ == "__main__":
    main()
