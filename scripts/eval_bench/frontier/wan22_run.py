#!/usr/bin/env python3
"""Track 1: Wan2.2-VACE-Fun-A14B (local cache linoyts/Wan2.2-VACE-Fun-14B-diffusers), arms
  T1_wan22_vace       = step-2 B2 conditioning (source endpoint temporal locks + animal ref + J3 prompt), base Wan2.2
  T1_wan22_vace_keys  = step-2 B3 conditioning (B2 + our keyframes as whole-frame locks)
The guide video, mask, reference image, prompt, negative, steps (40), cfg (5.5 for both experts), conditioning scale
(1.0), seeds and 832x480 size are produced by the SAME helpers as step 2 (baselines/render.py vanilla_conditions /
animal_reference), so the only change vs B2/B3 is the Wan2.1-VACE-14B -> Wan2.2-VACE-Fun-A14B base (two MoE experts,
boundary_ratio 0.875, UniPC flow_shift 3.0 as both snapshots ship). Model CPU offload (both experts do not fit with
activations on one 80 GB card); VAE in fp32 as step 2's engine.

  wan22_run.py --gpu 2 --jobs beach:T1_wan22_vace:0,cal:T1_wan22_vace_keys:1   (from scripts/, after env_gpu.sh)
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
HF_NEW = "/data/backups/rganapa/Sebastian/.cache/hf_new"
MODEL = "linoyts/Wan2.2-VACE-Fun-14B-diffusers"
STEP2_ARM = {"T1_wan22_vace": "B2", "T1_wan22_vace_keys": "B3"}
SIZE = (832, 480)


def snapshot():
    snaps = Path(HF_NEW) / "hub" / ("models--" + MODEL.replace("/", "--")) / "snapshots"
    return sorted(snaps.iterdir())[-1]


def load_pipe():
    import torch
    from diffusers import AutoencoderKLWan, WanVACEPipeline
    path = snapshot()
    vae = AutoencoderKLWan.from_pretrained(str(path), subfolder="vae", torch_dtype=torch.float32, local_files_only=True)
    pipe = WanVACEPipeline.from_pretrained(str(path), vae=vae, torch_dtype=torch.bfloat16, local_files_only=True)
    pipe.enable_model_cpu_offload()
    pipe.set_progress_bar_config(disable=True)
    return pipe, path.name


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpu", required=True)
    ap.add_argument("--jobs", required=True, help="task:arm:seed,...")
    ap.add_argument("--steps", type=int, default=None, help="override (smoke tests only)")
    a = ap.parse_args()
    if os.environ.get("CUDA_VISIBLE_DEVICES") != str(a.gpu):
        raise SystemExit("source scripts/env_gpu.sh <gpu> first")
    sys.path.insert(0, str(SCRIPTS))
    import torch
    from PIL import Image
    from eval_bench.baselines.render import CFG, STEPS, VANILLA_SCALE, animal_reference, vanilla_conditions
    from eval_bench.baselines.tasks import TASKS
    from eval_bench.common import write_clip
    steps = a.steps or STEPS
    t0 = time.monotonic()
    pipe, snap = load_pipe()
    load = round(time.monotonic() - t0, 1)
    print(json.dumps({"ready": True, "load_sec": load, "snapshot": snap}), flush=True)
    for job in a.jobs.split(","):
        task, arm, seed = job.split(":")
        seed = int(seed)
        d = FRONTIER / task / f"{arm}_s{seed}"
        if (d / "out.mp4").exists():
            continue
        try:
            t = TASKS[task]
            video, mask = vanilla_conditions(t, STEP2_ARM[arm], SIZE)
            ref = Image.fromarray(animal_reference(t, SIZE))
            d.mkdir(parents=True, exist_ok=True)
            ref.save(d / "reference.png")
            torch.cuda.reset_peak_memory_stats()
            tj = time.monotonic()
            res = pipe(prompt=t["prompt"](), negative_prompt=t["negative"](),
                       video=[Image.fromarray(f) for f in video], mask=[Image.fromarray(m) for m in mask],
                       reference_images=[ref], conditioning_scale=VANILLA_SCALE, height=SIZE[1], width=SIZE[0],
                       num_frames=len(video), num_inference_steps=steps, guidance_scale=CFG, guidance_scale_2=CFG,
                       generator=torch.Generator().manual_seed(seed), output_type="np")
            torch.cuda.synchronize()
            sec = round(time.monotonic() - tj, 1)
            frames = np.rint(np.clip(np.asarray(res.frames[0]), 0, 1) * 255).astype(np.uint8)
            if len(frames) != len(video):  # reference latent frame (if returned) is dropped, as step 2
                frames = frames[-len(video):]
            write_clip(d / "out.mp4", frames, fps=16)
            log = dict(task=task, arm=arm, step2_equivalent=STEP2_ARM[arm], seed=seed, gpu=a.gpu,
                       model=f"{MODEL}@{snap}", res=list(SIZE), frames=len(frames), render_sec=sec, wall=sec,
                       worker_load_sec=load, attempts=1, offload="model_cpu_offload (included in render_sec)",
                       peak_vram_gb=round(torch.cuda.max_memory_reserved() / 2 ** 30, 1), steps=steps, cfg=CFG,
                       guidance_scale_2=CFG, conditioning_scale=VANILLA_SCALE,
                       boundary_ratio=pipe.config.get("boundary_ratio"),
                       flow_shift=pipe.scheduler.config.get("flow_shift"),
                       locked_frames=[int(f) for f in np.where((mask == 0).all((1, 2)))[0]],
                       key_frames=sorted(t["keys"]) if STEP2_ARM[arm] == "B3" else [], prompt=t["prompt"](),
                       negative=t["negative"]())
            (d / "log.json").write_text(json.dumps(log, indent=1, default=str))
            print(json.dumps({k: log[k] for k in ("task", "arm", "seed", "render_sec", "peak_vram_gb")}), flush=True)
        except Exception:
            traceback.print_exc()
            print(json.dumps({"job": job, "error": traceback.format_exc()[-600:]}), flush=True)


if __name__ == "__main__":
    main()
