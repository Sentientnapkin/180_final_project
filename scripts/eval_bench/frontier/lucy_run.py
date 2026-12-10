#!/usr/bin/env python3
"""Track 1 arm T1_lucy11: Lucy-Edit 1.1 Dev (decart-ai/Lucy-Edit-1.1-Dev) via diffusers LucyEditPipeline.

Model-card recipe: FP32 VAE, BF16 transformer, 832x480, guidance 5.0, empty negative, 50 steps (pipeline default).
Input = the task's raw source window (49 / 81 frames, already 832x480). One persistent pipeline per process.

  HF_HOME=.../.cache/hf_new python lucy_run.py --gpu 0 --jobs beach:0,beach:1,cal:0
Run after `source scripts/env_gpu.sh G` (then override HF_HOME / HF_HUB_CACHE to .cache/hf_new). Existing out.mp4
are skipped.
"""
import argparse
import os
import sys
import time
import traceback
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from eval_bench.frontier.common import (LIMITATIONS, SIZE, edit_prompt, finish, fit_frames, load_source,  # noqa: E402
                                        model_frames, parse_jobs, resize_frames, run_dir, to_uint8)

MODEL = "decart-ai/Lucy-Edit-1.1-Dev"
ARM = "T1_lucy11"
STEPS, CFG = 50, 5.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpu", required=True)
    ap.add_argument("--jobs", required=True)
    ap.add_argument("--steps", type=int, default=STEPS)
    a = ap.parse_args()
    if os.environ.get("CUDA_VISIBLE_DEVICES") != str(a.gpu):
        raise SystemExit("CUDA_VISIBLE_DEVICES must equal --gpu")
    import diffusers
    import torch
    from diffusers import AutoencoderKLWan, LucyEditPipeline
    from PIL import Image
    t0 = time.monotonic()
    vae = AutoencoderKLWan.from_pretrained(MODEL, subfolder="vae", torch_dtype=torch.float32, local_files_only=True)
    pipe = LucyEditPipeline.from_pretrained(MODEL, vae=vae, torch_dtype=torch.bfloat16, local_files_only=True)
    pipe.to("cuda")
    pipe.set_progress_bar_config(disable=True)
    load = round(time.monotonic() - t0, 1)
    print({"ready": True, "load_sec": load}, flush=True)
    for task, seed in parse_jobs(a.jobs):
        d = run_dir(task, ARM, seed)
        if (d / "out.mp4").exists():
            continue
        try:
            t, src = load_source(task)
            n = model_frames(t["n"])
            prompt = edit_prompt(task)
            torch.cuda.reset_peak_memory_stats()
            tj = time.monotonic()
            res = pipe(prompt=prompt, negative_prompt="", video=[Image.fromarray(f) for f in src[:n]],
                       height=SIZE[1], width=SIZE[0], num_frames=n, num_inference_steps=a.steps,
                       guidance_scale=CFG, generator=torch.Generator("cuda").manual_seed(seed), output_type="np")
            torch.cuda.synchronize()
            sec = round(time.monotonic() - tj, 1)
            raw = to_uint8(res.frames[0])
            native = list(raw.shape[1:3])
            frames = fit_frames(resize_frames(raw, SIZE), t["n"])
            log = dict(task=task, arm=ARM, seed=seed, gpu=a.gpu, model=MODEL, diffusers=diffusers.__version__,
                       render_sec=sec, wall=sec, worker_load_sec=load, attempts=1,
                       peak_vram_gb=round(torch.cuda.max_memory_reserved() / 2 ** 30, 1), steps=a.steps, cfg=CFG,
                       scheduler=type(pipe.scheduler).__name__, prompt=prompt, negative="",
                       model_resolution_hw=[SIZE[1], SIZE[0]], native_output_hw=native, model_frames=n,
                       raw_frames=len(raw), task_frames=t["n"], output_hw=[SIZE[1], SIZE[0]],
                       conditioning="raw source window only (no locks / keys / masks / reference)",
                       limitation=LIMITATIONS[task])
            finish(d, frames, log)
        except Exception:
            traceback.print_exc()
            print({"job": [task, seed], "error": traceback.format_exc()[-600:]}, flush=True)


if __name__ == "__main__":
    main()
