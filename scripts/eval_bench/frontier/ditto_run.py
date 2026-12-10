#!/usr/bin/env python3
"""Track 1 arms T1_ditto_local / T1_ditto_global: Ditto (QingyanBai/Ditto_models) on our cached Wan2.1-VACE-14B.

The official recipe (EzioBy/Ditto inference/infer_ditto.py, DiffSynth-Studio) loads the original-format
Wan2.1-VACE-14B, merges the LoRA into the VACE blocks only (`pipe.load_lora(pipe.vace, path, alpha=1.0)`,
i.e. W += alpha * B @ A), and calls the pipeline with `vace_video=<source>`, no mask (all reactive), no reference
image, its fixed Chinese negative prompt and DiffSynth defaults (50 steps, cfg 5.0, flow-match sigma_shift 5.0).
We have only the diffusers-format VACE cached, so this is a port: the same 160 LoRA tensors are merged into
diffusers' vace_blocks (key map in common.ditto_key_map), the scheduler is FlowMatchEulerDiscreteScheduler(shift=5)
and the call is WanVACEPipeline(video=source, mask=None, reference_images=None, conditioning_scale=1.0).

  python ditto_run.py --gpu 1 --lora local --jobs beach:0,cal:0
Run after `source scripts/env_gpu.sh G`. Existing out.mp4 are skipped.
"""
import argparse
import os
import sys
import time
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from eval_bench.frontier.common import (LIMITATIONS, SIZE, ditto_pairs, edit_prompt, finish, fit_frames,  # noqa: E402
                                        load_source, model_frames, parse_jobs, resize_frames, run_dir, to_uint8)

VACE = "Wan-AI/Wan2.1-VACE-14B-diffusers"
VACE_REV = "db79b90c60bbb45ceec9e41b9d5a4df934538ac4"
LORA_DIR = Path("/data/backups/rganapa/Sebastian/.cache/hf_new/hub/models--QingyanBai--Ditto_models/snapshots/"
                "b0337f21b1660758e843206d7c94574edc75afc2/models")
STEPS, CFG, SHIFT, ALPHA = 50, 5.0, 5.0, 1.0
# infer_ditto.py's fixed negative prompt (verbatim)
NEG = ("色调艳丽，过曝，静态，细节模糊不清，字幕，风格，作品，画作，画面，静止，整体发灰，最差质量，低质量，JPEG压缩残留，丑陋的，"
       "残缺的，多余的手指，画得不好的手部，画得不好的脸部，畸形的，毁容的，形态畸形的肢体，手指融合，静止不动的画面，杂乱的背景，"
       "三条腿，背景人很多，倒着走")


def merge_lora(transformer, path, alpha=ALPHA):
    import torch
    from safetensors.torch import load_file
    sd = load_file(str(path))
    mods = dict(transformer.named_modules())
    pairs = ditto_pairs(sd.keys())
    with torch.no_grad():
        for name, (ka, kb) in pairs.items():
            lin = mods[name]
            w = lin.weight
            a, b = sd[ka].to(w.device, torch.float32), sd[kb].to(w.device, torch.float32)
            delta = alpha * (b @ a)
            if delta.shape != w.shape:
                raise ValueError(f"{name}: {tuple(delta.shape)} vs {tuple(w.shape)}")
            w.copy_((w.float() + delta).to(w.dtype))
    return len(pairs)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpu", required=True)
    ap.add_argument("--jobs", required=True)
    ap.add_argument("--lora", choices=("local", "global"), default="local")
    ap.add_argument("--steps", type=int, default=STEPS)
    a = ap.parse_args()
    if os.environ.get("CUDA_VISIBLE_DEVICES") != str(a.gpu):
        raise SystemExit("CUDA_VISIBLE_DEVICES must equal --gpu")
    import torch
    from diffusers import AutoencoderKLWan, FlowMatchEulerDiscreteScheduler, WanVACEPipeline
    from PIL import Image
    arm = f"T1_ditto_{a.lora}"
    lora = LORA_DIR / f"ditto_{a.lora}.safetensors"
    t0 = time.monotonic()
    vae = AutoencoderKLWan.from_pretrained(VACE, revision=VACE_REV, subfolder="vae", torch_dtype=torch.float32,
                                           local_files_only=True)
    pipe = WanVACEPipeline.from_pretrained(VACE, revision=VACE_REV, vae=vae, torch_dtype=torch.bfloat16,
                                           local_files_only=True)
    pipe.scheduler = FlowMatchEulerDiscreteScheduler(num_train_timesteps=1000, shift=SHIFT)
    pipe.to("cuda")
    n_mod = merge_lora(pipe.transformer, lora)
    pipe.set_progress_bar_config(disable=True)
    load = round(time.monotonic() - t0, 1)
    print({"ready": True, "load_sec": load, "lora_modules_merged": n_mod}, flush=True)
    for task, seed in parse_jobs(a.jobs):
        d = run_dir(task, arm, seed)
        if (d / "out.mp4").exists():
            continue
        try:
            t, src = load_source(task)
            n = model_frames(t["n"])
            prompt = edit_prompt(task)
            torch.cuda.reset_peak_memory_stats()
            tj = time.monotonic()
            res = pipe(prompt=prompt, negative_prompt=NEG, video=[Image.fromarray(f) for f in src[:n]], mask=None,
                       reference_images=None, conditioning_scale=1.0, height=SIZE[1], width=SIZE[0], num_frames=n,
                       num_inference_steps=a.steps, guidance_scale=CFG,
                       generator=torch.Generator().manual_seed(seed), output_type="np")
            torch.cuda.synchronize()
            sec = round(time.monotonic() - tj, 1)
            raw = to_uint8(res.frames[0])
            native = list(raw.shape[1:3])
            frames = fit_frames(resize_frames(raw[-n:], SIZE), t["n"])
            log = dict(task=task, arm=arm, seed=seed, gpu=a.gpu, model=f"{VACE}@{VACE_REV[:8]} + {lora.name}",
                       lora_alpha=ALPHA, lora_modules_merged=n_mod, render_sec=sec, wall=sec, worker_load_sec=load,
                       attempts=1, peak_vram_gb=round(torch.cuda.max_memory_reserved() / 2 ** 30, 1),
                       steps=a.steps, cfg=CFG, scheduler=f"FlowMatchEulerDiscreteScheduler(shift={SHIFT})",
                       conditioning_scale=1.0, prompt=prompt, negative=NEG,
                       model_resolution_hw=[SIZE[1], SIZE[0]], native_output_hw=native, model_frames=n,
                       raw_frames=len(raw), task_frames=t["n"], output_hw=[SIZE[1], SIZE[0]],
                       conditioning="vace_video = raw source window, mask None (all reactive), no reference",
                       recipe_port="DiffSynth infer_ditto.py -> diffusers WanVACEPipeline (LoRA merged into "
                                   "vace_blocks; Euler flow-match shift 5 for DiffSynth's FlowMatchScheduler)",
                       limitation=LIMITATIONS[task])
            finish(d, frames, log)
        except Exception:
            traceback.print_exc()
            print({"job": [task, seed], "error": traceback.format_exc()[-600:]}, flush=True)


if __name__ == "__main__":
    main()
