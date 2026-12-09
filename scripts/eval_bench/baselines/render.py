#!/usr/bin/env python3
"""GPU workers for the fair baseline benchmark. One persistent model per worker process; each job writes
<run_dir>/out.mp4 (the raw, native generator output) and <run_dir>/log.json (timings, VRAM, attempts).

  render.py ours    --gpu G --jobs beach:B4:0,cal:B4:1 [--lora --compile]   B4 = full40, B5 = lx2v4 (+compile)
  render.py vanilla --gpu G --jobs beach:B2:0,beach:B3:0                     B2 / B3, vanilla Wan2.1-VACE-14B
  render.py flf2v   --gpu G --jobs tex:B1:0                                  B1, chained Wan2.1-FLF2V-14B

Run from scripts/ after `source env_gpu.sh G` (CUDA_VISIBLE_DEVICES must equal G). Existing out.mp4 are skipped.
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
for p in (SCRIPTS, SCRIPTS / "speed", SCRIPTS / "football"):
    sys.path.insert(0, str(p))

from eval_bench.baselines.tasks import FB, FCFG, FR2, TASKS, flf_segment_guidance, run_dir  # noqa: E402

GEN = 255
GRAY = 128
STEPS, CFG = 40, 5.5
VANILLA_SCALE = 1.0  # diffusers / VACE default conditioning scale (Ours uses 0.85)


def parse_jobs(spec):
    out = []
    for j in spec.split(","):
        t, arm, s = j.split(":")
        out.append((t, arm, int(s)))
    return out


def load_rgb(path, size):
    import cv2
    im = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if im is None:
        raise FileNotFoundError(path)
    if im.shape[:2] != (size[1], size[0]):
        im = cv2.resize(im, size, interpolation=cv2.INTER_AREA)
    return cv2.cvtColor(im, cv2.COLOR_BGR2RGB)


def load_task(t):
    with np.load(t["task"]) as z:
        return z["source"], (z["clean_plate"] if "clean_plate" in z.files else None)


def write_mp4(path, frames, fps=16):
    from eval_bench.common import write_clip
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    write_clip(Path(path), np.asarray(frames, np.uint8), fps=fps)


def finish(d, frames, log):
    write_mp4(d / "out.mp4", frames)
    (d / "log.json").write_text(json.dumps(log, indent=1, default=str))
    print(json.dumps({k: log.get(k) for k in ("task", "arm", "seed", "render_sec", "peak_vram_gb")}), flush=True)


# --------------------------------------------------------------------------------------------- B4 / B5 (Ours)
def beach_argv(seed, steps):
    b = FR2 / "beach/bundles/hf_soft_k4t50"
    return ["--bundle", f"{b}/bundle.npz", "--regions", f"{b}/regions.npz", "--task", str(TASKS["beach"]["task"]),
            "--p_mode", "bg_end", "--xattn_blend", "j3", "--prompt_h", (FCFG / "prompt_h.txt").read_text().strip("\n"),
            "--prompt_m", (FCFG / "prompt_m_orig.txt").read_text().strip("\n"),
            "--prompt_a", (FCFG / "prompt_a_orig.txt").read_text().strip("\n"),
            "--xattn_weights", str(FR2 / "cfg/j3_k1smooth.json"), "--animal_facing", "right",
            "--conditioning-scale", "0.85", "--gpu", "0", "--width", "832", "--height", "480", "--steps", str(steps),
            "--no-teacache", "--cfg", "5.5", "--seed", str(seed),
            "--negative-prompt", (FR2 / "cfg/neg_hair.txt").read_text().strip("\n"),
            "--prompt_m_return", (FR2 / "cfg/prompt_m_return.txt").read_text().strip("\n"),
            "--endpoint_weights", "1,1,0,0,0,0,0,0,0,0,0,0,1", "--out_mp4", "/dev/null"]


def ours_argv(task, seed, steps):
    if task == "beach":
        return beach_argv(seed, steps)
    import fb_render
    t = TASKS[task]
    return fb_render.shot_argv(t["shot"], str(t["bundle"]), seed, steps)


def cmd_ours(a):
    import torch
    from dataclasses import replace
    import anchored
    import engine as eng
    t0 = time.monotonic()
    e = eng.Engine(str(FB.parent.parent / "speed/_cache"), compile=a.compile, lora=anchored.LORA if a.lora else None)
    r = anchored.AnchoredRenderer(e)
    load = round(time.monotonic() - t0, 1)
    print(json.dumps({"ready": True, "load_sec": load, "accel": e.accel}), flush=True)
    warm_sec = None
    for task, arm, seed in parse_jobs(a.jobs):
        d = run_dir(task, arm, seed)
        if (d / "out.mp4").exists():
            continue
        try:
            knobs, needs_lora = anchored.PRESETS["lx2v4" if arm == "B5" else "full40"]
            if needs_lora != bool(a.lora):
                raise RuntimeError(f"{arm} needs lora={needs_lora}")
            opts = replace(eng.RenderOptions(), **knobs)
            args = anchored.parse_anchored(ours_argv(task, seed, opts.steps))
            if a.compile and warm_sec is None:  # untimed compile / autotune warm-up (counted as cold start)
                tw = time.monotonic()
                r.render(args, opts, None)
                warm_sec = round(time.monotonic() - tw, 1)
            torch.cuda.reset_peak_memory_stats()
            tj = time.monotonic()
            frames, st = r.render(args, opts, None)
            wall = round(time.monotonic() - tj, 1)
            st.update(task=task, arm=arm, seed=seed, gpu=a.gpu, wall=wall, render_sec=st["render_sec"],
                      worker_load_sec=load, compile_warmup_sec=warm_sec, attempts=1,
                      peak_vram_gb=round(torch.cuda.max_memory_reserved() / 2 ** 30, 1),
                      recipe="frontier_r2 hf_soft_k4t50" if task == "beach" else str(TASKS[task]["bundle"]))
            finish(d, eng.to_uint8(frames) if frames.dtype != np.uint8 else frames, st)
        except Exception:
            traceback.print_exc()
            print(json.dumps({"job": [task, arm, seed], "error": traceback.format_exc()[-600:]}), flush=True)


# --------------------------------------------------------------------------------------------- B2 / B3 (vanilla)
def animal_reference(t, size):
    """Clean white-background reference of the animal: the beach study's ref image, else the subject crop of the
    shot's in-scene animal keyframe (pixels differing from the clean plate) pasted on white."""
    import cv2
    if t.get("b2_ref"):
        return load_rgb(t["b2_ref"], size)
    f, path = t["animal_key"]
    k = load_rgb(path, size)
    _, plate = load_task(t)
    diff = np.abs(k.astype(np.int16) - plate[f].astype(np.int16)).max(-1) > 40
    diff = cv2.morphologyEx(diff.astype(np.uint8), cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    n, lab, stats, _ = cv2.connectedComponentsWithStats(diff)
    i = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    x, y, w, h = stats[i, :4]
    m = cv2.dilate((lab == i).astype(np.uint8), np.ones((9, 9), np.uint8)).astype(bool)
    crop = np.where(m[..., None], k, 255)[y:y + h, x:x + w]
    W, H = size
    s = min(0.8 * H / h, 0.8 * W / w)
    crop = cv2.resize(crop, (max(1, int(w * s)), max(1, int(h * s))), interpolation=cv2.INTER_CUBIC)
    canvas = np.full((H, W, 3), 255, np.uint8)
    oy, ox = (H - crop.shape[0]) // 2, (W - crop.shape[1]) // 2
    canvas[oy:oy + crop.shape[0], ox:ox + crop.shape[1]] = crop
    return canvas


def vanilla_conditions(t, arm, size):
    """Binary temporal locks: human-endpoint frames = source (both arms); B3 adds our keyframe images as whole-frame
    locks at their frames. Everything else is gray / generate. No envelope, no plate fill, no latent anchoring."""
    src, _ = load_task(t)
    n = len(src)
    video = np.full((n, size[1], size[0], 3), GRAY, np.uint8)
    mask = np.full((n, size[1], size[0]), GEN, np.uint8)
    for f in t["human_lock"]:
        video[f], mask[f] = src[f], 0
    if arm == "B3":
        for f, p in t["keys"].items():
            video[f], mask[f] = load_rgb(p, size), 0
    return video, mask


def cmd_vanilla(a):
    import torch
    from PIL import Image
    import engine as eng
    t0 = time.monotonic()
    e = eng.Engine(str(FB.parent.parent / "speed/_cache"))
    pipe = e.pipe
    load = round(time.monotonic() - t0, 1)
    print(json.dumps({"ready": True, "load_sec": load}), flush=True)
    size = (832, 480)
    for task, arm, seed in parse_jobs(a.jobs):
        d = run_dir(task, arm, seed)
        if (d / "out.mp4").exists():
            continue
        try:
            t = TASKS[task]
            video, mask = vanilla_conditions(t, arm, size)
            ref = Image.fromarray(animal_reference(t, size))
            d.mkdir(parents=True, exist_ok=True)
            ref.save(d / "reference.png")
            torch.cuda.reset_peak_memory_stats()
            tj = time.monotonic()
            res = pipe(prompt=t["prompt"](), negative_prompt=t["negative"](),
                       video=[Image.fromarray(f) for f in video], mask=[Image.fromarray(m) for m in mask],
                       reference_images=[ref], conditioning_scale=VANILLA_SCALE, height=size[1], width=size[0],
                       num_frames=len(video), num_inference_steps=STEPS, guidance_scale=CFG,
                       generator=torch.Generator().manual_seed(seed), output_type="np")
            torch.cuda.synchronize()
            sec = round(time.monotonic() - tj, 1)
            frames = np.rint(np.clip(np.asarray(res.frames[0]), 0, 1) * 255).astype(np.uint8)
            if len(frames) != len(video):  # reference latent frame (if the pipeline returns it) is dropped
                frames = frames[-len(video):]
            log = dict(task=task, arm=arm, seed=seed, gpu=a.gpu, render_sec=sec, wall=sec, worker_load_sec=load,
                       attempts=1, peak_vram_gb=round(torch.cuda.max_memory_reserved() / 2 ** 30, 1),
                       steps=STEPS, cfg=CFG, conditioning_scale=VANILLA_SCALE,
                       locked_frames=[int(f) for f in np.where((mask == 0).all((1, 2)))[0]],
                       key_frames=sorted(t["keys"]) if arm == "B3" else [], prompt=t["prompt"](),
                       negative=t["negative"]())
            finish(d, frames, log)
        except Exception:
            traceback.print_exc()
            print(json.dumps({"job": [task, arm, seed], "error": traceback.format_exc()[-600:]}), flush=True)


# --------------------------------------------------------------------------------------------- B1 (FLF2V chain)
def cmd_flf2v(a):
    import torch
    from PIL import Image
    from diffusers import AutoencoderKLWan, WanImageToVideoPipeline
    import run_chained_morph as rcm
    t0 = time.monotonic()
    vae = AutoencoderKLWan.from_pretrained(rcm.FLF_MODEL, revision=rcm.FLF_REVISION, subfolder="vae",
                                           torch_dtype=torch.float32, local_files_only=True)
    pipe = WanImageToVideoPipeline.from_pretrained(rcm.FLF_MODEL, revision=rcm.FLF_REVISION, vae=vae,
                                                   torch_dtype=torch.bfloat16, local_files_only=True)
    pipe.to("cuda")
    pipe.set_progress_bar_config(disable=True)
    load = round(time.monotonic() - t0, 1)
    print(json.dumps({"ready": True, "load_sec": load}), flush=True)
    size = (832, 480)
    for task, arm, seed in parse_jobs(a.jobs):
        d = run_dir(task, arm, seed)
        if (d / "out.mp4").exists():
            continue
        try:
            t = TASKS[task]
            src, _ = load_task(t)
            guide = flf_segment_guidance(t) or list(rcm.SEGMENT_GUIDANCE)
            prompt = rcm.DEFAULT_PROMPT if t["flf_segments"] is None else t["prompt"]()
            pos = [f for f, _ in t["flf_anchors"]]
            imgs = [src[f] if p is None else load_rgb(p, size) for f, p in t["flf_anchors"]]
            torch.cuda.reset_peak_memory_stats()
            tj = time.monotonic()
            parts = []
            for i in range(len(pos) - 1):
                span = pos[i + 1] - pos[i] + 1
                length = rcm.wan_length(span)
                res = pipe(image=Image.fromarray(imgs[i]), last_image=Image.fromarray(imgs[i + 1]),
                           prompt=f"{prompt} {guide[i]}", negative_prompt=t["negative"](), height=size[1],
                           width=size[0], num_frames=length, num_inference_steps=STEPS, guidance_scale=CFG,
                           generator=torch.Generator().manual_seed(seed + i), output_type="np")
                clip = np.rint(np.clip(np.asarray(res.frames[0]), 0, 1) * 255).astype(np.uint8)
                clip[0], clip[-1] = imgs[i], imgs[i + 1]
                parts.append(rcm.resample(clip, span))
            frames = rcm.join(parts)
            frames[t["human_lock"]] = src[t["human_lock"]]  # same human-endpoint source locks as every arm
            torch.cuda.synchronize()
            sec = round(time.monotonic() - tj, 1)
            log = dict(task=task, arm=arm, seed=seed, gpu=a.gpu, render_sec=sec, wall=sec, worker_load_sec=load,
                       attempts=1, peak_vram_gb=round(torch.cuda.max_memory_reserved() / 2 ** 30, 1), steps=STEPS,
                       cfg=CFG, anchors=pos, prompt=prompt, segment_guidance=guide)
            finish(d, frames, log)
        except Exception:
            traceback.print_exc()
            print(json.dumps({"job": [task, arm, seed], "error": traceback.format_exc()[-600:]}), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("ours", "vanilla", "flf2v"))
    ap.add_argument("--gpu", required=True)
    ap.add_argument("--jobs", required=True)
    ap.add_argument("--lora", action="store_true")
    ap.add_argument("--compile", action="store_true")
    a = ap.parse_args()
    if os.environ.get("CUDA_VISIBLE_DEVICES") != str(a.gpu):
        raise SystemExit("source scripts/env_gpu.sh <gpu> first")
    {"ours": cmd_ours, "vanilla": cmd_vanilla, "flf2v": cmd_flf2v}[a.cmd](a)


if __name__ == "__main__":
    main()
