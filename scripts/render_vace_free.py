#!/usr/bin/env python3
"""Frame-count-generic free VACE render on a clean plate (Wave 3.5 A_best_v2 / Wan2.2 smoke test).

Builds the conditioning on the fly: clean plate from --task, region --region of --regions set to
generate (mask 255, RGB 128), everything else preserved; or --bundle renders a prepared VACE
bundle.npz (e.g. a morph_envelope.py corridor bundle) unchanged with a single prompt. Works for any 4k+1 frame count (49 / 81).
--model selects a diffusers WanVACEPipeline repo id or local path (Wan2.1-VACE-14B by default, or a
Wan2.2-VACE-Fun-A14B diffusers snapshot with transformer_2 + boundary_ratio). BF16 transformer(s),
FP32 VAE, no TeaCache. Writes <out>.mp4, <out>.json (settings, seconds, peak VRAM).
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np

NEGATIVE = ("extra animals, extra limbs, poor anatomy, humans, walking, slow trot, stationary paws, flat frontal "
            "light, overhead light, changing camera position, cut, overlay, watermark")
PROMPT = ("A photorealistic adult male lion with a tan coat and dark mane runs to the right along a wet sandy beach "
          "in a full dynamic gallop with extended stride, side view, steady tracking camera. Strongly backlit by low "
          "coastal sun, bright golden rim light along mane, spine, and kicked-up sand spray, shaded flank facing "
          "camera, gentle ocean waves behind.")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--task", help="task.npz with clean_plate (free render; not needed with --bundle)")
    ap.add_argument("--regions", help="regions.npz (free render; not needed with --bundle)")
    ap.add_argument("--bundle", help="VACE bundle.npz (video, mask, metadata): render it as-is instead of a "
                    "free clean-plate region; --prompt defaults to the bundle's metadata prompt")
    ap.add_argument("--region", default="wide", help="regions.npz key to generate (r2 | wide)")
    ap.add_argument("--model", default="Wan-AI/Wan2.1-VACE-14B-diffusers")
    ap.add_argument("--reference_image")
    ap.add_argument("--prompt")
    ap.add_argument("--negative_prompt", default=NEGATIVE)
    ap.add_argument("--steps", type=int, default=40)
    ap.add_argument("--cfg", type=float, default=5.5)
    ap.add_argument("--conditioning_scale", type=float, default=0.9)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--frames", type=int, help="truncate to the first N frames (4k+1)")
    ap.add_argument("--out", required=True, help="output .mp4")
    args = ap.parse_args()

    import torch
    from diffusers import AutoencoderKLWan, WanVACEPipeline
    from diffusers.utils import export_to_video
    from PIL import Image

    if args.bundle:
        with np.load(args.bundle, allow_pickle=False) as b:
            video, mask = b["video"], b["mask"]
            meta = json.loads(str(b["metadata"]))
        if args.prompt is None:
            args.prompt = meta["prompt"]
        gen = mask > 127
        if not np.isin(mask, (0, 255)).all() or not (video[gen] == 128).all():
            raise SystemExit("bundle mask must be 0/255 with RGB 128 under 255")
    else:
        if not (args.task and args.regions):
            raise SystemExit("--task and --regions are required without --bundle")
        with np.load(args.task, allow_pickle=False) as t:
            video = t["clean_plate"]
        with np.load(args.regions, allow_pickle=False) as r:
            gen = r[args.region].astype(bool)
        video = video.copy()
        video[gen] = 128
        mask = np.where(gen, 255, 0).astype(np.uint8)
    if args.prompt is None:
        args.prompt = PROMPT
    n = args.frames or len(video)
    if (n - 1) % 4 or n > len(video):
        raise SystemExit(f"bad frame count {n}")
    video, gen, mask = video[:n], gen[:n], mask[:n]
    h, w = video.shape[1:3]
    settings = {k: v for k, v in vars(args).items()}
    settings.update(num_frames=n, width=w, height=h, teacache=False, vae="fp32", dit="bf16",
                    generate_pct=round(100 * float(gen.mean()), 2))
    print(json.dumps(settings), flush=True)
    t0 = time.time()
    vae = AutoencoderKLWan.from_pretrained(args.model, subfolder="vae", torch_dtype=torch.float32)
    pipe = WanVACEPipeline.from_pretrained(args.model, vae=vae, torch_dtype=torch.bfloat16)
    pipe.enable_model_cpu_offload()
    pipe.set_progress_bar_config(disable=True)
    settings["loaded"] = {"transformer_2": pipe.transformer_2 is not None,
                          "boundary_ratio": pipe.config.get("boundary_ratio"),
                          "scheduler": type(pipe.scheduler).__name__, "load_seconds": round(time.time() - t0, 1)}
    print(json.dumps(settings["loaded"]), flush=True)
    options = dict(prompt=args.prompt, negative_prompt=args.negative_prompt, height=h, width=w, num_frames=n,
                   num_inference_steps=args.steps, guidance_scale=args.cfg,
                   conditioning_scale=args.conditioning_scale, output_type="np",
                   generator=torch.Generator().manual_seed(args.seed),
                   video=[Image.fromarray(f) for f in video], mask=[Image.fromarray(m) for m in mask])
    if args.reference_image:
        options["reference_images"] = [Image.open(args.reference_image).convert("RGB").resize((w, h), Image.Resampling.LANCZOS)]
    torch.cuda.reset_peak_memory_stats()
    frames = pipe(**options).frames[0]
    export_to_video(frames, args.out, fps=16)
    settings.update(seconds=round(time.time() - t0, 1), vram_gb=round(torch.cuda.max_memory_reserved() / 1024 ** 3, 1),
                    out=args.out, shape=list(frames.shape))
    Path(args.out).with_suffix(".json").write_text(json.dumps(settings, indent=2))
    print(json.dumps({"done": args.out, "seconds": settings["seconds"]}), flush=True)


if __name__ == "__main__":
    main()
