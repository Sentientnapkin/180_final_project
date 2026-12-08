#!/usr/bin/env python3
"""Render a study bundle with Wan2.1-VACE-14B.

Without any of the optional exploration flags below, this delegates unchanged
to ``morph_study_render.main("vace")`` so the contracted study regimes (scored:
20 steps + --teacache, cfg in [5, 6]; smoke: 4 steps, cfg 1, no TeaCache) behave
exactly as before. Exploration flags (--no-teacache, --steps 40-50,
--reference-image, --conditioning-scale, --negative-prompt, --width/--height)
select an exploratory render path whose effective settings are written to
<out_mp4>.log and to the final JSON line under "settings".
"""

from contextlib import nullcontext, redirect_stderr, redirect_stdout
import json
import os
from pathlib import Path
import sys
from tempfile import NamedTemporaryFile
from time import monotonic
import traceback
from uuid import uuid4

from morph_study_contract import (
    FPS, FRAMES, HEIGHT, SCORED_CFG_RANGE, SCORED_STEPS, WIDTH, emit_error, render_parser,
)
import morph_study_render
from morph_study_render import VACE_MODEL, VACE_REVISION

EXTENDED_STEPS = range(40, 51)
SIZE_BASE = 16  # Wan VAE spatial factor (8) x transformer patch size (2).
MAX_SIDE = 1280
DEFAULT_CONDITIONING_SCALE = 1.0
DEFAULT_NEGATIVE_PROMPT = None  # The study path passes none (pipeline default "").


def _dimension(value):
    parsed = int(value)
    if not SIZE_BASE <= parsed <= MAX_SIDE or parsed % SIZE_BASE:
        raise ValueError(f"expected a multiple of {SIZE_BASE} in [{SIZE_BASE}, {MAX_SIDE}]")
    return parsed


def build_parser():
    parser = render_parser(VACE_MODEL)
    extra = parser.add_argument_group("exploration (non-contract) options")
    extra.add_argument(
        "--no-teacache", action="store_true",
        help="Explicitly disable TeaCache (conflicts with --teacache).",
    )
    extra.add_argument(
        "--reference-image", default=None,
        help="Image loaded as RGB, resized to the output size, passed as VACE reference_images.",
    )
    extra.add_argument(
        "--conditioning-scale", type=float, default=DEFAULT_CONDITIONING_SCALE,
        help="VACE conditioning_scale (default: %(default)s).",
    )
    extra.add_argument(
        "--negative-prompt", default=DEFAULT_NEGATIVE_PROMPT,
        help="Negative prompt (default: none, as in the study path).",
    )
    extra.add_argument("--width", type=_dimension, default=WIDTH, help="Output width (default: %(default)s).")
    extra.add_argument("--height", type=_dimension, default=HEIGHT, help="Output height (default: %(default)s).")
    return parser


def is_extended(args):
    return (
        args.no_teacache
        or args.steps in EXTENDED_STEPS
        or args.reference_image is not None
        or args.conditioning_scale != DEFAULT_CONDITIONING_SCALE
        or args.negative_prompt != DEFAULT_NEGATIVE_PROMPT
        or args.width != WIDTH
        or args.height != HEIGHT
    )


def settings(args):
    return {
        "model": VACE_MODEL,
        "revision": VACE_REVISION,
        "steps": args.steps,
        "cfg": args.cfg,
        "seed": args.seed if args.seed is not None else 0,
        "teacache": bool(args.teacache),
        "width": args.width,
        "height": args.height,
        "num_frames": FRAMES,
        "fps": FPS,
        "conditioning_scale": args.conditioning_scale,
        "negative_prompt": args.negative_prompt,
        "reference_image": args.reference_image,
    }


def render_extended(args, output):
    import torch
    from diffusers import AutoencoderKLWan, WanVACEPipeline
    from diffusers.utils import export_to_video
    from PIL import Image

    from morph_study_bundle import read_bundle
    from morph_study_teacache import teacache

    video, mask, metadata = read_bundle(args.bundle)
    size = (args.width, args.height)
    frames_in = [Image.fromarray(frame) for frame in video]
    masks_in = [Image.fromarray(frame) for frame in mask]
    if size != frames_in[0].size:
        # The pipeline never upscales conditioning video, so match the output size here.
        frames_in = [frame.resize(size, Image.Resampling.LANCZOS) for frame in frames_in]
        masks_in = [frame.resize(size, Image.Resampling.NEAREST) for frame in masks_in]
        # LANCZOS rings across mask edges; restore the VACE invariant (RGB under 255 == 128).
        import numpy as np
        fixed = []
        for frame, m in zip(frames_in, masks_in):
            rgb, gen = np.array(frame), np.array(m) == 255
            rgb[gen] = 128
            fixed.append(Image.fromarray(rgb))
        frames_in = fixed
    reference = None
    if args.reference_image is not None:
        reference = Image.open(args.reference_image).convert("RGB").resize(size, Image.Resampling.LANCZOS)

    print("run_vace settings:", json.dumps(settings(args), sort_keys=True), flush=True)
    vae = AutoencoderKLWan.from_pretrained(
        VACE_MODEL, revision=VACE_REVISION, subfolder="vae", torch_dtype=torch.float32,
    )
    pipe = WanVACEPipeline.from_pretrained(
        VACE_MODEL, revision=VACE_REVISION, vae=vae, torch_dtype=torch.bfloat16,
    )
    if pipe.vae.dtype != torch.float32 or pipe.transformer.dtype != torch.bfloat16:
        raise RuntimeError("expected FP32 VAE and BF16 transformer")
    pipe.enable_model_cpu_offload()
    pipe.set_progress_bar_config(disable=True)
    options = {
        "prompt": metadata["prompt"],
        "height": args.height,
        "width": args.width,
        "num_inference_steps": args.steps,
        "guidance_scale": args.cfg,
        "conditioning_scale": args.conditioning_scale,
        "generator": torch.Generator().manual_seed(args.seed if args.seed is not None else 0),
        "output_type": "np",
        "video": frames_in,
        "mask": masks_in,
        "num_frames": FRAMES,
    }
    if args.negative_prompt is not None:
        options["negative_prompt"] = args.negative_prompt
    if reference is not None:
        options["reference_images"] = [reference]
    torch.cuda.reset_peak_memory_stats()
    with teacache(pipe.transformer, args.steps) if args.teacache else nullcontext():
        frames = pipe(**options).frames[0]
    if frames.shape != (FRAMES, args.height, args.width, 3):
        raise ValueError(f"unexpected output shape {frames.shape}")
    export_to_video(frames, str(output), fps=FPS)
    torch.cuda.synchronize()
    return torch.cuda.max_memory_reserved() / 1024 ** 3


def main():
    parser = build_parser()
    args = parser.parse_args()
    if not is_extended(args):
        # Contracted study path: byte-identical behavior to before these flags existed.
        return morph_study_render.main("vace")

    if args.teacache and args.no_teacache:
        parser.error("--teacache conflicts with --no-teacache")
    if args.no_teacache:
        args.teacache = False
    if args.steps != SCORED_STEPS and args.steps not in EXTENDED_STEPS:
        parser.error("invalid inference regime")
    if not SCORED_CFG_RANGE[0] <= args.cfg <= SCORED_CFG_RANGE[1]:
        parser.error("invalid inference regime")
    if not Path(args.bundle).is_file():
        emit_error("bundle_missing")
        return 1
    if args.reference_image is not None and not Path(args.reference_image).is_file():
        emit_error("reference_image_missing")
        return 1
    if "torch" in sys.modules:
        raise RuntimeError("CUDA pinning must precede torch import")
    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)

    output = Path(args.out_mp4)
    start = monotonic()
    try:
        output.parent.mkdir(parents=True, exist_ok=True)
        with open(f"{output}.log", "w", encoding="utf-8") as log:
            with redirect_stdout(log), redirect_stderr(log):
                with NamedTemporaryFile(dir=output.parent, suffix=".mp4", delete=False) as temp:
                    temp_path = Path(temp.name)
                try:
                    vram_gb = render_extended(args, temp_path)
                    os.replace(temp_path, output)
                except Exception:
                    traceback.print_exc(file=log)
                    raise
                finally:
                    temp_path.unlink(missing_ok=True)
    except Exception:
        emit_error("render_failed")
        return 1

    print(json.dumps({
        "run_id": uuid4().hex[:12],
        "mp4": args.out_mp4,
        "sec": round(monotonic() - start, 1),
        "vram_gb": round(vram_gb, 1),
        "settings": settings(args),
    }, separators=(",", ":")))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
