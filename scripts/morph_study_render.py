"""Render lossless study bundles with the Wan Diffusers pipelines."""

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

VACE_MODEL = "Wan-AI/Wan2.1-VACE-14B-diffusers"
VACE_REVISION = "db79b90c60bbb45ceec9e41b9d5a4df934538ac4"
FLF_MODEL = "Wan-AI/Wan2.1-FLF2V-14B-720P-diffusers"
FLF_REVISION = "17c30769b1e0b5dcaa1799b117bf20a9c31f59d7"
CAUSVID_REPO = "Kijai/WanVideo_comfy"
CAUSVID_REVISION = "8260d429d19fd7a72304cad059160b95d843913f"
CAUSVID_FILE = "Wan21_CausVid_14B_T2V_lora_rank32_v2.safetensors"


def render(args, mode, output):
    import numpy as np
    import torch
    from diffusers import AutoencoderKLWan, WanImageToVideoPipeline, WanVACEPipeline
    from diffusers.utils import export_to_video
    from PIL import Image

    from morph_study_bundle import read_bundle
    from morph_study_teacache import teacache

    video, mask, metadata = read_bundle(args.bundle)
    if mode == "vace":
        model, revision, pipeline = VACE_MODEL, VACE_REVISION, WanVACEPipeline
    else:
        model, revision, pipeline = FLF_MODEL, FLF_REVISION, WanImageToVideoPipeline
    vae = AutoencoderKLWan.from_pretrained(
        model, revision=revision, subfolder="vae", torch_dtype=torch.float32,
    )
    pipe = pipeline.from_pretrained(model, revision=revision, vae=vae, torch_dtype=torch.bfloat16)
    if pipe.vae.dtype != torch.float32 or pipe.transformer.dtype != torch.bfloat16:
        raise RuntimeError("expected FP32 VAE and BF16 transformer")
    if args.steps == 4:
        pipe.load_lora_weights(CAUSVID_REPO, revision=CAUSVID_REVISION, weight_name=CAUSVID_FILE)
    # Keep text encoder and VAE off GPU while the diffusion transformer runs.
    pipe.enable_model_cpu_offload()
    pipe.set_progress_bar_config(disable=True)
    options = {
        "prompt": metadata["prompt"],
        "height": HEIGHT,
        "width": WIDTH,
        "num_inference_steps": args.steps,
        "guidance_scale": args.cfg,
        "generator": torch.Generator().manual_seed(args.seed if args.seed is not None else 0),
        "output_type": "np",
    }
    torch.cuda.reset_peak_memory_stats()

    def generate(**inputs):
        cache = teacache(pipe.transformer, args.steps) if args.teacache else nullcontext()
        with cache:
            return pipe(**inputs, **options).frames[0]

    if mode == "vace":
        frames = generate(
            video=[Image.fromarray(frame) for frame in video],
            mask=[Image.fromarray(frame) for frame in mask],
            num_frames=FRAMES,
        )
    else:
        midpoint = FRAMES // 2
        if mask[midpoint].any():
            raise ValueError("FLF2V requires a preserved midpoint frame")
        anchors = [Image.fromarray(video[index]) for index in (0, midpoint, FRAMES - 1)]
        options["num_frames"] = midpoint + 1
        first = generate(image=anchors[0], last_image=anchors[1])
        second = generate(image=anchors[1], last_image=anchors[2])
        frames = np.concatenate((first, second[1:]), axis=0)
    if frames.shape != (FRAMES, HEIGHT, WIDTH, 3):
        raise ValueError(f"unexpected output shape {frames.shape}")
    export_to_video(frames, str(output), fps=FPS)
    torch.cuda.synchronize()
    return torch.cuda.max_memory_reserved() / 1024 ** 3


def main(mode):
    model = VACE_MODEL if mode == "vace" else FLF_MODEL
    parser = render_parser(model)
    args = parser.parse_args()
    smoke = mode == "vace" and args.steps == 4 and args.cfg == 1.0 and not args.teacache
    scored = (
        args.steps == SCORED_STEPS
        and SCORED_CFG_RANGE[0] <= args.cfg <= SCORED_CFG_RANGE[1]
        and args.teacache
    )
    if not (smoke or scored):
        parser.error("invalid inference regime")
    if not Path(args.bundle).is_file():
        emit_error("bundle_missing")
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
                    vram_gb = render(args, mode, temp_path)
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
    }, separators=(",", ":")))
    return 0
