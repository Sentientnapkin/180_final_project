#!/usr/bin/env python3
"""Wan2.1-VACE render with diffusion-time source/target latent anchoring (Track A Prototype P).

Reuses the WanVACEPipeline components exactly as ``run_vace.py`` (FP32 VAE, BF16 DiT, model CPU
offload) and swaps in ``AnchoredUniPCMultistepScheduler`` (see ``latent_anchoring.py`` for the
math, the verified rectified-flow parameterization and how projection interacts with UniPC's
multistep corrector). One shared noise eps (seeded) is both the initial latent and the noise of
every noised anchor.

Anchors: ``--anchor_h`` (source runner clip; default: the task's source frames) and
``--anchor_a`` (A_best MP4), both 49 x 832 x 480, VAE-encoded (mode) and normalized with the
VAE's latents_mean / latents_std exactly as the pipeline does for conditioning latents.

Schedule: ``--schedule p_forward`` (Prototype P forward). Region maps come from ``--regions``
(regions.npz ``r2`` = R1+2; R3 = not R2), reduced to the 13-slot latent grid. Writes
<out_mp4>.log, <out_mp4 stem>_anchor_trace.json and a final JSON line like run_vace.py.
"""

from contextlib import redirect_stderr, redirect_stdout
import json
import os
from pathlib import Path
import sys
from tempfile import NamedTemporaryFile
from time import monotonic
import traceback
from uuid import uuid4

from morph_study_contract import FPS, FRAMES, HEIGHT, WIDTH, emit_error
from morph_study_render import VACE_MODEL, VACE_REVISION
from run_vace import build_parser as vace_parser, settings as vace_settings

TASK = Path("/data/backups/rganapa/Sebastian/morph_runs/inputs_mirror/repo/data/study/"
            "replacement-beach-panther/task.npz")


def build_parser():
    parser = vace_parser()
    p = parser.add_argument_group("latent anchoring (Prototype P)")
    p.add_argument("--regions", required=True, help="regions.npz with r2 [49, H, W] (R1+2).")
    p.add_argument("--anchor_h", default=None, help="Human/source anchor MP4 (default: task source frames).")
    p.add_argument("--anchor_a", required=True, help="Animal anchor MP4 (A_best render).")
    p.add_argument("--schedule", choices=("p_forward",), default="p_forward")
    p.add_argument("--max_lambda", type=float, default=0.85, help="Peak lambda (spec curves scale with it).")
    p.add_argument("--free_tail", type=float, default=0.2, help="gamma free-tail fraction of steps.")
    p.add_argument("--gamma_regions", choices=("r3", "all"), default="r3",
                   help="Which terms gamma gates: r3 (spec) or all terms.")
    p.add_argument("--xattn_blend", choices=("none",), default="none", help="J hook (Wave 3).")
    return parser


def anchoring_settings(args):
    return {"regions": args.regions, "anchor_h": args.anchor_h or f"{TASK}:source", "anchor_a": args.anchor_a,
            "schedule": args.schedule, "max_lambda": args.max_lambda, "free_tail": args.free_tail,
            "gamma_regions": args.gamma_regions, "xattn_blend": args.xattn_blend}


def read_clip(path):
    import cv2
    import numpy as np
    cap = cv2.VideoCapture(str(path))
    frames = []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        frames.append(cv2.cvtColor(f, cv2.COLOR_BGR2RGB))
    cap.release()
    frames = np.stack(frames)
    if frames.shape != (FRAMES, HEIGHT, WIDTH, 3):
        raise ValueError(f"{path}: expected {(FRAMES, HEIGHT, WIDTH, 3)}, got {frames.shape}")
    return frames


def encode_clip(pipe, frames, device):
    """RGB uint8 [49, H, W, 3] -> normalized latent [1, 16, 13, H/8, W/8] float32 (pipeline convention)."""
    import torch
    from PIL import Image
    vid = pipe.video_processor.preprocess_video([Image.fromarray(f) for f in frames], HEIGHT, WIDTH)
    vid = vid.to(device=device, dtype=pipe.vae.dtype)
    mean = torch.tensor(pipe.vae.config.latents_mean, device=device, dtype=torch.float32).view(1, -1, 1, 1, 1)
    inv_std = 1.0 / torch.tensor(pipe.vae.config.latents_std, device=device, dtype=torch.float32).view(1, -1, 1, 1, 1)
    with torch.no_grad():
        z = pipe.vae.encode(vid).latent_dist.mode()
    return ((z.float() - mean) * inv_std).contiguous()


def render(args, output):
    import numpy as np
    import torch
    from diffusers import AutoencoderKLWan, UniPCMultistepScheduler, WanVACEPipeline
    from diffusers.utils import export_to_video
    from PIL import Image

    import latent_anchoring as la
    from morph_study_bundle import read_bundle

    video, mask, metadata = read_bundle(args.bundle)
    assert set(np.unique(mask).tolist()) <= {0, 255}, "mask must be 0 preserve / 255 generate"
    assert (video[mask == 255] == 128).all(), "RGB under generate mask must be 128"
    with np.load(args.regions) as z:
        r12 = la.latent_region(z["r2"].astype(bool))
    schedule = la.prototype_p_forward(r12, args.max_lambda, args.free_tail, args.gamma_regions)
    print("anchoring:", json.dumps(anchoring_settings(args)), flush=True)
    print("slot profile (step 0):", json.dumps(schedule.slot_profile(0, args.steps)), flush=True)
    print("slot profile (last):", json.dumps(schedule.slot_profile(args.steps, args.steps)), flush=True)

    vae = AutoencoderKLWan.from_pretrained(VACE_MODEL, revision=VACE_REVISION, subfolder="vae",
                                           torch_dtype=torch.float32)
    pipe = WanVACEPipeline.from_pretrained(VACE_MODEL, revision=VACE_REVISION, vae=vae, torch_dtype=torch.bfloat16)
    if pipe.vae.dtype != torch.float32 or pipe.transformer.dtype != torch.bfloat16:
        raise RuntimeError("expected FP32 VAE and BF16 transformer")
    if type(pipe.scheduler) is not UniPCMultistepScheduler:
        raise RuntimeError(f"unexpected scheduler {type(pipe.scheduler).__name__}")
    pipe.scheduler = la.AnchoredUniPCMultistepScheduler.from_config(pipe.scheduler.config)
    pipe.scheduler.set_timesteps(args.steps)
    print("scheduler:", json.dumps(la.verify_flow_parameterization(pipe.scheduler)), flush=True)
    pipe.enable_model_cpu_offload()
    pipe.set_progress_bar_config(disable=True)
    device = pipe._execution_device

    if args.anchor_h:
        src = read_clip(args.anchor_h)
    else:
        with np.load(TASK, allow_pickle=False) as t:
            src = t["source"]
    z_h = encode_clip(pipe, src, device)
    z_a = encode_clip(pipe, read_clip(args.anchor_a), device)
    pipe.vae.to("cpu")
    torch.cuda.empty_cache()
    shape = (1, pipe.transformer.config.in_channels, la.SLOTS, HEIGHT // 8, WIDTH // 8)
    if z_h.shape != shape or z_a.shape != shape:
        raise ValueError(f"anchor latents {tuple(z_h.shape)} / {tuple(z_a.shape)} != {shape}")
    seed = args.seed if args.seed is not None else 0
    eps = torch.randn(shape, generator=torch.Generator().manual_seed(seed), dtype=torch.float32).to(device)
    projector = la.LatentProjector(schedule, {"H": z_h, "A": z_a}, eps, args.steps)
    pipe.scheduler.projector = projector

    options = {
        "prompt": metadata["prompt"], "height": HEIGHT, "width": WIDTH, "num_inference_steps": args.steps,
        "guidance_scale": args.cfg, "conditioning_scale": args.conditioning_scale,
        "generator": torch.Generator().manual_seed(seed), "output_type": "np",
        "video": [Image.fromarray(f) for f in video], "mask": [Image.fromarray(m) for m in mask],
        "num_frames": FRAMES, "latents": eps.clone(),
    }
    if args.negative_prompt is not None:
        options["negative_prompt"] = args.negative_prompt
    torch.cuda.reset_peak_memory_stats()
    frames = pipe(**options).frames[0]
    if frames.shape != (FRAMES, HEIGHT, WIDTH, 3):
        raise ValueError(f"unexpected output shape {frames.shape}")
    export_to_video(frames, str(output), fps=FPS)
    trace_path = Path(args.out_mp4).with_name(Path(args.out_mp4).stem + "_anchor_trace.json")
    trace_path.write_text(json.dumps({"settings": anchoring_settings(args),
                                      "slot_profile_step0": schedule.slot_profile(0, args.steps),
                                      "trace": projector.trace}, indent=1))
    torch.cuda.synchronize()
    return torch.cuda.max_memory_reserved() / 1024 ** 3


def main():
    parser = build_parser()
    args = parser.parse_args()
    if args.teacache:
        parser.error("anchored renders run without TeaCache")
    if args.reference_image is not None:
        parser.error("Prototype P is reference-free")
    if (args.width, args.height) != (WIDTH, HEIGHT):
        parser.error("anchored renders run at 832x480")
    for p in (args.bundle, args.regions, args.anchor_a, args.anchor_h):
        if p is not None and not Path(p).is_file():
            emit_error("input_missing")
            return 1
    if "torch" in sys.modules:
        raise RuntimeError("CUDA pinning must precede torch import")
    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    args.teacache = False
    output = Path(args.out_mp4)
    start = monotonic()
    try:
        output.parent.mkdir(parents=True, exist_ok=True)
        with open(f"{output}.log", "w", encoding="utf-8") as log:
            with redirect_stdout(log), redirect_stderr(log):
                with NamedTemporaryFile(dir=output.parent, suffix=".mp4", delete=False) as temp:
                    temp_path = Path(temp.name)
                try:
                    vram_gb = render(args, temp_path)
                    os.replace(temp_path, output)
                except Exception:
                    traceback.print_exc(file=log)
                    raise
                finally:
                    temp_path.unlink(missing_ok=True)
    except Exception:
        emit_error("render_failed")
        return 1
    print(json.dumps({"run_id": uuid4().hex[:12], "mp4": args.out_mp4, "sec": round(monotonic() - start, 1),
                      "vram_gb": round(vram_gb, 1), "settings": {**vace_settings(args), **anchoring_settings(args)}},
                     separators=(",", ":")))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
