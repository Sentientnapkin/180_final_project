#!/usr/bin/env python3
"""Join six clean anchors with five local Wan2.1 micro-segments."""

import argparse
from contextlib import redirect_stderr, redirect_stdout
import gc
import json
import os
from pathlib import Path
import shutil
import subprocess
from tempfile import NamedTemporaryFile
from time import monotonic
import traceback

import cv2
import numpy as np

from morph_study_contract import FPS, GENERATE_MASK, GRAY_UINT8, HEIGHT, WIDTH
from morph_study_render import FLF_MODEL, FLF_REVISION, VACE_MODEL, VACE_REVISION

WORK_ROOT = Path("/data/backups/rganapa/Sebastian")
SEGMENTS = 5
SEAM_RADIUS = 4
SEAM_STEPS = 10
SEGMENT_GUIDANCE = (
    "The one upright runner progressively drops toward the sand and begins transforming into a lion.",
    "The single partly transformed body completes its descent into a galloping lion.",
    "The same single lion continues a full dynamic gallop without a change of identity.",
    "The single galloping lion progressively rises and begins returning to human anatomy.",
    "The same partly transformed body straightens into a single upright running human.",
)
DEFAULT_PROMPT = (
    "Single-body organic human to lion and back transformation. Preserve the matched direction "
    "of travel, consistent coastal backlighting, original surroundings, and natural motion."
)


def default_indices(source_count):
    """Source frame of k0..k5 (Wave 3.5 plans: 49 f 0,13,21,28,37,48; 81 f 0,21,37,44,61,80)."""
    if source_count == 49:
        return [0, 13, 21, 28, 37, 48]
    if source_count == 81:
        return [0, 21, 37, 44, 61, 80]
    return np.rint(np.linspace(0, source_count - 1, SEGMENTS + 1)).astype(int).tolist()


def wan_length(span):
    """Smallest Wan-valid 4n+1 clip length >= span (and >= 5)."""
    return max(5, 4 * int(np.ceil((span - 1) / 4)) + 1)


def plan_segments(source_count, indices=None, total=None, segment_frames=None):
    """-> (positions, timeline, segments). ``positions`` = output frame of k0..k5; ``timeline`` [total] =
    source frame shown at each output frame (piecewise linear between the anchors' source frames);
    ``segments`` = per segment (first, last, generated length, source frames of the generated clip).

    Timing: ``segment_frames`` L (17 / 25) gives uniform segments, total 5 (L - 1) + 1 (81 / 121);
    otherwise ``total`` (default: the source length, e.g. 49 or 81) and anchors placed proportionally
    to their source frames, each segment generated at the next 4n+1 length and resampled to its span
    (first / last frames kept exactly). Consecutive segments share their boundary frame."""
    indices = list(default_indices(source_count) if indices is None else indices)
    if len(indices) != SEGMENTS + 1 or indices[0] != 0 or indices[-1] != source_count - 1:
        raise ValueError("six anchor indices must span the source clip")
    if any(a >= b for a, b in zip(indices, indices[1:])):
        raise ValueError("anchor indices must be strictly increasing")
    if segment_frames:
        positions = [i * (segment_frames - 1) for i in range(SEGMENTS + 1)]
    else:
        total = total or source_count
        positions = np.rint(np.asarray(indices) * (total - 1) / (source_count - 1)).astype(int).tolist()
    if any(b - a < 2 for a, b in zip(positions, positions[1:])):
        raise ValueError("every segment needs at least one generated frame between its anchors")
    total = positions[-1] + 1
    timeline = np.rint(np.interp(np.arange(total), positions, indices)).astype(int)
    segments = []
    for a, b, sa, sb in zip(positions, positions[1:], indices, indices[1:]):
        length = segment_frames or wan_length(b - a + 1)
        segments.append((a, b, length, np.rint(np.linspace(sa, sb, length)).astype(int)))
    return positions, timeline, segments


def resample(frames, count):
    """Keep first / last, drop frames uniformly to ``count``."""
    return frames[np.rint(np.linspace(0, len(frames) - 1, count)).astype(int)]


def frame_plan(source_count, length, indices=None):
    """Uniform segments of ``length`` frames: list of the source frames of each generated segment."""
    return [seg[3] for seg in plan_segments(source_count, indices, segment_frames=length)[2]]


def join(parts):
    """Stitch segments, dropping each later segment's duplicate boundary frame."""
    return np.concatenate([parts[0], *(part[1:] for part in parts[1:])], axis=0)


def seam_weights(radius=SEAM_RADIUS):
    """Temporal blend weights over the 2 * radius + 1 seam window: 1 at the join, 0 at the edges."""
    x = 1.0 - np.abs(np.arange(-radius, radius + 1)) / radius
    return (x * x * (3 - 2 * x)).astype(np.float32)


def seam_schedule_length(target_sigma, steps=SEAM_STEPS, scheduler=None):
    """Schedule length T whose last ``steps`` steps start nearest ``target_sigma`` for ``scheduler``
    (default: flow UniPC, shift 3, as Wan2.1-VACE)."""
    if scheduler is None:
        from diffusers import UniPCMultistepScheduler
        scheduler = UniPCMultistepScheduler(prediction_type="flow_prediction", use_flow_sigmas=True,
                                            flow_shift=3.0, solver_order=2, predict_x0=True)
    best, best_err = steps, float("inf")
    for total in range(steps, 201):
        scheduler.set_timesteps(total)
        err = abs(float(scheduler.sigmas[total - steps]) - target_sigma)
        if err < best_err:
            best, best_err = total, err
    return best


def binary_mask(mask, shape, name):
    if mask.shape != shape or not np.all((mask == 0) | (mask == 1) | (mask == 255)):
        raise ValueError(f"{name} must be a binary array with shape {shape}")
    return mask.astype(bool)


def load_inputs(args):
    with np.load(args.source_npz, allow_pickle=False) as task:
        source = task["source"]
        plate = task["clean_plate"] if "clean_plate" in task else None
    if source.shape[1:] != (HEIGHT, WIDTH, 3) or source.dtype != np.uint8:
        raise ValueError(f"source must be RGB uint8 [T,{HEIGHT},{WIDTH},3]")
    if len(source) not in (49, 81):
        raise ValueError("source must contain 49 or 81 frames")
    if args.mode == "vace" and (plate is None or plate.shape != source.shape or plate.dtype != np.uint8):
        raise ValueError("the VACE lane requires an aligned RGB uint8 clean_plate")
    shape = source.shape[:3]
    with np.load(args.regions_npz, allow_pickle=False) as regions:
        if "r3" in regions:
            r3 = binary_mask(regions["r3"], shape, "r3")
        else:
            r3 = ~binary_mask(regions["r2"], shape, "r2")
        corridor = binary_mask(regions["corridor"], shape, "corridor") if "corridor" in regions else ~r3
    if args.corridor_npz:
        with np.load(args.corridor_npz, allow_pickle=False) as bundle:
            corridor = binary_mask(bundle["mask"], shape, "corridor")
    corridor &= ~r3
    # A single-pass bundle may contain black lock frames. Only the new segment's
    # endpoints are full-frame locks, so fill those old gaps from the edit region.
    locked = ~corridor.any(axis=(1, 2))
    corridor[locked] = ~r3[locked]
    if not r3.any() or (args.mode == "vace" and not corridor.any()):
        raise ValueError("empty background or VACE corridor region")
    anchors = []
    for path in args.anchors:
        image = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if image is None or image.shape != (HEIGHT, WIDTH, 3):
            raise ValueError(f"{path} must be an aligned {WIDTH}x{HEIGHT} keyframe")
        anchors.append(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
    return source, plate, r3, corridor, anchors


def restore_background(frames, source, r3, feather):
    """Region-3 lock: source pixels in R3, feathered inward over ``feather`` px with
    ``preserve_morph_background.outside_weight`` (0 at the R3 border -> 1 inside); 0 = hard lock."""
    from preserve_morph_background import outside_weight

    out = frames.copy()
    for i, keep in enumerate(r3):
        if feather == 0:
            out[i, keep] = source[i, keep]
            continue
        weight = outside_weight(keep, feather)[keep][:, None]
        pixels = frames[i, keep] * (1.0 - weight) + source[i, keep] * weight
        out[i, keep] = np.rint(pixels).astype(np.uint8)
    return out


def compose_anchor(key, source, plate, r3, corridor, feather, composite="corridor", edge_px=6):
    """Keyframe as a segment endpoint. ``corridor``: keyframe inside the subject corridor (feathered
    ``edge_px``), clean plate elsewhere, source Region 3 -- so the endpoint background matches the
    plate-based conditioning of the generated frames (no keyframe background box at the joins).
    ``full``: the whole keyframe with only Region 3 restored."""
    if composite == "corridor" and plate is not None:
        w = np.clip(cv2.distanceTransform(corridor.astype(np.uint8), cv2.DIST_L2, 5) / edge_px, 0, 1)
        w = w * w * (3 - 2 * w)
        key = np.rint(plate * (1 - w[..., None]) + key * w[..., None]).astype(np.uint8)
    return restore_background(key[None], source[None], r3[None], feather)[0]


def vace_conditions(plate, source, r3, corridor, start, end, locked=None):
    """``locked`` [T] bool: whole-frame source locks (endpoint holds, e.g. source frames 0-4 / 45-48)."""
    guide = np.where(r3[..., None], source, plate).copy()
    generate = corridor.copy()
    generate[[0, -1]] = False
    guide[generate] = GRAY_UINT8
    guide[0], guide[-1] = start, end
    if locked is not None:
        generate[locked] = False
        guide[locked] = source[locked]
    return guide, generate.astype(np.uint8) * GENERATE_MASK


def make_pipeline(mode):
    import torch
    from diffusers import AutoencoderKLWan, WanImageToVideoPipeline, WanVACEPipeline

    if mode == "vace":
        model, revision, pipeline = VACE_MODEL, VACE_REVISION, WanVACEPipeline
    else:
        model, revision, pipeline = FLF_MODEL, FLF_REVISION, WanImageToVideoPipeline
    vae = AutoencoderKLWan.from_pretrained(
        model, revision=revision, subfolder="vae", torch_dtype=torch.float32, local_files_only=True,
    )
    pipe = pipeline.from_pretrained(
        model, revision=revision, vae=vae, torch_dtype=torch.bfloat16, local_files_only=True,
    )
    if pipe.vae.dtype != torch.float32 or pipe.transformer.dtype != torch.bfloat16:
        raise RuntimeError("expected FP32 VAE and BF16 transformer")
    pipe.enable_model_cpu_offload()
    pipe.set_progress_bar_config(disable=True)
    return pipe


def vace_kwargs(video, mask, scale):
    from PIL import Image

    # VACE input masks stay strictly binary (0 preserve / 255 generate); any feathering belongs to the
    # pixel-space composites after generation, never to the conditioning mask.
    if mask.dtype != np.uint8 or not np.isin(mask, (0, GENERATE_MASK)).all():
        raise ValueError("VACE mask must be binary {0, 255}")
    return {
        "video": [Image.fromarray(frame) for frame in video],
        "mask": [Image.fromarray(frame) for frame in mask],
        "conditioning_scale": scale,
    }


def as_rgb(result, length):
    frames = np.asarray(result.frames[0])
    if frames.shape != (length, HEIGHT, WIDTH, 3) or not np.isfinite(frames).all():
        raise ValueError(f"invalid generated video {frames.shape}")
    return np.rint(np.clip(frames, 0, 1) * 255).astype(np.uint8)


def harmonize(pipe, frames, source, r3, corridor, joins, options, scale, seed, sigma, feather_px=4):
    """SDEdit seam harmonization: for each join, the 9-frame window straddling it (4 before, 4 after)
    is VAE-encoded, re-noised to ``sigma`` (z = (1 - s) z0 + s eps) and denoised over the last
    SEAM_STEPS steps of a flow-UniPC schedule starting there, with VACE generating only window ∩
    subject corridor (R3 = source, rest = current frames). The result is blended back with a temporal
    bump (1 at the join, 0 at the window edges) times a spatially feathered mask."""
    import torch

    import latent_anchoring as la
    from run_vace_anchored import encode_clip

    original = pipe.scheduler
    total = seam_schedule_length(sigma, SEAM_STEPS, type(original).from_config(original.config))

    class SeamScheduler(type(original)):
        def set_timesteps(self, num_inference_steps, device=None, **kwargs):
            super().set_timesteps(total, device=device, **kwargs)
            self.timesteps = self.timesteps[-SEAM_STEPS:]
            self.sigmas = self.sigmas[-SEAM_STEPS - 1:]
            self.num_inference_steps = SEAM_STEPS

    pipe.scheduler = SeamScheduler.from_config(original.config)
    temporal = seam_weights()
    report = []
    try:
        for i, boundary in enumerate(joins):
            section = slice(boundary - SEAM_RADIUS, boundary + SEAM_RADIUS + 1)
            if section.start < 0 or section.stop > len(frames):
                continue
            sample = frames[section].copy()
            mask = corridor[section] & ~r3[section]
            if not mask.any():
                continue
            guide = sample.copy()
            guide[r3[section]] = source[section][r3[section]]
            guide[mask] = GRAY_UINT8
            device = pipe._execution_device
            pipe.scheduler.set_timesteps(SEAM_STEPS, device=device)
            start_sigma = float(pipe.scheduler.sigmas[0])
            latent = encode_clip(pipe, sample, device)
            generator = torch.Generator().manual_seed(seed + 1000 + i)
            noise = torch.randn(latent.shape, generator=generator).to(device)
            latent = la.noised(latent, noise, start_sigma)
            result = pipe(
                **dict(options, prompt=options["prompt"] + " Smooth continuous stride through the join.",
                       num_frames=len(sample), num_inference_steps=SEAM_STEPS, generator=generator),
                **vace_kwargs(guide, mask.astype(np.uint8) * GENERATE_MASK, scale), latents=latent,
            )
            edited = as_rgb(result, len(sample))
            for t in range(len(sample)):
                w = cv2.GaussianBlur(mask[t].astype(np.float32), (0, 0), feather_px) * mask[t] * temporal[t]
                frames[section.start + t] = np.rint(
                    sample[t] * (1 - w[..., None]) + edited[t] * w[..., None]).astype(np.uint8)
            report.append({"join": int(boundary), "window": [section.start, section.stop - 1],
                           "sigma": round(start_sigma, 4), "schedule": total, "masked_px": int(mask.sum())})
            print("seam:", json.dumps(report[-1]), flush=True)
    finally:
        pipe.scheduler = original
    return frames, report


def render(args, inputs):
    import torch
    from PIL import Image

    source, plate, r3, corridor, anchors = inputs
    positions, timeline, segments = plan_segments(len(source), args.anchor_indices, args.total_frames,
                                                  args.segment_frames)
    options = {
        "prompt": args.prompt,
        "height": HEIGHT,
        "width": WIDTH,
        "num_inference_steps": args.steps,
        "guidance_scale": args.cfg,
        "output_type": "np",
    }
    if args.negative_prompt:
        options["negative_prompt"] = args.negative_prompt
    torch.cuda.reset_peak_memory_stats()
    pipe = make_pipeline(args.mode)
    parts = []
    for i, (first, last, length, src) in enumerate(segments):
        start, end = [
            compose_anchor(anchors[j], source[p], None if plate is None else plate[p], r3[p], corridor[p],
                           args.feather, args.anchor_composite)
            for j, p in ((i, src[0]), (i + 1, src[-1]))
        ]
        locked = None
        if args.endpoint_locks:
            head, tail = args.endpoint_locks
            locked = (src <= head) | (src >= tail)
            start = source[src[0]] if src[0] <= head else start
            end = source[src[-1]] if src[-1] >= tail else end
        if args.mode == "vace":
            video, mask = vace_conditions(plate[src], source[src], r3[src], corridor[src], start, end, locked)
            conditioning = vace_kwargs(video, mask, args.conditioning_scale)
        else:
            conditioning = {"image": Image.fromarray(start), "last_image": Image.fromarray(end)}
        print(f"segment {i + 1}/{SEGMENTS} out {first}..{last} source {src[0]}..{src[-1]} generated {length}",
              flush=True)
        result = pipe(
            **dict(options, prompt=f"{args.prompt} {SEGMENT_GUIDANCE[i]}",
                   num_frames=length, generator=torch.Generator().manual_seed(args.seed + i)),
            **conditioning,
        )
        clip = as_rgb(result, length)
        clip[0], clip[-1] = start, end  # exact anchors at the joins
        if locked is not None:
            clip[locked] = source[src[locked]]
        parts.append(resample(clip, last - first + 1))
    frames = join(parts)
    if len(frames) != len(timeline):
        raise RuntimeError("stitched length does not match the timeline")
    if args.endpoint_locks:
        held = (timeline <= args.endpoint_locks[0]) | (timeline >= args.endpoint_locks[1])
        frames[held] = source[timeline[held]]
    seams = []
    if args.seam_harmonize:
        if args.mode == "flf2v":
            del pipe
            gc.collect()
            torch.cuda.empty_cache()
            pipe = make_pipeline("vace")
        frames, seams = harmonize(
            pipe, frames, source[timeline], r3[timeline], corridor[timeline], positions[1:-1],
            options, args.conditioning_scale, args.seed, args.seam_sigma,
        )
    preserved = restore_background(frames, source[timeline], r3[timeline], args.feather)
    torch.cuda.synchronize()
    plan = {"positions": positions, "segments": [[a, b, n] for a, b, n, _ in segments], "seams": seams}
    return frames, preserved, timeline, plan, torch.cuda.max_memory_reserved() / 1024**3


def write_mp4(output, frames, log):
    with NamedTemporaryFile(suffix=".mp4", dir=output.parent, delete=False) as tmp:
        temporary = Path(tmp.name)
    try:
        subprocess.run(
            ["ffmpeg", "-loglevel", "error", "-y", "-f", "rawvideo",
             "-pix_fmt", "rgb24", "-s", f"{WIDTH}x{HEIGHT}", "-r", str(FPS),
             "-i", "-", "-c:v", "libx264", "-crf", "12", "-pix_fmt", "yuv420p", str(temporary)],
            input=frames.tobytes(), stdout=log, stderr=log, check=True,
        )
        os.replace(temporary, output)
    finally:
        temporary.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--mode", choices=("flf2v", "vace"), required=True)
    parser.add_argument("--anchors", nargs=6, type=Path, required=True, help="k0..k5 PNGs (832x480).")
    parser.add_argument("--source-npz", type=Path, required=True)
    parser.add_argument("--regions-npz", type=Path, required=True, help="Aligned r3 or r2 masks, optionally corridor.")
    parser.add_argument("--corridor-npz", type=Path, help="Optional T-v2 conditioning bundle containing mask.")
    parser.add_argument("--out-mp4", type=Path, required=True)
    parser.add_argument("--anchor-indices", nargs=6, type=int, help="Source times for k0 through k5.")
    parser.add_argument("--total-frames", type=int, help="Output length 4n+1 (default: source length, 49 or 81); "
                        "anchors are placed proportionally to --anchor-indices.")
    parser.add_argument("--segment-frames", type=int, choices=(17, 25),
                        help="Uniform segments instead (total 81 / 121 frames, source timing stretched).")
    parser.add_argument("--anchor-composite", choices=("corridor", "full"), default="corridor",
                        help="Keyframe endpoints: subject corridor over the clean plate (default) or the full keyframe.")
    parser.add_argument("--seam-sigma", type=float, default=0.5, help="Seam re-noise level (flow sigma).")
    parser.add_argument("--negative-prompt", default=None)
    parser.add_argument("--conditioning-scale", type=float, default=0.85)
    parser.add_argument("--seam-harmonize", action="store_true")
    parser.add_argument("--feather", type=int, default=18, help="R3 boundary feather in pixels. Zero is a hard lock.")
    parser.add_argument("--prompt", default=DEFAULT_PROMPT)
    parser.add_argument("--steps", type=int, choices=range(1, 51), metavar="1..50", default=40)
    parser.add_argument("--cfg", type=float, default=5.5)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--gpu", type=int, choices=range(8), required=True)
    parser.add_argument("--endpoint-locks", type=int, nargs=2, metavar=("HEAD", "TAIL"),
                        help="Hold whole source frames <= HEAD and >= TAIL (e.g. 4 45 = 0-4 and 45-48) in the "
                             "first / last segments' VACE conditioning and in the output.")
    args = parser.parse_args()
    if args.total_frames is not None and (args.total_frames < 17 or (args.total_frames - 1) % 4):
        parser.error("--total-frames must be 4n+1 >= 17")
    if args.total_frames and args.segment_frames:
        parser.error("--total-frames and --segment-frames are exclusive")
    if not 0.05 <= args.seam_sigma <= 0.95:
        parser.error("--seam-sigma must be in [0.05, 0.95]")
    if not 0 <= args.feather <= 64 or not 0 <= args.seed < 2**32:
        parser.error("feather must be 0..64 and seed must be 0..4294967295")
    if not (0.0 < args.conditioning_scale <= 1.0 and 1.0 <= args.cfg <= 10.0 and args.prompt.strip()):
        parser.error("invalid conditioning scale, CFG or prompt")
    if os.environ.get("CUDA_VISIBLE_DEVICES") != str(args.gpu) or os.environ.get("HF_HUB_OFFLINE") != "1":
        parser.error(f"source scripts/env_gpu.sh {args.gpu} first")
    output = args.out_mp4.resolve()
    if not output.is_relative_to(WORK_ROOT) or output.suffix.lower() != ".mp4":
        parser.error(f"MP4 output must be under {WORK_ROOT}")
    if shutil.disk_usage(WORK_ROOT).free < 80 * 1024**3:
        parser.error("the data filesystem has less than 80 GiB free")

    start = monotonic()
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.with_suffix(".mp4.log").open("w", encoding="utf-8") as log:
        with redirect_stdout(log), redirect_stderr(log):
            try:
                inputs = load_inputs(args)
                raw, frames, timeline, plan, vram = render(args, inputs)
                raw_path = output.with_name(output.stem + "_raw.mp4")
                write_mp4(raw_path, raw, log)
                write_mp4(output, frames, log)
                output.with_name(output.stem + "_timeline.json").write_text(json.dumps({
                    "source_frames": timeline.tolist(),
                    "joins": plan["positions"][1:-1],
                    "anchor_positions": plan["positions"],
                    "segments_first_last_generated": plan["segments"],
                    "seam_harmonized": args.seam_harmonize,
                    "seams": plan["seams"],
                }) + "\n", encoding="utf-8")
            except Exception:
                traceback.print_exc(file=log)
                result = {"error": "render_failed"}
            else:
                result = {"mp4": str(output), "raw": str(raw_path), "frames": len(frames), "fps": FPS,
                          "sec": round(monotonic() - start, 1), "vram_gb": round(vram, 1)}
    print(json.dumps(result, separators=(",", ":")))
    return int("error" in result)


if __name__ == "__main__":
    raise SystemExit(main())
