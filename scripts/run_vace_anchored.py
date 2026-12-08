#!/usr/bin/env python3
"""Wan2.1-VACE render with diffusion-time source/target latent anchoring (Track A Prototype P).

Reuses the WanVACEPipeline components exactly as ``run_vace.py`` (FP32 VAE, BF16 DiT, model CPU
offload) and swaps in ``AnchoredUniPCMultistepScheduler`` (see ``latent_anchoring.py`` for the
math, the verified rectified-flow parameterization and how projection interacts with UniPC's
multistep corrector). One shared noise eps (seeded) is both the initial latent and the noise of
every noised anchor.

Anchors: ``--anchor_h`` (source runner clip; default: the task's source frames) and
``--anchor_a`` (A_best MP4), 49 or 81 frames at 832 x 480, resized to ``--width`` x
``--height`` (``load_inputs``; 1280x720 for the Wave 4 heroes, a 2.6% horizontal stretch), VAE-encoded (mode) and normalized with the
VAE's latents_mean / latents_std exactly as the pipeline does for conditioning latents.

Schedule: ``--schedule p_forward | p_roundtrip | p_roundtrip_asym`` (subject clocks in
``latent_anchoring.CURVES``, resampled to the clip's (frames - 1) / 4 + 1 slots) or ``p_endpoints``
(= ``--p_mode bg_end``: lambda on Region 3 for every slot + whole-frame source on endpoint slots 0-1
and the last two; subject lambda 0 on transition slots).
Region maps come from ``--regions`` (regions.npz ``r2`` = R1+2), reduced to the latent grid.

Q (``--part_clocks q``): per-part clocks. Runner part masks = the task's Stage 1 SAM 2
head / torso / limbs (limbs split at the hip into arms -> torso clock and legs); animal part masks
= geometric correspondence inside the animal anchor's silhouette (front cap = head, below the
belly line = legs, rest = torso; see ``latent_anchoring.animal_part_masks``). Masks are reduced to
the latent grid (cell/slot coverage), Gaussian-feathered (sigma 1.5 latent px) and slot-shifted by
``Q_OFFSETS`` (head -1, torso 0, legs +1).

J (``--xattn_blend j``): cross-attention output blending between ``--prompt_h`` and ``--prompt_a``
per latent slot. ``--xattn_blend j3`` additionally uses ``--prompt_m`` for a single-body hybrid
(weights ``latent_anchoring.three_way_slot_weights``; ``--xattn_weights`` overrides per slot).

``--dry_run DIR`` builds the schedule and writes part-clock debug images without loading the model.
Writes <out_mp4>.log, <out_mp4 stem>_anchor_trace.json and a final JSON line like run_vace.py.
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

from morph_study_contract import FPS, FRAMES, GENERATE_MASK, GRAY_UINT8, HEIGHT, PRESERVE_MASK, WIDTH, emit_error
from morph_study_render import VACE_MODEL, VACE_REVISION
from run_vace import build_parser as vace_parser, settings as vace_settings

TASK = Path("/data/backups/rganapa/Sebastian/morph_runs/inputs_mirror/repo/data/study/"
            "replacement-beach-panther/task.npz")


def build_parser():
    parser = vace_parser()
    p = parser.add_argument_group("latent anchoring (Prototype P)")
    p.add_argument("--regions", required=True, help="regions.npz with r2 (R1+2), one mask per frame.")
    p.add_argument("--anchor_h", default=None, help="Human/source anchor MP4 (default: task source frames).")
    p.add_argument("--anchor_a", help="Animal anchor MP4. Optional for p_endpoints.")
    p.add_argument("--task", default=str(TASK), help="task.npz (source frames, clean plate, SAM 2 part masks).")
    p.add_argument("--schedule", choices=("p_forward", "p_roundtrip", "p_roundtrip_asym", "p_endpoints"),
                   default="p_forward")
    p.add_argument("--p_mode", choices=("schedule", "bg_end"), default="schedule",
                   help="bg_end = BG/end-only P: alias for --schedule p_endpoints (lambda on Region 3 for all "
                        "slots + whole-frame source on endpoint slots 0-1 and the last 2; subject lambda 0 elsewhere).")
    p.add_argument("--endpoint_weights", help="p_endpoints: comma list, one [0, 1] weight per latent slot for "
                   "the whole-frame source term (default 1 on the first two and last two slots). 49 f symmetric "
                   "holds: 1,1,0,0,0,0,0,0,0,0,0,0,1 (frames 0-4 and 45-48 only).")
    p.add_argument("--max_lambda", type=float, default=0.85, help="Peak lambda (spec curves scale with it).")
    p.add_argument("--free_tail", type=float, help="gamma free-tail fraction (0 for p_endpoints, 0.2 otherwise).")
    p.add_argument("--gamma_regions", choices=("r3", "all"), default="r3",
                   help="Which terms gamma gates: r3 (spec) or all terms.")
    p.add_argument("--free_mode", choices=("ramp", "hard"), default="ramp",
                   help="gamma over the free tail: linear ramp to 0, or hard 0 (fully unanchored).")
    p.add_argument("--part_clocks", choices=("none", "q"), default="none", help="Q async body-part clocks.")
    p.add_argument("--animal_facing", choices=("right", "left"), default="right")
    p.add_argument("--animal_fg_threshold", type=int, default=45, help="Q: |anchor - plate| silhouette threshold.")
    p.add_argument("--xattn_blend", choices=("none", "j", "j3"), default="none",
                   help="Two-condition (j) or three-condition (j3) cross-attention output blending.")
    p.add_argument("--prompt_h", help="J: human text condition.")
    p.add_argument("--prompt_m", help="J3: single-body anatomical intermediate text condition.")
    p.add_argument("--prompt_a", help="J: animal text condition.")
    p.add_argument("--prompt_m_return", help="J3: separate intermediate condition for the return window: the w_m "
                   "share of slots >= --m_return_from_slot goes to this prompt (4th condition).")
    p.add_argument("--m_return_from_slot", type=int, default=9,
                   help="First latent slot of the return window for --prompt_m_return (49 f: 9 = f33).")
    p.add_argument("--xattn_weights", help="J/J3 per-slot weight override: JSON file or inline JSON rows "
                   "([w_h, w_a] / [w_h, w_m, w_a]); other slot counts are resampled, rows renormalized.")
    p.add_argument("--prompt_override", help="Use this prompt instead of the bundle's (e.g. M choreography).")
    p.add_argument("--dry_run", help="Write schedule / part-clock debug images to this dir and exit.")
    return parser


def anchoring_settings(args):
    return {"regions": args.regions, "anchor_h": args.anchor_h or f"{args.task}:source", "anchor_a": args.anchor_a,
            "schedule": args.schedule, "max_lambda": args.max_lambda, "free_tail": args.free_tail,
            "gamma_regions": args.gamma_regions, "xattn_blend": args.xattn_blend, "free_mode": args.free_mode,
            "part_clocks": args.part_clocks, "task": args.task, "animal_facing": args.animal_facing,
            "animal_fg_threshold": args.animal_fg_threshold,
            "prompt_h": args.prompt_h, "prompt_a": args.prompt_a, "prompt_m": args.prompt_m,
            "prompt_override": args.prompt_override, "num_frames": args.num_frames,
            "p_mode": args.p_mode, "xattn_weights": args.xattn_weights,
            "endpoint_weights": getattr(args, "endpoint_weights", None),
            "prompt_m_return": getattr(args, "prompt_m_return", None),
            "m_return_from_slot": getattr(args, "m_return_from_slot", None)}


def build_schedule(args, anchor_a_frames, task, r2):
    """-> (AnchorSchedule, debug dict). ``task`` is the loaded task.npz dict, ``r2`` the R1+2 pixel mask,
    all at the render size (see ``load_inputs``)."""
    import numpy as np
    import latent_anchoring as la

    r12 = la.latent_region(r2)
    if args.schedule == "p_endpoints":
        spec = getattr(args, "endpoint_weights", None)
        weights = [float(v) for v in spec.split(",")] if spec else None
        return la.endpoint_background_schedule(r12, args.max_lambda, args.free_tail, args.gamma_regions,
                                               args.free_mode, weights), {"r12": r12}
    if args.schedule == "p_forward" and args.part_clocks == "none" and len(r12) == la.SLOTS:
        return la.prototype_p_forward(r12, args.max_lambda, args.free_tail, args.gamma_regions), {"r12": r12}
    h_curve, a_curve = la.CURVES[args.schedule]
    if len(h_curve) != len(r12):
        slots = np.linspace(0, len(h_curve) - 1, len(r12))
        h_curve, a_curve = (np.interp(slots, np.arange(len(c)), c) for c in (h_curve, a_curve))
    h_parts = a_parts = None
    debug = {"r12": r12}
    if args.part_clocks == "q":
        from build_beach_bundle import animal_fg
        rp = la.runner_part_masks(task["head"], task["torso"], task["limbs"])
        ap = la.animal_part_masks(animal_fg(anchor_a_frames, task["clean_plate"], args.animal_fg_threshold),
                                  args.animal_facing)
        h_parts = {k: la.latent_region(v, "mean") for k, v in rp.items()}
        a_parts = {k: la.latent_region(v, "mean") for k, v in ap.items()}
        debug.update(runner_px=rp, animal_px=ap)
    sched = la.clock_schedule(r12, h_curve, a_curve, h_parts, a_parts, la.Q_OFFSETS if h_parts else None,
                              args.max_lambda, args.free_tail, args.gamma_regions, args.free_mode)
    return sched, debug


def write_part_clocks(sched, debug, src, anchor_a, out_dir, steps):
    """Debug images: per-slot lambda maps (step 0) over the slot's middle frame + per-part clock plot."""
    import cv2
    import numpy as np
    import latent_anchoring as la
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    lam = sched.lambdas(0, steps)
    slots = len(lam["H"])
    anchors = {"H": (src, (255, 60, 60)), "A": (anchor_a, (60, 255, 60))}
    tiles = []
    for s in range(slots):
        f = la.slot_frames(s)[len(la.slot_frames(s)) // 2]
        row = []
        for key in lam:
            frames, color = anchors[key]
            m = cv2.resize(lam[key][s], (frames.shape[2], frames.shape[1]), interpolation=cv2.INTER_NEAREST)
            im = (frames[f].astype(np.float32) * 0.45 + m[..., None] * np.array(color) * 0.55).clip(0, 255)
            im = cv2.resize(im.astype(np.uint8), (277, 160), interpolation=cv2.INTER_AREA)
            cv2.putText(im, f"s{s} f{f} l{key} max {lam[key][s].max():.2f}", (4, 16), cv2.FONT_HERSHEY_SIMPLEX,
                        0.45, (255, 255, 255), 1)
            row.append(im)
        tiles.append(np.concatenate(row, 0))
    columns = 7
    tiles.extend([np.zeros_like(tiles[0])] * (-len(tiles) % columns))
    grid = [np.concatenate(tiles[start:start + columns], 1) for start in range(0, len(tiles), columns)]
    cv2.imwrite(str(out_dir / "lambda_maps_per_slot.jpg"), cv2.cvtColor(np.concatenate(grid, 0), cv2.COLOR_RGB2BGR),
                [cv2.IMWRITE_JPEG_QUALITY, 88])
    stats = {}
    if "runner_px" in debug:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, axes = plt.subplots(1, 2, figsize=(12, 3.6), sharey=True)
        for ax, key, px in ((axes[0], "H", debug["runner_px"]), (axes[1], "A", debug["animal_px"])):
            for part, color in (("head", "#c0392b"), ("torso", "#2e86c1"), ("legs", "#7d3c98")):
                region = la.latent_region(px[part], "mean") > 0.5
                curve = [float(lam[key][s][region[s]].mean()) if region[s].any() else np.nan for s in range(slots)]
                stats[f"{key}_{part}"] = [None if np.isnan(c) else round(c, 3) for c in curve]
                ax.plot(range(slots), curve, "o-", color=color, label=part)
            ax.set_title(f"lambda_{key} (step 0) mean over part core cells")
            ax.set_xlabel("latent slot")
            ax.set_xticks(range(slots))
            ax.grid(alpha=0.3)
            ax.legend()
        fig.tight_layout()
        fig.savefig(out_dir / "part_clock_curves.png", dpi=110)
        plt.close(fig)
        for name, px, frames in (("runner", debug["runner_px"], src), ("animal", debug["animal_px"], anchor_a)):
            sheet = []
            for f in np.rint(np.array([0, 12, 20, 24, 28, 36, 48]) * (len(frames) - 1) / 48).astype(int):
                im = frames[f].copy()
                for part, c in (("head", (255, 0, 0)), ("torso", (0, 200, 0)), ("legs", (0, 80, 255))):
                    im[px[part][f]] = (im[px[part][f]] * 0.4 + np.array(c) * 0.6).astype(np.uint8)
                sheet.append(cv2.resize(im, (277, 160), interpolation=cv2.INTER_AREA))
            cv2.imwrite(str(out_dir / f"part_masks_{name}.jpg"), cv2.cvtColor(np.concatenate(sheet, 1),
                        cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 88])
    (out_dir / "part_clocks.json").write_text(json.dumps({"slot_profile_step0": sched.slot_profile(0, steps),
                                                          "part_core_mean_lambda_step0": stats}, indent=1))
    return stats


def read_clip(path, frame_count=FRAMES):
    import cv2
    import numpy as np
    cap = cv2.VideoCapture(str(path))
    frames = []
    try:
        while len(frames) <= frame_count:
            ok, f = cap.read()
            if not ok:
                break
            if f.shape != (HEIGHT, WIDTH, 3):
                raise ValueError(f"{path}: anchor frames must be {WIDTH}x{HEIGHT}")
            frames.append(cv2.cvtColor(f, cv2.COLOR_BGR2RGB))
    finally:
        cap.release()
    if len(frames) != frame_count:
        raise ValueError(f"{path}: expected {frame_count} frames, got {len(frames)}")
    return np.stack(frames)


def resize_frames(frames, size, kind):
    """[N, H, W(, 3)] -> size (w, h). kind 'rgb' = LANCZOS uint8, 'mask' = NEAREST (bool / uint8 kept)."""
    import cv2
    import numpy as np
    if frames.shape[2] == size[0] and frames.shape[1] == size[1]:
        return frames
    interp = cv2.INTER_LANCZOS4 if kind == "rgb" else cv2.INTER_NEAREST
    src = frames.astype(np.uint8)
    out = np.stack([cv2.resize(f, size, interpolation=interp) for f in src])
    return out.astype(bool) if frames.dtype == bool else out


def load_inputs(args):
    """Bundle, task (source / clean plate / SAM 2 parts), R1+2, animal anchor and human anchor, all read at
    the native 832x480 and resized together to --width x --height (RGB LANCZOS, masks NEAREST). The VACE
    invariant (mask 0 preserve / 255 generate, RGB under 255 == 128) is re-imposed and asserted at the
    render size."""
    import numpy as np

    size = (args.width, args.height)
    with np.load(args.bundle, allow_pickle=False) as bundle:
        video, mask = bundle["video"], bundle["mask"]
        metadata = json.loads(bundle["metadata"].item())
    args.num_frames = len(video)
    rgb_shape = (args.num_frames, HEIGHT, WIDTH, 3)
    if (args.num_frames < 17 or (args.num_frames - 1) % 4 or video.shape != rgb_shape
            or video.dtype != np.uint8):
        raise ValueError(f"expected uint8 conditioning RGB at 4n+1 (>= 17, e.g. 49 / 81) x {HEIGHT} x {WIDTH} x 3")
    mask_shape = rgb_shape[:-1]
    if mask.shape != mask_shape or mask.dtype != np.uint8:
        raise ValueError("conditioning mask shape or dtype mismatch")
    generating = mask == GENERATE_MASK
    if np.any(~generating & (mask != PRESERVE_MASK)):
        raise ValueError("mask must be 0 preserve / 255 generate")
    if np.any(video[generating] != GRAY_UINT8):
        raise ValueError("RGB under generate mask must be 128")
    del generating
    if metadata["fps"] != FPS or not metadata["prompt"].strip():
        raise ValueError("invalid bundle metadata")

    task_keys = ("source", "clean_plate", "head", "torso", "limbs") if args.part_clocks == "q" else ("source",)
    with np.load(args.task, allow_pickle=False) as t:
        task = {k: t[k] for k in task_keys}
    for name, frames in task.items():
        expected = rgb_shape if name in ("source", "clean_plate") else mask_shape
        if frames.shape != expected:
            raise ValueError(f"task {name}: expected {expected}, got {frames.shape}")
    with np.load(args.regions, allow_pickle=False) as z:
        r2 = z["r2"].astype(bool)
        if r2.shape != mask_shape:
            raise ValueError(f"region mask: expected {mask_shape}, got {r2.shape}")
        if args.schedule == "p_endpoints" and "r3" in z:
            r3 = z["r3"].astype(bool)
            if r3.shape != mask_shape or np.any(r3 & r2):
                raise ValueError("explicit R3 mask must align with and be disjoint from R1+2")
            r2 = ~r3  # Unclassified pixels also remain unanchored.
    anchor_a = resize_frames(read_clip(args.anchor_a, args.num_frames), size, "rgb") if args.anchor_a else None
    mask, r2 = resize_frames(mask, size, "mask"), resize_frames(r2, size, "mask")
    task = {k: resize_frames(v, size, "rgb" if v.ndim == 4 else "mask") for k, v in task.items()}
    src = (resize_frames(read_clip(args.anchor_h, args.num_frames), size, "rgb")
           if args.anchor_h else task["source"])
    video = resize_frames(video, size, "rgb")
    video[mask == GENERATE_MASK] = GRAY_UINT8
    assert mask.shape == video.shape[:3] == r2.shape
    return {"video": video, "mask": mask, "metadata": metadata, "task": task, "r2": r2, "anchor_a": anchor_a,
            "src": src, "mask_generate_pct": round(100 * float((mask == 255).mean()), 3)}


def encode_clip(pipe, frames, device):
    """Encode RGB frames as normalized float32 latents using the pipeline convention."""
    import torch
    from PIL import Image
    vid = pipe.video_processor.preprocess_video([Image.fromarray(f) for f in frames], frames.shape[1], frames.shape[2])
    vid = vid.to(device=device, dtype=pipe.vae.dtype)
    mean = torch.tensor(pipe.vae.config.latents_mean, device=device, dtype=torch.float32).view(1, -1, 1, 1, 1)
    inv_std = 1.0 / torch.tensor(pipe.vae.config.latents_std, device=device, dtype=torch.float32).view(1, -1, 1, 1, 1)
    with torch.no_grad():
        z = pipe.vae.encode(vid).latent_dist.mode()
    return ((z.float() - mean) * inv_std).contiguous()


def attention_weights(args, slots):
    import numpy as np

    w = _attention_weights(args, slots)
    if args.xattn_blend == "j3" and getattr(args, "prompt_m_return", None):
        w = split_return_intermediate(w, args.m_return_from_slot)
    return w


def split_return_intermediate(w, from_slot):
    """[h, m, a] rows -> [h, m_out, a, m_ret]: the w_m share of slots >= from_slot moves to column 3."""
    import numpy as np

    w = np.asarray(w, np.float32)
    ret = np.arange(len(w)) >= from_slot
    out = np.concatenate([w, np.zeros((len(w), 1), np.float32)], 1)
    out[ret, 3] = out[ret, 1]
    out[ret, 1] = 0.0
    return out


def _attention_weights(args, slots):
    import numpy as np
    import latent_anchoring as la

    if args.xattn_weights:
        return la.load_slot_weights(args.xattn_weights, slots, 3 if args.xattn_blend == "j3" else 2)
    if args.xattn_blend == "j3":
        return la.three_way_slot_weights(slots)
    schedule = "p_roundtrip" if args.schedule == "p_endpoints" else args.schedule
    weights = la.slot_blend_weights(*la.CURVES[schedule])
    if slots != len(weights):
        weights = np.interp(np.linspace(0, len(weights) - 1, slots), np.arange(len(weights)), weights)
    return np.asarray(weights, np.float32)


def render(args, output):
    import torch
    from diffusers import AutoencoderKLWan, UniPCMultistepScheduler, WanVACEPipeline
    from diffusers.utils import export_to_video
    from PIL import Image

    import latent_anchoring as la

    inp = load_inputs(args)
    video, mask, metadata, task, src = inp["video"], inp["mask"], inp["metadata"], inp["task"], inp["src"]
    anchor_a_frames = inp["anchor_a"]
    print("inputs:", json.dumps({"size": [args.width, args.height], "mask_ok_generate_pct": inp["mask_generate_pct"]}),
          flush=True)
    schedule, debug = build_schedule(args, anchor_a_frames, task, inp["r2"])
    write_part_clocks(schedule, debug, src, anchor_a_frames, Path(args.out_mp4).parent / "part_clocks", args.steps)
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

    clips = {"H": src, "A": anchor_a_frames}
    anchors = {name: encode_clip(pipe, clips[name], device) for name in schedule.anchors}
    pipe.vae.to("cpu")
    torch.cuda.empty_cache()
    slots = la.latent_slots(args.num_frames)
    shape = (1, pipe.transformer.config.in_channels, slots, args.height // 8, args.width // 8)
    for name, latent in anchors.items():
        if latent.shape != shape:
            raise ValueError(f"{name} anchor latents {tuple(latent.shape)} != {shape}")
    seed = args.seed if args.seed is not None else 0
    eps = torch.randn(shape, generator=torch.Generator().manual_seed(seed), dtype=torch.float32).to(device)
    projector = la.LatentProjector(schedule, anchors, eps, args.steps)
    pipe.scheduler.projector = projector

    prompt = args.prompt_override or metadata["prompt"]
    options = {
        "prompt": prompt, "height": args.height, "width": args.width, "num_inference_steps": args.steps,
        "guidance_scale": args.cfg, "conditioning_scale": args.conditioning_scale,
        "generator": torch.Generator().manual_seed(seed), "output_type": "np",
        "video": [Image.fromarray(f) for f in video], "mask": [Image.fromarray(m) for m in mask],
        "num_frames": args.num_frames, "latents": eps.clone(),
    }
    if args.negative_prompt is not None:
        options["negative_prompt"] = args.negative_prompt
    blend = None
    weights = None
    if args.xattn_blend != "none":
        weights = attention_weights(args, slots)
        prompts = {"human": args.prompt_h, "animal": args.prompt_a}
        if args.xattn_blend == "j3":
            prompts = {"human": args.prompt_h, "intermediate": args.prompt_m, "animal": args.prompt_a}
            if getattr(args, "prompt_m_return", None):
                prompts["intermediate_return"] = args.prompt_m_return
        with torch.no_grad():
            e_h, e_n = pipe.encode_prompt(args.prompt_h, args.negative_prompt or "", do_classifier_free_guidance=True,
                                          max_sequence_length=512, device=device)
            embeddings = [e_h]
            for text in list(prompts.values())[1:]:
                embedding, _ = pipe.encode_prompt(text, None, do_classifier_free_guidance=False,
                                                  max_sequence_length=512, device=device)
                embeddings.append(embedding)
        blend = la.install_cross_attention_blend(pipe.transformer, weights, text_len=e_h.shape[1])
        options.pop("prompt")
        options.pop("negative_prompt", None)
        options["prompt_embeds"] = torch.cat(embeddings, 1)
        options["negative_prompt_embeds"] = torch.cat([e_n] * len(embeddings), 1)
        print(f"{args.xattn_blend} slot weights:", json.dumps(weights.round(4).tolist()), flush=True)
    print("prompt:", prompt if blend is None else prompts, flush=True)
    torch.cuda.reset_peak_memory_stats()
    frames = pipe(**options).frames[0]
    if frames.shape != (args.num_frames, args.height, args.width, 3):
        raise ValueError(f"unexpected output shape {frames.shape}")
    export_to_video(frames, str(output), fps=FPS)
    if blend is not None:
        print("J blended attn2 calls:", blend.calls, flush=True)
        if blend.calls == 0:
            raise RuntimeError("J processor never blended")
    trace_path = Path(args.out_mp4).with_name(Path(args.out_mp4).stem + "_anchor_trace.json")
    trace_path.write_text(json.dumps({"settings": anchoring_settings(args),
                                      "attention_weights": weights.tolist() if weights is not None else None,
                                      "slot_profile_step0": schedule.slot_profile(0, args.steps),
                                      "trace": projector.trace}, indent=1))
    torch.cuda.synchronize()
    return torch.cuda.max_memory_reserved() / 1024 ** 3


def main():
    parser = build_parser()
    args = parser.parse_args()
    if args.p_mode == "bg_end":
        args.schedule = "p_endpoints"
    if args.teacache:
        parser.error("anchored renders run without TeaCache")
    if args.reference_image is not None:
        parser.error("Prototype P is reference-free")
    if abs(args.width / args.height - WIDTH / HEIGHT) > 0.05:
        parser.error("anchored renders keep the 832x480 aspect (within 5%) at multiples of 16")
    if args.xattn_blend != "none" and not (args.prompt_h and args.prompt_a):
        parser.error("attention blending needs --prompt_h and --prompt_a")
    if args.xattn_blend == "j3" and not args.prompt_m:
        parser.error("j3 also needs --prompt_m")
    if args.xattn_weights and args.xattn_blend == "none":
        parser.error("--xattn_weights needs --xattn_blend j or j3")
    if args.schedule != "p_endpoints" and args.anchor_a is None:
        parser.error("--anchor_a is required for subject anchoring schedules")
    if args.schedule == "p_endpoints" and args.part_clocks != "none":
        parser.error("p_endpoints leaves the subject transition free of part clocks")
    if args.free_tail is None:
        args.free_tail = 0.0 if args.schedule == "p_endpoints" else 0.2
    if not (0.0 <= args.max_lambda <= 1.0 and 0.0 <= args.free_tail <= 1.0):
        parser.error("max_lambda and free_tail must be in [0, 1]")
    if args.dry_run:
        inp = load_inputs(args)
        a, src = inp["anchor_a"], inp["src"]
        sched, debug = build_schedule(args, a, inp["task"], inp["r2"])
        stats = write_part_clocks(sched, debug, src, a, args.dry_run, args.steps)
        if args.xattn_blend != "none":
            weights = attention_weights(args, len(sched.terms[0].curve))
            weight_path = Path(args.dry_run) / "attention_weights.json"
            weight_path.write_text(json.dumps(weights.tolist()) + "\n")
        print(json.dumps({"dry_run": args.dry_run, "size": [args.width, args.height], "frames": args.num_frames,
                          "mask_ok_generate_pct": inp["mask_generate_pct"], "slot_profile_step0": sched.slot_profile(0, args.steps),
                          "part_core": stats}))
        return 0
    for p in (args.bundle, args.regions, args.anchor_a, args.anchor_h, args.task):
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
