#!/usr/bin/env python3
"""Build a lossless mask bundle from the clean source clip and animal anchors.

Optional mask post-processing (all off by default; defaults reproduce the
original bundle bit-for-bit):

* --vae_align {off,check,snap}: Wan2.1-VACE's VAE encodes frame 0 alone and
  then 4-frame chunks 1-4, 5-8, ..., 45-48. A lock that starts or ends inside a
  chunk causes a visible snap. 'check' fails (JSON error, exit 1) when the
  endpoint locks or the midpoint lock split a chunk; 'snap' shrinks each lock
  to the chunk-aligned frames it fully covers (0:5 -> 0:4, 43:48 -> 45:48) and,
  if that leaves nothing, grows it to the chunks it touches (22:26 -> 21:28).
  Sparse keyframes (--sparse_lock_frames) are deliberate single-frame locks and
  are only reported, never checked or snapped.
* --erode_locked_px N: on animal (anchor) frames, shrink the locked region by
  N px: the generate region is dilated by N px and an N px band straddling the
  pasted animal cutout edge is unlocked, so VACE can repaint the seam.
* --stagger_unlock FIRST-LAST: over these frames the locked anchor animal is
  released progressively: head + front paws, then torso, then hind legs.
  task.npz stores no skeleton keypoints (the Stage 4 skeleton-geodesic tau
  cannot be recomputed here), so the order uses the stored head/torso/limbs
  part masks, splitting limbs into front/hind by projecting onto the actor's
  travel direction (foreground-centroid displacement over the clip). Animal
  cutout pixels outside the human part masks fall back to a pure front->back
  spatial split into thirds along that direction.
* --sparse_lock_frames "17,21,25,28": lock the anchor only on these frames
  instead of the solid --mid_lock block; frames in between are generated.
"""

import argparse
import json
from pathlib import Path
import re

from morph_study_contract import (
    ENDPOINT_LOCKS,
    FRAMES,
    MID_LOCK,
    StudyParser,
    emit_error,
    frame_range,
    nonnegative_int,
)

VAE_ALIGN_MODES = ("off", "check", "snap")


# --- VAE chunk alignment ----------------------------------------------------

def vae_chunk(frame):
    """Index of the VAE latent chunk holding `frame` (0 -> 0, 1-4 -> 1, ...)."""
    return 0 if frame == 0 else (frame + 3) // 4


def vae_chunk_bounds(chunk):
    return (0, 0) if chunk == 0 else (4 * chunk - 3, 4 * chunk)


def vae_aligned(first, last):
    return (first == 0 or first % 4 == 1) and last % 4 == 0


def vae_snap(first, last):
    """Shrink to fully covered chunks; if none, grow to the chunks touched."""
    start = first if first == 0 or first % 4 == 1 else first + (1 - first) % 4
    end = last - last % 4
    if start <= end:
        return start, end
    return vae_chunk_bounds(vae_chunk(first))[0], vae_chunk_bounds(vae_chunk(last))[1]


def split_chunk_frames(frames):
    """Keyframes that lock only part of their VAE chunk."""
    return [f for f in frames if f != 0]


# --- argument parsers -------------------------------------------------------

def dash_range(value):
    return frame_range(value.replace("-", ":", 1))


def frame_list(value):
    try:
        frames = sorted({int(item) for item in value.split(",") if item.strip()})
    except ValueError as exc:
        raise argparse.ArgumentTypeError("expected comma-separated frame indices") from exc
    if not frames or not 0 <= frames[0] <= frames[-1] < FRAMES:
        raise argparse.ArgumentTypeError(f"expected frames in [0, {FRAMES})")
    return frames


def options_enabled(args):
    return (
        args.vae_align != "off" or args.erode_locked_px > 0
        or args.stagger_unlock is not None or args.sparse_lock_frames is not None
        or getattr(args, "corridor_mode", "default") == "envelope"
    )


# --- mask post-processing ---------------------------------------------------

def _kernel(radius):
    import cv2
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1, 2 * radius + 1))


def _dilate(mask, radius):
    import cv2
    import numpy as np
    if radius <= 0:
        return mask.copy()
    return cv2.dilate(mask.astype(np.uint8), _kernel(radius)).astype(bool)


def _erode(mask, radius):
    import cv2
    import numpy as np
    if radius <= 0:
        return mask.copy()
    return cv2.erode(mask.astype(np.uint8), _kernel(radius)).astype(bool)


def animal_silhouettes(task):
    """Estimate the pasted anchor animal per frame (anchor differs from plate)."""
    import cv2
    import numpy as np
    anchor, plate = task["anchor"], task.get("clean_plate")
    foreground = task["head"] | task["torso"] | task["limbs"]
    if plate is None:
        return foreground.copy()
    diff = np.abs(anchor.astype(np.int16) - plate.astype(np.int16)).max(axis=-1) > 30
    if "background" in task:
        diff &= ~task["background"]
    kernel = _kernel(3)
    out = np.empty_like(diff)
    for f in range(len(diff)):
        m = cv2.morphologyEx(diff[f].astype(np.uint8), cv2.MORPH_OPEN, kernel)
        out[f] = cv2.morphologyEx(m, cv2.MORPH_CLOSE, _kernel(7)).astype(bool)
    return out


def travel_direction(foreground):
    import numpy as np
    centroids = [
        np.argwhere(frame).mean(axis=0)[::-1] for frame in foreground if frame.any()
    ]
    if len(centroids) >= 2:
        delta = centroids[-1] - centroids[0]
        if np.hypot(*delta) >= 1.0:
            return delta / np.hypot(*delta)
    return np.array([1.0, 0.0])


def stagger_groups(task, silhouette, frame, direction):
    """Per-pixel unlock group: 0 head/front paws, 1 torso, 2 hind legs."""
    import cv2
    import numpy as np
    head, torso, limbs = (task[name][frame] for name in ("head", "torso", "limbs"))
    height, width = head.shape
    ys, xs = np.mgrid[0:height, 0:width]
    projection = xs * direction[0] + ys * direction[1]
    groups = [head.copy(), torso.copy(), np.zeros_like(head)]
    human = head | torso | limbs
    if limbs.any():
        center = projection[human].mean()
        groups[0] |= limbs & (projection >= center)
        groups[2] |= limbs & (projection < center)
    rest = silhouette & ~human
    if rest.any():
        lo, hi = projection[rest].min(), projection[rest].max()
        third = (hi - lo) / 3.0
        groups[0] |= rest & (projection >= hi - third)
        groups[1] |= rest & (projection < hi - third) & (projection >= lo + third)
        groups[2] |= rest & (projection < lo + third)
    distances = np.stack([
        cv2.distanceTransform((~g).astype(np.uint8), cv2.DIST_L2, 5) if g.any()
        else np.full(head.shape, np.inf, dtype=np.float32)
        for g in groups
    ])
    return np.argmin(distances, axis=0)


def apply_mask_options(video, mask, task, args, rebuild, info):
    """Return post-processed copies of a built (video, mask) pair."""
    import numpy as np
    from morph_study_bundle import DEFAULT_DILATE, validate_conditioning
    from morph_study_contract import GENERATE_MASK, GRAY_UINT8, PRESERVE_MASK

    video, mask = video.copy(), mask.copy()
    anchor = task["anchor"]
    generate = mask == GENERATE_MASK
    foreground = task["head"] | task["torso"] | task["limbs"]
    dilation = (args.dilate_px if args.dilate_px is not None else DEFAULT_DILATE) + 12
    need_silhouette = (
        args.erode_locked_px > 0 or args.stagger_unlock or args.sparse_lock_frames
    )
    silhouette = animal_silhouettes(task) if need_silhouette else None
    mid_first, mid_last = args.mid_lock
    animal_frames = set(range(mid_first, mid_last + 1))

    if args.sparse_lock_frames:
        keys = args.sparse_lock_frames
        # Interior non-key frames: transition mask relative to the first key,
        # with anchor content and the animal cutout also opened for generation.
        _, interior_mask = rebuild((keys[0], keys[0]))
        for frame in range(keys[0] + 1, keys[-1]):
            if frame in keys:
                continue
            generate[frame] = (
                (interior_mask[frame] == GENERATE_MASK)
                | _dilate(foreground[frame] | silhouette[frame], dilation)
            )
            video[frame] = anchor[frame]
        animal_frames = set(keys)

    if args.stagger_unlock:
        first, last = args.stagger_unlock
        direction = travel_direction(foreground)
        span = last - first + 1
        for frame in range(first, last + 1):
            region = generate[frame] | _dilate(foreground[frame] | silhouette[frame], dilation)
            groups = stagger_groups(task, silhouette[frame], frame, direction)
            progress = (frame - first + 1) / span
            unlocked = groups < np.ceil(progress * 3 - 1e-9)
            video[frame] = anchor[frame]
            generate[frame] = region & unlocked
            animal_frames.add(frame)
        info["stagger_direction_xy"] = [round(float(v), 3) for v in direction]

    if args.erode_locked_px > 0:
        radius = args.erode_locked_px
        for frame in sorted(animal_frames):
            edge = _dilate(silhouette[frame], radius) & ~_erode(silhouette[frame], radius)
            generate[frame] = _dilate(generate[frame], radius) | edge

    mask = np.where(generate, GENERATE_MASK, PRESERVE_MASK).astype(np.uint8)
    video[generate] = GRAY_UINT8
    info["animal_frames"] = sorted(animal_frames)
    validate_conditioning(video, mask)
    return video, mask


def envelope_corridor(video, mask, task, parts, endpoints, mid_lock, args, info):
    """T-v2: on transition frames (0 < progress < 1) replace the corridor by ONE interpolating
    runner -> crouch -> lion envelope (morph_envelope.build_envelope) over the clean plate, unioned
    with the measured shadow (--envelope_regions regions.npz ``shadow``, else task ``shadow``).
    Timing: human exit = end of the start lock, lion = --mid_lock, human re-entry = start of the end
    lock (crouch boxes halfway, smoothstep clock). VAE-chunk aware; invariants asserted."""
    import numpy as np
    from morph_envelope import build_envelope, check_envelope, roundtrip_progress
    from morph_study_contract import GENERATE_MASK, GRAY_UINT8, PRESERVE_MASK

    if "clean_plate" not in task:
        raise ValueError("envelope corridor needs a clean plate")
    progress = roundtrip_progress(len(video), endpoints[0][1], *mid_lock, endpoints[1][0])
    shadow = task.get("shadow")
    if getattr(args, "envelope_regions", None):
        with np.load(args.envelope_regions, allow_pickle=False) as z:
            shadow = z["shadow"].astype(bool)
    runner = np.logical_or.reduce(list(parts.values()))
    corridor, extra = build_envelope(runner, animal_silhouettes(task), progress, shadow,
                                     padding=getattr(args, "envelope_padding", 20),
                                     facing=getattr(args, "envelope_facing", "right"))
    report = check_envelope(corridor, progress, shadow, extra["lion_boxes"], getattr(args, "envelope_padding", 20))
    selected = (progress > 0) & (progress < 1)
    video[selected] = task["clean_plate"][selected]
    mask[selected] = np.where(corridor[selected], GENERATE_MASK, PRESERVE_MASK)
    video[mask == GENERATE_MASK] = GRAY_UINT8
    info["corridor_mode"] = "envelope"
    info["envelope_frames"] = [int(f) for f in np.flatnonzero(selected)]
    info["envelope_invariants"] = report
    return video, mask


def check_invariants(video, mask):
    """Raise AssertionError unless the bundle meets the VACE contract."""
    import numpy as np
    from morph_study_contract import GRAY_UINT8
    assert mask.shape[0] == FRAMES and video.shape[0] == FRAMES, "expected 49 frames"
    assert set(np.unique(mask).tolist()) <= {0, 255}, "mask values must be {0,255}"
    assert np.all(video[mask == 255] == GRAY_UINT8), "RGB under mask=255 must be 128"


def build_with_options(task, args):
    """Build (video, mask, info) from task arrays honoring the optional flags."""
    import morph_study_bundle
    from morph_study_bundle import REGIONS, build_conditioning

    info = {}
    endpoints = ENDPOINT_LOCKS
    mid_lock = tuple(args.mid_lock)
    if args.sparse_lock_frames:
        mid_lock = (args.sparse_lock_frames[0], args.sparse_lock_frames[-1])
        info["sparse_lock_frames"] = args.sparse_lock_frames
        info["sparse_frames_splitting_chunks"] = split_chunk_frames(args.sparse_lock_frames)
    locks = {"start": endpoints[0], "mid": mid_lock, "end": endpoints[1]}
    if args.sparse_lock_frames:
        del locks["mid"]
    if args.vae_align == "check":
        bad = {name: list(r) for name, r in locks.items() if not vae_aligned(*r)}
        if bad:
            raise MisalignedLock(bad)
    elif args.vae_align == "snap":
        locks = {name: vae_snap(*r) for name, r in locks.items()}
        endpoints = (locks["start"], locks["end"])
        mid_lock = locks.get("mid", mid_lock)
        info["vae_snapped_locks"] = {name: list(r) for name, r in locks.items()}
    stagger = args.stagger_unlock
    if stagger and (stagger[0] <= endpoints[0][1] or stagger[1] >= endpoints[1][0]):
        raise ValueError("stagger_overlaps_endpoints")

    parts = {region: task[region] for region in REGIONS}
    alpha = task.get("geodesic_alpha")

    def rebuild(lock):
        local = argparse.Namespace(**vars(args))
        local.mid_lock = lock
        saved = morph_study_bundle.ENDPOINT_LOCKS
        morph_study_bundle.ENDPOINT_LOCKS = endpoints
        try:
            return build_conditioning(task["source"], task["anchor"], parts, local, alpha=alpha)
        finally:
            morph_study_bundle.ENDPOINT_LOCKS = saved

    video, mask = rebuild(mid_lock)
    if getattr(args, "corridor_mode", "default") == "envelope":
        video, mask = envelope_corridor(video, mask, task, parts, endpoints, mid_lock, args, info)
    if options_enabled(args):
        args = argparse.Namespace(**vars(args))
        args.mid_lock = mid_lock
        video, mask = apply_mask_options(video, mask, task, args, rebuild, info)
    check_invariants(video, mask)
    return video, mask, info


class MisalignedLock(ValueError):
    def __init__(self, locks):
        super().__init__("vae_chunk_misaligned")
        self.locks = locks


def main():
    parser = StudyParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--task", required=True, help="Study task ID.")
    parser.add_argument("--out_bundle", required=True, help="Destination bundle path.")
    parser.add_argument(
        "--frame_range", type=frame_range,
        help="Frame range to edit, zero-based and inclusive (FIRST:LAST).",
    )
    parser.add_argument(
        "--region", choices=("all", "limbs", "torso", "head"), default="all",
        help="Body region to edit (default: %(default)s).",
    )
    parser.add_argument("--dilate_px", type=nonnegative_int, help="Mask dilation in pixels.")
    parser.add_argument("--wave_speed", type=float, help="Geodesic wave speed.")
    parser.add_argument(
        "--mid_lock", type=frame_range, default=MID_LOCK,
        help=f"Zero-based inclusive midpoint lock (default: {MID_LOCK[0]}:{MID_LOCK[1]}).",
    )
    parser.add_argument("--seed", type=nonnegative_int, help="Random seed for the mask edit.")
    parser.add_argument(
        "--vae_align", "--vae-align", choices=VAE_ALIGN_MODES, default="off",
        help="VAE chunk alignment of lock ranges: off, check (error if misaligned), "
             "snap (default: %(default)s).",
    )
    parser.add_argument(
        "--erode_locked_px", "--erode-locked-px", type=nonnegative_int, default=0,
        help="Shrink the locked region by N px on animal frames (default: %(default)s).",
    )
    parser.add_argument(
        "--stagger_unlock", "--stagger-unlock", type=dash_range, metavar="FIRST-LAST",
        help="Progressively unlock head/front paws -> torso -> hind legs over these frames.",
    )
    parser.add_argument(
        "--sparse_lock_frames", "--sparse-lock-frames", type=frame_list, metavar="F,F,...",
        help="Lock the anchor only on these keyframes instead of the --mid_lock block.",
    )
    parser.add_argument("--corridor-mode", "--corridor_mode", choices=("default", "envelope"), default="default",
                        help="envelope (T-v2): one runner -> crouch -> lion envelope + measured shadow on "
                             "transition frames (default: %(default)s).")
    parser.add_argument("--envelope_regions", "--envelope-regions",
                        help="regions.npz whose 'shadow' is unioned into the envelope.")
    parser.add_argument("--envelope_padding", "--envelope-padding", type=nonnegative_int, default=20)
    parser.add_argument("--envelope_facing", "--envelope-facing", choices=("left", "right"), default="right")
    args = parser.parse_args()
    if not re.fullmatch(r"[A-Za-z0-9_-]+", args.task):
        parser.error("invalid task ID")
    task_path = Path(__file__).resolve().parents[1] / "data" / "study" / args.task / "task.npz"
    if not task_path.is_file():
        emit_error("task_data_missing")
        return 1

    import numpy as np

    from morph_study_bundle import write_bundle

    try:
        with np.load(task_path, allow_pickle=False) as data:
            task = {name: data[name] for name in data.files}
        video, mask, info = build_with_options(task, args)
        prompt = task["prompt"].item()
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError("invalid_prompt")
        write_bundle(args.out_bundle, video, mask, args.task, prompt)
    except MisalignedLock as exc:
        print(json.dumps({"error": str(exc), "locks": exc.locks}, separators=(",", ":")))
        return 1
    except (OSError, KeyError, ValueError):
        emit_error("invalid_task_or_bundle")
        return 1

    result = {
        "bundle": args.out_bundle,
        "frames": FRAMES,
        "masked_ratio": float(np.count_nonzero(mask) / mask.size),
    }
    if options_enabled(args):
        result["mask_options"] = info
    print(json.dumps(result, separators=(",", ":")))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
