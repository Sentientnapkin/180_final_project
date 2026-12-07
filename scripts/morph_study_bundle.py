"""Lossless study conditioning bundles built from aligned task arrays."""

import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import cv2
import numpy as np

from morph_study_contract import (
    ENDPOINT_LOCKS, FPS, FRAMES, GENERATE_MASK, GRAY_UINT8, HEIGHT, PRESERVE_MASK, WIDTH,
)

MASK_SHAPE = (FRAMES, HEIGHT, WIDTH)
VIDEO_SHAPE = (*MASK_SHAPE, 3)
REGIONS = ("limbs", "torso", "head")
DEFAULT_DILATE = 24
DEFAULT_WAVE_SPEED = 1.0


def validate_conditioning(video, mask):
    if video.shape != VIDEO_SHAPE or video.dtype != np.uint8:
        raise ValueError("invalid_conditioning_video")
    if mask.shape != MASK_SHAPE or mask.dtype != np.uint8:
        raise ValueError("invalid_mask_shape")
    generate = mask == GENERATE_MASK
    if np.any(~generate & (mask != PRESERVE_MASK)):
        raise ValueError("invalid_mask_polarity")
    if np.any(video[generate] != GRAY_UINT8):
        raise ValueError("invalid_gray_fill")


def _distance(mask):
    return cv2.distanceTransform((~mask).astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE)


def build_conditioning(source, anchor, parts, args, alpha=None):
    for video in (source, anchor):
        if video.shape != VIDEO_SHAPE or video.dtype != np.uint8:
            raise ValueError("invalid_task_video")
    for region in REGIONS:
        if parts[region].shape != MASK_SHAPE or parts[region].dtype != np.bool_:
            raise ValueError("invalid_task_part_masks")
    if alpha is not None and (
        alpha.shape != MASK_SHAPE or not np.isfinite(alpha).all()
        or np.any(alpha < 0.0) or np.any(alpha > 1.0)
    ):
        raise ValueError("invalid_geodesic_alpha")

    video = source.copy()
    mask = np.full(MASK_SHAPE, PRESERVE_MASK, dtype=np.uint8)
    foreground = np.logical_or.reduce([parts[name] for name in REGIONS])
    mid_first, mid_last = args.mid_lock
    if mid_first <= ENDPOINT_LOCKS[0][1] or mid_last >= ENDPOINT_LOCKS[1][0]:
        raise ValueError("midpoint_lock_overlaps_endpoints")

    video[mid_first:mid_last + 1] = anchor[mid_first:mid_last + 1]
    edit_first, edit_last = args.frame_range or (0, FRAMES - 1)
    dilation = args.dilate_px if args.dilate_px is not None else DEFAULT_DILATE
    speed = args.wave_speed if args.wave_speed is not None else DEFAULT_WAVE_SPEED
    if not np.isfinite(speed) or speed < 0:
        raise ValueError("invalid_wave_speed")

    rng = np.random.default_rng(args.seed if args.seed is not None else 0)
    noise = cv2.resize(
        rng.uniform(-1.0, 1.0, (16, 28)).astype(np.float32),
        (WIDTH, HEIGHT), interpolation=cv2.INTER_LINEAR,
    )
    for frame in range(ENDPOINT_LOCKS[0][1] + 1, ENDPOINT_LOCKS[1][0]):
        if mid_first <= frame <= mid_last or not foreground[frame].any():
            continue

        distance_to_mid = max(mid_first - frame, frame - mid_last)
        ramp = (
            alpha[frame].astype(np.float32) if alpha is not None
            else max(0.0, 1.0 - (distance_to_mid - 1) / 16.0)
        )
        distance = _distance(foreground[frame])
        default_radius = DEFAULT_DILATE + 12 * ramp
        active = (distance <= np.maximum(0, default_radius + noise)) | foreground[frame]

        if edit_first <= frame <= edit_last:
            edit_radius = np.maximum(0, dilation + 12 * np.minimum(ramp * speed, 1.0) + noise)
            if args.region == "all":
                active = (distance <= edit_radius) | foreground[frame]
            elif parts[args.region][frame].any():
                region_distance = _distance(parts[args.region][frame])
                # Keep the baseline where another body part is closer.
                selected = (region_distance <= distance + 0.01)
                active[selected] = region_distance[selected] <= edit_radius[selected]
                active |= foreground[frame]

        mask[frame, active] = GENERATE_MASK
        video[frame, active] = GRAY_UINT8

    validate_conditioning(video, mask)
    return video, mask


def write_npz(path, **arrays):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, prefix=f".{path.name}.", delete=False) as temporary:
        temp_path = Path(temporary.name)
    try:
        with temp_path.open("wb") as handle:
            np.savez_compressed(handle, **arrays)
        os.replace(temp_path, path)
    finally:
        temp_path.unlink(missing_ok=True)


def write_bundle(path, video, mask, task, prompt):
    metadata = json.dumps({"task": task, "fps": FPS, "prompt": prompt})
    write_npz(path, video=video, mask=mask, metadata=metadata)


def read_bundle(path):
    with np.load(path, allow_pickle=False) as bundle:
        video = bundle["video"]
        mask = bundle["mask"]
        metadata = json.loads(bundle["metadata"].item())
    validate_conditioning(video, mask)
    if metadata["fps"] != FPS or not metadata["prompt"].strip():
        raise ValueError("invalid_bundle_metadata")
    return video, mask, metadata
