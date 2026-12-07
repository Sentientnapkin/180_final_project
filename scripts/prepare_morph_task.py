#!/usr/bin/env python3
"""Resample aligned study inputs into a lossless task archive."""

import argparse
import json
from pathlib import Path
import re
import sys

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from morph.stage1 import load_masks, read_video, write_video
from morph_study_bundle import write_npz
from morph_study_contract import FPS, FRAMES, HEIGHT, WIDTH


def resize_frames(frames, indices, is_mask=False):
    interpolation = cv2.INTER_NEAREST if is_mask else cv2.INTER_AREA
    return np.stack([
        cv2.resize(frames[i].astype(np.uint8, copy=False), (WIDTH, HEIGHT), interpolation=interpolation)
        for i in indices
    ])


def aligned_video(path, indices, count):
    frames, _ = read_video(str(path))
    if len(frames) != count:
        raise ValueError(f"{path} must have {count} aligned frames")
    return resize_frames(frames, indices)


def aligned_mask(path, indices, count):
    frames = load_masks(str(path))
    if len(frames) != count:
        raise ValueError(f"{path} must have {count} aligned masks")
    return resize_frames(frames, indices, is_mask=True).astype(bool)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", required=True)
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--stage1", required=True, type=Path)
    parser.add_argument("--anchor", required=True, type=Path, help="Aligned clip containing the animal anchors.")
    parser.add_argument("--anchor_masks", required=True, type=Path, help="Aligned per-frame animal masks.")
    parser.add_argument("--geodesic", type=Path, help="Optional aligned Stage 5 baseline to resample.")
    parser.add_argument("--geodesic_alpha", type=Path, help="Optional aligned Stage 4 alpha_xt.npy.")
    parser.add_argument("--animal", required=True)
    parser.add_argument("--prompt", required=True)
    args = parser.parse_args()
    if not re.fullmatch(r"[A-Za-z0-9_-]+", args.task) or not args.animal.strip() or not args.prompt.strip():
        parser.error("expected a safe task ID and nonempty animal and prompt")

    source, source_fps = read_video(str(args.source))
    count = len(source)
    if not 2.75 <= count / source_fps <= 3.25:
        parser.error("expected an approximately three-second source clip")
    indices = np.rint(np.linspace(0, count - 1, FRAMES)).astype(int)
    mask_root = args.stage1 / "masks"
    parts = {
        region: aligned_mask(mask_root / region, indices, count)
        for region in ("head", "torso")
    }
    limb_paths = sorted(
        path for path in mask_root.iterdir()
        if path.is_dir() and path.name.startswith(("arm", "leg", "limb"))
    )
    if not limb_paths:
        parser.error("expected Stage 1 limb masks")
    parts["limbs"] = np.logical_or.reduce([aligned_mask(path, indices, count) for path in limb_paths])
    foreground = np.logical_or.reduce(list(parts.values()))
    human = aligned_mask(mask_root / "runner", indices, count)
    if not np.all(~human | foreground):
        # Add the runner-mask remainder while retaining named part membership.
        parts["torso"] |= human & ~foreground
    animal_mask = aligned_mask(args.anchor_masks, indices, count)
    if not animal_mask[FRAMES // 2].any() or not human[0].any() or not human[-1].any():
        parser.error("expected animal foreground at midpoint and human foreground at endpoints")
    union = human | foreground | animal_mask
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (65, 65))
    background = np.stack([~cv2.dilate(mask.astype(np.uint8), kernel).astype(bool) for mask in union])
    # Pixels outside the dilated actor union are observed background. Preserve
    # their per-frame motion instead of using a potentially misregistered plate.
    resized_source = resize_frames(source, indices)
    clean_plate = aligned_video(args.stage1 / "plate", indices, count)
    clean_plate[background] = resized_source[background]
    if args.geodesic_alpha:
        alpha = np.load(args.geodesic_alpha, allow_pickle=False)
        if alpha.ndim != 3 or len(alpha) != count:
            parser.error("expected one Stage 4 alpha map per source frame")
        parts["geodesic_alpha"] = np.stack([
            cv2.resize(alpha[index].astype(np.float32), (WIDTH, HEIGHT), interpolation=cv2.INTER_LINEAR)
            for index in indices
        ]).astype(np.float16)
    output = Path(__file__).resolve().parents[1] / "data" / "study" / args.task / "task.npz"
    write_npz(
        output,
        source=resized_source,
        anchor=aligned_video(args.anchor, indices, count),
        clean_plate=clean_plate,
        background=background,
        prompt=args.prompt,
        animal=args.animal,
        **parts,
    )
    if args.geodesic:
        baseline = aligned_video(args.geodesic, indices, count)
        write_video(str(output.with_name("geodesic.mp4")), baseline, FPS)
    print(json.dumps({"task": args.task, "frames": FRAMES, "fps": FPS, "data": str(output)}))


if __name__ == "__main__":
    main()
