#!/usr/bin/env python3
"""Prepare a ground-aligned VACE envelope with optional sparse hybrid anchors."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from build_beach_bundle import PROMPTS, animal_fg
from morph_envelope import animate_envelope, roundtrip_progress
from morph_study_bundle import write_npz

INTERMEDIATE = (
    "One anatomically connected creature in a continuous running stride, shoulders dropping "
    "and broadening into a golden lion mane, muscular forelimbs planted on wet sand, "
    "hind legs pushing off, one head and one torso, matching side view and coastal golden rim light."
)


def read_rgb(path):
    rgb = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if rgb is None:
        raise ValueError(f"cannot read {path}")
    return cv2.cvtColor(rgb, cv2.COLOR_BGR2RGB)


def read_video(path, shape):
    cap = cv2.VideoCapture(str(path))
    frames = []
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            frames.append(cv2.cvtColor(cv2.resize(frame, shape[1::-1]), cv2.COLOR_BGR2RGB))
    finally:
        cap.release()
    if not frames:
        raise ValueError(f"cannot decode {path}")
    indices = np.rint(np.linspace(0, len(frames) - 1, shape[2])).astype(int)
    return np.stack([frames[i] for i in indices])


def dilate(mask, radius):
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1,) * 2)
    return cv2.dilate(mask.astype(np.uint8), kernel).astype(bool)


def build(task, regions, anchor, facing, keyframes=None, padding=20, pure=False):
    source, plate = task["source"], task["clean_plate"]
    n, h, w = source.shape[:3]
    if n < 17 or (n - 1) % 4 or anchor.shape != source.shape:
        raise ValueError("expected aligned 4n+1 source and animal frames")
    r1 = regions["r1"].astype(bool)
    shadow = regions["shadow"].astype(bool)
    if r1.shape != (n,h,w) or shadow.shape != r1.shape:
        raise ValueError("regions must match source")
    animal = animal_fg(anchor, plate, threshold=40)
    if "animal_alpha" in regions:
        fallback = regions["animal_alpha"] > 0.3
        animal[~animal.any(axis=(1, 2))] = fallback[~animal.any(axis=(1, 2))]
    if not animal.any():
        raise ValueError("no usable lion silhouette")
    if n == 49:
        points = (0, 13, 21, 28, 37, 48)
    elif n == 81:
        points = (0, 21, 37, 44, 61, 80)
    else:
        points = tuple(np.rint(np.array([0, 13, 21, 28, 37, 48]) * (n - 1) / 48).astype(int))
    progress = roundtrip_progress(n, 4, points[2], points[3], n - 4)
    corridor = animate_envelope(r1, animal, progress, shadow, padding, facing)
    r2 = regions.get("r2", corridor)
    wide = regions.get("wide")
    if wide is None:
        wide = np.stack([dilate(frame, 24) for frame in r2])
    corridor &= wide | r2
    indices = points[1:-1] if keyframes is not None else ()
    if keyframes is not None and len(keyframes) != 6:
        raise ValueError("expected six keyframes")
    video = plate.copy()
    mask = np.where(corridor, 255, 0).astype(np.uint8)
    video[corridor] = 128
    for f in range(n):
        if f <= 4 or f >= n - 4:
            video[f], mask[f] = source[f], 0
        elif f in indices:
            rgb = keyframes[points.index(f)]
            if rgb.shape != source[f].shape:
                raise ValueError("keyframe resolution must match reference")
            component = animal_fg(rgb[None], plate[f:f+1], threshold=28)[0]
            keep = cv2.erode(component.astype(np.uint8), np.ones((7,7), np.uint8)).astype(bool)
            keep &= corridor[f] & (wide[f] | r2[f])
            if keep.sum() < 128:
                raise ValueError(f"empty hybrid lock at frame {f}")
            video[f,keep] = rgb[keep]
            mask[f,keep] = 0
        elif not pure and keyframes is None and points[2] <= f <= points[3]:
            keep = cv2.erode(animal[f].astype(np.uint8), np.ones((9,9), np.uint8)).astype(bool)
            keep &= corridor[f]
            video[f,keep] = anchor[f,keep]
            mask[f,keep] = 0
    return video, mask, corridor, progress, points


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", type=Path, required=True)
    parser.add_argument("--regions", type=Path, required=True)
    parser.add_argument("--animal-anchor", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--facing", choices=("left", "right"), default="right")
    parser.add_argument("--scene", choices=("beach", "road"), default="beach")
    parser.add_argument("--padding", type=int, default=20)
    parser.add_argument("--keyframes", type=Path, nargs=6)
    parser.add_argument("--pure", action="store_true", help="No subject anchors between endpoints.")
    args = parser.parse_args()
    with np.load(args.task, allow_pickle=False) as t, np.load(args.regions, allow_pickle=False) as r:
        task = dict(t)
        regions = dict(r)
    source = task["source"]
    anchor = (read_video(args.animal_anchor, (source.shape[1], source.shape[2], len(source)))
              if args.animal_anchor else task["anchor"])
    keys = [read_rgb(path) for path in args.keyframes] if args.keyframes else None
    video, mask, corridor, progress, points = build(task, regions, anchor, args.facing, keys, args.padding, args.pure)
    args.out.mkdir(parents=True, exist_ok=True)
    if args.scene == "road":
        setting = "on a sunny paved road, side view, fixed screen direction and grounded footsteps"
        prompts = dict(
            h=f"One runner in black athletic clothing runs to the {args.facing} {setting}.",
            m=f"One anatomically connected creature drops forward onto its forelimbs, growing a mane "
              f"and lion paws, moving to the {args.facing} {setting}.",
            a=f"One photoreal tawny male lion moves to the {args.facing} {setting}, four natural limbs.",
        )
        prompt = f"A single runner changes into a lion and back, continuously moving to the {args.facing} {setting}."
    else:
        def direction(prompt):
            return prompt.replace("to the right", f"to the {args.facing}")

        prompts = dict(h=direction(PROMPTS["single_runner"]), m=INTERMEDIATE,
                       a=direction(PROMPTS["single_lion"]))
        prompt = direction(PROMPTS["roundtrip_single"])
    metadata = json.dumps(dict(task=str(args.task), fps=16, prompt=prompt))
    assert np.all(video[mask == 255] == 128)
    write_npz(args.out/"bundle.npz", video=video, mask=mask, metadata=metadata)
    # Keep the score region independent of the particular generation envelope.
    r2 = regions["r2"].astype(bool)
    wide = regions.get("wide")
    if wide is None:
        wide = np.stack([dilate(frame, 24) for frame in r2])
    write_npz(args.out/"regions.npz", **{**regions, "wide": wide, "r3": ~(r2 | wide), "corridor": corridor})
    (args.out/"settings.json").write_text(json.dumps(dict(
        frames=len(source), facing=args.facing, points=[int(p) for p in points],
        generated_fraction=float((mask == 255).mean()), progress=progress.tolist(), prompts=prompts,
        hybrid=keys is not None, pure=args.pure, padding=args.padding,
    ), indent=2)+"\n")
    tiles = []
    for index in np.linspace(0, len(source) - 1, 12).round().astype(int):
        image = source[index].copy()
        contours, _ = cv2.findContours(corridor[index].astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(image, contours, -1, (60,255,120), 2)
        image = cv2.cvtColor(cv2.resize(image,(208,120)), cv2.COLOR_RGB2BGR)
        cv2.putText(image, str(index),(5,18),cv2.FONT_HERSHEY_SIMPLEX,.5,(255,255,255),1,cv2.LINE_AA)
        tiles.append(image)
    cv2.imwrite(str(args.out/"envelope.jpg"),np.vstack([np.hstack(tiles[:6]),np.hstack(tiles[6:])]))
    print(json.dumps({"out":str(args.out), "frames":len(source), "masked_ratio":float((mask==255).mean())}))


if __name__ == "__main__":
    main()
