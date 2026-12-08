#!/usr/bin/env python3
"""Composite an RGBA animal reference onto plate frames to make an aligned anchor clip.

The reference is placed in each frame's animal-mask bounding box. All arrays are RGB:
the reference goes through morph.stage3.load_animal_rgba (BGRA -> RGBA), the plate through
read_video (BGR -> RGB), and frames are written as lossless PNGs via write_frames (RGB -> BGR).
The original replacement-dev anchor (lion_anchor_75.mp4) was built ad hoc by pasting a
cv2.imread(IMREAD_UNCHANGED) cutout -- still BGRA -- onto an RGB plate, which turned the lion blue.
"""

import argparse
import json
from pathlib import Path
import sys

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from morph.stage1 import load_masks, read_video, write_frames
from morph.stage3.layers import load_animal_rgba


def premultiplied_cutout(rgba):
    """Crop an RGBA uint8 image to its visible alpha and return premultiplied float32 RGBA in [0, 1]."""
    rgba = rgba.astype(np.float32) / 255
    ys, xs = np.where(rgba[..., 3] > 0.015)
    if not len(ys):
        raise ValueError("reference has no visible alpha")
    rgba = rgba[ys.min():ys.max() + 1, xs.min():xs.max() + 1].copy()
    rgba[..., :3] *= rgba[..., 3:]
    return rgba


def composite_anchor(plate, cutout, mask):
    """Paste premultiplied RGBA `cutout` over RGB uint8 `plate` inside the bounding box of `mask`."""
    x, y, w, h = cv2.boundingRect(mask.astype(np.uint8))
    out = plate.copy()
    if w == 0 or h == 0:
        return out
    fg = cv2.resize(cutout, (w, h), interpolation=cv2.INTER_AREA)
    region = out[y:y + h, x:x + w].astype(np.float32)
    out[y:y + h, x:x + w] = np.rint(255 * fg[..., :3] + region * (1 - fg[..., 3:])).clip(0, 255).astype(np.uint8)
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", required=True, type=Path, help="RGBA animal cutout (PNG).")
    parser.add_argument("--masks", required=True, type=Path, help="Per-frame animal masks giving placement.")
    parser.add_argument("--plate", required=True, type=Path, help="Plate video or frame directory.")
    parser.add_argument("--out", required=True, type=Path, help="Output frame directory (lossless PNG).")
    parser.add_argument("--flip", action="store_true", help="Mirror the reference horizontally.")
    args = parser.parse_args()

    plate, _ = read_video(str(args.plate))
    masks = load_masks(str(args.masks))
    if len(plate) != len(masks):
        parser.error(f"plate has {len(plate)} frames but masks has {len(masks)}")
    cutout = premultiplied_cutout(load_animal_rgba(str(args.reference), flip_horizontal=args.flip))
    frames = np.stack([composite_anchor(p, cutout, m) for p, m in zip(plate, masks)])
    write_frames(str(args.out), frames)
    print(json.dumps({"frames": len(frames), "out": str(args.out)}))


if __name__ == "__main__":
    main()
