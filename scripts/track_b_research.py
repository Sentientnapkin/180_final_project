#!/usr/bin/env python3
"""Track B: local research upgrades (color match + bidir flow reuse + velocity blur + DaS export)."""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from morph.research_upgrades import (  # noqa: E402
    directional_flow_blur,
    reinhard_color_match,
    render_motion_flow_conditioning,
    stabilize_with_bidir_flow,
)
from morph.stage1 import load_masks, read_video, write_video  # noqa: E402
from morph.stage2 import DenseTracks, load_animal_rig  # noqa: E402
from morph.stage3 import load_animal_rgba, morph_frame_layered, split_animal_layers, split_human_layers  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--video", required=True)
    ap.add_argument("--stage1", required=True)
    ap.add_argument("--stage2", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-side", type=int, default=960)
    ap.add_argument("--max-frames", type=int, default=75)
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    t0 = time.time()

    frames, fps = read_video(args.video, args.max_frames, args.max_side)
    T, H, W, _ = frames.shape
    masks = load_masks(os.path.join(args.stage1, "masks", "runner"))[:T]
    part_masks = {}
    for name in sorted(os.listdir(os.path.join(args.stage1, "masks"))):
        p = os.path.join(args.stage1, "masks", name)
        if name != "runner" and os.path.isdir(p):
            part_masks[name] = load_masks(p)[:T]

    plate_dir = os.path.join(args.stage1, "plate")
    plate_files = sorted(f for f in os.listdir(plate_dir) if f.endswith(".png"))[:T]
    plates = np.stack([cv2.cvtColor(cv2.imread(os.path.join(plate_dir, f)), cv2.COLOR_BGR2RGB) for f in plate_files])

    with open(os.path.join(args.stage2, "meta.json")) as f:
        s2_meta = json.load(f)
    human_facing = s2_meta["facing"]
    alpha = np.load(os.path.join(args.stage2, "alpha.npy"))[:T]
    corr = np.load(os.path.join(args.stage2, "correspondence.npz"))
    human_canon = corr["human_canonical"][:T]
    target_kpts = corr["blended_targets"][:T]
    tracks = DenseTracks.load(os.path.join(args.stage2, "tracks.npz"))

    rig = load_animal_rig(os.path.join(args.stage2, "animal_rig.json"))
    flip = rig.facing != human_facing
    animal_rgba = load_animal_rgba(rig.image_path, flip_horizontal=flip)
    # Match lion lighting to outdoor scene
    animal_rgba = reinhard_color_match(animal_rgba, frames[0], masks[0], strength=0.55)
    animal_kpts = rig.as_array().copy()
    if flip:
        animal_kpts[:, 0] = float(animal_rgba.shape[1]) - animal_kpts[:, 0]
    animal_layers = split_animal_layers(animal_rgba, animal_kpts)

    # Export DaS / Motion4Motion conditioning video
    cond_vid = render_motion_flow_conditioning((H, W), tracks.points[:T], tracks.visibility[:T], target_kpts)
    write_video(os.path.join(args.out, "conditioning_motion_flow.mp4"), cond_vid, fps)

    out_frames = []
    prev_gray = None
    for t in range(T):
        h_layers = split_human_layers(frames[t], masks[t], None, human_canon[t])
        comp, fg_out = morph_frame_layered(
            h_layers, animal_layers, human_canon[t], animal_kpts, target_kpts[t], float(alpha[t]), plates[t]
        )
        fg_mask = fg_out[..., 3] > 20
        cur_gray = cv2.cvtColor(frames[t], cv2.COLOR_RGB2GRAY)
        if prev_gray is not None and fg_mask.any():
            flow_fwd = cv2.calcOpticalFlowFarneback(prev_gray, cur_gray, None, 0.5, 3, 15, 3, 5, 1.2, 0)
            flow_bwd = cv2.calcOpticalFlowFarneback(cur_gray, prev_gray, None, 0.5, 3, 15, 3, 5, 1.2, 0)
            comp = stabilize_with_bidir_flow(out_frames[-1], comp, flow_fwd, flow_bwd, fg_mask, blend=0.25)
            # Velocity-coupled directional motion blur peaks during alpha ~ 0.5
            blur_gain = 1.8 * float(np.sin(np.pi * alpha[t]) ** 2)
            comp = directional_flow_blur(comp, flow_fwd, fg_mask, gain=blur_gain, samples=7)
        prev_gray = cur_gray
        out_frames.append(comp)

    out_vid = np.stack(out_frames)
    write_video(os.path.join(args.out, "preview_track_b.mp4"), out_vid, fps)
    meta = {"frames": T, "seconds": round(time.time() - t0, 1)}
    with open(os.path.join(args.out, "meta.json"), "w") as f:
        json.dump(meta, f, indent=2)
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
