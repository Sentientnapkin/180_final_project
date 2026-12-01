#!/usr/bin/env python3
"""Stage 3: layered depth ordering + MLS/TPS inverse warping.

Examples
--------
python scripts/stage3_warp.py \
    --video "data/A man running - side view - Animation reference_2160p.mp4" \
    --stage1 outputs/stage1_man \
    --stage2 outputs/stage2_man \
    --out outputs/stage3_man \
    --method mls \
    --max-frames 75
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from morph.stage1 import load_masks, read_video, write_frames, write_video  # noqa: E402
from morph.stage2 import load_animal_rig  # noqa: E402
from morph.stage3 import (  # noqa: E402
    load_animal_rgba,
    morph_frame_layered,
    split_animal_bones,
    split_animal_layers,
    split_human_layers,
    warp_animal_bone_fit,
)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--video", required=True)
    ap.add_argument("--stage1", required=True, help="Stage 1 output dir")
    ap.add_argument("--stage2", required=True, help="Stage 2 output dir")
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-side", type=int, default=960)
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--max-frames", type=int, default=None)
    ap.add_argument("--step", type=int, default=1)

    ap.add_argument("--method", choices=["mls", "tps", "delaunay", "bone_fit"], default="mls")
    ap.add_argument("--grid-step", type=int, default=6)
    ap.add_argument("--full-human-skeleton", action="store_true",
                    help="Map animal 100%% to human_canonical skeleton instead of animal-retargeted targets")
    ap.add_argument("--save-fg", action="store_true", help="Save per-frame morphed foreground RGBA")
    ap.add_argument("--use-stage1-parts", action="store_true",
                    help="Use Stage 1 part masks instead of skeleton-guided 3-layer human split")
    ap.add_argument("--no-previews", action="store_true")
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    t0 = time.time()

    frames, fps = read_video(args.video, args.max_frames, args.max_side or None, args.start, args.step)
    T, H, W, _ = frames.shape

    masks = load_masks(os.path.join(args.stage1, "masks", "runner"))[:T]
    part_masks = {}
    masks_root = os.path.join(args.stage1, "masks")
    for name in sorted(os.listdir(masks_root)):
        if name != "runner" and os.path.isdir(os.path.join(masks_root, name)):
            part_masks[name] = load_masks(os.path.join(masks_root, name))[:T]

    # Load Stage 1 clean plate B_t
    plate_dir = os.path.join(args.stage1, "plate")
    plate_files = sorted(f for f in os.listdir(plate_dir) if f.endswith(".png"))[:T]
    plates = np.stack(
        [cv2.cvtColor(cv2.imread(os.path.join(plate_dir, f)), cv2.COLOR_BGR2RGB) for f in plate_files]
    )

    # Load Stage 2 outputs
    with open(os.path.join(args.stage2, "meta.json")) as f:
        s2_meta = json.load(f)
    human_facing = s2_meta["facing"]
    alpha = np.load(os.path.join(args.stage2, "alpha.npy"))[:T]
    corr = np.load(os.path.join(args.stage2, "correspondence.npz"))
    human_canon = corr["human_canonical"][:T]
    target_kpts = human_canon if args.full_human_skeleton else corr["blended_targets"][:T]

    rig_path = os.path.join(args.stage2, "panther_rig.json")
    if not os.path.exists(rig_path):
        rig_path = os.path.join(args.stage2, "animal_rig.json")
    rig = load_animal_rig(rig_path)
    flip = rig.facing != human_facing
    animal_rgba = load_animal_rgba(rig.image_path, flip_horizontal=flip)
    animal_kpts = rig.as_array().copy()
    if flip:
        animal_kpts[:, 0] = float(animal_rgba.shape[1]) - animal_kpts[:, 0]
    animal_layers = split_animal_layers(animal_rgba, animal_kpts)
    animal_bones = split_animal_bones(animal_rgba, animal_kpts) if args.method == "bone_fit" else None
    global_scale = float(corr["scale"][0]) if "scale" in corr else 0.15

    print(f"[stage3] {T} frames {W}x{H}, method={args.method}, grid_step={args.grid_step}")
    composited = []
    fg_rgba_list = []

    for t in range(T):
        pm_t = {k: v[t] for k, v in part_masks.items()} if (part_masks and args.use_stage1_parts) else None
        if args.method == "bone_fit":
            a_w = warp_animal_bone_fit(
                animal_bones, animal_kpts, target_kpts[t], (H, W), global_scale
            ).astype(np.float32)
            # Blend human (unwarped or lightly warped) -> bone-fitted animal
            h_rgba = np.zeros((H, W, 4), dtype=np.float32)
            h_rgba[..., :3] = frames[t]
            h_rgba[..., 3] = np.where(masks[t], 255.0, 0.0)
            a_t = float(alpha[t])
            h_a = h_rgba[..., 3:4] / 255.0
            a_a = a_w[..., 3:4] / 255.0
            out_a = (1.0 - a_t) * h_a + a_t * a_a
            out_pm = (1.0 - a_t) * (h_rgba[..., :3] * h_a) + a_t * (a_w[..., :3] * a_a)
            out_rgb = np.where(out_a > 1e-4, out_pm / np.maximum(out_a, 1e-4), 0.0)
            comp = np.clip(out_rgb * out_a + plates[t].astype(np.float32) * (1.0 - out_a), 0, 255).astype(np.uint8)
            fg_out = np.concatenate([np.clip(out_rgb, 0, 255), np.clip(out_a * 255.0, 0, 255)], axis=-1).astype(np.uint8)
        else:
            h_layers = split_human_layers(frames[t], masks[t], pm_t, human_canon[t])
            comp, fg_out = morph_frame_layered(
                h_layers,
                animal_layers,
                human_canon[t],
                animal_kpts,
                target_kpts[t],
                float(alpha[t]),
                plates[t],
                method=args.method,
                grid_step=args.grid_step,
            )
        composited.append(comp)
        if args.save_fg:
            fg_rgba_list.append(fg_out)

    comp_vid = np.stack(composited)
    write_frames(os.path.join(args.out, "frames"), comp_vid)
    if args.save_fg:
        write_frames(os.path.join(args.out, "foreground_morphed"), np.stack(fg_rgba_list))
    if not args.no_previews:
        write_video(os.path.join(args.out, "preview_stage3.mp4"), comp_vid, fps)
        sbs = np.concatenate([frames, comp_vid], axis=2)
        write_video(os.path.join(args.out, "preview_side_by_side.mp4"), sbs, fps)

    meta = {
        "video": os.path.abspath(args.video),
        "frames": T,
        "width": W,
        "height": H,
        "fps": fps,
        "method": args.method,
        "grid_step": args.grid_step,
        "seconds": round(time.time() - t0, 1),
    }
    with open(os.path.join(args.out, "meta.json"), "w") as f:
        json.dump(meta, f, indent=2)
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
