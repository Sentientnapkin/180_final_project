#!/usr/bin/env python3
"""Stage 5: 4-step grounding & lighting-matched compositing.

Runs upgraded Stage 3 (edge-bleed + flank-inpaint + feathered roots + SDF)
followed by Stage 5 (shadow transfer + paw AO + bilateral L_base lighting +
defocus/grain + edge light-wrap).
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

from morph.stage1 import load_masks, read_video, write_video  # noqa: E402
from morph.stage2 import load_animal_rig  # noqa: E402
from morph.stage3 import load_animal_rgba, split_human_layers  # noqa: E402
from morph.stage3.animal_asset import (  # noqa: E402
    _mask_sdf,
    prepare_upgraded_animal_layers,
)
from morph.stage3.layers import DEPTH_LAYERS, _LAYER_CTRL_IDX  # noqa: E402
from morph.stage3.warp import warp_rgba  # noqa: E402
from morph.stage4 import compute_skeleton_tau, compute_staggered_alpha  # noqa: E402
from morph.stage5 import ground_and_composite  # noqa: E402


def _morph_fg_rgba(
    human_layers: dict[str, np.ndarray],
    animal_layers: dict[str, np.ndarray],
    human_kpts: np.ndarray,
    animal_kpts: np.ndarray,
    target_kpts: np.ndarray,
    alpha: float | np.ndarray,
    out_shape: tuple[int, int],
    method: str = "mls",
    grid_step: int = 6,
    sdf_width: float = 2.0,
) -> np.ndarray:
    H, W = out_shape
    a_arr = np.asarray(alpha, dtype=np.float32)
    a_scalar = float(a_arr.mean())
    a_map = a_arr[..., None] if a_arr.ndim == 2 else a_scalar
    h_canvas = np.zeros((H, W, 4), dtype=np.float32)
    a_canvas = np.zeros((H, W, 4), dtype=np.float32)

    for layer in DEPTH_LAYERS:
        idx = _LAYER_CTRL_IDX[layer]
        dst = target_kpts[idx]
        hw = warp_rgba(human_layers[layer], human_kpts[idx], dst, (H, W), method=method, grid_step=grid_step).astype(np.float32)
        aw = warp_rgba(animal_layers[layer], animal_kpts[idx], dst, (H, W), method=method, grid_step=grid_step).astype(np.float32)
        ha = hw[..., 3:4] / 255.0
        aa = aw[..., 3:4] / 255.0
        h_canvas[..., :3] = hw[..., :3] * ha + h_canvas[..., :3] * (1.0 - ha)
        h_canvas[..., 3:4] = ha + h_canvas[..., 3:4] * (1.0 - ha)
        a_canvas[..., :3] = aw[..., :3] * aa + a_canvas[..., :3] * (1.0 - aa)
        a_canvas[..., 3:4] = aa + a_canvas[..., 3:4] * (1.0 - aa)

    ha_tot = h_canvas[..., 3:4]
    aa_tot = a_canvas[..., 3:4]
    h_rgb = np.where(ha_tot > 1e-4, h_canvas[..., :3] / np.maximum(ha_tot, 1e-4), 0.0)
    a_rgb = np.where(aa_tot > 1e-4, a_canvas[..., :3] / np.maximum(aa_tot, 1e-4), 0.0)

    h_bin = ha_tot[..., 0] > 0.35
    a_bin = aa_tot[..., 0] > 0.35
    if h_bin.any() and a_bin.any():
        d_morph = (1.0 - a_scalar) * _mask_sdf(h_bin) + a_scalar * _mask_sdf(a_bin)
        m_sdf = 1.0 / (1.0 + np.exp(-np.clip(d_morph / max(sdf_width, 0.5), -20.0, 20.0)))
        m_fur = (1.0 - a_arr) * ha_tot[..., 0] + a_arr * aa_tot[..., 0]
        m_morph = (0.75 * m_sdf + 0.25 * m_fur)[..., None]
    else:
        m_morph = (1.0 - a_map) * ha_tot + a_map * aa_tot

    w_h = (1.0 - a_map) * ha_tot
    w_a = a_map * aa_tot
    w_sum = w_h + w_a
    fg_rgb = np.where(w_sum > 1e-4, (w_h * h_rgb + w_a * a_rgb) / np.maximum(w_sum, 1e-4), 0.0)
    return np.concatenate([np.clip(fg_rgb, 0, 255), np.clip(m_morph * 255.0, 0, 255)], axis=-1).astype(np.uint8)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--video", required=True)
    ap.add_argument("--stage1", required=True)
    ap.add_argument("--stage2", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-side", type=int, default=960)
    ap.add_argument("--max-frames", type=int, default=75)
    ap.add_argument("--method", choices=["mls", "tps"], default="mls")
    ap.add_argument("--grid-step", type=int, default=6)
    ap.add_argument("--staggered", action="store_true", help="Use Stage 4 geodesic alpha(x,y,t)")
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    t0 = time.time()

    frames, fps = read_video(args.video, args.max_frames, args.max_side)
    T, H, W, _ = frames.shape
    masks = load_masks(os.path.join(args.stage1, "masks", "runner"))[:T]
    plate_dir = os.path.join(args.stage1, "plate")
    plates = np.stack([
        cv2.cvtColor(cv2.imread(os.path.join(plate_dir, f)), cv2.COLOR_BGR2RGB)
        for f in sorted(f for f in os.listdir(plate_dir) if f.endswith(".png"))[:T]
    ])

    with open(os.path.join(args.stage2, "meta.json")) as f:
        facing = json.load(f)["facing"]
    alpha = np.load(os.path.join(args.stage2, "alpha.npy"))[:T]
    corr = np.load(os.path.join(args.stage2, "correspondence.npz"))
    hc, tk = corr["human_canonical"][:T], corr["blended_targets"][:T]

    rig = load_animal_rig(os.path.join(args.stage2, "animal_rig.json"))
    flip = rig.facing != facing
    animal_rgba = load_animal_rgba(rig.image_path, flip_horizontal=flip)
    ak = rig.as_array().copy()
    if flip:
        ak[:, 0] = float(animal_rgba.shape[1]) - ak[:, 0]
    up_layers = prepare_upgraded_animal_layers(animal_rgba, ak)

    out_frames = []
    for t in range(T):
        hl = split_human_layers(frames[t], masks[t], None, hc[t])
        a_arg: float | np.ndarray = float(alpha[t])
        if args.staggered:
            tau = compute_skeleton_tau(tk[t], (H, W))
            a_arg = compute_staggered_alpha(float(alpha[t]), tau)
        fg_rgba = _morph_fg_rgba(hl, up_layers, hc[t], ak, tk[t], a_arg, (H, W), args.method, args.grid_step)
        comp = ground_and_composite(fg_rgba, frames[t], plates[t], masks[t], tk[t], float(alpha[t]), seed=t)
        out_frames.append(comp)

    out_vid = np.stack(out_frames)
    write_video(os.path.join(args.out, "preview_stage5.mp4"), out_vid, fps)
    write_video(os.path.join(args.out, "preview_side_by_side.mp4"), np.concatenate([frames, out_vid], axis=2), fps)
    meta = {"frames": T, "width": W, "height": H, "fps": fps, "seconds": round(time.time() - t0, 1)}
    with open(os.path.join(args.out, "meta.json"), "w") as f:
        json.dump(meta, f, indent=2)
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
