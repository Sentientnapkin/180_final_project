#!/usr/bin/env python3
"""Temporal clean-plate repair: refill the inpainted carrier holes (task.npz plate_holes plus the dilated runner mask) of a shot's clean plate with
REAL background warped from neighbour frames (chained phase-correlation camera pan on the background, people masked out).

The image inpaint leaves a dark ghost silhouette of the carrier in the plate; on psu that ghost leaks into the render
as a grey blob above the mascot. For each frame f and each hole pixel, the nearest neighbour g (|g-f| = 2..max_d)
whose warped pixel is background (not runner / other, dilated) supplies the colour. Pixels nobody covers keep the
old inpaint. A thin feather blends the seam.

usage: fb_plate_temporal.py --shot psu_hl1_81w [--max-d 24]   (backs up assets/task.npz -> task_pre_temporal.npz)
"""
import argparse
import shutil
import sys
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
from fb_shots import RENDERS  # noqa: E402


def step_affine(a, b, ma, mb):
    """Translation mapping frame b -> frame a by phase correlation on the background (people / static overlays set
    to the mean). Broadcast pans here are ~60-85 px/frame, which LK corners lock onto the score bug instead."""
    ga = cv2.cvtColor(a, cv2.COLOR_RGB2GRAY).astype(np.float32)
    gb = cv2.cvtColor(b, cv2.COLOR_RGB2GRAY).astype(np.float32)
    ma, mb = ma > 0, mb > 0
    ga[~ma], gb[~mb] = ga[ma].mean(), gb[mb].mean()
    (dx, dy), _ = cv2.phaseCorrelate(ga, gb, cv2.createHanningWindow(ga.shape[::-1], cv2.CV_32F))
    return np.array([[1, 0, -dx], [0, 1, -dy], [0, 0, 1]], np.float64)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--shot", required=True)
    ap.add_argument("--max-d", type=int, default=24)
    ap.add_argument("--dil", type=int, default=9)
    ap.add_argument("--tspan", type=int, default=3, help="refill the runner union over f +- tspan (old inpaint smear)")
    ap.add_argument("--need-dil", type=int, default=24, help="refill radius around the runner (old ghost edge)")
    ap.add_argument("--preview", action="store_true", help="write sheets/plate_temporal.jpg only, do not save")
    a = ap.parse_args()
    d = RENDERS / a.shot / "assets"
    src_npz = d / "task_pre_temporal.npz" if (d / "task_pre_temporal.npz").exists() else d / "task.npz"
    with np.load(src_npz) as t:
        T = {k: t[k] for k in t.files}
    S, P, holes = T["source"], T["clean_plate"].copy(), T["plate_holes"]
    people = T["runner"] | T["other"]
    n, H, W = holes.shape
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * a.dil + 1,) * 2)
    bad = np.stack([cv2.dilate(p.astype(np.uint8), k) for p in people]).astype(bool)
    kn = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * a.need_dil + 1,) * 2)
    gray = np.stack([cv2.cvtColor(x, cv2.COLOR_RGB2GRAY) for x in S]).astype(np.float32)
    static = cv2.dilate((gray.std(0) < 6).astype(np.uint8), np.ones((15, 15), np.uint8)).astype(bool)  # score bug, logos
    bgmask = [(~(bad[f] | static)).astype(np.uint8) * 255 for f in range(n)]
    # A[f] maps frame f -> frame 0 coordinates (chain of consecutive background affines)
    A = [np.eye(3)]
    for f in range(1, n):
        A.append(A[-1] @ step_affine(S[f - 1], S[f], bgmask[f - 1], bgmask[f]))
    filled_pct = []
    for f in range(n):
        need = holes[f] | cv2.dilate(T["runner"][max(0, f - a.tspan):f + a.tspan + 1].any(0).astype(np.uint8), kn).astype(bool)
        if not need.any():
            filled_pct.append(0.0)
            continue
        tot = need.sum()
        acc = np.zeros((H, W, 3), np.float32)
        got = np.zeros((H, W), bool)
        for dd in range(2, a.max_d + 1):
            for g in (f - dd, f + dd):
                if not (0 <= g < n) or not need.any():
                    continue
                h = np.linalg.inv(A[f]) @ A[g]  # g -> f
                wimg = cv2.warpPerspective(S[g], h, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
                wok = cv2.warpPerspective(bgmask[g], h, (W, H), flags=cv2.INTER_NEAREST, borderValue=0) > 0
                wok = cv2.erode(wok.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
                take = need & wok
                acc[take] = wimg[take]
                got |= take
                need &= ~take
        new = P[f].astype(np.float32)
        new[got] = acc[got]
        # feather: blend 4 px across the got boundary
        alpha = cv2.GaussianBlur(got.astype(np.float32), (9, 9), 0)[..., None]
        P[f] = np.clip(alpha * new + (1 - alpha) * P[f].astype(np.float32), 0, 255).astype(np.uint8)
        filled_pct.append(round(100 * got.sum() / tot, 1))
    print("hole pixels refilled % (every 8th frame):", filled_pct[::8])
    sh = RENDERS / a.shot / "sheets"
    sh.mkdir(exist_ok=True)
    fr = [10, 30, 36, 42, 60]
    old = T["clean_plate"]
    cv2.imwrite(str(sh / "plate_temporal.jpg"),
                np.vstack([np.hstack([cv2.resize(x[f], (W // 3, H // 3)) for f in fr]) for x in (old, P)])[:, :, ::-1])
    if a.preview:
        return
    if not (d / "task_pre_temporal.npz").exists():
        shutil.copy(d / "task.npz", d / "task_pre_temporal.npz")
    T["clean_plate"] = P
    np.savez_compressed(d / "task.npz", **T)
    print("saved", d / "task.npz")


if __name__ == "__main__":
    main()
