#!/usr/bin/env python3
"""Seed-screen montage: one row per run (final.mp4), cropped to the corridor bbox, at fixed frames.

  fb_montage.py --runs DIR1 DIR2 ... --bundle BUNDLE --out montage.jpg [--frames 2,16,28,36,44,52,60,70,78]
"""
import argparse
from pathlib import Path

import cv2
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--runs", nargs="+", type=Path, required=True)
ap.add_argument("--bundle", type=Path, required=True)
ap.add_argument("--out", type=Path, required=True)
ap.add_argument("--frames", default="2,16,28,36,44,52,60,70,78")
ap.add_argument("--tw", type=int, default=170)
a = ap.parse_args()
fr_idx = [int(x) for x in a.frames.split(",")]
with np.load(a.bundle / "regions.npz") as r:
    cor = r["corridor"].astype(bool)
rows = []
for d in a.runs:
    cap = cv2.VideoCapture(str(d / "final.mp4"))
    fr = []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        fr.append(f)
    tiles = []
    for i in fr_idx:
        ys, xs = np.where(cor[max(0, i - 2):i + 3].any(0))
        pad = 12
        y0, y1 = max(0, ys.min() - pad), min(cor.shape[1], ys.max() + pad)
        x0, x1 = max(0, xs.min() - pad), min(cor.shape[2], xs.max() + pad)
        side = max(y1 - y0, x1 - x0)
        cy, cx = (y0 + y1) // 2, (x0 + x1) // 2
        y0, x0 = max(0, cy - side // 2), max(0, cx - side // 2)
        crop = fr[i][y0:y0 + side, x0:x0 + side]
        t = cv2.resize(crop, (a.tw, a.tw), interpolation=cv2.INTER_AREA)
        cv2.putText(t, str(i), (3, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 255), 1)
        tiles.append(t)
    row = np.hstack(tiles)
    cv2.putText(row, d.name.rsplit("_", 1)[-1], (3, a.tw - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 2)
    rows.append(row)
cv2.imwrite(str(a.out), np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 80])
print(a.out)
