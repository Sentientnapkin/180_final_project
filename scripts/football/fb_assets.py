#!/usr/bin/env python3
"""Football shot assets: camera-aligned task (ball carrier only) + an animal-sized footprint and widened regions.

Step 1 calls ``build_football_task.py`` (SAM 2 carrier / other-player tracking, per-frame homography-aligned clean
plates from neighbour frames, score-bug band = r3). Step 2 (this file) adds, per frame, a synthetic mascot
footprint ``animal_alpha``: a rounded body box sized from the MASCOT (not the player's silhouette) in units of the
carrier's on-screen height, standing on the carrier's ground line and centred on the carrier, so the envelope /
Qwen masks have room for longhorn horns or shrink for a bulldog. ``r2`` / ``wide`` are widened to cover it (minus
the other players and the score bug), so other players stay real and the bug stays outside the mask.

  fb_assets.py --shot uw_hl1 --animal husky --prompts prompts.json --out renders/uw_hl1/assets [--skip-task]
"""
import argparse
import json
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
SCRIPTS = HERE.parent
sys.path.insert(0, str(SCRIPTS))
sys.path.insert(0, str(SCRIPTS.parent))
CAND = Path("/data/backups/rganapa/Sebastian/morph_runs/football/candidates")

# mascot body box in units of the carrier's on-screen height: (height, length, extra top for horns/ears)
ANIMALS = {
    "husky": (0.62, 1.05, 0.0),
    "bulldog": (0.46, 0.80, 0.0),
    "tiger": (0.70, 1.45, 0.0),
    "golden bear": (0.80, 1.30, 0.0),
    "mountain lion": (0.62, 1.35, 0.0),
    "longhorn": (0.95, 1.55, 0.22),
}


def footprint(runner, animal, smooth=2.0):
    """[N,H,W] bool runner -> [N,H,W] bool mascot footprint (rounded box on the runner's ground line)."""
    n, h, w = runner.shape
    ah, al, top_extra = ANIMALS[animal]
    boxes = []
    for m in runner:
        ys, xs = np.where(m)
        boxes.append([xs.min(), ys.min(), xs.max(), ys.max()] if len(xs) else [np.nan] * 4)
    b = np.asarray(boxes, float)
    ok = ~np.isnan(b[:, 0])
    idx = np.arange(n)
    b = np.stack([np.interp(idx, idx[ok], b[ok, j]) for j in range(4)], 1)
    b = cv2.GaussianBlur(b[:, None, :], (1, 0), smooth)[:, 0, :] if smooth else b
    out = np.zeros((n, h, w), bool)
    for i, (x0, y0, x1, y1) in enumerate(b):
        ph = max(y1 - y0, 8.0)
        cx, ground = 0.5 * (x0 + x1), y1
        bw = max(al * ph, x1 - x0)
        bh = (ah + top_extra) * ph
        X0, X1 = int(cx - bw / 2), int(cx + bw / 2)
        Y0, Y1 = int(ground - bh), int(ground)
        m = np.zeros((h, w), np.uint8)
        rad = max(2, int(0.22 * (Y1 - Y0)))
        cv2.rectangle(m, (X0 + rad, Y0), (X1 - rad, Y1), 1, -1)
        cv2.rectangle(m, (X0, Y0 + rad), (X1, Y1), 1, -1)
        for c in ((X0 + rad, Y0 + rad), (X1 - rad, Y0 + rad)):
            cv2.circle(m, c, rad, 1, -1)
        out[i] = m.astype(bool)
    return out


def cast_shadow(frames, runner, players, reach=1.0, dark=0.62, near=40):
    """Measured carrier cast shadow: pixels in a ground band around the feet (+-reach * player height
    sideways) darker than ``dark`` x the band's median luminance, connected to the dilated carrier."""
    n, h, w = runner.shape
    out = np.zeros_like(runner)
    kn = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * near + 1,) * 2)
    for i in range(n):
        ys, xs = np.where(runner[i])
        if not len(xs):
            continue
        ph = ys.max() - ys.min()
        x0, x1 = int(max(0, xs.min() - reach * ph)), int(min(w, xs.max() + reach * ph))
        y0, y1 = int(max(0, ys.max() - 0.35 * ph)), int(min(h, ys.max() + 0.2 * ph))
        L = cv2.cvtColor(frames[i], cv2.COLOR_RGB2LAB)[..., 0].astype(np.float32)
        band = np.zeros((h, w), bool)
        band[y0:y1, x0:x1] = True
        band &= ~players[i]
        if band.sum() < 100:
            continue
        med = np.median(L[band])
        d = (band & (L < dark * med)).astype(np.uint8)
        d = cv2.morphologyEx(d, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        d = cv2.morphologyEx(d, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
        touch = cv2.dilate(runner[i].astype(np.uint8), kn).astype(bool)
        k, lab = cv2.connectedComponents(d)
        for c in range(1, k):
            comp = lab == c
            if (comp & touch).any() and comp.sum() > 30:
                out[i] |= comp
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--shot", required=True)
    ap.add_argument("--animal", required=True, choices=sorted(ANIMALS))
    ap.add_argument("--prompts", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--bug-rows", type=int, default=40)
    ap.add_argument("--radius", type=int, default=12)
    ap.add_argument("--pad", type=int, default=24, help="footprint dilation (px) before widening r2")
    ap.add_argument("--shadow", action="store_true", help="measure the carrier's cast shadow into regions shadow")
    ap.add_argument("--skip-task", action="store_true", help="reuse an existing <out>/task.npz")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    if not a.skip_task:  # build_football_task in-process; every non-"runner" SAM 2 object counts as "other"
        import build_football_task as bft
        seg = bft.segment

        def seg_all(frames, prompts):
            m = seg(frames, prompts)
            others = [v for k, v in m.items() if k != "runner"]
            return {"runner": m["runner"], "other": np.any(others, 0) if others else np.zeros_like(m["runner"])}
        bft.segment = seg_all
        argv = sys.argv
        sys.argv = ["build_football_task.py", "--video", str(CAND / f"{a.shot}.mp4"), "--prompts", str(a.prompts),
                    "--out", str(a.out), "--radius", str(a.radius), "--bug-rows", str(a.bug_rows)]
        bft.main()
        sys.argv = argv
    with np.load(a.out / "task.npz") as t:
        src, other = t["source"], t["other"].astype(bool)
    with np.load(a.out / "regions.npz") as r:
        reg = {k: r[k] for k in r.files}
    runner, r3 = reg["r1"].astype(bool), reg["r3"].astype(bool)
    fp = footprint(runner, a.animal)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * a.pad + 1,) * 2)
    grow = np.stack([cv2.dilate(m.astype(np.uint8), k).astype(bool) for m in fp])
    from build_football_task import snap_blocks
    r2 = np.stack([snap_blocks(m) for m in (reg["r2"].astype(bool) | grow)]) & ~r3 & ~other
    if a.shadow:
        sh = cast_shadow(src, runner, runner | other) & ~r3 & ~other
        r2 |= np.stack([snap_blocks(cv2.dilate(m.astype(np.uint8), np.ones((17, 17), np.uint8)).astype(bool)) for m in sh]) & ~r3 & ~other
        reg["shadow"] = sh
    reg.update(r2=r2, wide=r2.copy(), animal_alpha=fp.astype(np.float32))
    np.savez_compressed(a.out / "regions.npz", **reg)
    tiles = []
    for f in np.linspace(0, len(src) - 1, 6).round().astype(int):
        im = src[f].copy()
        for m, c in ((reg["shadow"][f].astype(bool), (0, 255, 255)), (r2[f], (60, 255, 120)), (fp[f], (255, 200, 0)), (runner[f], (255, 0, 255)), (other[f], (255, 0, 0))):
            cs, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(im, cs, -1, c, 2)
        cv2.putText(im, f"f{f}", (8, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 0), 2)
        tiles.append(cv2.resize(im, (416, 240), interpolation=cv2.INTER_AREA))
    sheet = np.vstack([np.hstack(tiles[:3]), np.hstack(tiles[3:])])
    cv2.imwrite(str(a.out / "footprint_check.jpg"), cv2.cvtColor(sheet, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 88])
    rep = {"shot": a.shot, "animal": a.animal, "runner_px_mean": float(runner.sum((1, 2)).mean()),
           "footprint_px_mean": float(fp.sum((1, 2)).mean()), "r2_pct": round(100 * float(r2.mean()), 2)}
    (a.out / "footprint.json").write_text(json.dumps(rep, indent=1))
    print(json.dumps(rep))


if __name__ == "__main__":
    main()
