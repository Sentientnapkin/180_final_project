"""Anti-rider bundle pass for one-way ANIMAL -> HUMAN football shots.

During the animal phase the envelope is the whole (dilated) runner silhouette, so VACE fills the grey area above the
mascot with an invented football player ("rider"). This pass copies a built bundle and, for every frame before the
transition, replaces the generated area outside the dilated mascot footprint with the carrier-removed clean plate
(mask -> keep). During the transition window [t0, t1) the human envelope opens progressively from the footprint top
up to the envelope top. Locked (mask=0) pixels are never touched.

usage: fb_plate_fill.py --shot uw_hl1_81w --src b2 --dst b3 [--t0 30 --t1 46 --margin 14]
"""
import argparse
import json
import shutil
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
from fb_shots import RENDERS, SHOTS  # noqa: E402


def _rows(m):
    ys = np.where(m.any(1))[0]
    return (int(ys[0]), int(ys[-1])) if len(ys) else (None, None)


def fill(video, mask, plate, foot, t0, t1, margin):
    import cv2
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * margin + 1,) * 2)
    n = len(video)
    stats = []
    for f in range(min(t1, n)):
        gen = mask[f] > 127
        if not gen.any():
            stats.append(0.0)
            continue
        fp = cv2.dilate((foot[f] > 0.5).astype(np.uint8), k).astype(bool)
        region = gen & ~fp
        if f >= t0:  # open the human envelope progressively from the footprint top up to the envelope top
            fy, _ = _rows(fp)
            ey, _ = _rows(gen)
            if fy is None or ey is None:
                continue
            t = (f - t0 + 1) / max(t1 - t0, 1)
            cut = int(round(fy - t * (fy - ey)))
            rows = np.zeros_like(region)
            rows[:max(cut, 0)] = True
            region &= rows
        video[f][region] = plate[f][region]
        mask[f][region] = 0
        stats.append(round(float(region.mean() * 100), 2))
    return stats


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--shot", required=True)
    ap.add_argument("--src", default="b2")
    ap.add_argument("--dst", default="b3")
    ap.add_argument("--t0", type=int, default=30)
    ap.add_argument("--t1", type=int, default=46)
    ap.add_argument("--margin", type=int, default=14)
    a = ap.parse_args()
    s = SHOTS[a.shot]
    if s.get("reverse") or s.get("twoway"):
        sys.exit("fb_plate_fill: only one-way ANIMAL -> HUMAN shots are supported")
    d = RENDERS / a.shot
    src, dst = d / "bundles" / a.src, d / "bundles" / a.dst
    if dst.exists():
        shutil.rmtree(dst)
    shutil.copytree(src, dst)
    with np.load(d / "assets/task.npz") as t:
        plate = t["clean_plate"]
    with np.load(d / "assets/regions.npz") as r:
        foot = r["animal_alpha"]
    with np.load(dst / "bundle.npz") as b:
        bd = {k: b[k] for k in b.files}
    stats = fill(bd["video"], bd["mask"], plate, foot, a.t0, a.t1, a.margin)
    from morph_study_bundle import write_npz
    write_npz(dst / "bundle.npz", **bd)
    rep = {"src": a.src, "t0": a.t0, "t1": a.t1, "margin": a.margin, "plate_filled_pct": stats}
    (dst / "plate_fill.json").write_text(json.dumps(rep))
    print(json.dumps({k: v for k, v in rep.items() if k != "plate_filled_pct"}), "filled% f0/f20/f40:",
          stats[0] if stats else None, stats[20] if len(stats) > 20 else None, stats[40] if len(stats) > 40 else None)


if __name__ == "__main__":
    main()
