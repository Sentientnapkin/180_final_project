"""Anti-rider bundle pass for one-way ANIMAL -> HUMAN football shots.

During the animal phase the envelope is the whole (dilated) runner silhouette, so VACE fills the grey area above the
mascot with an invented football player ("rider"). This pass copies a built bundle and, for every frame before the
transition, replaces the generated area outside the dilated mascot footprint with the carrier-removed clean plate
(mask -> keep). During the transition window [t0, t1) the human envelope opens progressively from the footprint top
up to the envelope top. Locked (mask=0) pixels are never touched.

HUMAN -> ANIMAL (reverse=True, psu) shots are mirrored: the bundle / plate / footprint are flipped to one-way role time,
filled, and flipped back. --j3 NAME writes that J-3way preset (fb_shots.J3_PRESETS, reversed for reverse shots) as the
dst bundle's j3_oneway.json, so the ramp matches the envelope opening.

usage: fb_plate_fill.py --shot uw_hl1_81w --src b2 --dst b3 [--t0 30 --t1 46 --margin 14] [--j3 slow]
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
from fb_shots import J3_PRESETS, RENDERS, SHOTS  # noqa: E402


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


def fill_human(video, mask, source, runner, h0, h1, margin, ramp):
    """Anti-two-body pass for the HUMAN phase (role time f >= h0): outside the dilated real-runner mask the bundle
    keeps the source (mask -> keep), so the animal cannot grow beside a still-human player. Over [h0, h1) the
    allowed area widens from margin (at h1) to margin + ramp (at h0); before h0 nothing is touched."""
    import cv2
    n = len(video)
    stats = {}
    for f in range(max(h0, 0), n):
        gen = mask[f] > 127
        if not gen.any() or not runner[f].any():
            continue
        m = margin if f >= h1 else int(round(margin + ramp * (h1 - f) / max(h1 - h0, 1)))
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * m + 1,) * 2)
        allow = cv2.dilate(runner[f].astype(np.uint8), k).astype(bool)
        region = gen & ~allow
        video[f][region] = source[f][region]
        mask[f][region] = 0
        stats[f] = round(float(region.mean() * 100), 2)
    return stats


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--shot", required=True)
    ap.add_argument("--src", default="b2")
    ap.add_argument("--dst", default="b3")
    ap.add_argument("--t0", type=int, default=30)
    ap.add_argument("--t1", type=int, default=46)
    ap.add_argument("--margin", type=int, default=14)
    ap.add_argument("--direction", choices=("animal_to_player", "player_to_animal"),
                    help="player_to_animal (H2A, needs reverse=True): mirrored fill = anti-rider collapse of the upper human "
                         "envelope (t0..t1, ~30 f, clean-plate back-fill) PLUS the upright-player clamp (h0/h1 default "
                         "to t1-12 / t1+2) so no animal body grows beside the still-human player")
    ap.add_argument("--h0", type=int, help="role-time start of the human-side clamp (fill_human); off if unset")
    ap.add_argument("--h1", type=int, help="role-time frame from which the clamp is tight (margin only)")
    ap.add_argument("--hmargin", type=int, default=16)
    ap.add_argument("--hramp", type=int, default=60)
    ap.add_argument("--j3", choices=sorted(J3_PRESETS), help="write this J-3way preset into the dst bundle")
    a = ap.parse_args()
    s = SHOTS[a.shot]
    if s.get("twoway"):
        sys.exit("fb_plate_fill: only one-way shots are supported")
    rev = bool(s.get("reverse"))
    if a.direction == "player_to_animal":
        if not rev:
            sys.exit("fb_plate_fill: player_to_animal needs a reverse=True shot")
        if a.h0 is None:
            a.h0, a.h1 = a.t1 - 12, a.t1 + 2
    d = RENDERS / a.shot
    src, dst = d / "bundles" / a.src, d / "bundles" / a.dst
    if dst.exists():
        shutil.rmtree(dst)
    shutil.copytree(src, dst)
    with np.load(d / "assets/task.npz") as t:
        plate = t["clean_plate"]
        source, runner = t["source"], t["runner"]
    with np.load(d / "assets/regions.npz") as r:
        foot = r["animal_alpha"]
    with np.load(dst / "bundle.npz") as b:
        bd = {k: b[k] for k in b.files}
    if rev:  # work in one-way role time (animal first), flip back afterwards
        plate, foot = plate[::-1], foot[::-1]
        source, runner = source[::-1], runner[::-1]
        bd["video"], bd["mask"] = bd["video"][::-1].copy(), bd["mask"][::-1].copy()
    stats = fill(bd["video"], bd["mask"], plate, foot, a.t0, a.t1, a.margin)
    hstats = (fill_human(bd["video"], bd["mask"], source, runner, a.h0, a.h1 if a.h1 is not None else a.h0,
                         a.hmargin, a.hramp) if a.h0 is not None else {})
    if rev:
        bd["video"], bd["mask"] = bd["video"][::-1].copy(), bd["mask"][::-1].copy()
    if a.j3:
        w = J3_PRESETS[a.j3]
        (dst / "j3_oneway.json").write_text(json.dumps({"weights": w[::-1] if rev else w}))
    from morph_study_bundle import write_npz
    write_npz(dst / "bundle.npz", **bd)
    rep = {"src": a.src, "reverse": rev, "j3": a.j3, "t0": a.t0, "t1": a.t1, "margin": a.margin, "direction": a.direction, "plate_filled_pct": stats,
           "h0": a.h0, "h1": a.h1, "hmargin": a.hmargin, "hramp": a.hramp, "human_clamp_pct": hstats}
    (dst / "plate_fill.json").write_text(json.dumps(rep))
    print(json.dumps({k: v for k, v in rep.items() if k not in ("plate_filled_pct", "human_clamp_pct")}), "filled% f0/f20/f40:",
          stats[0] if stats else None, stats[20] if len(stats) > 20 else None, stats[40] if len(stats) > 40 else None)


if __name__ == "__main__":
    main()
