#!/usr/bin/env python3
"""Two-layer (multi-subject) football composite: N single-subject renders of the SAME window -> one clip.

Each layer is a normal single-subject run (fb_post final.mp4: its render inside its corridor, real source elsewhere,
so the OTHER subject stays real in it). Per frame:
  support_L = pixels layer L changed vs the source (|final_L - source| > thr_change, cleaned) inside its corridor,
              plus its measured ground shadow  -> the layer is only ever used there (its subject + shadow)
  fg_L      = support_L where final_L differs from its own clean plate (the generated subject itself)
  foot_L    = foot-contact max_y of fg_L (98th percentile row, temporally median-smoothed; fallback runner bottom)
Pixels in one support take that layer; in several, the frontmost layer (larger foot_L) among those whose fg is
there wins (else the frontmost overall); elsewhere the source. Labels are feathered (Gaussian, ~2-3 px) and the
catch frames (the locked real tail) are the exact source frames.

  fb_layer.py --runs RUN_A RUN_B --out DIR [--catch 72-80]   (RUN = renders/<shot>/runs/<preset>_<bundle>_s<seed>)
"""
import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))


def _clean(m, open_px=3, close_px=7):
    m = cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_OPEN, np.ones((open_px, open_px), np.uint8))
    return cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((close_px, close_px), np.uint8)).astype(bool)


def _absdiff(a, b, blur=3):
    d = np.abs(a.astype(np.int16) - b.astype(np.int16)).max(-1).astype(np.uint8)
    return cv2.GaussianBlur(d, (blur, blur), 0) if blur > 1 else d


def foot_y(fg, fallback, q=98.0, k=5):
    """[N,H,W] bool -> [N] foot-contact row (q-th percentile of fg rows), median-smoothed over k frames."""
    n = len(fg)
    y = np.array([np.percentile(np.where(m.any(1))[0], q) if m.any() else np.nan for m in fg] if n else [], float)
    fb = np.asarray(fallback, float)
    y = np.where(np.isnan(y), fb, y)
    if k > 1 and n:
        p = np.pad(y, k // 2, mode="edge")
        y = np.array([np.median(p[i:i + k]) for i in range(n)])
    return y


def layer_masks(src, final, plate, corridor, shadow=None, thr_change=14, thr_fg=26):
    """-> support [N,H,W] bool, fg [N,H,W] bool for one layer."""
    n = len(src)
    sup = np.zeros(corridor.shape, bool)
    fg = np.zeros(corridor.shape, bool)
    for f in range(n):
        s = _clean(_absdiff(final[f], src[f]) > thr_change) & corridor[f]
        if shadow is not None:
            s |= shadow[f] & corridor[f]
        sup[f] = s
        fg[f] = s & _clean(_absdiff(final[f], plate[f]) > thr_fg)
    return sup, fg


def labels(sups, fgs, feet):
    """sups / fgs: [L][H,W] bool, feet: [L] -> [H,W] int label (0 = source, l + 1 = layer l)."""
    order = np.argsort(feet)  # back -> front: later assignments (front) overwrite
    lab = np.zeros(sups[0].shape, np.int32)
    count = np.sum(sups, 0)
    for l in order:
        lab[sups[l] & (count == 1)] = l + 1
    multi = count > 1
    for l in order:  # overlap, no fg anywhere -> the frontmost support
        lab[multi & sups[l]] = l + 1
    for l in order:  # overlap with a generated subject -> the frontmost layer whose subject is there
        lab[multi & sups[l] & fgs[l]] = l + 1
    return lab


def feather_blend(src, imgs, lab, sigma=1.2):
    """Soft one-hot of the label map (Gaussian, ~2-3 px), normalised; returns uint8 frame."""
    planes = [src] + list(imgs)
    w = np.stack([cv2.GaussianBlur((lab == i).astype(np.float32), (0, 0), sigma) for i in range(len(planes))])
    w /= np.maximum(w.sum(0), 1e-6)
    out = sum(w[i][..., None] * planes[i].astype(np.float32) for i in range(len(planes)))
    return np.clip(out, 0, 255).round().astype(np.uint8)


def composite(src, finals, plates, corridors, shadows=None, ground=None, catch=(), sigma=1.2, thr_change=14,
              thr_fg=26):
    """-> frames [N,H,W,3] uint8, report. finals/plates/corridors/shadows/ground: per-layer lists."""
    nl, n = len(finals), len(src)
    shadows = shadows or [None] * nl
    ground = ground or [np.full(n, np.nan)] * nl
    sups, fgs = zip(*[layer_masks(src, finals[l], plates[l], corridors[l], shadows[l], thr_change, thr_fg)
                      for l in range(nl)])
    feet = np.stack([foot_y(fgs[l], ground[l]) for l in range(nl)])
    out = np.empty_like(src)
    front, overlap = [], []
    for f in range(n):
        if f in catch:
            out[f] = src[f]
            front.append(-1)
            overlap.append(0.0)
            continue
        lab = labels([s[f] for s in sups], [g[f] for g in fgs], np.nan_to_num(feet[:, f], nan=-1))
        out[f] = feather_blend(src[f], [fi[f] for fi in finals], lab, sigma)
        front.append(int(np.nanargmax(np.nan_to_num(feet[:, f], nan=-1))))
        overlap.append(round(100 * float((np.sum([s[f] for s in sups], 0) > 1).mean()), 3))
    rep = {"front_layer": front, "overlap_pct": overlap, "foot_y": np.round(feet, 1).tolist(),
           "catch_exact": bool(all(np.array_equal(out[f], src[f]) for f in catch))}
    return out, rep


def run_paths(run):
    """renders/<shot>/runs/<preset>_<bundle>_s<seed> -> shot, bundle dir."""
    run = Path(run)
    shot = run.parents[1].name
    bundle = run.name.split("_", 1)[1].rsplit("_s", 1)[0]
    return shot, run.parents[1] / "bundles" / bundle


def parse_range(s):
    a, _, b = s.partition("-")
    return set(range(int(a), int(b or a) + 1))


def main():
    from fb_post import read, sheet, write
    from fb_shots import RENDERS, SHOTS
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", nargs="+", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--catch", default=None, help="exact-source frames, e.g. 72-80 (default: the shots' last key group)")
    ap.add_argument("--sigma", type=float, default=1.2)
    a = ap.parse_args()
    finals, plates, cors, shads, grounds, src = [], [], [], [], [], None
    for run in a.runs:
        shot, bdir = run_paths(run)
        with np.load(RENDERS / shot / "assets/task.npz") as t:
            src = t["source"] if src is None else src
            plates.append(t["clean_plate"])
        with np.load(bdir / "regions.npz") as r:
            cors.append(r["r2"].astype(bool) | r["wide"].astype(bool))
            shads.append(r["shadow"].astype(bool) if "shadow" in r.files else None)
            r1 = r["r1"].astype(bool)
        grounds.append([np.where(m.any(1))[0][-1] if m.any() else np.nan for m in r1])
        finals.append(read(run / "final.mp4"))
    catch = parse_range(a.catch or SHOTS[run_paths(a.runs[0])[0]]["key_frames"].split(",")[-1])
    out, rep = composite(src, finals, plates, cors, shads, grounds, catch, a.sigma)
    a.out.mkdir(parents=True, exist_ok=True)
    write(a.out / "final.mp4", out)
    write(a.out / "final_halfspeed.mp4", out, 8)
    sheet(out, a.out / "sheet.jpg", label=" + ".join(r.name for r in a.runs))
    rep["runs"] = [str(r) for r in a.runs]
    (a.out / "layer.json").write_text(json.dumps(rep))
    print(json.dumps({k: rep[k] for k in ("catch_exact", "runs")}))


if __name__ == "__main__":
    main()
