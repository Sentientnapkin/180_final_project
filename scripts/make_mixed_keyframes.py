#!/usr/bin/env python3
"""Assemble a 49 f k0..k5 keyframe set from existing keyframe PNGs, re-placing any key onto another frame.

Each slot is ``SRC_PNG@SRC_FRAME[@SRC_SET]`` -> placed at the slot's target frame (``--frames``). The
creature is cut out against the clean plate of its own set/frame (|key - plate|, largest component, cut
below the ground line; ``export_keyframes.creature_mask``), scaled uniformly about its bottom-centre into the
target box on the target frame's ground line (k2/k3: lion box; k1/k4: midpoint of runner and lion boxes),
shrunk until >= 99.5 % lies inside R2, pasted on the 49 f clean plate and given source R3 (18 px feather).
A key whose set is 49 and whose frame equals the target is copied unchanged.

``--lmatch S`` (0.3-0.4): L-channel-only (CIELAB) mean match of the k1/k4 creatures toward the pooled
k2/k3 creature statistics at strength S (no chroma change), against exposure pops at hybrid locks.

  make_mixed_keyframes.py --out DIR --frames 0,13,21,28,37,48 \
      --k1 W/keyframes49_gemini/k1.png@13 --k2 W/keyframes49/k2.png@21 --k3 W/keyframes49/k3.png@28 \
      --k4 W/keyframes81_gemini/k4.png@61@81 [--lmatch 0.35]
"""
import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

BASE = Path("/data/backups/rganapa/Sebastian/morph_runs")
W35 = BASE / "visual_experiments/track_a/wave3_5"
sys.path.insert(0, str(W35 / "gemini"))
from export_keyframes import bbox, composite, creature_mask  # noqa: E402

SETS = {49: (BASE / "inputs_mirror/repo/data/study/replacement-beach-panther/task.npz",
             BASE / "visual_experiments/beach_ceiling/regions.npz"),
        81: (W35 / "beach81/task81.npz", W35 / "beach81/regions81.npz")}


def load_set(n):
    task, reg = SETS[n]
    with np.load(task) as t, np.load(reg) as r:
        return dict(source=t["source"], plate=t["clean_plate"], r1=r["r1"].astype(bool), r2=r["r2"].astype(bool),
                    lion=r["animal_alpha"] > 0.5, foot=r["foot_fit"].astype(float))


def read(path):
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError(f"cannot read {path}")
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def place(rgb, mask, dst, f, slot):
    """Scale/translate the masked creature into the target box of 49 f frame f; paste on its plate."""
    b = bbox(mask)
    tgt = bbox(dst["lion"][f]) if slot in (2, 3) else 0.5 * bbox(dst["r1"][f]) + 0.5 * bbox(dst["lion"][f])
    foot = float(dst["foot"][f])
    w, h = b[2] - b[0], b[3] - b[1]
    s = min((tgt[2] - tgt[0]) / w, (tgt[3] - tgt[1]) / h, 1.25)
    cx = (tgt[0] + tgt[2]) / 2
    r2 = dst["r2"][f]
    for _ in range(60):
        M = np.float32([[s, 0, cx - s * (b[0] + b[2]) / 2], [0, s, foot - s * b[3]]])
        mw = cv2.warpAffine(mask.astype(np.float32), M, mask.shape[::-1], flags=cv2.INTER_LINEAR)
        inside = float((mw * r2).sum() / max(mw.sum(), 1))
        if inside >= 0.995:
            break
        s *= 0.97
    gw = cv2.warpAffine(rgb, M, mask.shape[::-1], flags=cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR)
    a = cv2.GaussianBlur(mw, (5, 5), 0)[..., None]
    out = np.clip(np.rint(gw * a + dst["plate"][f] * (1 - a)), 0, 255).astype(np.uint8)
    return out, mw > 0.5, dict(scale=round(float(s), 3), box_raw=[int(v) for v in b],
                               target_box=[int(v) for v in tgt], inside_r2=round(inside, 4))


def lab_l(img):
    return cv2.cvtColor(img, cv2.COLOR_RGB2LAB)[..., 0].astype(np.float32)


def lmatch(img, mask, mu_t, sd_t, strength):
    lab = cv2.cvtColor(img, cv2.COLOR_RGB2LAB).astype(np.float32)
    L = lab[..., 0]
    mu, sd = L[mask].mean(), L[mask].std() + 1e-6
    target = L + (mu_t - mu)  # mean shift only: std scaling blew out highlights into white patches
    a = cv2.GaussianBlur(mask.astype(np.float32), (0, 0), 2.0) * strength
    lab[..., 0] = L * (1 - a) + target * a
    out = cv2.cvtColor(np.clip(np.rint(lab), 0, 255).astype(np.uint8), cv2.COLOR_LAB2RGB)
    return out, dict(L_mean_before=round(float(mu), 1), L_std_before=round(float(sd), 1),
                     L_mean_after=round(float(lab_l(out)[mask].mean()), 1))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--frames", default="0,13,21,28,37,48", help="Target frames of k0..k5 (49 f).")
    for i in range(1, 5):
        ap.add_argument(f"--k{i}", required=True, help="PNG@SRC_FRAME[@SET 49|81]")
    ap.add_argument("--lmatch", type=float, default=0.0)
    a = ap.parse_args()
    frames = [int(v) for v in a.frames.split(",")]
    sets = {49: load_set(49)}
    dst = sets[49]
    keys, masks, info = [], {}, {}
    for i in range(6):
        f = frames[i]
        if i in (0, 5):
            keys.append(dst["source"][f])
            continue
        path, sf, *rest = getattr(a, f"k{i}").split("@")
        sf, n = int(sf), int(rest[0]) if rest else 49
        if n not in sets:
            sets[n] = load_set(n)
        src = sets[n]
        rgb = read(path)
        m = None
        for thr in (38, 50, 65, 80):
            m = creature_mask(rgb, src["plate"][sf], src["foot"][sf], thr)
            bb = bbox(m)
            if bb[2] - bb[0] < 0.75 * m.shape[1]:
                break
        if n == 49 and sf == f:
            img, masks[i] = rgb.copy(), m
            info[f"k{i}"] = dict(src=path, src_frame=sf, frame=f, placed=False)
        else:
            img, masks[i], fit = place(rgb, m, dst, f, i)
            img = composite(img, dst["source"][f], dst["r2"][f])
            info[f"k{i}"] = dict(src=path, src_frame=sf, src_set=n, frame=f, placed=True, fit=fit)
        keys.append(img)
    if a.lmatch > 0:
        pooled = np.concatenate([lab_l(keys[i])[masks[i]] for i in (2, 3)])
        for i in (1, 4):
            keys[i], st = lmatch(keys[i], masks[i], pooled.mean(), pooled.std(), a.lmatch)
            keys[i] = composite(keys[i], dst["source"][frames[i]], dst["r2"][frames[i]])
            info[f"k{i}"]["lmatch"] = dict(strength=a.lmatch, target_mean=round(float(pooled.mean()), 1), **st)
    a.out.mkdir(parents=True, exist_ok=True)
    tiles = []
    for i, img in enumerate(keys):
        cv2.imwrite(str(a.out / f"k{i}.png"), cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
        t = img.copy()
        cv2.putText(t, f"k{i} f{frames[i]}", (8, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 0), 2)
        tiles.append(t)
    sheet = np.concatenate([np.concatenate(tiles[:3], 1), np.concatenate(tiles[3:], 1)], 0)
    cv2.imwrite(str(a.out / "keyframes_sheet.jpg"), cv2.cvtColor(cv2.resize(sheet, None, fx=0.6, fy=0.6),
                cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 88])
    meta = dict(timing=49, frames=frames, per_key=info, lmatch=a.lmatch,
                paths={f"k{i}": str(a.out / f"k{i}.png") for i in range(6)})
    (a.out / "keyframes.json").write_text(json.dumps(meta, indent=2))
    print(json.dumps(info))


if __name__ == "__main__":
    sys.exit(main())
