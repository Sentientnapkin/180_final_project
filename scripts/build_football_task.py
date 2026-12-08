#!/usr/bin/env python3
"""Football (broadcast, panning camera) -> task.npz + regions.npz for the morph pipeline.

Ball carrier only: SAM 2 tracks the carrier (``runner``) and, separately, any other prompted
player (``other``) so the plate never borrows pixels from a second moving player. The camera pans
fast, so a single stabilized mosaic is implausible (and parallax / zoom break it); instead each
frame gets its own camera-aligned clean plate: neighbours t+-1..t+-R are warped into frame t by a
homography fitted on the static background (players and the bottom score-bug band excluded) and
the per-pixel median is taken over the neighbours where that pixel is not covered by a player.
Pixels never observed fall back to cv2.inpaint (reported as plate_holes).

  build_football_task.py --video uw_hl1.mp4 --prompts prompts.json --out DIR [--radius 12] [--bug-rows 40]

prompts.json: list of {"obj": "runner"|"other", "frame", "points", "labels", "box"} (stage1 Prompt).
Writes DIR/task.npz (source, clean_plate, plate_holes, runner, other), DIR/regions.npz (r1, r2, wide,
shadow, r3 = score-bug band), DIR/preview_plate.mp4, DIR/plate_check.jpg.
"""
import argparse
import json
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))


def read_frames(path):
    cap = cv2.VideoCapture(str(path))
    frames = []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        frames.append(cv2.cvtColor(f, cv2.COLOR_BGR2RGB))
    cap.release()
    return np.stack(frames)


def segment(frames, prompts_path):
    from morph.stage1 import SAM2VideoSegmenter, load_prompts
    seg = SAM2VideoSegmenter("facebook/sam2.1-hiera-large")
    return seg.segment(frames, load_prompts(prompts_path), exclusive_parts=False)


def pair_homography(src, dst, excl_src, excl_dst, sift):
    """H mapping src pixels -> dst pixels from background features (None if too weak)."""
    ka, da = sift.detectAndCompute(cv2.cvtColor(src, cv2.COLOR_RGB2GRAY), (~excl_src).astype(np.uint8) * 255)
    kb, db = sift.detectAndCompute(cv2.cvtColor(dst, cv2.COLOR_RGB2GRAY), (~excl_dst).astype(np.uint8) * 255)
    if da is None or db is None or len(ka) < 20 or len(kb) < 20:
        return None, 0
    matches = cv2.BFMatcher().knnMatch(da, db, k=2)
    good = [m for m, n in (p for p in matches if len(p) == 2) if m.distance < 0.75 * n.distance]
    if len(good) < 20:
        return None, len(good)
    a = np.float32([ka[m.queryIdx].pt for m in good])
    b = np.float32([kb[m.trainIdx].pt for m in good])
    H, inl = cv2.findHomography(a, b, cv2.RANSAC, 3.0)
    return H, int(inl.sum()) if inl is not None else 0


def local_plates(frames, players, bug_rows, radius, min_inliers=40, dilate_px=12):
    n, h, w, _ = frames.shape
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * dilate_px + 1,) * 2)
    excl = np.stack([cv2.dilate(m.astype(np.uint8), k).astype(bool) for m in players])
    feat_excl = excl.copy()
    if bug_rows:
        feat_excl[:, h - bug_rows:] = True
    sift = cv2.SIFT_create(4000)
    plates = np.zeros_like(frames)
    holes = np.zeros((n, h, w), bool)
    stats = []
    for t in range(n):
        stack, valid = [], []
        used = 0
        for d in range(1, radius + 1):
            for s in (t - d, t + d):
                if not 0 <= s < n:
                    continue
                H, inl = pair_homography(frames[s], frames[t], feat_excl[s], feat_excl[t], sift)
                if H is None or inl < min_inliers:
                    continue
                warped = cv2.warpPerspective(frames[s], H, (w, h), flags=cv2.INTER_LINEAR)
                ok = cv2.warpPerspective((~excl[s]).astype(np.uint8), H, (w, h), flags=cv2.INTER_NEAREST,
                                         borderValue=0).astype(bool)
                stack.append(warped)
                valid.append(ok)
                used += 1
        need = excl[t]
        plate = frames[t].copy()
        if stack:
            S = np.stack(stack).astype(np.float32)
            V = np.stack(valid)
            S[~V] = np.nan
            med = np.nanmedian(S[:, need], axis=0)
            got = ~np.isnan(med).any(-1)
            fill = np.zeros((h, w), bool)
            fill[need] = got
            plate[fill] = np.clip(np.rint(med[got]), 0, 255).astype(np.uint8)
            hole = need & ~fill
        else:
            hole = need
        if hole.any():
            plate = cv2.inpaint(plate, hole.astype(np.uint8), 5, cv2.INPAINT_TELEA)
        plates[t], holes[t] = plate, hole
        stats.append({"t": t, "neighbours": used, "hole_px": int(hole.sum())})
    return plates, holes, stats


def carrier_only_plate(frames, plates, runner, dilate_px=12, feather=6):
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * dilate_px + 1,) * 2)
    out = frames.copy()
    for t in range(len(frames)):
        m = cv2.dilate(runner[t].astype(np.uint8), k).astype(np.float32)
        a = cv2.GaussianBlur(m, (0, 0), feather)[..., None] if feather else m[..., None]
        a = np.maximum(a, m[..., None])
        out[t] = np.clip(np.rint(plates[t] * a + frames[t] * (1 - a)), 0, 255).astype(np.uint8)
    return out


def snap_blocks(mask, block=8):
    from build_beach_bundle import snap_blocks as sb
    return sb(mask, block)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--video", required=True)
    ap.add_argument("--prompts", required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--radius", type=int, default=12, help="neighbour frames per side for the plate median")
    ap.add_argument("--bug-rows", type=int, default=40, help="bottom rows kept out of features / regions (score bug)")
    ap.add_argument("--r2-dilate", type=int, default=40)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    frames = read_frames(args.video)
    n, h, w, _ = frames.shape
    masks = segment(frames, args.prompts)
    runner = masks["runner"]
    other = masks.get("other", np.zeros_like(runner))
    players = runner | other
    plates, holes, stats = local_plates(frames, players, args.bug_rows, args.radius)
    r3 = np.zeros((n, h, w), bool)
    if args.bug_rows:
        r3[:, h - args.bug_rows:] = True
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * args.r2_dilate + 1,) * 2)
    r2 = np.stack([snap_blocks(cv2.dilate(m.astype(np.uint8), k).astype(bool)) for m in runner]) & ~r3 & ~other
    wide = r2.copy()
    shadow = np.zeros_like(runner)
    # clean_plate removes only the ball carrier: other players stay real (the bundle preserves the plate
    # outside the envelope, so a fully clean plate would delete the chaser); plate_all has every player removed.
    clean = carrier_only_plate(frames, plates, runner)
    np.savez_compressed(args.out / "task.npz", source=frames, clean_plate=clean, plate_all=plates, plate_holes=holes,
                        runner=runner, other=other)
    np.savez_compressed(args.out / "regions.npz", r1=runner, r2=r2, wide=wide, shadow=shadow, r3=r3)
    tiles = []
    for f in np.linspace(0, n - 1, 6).round().astype(int):
        ov = frames[f].copy()
        ov[runner[f]] = (0.5 * ov[runner[f]] + [0, 120, 0]).astype(np.uint8)
        ov[other[f]] = (0.5 * ov[other[f]] + [120, 0, 0]).astype(np.uint8)
        tiles.append(np.vstack([ov, clean[f]]))
    sheet = cv2.resize(np.hstack(tiles), None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
    cv2.imwrite(str(args.out / "plate_check.jpg"), cv2.cvtColor(sheet, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 88])
    tmp = args.out / "_plate_frames"
    tmp.mkdir(exist_ok=True)
    for i, p in enumerate(plates):
        cv2.imwrite(str(tmp / f"{i:05d}.png"), cv2.cvtColor(p, cv2.COLOR_RGB2BGR))
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-framerate", "16", "-i", str(tmp / "%05d.png"), "-pix_fmt",
                    "yuv420p", "-crf", "16", str(args.out / "preview_plate.mp4")], check=True)
    for p in tmp.iterdir():
        p.unlink()
    tmp.rmdir()
    report = {"frames": n, "size": [w, h], "runner_px_mean": float(runner.sum((1, 2)).mean()),
              "other_px_mean": float(other.sum((1, 2)).mean()), "hole_px_total": int(holes.sum()),
              "min_neighbours": min(s["neighbours"] for s in stats), "per_frame": stats}
    (args.out / "plate_report.json").write_text(json.dumps(report, indent=1))
    print(json.dumps({k: v for k, v in report.items() if k != "per_frame"}))


if __name__ == "__main__":
    main()
