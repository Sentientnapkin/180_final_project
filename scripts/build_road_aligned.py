#!/usr/bin/env python3
"""Wave 3.5 Step 1.3: direction-matched Road Runner bundle + facing verification.

Re-derives final_showcase/direction_fix/prep.py into ``--out`` and measures (rather than assumes)
the facing of the road runner and of the road lion anchor:

* runner travel direction: camera pan from phase correlation of consecutive clean-plate frames
  (a tracking camera pans with the runner, so the background drifts opposite to travel);
* runner facing: head centroid minus torso centroid (runner_part_masks drops mis-tracked heads);
* lion facing: x of the darkest 15 % of lion pixels (the dark mane / head) minus the lion centroid.

Writes regions_road.npz, road_roundtrip_tight.npz (VACE bundle, locks 0-4 / 45-48 source and
eroded lion 21-28), road_anchor_lion_left.mp4, road_j_prompts.json, facing_check.json and
road_facing_side_by_side.jpg (runner crop | lion crop per frame with measured arrows).
"""
import argparse
import json
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_beach_bundle import animal_fg, dilate, erode, hull, snap_blocks, tight_corridor  # noqa: E402
from latent_anchoring import runner_part_masks  # noqa: E402
from morph_study_bundle import validate_conditioning, write_bundle  # noqa: E402

TASK = "/data/backups/rganapa/Sebastian/morph_runs/inputs_mirror/repo/data/study/replacement-dev-gait/task.npz"
_MAN = "a man in a black t-shirt and black shorts"
_LION = "a photorealistic adult male lion with a tan coat and dark mane"
_SCENE = "Side view, steady tracking camera, bright sunlight"
PROMPT = (f"One single figure only: {_MAN} runs to the left along a sunny asphalt road beside a dry rocky "
          f"hillside; in one continuous motion he leans forward, drops onto all fours and the same single body "
          f"moves on as {_LION} in a natural four-legged gait, then rises back onto two legs and finishes the run "
          f"upright as the same man. Only one subject is ever in frame. {_SCENE}, feet and paws pressing onto "
          "the asphalt with crisp contact shadows.")
PROMPT_H = (f"One single figure only: {_MAN} runs to the left along a sunny asphalt road beside a dry rocky "
            f"hillside with a natural running stride. {_SCENE}, feet pressing onto the asphalt with crisp "
            "contact shadows.")
PROMPT_A = (f"One single animal only: {_LION} moves to the left along a sunny asphalt road beside a dry rocky "
            f"hillside in a natural four-legged gait. {_SCENE}, paws pressing onto the asphalt with crisp "
            "contact shadows.")


def write_mp4(path, frames, fps=16):
    p = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s",
                          f"{frames.shape[2]}x{frames.shape[1]}", "-r", str(fps), "-i", "-", "-c:v", "libx264",
                          "-crf", "10", "-pix_fmt", "yuv420p", str(path)], stdin=subprocess.PIPE)
    p.communicate(np.ascontiguousarray(frames).tobytes())


def lion_facing(rgb, fg):
    """Darkest 15 % of lion pixels (mane/head) x minus lion centroid x; < 0 => head on the left."""
    ys, xs = np.where(fg)
    lum = rgb[ys, xs].astype(np.float32).mean(-1)
    dark = lum <= np.percentile(lum, 15)
    return float(xs[dark].mean() - xs.mean())


def crop(img, m, pad=30, size=(260, 260)):
    ys, xs = np.where(m)
    y0, y1 = max(0, ys.min() - pad), min(img.shape[0], ys.max() + pad)
    x0, x1 = max(0, xs.min() - pad), min(img.shape[1], xs.max() + pad)
    c = img[y0:y1, x0:x1]
    s = min(size[0] / c.shape[1], size[1] / c.shape[0])
    c = cv2.resize(c, (int(c.shape[1] * s), int(c.shape[0] * s)), interpolation=cv2.INTER_AREA)
    out = np.full((size[1], size[0], 3), 20, np.uint8)
    out[:c.shape[0], :c.shape[1]] = c
    return out


def arrow(tile, direction, label):
    h, w = tile.shape[:2]
    a, b = ((w - 30, h - 18), (30, h - 18)) if direction == "left" else ((30, h - 18), (w - 30, h - 18))
    cv2.arrowedLine(tile, a, b, (255, 255, 0), 3, tipLength=0.08)
    cv2.putText(tile, label, (6, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)
    return tile


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--task", default=TASK)
    ap.add_argument("--out", required=True, type=Path)
    args = ap.parse_args()
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    t = np.load(args.task)
    src, plate, anchor0 = t["source"], t["clean_plate"], t["anchor"]
    n = len(src)
    lion0 = animal_fg(anchor0, plate, threshold=15)
    anchor, lion = plate.copy(), np.zeros_like(lion0)
    for f in range(n):
        ys, xs = np.where(lion0[f])
        x0, x1 = xs.min(), xs.max() + 1
        m = lion0[f][:, x0:x1]
        alpha = cv2.GaussianBlur(m.astype(np.float32), (5, 5), 1.0)[..., None]
        anchor[f][:, x0:x1] = (anchor0[f][:, x0:x1] * alpha + plate[f][:, x0:x1] * (1 - alpha)).round().astype(np.uint8)
        lion[f][:, x0:x1] = m
    parts = runner_part_masks(t["head"], t["torso"], t["limbs"])
    r1 = parts["head"] | parts["torso"] | parts["legs"]

    # ---- facing measurements --------------------------------------------------------------
    gray = plate.mean(-1).astype(np.float32)
    pans = [cv2.phaseCorrelate(gray[f], gray[f + 1])[0][0] for f in range(n - 1)]
    pan = float(np.median(pans))  # + => background content drifts right => camera/runner travel left
    head_dx = [float(np.where(parts["head"][f])[1].mean() - np.where(parts["torso"][f])[1].mean())
               for f in range(n) if parts["head"][f].any() and parts["torso"][f].any()]
    lion_dx = [lion_facing(anchor[f], lion[f]) for f in range(n)]
    runner_travel = "left" if pan > 0 else "right"
    runner_face = "left" if np.median(head_dx) < 0 else "right"
    lion_face = "left" if np.median(lion_dx) < 0 else "right"
    check = {
        "task": str(args.task),
        "runner_travel_from_camera_pan": runner_travel,
        "plate_pan_px_per_frame_median": round(pan, 2),
        "runner_head_minus_torso_x_px_median": round(float(np.median(head_dx)), 1),
        "runner_facing_from_head": runner_face,
        "runner_head_frames_valid": len(head_dx),
        "lion_dark_mane_minus_centroid_x_px_median": round(float(np.median(lion_dx)), 1),
        "lion_frames_head_left": int(sum(d < 0 for d in lion_dx)),
        "lion_facing": lion_face,
        "matched": runner_travel == runner_face == lion_face,
        "note": "lion anchor gait is a walk (replacement-dev-gait anchor), not a gallop",
    }

    # ---- bundle (identical recipe to final_showcase/direction_fix/prep.py) ----------------
    shadow = np.zeros_like(r1)
    for f in range(n):
        ys, xs = np.where(r1[f])
        band = np.zeros_like(r1[f])
        band[max(ys.max() - 25, 0):min(ys.max() + 30, 480), max(xs.min() - 20, 0):min(xs.max() + 160, 832)] = True
        dark = (plate[f].astype(np.int16) - src[f].astype(np.int16)).mean(-1) > 20
        shadow[f] = band & dark & ~r1[f]
    r2 = np.stack([snap_blocks(dilate(hull(r1[f] | lion[f]), 24) | dilate(shadow[f], 8)) for f in range(n)])
    wide = np.stack([snap_blocks(dilate(r2[f], 24)) for f in range(n)])
    np.savez_compressed(out / "regions_road.npz", r1=r1, r2=r2, wide=wide, shadow=shadow,
                        animal_alpha=lion.astype(np.float16))
    corr = tight_corridor({"r1": r1, "r2": r2, "shadow": shadow, "animal_alpha": lion}, 16, roundtrip=True)
    video = plate.copy()
    mask = np.where(corr, 255, 0).astype(np.uint8)
    video[corr] = 128
    for f in list(range(0, 5)) + list(range(n - 4, n)):
        video[f], mask[f] = src[f], 0
    for f in range(21, 29):
        keep = erode(lion[f], 8)
        video[f][keep], mask[f][keep] = anchor[f][keep], 0
    validate_conditioning(video, mask)
    write_bundle(str(out / "road_roundtrip_tight.npz"), video, mask, "road-roundtrip-tight-lion-left", PROMPT)
    write_mp4(out / "road_anchor_lion_left.mp4", anchor)
    (out / "road_j_prompts.json").write_text(json.dumps({"roundtrip": PROMPT, "h": PROMPT_H, "a": PROMPT_A}, indent=1))

    # ---- side-by-side verification ---------------------------------------------------------
    rows = []
    for f in (0, 12, 24, 36, 48):
        rt = arrow(crop(src[f], r1[f]), runner_travel, f"runner f{f} faces {runner_face}")
        lt = arrow(crop(anchor[f], lion[f]), lion_face, f"lion f{f} faces {lion_face}")
        bt = video[f].copy()
        e = (mask[f] == 255) & ~erode(mask[f] == 255, 2)
        bt[e] = (0, 255, 0)
        bt = cv2.resize(bt, (451, 260), interpolation=cv2.INTER_AREA)
        cv2.putText(bt, f"bundle f{f}", (6, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        rows.append(np.concatenate([rt, lt, bt], 1))
    cv2.imwrite(str(out / "road_facing_side_by_side.jpg"), cv2.cvtColor(np.concatenate(rows, 0), cv2.COLOR_RGB2BGR),
                [cv2.IMWRITE_JPEG_QUALITY, 92])
    check.update({"generate_pct": round(100 * float((mask == 255).mean()), 2),
                  "bundle": str(out / "road_roundtrip_tight.npz"), "regions": str(out / "regions_road.npz"),
                  "anchor": str(out / "road_anchor_lion_left.mp4")})
    (out / "facing_check.json").write_text(json.dumps(check, indent=2))
    print(json.dumps(check))


if __name__ == "__main__":
    main()
