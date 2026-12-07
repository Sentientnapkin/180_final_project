#!/usr/bin/env python3
"""Stage 2: dense motion tracking, human pose & cross-species correspondence.

Examples
--------
python scripts/stage2_tracking.py \
    --video "data/A man running - side view - Animation reference_2160p.mp4" \
    --stage1 outputs/stage1_man \
    --animal data/black-panther-side-view-isolated-on-transparent-background-png.png \
    --animal-rig outputs/stage2_man/panther_rig.json \
    --out outputs/stage2_man \
    --max-frames 75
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
from morph.stage2 import (  # noqa: E402
    CANONICAL_KEYPOINTS,
    SKELETON_EDGES,
    AnimalRig,
    compute_phase_curve,
    estimate_human_pose,
    load_animal_rig,
    map_human_to_animal,
    posture_metrics,
    save_animal_rig,
    track_dense_points,
)
from morph.stage2.correspondence import coco_to_canonical  # noqa: E402

_IDX = {name: i for i, name in enumerate(CANONICAL_KEYPOINTS)}


def pick_animal_rig(image_path: str, facing: str = "left") -> AnimalRig:
    """OpenCV click UI to annotate the 19 canonical keypoints on an animal image."""
    img_bgr = cv2.imread(image_path, cv2.IMREAD_COLOR)
    if img_bgr is None:
        raise FileNotFoundError(image_path)
    H, W = img_bgr.shape[:2]
    scale = min(1.0, 1200 / max(H, W))
    pts: dict[str, list[float]] = {}
    idx = [0]
    win = "Animal Rig Annotator"

    def redraw():
        vis = img_bgr.copy()
        for a, b in SKELETON_EDGES:
            if a in pts and b in pts:
                cv2.line(vis, tuple(map(int, pts[a])), tuple(map(int, pts[b])), (0, 220, 180), 2)
        for name, xy in pts.items():
            cv2.circle(vis, tuple(map(int, xy)), 5, (0, 140, 255), -1)
        cur = CANONICAL_KEYPOINTS[idx[0]] if idx[0] < len(CANONICAL_KEYPOINTS) else "DONE"
        txt = f"[{idx[0] + 1}/{len(CANONICAL_KEYPOINTS)}] {cur} (L-click=set, u=undo, enter=done)"
        cv2.putText(vis, txt, (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 4)
        cv2.putText(vis, txt, (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        if scale < 1.0:
            vis = cv2.resize(vis, None, fx=scale, fy=scale)
        cv2.imshow(win, vis)

    def on_mouse(ev, x, y, flags, _):
        if ev == cv2.EVENT_LBUTTONDOWN and idx[0] < len(CANONICAL_KEYPOINTS):
            name = CANONICAL_KEYPOINTS[idx[0]]
            pts[name] = [x / scale, y / scale]
            idx[0] += 1
            redraw()

    cv2.namedWindow(win)
    cv2.setMouseCallback(win, on_mouse)
    redraw()
    while True:
        k = cv2.waitKey(30) & 0xFF
        if k in (13, 10, 32, ord("q")) and len(pts) == len(CANONICAL_KEYPOINTS):
            break
        if k == 27:
            cv2.destroyAllWindows()
            raise SystemExit("aborted")
        if k == ord("u") and idx[0] > 0:
            idx[0] -= 1
            pts.pop(CANONICAL_KEYPOINTS[idx[0]], None)
            redraw()
    cv2.destroyAllWindows()
    cv2.waitKey(1)
    return AnimalRig(image_path=image_path, facing=facing, image_size=(W, H), keypoints=pts)


def draw_skeleton(
    img_rgb: np.ndarray,
    kpts: np.ndarray,
    color_edge: tuple[int, int, int],
    color_joint: tuple[int, int, int],
) -> np.ndarray:
    out = img_rgb.copy()
    for a, b in SKELETON_EDGES:
        pa = tuple(np.round(kpts[_IDX[a]]).astype(int))
        pb = tuple(np.round(kpts[_IDX[b]]).astype(int))
        cv2.line(out, pa, pb, color_edge, 2, cv2.LINE_AA)
    for x, y in kpts:
        cv2.circle(out, (int(round(x)), int(round(y))), 4, color_joint, -1, cv2.LINE_AA)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--video", required=True)
    ap.add_argument("--stage1", required=True, help="Stage 1 output dir (masks/runner)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-side", type=int, default=960)
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--max-frames", type=int, default=None)
    ap.add_argument("--step", type=int, default=1)

    ap.add_argument("--track-backend", choices=["auto", "cotracker", "raft", "klt"], default="auto")
    ap.add_argument("--num-points", type=int, default=256)
    ap.add_argument("--pose-backend", choices=["auto", "keypointrcnn", "heuristic"], default="auto")
    ap.add_argument("--human-facing", choices=["auto", "left", "right"], default="auto",
                    help="Override the runner's screen direction when the pose estimate is ambiguous.")
    ap.add_argument("--smooth-window", type=int, default=5)

    ap.add_argument("--animal", help="Path to single animal reference image")
    ap.add_argument("--animal-rig", help="Path to animal_rig.json")
    ap.add_argument("--pick-rig", action="store_true", help="Interactively annotate --animal")
    ap.add_argument("--animal-facing", choices=["left", "right"], default="left")
    ap.add_argument("--phase-mode", choices=["auto", "schedule", "posture"], default="auto")
    ap.add_argument("--schedule", type=float, nargs=4, default=None, metavar=("T0", "T1", "T2", "T3"))
    ap.add_argument("--device", default=None)
    ap.add_argument("--no-previews", action="store_true")
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    t0 = time.time()
    frames, fps = read_video(args.video, args.max_frames, args.max_side or None, args.start, args.step)
    T, H, W, _ = frames.shape

    masks = load_masks(os.path.join(args.stage1, "masks", "runner"))[:T]
    if masks.shape[1:] != (H, W):
        masks = np.stack(
            [cv2.resize(m.astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST) for m in masks]
        ).astype(bool)

    part_masks = {}
    masks_root = os.path.join(args.stage1, "masks")
    for name in sorted(os.listdir(masks_root)):
        if name != "runner" and os.path.isdir(os.path.join(masks_root, name)):
            pm = load_masks(os.path.join(masks_root, name))[:T]
            if pm.shape[1:] == (H, W):
                part_masks[name] = pm

    print(f"[stage2] {T} frames {W}x{H} @ {fps:.2f} fps, parts={list(part_masks)}")

    # 1. Dense point tracking
    tracks = track_dense_points(
        frames,
        masks,
        num_points=args.num_points,
        part_masks=part_masks or None,
        backend=args.track_backend,
        device=args.device,
    )
    tracks.save(os.path.join(args.out, "tracks.npz"))
    print(f"[stage2] tracking ({tracks.backend}): {tracks.points.shape[1]} pts, "
          f"end visibility {tracks.visibility[-1].mean() * 100:.1f}%")

    # 2. Human 2D pose
    pose = estimate_human_pose(
        frames, masks, backend=args.pose_backend, device=args.device, smooth_window=args.smooth_window
    )
    pose.save(os.path.join(args.out, "human_pose.npz"))
    human_canon, facing = coco_to_canonical(pose.keypoints, facing=args.human_facing)
    metrics = posture_metrics(human_canon, pose.scores)
    print(f"[stage2] pose ({pose.backend}), facing={facing}, mean conf={pose.scores.mean():.2f}")

    # 3. Phase curve alpha(t)
    sched = tuple(args.schedule) if args.schedule else None
    alpha = compute_phase_curve(T, schedule=sched, keypoints=human_canon, mode=args.phase_mode)
    np.save(os.path.join(args.out, "alpha.npy"), alpha)

    # 4. Cross-species correspondence
    rig = None
    if args.pick_rig:
        if not args.animal:
            ap.error("--pick-rig needs --animal")
        rig = pick_animal_rig(args.animal, facing=args.animal_facing)
        if args.animal_rig:
            save_animal_rig(args.animal_rig, rig)
    elif args.animal_rig:
        rig = load_animal_rig(args.animal_rig)

    corr = None
    if rig is not None:
        save_animal_rig(os.path.join(args.out, "animal_rig.json"), rig)
        corr = map_human_to_animal(human_canon, rig, alpha, human_facing=facing)
        np.savez_compressed(os.path.join(args.out, "correspondence.npz"), **corr)
        print(f"[stage2] mapped human -> animal ({rig.facing}, scale={corr['scale'][0]:.3f})")

    # 5. Previews
    if not args.no_previews:
        prev = []
        trail_len = 8
        for t in range(T):
            f = frames[t].copy()
            # Draw dense tracks + short trails
            t_start = max(0, t - trail_len)
            vis_now = tracks.visibility[t]
            for n in np.where(vis_now)[0]:
                pts_n = tracks.points[t_start : t + 1, n]
                v_n = tracks.visibility[t_start : t + 1, n]
                pts_n = pts_n[v_n]
                if len(pts_n) > 1:
                    cv2.polylines(
                        f, [np.round(pts_n).astype(np.int32)], False, (80, 220, 255), 1, cv2.LINE_AA
                    )
                x, y = np.round(tracks.points[t, n]).astype(int)
                cv2.circle(f, (x, y), 2, (0, 255, 180), -1)

            # Draw human canonical skeleton (green) and blended animal target (orange)
            f = draw_skeleton(f, human_canon[t], (60, 220, 80), (255, 255, 80))
            if corr is not None:
                f = draw_skeleton(f, corr["blended_targets"][t], (255, 140, 40), (255, 60, 60))

            # Phase bar
            bar_w = int(200 * alpha[t])
            cv2.rectangle(f, (20, 20), (220, 38), (40, 40, 40), -1)
            cv2.rectangle(f, (20, 20), (20 + bar_w, 38), (255, 140, 40), -1)
            cv2.putText(
                f,
                f"alpha={alpha[t]:.2f}  t={t}",
                (230, 35),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (255, 255, 255),
                2,
            )
            prev.append(f)
        write_video(os.path.join(args.out, "preview_stage2.mp4"), np.stack(prev), fps)

    meta = {
        "video": os.path.abspath(args.video),
        "frames": T,
        "width": W,
        "height": H,
        "fps": fps,
        "track_backend": tracks.backend,
        "num_points": int(tracks.points.shape[1]),
        "track_end_visibility": float(tracks.visibility[-1].mean()),
        "pose_backend": pose.backend,
        "pose_mean_score": float(pose.scores.mean()),
        "facing": facing,
        "alpha_min": float(alpha.min()),
        "alpha_max": float(alpha.max()),
        "torso_pitch_mean_deg": float(metrics["torso_pitch_deg"].mean()),
        "seconds": round(time.time() - t0, 1),
    }
    with open(os.path.join(args.out, "meta.json"), "w") as f:
        json.dump(meta, f, indent=2)
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
