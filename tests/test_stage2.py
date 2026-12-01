"""Synthetic tests for Stage 2 (no model downloads required).

Run:  python tests/test_stage2.py
"""
import os
import sys
import tempfile

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from morph.stage2 import (  # noqa: E402
    CANONICAL_KEYPOINTS,
    AnimalRig,
    DenseTracks,
    HumanPoseSequence,
    compute_phase_curve,
    estimate_human_pose,
    load_animal_rig,
    map_human_to_animal,
    posture_metrics,
    save_animal_rig,
    track_dense_points,
)
from morph.stage2.correspondence import coco_to_canonical  # noqa: E402


def _make_textured_runner(T=25, H=240, W=320):
    rng = np.random.default_rng(42)
    bg = rng.integers(30, 80, (H, W, 3), dtype=np.uint8)
    frames, masks = [], []
    # Textured runner patch so KLT has gradients to track
    patch = rng.integers(100, 250, (H, W, 3), dtype=np.uint8)
    patch = cv2.GaussianBlur(patch, (5, 5), 1.0)
    for t in range(T):
        f = bg.copy()
        m = np.zeros((H, W), dtype=np.uint8)
        cx, cy = int(80 + 4 * t), 130
        cv2.ellipse(m, (cx, cy), (18, 45), 0, 0, 360, 1, -1)
        cv2.circle(m, (cx, cy - 55), 14, 1, -1)
        # Shift patch with runner
        M = np.float32([[1, 0, 4 * t], [0, 1, 0]])
        shifted = cv2.warpAffine(patch, M, (W, H))
        f[m > 0] = shifted[m > 0]
        frames.append(f)
        masks.append(m > 0)
    return np.stack(frames), np.stack(masks)


def test_klt_dense_tracking():
    frames, masks = _make_textured_runner(T=20)
    tracks = track_dense_points(frames, masks, num_points=64, backend="klt")
    assert tracks.backend == "klt"
    assert tracks.points.shape[0] == 20
    assert tracks.points.shape[1] > 10
    vis_last = tracks.visibility[-1]
    assert vis_last.mean() > 0.6, f"Too many lost points: {vis_last.mean():.2f}"
    dx = tracks.points[-1, vis_last, 0] - tracks.points[0, vis_last, 0]
    expected = 4.0 * 19
    err = float(np.abs(np.median(dx) - expected))
    print(f"  klt tracking median dx={np.median(dx):.1f} (expected {expected:.1f}, err {err:.2f})")
    assert err < 3.0


def test_heuristic_pose_and_canonical():
    frames, masks = _make_textured_runner(T=16)
    pose = estimate_human_pose(frames, masks, backend="heuristic")
    assert pose.keypoints.shape == (16, 17, 2)
    canon, facing = coco_to_canonical(pose.keypoints, facing="left")
    assert canon.shape == (16, len(CANONICAL_KEYPOINTS), 2)
    assert facing == "left"


def test_phase_curve_242():
    alpha = compute_phase_curve(100, schedule=(0.15, 0.35, 0.65, 0.85))
    assert alpha.shape == (100,)
    assert alpha[0] == 0.0 and alpha[-1] == 0.0
    assert abs(alpha[50] - 1.0) < 1e-5
    assert np.all((alpha >= 0.0) & (alpha <= 1.0))

    # Posture-driven phase curve
    T = 40
    kpts = np.zeros((T, len(CANONICAL_KEYPOINTS), 2), dtype=np.float32)
    # Upright at start/end, horizontal quadruped in middle
    for t in range(T):
        pitch = np.sin(np.pi * t / (T - 1))  # 0 -> 1 -> 0
        kpts[t, 8] = [160, 150]  # pelvis
        kpts[t, 4] = [160 - 60 * pitch, 150 - 60 * (1 - pitch)]  # neck
        kpts[t, 0] = kpts[t, 4] + [-15, -10]
        kpts[t, 15] = [160, 220]
        kpts[t, 18] = [165, 220]
    alpha_p = compute_phase_curve(T, keypoints=kpts, mode="posture")
    assert alpha_p[0] < 0.2 and alpha_p[T // 2] > 0.8 and alpha_p[-1] < 0.2
    m = posture_metrics(kpts)
    assert m["torso_pitch_deg"][T // 2] > 60.0
    print(f"  phase 2-4-2 mid={alpha[50]:.2f}, posture mid={alpha_p[T//2]:.2f}")


def test_human_to_animal_mapping_and_io():
    T = 20
    frames, masks = _make_textured_runner(T=T)
    pose = estimate_human_pose(frames, masks, backend="heuristic")
    canon, _ = coco_to_canonical(pose.keypoints, facing="left")
    rig = AnimalRig(
        image_path="dummy.png",
        facing="left",
        image_size=(400, 300),
        keypoints={
            name: [100.0 + i * 5.0, 150.0 + (i % 3) * 10.0]
            for i, name in enumerate(CANONICAL_KEYPOINTS)
        },
    )
    alpha = compute_phase_curve(T)
    res = map_human_to_animal(canon, rig, alpha, human_facing="left")
    assert res["blended_targets"].shape == (T, len(CANONICAL_KEYPOINTS), 2)
    assert np.allclose(res["blended_targets"][0], canon[0])

    with tempfile.TemporaryDirectory() as d:
        rig_p = os.path.join(d, "rig.json")
        save_animal_rig(rig_p, rig)
        rig2 = load_animal_rig(rig_p)
        assert rig2.facing == "left" and len(rig2.keypoints) == len(CANONICAL_KEYPOINTS)

        tr_p = os.path.join(d, "tracks.npz")
        tr = DenseTracks(
            points=np.zeros((T, 5, 2), np.float32),
            visibility=np.ones((T, 5), bool),
            start_xy=np.zeros((5, 2), np.float32),
            part_ids=np.zeros((5,), np.int32),
            backend="klt",
        )
        tr.save(tr_p)
        assert DenseTracks.load(tr_p).backend == "klt"

        pose_p = os.path.join(d, "pose.npz")
        pose.save(pose_p)
        assert HumanPoseSequence.load(pose_p).keypoints.shape == (T, 17, 2)


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print("PASS", name)
