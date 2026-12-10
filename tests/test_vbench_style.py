"""CPU tests for the pure parts of scripts/eval_bench/vbench_style.py (VBench per-video formulas)."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from eval_bench import vbench_style as V  # noqa: E402


def test_consistency_identical_frames_is_one():
    f = np.tile(np.random.default_rng(0).normal(size=(1, 16)), (5, 1))
    assert V.consistency_score(f) == pytest.approx(1.0)


def test_consistency_matches_vbench_loop():
    rng = np.random.default_rng(1)
    f = rng.normal(size=(7, 8))
    u = f / np.linalg.norm(f, axis=1, keepdims=True)
    acc = 0.0
    for i in range(1, 7):  # VBench subject_consistency / background_consistency inner loop
        acc += (max(0.0, u[i - 1] @ u[i]) + max(0.0, u[0] @ u[i])) / 2
    assert V.consistency_score(f) == pytest.approx(acc / 6)


def test_consistency_clamps_negative_cosine():
    f = np.array([[1.0, 0.0], [-1.0, 0.0]])
    assert V.consistency_score(f) == 0.0
    with pytest.raises(ValueError):
        V.consistency_score(f[:1])


def test_temporal_flickering_static_and_known_diff():
    a = np.zeros((4, 6, 6, 3), np.uint8)
    assert V.temporal_flickering(a) == 1.0
    a[1::2] = 51  # every adjacent pair differs by 51 everywhere
    assert V.temporal_flickering(a) == pytest.approx((255 - 51) / 255)


def test_vfi_split_and_motion_smoothness_perfect_interpolator():
    assert V.vfi_split(5) == ([0, 2, 4], [1, 3])
    # linear ramp in intensity: the average of neighbours predicts the odd frames exactly
    frames = np.stack([np.full((4, 4, 3), 10 * i, np.uint8) for i in range(9)])
    mid = lambda a, b: ((a.astype(np.int32) + b) // 2).astype(np.uint8)  # noqa: E731
    assert V.motion_smoothness_from(frames, mid) == 1.0


def test_motion_smoothness_penalizes_jumps_and_drops_trailing_odd():
    frames = np.zeros((6, 4, 4, 3), np.uint8)
    frames[1] = 255  # odd frame 1 is an outlier; trailing odd frame 5 has no right neighbour
    frames[5] = 255
    hold = lambda a, b: a  # noqa: E731
    # predicted odd frames: 1 (from 0,2) and 3 (from 2,4); frame 5 dropped -> mean MAE = (255 + 0) / 2
    assert V.motion_smoothness_from(frames, hold) == pytest.approx((255 - 127.5) / 255)


def test_musiq_size_longer_mode():
    assert V.musiq_size(480, 832) == (295, 512)
    assert V.musiq_size(300, 400) == (300, 400)
    assert V.musiq_size(1280, 720) == (512, 288)
