"""Synthetic tests for Stage 4 (skeleton-normalized geodesic alpha(x, y, t)).

Run:  python tests/test_stage4.py
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from morph.stage2 import CANONICAL_KEYPOINTS  # noqa: E402
from morph.stage4 import (  # noqa: E402
    compute_skeleton_tau,
    compute_staggered_alpha,
    compute_staggered_sequence,
)


def test_tau_head_before_torso():
    H, W = 120, 160
    kpts = np.full((len(CANONICAL_KEYPOINTS), 2), [80.0, 60.0], dtype=np.float32)
    # Put nose at top-left (30, 20), mid_spine/pelvis at (110, 90)
    kpts[0] = [30.0, 20.0]   # nose (onset 0.0)
    kpts[1] = [34.0, 22.0]   # eye
    kpts[2] = [38.0, 20.0]   # ear
    kpts[3] = [34.0, 26.0]   # jaw
    kpts[7] = [110.0, 90.0]  # mid_spine (onset 0.85)
    kpts[8] = [115.0, 95.0]  # pelvis (onset 0.90)

    tau = compute_skeleton_tau(kpts, (H, W))
    assert tau.shape == (H, W)
    assert tau[20, 30] < tau[90, 110] - 0.3

    a0 = compute_staggered_alpha(0.0, tau)
    a1 = compute_staggered_alpha(1.0, tau)
    amid = compute_staggered_alpha(0.45, tau)
    assert np.allclose(a0, 0.0) and np.allclose(a1, 1.0)
    assert amid[20, 30] > 0.7 and amid[90, 110] < 0.3


def test_staggered_sequence_shape():
    T, H, W = 10, 60, 80
    alpha = np.linspace(0.0, 1.0, T, dtype=np.float32)
    kpts = np.full((T, len(CANONICAL_KEYPOINTS), 2), [40.0, 30.0], dtype=np.float32)
    seq = compute_staggered_sequence(alpha, kpts, (H, W))
    assert seq.shape == (T, H, W)
    assert np.allclose(seq[0], 0.0) and np.allclose(seq[-1], 1.0)


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print("PASS", name)
