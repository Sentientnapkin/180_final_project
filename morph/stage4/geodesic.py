"""Skeleton-normalized geodesic onset map tau(x, y) & staggered alpha(x, y, t)."""
from __future__ import annotations

import cv2
import numpy as np

from morph.stage2.correspondence import CANONICAL_KEYPOINTS

# Canonical onset times tau_k in [0, 1]: head & paws transform first, torso/spine last.
DEFAULT_ONSET = {
    "nose": 0.00,
    "eye": 0.05,
    "ear": 0.05,
    "jaw": 0.08,
    "wrist_near": 0.05,
    "wrist_far": 0.05,
    "ankle_near": 0.10,
    "ankle_far": 0.10,
    "elbow_near": 0.30,
    "elbow_far": 0.30,
    "knee_near": 0.35,
    "knee_far": 0.35,
    "neck": 0.55,
    "shoulder_near": 0.60,
    "shoulder_far": 0.60,
    "hip_near": 0.65,
    "hip_far": 0.65,
    "mid_spine": 0.85,
    "pelvis": 0.90,
}

_ONSET_VEC = np.array([DEFAULT_ONSET[n] for n in CANONICAL_KEYPOINTS], dtype=np.float32)


def compute_skeleton_tau(
    kpts: np.ndarray,
    out_shape: tuple[int, int],
    onset_weights: np.ndarray | None = None,
    grid_step: int = 8,
    power: float = 2.0,
) -> np.ndarray:
    """Compute spatial onset map tau(x, y) in [0, 1] via IDW over canonical keypoints."""
    H, W = out_shape
    tau_k = _ONSET_VEC if onset_weights is None else onset_weights.astype(np.float32)

    gh = max(2, int(np.ceil(H / grid_step)) + 1)
    gw = max(2, int(np.ceil(W / grid_step)) + 1)
    xs = np.linspace(0.0, W - 1.0, gw, dtype=np.float32)
    ys = np.linspace(0.0, H - 1.0, gh, dtype=np.float32)
    gx, gy = np.meshgrid(xs, ys)
    pts = np.stack([gx.ravel(), gy.ravel()], axis=-1)  # [M, 2]

    diff = pts[:, None, :] - kpts[None, :, :].astype(np.float32)  # [M, K, 2]
    dist2 = np.sum(diff * diff, axis=-1) + 16.0  # [M, K]
    w = dist2 ** (-power * 0.5)
    tau_grid = (w @ tau_k) / np.sum(w, axis=1)
    tau_grid = tau_grid.reshape(gh, gw)

    return cv2.resize(tau_grid.astype(np.float32), (W, H), interpolation=cv2.INTER_LINEAR)


def compute_staggered_alpha(
    alpha_t: float,
    tau_map: np.ndarray,
    window: float = 0.45,
) -> np.ndarray:
    """Map scalar 2-4-2 curve alpha_t in [0, 1] -> spatial field alpha(x, y, t) in [0, 1].

    Guarantees alpha(x,y)=0 when alpha_t=0, and alpha(x,y)=1 when alpha_t=1.
    """
    if alpha_t <= 1e-5:
        return np.zeros_like(tau_map, dtype=np.float32)
    if alpha_t >= 1.0 - 1e-5:
        return np.ones_like(tau_map, dtype=np.float32)
    w = float(np.clip(window, 0.05, 0.99))
    val = (alpha_t - tau_map * (1.0 - w)) / w
    return np.clip(val, 0.0, 1.0).astype(np.float32)


def compute_staggered_sequence(
    alpha_curve: np.ndarray,
    kpts_seq: np.ndarray,
    out_shape: tuple[int, int],
    window: float = 0.45,
    grid_step: int = 8,
) -> np.ndarray:
    """Compute [T, H, W] float32 staggered alpha(x, y, t) sequence."""
    T = len(alpha_curve)
    H, W = out_shape
    out = np.empty((T, H, W), dtype=np.float32)
    for t in range(T):
        tau = compute_skeleton_tau(kpts_seq[t], out_shape, grid_step=grid_step)
        out[t] = compute_staggered_alpha(float(alpha_curve[t]), tau, window=window)
    return out
