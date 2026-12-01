"""Phase-aware 2 -> 4 -> 2 blending curve alpha(t) in [0, 1].

Computes a smooth transition curve synced either to an explicit 2-4-2 frame
schedule or automatically to the runner's posture (torso pitch / vertical drop).
"""
from __future__ import annotations

import numpy as np


def _smoothstep(x: np.ndarray) -> np.ndarray:
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3.0 - 2.0 * x)


def posture_metrics(keypoints: np.ndarray, conf: np.ndarray | None = None) -> dict[str, np.ndarray]:
    """Compute per-frame posture signals from canonical keypoints [T, K, 2].

    Expects indices: 0=nose, 4=neck, 5=shoulder_near, 6=shoulder_far,
    8=pelvis (or midpoint of hips 13, 16). Returns torso_pitch_deg (0=upright,
    90=horizontal quadruped), head_height_norm, and stride_speed.
    """
    T = keypoints.shape[0]
    neck = keypoints[:, 4]
    pelvis = keypoints[:, 8]
    vec = neck - pelvis  # image coords: y down, so upright -> vec_y < 0
    dx = np.abs(vec[:, 0])
    dy = np.maximum(-vec[:, 1], 1e-3)
    pitch_deg = np.degrees(np.arctan2(dx, dy))  # 0 = upright, ~90 = horizontal

    # Torso length for normalization
    torso_len = np.linalg.norm(vec, axis=-1)
    med_torso = float(np.median(torso_len[torso_len > 1e-3])) if (torso_len > 1e-3).any() else 1.0

    # Pelvis speed (px / frame normalized by torso length)
    vel = np.zeros(T, dtype=np.float32)
    if T > 1:
        dp = np.linalg.norm(np.diff(pelvis, axis=0), axis=-1) / max(med_torso, 1.0)
        vel[1:] = dp
        vel[0] = dp[0]

    # Head-to-ankle height ratio (1.0 when standing, smaller when crouched)
    head_y = keypoints[:, 0, 1]
    ankle_y = np.maximum(keypoints[:, 15, 1], keypoints[:, 18, 1])
    height_norm = np.clip((ankle_y - head_y) / max(med_torso * 2.5, 1.0), 0.0, 1.5)

    return {
        "torso_pitch_deg": pitch_deg.astype(np.float32),
        "speed_norm": vel.astype(np.float32),
        "height_norm": height_norm.astype(np.float32),
    }


def compute_phase_curve(
    num_frames: int,
    schedule: tuple[float, float, float, float] | None = None,
    keypoints: np.ndarray | None = None,
    mode: str = "auto",
) -> np.ndarray:
    """Return alpha(t) in [0, 1] of shape [T].

    Modes:
    - "schedule": ramps 0->1 over [t0, t1], holds 1 over [t1, t2], ramps 1->0 over [t2, t3].
      Fractions in [0, 1] are scaled by (num_frames - 1) if all <= 1.0.
    - "posture": derives alpha(t) from torso pitch (0 deg -> 0.0, >=55 deg -> 1.0)
      smoothed temporally.
    - "auto": uses "schedule" if provided, else "posture" if keypoints show a crouch/drop
      (pitch range > 25 deg), else a default symmetric 2-4-2 curve (0.15, 0.35, 0.65, 0.85).
    """
    T = int(num_frames)
    if T <= 0:
        return np.zeros((0,), dtype=np.float32)
    if T == 1:
        return np.zeros((1,), dtype=np.float32)

    if mode == "auto":
        if schedule is not None:
            mode = "schedule"
        elif keypoints is not None:
            m = posture_metrics(keypoints)
            if float(m["torso_pitch_deg"].max() - m["torso_pitch_deg"].min()) > 25.0:
                mode = "posture"
            else:
                mode = "schedule"
        else:
            mode = "schedule"

    if mode == "posture":
        if keypoints is None:
            raise ValueError("keypoints required for posture phase mode")
        m = posture_metrics(keypoints)
        raw = _smoothstep((m["torso_pitch_deg"] - 15.0) / 40.0)
        # Temporal box/Gaussian smoothing
        k = max(3, min(11, T // 6 | 1))
        pad = k // 2
        padded = np.pad(raw, (pad, pad), mode="edge")
        kernel = np.hanning(k + 2)[1:-1]
        kernel /= kernel.sum()
        return np.convolve(padded, kernel, mode="valid").astype(np.float32)

    if schedule is None:
        schedule = (0.15, 0.35, 0.65, 0.85)
    t0, t1, t2, t3 = schedule
    if max(schedule) <= 1.0:
        t0, t1, t2, t3 = t0 * (T - 1), t1 * (T - 1), t2 * (T - 1), t3 * (T - 1)

    t = np.arange(T, dtype=np.float32)
    alpha = np.zeros(T, dtype=np.float32)
    up = _smoothstep((t - t0) / max(t1 - t0, 1e-5))
    down = 1.0 - _smoothstep((t - t2) / max(t3 - t2, 1e-5))
    alpha = np.where(t < t1, up, np.where(t <= t2, 1.0, down))
    return np.clip(alpha, 0.0, 1.0).astype(np.float32)
