"""Per-bone articulated limb & torso fitting (no triangle mesh tearing).

Splits the animal into 10 bone segments (far limbs, torso, head, near limbs),
fits each segment with an oriented anisotropic transform (matching target bone
length & angle while preserving anatomical thickness), and composites back-to-front.
"""
from __future__ import annotations

import cv2
import numpy as np

from morph.stage2.correspondence import CANONICAL_KEYPOINTS

_IDX = {n: i for i, n in enumerate(CANONICAL_KEYPOINTS)}

# Back-to-front articulated bone order
BONE_SEGMENTS = [
    ("thigh_far", "hip_far", "knee_far"),
    ("shin_far", "knee_far", "ankle_far"),
    ("upper_arm_far", "shoulder_far", "elbow_far"),
    ("forearm_far", "elbow_far", "wrist_far"),
    ("torso", "pelvis", "neck"),
    ("head", "neck", "nose"),
    ("thigh_near", "hip_near", "knee_near"),
    ("shin_near", "knee_near", "ankle_near"),
    ("upper_arm_near", "shoulder_near", "elbow_near"),
    ("forearm_near", "elbow_near", "wrist_near"),
]


def _seg_dist2(px: np.ndarray, py: np.ndarray, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    abx, aby = float(b[0] - a[0]), float(b[1] - a[1])
    ab2 = abx * abx + aby * aby
    if ab2 < 1e-6:
        return (px - a[0]) ** 2 + (py - a[1]) ** 2
    t = np.clip(((px - a[0]) * abx + (py - a[1]) * aby) / ab2, 0.0, 1.0)
    cx = a[0] + t * abx
    cy = a[1] + t * aby
    return (px - cx) ** 2 + (py - cy) ** 2


def split_animal_bones(
    animal_rgba: np.ndarray,
    animal_kpts: np.ndarray,
    alpha_thresh: int = 80,
    joint_overlap_px: int = 16,
) -> dict[str, np.ndarray]:
    """Partition animal RGBA into overlapping bone-segment RGBA cutouts."""
    H, W = animal_rgba.shape[:2]
    fg = animal_rgba[..., 3] > alpha_thresh
    ys, xs = np.where(fg)
    px, py = xs.astype(np.float32), ys.astype(np.float32)

    dists = []
    for name, a, b in BONE_SEGMENTS:
        d2 = _seg_dist2(px, py, animal_kpts[_IDX[a]], animal_kpts[_IDX[b]])
        if name == "torso":
            # Include ribcage/belly axis so torso keeps belly, chest, and rump/tail
            d2_rib = _seg_dist2(px, py, animal_kpts[_IDX["shoulder_near"]], animal_kpts[_IDX["hip_near"]])
            d2 = np.minimum(d2, d2_rib) * (0.55 ** 2)
        elif name == "head":
            d2 = d2 * (0.7 ** 2)
        dists.append(d2)
    d_stack = np.stack(dists, axis=0)
    min_d = np.sqrt(d_stack.min(axis=0))

    parts = {}
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (joint_overlap_px * 2 + 1, joint_overlap_px * 2 + 1))
    for i, (name, _, _) in enumerate(BONE_SEGMENTS):
        # Include pixels closest to this bone OR within joint_overlap_px of it
        d_i = np.sqrt(d_stack[i])
        sel = (d_i <= min_d + joint_overlap_px)
        m = np.zeros((H, W), dtype=np.uint8)
        m[ys[sel], xs[sel]] = 255
        # Soften joint boundary for seamless overlap
        m_blur = cv2.GaussianBlur(m, (0, 0), sigmaX=max(2.0, joint_overlap_px * 0.35))
        im = animal_rgba.copy()
        im[..., 3] = (animal_rgba[..., 3].astype(np.float32) * (m_blur.astype(np.float32) / 255.0)).astype(np.uint8)
        im[..., 3] = np.where(fg, im[..., 3], 0)
        parts[name] = im
    return parts


def _bone_affine(
    a0: np.ndarray,
    a1: np.ndarray,
    b0: np.ndarray,
    b1: np.ndarray,
    global_scale: float,
) -> np.ndarray:
    """2x3 affine matrix mapping source bone (a0->a1) to target bone (b0->b1)."""
    va = (a1 - a0).astype(np.float64)
    vb = (b1 - b0).astype(np.float64)
    la = max(float(np.linalg.norm(va)), 1.0)
    lb = max(float(np.linalg.norm(vb)), 1.0)
    ua = va / la
    ub = vb / lb
    pa = np.array([-ua[1], ua[0]], dtype=np.float64)
    pb = np.array([-ub[1], ub[0]], dtype=np.float64)

    s_parallel = lb / la
    # Preserve natural limb/torso thickness relative to global scale
    s_perp = 0.75 * global_scale + 0.25 * s_parallel

    src_tri = np.array([a0, a0 + ua * la, a0 + pa * la], dtype=np.float32)
    dst_tri = np.array([b0, b0 + ub * lb, b0 + pb * (la * s_perp)], dtype=np.float32)
    return cv2.getAffineTransform(src_tri, dst_tri)


def warp_animal_bone_fit(
    animal_bones: dict[str, np.ndarray],
    animal_kpts: np.ndarray,
    target_kpts: np.ndarray,
    out_shape: tuple[int, int],
    global_scale: float,
) -> np.ndarray:
    """Warp each animal bone segment independently to `target_kpts` & composite."""
    H, W = out_shape
    canvas = np.zeros((H, W, 4), dtype=np.float32)

    for name, a_name, b_name in BONE_SEGMENTS:
        part = animal_bones[name]
        M = _bone_affine(
            animal_kpts[_IDX[a_name]],
            animal_kpts[_IDX[b_name]],
            target_kpts[_IDX[a_name]],
            target_kpts[_IDX[b_name]],
            global_scale,
        )
        w_part = cv2.warpAffine(
            part, M, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0, 0)
        ).astype(np.float32)

        pa = w_part[..., 3:4] / 255.0
        canvas[..., :3] = w_part[..., :3] * pa + canvas[..., :3] * (1.0 - pa)
        canvas[..., 3:4] = pa + canvas[..., 3:4] * (1.0 - pa)

    out_rgb = np.where(canvas[..., 3:4] > 1e-4, canvas[..., :3] / np.maximum(canvas[..., 3:4], 1e-4), 0.0)
    return np.concatenate([np.clip(out_rgb, 0, 255), np.clip(canvas[..., 3:4] * 255.0, 0, 255)], axis=-1).astype(np.uint8)
