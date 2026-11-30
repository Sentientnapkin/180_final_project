"""Camera-motion estimation for moving-camera clean plates.

Estimates a homography H_t mapping each frame's pixels into a reference frame using
background-only features (the runner mask is excluded so its motion doesn't pollute the
fit). A homography is exact for pure camera rotation/zoom, or for a planar scene (a flat
field); strong parallax (nearby objects at very different depths) will leave residuals —
use ProPainter in that case.
"""
from __future__ import annotations

import warnings

import cv2
import numpy as np

from .masks import dilate


def _make_detector(n_features: int):
    if hasattr(cv2, "SIFT_create"):
        return cv2.SIFT_create(nfeatures=n_features), cv2.NORM_L2
    return cv2.ORB_create(nfeatures=n_features), cv2.NORM_HAMMING


def _scale_mat(s: float) -> np.ndarray:
    return np.diag([s, s, 1.0])


def match_homography(f1, f2, norm, ratio: float = 0.75, ransac_px: float = 2.0):
    """Homography mapping image-1 points to image-2 points. Returns (H or None, n_inliers)."""
    (k1, d1), (k2, d2) = f1, f2
    if d1 is None or d2 is None or len(k1) < 8 or len(k2) < 8:
        return None, 0
    matcher = cv2.BFMatcher(norm)
    good = []
    for pair in matcher.knnMatch(d1, d2, k=2):
        if len(pair) == 2 and pair[0].distance < ratio * pair[1].distance:
            good.append(pair[0])
    if len(good) < 8:
        return None, 0
    p1 = np.float32([k1[m.queryIdx].pt for m in good])
    p2 = np.float32([k2[m.trainIdx].pt for m in good])
    H, inl = cv2.findHomography(p1, p2, cv2.RANSAC, ransac_px, maxIters=5000, confidence=0.999)
    if H is None:
        return None, 0
    return H, int(inl.sum())


def estimate_homographies(frames: np.ndarray, fg_masks: np.ndarray | None = None,
                          ref: int | None = None, dilate_px: int = 15, min_inliers: int = 40,
                          feature_side: int = 960, n_features: int = 4000):
    """Estimate H[t] (3x3) mapping frame t -> reference frame `ref` (default: middle frame).

    Each frame is first matched directly to the reference; if that is too weak (little
    overlap in a long pan) it is chained through its neighbour, which is closer to `ref`.
    Returns (H [T,3,3] float64, inliers [T] int).
    """
    T, Hh, Ww, _ = frames.shape
    ref = T // 2 if ref is None else ref
    s = min(1.0, feature_side / max(Hh, Ww))
    S, S_inv = _scale_mat(s), _scale_mat(1 / s)
    det, norm = _make_detector(n_features)

    excl = dilate(fg_masks, dilate_px) if fg_masks is not None else None
    feats = []
    for t in range(T):
        g = cv2.cvtColor(frames[t], cv2.COLOR_RGB2GRAY)
        m = np.full(g.shape, 255, np.uint8) if excl is None else (~excl[t]).astype(np.uint8) * 255
        if s < 1:
            g = cv2.resize(g, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
            m = cv2.resize(m, (g.shape[1], g.shape[0]), interpolation=cv2.INTER_NEAREST)
        feats.append(det.detectAndCompute(g, m))

    Hs = np.zeros((T, 3, 3))
    inliers = np.zeros(T, int)
    Hs[ref] = np.eye(3)
    inliers[ref] = len(feats[ref][0])
    order = list(range(ref + 1, T)) + list(range(ref - 1, -1, -1))
    for t in order:
        nb = t - 1 if t > ref else t + 1
        H_direct, n_direct = match_homography(feats[t], feats[ref], norm)
        if H_direct is not None and n_direct >= min_inliers:
            H_small, n = H_direct, n_direct
            Hs[t] = S_inv @ H_small @ S
        else:
            H_nb, n = match_homography(feats[t], feats[nb], norm)
            if H_nb is None or n < 8:
                warnings.warn(f"frame {t}: homography failed, reusing neighbour's")
                Hs[t] = Hs[nb]
                inliers[t] = 0
                continue
            Hs[t] = Hs[nb] @ (S_inv @ H_nb @ S)
        Hs[t] /= Hs[t][2, 2]
        inliers[t] = n
    return Hs, inliers


def corner_displacement(H: np.ndarray, shape) -> float:
    h, w = shape[:2]
    c = np.float32([[0, 0], [w, 0], [w, h], [0, h]]).reshape(-1, 1, 2)
    return float(np.abs(cv2.perspectiveTransform(c, H) - c).max())


def is_static_camera(Hs: np.ndarray, shape, tol_px: float = 1.5) -> bool:
    """True if no frame's corners move more than `tol_px` relative to the reference."""
    return max(corner_displacement(H, shape) for H in Hs) <= tol_px


def canvas_from_homographies(Hs: np.ndarray, shape, max_scale: float = 6.0):
    """Bounding canvas containing every warped frame.

    Returns (C [T,3,3] frame->canvas homographies, (canvas_h, canvas_w)).
    """
    h, w = shape[:2]
    c = np.float32([[0, 0], [w, 0], [w, h], [0, h]]).reshape(-1, 1, 2)
    pts = np.concatenate([cv2.perspectiveTransform(c, H) for H in Hs]).reshape(-1, 2)
    x0, y0 = np.floor(pts.min(0))
    x1, y1 = np.ceil(pts.max(0))
    cw, ch = int(x1 - x0), int(y1 - y0)
    if cw * ch > max_scale * w * h:
        raise ValueError(f"canvas {cw}x{ch} is implausibly large ({cw * ch / (w * h):.1f}x the "
                         "frame); homography estimation probably failed.")
    Tr = np.array([[1, 0, -x0], [0, 1, -y0], [0, 0, 1]], np.float64)
    return np.stack([Tr @ H for H in Hs]), (ch, cw)
