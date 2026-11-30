"""Binary mask utilities. Masks are bool arrays, [H,W] or [T,H,W]."""
from __future__ import annotations

import os

import cv2
import numpy as np


def _kernel(px: int) -> np.ndarray:
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * px + 1, 2 * px + 1))


def _per_frame(fn, masks, *args, **kw):
    masks = np.asarray(masks)
    if masks.ndim == 2:
        return fn(masks, *args, **kw)
    return np.stack([fn(m, *args, **kw) for m in masks])


def _dilate2d(m, px):
    return cv2.dilate(m.astype(np.uint8), _kernel(px)).astype(bool) if px > 0 else m.astype(bool)


def _erode2d(m, px):
    return cv2.erode(m.astype(np.uint8), _kernel(px)).astype(bool) if px > 0 else m.astype(bool)


def dilate(masks, px: int):
    return _per_frame(_dilate2d, masks, px)


def erode(masks, px: int):
    return _per_frame(_erode2d, masks, px)


def fill_holes(mask: np.ndarray) -> np.ndarray:
    """Fill interior holes (regions of 0 not connected to the image border)."""
    m = mask.astype(np.uint8)
    h, w = m.shape
    pad = np.zeros((h + 2, w + 2), np.uint8)
    pad[1:-1, 1:-1] = m
    flood = pad.copy()
    cv2.floodFill(flood, np.zeros((h + 4, w + 4), np.uint8), (0, 0), 1)
    holes = flood[1:-1, 1:-1] == 0
    return mask.astype(bool) | holes


def clean_mask(mask: np.ndarray, open_px: int = 2, close_px: int = 4, fill: bool = True,
               keep_frac: float = 0.05, min_area: int = 0) -> np.ndarray:
    """Morphological cleanup of one mask.

    Keeps the largest connected component plus any component whose area is at least
    `keep_frac` of the largest (so a briefly detached hand/foot survives) and >= min_area.
    """
    m = mask.astype(np.uint8)
    if open_px:
        m = cv2.morphologyEx(m, cv2.MORPH_OPEN, _kernel(open_px))
    if close_px:
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, _kernel(close_px))
    n, lab, stats, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    if n <= 1:
        return np.zeros_like(mask, dtype=bool)
    areas = stats[1:, cv2.CC_STAT_AREA]
    thresh = max(areas.max() * keep_frac, min_area)
    keep = np.zeros(n, bool)
    keep[1:] = areas >= thresh
    out = keep[lab]
    return fill_holes(out) if fill else out


def clean_masks(masks, **kw):
    return _per_frame(clean_mask, masks, **kw)


def feather(mask: np.ndarray, px: int) -> np.ndarray:
    """Soft alpha in [0,1] (float32) by Gaussian-blurring a binary mask."""
    a = mask.astype(np.float32)
    if px <= 0:
        return a
    k = 2 * int(px) + 1
    if a.ndim == 2:
        return cv2.GaussianBlur(a, (k, k), px / 2)
    return np.stack([cv2.GaussianBlur(x, (k, k), px / 2) for x in a])


def overlay(frame: np.ndarray, mask: np.ndarray, color=(255, 40, 40), alpha: float = 0.45,
            contour: bool = True) -> np.ndarray:
    out = frame.copy()
    m = mask.astype(bool)
    out[m] = (out[m] * (1 - alpha) + np.array(color) * alpha).astype(np.uint8)
    if contour:
        cs, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(out, cs, -1, tuple(int(c) for c in color), 1)
    return out


def foreground_rgba(frames: np.ndarray, masks: np.ndarray, feather_px: int = 1) -> np.ndarray:
    """Cut out the runner as RGBA frames [T,H,W,4]."""
    alpha = (feather(masks, feather_px) * 255).astype(np.uint8)
    return np.concatenate([frames, alpha[..., None]], axis=-1)


def save_masks(directory: str, masks: np.ndarray) -> None:
    os.makedirs(directory, exist_ok=True)
    for t, m in enumerate(masks):
        cv2.imwrite(os.path.join(directory, f"{t:05d}.png"), m.astype(np.uint8) * 255)


def load_masks(directory: str) -> np.ndarray:
    files = sorted(f for f in os.listdir(directory) if f.lower().endswith((".png", ".jpg")))
    if not files:
        raise IOError(f"no masks in {directory}")
    return np.stack([cv2.imread(os.path.join(directory, f), cv2.IMREAD_GRAYSCALE) > 127
                     for f in files])


def iou(a: np.ndarray, b: np.ndarray) -> float:
    a, b = a.astype(bool), b.astype(bool)
    union = np.logical_or(a, b).sum()
    return float(np.logical_and(a, b).sum() / union) if union else 1.0
