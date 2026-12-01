"""Dense point tracking inside the Stage 1 runner mask.

Backends:
- "cotracker": CoTracker3 via torch.hub (facebookresearch/co-tracker)
- "raft":      torchvision RAFT-Small dense optical flow + FB consistency
- "klt":       OpenCV pyramidal Lucas-Kanade (with Farneback fallback, zero weights)
- "auto":      cotracker -> raft -> klt
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass
class DenseTracks:
    """Tracked 2D point trajectories across a clip.

    points:     [T, N, 2] float32 (x, y) in pixel coordinates
    visibility: [T, N] bool, True when point is tracked & unoccluded
    start_xy:   [N, 2] float32 initial positions on seed frame
    part_ids:   [N] int32 optional part index (-1 if unlabelled)
    backend:    str name of tracker used
    """

    points: np.ndarray
    visibility: np.ndarray
    start_xy: np.ndarray
    part_ids: np.ndarray
    backend: str

    def save(self, path: str) -> None:
        np.savez_compressed(
            path,
            points=self.points.astype(np.float32),
            visibility=self.visibility.astype(bool),
            start_xy=self.start_xy.astype(np.float32),
            part_ids=self.part_ids.astype(np.int32),
            backend=np.array([self.backend]),
        )

    @classmethod
    def load(cls, path: str) -> "DenseTracks":
        d = np.load(path, allow_pickle=False)
        return cls(
            points=d["points"],
            visibility=d["visibility"],
            start_xy=d["start_xy"],
            part_ids=d["part_ids"],
            backend=str(d["backend"][0]),
        )


def sample_mask_points(
    mask: np.ndarray,
    num_points: int = 256,
    grid_step: int | None = None,
    part_masks: dict[str, np.ndarray] | None = None,
    frame_idx: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """Sample evenly spaced (x, y) points inside `mask` [H, W].

    Returns (xy [N, 2] float32, part_ids [N] int32).
    """
    m = mask.astype(bool)
    ys, xs = np.where(m)
    if len(xs) == 0:
        return np.zeros((0, 2), dtype=np.float32), np.zeros((0,), dtype=np.int32)

    if grid_step is None:
        area = len(xs)
        grid_step = max(2, int(np.sqrt(area / max(num_points, 1))))

    h, w = m.shape
    gy, gx = np.mgrid[0:h:grid_step, 0:w:grid_step]
    keep = m[gy, gx]
    pts = np.stack([gx[keep], gy[keep]], axis=-1).astype(np.float32)

    if len(pts) > num_points:
        idx = np.linspace(0, len(pts) - 1, num_points, dtype=int)
        pts = pts[idx]
    elif len(pts) == 0:
        idx = np.linspace(0, len(xs) - 1, min(num_points, len(xs)), dtype=int)
        pts = np.stack([xs[idx], ys[idx]], axis=-1).astype(np.float32)

    part_ids = np.full((len(pts),), -1, dtype=np.int32)
    if part_masks:
        px = np.clip(np.round(pts[:, 0]).astype(int), 0, w - 1)
        py = np.clip(np.round(pts[:, 1]).astype(int), 0, h - 1)
        for k, (_, pm) in enumerate(part_masks.items()):
            hit = pm[frame_idx, py, px]
            part_ids[hit & (part_ids < 0)] = k
    return pts, part_ids


def _track_klt(
    frames: np.ndarray,
    masks: np.ndarray,
    seed_xy: np.ndarray,
    fb_thresh: float = 2.5,
) -> tuple[np.ndarray, np.ndarray]:
    """Pyramidal Lucas-Kanade with forward-backward consistency check."""
    T, H, W, _ = frames.shape
    N = len(seed_xy)
    pts = np.zeros((T, N, 2), dtype=np.float32)
    vis = np.zeros((T, N), dtype=bool)
    if N == 0 or T == 0:
        return pts, vis

    pts[0] = seed_xy
    vis[0] = True
    prev_gray = cv2.cvtColor(frames[0], cv2.COLOR_RGB2GRAY)
    lk_params = dict(
        winSize=(21, 21),
        maxLevel=3,
        criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 20, 0.03),
    )

    for t in range(1, T):
        cur_gray = cv2.cvtColor(frames[t], cv2.COLOR_RGB2GRAY)
        p0 = pts[t - 1].reshape(-1, 1, 2)
        p1, st1, _ = cv2.calcOpticalFlowPyrLK(prev_gray, cur_gray, p0, None, **lk_params)
        p0r, st0, _ = cv2.calcOpticalFlowPyrLK(cur_gray, prev_gray, p1, None, **lk_params)

        p1_flat = p1.reshape(-1, 2)
        fb_err = np.linalg.norm(p0.reshape(-1, 2) - p0r.reshape(-1, 2), axis=-1)
        in_bounds = (
            (p1_flat[:, 0] >= 0)
            & (p1_flat[:, 0] < W)
            & (p1_flat[:, 1] >= 0)
            & (p1_flat[:, 1] < H)
        )
        ok = (st1.reshape(-1) == 1) & (st0.reshape(-1) == 1) & (fb_err < fb_thresh) & in_bounds

        # Also check against dilated mask so points don't drift onto background
        px = np.clip(np.round(p1_flat[:, 0]).astype(int), 0, W - 1)
        py = np.clip(np.round(p1_flat[:, 1]).astype(int), 0, H - 1)
        in_mask = masks[t, py, px]

        # Keep last valid position for occluded points, mark visibility False
        pts[t] = np.where(ok[:, None], p1_flat, pts[t - 1])
        vis[t] = ok & in_mask & vis[t - 1]
        prev_gray = cur_gray
    return pts, vis


def _track_raft(
    frames: np.ndarray,
    masks: np.ndarray,
    seed_xy: np.ndarray,
    device: str | None = None,
    fb_thresh: float = 3.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Dense optical flow tracking via torchvision RAFT-Small."""
    import torch
    from torchvision.models.optical_flow import Raft_Small_Weights, raft_small

    dev = device or ("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
    weights = Raft_Small_Weights.DEFAULT
    model = raft_small(weights=weights).to(dev).eval()
    transforms = weights.transforms()

    T, H, W, _ = frames.shape
    N = len(seed_xy)
    pts = np.zeros((T, N, 2), dtype=np.float32)
    vis = np.zeros((T, N), dtype=bool)
    if N == 0 or T == 0:
        return pts, vis

    # Pad to multiple of 8 for RAFT
    pad_h = (8 - H % 8) % 8
    pad_w = (8 - W % 8) % 8

    pts[0] = seed_xy
    vis[0] = True
    with torch.no_grad():
        for t in range(1, T):
            im1 = torch.from_numpy(frames[t - 1]).permute(2, 0, 1).unsqueeze(0)
            im2 = torch.from_numpy(frames[t]).permute(2, 0, 1).unsqueeze(0)
            if pad_h or pad_w:
                im1 = torch.nn.functional.pad(im1, (0, pad_w, 0, pad_h), mode="replicate")
                im2 = torch.nn.functional.pad(im2, (0, pad_w, 0, pad_h), mode="replicate")
            t1, t2 = transforms(im1, im2)
            fwd = model(t1.to(dev), t2.to(dev))[-1][0, :, :H, :W].cpu().numpy()  # [2, H, W]
            bwd = model(t2.to(dev), t1.to(dev))[-1][0, :, :H, :W].cpu().numpy()

            cur = pts[t - 1]
            ix = np.clip(np.round(cur[:, 0]).astype(int), 0, W - 1)
            iy = np.clip(np.round(cur[:, 1]).astype(int), 0, H - 1)
            df = np.stack([fwd[0, iy, ix], fwd[1, iy, ix]], axis=-1)
            nxt = cur + df

            nx = np.clip(np.round(nxt[:, 0]).astype(int), 0, W - 1)
            ny = np.clip(np.round(nxt[:, 1]).astype(int), 0, H - 1)
            db = np.stack([bwd[0, ny, nx], bwd[1, ny, nx]], axis=-1)
            fb_err = np.linalg.norm(df + db, axis=-1)

            in_bounds = (nxt[:, 0] >= 0) & (nxt[:, 0] < W) & (nxt[:, 1] >= 0) & (nxt[:, 1] < H)
            in_mask = masks[t, ny, nx]
            ok = in_bounds & (fb_err < fb_thresh)
            pts[t] = np.where(ok[:, None], nxt, pts[t - 1])
            vis[t] = ok & in_mask & vis[t - 1]
    return pts, vis


def _track_cotracker(
    frames: np.ndarray,
    seed_xy: np.ndarray,
    device: str | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Track seed_xy across frames via CoTracker3 (torch.hub)."""
    import torch

    dev = device or ("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
    model = torch.hub.load("facebookresearch/co-tracker", "cotracker3_offline").to(dev).eval()
    video = torch.from_numpy(frames).permute(0, 3, 1, 2).float()[None].to(dev)  # [1, T, 3, H, W]
    queries = torch.zeros((1, len(seed_xy), 3), dtype=torch.float32, device=dev)
    queries[0, :, 1:] = torch.from_numpy(seed_xy).to(dev)
    with torch.no_grad():
        pred_tracks, pred_vis = model(video, queries=queries)
    pts = pred_tracks[0].cpu().numpy().astype(np.float32)
    vis = (pred_vis[0].cpu().numpy() > 0.5).astype(bool)
    return pts, vis


def track_dense_points(
    frames: np.ndarray,
    masks: np.ndarray,
    num_points: int = 256,
    part_masks: dict[str, np.ndarray] | None = None,
    backend: str = "auto",
    device: str | None = None,
) -> DenseTracks:
    """Sample points inside `masks[0]` and track them across `frames` [T, H, W, 3]."""
    seed_xy, part_ids = sample_mask_points(
        masks[0], num_points=num_points, part_masks=part_masks, frame_idx=0
    )

    chosen = backend
    if backend == "auto":
        try:
            pts, vis = _track_cotracker(frames, seed_xy, device=device)
            chosen = "cotracker"
        except Exception:
            chosen = "klt"
            pts, vis = _track_klt(frames, masks, seed_xy)
    elif backend == "cotracker":
        pts, vis = _track_cotracker(frames, seed_xy, device=device)
    elif backend == "raft":
        pts, vis = _track_raft(frames, masks, seed_xy, device=device)
    elif backend == "klt":
        pts, vis = _track_klt(frames, masks, seed_xy)
    else:
        raise ValueError(f"Unknown tracking backend: {backend}")

    return DenseTracks(
        points=pts,
        visibility=vis,
        start_xy=seed_xy,
        part_ids=part_ids,
        backend=chosen,
    )
