"""2D human pose estimation and temporal smoothing.

Uses torchvision Keypoint R-CNN (COCO-17) cropped around the Stage 1 runner mask
for high accuracy on small/medium runners, with a mask-centroid heuristic fallback
for synthetic or offline tests.
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

COCO_KEYPOINTS = [
    "nose",
    "left_eye",
    "right_eye",
    "left_ear",
    "right_ear",
    "left_shoulder",
    "right_shoulder",
    "left_elbow",
    "right_elbow",
    "left_wrist",
    "right_wrist",
    "left_hip",
    "right_hip",
    "left_knee",
    "right_knee",
    "left_ankle",
    "right_ankle",
]


@dataclass
class HumanPoseSequence:
    """Per-frame COCO-17 human pose.

    keypoints: [T, 17, 2] float32 (x, y) in full-frame pixel coordinates
    scores:    [T, 17] float32 confidence in [0, 1]
    backend:   str
    """

    keypoints: np.ndarray
    scores: np.ndarray
    backend: str

    def save(self, path: str) -> None:
        np.savez_compressed(
            path,
            keypoints=self.keypoints.astype(np.float32),
            scores=self.scores.astype(np.float32),
            backend=np.array([self.backend]),
        )

    @classmethod
    def load(cls, path: str) -> "HumanPoseSequence":
        d = np.load(path, allow_pickle=False)
        return cls(
            keypoints=d["keypoints"],
            scores=d["scores"],
            backend=str(d["backend"][0]),
        )


def _mask_bbox(mask: np.ndarray, pad: float = 0.25) -> tuple[int, int, int, int] | None:
    ys, xs = np.where(mask)
    if len(xs) == 0:
        return None
    H, W = mask.shape
    x0, x1 = int(xs.min()), int(xs.max())
    y0, y1 = int(ys.min()), int(ys.max())
    bw, bh = max(1, x1 - x0), max(1, y1 - y0)
    px, py = int(bw * pad), int(bh * pad)
    return max(0, x0 - px), max(0, y0 - py), min(W, x1 + px), min(H, y1 + py)


def _estimate_keypointrcnn(
    frames: np.ndarray,
    masks: np.ndarray | None = None,
    device: str | None = None,
    batch_size: int = 8,
) -> tuple[np.ndarray, np.ndarray]:
    import torch
    from torchvision.models.detection import (
        KeypointRCNN_ResNet50_FPN_Weights,
        keypointrcnn_resnet50_fpn,
    )

    dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
    weights = KeypointRCNN_ResNet50_FPN_Weights.DEFAULT
    model = keypointrcnn_resnet50_fpn(weights=weights).to(dev).eval()

    T, H, W, _ = frames.shape
    kpts = np.zeros((T, 17, 2), dtype=np.float32)
    scores = np.zeros((T, 17), dtype=np.float32)

    with torch.no_grad():
        for i in range(0, T, batch_size):
            batch_imgs = []
            boxes = []
            for t in range(i, min(T, i + batch_size)):
                bb = _mask_bbox(masks[t]) if masks is not None else None
                if bb is None:
                    bb = (0, 0, W, H)
                x0, y0, x1, y1 = bb
                crop = frames[t, y0:y1, x0:x1]
                tens = torch.from_numpy(crop).permute(2, 0, 1).float().to(dev) / 255.0
                batch_imgs.append(tens)
                boxes.append((x0, y0))

            preds = model(batch_imgs)
            for j, pred in enumerate(preds):
                t = i + j
                x0, y0 = boxes[j]
                if len(pred["scores"]) == 0:
                    continue
                # Pick highest-scoring person detection
                best = int(torch.argmax(pred["scores"]).item())
                if float(pred["scores"][best]) < 0.25:
                    continue
                kp = pred["keypoints"][best].cpu().numpy()  # [17, 3] (x, y, vis)
                ks = pred["keypoints_scores"][best].cpu().numpy()
                kpts[t, :, 0] = kp[:, 0] + x0
                kpts[t, :, 1] = kp[:, 1] + y0
                # Convert raw logits to [0, 1] confidence
                scores[t] = 1.0 / (1.0 + np.exp(-np.clip(ks, -10.0, 10.0)))
    return kpts, scores


def _estimate_mask_heuristic(masks: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Zero-dependency geometric fallback from binary masks [T, H, W]."""
    T, H, W = masks.shape
    kpts = np.zeros((T, 17, 2), dtype=np.float32)
    scores = np.zeros((T, 17), dtype=np.float32)
    for t in range(T):
        ys, xs = np.where(masks[t])
        if len(xs) == 0:
            continue
        x0, x1 = float(xs.min()), float(xs.max())
        y0, y1 = float(ys.min()), float(ys.max())
        cx = float(xs.mean())
        h = max(1.0, y1 - y0)
        w = max(1.0, x1 - x0)
        # Approximate upright proportions
        kpts[t, 0] = [cx, y0 + 0.08 * h]  # nose
        kpts[t, 1:5] = [cx, y0 + 0.07 * h]
        kpts[t, 5] = [cx - 0.15 * w, y0 + 0.22 * h]
        kpts[t, 6] = [cx + 0.15 * w, y0 + 0.22 * h]
        kpts[t, 7] = [cx - 0.22 * w, y0 + 0.36 * h]
        kpts[t, 8] = [cx + 0.22 * w, y0 + 0.36 * h]
        kpts[t, 9] = [cx - 0.18 * w, y0 + 0.48 * h]
        kpts[t, 10] = [cx + 0.18 * w, y0 + 0.48 * h]
        kpts[t, 11] = [cx - 0.12 * w, y0 + 0.52 * h]
        kpts[t, 12] = [cx + 0.12 * w, y0 + 0.52 * h]
        kpts[t, 13] = [cx - 0.14 * w, y0 + 0.74 * h]
        kpts[t, 14] = [cx + 0.14 * w, y0 + 0.74 * h]
        kpts[t, 15] = [cx - 0.16 * w, y0 + 0.95 * h]
        kpts[t, 16] = [cx + 0.16 * w, y0 + 0.95 * h]
        scores[t] = 0.5
    return kpts, scores


def smooth_pose_sequence(
    pose: HumanPoseSequence,
    window: int = 5,
    min_score: float = 0.3,
) -> HumanPoseSequence:
    """Interpolate low-confidence joints and apply temporal moving-average smoothing."""
    kpts = pose.keypoints.copy()
    scores = pose.scores.copy()
    T, K, _ = kpts.shape
    if T < 3:
        return HumanPoseSequence(kpts, scores, pose.backend)

    # 1. Linearly interpolate missing/low-confidence frames per joint
    ts = np.arange(T)
    for k in range(K):
        good = (scores[:, k] >= min_score) & ((kpts[:, k, 0] > 0) | (kpts[:, k, 1] > 0))
        if good.sum() >= 2 and not good.all():
            kpts[:, k, 0] = np.interp(ts, ts[good], kpts[good, k, 0])
            kpts[:, k, 1] = np.interp(ts, ts[good], kpts[good, k, 1])

    # 2. Triangular temporal smoothing
    w = max(3, window | 1)
    pad = w // 2
    kernel = np.hanning(w + 2)[1:-1].astype(np.float32)
    kernel /= kernel.sum()
    out = np.empty_like(kpts)
    for k in range(K):
        for c in range(2):
            sig = np.pad(kpts[:, k, c], (pad, pad), mode="edge")
            out[:, k, c] = np.convolve(sig, kernel, mode="valid")
    return HumanPoseSequence(out, scores, pose.backend)


def estimate_human_pose(
    frames: np.ndarray,
    masks: np.ndarray | None = None,
    backend: str = "auto",
    device: str | None = None,
    smooth_window: int = 5,
) -> HumanPoseSequence:
    """Estimate COCO-17 human pose per frame."""
    chosen = backend
    if backend == "auto":
        try:
            kpts, scores = _estimate_keypointrcnn(frames, masks, device=device)
            chosen = "keypointrcnn"
        except Exception:
            if masks is None:
                raise
            kpts, scores = _estimate_mask_heuristic(masks)
            chosen = "heuristic"
    elif backend == "keypointrcnn":
        kpts, scores = _estimate_keypointrcnn(frames, masks, device=device)
    elif backend == "heuristic":
        if masks is None:
            raise ValueError("masks required for heuristic pose backend")
        kpts, scores = _estimate_mask_heuristic(masks)
    else:
        raise ValueError(f"Unknown pose backend: {backend}")

    seq = HumanPoseSequence(kpts, scores, chosen)
    if smooth_window > 1:
        seq = smooth_pose_sequence(seq, window=smooth_window)
    return seq
