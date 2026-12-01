"""3-layer depth ordering (far limbs, torso+head, near limbs) & compositing."""
from __future__ import annotations

import cv2
import numpy as np

from morph.stage2.correspondence import CANONICAL_KEYPOINTS

from .warp import warp_rgba

DEPTH_LAYERS = ("far", "body", "near")

_IDX = {name: i for i, name in enumerate(CANONICAL_KEYPOINTS)}

_LAYER_BONES = {
    "far": [
        ("shoulder_far", "elbow_far"),
        ("elbow_far", "wrist_far"),
        ("hip_far", "knee_far"),
        ("knee_far", "ankle_far"),
    ],
    "body": [
        ("nose", "eye"),
        ("eye", "ear"),
        ("nose", "jaw"),
        ("jaw", "neck"),
        ("neck", "mid_spine"),
        ("mid_spine", "pelvis"),
        ("shoulder_near", "hip_near"),
        ("shoulder_far", "hip_far"),
    ],
    "near": [
        ("shoulder_near", "elbow_near"),
        ("elbow_near", "wrist_near"),
        ("hip_near", "knee_near"),
        ("knee_near", "ankle_near"),
    ],
}

# Control points for warping each layer: layer's own joints + spine anchors
_LAYER_CTRL = {
    "far": [
        "neck", "mid_spine", "pelvis",
        "shoulder_far", "elbow_far", "wrist_far",
        "hip_far", "knee_far", "ankle_far",
    ],
    "body": [
        "nose", "eye", "ear", "jaw", "neck",
        "shoulder_near", "shoulder_far", "mid_spine", "pelvis",
    ],
    "near": [
        "neck", "mid_spine", "pelvis",
        "shoulder_near", "elbow_near", "wrist_near",
        "hip_near", "knee_near", "ankle_near",
    ],
}
_LAYER_CTRL_IDX = {k: [_IDX[n] for n in v] for k, v in _LAYER_CTRL.items()}

_PART_TO_LAYER = {
    "arm_far": "far",
    "leg_far": "far",
    "head": "body",
    "torso": "body",
    "arm_near": "near",
    "leg_near": "near",
}


def load_animal_rgba(
    image_path: str,
    flip_horizontal: bool = False,
) -> np.ndarray:
    """Load animal reference PNG as RGB+Alpha uint8 [H, W, 4]."""
    bgra = cv2.imread(image_path, cv2.IMREAD_UNCHANGED)
    if bgra is None:
        raise FileNotFoundError(image_path)
    if bgra.ndim == 2:
        rgba = cv2.cvtColor(bgra, cv2.COLOR_GRAY2RGBA)
    elif bgra.shape[2] == 3:
        rgb = cv2.cvtColor(bgra, cv2.COLOR_BGR2RGB)
        alpha = np.full(rgb.shape[:2] + (1,), 255, dtype=np.uint8)
        rgba = np.concatenate([rgb, alpha], axis=-1)
    else:
        rgba = cv2.cvtColor(bgra, cv2.COLOR_BGRA2RGBA)
    if flip_horizontal:
        rgba = np.ascontiguousarray(rgba[:, ::-1])
    return rgba


def _point_to_segments_dist2(
    px: np.ndarray,
    py: np.ndarray,
    segments: list[tuple[np.ndarray, np.ndarray]],
) -> np.ndarray:
    """Minimum squared Euclidean distance from points (px, py) to 2D segments."""
    best = np.full(px.shape, np.inf, dtype=np.float32)
    for a, b in segments:
        abx = float(b[0] - a[0])
        aby = float(b[1] - a[1])
        ab2 = abx * abx + aby * aby
        if ab2 < 1e-6:
            d2 = (px - a[0]) ** 2 + (py - a[1]) ** 2
        else:
            t = np.clip(((px - a[0]) * abx + (py - a[1]) * aby) / ab2, 0.0, 1.0)
            cx = a[0] + t * abx
            cy = a[1] + t * aby
            d2 = (px - cx) ** 2 + (py - cy) ** 2
        best = np.minimum(best, d2)
    return best


def _voronoi_layer_masks(
    fg_mask: np.ndarray,
    kpts: np.ndarray,
) -> dict[str, np.ndarray]:
    """Partition `fg_mask` [H, W] into far/body/near by nearest skeleton bone."""
    ys, xs = np.where(fg_mask)
    H, W = fg_mask.shape
    out = {layer: np.zeros((H, W), dtype=bool) for layer in DEPTH_LAYERS}
    if len(xs) == 0:
        return out

    px = xs.astype(np.float32)
    py = ys.astype(np.float32)
    dists = []
    for layer in DEPTH_LAYERS:
        segs = [(kpts[_IDX[a]], kpts[_IDX[b]]) for a, b in _LAYER_BONES[layer]]
        d2 = _point_to_segments_dist2(px, py, segs)
        # Favor body for torso/belly/mane/tail so limbs only claim actual legs
        if layer == "body":
            d2 = d2 * (0.55 ** 2)
        dists.append(d2)
    nearest = np.argmin(np.stack(dists, axis=0), axis=0)
    for li, layer in enumerate(DEPTH_LAYERS):
        sel = nearest == li
        out[layer][ys[sel], xs[sel]] = True
    return out


def split_animal_layers(
    animal_rgba: np.ndarray,
    animal_kpts: np.ndarray,
    alpha_thresh: int = 80,
) -> dict[str, np.ndarray]:
    """Split animal RGBA [H, W, 4] into {'far', 'body', 'near'} RGBA [H, W, 4]."""
    fg = animal_rgba[..., 3] > alpha_thresh
    masks = _voronoi_layer_masks(fg, animal_kpts)
    layers = {}
    for layer in DEPTH_LAYERS:
        im = animal_rgba.copy()
        im[..., 3] = np.where(masks[layer], animal_rgba[..., 3], 0)
        layers[layer] = im
    return layers


def split_human_layers(
    frame_rgb: np.ndarray,
    runner_mask: np.ndarray,
    part_masks_t: dict[str, np.ndarray] | None = None,
    human_kpts: np.ndarray | None = None,
) -> dict[str, np.ndarray]:
    """Split human runner into {'far', 'body', 'near'} RGBA [H, W, 4]."""
    H, W = runner_mask.shape
    layer_masks = {layer: np.zeros((H, W), dtype=bool) for layer in DEPTH_LAYERS}

    if part_masks_t:
        assigned = np.zeros((H, W), dtype=bool)
        for part_name, pm in part_masks_t.items():
            target_layer = _PART_TO_LAYER.get(part_name, "body")
            m = pm & runner_mask
            layer_masks[target_layer] |= m
            assigned |= m
        leftover = runner_mask & ~assigned
        if leftover.any():
            if human_kpts is not None:
                vor = _voronoi_layer_masks(leftover, human_kpts)
                for layer in DEPTH_LAYERS:
                    layer_masks[layer] |= vor[layer]
            else:
                layer_masks["body"] |= leftover
    elif human_kpts is not None:
        layer_masks = _voronoi_layer_masks(runner_mask, human_kpts)
    else:
        layer_masks["body"] = runner_mask.copy()

    layers = {}
    for layer in DEPTH_LAYERS:
        rgba = np.zeros((H, W, 4), dtype=np.uint8)
        rgba[..., :3] = frame_rgb
        rgba[..., 3] = np.where(layer_masks[layer], 255, 0).astype(np.uint8)
        layers[layer] = rgba
    return layers


def composite_layers_over(
    layers_rgba: dict[str, np.ndarray],
    bg_rgb: np.ndarray,
) -> np.ndarray:
    """Alpha-composite far -> body -> near back-to-front onto `bg_rgb` [H, W, 3]."""
    canvas = bg_rgb.astype(np.float32).copy()
    for layer in DEPTH_LAYERS:
        if layer not in layers_rgba:
            continue
        im = layers_rgba[layer].astype(np.float32)
        a = im[..., 3:4] / 255.0
        canvas = im[..., :3] * a + canvas * (1.0 - a)
    return np.clip(canvas, 0, 255).astype(np.uint8)


def morph_frame_layered(
    human_layers: dict[str, np.ndarray],
    animal_layers: dict[str, np.ndarray],
    human_kpts: np.ndarray,
    animal_kpts: np.ndarray,
    target_kpts: np.ndarray,
    alpha: float | np.ndarray,
    bg_rgb: np.ndarray,
    method: str = "mls",
    grid_step: int = 6,
) -> tuple[np.ndarray, np.ndarray]:
    """Warp each depth layer for human & animal into `target_kpts`, blend & composite.

    Returns (composited_rgb [H, W, 3], morphed_fg_rgba [H, W, 4]).
    """
    H, W = bg_rgb.shape[:2]
    a_map = np.asarray(alpha, dtype=np.float32)
    if a_map.ndim == 2:
        a_map = a_map[..., None]

    blended_layers: dict[str, np.ndarray] = {}
    fg_canvas = np.zeros((H, W, 4), dtype=np.float32)

    for layer in DEPTH_LAYERS:
        idx = _LAYER_CTRL_IDX[layer]
        dst = target_kpts[idx]

        h_w = warp_rgba(
            human_layers[layer], human_kpts[idx], dst, (H, W), method=method, grid_step=grid_step
        ).astype(np.float32)
        a_w = warp_rgba(
            animal_layers[layer], animal_kpts[idx], dst, (H, W), method=method, grid_step=grid_step
        ).astype(np.float32)

        # Premultiplied alpha blend prevents dark/white halos at mismatched edges
        h_a = h_w[..., 3:4] / 255.0
        a_a = a_w[..., 3:4] / 255.0
        h_pm = h_w[..., :3] * h_a
        a_pm = a_w[..., :3] * a_a

        out_a = (1.0 - a_map) * h_a + a_map * a_a
        out_pm = (1.0 - a_map) * h_pm + a_map * a_pm
        out_rgb = np.where(out_a > 1e-4, out_pm / np.maximum(out_a, 1e-4), 0.0)

        layer_rgba = np.concatenate(
            [np.clip(out_rgb, 0, 255), np.clip(out_a * 255.0, 0, 255)], axis=-1
        ).astype(np.uint8)
        blended_layers[layer] = layer_rgba

        # Accumulate foreground RGBA back-to-front
        la = layer_rgba[..., 3:4].astype(np.float32) / 255.0
        fg_canvas[..., :3] = layer_rgba[..., :3].astype(np.float32) * la + fg_canvas[..., :3] * (1.0 - la)
        fg_canvas[..., 3:4] = la + fg_canvas[..., 3:4] * (1.0 - la)

    fg_rgb = np.where(fg_canvas[..., 3:4] > 1e-4, fg_canvas[..., :3] / np.maximum(fg_canvas[..., 3:4], 1e-4), 0.0)
    fg_out = np.concatenate([np.clip(fg_rgb, 0, 255), np.clip(fg_canvas[..., 3:4] * 255.0, 0, 255)], axis=-1).astype(np.uint8)

    comp = composite_layers_over(blended_layers, bg_rgb)
    return comp, fg_out
