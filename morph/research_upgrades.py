"""Local research upgrades (Optimizations #1, #3, #5) + scene lighting match.

- Optimization #1 export: DaS / Motion4Motion colored point-cloud conditioning video
- Optimization #3: Bidirectional optical-flow temporal stabilization
- Optimization #5: Velocity-coupled directional optical-flow motion blur
- Stage 5 preview: Reinhard LAB color transfer for outdoor scene matching
"""
from __future__ import annotations

import cv2
import numpy as np

from morph.stage2.correspondence import CANONICAL_KEYPOINTS, SKELETON_EDGES

_IDX = {n: i for i, n in enumerate(CANONICAL_KEYPOINTS)}


def reinhard_color_match(
    src_rgba: np.ndarray,
    ref_rgb: np.ndarray,
    ref_mask: np.ndarray | None = None,
    strength: float = 0.65,
) -> np.ndarray:
    """Match `src_rgba` RGB luminance/color statistics to `ref_rgb` in LAB space."""
    fg = src_rgba[..., 3] > 20
    if not fg.any():
        return src_rgba

    src_lab = cv2.cvtColor(src_rgba[..., :3], cv2.COLOR_RGB2LAB).astype(np.float32)
    ref_lab = cv2.cvtColor(ref_rgb, cv2.COLOR_RGB2LAB).astype(np.float32)

    ref_sel = ref_mask if (ref_mask is not None and ref_mask.any()) else np.ones(ref_rgb.shape[:2], bool)
    out_lab = src_lab.copy()
    for c in range(3):
        s_vals = src_lab[..., c][fg]
        r_vals = ref_lab[..., c][ref_sel]
        s_mu, s_sd = float(s_vals.mean()), max(float(s_vals.std()), 1e-3)
        r_mu, r_sd = float(r_vals.mean()), max(float(r_vals.std()), 1e-3)
        matched = (src_lab[..., c] - s_mu) * (r_sd / s_sd) + r_mu
        out_lab[..., c] = (1.0 - strength) * src_lab[..., c] + strength * matched

    out_rgb = cv2.cvtColor(np.clip(out_lab, 0, 255).astype(np.uint8), cv2.COLOR_LAB2RGB)
    out = src_rgba.copy()
    out[..., :3] = out_rgb
    return out


def directional_flow_blur(
    img_rgb: np.ndarray,
    flow: np.ndarray,
    mask: np.ndarray,
    gain: float = 1.0,
    samples: int = 7,
) -> np.ndarray:
    """Apply spatially-varying directional motion blur along optical `flow` [H, W, 2]."""
    if gain <= 0.05:
        return img_rgb
    H, W = img_rgb.shape[:2]
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    acc = np.zeros((H, W, 3), dtype=np.float32)
    ts = np.linspace(-0.5, 0.5, samples, dtype=np.float32) * gain
    for s in ts:
        mx = np.clip(xx + flow[..., 0] * s, 0, W - 1)
        my = np.clip(yy + flow[..., 1] * s, 0, H - 1)
        acc += cv2.remap(img_rgb, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE).astype(np.float32)
    blurred = np.clip(acc / len(ts), 0, 255).astype(np.uint8)
    out = img_rgb.copy()
    out[mask] = blurred[mask]
    return out


def stabilize_with_bidir_flow(
    prev_rgb: np.ndarray,
    cur_rgb: np.ndarray,
    flow_fwd: np.ndarray,
    flow_bwd: np.ndarray,
    mask: np.ndarray,
    fb_thresh: float = 2.5,
    blend: float = 0.25,
) -> np.ndarray:
    """Optimization #3: warp `prev_rgb` along `flow_fwd` on consistent pixels."""
    H, W = cur_rgb.shape[:2]
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    # Inverse warp prev -> cur using backward flow
    mx = np.clip(xx + flow_bwd[..., 0], 0, W - 1)
    my = np.clip(yy + flow_bwd[..., 1], 0, H - 1)
    prev_warped = cv2.remap(prev_rgb, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)

    ix = np.clip(np.round(mx).astype(int), 0, W - 1)
    iy = np.clip(np.round(my).astype(int), 0, H - 1)
    cons = np.linalg.norm(flow_bwd + flow_fwd[iy, ix], axis=-1) < fb_thresh
    sel = (mask & cons)[..., None]
    out = np.where(sel, (1.0 - blend) * cur_rgb + blend * prev_warped, cur_rgb)
    return np.clip(out, 0, 255).astype(np.uint8)


def render_motion_flow_conditioning(
    shape: tuple[int, int],
    tracks_pts: np.ndarray,
    tracks_vis: np.ndarray,
    target_kpts: np.ndarray,
) -> np.ndarray:
    """Optimization #1 export: DaS / Motion4Motion colored point-cloud + skeleton video [T, H, W, 3]."""
    T, N, _ = tracks_pts.shape
    H, W = shape
    rng = np.random.default_rng(0)
    pt_colors = rng.integers(60, 255, (N, 3)).tolist()
    frames = []
    for t in range(T):
        canvas = np.zeros((H, W, 3), dtype=np.uint8)
        for a, b in SKELETON_EDGES:
            pa = tuple(np.round(target_kpts[t, _IDX[a]]).astype(int))
            pb = tuple(np.round(target_kpts[t, _IDX[b]]).astype(int))
            cv2.line(canvas, pa, pb, (180, 180, 180), 3, cv2.LINE_AA)
        for n in np.where(tracks_vis[t])[0]:
            x, y = np.round(tracks_pts[t, n]).astype(int)
            if 0 <= x < W and 0 <= y < H:
                cv2.circle(canvas, (x, y), 4, pt_colors[n], -1, cv2.LINE_AA)
        frames.append(canvas)
    return np.stack(frames)
