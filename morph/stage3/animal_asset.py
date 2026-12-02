"""Animal asset preprocessing & SDF silhouette blending (Ideas 1, 2, 3).

1. Edge Color Bleed + Soft Fringe Cleanup: dilates foreground RGB outward by 8px
   before cv2.remap so bilinear interpolation never pulls black (0,0,0) into fur edges.
2. Occluded-Flank Inpainting + Feathered Limb Roots: inpaints the `body` layer under
   `near` limbs (INPAINT_TELEA) and ramps limb alpha smoothly over a 16px root overlap.
3. SDF Silhouette Blending: blends signed distance fields D_H and D_A instead of raw
   alpha cross-dissolve, eliminating double-outline ghosting at alpha in [0.2, 0.8].
"""
from __future__ import annotations

import cv2
import numpy as np

from morph.stage2.correspondence import CANONICAL_KEYPOINTS

from .layers import DEPTH_LAYERS, _LAYER_CTRL_IDX, _voronoi_layer_masks
from .warp import warp_rgba

_IDX = {n: i for i, n in enumerate(CANONICAL_KEYPOINTS)}


def edge_bleed_rgba(rgba: np.ndarray, bleed_px: int = 8, alpha_thresh: int = 80) -> np.ndarray:
    """Strip low-alpha watermark, soften edge slightly, and bleed RGB outward by `bleed_px`."""
    out = rgba.copy()
    fg = out[..., 3] > alpha_thresh
    # Clean alpha: zero out faint watermark, keep crisp+soft edge
    alpha_clean = np.where(fg, out[..., 3], 0).astype(np.uint8)
    # 1.5px Gaussian feather on binary boundary for anti-aliased fur edge
    alpha_soft = cv2.GaussianBlur(alpha_clean, (0, 0), sigmaX=1.0)
    alpha_clean = np.minimum(alpha_clean, alpha_soft)

    rgb = out[..., :3].copy()
    # Iteratively dilate foreground RGB into transparent pixels
    known = fg.copy()
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    for _ in range(bleed_px):
        dil_mask = cv2.dilate(known.astype(np.uint8), k) > 0
        ring = dil_mask & ~known
        if not ring.any():
            break
        # Average neighbor RGB via 3x3 blur of known pixels
        num = cv2.blur(np.where(known[..., None], rgb.astype(np.float32), 0.0), (3, 3))
        den = cv2.blur(known.astype(np.float32), (3, 3))[..., None]
        fill = np.where(den > 1e-4, num / np.maximum(den, 1e-4), rgb.astype(np.float32))
        rgb[ring] = np.clip(fill[ring], 0, 255).astype(np.uint8)
        known = dil_mask

    out[..., :3] = rgb
    out[..., 3] = alpha_clean
    return out


def prepare_upgraded_animal_layers(
    animal_rgba: np.ndarray,
    animal_kpts: np.ndarray,
    alpha_thresh: int = 80,
    overlap_px: int = 16,
    bleed_px: int = 8,
) -> dict[str, np.ndarray]:
    """Build upgraded {'far', 'body', 'near'} layers with flank inpaint + feathered roots."""
    pre = edge_bleed_rgba(animal_rgba, bleed_px=bleed_px, alpha_thresh=alpha_thresh)
    fg = pre[..., 3] > 20
    vor = _voronoi_layer_masks(fg, animal_kpts)

    # Idea 2a: Inpaint `body` under `near` limbs (and `far` limbs) so swinging legs reveal fur
    inpaint_mask = ((vor["near"] | vor["far"]) & fg).astype(np.uint8) * 255
    inpaint_mask = cv2.dilate(inpaint_mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)))
    body_rgb = cv2.inpaint(pre[..., :3], inpaint_mask, inpaintRadius=7, flags=cv2.INPAINT_TELEA)

    # Expand body mask under limb roots so there is never a hole behind swinging legs
    k_ov = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (overlap_px * 2 + 1, overlap_px * 2 + 1))
    body_expanded = (vor["body"] | (cv2.dilate(vor["body"].astype(np.uint8), k_ov) > 0)) & fg

    layers = {}
    for layer in DEPTH_LAYERS:
        im = pre.copy()
        if layer == "body":
            im[..., :3] = body_rgb
            # Re-bleed inpainted body RGB outward
            im = edge_bleed_rgba(
                np.concatenate([body_rgb, np.where(body_expanded, pre[..., 3], 0)[..., None].astype(np.uint8)], axis=-1),
                bleed_px=bleed_px,
                alpha_thresh=10,
            )
        else:
            # Idea 2b: Feathered limb root ramp into body over `overlap_px`
            m_limb = vor[layer]
            dist_from_limb = cv2.distanceTransform((~m_limb).astype(np.uint8), cv2.DIST_L2, 3)
            ramp = np.clip(1.0 - dist_from_limb / float(max(overlap_px, 1)), 0.0, 1.0)
            # Only extend into body_expanded, keep exterior sharp
            soft_mask = np.where(m_limb, 1.0, np.where(fg & body_expanded, ramp, 0.0))
            im[..., 3] = np.clip(pre[..., 3].astype(np.float32) * soft_mask, 0, 255).astype(np.uint8)
        layers[layer] = im
    return layers


def _mask_sdf(mask: np.ndarray) -> np.ndarray:
    """Signed distance field: >0 inside mask, <0 outside mask."""
    m = mask.astype(np.uint8)
    d_in = cv2.distanceTransform(m, cv2.DIST_L2, 3)
    d_out = cv2.distanceTransform(1 - m, cv2.DIST_L2, 3)
    return d_in - d_out


def morph_frame_upgraded(
    human_layers: dict[str, np.ndarray],
    animal_layers: dict[str, np.ndarray],
    human_kpts: np.ndarray,
    animal_kpts: np.ndarray,
    target_kpts: np.ndarray,
    alpha: float,
    bg_rgb: np.ndarray,
    method: str = "mls",
    grid_step: int = 6,
    sdf_width: float = 2.0,
) -> np.ndarray:
    """Warp layers + blend RGB + unify silhouette via SDF interpolation (Idea 3)."""
    H, W = bg_rgb.shape[:2]

    h_canvas = np.zeros((H, W, 4), dtype=np.float32)
    a_canvas = np.zeros((H, W, 4), dtype=np.float32)

    for layer in DEPTH_LAYERS:
        idx = _LAYER_CTRL_IDX[layer]
        dst = target_kpts[idx]
        hw = warp_rgba(human_layers[layer], human_kpts[idx], dst, (H, W), method=method, grid_step=grid_step).astype(np.float32)
        aw = warp_rgba(animal_layers[layer], animal_kpts[idx], dst, (H, W), method=method, grid_step=grid_step).astype(np.float32)

        ha = hw[..., 3:4] / 255.0
        aa = aw[..., 3:4] / 255.0
        h_canvas[..., :3] = hw[..., :3] * ha + h_canvas[..., :3] * (1.0 - ha)
        h_canvas[..., 3:4] = ha + h_canvas[..., 3:4] * (1.0 - ha)
        a_canvas[..., :3] = aw[..., :3] * aa + a_canvas[..., :3] * (1.0 - aa)
        a_canvas[..., 3:4] = aa + a_canvas[..., 3:4] * (1.0 - aa)

    ha_tot = h_canvas[..., 3:4]
    aa_tot = a_canvas[..., 3:4]
    h_rgb = np.where(ha_tot > 1e-4, h_canvas[..., :3] / np.maximum(ha_tot, 1e-4), 0.0)
    a_rgb = np.where(aa_tot > 1e-4, a_canvas[..., :3] / np.maximum(aa_tot, 1e-4), 0.0)

    # Idea 3: SDF silhouette interpolation -> one continuous solid silhouette
    h_bin = ha_tot[..., 0] > 0.35
    a_bin = aa_tot[..., 0] > 0.35
    if h_bin.any() and a_bin.any():
        d_h = _mask_sdf(h_bin)
        d_a = _mask_sdf(a_bin)
        d_morph = (1.0 - alpha) * d_h + alpha * d_a
        m_sdf = 1.0 / (1.0 + np.exp(-np.clip(d_morph / max(sdf_width, 0.5), -20.0, 20.0)))
        # Preserve fine fur edge detail weighted by alpha
        m_fur = (1.0 - alpha) * ha_tot[..., 0] + alpha * aa_tot[..., 0]
        m_morph = (0.75 * m_sdf + 0.25 * m_fur)[..., None]
    else:
        m_morph = (1.0 - alpha) * ha_tot + alpha * aa_tot

    # Blend RGB using normalized weights where both exist, else fill from whichever exists
    w_h = (1.0 - alpha) * ha_tot
    w_a = alpha * aa_tot
    w_sum = w_h + w_a
    fg_rgb = np.where(w_sum > 1e-4, (w_h * h_rgb + w_a * a_rgb) / np.maximum(w_sum, 1e-4), 0.0)

    comp = fg_rgb * m_morph + bg_rgb.astype(np.float32) * (1.0 - m_morph)
    return np.clip(comp, 0, 255).astype(np.uint8)
