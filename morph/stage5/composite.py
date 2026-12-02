"""4-Step Grounding Pass for compositing warped animal onto real video plate.

1. Ground Contact Shadow: extract runner's shadow ratio I_t / B_t + paw AO ovals.
2. Bilateral L_base Lighting Transfer: copy low-frequency shading from runner -> animal.
3. Defocus & Grain Match: match camera softness and subtle luminance grain.
4. Edge Light-Wrap: screen-blend blurred B_t onto a 4px inner silhouette ring.
"""
from __future__ import annotations

import cv2
import numpy as np

from morph.stage2.correspondence import CANONICAL_KEYPOINTS

_IDX = {n: i for i, n in enumerate(CANONICAL_KEYPOINTS)}


def extract_shadow_ratio(
    frame_rgb: np.ndarray,
    plate_rgb: np.ndarray,
    runner_mask: np.ndarray,
    foot_y: float,
    band_up: int = 20,
    band_down: int = 80,
) -> np.ndarray:
    """Extract per-pixel shadow darkening ratio S_t in [0.35, 1.0] near the ground."""
    H, W = frame_rgb.shape[:2]
    f = frame_rgb.astype(np.float32) + 8.0
    b = plate_rgb.astype(np.float32) + 8.0
    ratio = np.clip(f / b, 0.35, 1.0)

    # Restrict to ground band around feet and outside dilated runner mask
    dil = cv2.dilate(runner_mask.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))) > 0
    y0 = max(0, int(foot_y) - band_up)
    y1 = min(H, int(foot_y) + band_down)
    band = np.zeros((H, W), dtype=bool)
    band[y0:y1, :] = True
    keep = band & ~dil

    # Only keep pixels that are actually darker than plate (shadow), smooth edges
    shadow = np.where(keep[..., None], ratio, 1.0)
    shadow = cv2.GaussianBlur(shadow, (0, 0), sigmaX=3.0)
    return np.clip(shadow, 0.35, 1.0).astype(np.float32)


def apply_ground_shadow(
    plate_rgb: np.ndarray,
    shadow_ratio: np.ndarray,
    paw_pts: np.ndarray | None = None,
    alpha: float = 1.0,
    ao_strength: float = 0.38,
) -> np.ndarray:
    """Multiply extracted shadow ratio + paw ambient occlusion ovals into `plate_rgb`."""
    out = plate_rgb.astype(np.float32) * shadow_ratio
    if paw_pts is not None and len(paw_pts) > 0 and alpha > 0.05:
        H, W = plate_rgb.shape[:2]
        ao = np.zeros((H, W), dtype=np.float32)
        for x, y in paw_pts:
            cx, cy = int(round(x)), int(round(y))
            if 0 <= cx < W and 0 <= cy < H:
                cv2.ellipse(ao, (cx, cy + 2), (14, 5), 0, 0, 360, 1.0, -1)
        ao = cv2.GaussianBlur(ao, (0, 0), sigmaX=6.0)
        ao = np.clip(ao * ao_strength * alpha, 0.0, 0.6)[..., None]
        out = out * (1.0 - ao)
    return np.clip(out, 0, 255).astype(np.uint8)


def transfer_bilateral_lighting(
    animal_rgb: np.ndarray,
    animal_mask: np.ndarray,
    human_rgb: np.ndarray,
    human_mask: np.ndarray,
    strength: float = 0.6,
) -> np.ndarray:
    """Transfer low-frequency LAB luminance shading from human -> animal while keeping fur detail."""
    if not animal_mask.any() or not human_mask.any():
        return animal_rgb

    a_lab = cv2.cvtColor(animal_rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    h_lab = cv2.cvtColor(human_rgb, cv2.COLOR_RGB2LAB).astype(np.float32)

    a_base = cv2.bilateralFilter(a_lab[..., 0], d=9, sigmaColor=40, sigmaSpace=40)
    a_detail = a_lab[..., 0] - a_base
    h_base = cv2.bilateralFilter(h_lab[..., 0], d=9, sigmaColor=40, sigmaSpace=40)

    # Match global low-frequency L_base mean/std + top-to-bottom shading gradient
    a_vals = a_base[animal_mask]
    h_vals = h_base[human_mask]
    a_mu, a_sd = float(a_vals.mean()), max(float(a_vals.std()), 1e-3)
    h_mu, h_sd = float(h_vals.mean()), max(float(h_vals.std()), 1e-3)
    target_base = (a_base - a_mu) * (h_sd / a_sd) + h_mu

    # Also match warm/cool color tint gently (30%)
    out_lab = a_lab.copy()
    new_base = (1.0 - strength) * a_base + strength * target_base
    out_lab[..., 0] = np.clip(new_base + a_detail, 0.0, 255.0)
    for c in (1, 2):
        am = float(a_lab[..., c][animal_mask].mean())
        hm = float(h_lab[..., c][human_mask].mean())
        out_lab[..., c] = np.clip(a_lab[..., c] + 0.35 * (hm - am), 0.0, 255.0)

    out_rgb = cv2.cvtColor(out_lab.astype(np.uint8), cv2.COLOR_LAB2RGB)
    res = animal_rgb.copy()
    res[animal_mask] = out_rgb[animal_mask]
    return res


def match_defocus_and_grain(
    fg_rgb: np.ndarray,
    fg_mask: np.ndarray,
    blur_sigma: float = 0.7,
    grain_std: float = 2.0,
    seed: int = 0,
) -> np.ndarray:
    """Apply subtle lens softness and luminance grain inside `fg_mask`."""
    out = fg_rgb.astype(np.float32)
    if blur_sigma > 0.1:
        blurred = cv2.GaussianBlur(out, (0, 0), sigmaX=blur_sigma)
        out = np.where(fg_mask[..., None], blurred, out)
    if grain_std > 0:
        rng = np.random.default_rng(seed)
        noise = rng.normal(0.0, grain_std, fg_rgb.shape[:2]).astype(np.float32)[..., None]
        out = np.where(fg_mask[..., None], out + noise, out)
    return np.clip(out, 0, 255).astype(np.uint8)


def apply_light_wrap(
    fg_rgb: np.ndarray,
    alpha_matte: np.ndarray,
    bg_rgb: np.ndarray,
    ring_px: int = 4,
    opacity: float = 0.18,
) -> np.ndarray:
    """Screen-blend blurred background onto a narrow inner silhouette ring."""
    m = (alpha_matte > 0.25).astype(np.uint8)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ring_px * 2 + 1, ring_px * 2 + 1))
    inner = cv2.erode(m, k)
    ring = cv2.GaussianBlur((m - inner).astype(np.float32), (0, 0), sigmaX=1.5)[..., None]
    bg_blur = cv2.GaussianBlur(bg_rgb.astype(np.float32), (0, 0), sigmaX=12.0)

    fg_f = fg_rgb.astype(np.float32) / 255.0
    bg_f = bg_blur / 255.0
    screen = 1.0 - (1.0 - fg_f) * (1.0 - bg_f)
    w = np.clip(ring * opacity, 0.0, 1.0)
    out = fg_f * (1.0 - w) + screen * w
    return np.clip(out * 255.0, 0, 255).astype(np.uint8)


def ground_and_composite(
    fg_rgba: np.ndarray,
    orig_frame_rgb: np.ndarray,
    plate_rgb: np.ndarray,
    runner_mask: np.ndarray,
    target_kpts: np.ndarray,
    alpha_t: float,
    erode_rim_px: int = 1,
    seed: int = 0,
) -> np.ndarray:
    """Run full 4-step grounding pass and composite `fg_rgba` onto `plate_rgb`."""
    fg_rgb = fg_rgba[..., :3].copy()
    a_matte = fg_rgba[..., 3].astype(np.float32) / 255.0

    # Strip 1px outer white fringe when animal is active
    if erode_rim_px > 0 and alpha_t > 0.1:
        m_u8 = (a_matte > 0.2).astype(np.uint8) * 255
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (erode_rim_px * 2 + 1, erode_rim_px * 2 + 1))
        m_er = cv2.erode(m_u8, k).astype(np.float32) / 255.0
        m_er = cv2.GaussianBlur(m_er, (0, 0), sigmaX=0.8)
        a_matte = np.minimum(a_matte, m_er)

    fg_mask = a_matte > 0.2

    # 1. Ground contact shadow + paw AO
    foot_y = float(max(target_kpts[_IDX["ankle_near"], 1], target_kpts[_IDX["ankle_far"], 1]))
    s_ratio = extract_shadow_ratio(orig_frame_rgb, plate_rgb, runner_mask, foot_y)
    paw_pts = np.stack([
        target_kpts[_IDX["ankle_near"]],
        target_kpts[_IDX["ankle_far"]],
        target_kpts[_IDX["wrist_near"]],
        target_kpts[_IDX["wrist_far"]],
    ])
    # Only place AO on paws near the ground line
    grounded = paw_pts[paw_pts[:, 1] >= foot_y - 25.0]
    grounded_bg = apply_ground_shadow(plate_rgb, s_ratio, grounded, alpha=alpha_t)

    # 2. Bilateral L_base lighting transfer (weighted by alpha_t)
    if alpha_t > 0.05:
        fg_rgb = transfer_bilateral_lighting(
            fg_rgb, fg_mask, orig_frame_rgb, runner_mask, strength=0.6 * alpha_t
        )

    # 3. Defocus & grain match
    if alpha_t > 0.05:
        fg_rgb = match_defocus_and_grain(
            fg_rgb, fg_mask, blur_sigma=0.7 * alpha_t, grain_std=2.0 * alpha_t, seed=seed
        )

    # 4. Light-wrap
    fg_rgb = apply_light_wrap(fg_rgb, a_matte, grounded_bg, ring_px=4, opacity=0.18 * max(alpha_t, 0.3))

    a3 = a_matte[..., None]
    comp = fg_rgb.astype(np.float32) * a3 + grounded_bg.astype(np.float32) * (1.0 - a3)
    return np.clip(comp, 0, 255).astype(np.uint8)
