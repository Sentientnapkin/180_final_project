"""Synthetic tests for Stage 5 (4-step grounding & lighting-matched compositing).

Run:  python tests/test_stage5.py
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from morph.stage2 import CANONICAL_KEYPOINTS  # noqa: E402
from morph.stage5 import (  # noqa: E402
    apply_ground_shadow,
    apply_light_wrap,
    extract_shadow_ratio,
    ground_and_composite,
    match_defocus_and_grain,
    transfer_bilateral_lighting,
)


def test_shadow_extraction_and_ao():
    H, W = 100, 120
    plate = np.full((H, W, 3), 200, dtype=np.uint8)
    frame = plate.copy()
    mask = np.zeros((H, W), dtype=bool)
    mask[20:70, 40:60] = True
    frame[mask] = (50, 80, 120)
    # Cast shadow on ground band (y=75..85, x=60..100)
    frame[75:85, 60:100] = 100

    s_ratio = extract_shadow_ratio(frame, plate, mask, foot_y=70.0)
    assert s_ratio[80, 80, 0] < 0.7
    assert s_ratio[10, 10, 0] > 0.98

    paws = np.array([[50, 70], [70, 70]], dtype=np.float32)
    grounded = apply_ground_shadow(plate, s_ratio, paws, alpha=1.0)
    assert grounded[80, 80, 0] < 140
    assert grounded[72, 50, 0] < 190


def test_bilateral_lighting_transfer():
    H, W = 60, 60
    a_rgb = np.full((H, W, 3), 220, dtype=np.uint8)  # bright animal
    h_rgb = np.full((H, W, 3), 90, dtype=np.uint8)   # darker shaded human
    mask = np.zeros((H, W), dtype=bool)
    mask[10:50, 10:50] = True
    out = transfer_bilateral_lighting(a_rgb, mask, h_rgb, mask, strength=0.8)
    assert out[30, 30].mean() < a_rgb[30, 30].mean() - 40


def test_defocus_grain_and_light_wrap():
    H, W = 60, 60
    fg = np.full((H, W, 3), 60, dtype=np.uint8)
    mask = np.zeros((H, W), dtype=bool)
    mask[15:45, 15:45] = True
    fg2 = match_defocus_and_grain(fg, mask, blur_sigma=0.8, grain_std=3.0, seed=1)
    assert fg2[mask].std() > 1.0

    bg = np.full((H, W, 3), 240, dtype=np.uint8)
    a = mask.astype(np.float32)
    wrapped = apply_light_wrap(fg, a, bg, ring_px=3, opacity=0.3)
    # Boundary pixel should brighten from light-wrap while center stays ~60
    assert wrapped[16, 30].mean() > wrapped[30, 30].mean()


def test_ground_and_composite_end_to_end():
    H, W = 100, 120
    plate = np.full((H, W, 3), 180, dtype=np.uint8)
    orig = plate.copy()
    mask = np.zeros((H, W), dtype=bool)
    mask[20:80, 45:65] = True
    orig[mask] = (80, 90, 100)
    orig[80:90, 65:105] = 95  # shadow

    fg_rgba = np.zeros((H, W, 4), dtype=np.uint8)
    fg_rgba[40:80, 35:85] = (170, 130, 90, 255)
    kpts = np.full((len(CANONICAL_KEYPOINTS), 2), 60.0, dtype=np.float32)
    kpts[10] = [40, 80]
    kpts[12] = [55, 80]
    kpts[15] = [75, 80]
    kpts[18] = [80, 80]

    comp = ground_and_composite(fg_rgba, orig, plate, mask, kpts, alpha_t=1.0)
    assert comp.shape == (H, W, 3) and comp.dtype == np.uint8
    assert comp[85, 85, 0] < 140  # shadow preserved


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print("PASS", name)
