"""Synthetic tests for Stage 3 (layered inverse warping).

Run:  python tests/test_stage3.py
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from morph.stage2 import CANONICAL_KEYPOINTS  # noqa: E402
from morph.stage3 import (  # noqa: E402
    composite_layers_over,
    mls_rigid_grid,
    morph_frame_layered,
    split_animal_layers,
    split_human_layers,
    tps_grid,
    warp_field_jacobian_det,
    warp_rgba,
)


def test_mls_and_tps_identity_and_translation():
    H, W = 120, 160
    pts = np.array([[30, 30], [120, 30], [30, 90], [120, 90], [75, 60]], dtype=np.float32)

    for fn in (mls_rigid_grid, tps_grid):
        mx, my = fn(pts, pts, (H, W), grid_step=4)
        gy, gx = np.mgrid[0:H, 0:W]
        err = np.abs(mx - gx).max() + np.abs(my - gy).max()
        assert err < 1e-2, f"{fn.__name__} identity err={err}"

        # Rigid translation by (+15, -10) -> inverse map should shift by (-15, +10)
        dst = pts + np.array([15.0, -10.0], dtype=np.float32)
        mx2, my2 = fn(pts, dst, (H, W), grid_step=4)
        det = warp_field_jacobian_det(mx2, my2)
        assert (det[5:-5, 5:-5] > 0.5).all(), f"{fn.__name__} foldover detected!"
        err_t = np.abs(mx2[60, 80] - (80 - 15)) + np.abs(my2[60, 80] - (60 + 10))
        assert err_t < 0.5, f"{fn.__name__} translation err={err_t}"


def test_warp_rgba_moves_circle():
    H, W = 120, 160
    img = np.zeros((H, W, 4), dtype=np.uint8)
    yy, xx = np.mgrid[0:H, 0:W]
    circle = ((xx - 50) ** 2 + (yy - 60) ** 2) <= 15 ** 2
    img[circle] = (255, 80, 40, 255)

    src = np.array([[50, 60], [30, 40], [70, 40], [30, 80], [70, 80]], dtype=np.float32)
    dst = src + np.array([40.0, 10.0], dtype=np.float32)
    warped = warp_rgba(img, src, dst, (H, W), method="mls", grid_step=4)
    ys, xs = np.where(warped[..., 3] > 128)
    assert abs(xs.mean() - 90.0) < 1.5 and abs(ys.mean() - 70.0) < 1.5


def test_layered_compositing_order():
    H, W = 60, 80
    bg = np.zeros((H, W, 3), dtype=np.uint8)
    layers = {}
    for layer, col in [("far", (0, 0, 255)), ("body", (0, 255, 0)), ("near", (255, 0, 0))]:
        im = np.zeros((H, W, 4), dtype=np.uint8)
        im[15:45, 20:60, :3] = col
        im[15:45, 20:60, 3] = 255
        layers[layer] = im
    comp = composite_layers_over(layers, bg)
    # Near (red) should be on top of body (green) and far (blue)
    assert tuple(comp[30, 40]) == (255, 0, 0)


def test_morph_frame_layered_end_to_end():
    H, W = 120, 160
    bg = np.full((H, W, 3), 100, dtype=np.uint8)
    frame = bg.copy()
    mask = np.zeros((H, W), dtype=bool)
    mask[30:90, 60:100] = True
    frame[mask] = (200, 150, 100)

    kpts = np.array([[70 + i * 1.5, 40 + (i % 4) * 12] for i in range(len(CANONICAL_KEYPOINTS))], dtype=np.float32)
    animal = np.zeros((H, W, 4), dtype=np.uint8)
    animal[40:80, 50:110] = (30, 30, 30, 255)

    h_layers = split_human_layers(frame, mask, human_kpts=kpts)
    a_layers = split_animal_layers(animal, kpts)

    comp0, fg0 = morph_frame_layered(h_layers, a_layers, kpts, kpts, kpts, 0.0, bg)
    comp1, fg1 = morph_frame_layered(h_layers, a_layers, kpts, kpts, kpts, 1.0, bg)
    assert comp0.shape == (H, W, 3) and fg0.shape == (H, W, 4)
    assert np.allclose(comp0[mask], frame[mask], atol=3)
    assert np.allclose(comp1[50, 80], [30, 30, 30], atol=3)


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print("PASS", name)
