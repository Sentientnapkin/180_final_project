"""WS-E2 canonical-canvas geometry: crop / warp / inverse-warp round trip (CPU, synthetic data only).

Run: PYTHONPATH=<test_pylibs> $RT -m pytest tests/test_ws_e2.py   or   $RT tests/test_ws_e2.py
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from next_gen import ws_e2 as E  # noqa: E402


def _texture(h, w, seed=0):
    import cv2
    rng = np.random.default_rng(seed)
    img = rng.integers(0, 255, (h // 8, w // 8, 3), dtype=np.uint8)
    return cv2.resize(img, (w, h), interpolation=cv2.INTER_CUBIC)  # smooth (band-limited) texture


def test_affine_inverse_is_identity():
    A = E.window_affine(600.0, 350.0, 400.0)
    Ai = E.invert(A)
    P = np.vstack([A, [0, 0, 1]]) @ np.vstack([Ai, [0, 0, 1]])
    assert np.allclose(P, np.eye(3), atol=1e-9)


def test_window_centre_and_size():
    A = E.window_affine(640.0, 360.0, 480.0)
    c = A @ np.array([(E.CW - 1) / 2, (E.CH - 1) / 2, 1])
    assert np.allclose(c, [640, 360])
    tl, br = A @ np.array([-0.5, -0.5, 1]), A @ np.array([E.CW - 0.5, E.CH - 0.5, 1])
    assert np.isclose(br[1] - tl[1], 480) and np.isclose((br[0] - tl[0]) / (br[1] - tl[1]), E.CW / E.CH)


def test_full_affine_matches_resize_geometry():
    """The full-frame arm's canvas->720p map is the pixel-centre map of a plain 832x480 <-> 1280x720 resize."""
    A = E.full_affine()
    assert np.allclose(A @ np.array([-0.5, -0.5, 1]), [-0.5, -0.5])
    assert np.allclose(A @ np.array([E.CW - 0.5, E.CH - 0.5, 1]), [E.W720 - 0.5, E.H720 - 0.5])


def test_round_trip_zoom_in():
    """720p -> canvas (zoom 1.25) -> 720p reproduces the frame inside the window (interpolation error only)."""
    img = _texture(E.H720, E.W720)
    A = E.window_affine(620.0, 380.0, 576.0)
    can = E.warp_rgb(img, A)
    back, valid = E.inverse_warp(can, A)
    import cv2
    core = cv2.erode(valid.astype(np.uint8), np.ones((9, 9), np.uint8)).astype(bool)
    err = np.abs(back.astype(np.float32) - img.astype(np.float32))[core].mean()
    assert core.mean() > 0.5 and err < 3.0, err


def test_round_trip_zoom_out_with_padding():
    """A window larger than the frame: every in-frame pixel survives the round trip (padding never comes back)."""
    img = _texture(E.H720, E.W720, seed=1)
    A = E.window_affine(640.0, 360.0, 1100.0)
    inside = E.inside_frame(A)
    assert 0.2 < inside.mean() < 0.9
    can = E.warp_rgb(img, A)
    back, valid = E.inverse_warp(can, A)
    assert valid[5:-5, 5:-5].all()  # the whole frame lies inside the canvas
    err = np.abs(back.astype(np.float32) - img.astype(np.float32))[20:-20, 20:-20].mean()
    assert err < 12.0, err  # zoom-out loses detail (0.65x), but no misregistration


def test_mask_warp_consistent_with_rgb():
    """A 480p mask and the 720p RGB of the same field of view land on the same canvas pixels."""
    m480 = np.zeros((480, 832), bool)
    m480[200:300, 300:420] = True
    img = np.zeros((E.H720, E.W720, 3), np.uint8)
    img[E.up720(m480).astype(bool)] = 255
    A = E.window_affine(560.0, 390.0, 500.0)
    mc = E.warp_mask(m480, A)
    rc = E.warp_rgb(img, A)[..., 0] > 127
    iou = (mc & rc).sum() / (mc | rc).sum()
    assert iou > 0.95, iou


def test_window_params_contain_edits_and_stay_in_frame():
    n = 20
    tr = {"cx": np.full(n, 300.0), "cy": np.full(n, 360.0), "h": np.full(n, 400.0), "h_raw": np.full(n, 400.0)}
    eb = np.tile(np.array([[100.0, 150.0, 520.0, 640.0]]), (n, 1))
    eb[3] = np.nan
    cx, cy, wh, _ = E.window_params("cfit", tr, eb)
    ww = wh * E.ASP
    assert (wh <= E.H720 + 1e-6).all()
    assert (cx - ww / 2 >= -0.5 - 1e-6).all() and (cx + ww / 2 <= E.W720 - 0.5 + 1e-6).all()
    for f in range(n):
        if f == 3:
            continue
        x0, y0, x1, y1 = eb[f]
        assert cx[f] - ww[f] / 2 <= x0 and cx[f] + ww[f] / 2 >= x1 and cy[f] - wh[f] / 2 <= y0 and cy[f] + wh[f] / 2 >= y1
    cx2, cy2, wh2, _ = E.window_params("c22", tr, eb)
    assert np.allclose(wh2, 2.2 * 400) and np.allclose(cx2, 300)


def test_track_actor_smooths_jitter():
    n = 30
    runner = np.zeros((n, 480, 832), bool)
    rng = np.random.default_rng(0)
    for f in range(n):
        x = 300 + f * 4 + int(rng.integers(-6, 7))
        runner[f, 100:400, x:x + 80] = True
    runner[7] = False  # dropped frame: held from the previous box
    tr = E.track_actor(runner)
    raw_jit = np.abs(np.diff(np.diff([(b[0] + b[2]) / 2 for b in tr["bbox"]]))).mean()
    sm_jit = np.abs(np.diff(np.diff(tr["cx"]))).mean()
    assert sm_jit < 0.3 * raw_jit
    assert np.allclose(tr["h"], 300 * 1.5, atol=1e-6)


def test_gsmooth_preserves_constant_and_length():
    x = np.full(17, 5.0)
    assert np.allclose(E.gsmooth(x, 3), 5.0) and len(E.gsmooth(x, 3)) == 17
    assert np.allclose(E.rolling_max([0, 0, 3, 0, 0], 1), [0, 3, 3, 3, 0])


if __name__ == "__main__":
    for k, v in list(globals().items()):
        if k.startswith("test_"):
            v()
            print("ok", k)
