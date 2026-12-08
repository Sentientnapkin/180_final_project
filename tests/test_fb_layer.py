"""Unit tests for scripts/football/fb_layer.py (two-subject layered composite)."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "football"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import fb_layer as fl  # noqa: E402

N, H, W = 6, 60, 100
BG = (40, 160, 40)


def _scene():
    src = np.zeros((N, H, W, 3), np.uint8)
    src[:] = BG
    src[:, 10:40, 20:30] = (250, 250, 250)   # real subject A (white)
    src[:, 10:40, 60:70] = (200, 20, 40)     # real subject B (crimson)
    plate = np.zeros_like(src)
    plate[:] = BG
    return src, plate


def _layer(src, box, colour, corridor_box):
    fin = src.copy()
    y0, y1, x0, x1 = corridor_box
    fin[:, y0:y1, x0:x1] = BG                # the layer removes its real subject inside its corridor
    by0, by1, bx0, bx1 = box
    fin[:, by0:by1, bx0:bx1] = colour        # ... and draws its animal
    cor = np.zeros((N, H, W), bool)
    cor[:, y0:y1, x0:x1] = True
    return fin, cor


def test_each_layer_only_inside_its_support_and_source_elsewhere():
    src, plate = _scene()
    fa, ca = _layer(src, (15, 40, 15, 40), (255, 140, 0), (5, 45, 10, 45))
    fb, cb = _layer(src, (12, 42, 55, 85), (120, 120, 120), (5, 50, 50, 90))
    out, rep = fl.composite(src, [fa, fb], [plate, plate], [ca, cb])
    assert (out[0, 25, 30] == (255, 140, 0)).all()      # tiger A
    assert (out[0, 25, 75] == (120, 120, 120)).all()    # elephant B
    assert (out[0, 55, 5] == src[0, 55, 5]).all()       # untouched source outside both
    assert not (np.abs(out[0].astype(int) - (250, 250, 250)).sum(-1) < 10).any()  # real A gone
    assert not (np.abs(out[0].astype(int) - (200, 20, 40)).sum(-1) < 10).any()    # real B gone


def test_overlap_front_is_larger_foot_y():
    src, plate = _scene()
    fa, ca = _layer(src, (10, 45, 20, 60), (255, 140, 0), (5, 50, 10, 70))   # A feet at y=44 (front)
    fb, cb = _layer(src, (10, 35, 40, 80), (120, 120, 120), (5, 50, 35, 90))  # B feet at y=34
    out, rep = fl.composite(src, [fa, fb], [plate, plate], [ca, cb])
    assert (out[0, 20, 50] == (255, 140, 0)).all()       # overlap -> A in front
    assert (out[0, 20, 75] == (120, 120, 120)).all()     # B where only B's subject is
    assert rep["front_layer"][0] == 0
    fb2, _ = _layer(src, (10, 49, 40, 80), (120, 120, 120), (5, 50, 35, 90))  # now B lower -> B in front
    out2, rep2 = fl.composite(src, [fa, fb2], [plate, plate], [ca, cb])
    assert (out2[0, 20, 50] == (120, 120, 120)).all()
    assert rep2["front_layer"][0] == 1


def test_overlap_background_of_front_layer_does_not_hide_rear_subject():
    src, plate = _scene()
    fa, ca = _layer(src, (30, 48, 10, 30), (255, 140, 0), (5, 50, 10, 70))   # A front, small, left
    fb, cb = _layer(src, (10, 30, 45, 80), (120, 120, 120), (5, 50, 35, 90))
    out, _ = fl.composite(src, [fa, fb], [plate, plate], [ca, cb])
    assert (out[0, 20, 55] == (120, 120, 120)).all()     # A's plain background inside the overlap -> B's subject


def test_feather_is_narrow_and_catch_frames_exact():
    src, plate = _scene()
    fa, ca = _layer(src, (15, 40, 15, 40), (255, 140, 0), (5, 45, 10, 45))
    fb, cb = _layer(src, (12, 42, 55, 85), (120, 120, 120), (5, 50, 50, 90))
    fa[4:] = fb[4:] = 0                                  # garbage in the catch frames must not leak
    out, rep = fl.composite(src, [fa, fb], [plate, plate], [ca, cb], catch={4, 5})
    assert np.array_equal(out[4:], src[4:]) and rep["catch_exact"]
    row = out[0, 25, :, 0].astype(int)                   # A edge at x=40: ramp from orange to green
    ramp = np.where((row > BG[0] + 5) & (row < 250))[0]
    ramp = ramp[(ramp > 35) & (ramp < 46)]
    assert 1 <= len(ramp) <= 5                           # ~2-3 px feather


def test_foot_y_smoothing_and_fallback():
    fg = np.zeros((5, 20, 20), bool)
    fg[0, 5:10] = fg[1, 5:10] = fg[3, 5:10] = fg[4, 5:10] = True
    fg[2, 5:19] = True                                   # one-frame spike is median-filtered away
    y = fl.foot_y(fg, [7] * 5)
    assert np.allclose(y, 9, atol=0.2)
    y2 = fl.foot_y(np.zeros((3, 20, 20), bool), [3, 4, 5], k=1)
    assert np.allclose(y2, [3, 4, 5])


def test_run_paths():
    shot, b = fl.run_paths(Path("/r/lsu2_A/runs/lx2v4_a1_s7"))
    assert shot == "lsu2_A" and b == Path("/r/lsu2_A/bundles/a1")
