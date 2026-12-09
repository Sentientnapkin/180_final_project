"""Tests for the Workstream B pure helpers (scripts/next_gen/ws_b_bundles.py, ws_b_latent_viz.py)."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "next_gen"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import ws_b_bundles as wb  # noqa: E402
import ws_b_latent_viz as wv  # noqa: E402


def test_scale_margins_round_half_up_and_keep_zero():
    m = {"padding": 20, "shadow_px": 8, "key_erode": [7, 7, 0, 0], "k1_erode_px": 12, "runner_px": 15}
    s = wb.scale_margins(m, 1.5)
    assert s == {"padding": 30, "shadow_px": 12, "key_erode": [11, 11, 0, 0], "k1_erode_px": 18, "runner_px": 23}


def test_scale_margins_identity_and_errors():
    m = wb.BASE_MARGINS["uwh"]
    assert wb.scale_margins(m, 1.0) == m
    assert wb.scale_margins({"a": 1}, 0.1) == {"a": 1}  # a non-zero margin never collapses to "no lock"
    for bad in ({"a": -1}, ):
        try:
            wb.scale_margins(bad, 1.5)
            raise AssertionError("expected ValueError")
        except ValueError:
            pass
    try:
        wb.scale_margins({"a": 1}, 0)
        raise AssertionError("expected ValueError")
    except ValueError:
        pass


def test_margins_as_fraction():
    assert wb.margins_as_fraction({"p": 20, "k": [7, 0]}, 400) == {"p": 0.05, "k": [0.0175, 0.0]}


def test_mask_channel_frames_nearest_exact():
    # torch F.interpolate(mode="nearest-exact"): src = floor((dst + 0.5) * in / out)
    assert wv.mask_channel_frames(49)[:5] == [1, 5, 9, 13, 16]
    f81 = wv.mask_channel_frames(81)
    assert len(f81) == 21 and f81[0] == 1 and f81[-1] == 79


def test_slot_frames():
    assert wv.slot_frames(0) == [0]
    assert wv.slot_frames(3) == [9, 10, 11, 12]


def test_cell_frac_and_mixed_fraction():
    m = np.zeros((32, 32), bool)
    m[:16, :16] = True
    m[16:24, 16:32] = True  # half of one 16-px cell row block -> two half tokens
    fr = wv.cell_frac(m, 16)
    assert fr.shape == (2, 2) and fr[0, 0] == 1 and fr[1, 1] == 0.5
    assert abs(wv.mixed_fraction(fr) - 0.5) < 1e-9  # 1 full + 1 half touched


def test_grid_alignment():
    m = np.zeros((32, 32), bool)
    m[8:24, 8:24] = True
    assert wv.grid_alignment(m, 8) == 1.0
    assert wv.grid_alignment(m, 16) == 0.0
    assert np.isnan(wv.grid_alignment(np.zeros((8, 8), bool), 8))


def test_equiv_sigma_monotone_and_fixed_points():
    assert wv.equiv_sigma(1.0, 2.25) == 1.0 and wv.equiv_sigma(0.0, 2.25) == 0.0
    s = wv.equiv_sigma(0.5, 2.25)
    assert abs(s - 0.4) < 1e-9  # 0.5 / (1.5 - 0.5 * 0.5)
    # shift 5 at 720p is a less noisy trajectory than shift 5 at 480p
    assert wv.equiv_sigma(0.9097, 2.25) < 0.9097


if __name__ == "__main__":
    for k, v in list(globals().items()):
        if k.startswith("test_"):
            v()
    print("ok")
