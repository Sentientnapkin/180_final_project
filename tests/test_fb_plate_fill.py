"""Unit tests for scripts/football/fb_plate_fill.py (anti-rider collapse + player_to_animal upright-player clamp)."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "football"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import fb_plate_fill as pf  # noqa: E402

N, H, W = 20, 64, 96


def _bundle():
    video = np.full((N, H, W, 3), 128, np.uint8)
    mask = np.zeros((N, H, W), np.uint8)
    mask[:, 8:60, 20:80] = 255                      # generated envelope
    source = np.zeros((N, H, W, 3), np.uint8)
    source[..., 1] = 200                             # "real" green
    runner = np.zeros((N, H, W), bool)
    runner[:, 10:58, 45:55] = True                   # upright player (narrow, tall)
    return video, mask, source, runner


def test_clamp_keeps_source_outside_runner_in_player_phase():
    video, mask, source, runner = _bundle()
    st = pf.fill_human(video, mask, source, runner, h0=10, h1=14, margin=4, ramp=20)
    f = 16                                           # tight phase (>= h1)
    assert mask[f, 30, 25] == 0 and video[f, 30, 25, 1] == 200   # beside the player: locked to source
    assert mask[f, 30, 50] == 255                    # the player itself stays generated
    assert st[f] > 0


def test_clamp_ramps_wider_and_leaves_animal_phase_untouched():
    video, mask, source, runner = _bundle()
    pf.fill_human(video, mask, source, runner, h0=10, h1=14, margin=4, ramp=20)
    assert (mask[5] == 255).sum() == 52 * 60        # before h0: untouched
    assert (mask[10] == 255).sum() > (mask[16] == 255).sum()     # wider allowance at h0 than in the tight phase


def test_collapse_backfills_plate_above_footprint():
    video, mask, _, _ = _bundle()
    plate = np.zeros((N, H, W, 3), np.uint8)
    plate[..., 2] = 77
    foot = np.zeros((N, H, W), np.float32)
    foot[:, 40:60, 25:75] = 1                        # low, wide animal footprint
    pf.fill(video, mask, plate, foot, t0=8, t1=16, margin=2)
    assert mask[2, 12, 50] == 0 and video[2, 12, 50, 2] == 77    # animal phase: no human envelope above the animal
    assert mask[2, 50, 50] == 255                    # the animal footprint stays generated
    open_mid = (mask[12, :38] == 255).sum()
    assert (mask[2, :38] == 255).sum() <= open_mid <= (mask[18, :38] == 255).sum()   # smooth opening/collapse
