"""CPU-only tests for scripts/eval_bench (no model weights loaded)."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from eval_bench import budget, metrics as M, regions as R, schema, single_body, timing, vlm_eval  # noqa: E402


def synth_task(n=17, h=120, w=208, x0=60, speed=3):
    """Gray scene, darker 'shadow' to the right of the feet, a bright upright subject walking right."""
    src = np.full((n, h, w, 3), 120, np.uint8)
    plate = src.copy()
    person = np.zeros((n, h, w), bool)
    for t in range(n):
        x = x0 + speed * t
        person[t, 40:100, x:x + 14] = True
        src[t, 98:102, x + 14:x + 40] = 70  # cast shadow
        src[t][person[t]] = 230
    return src, person, plate


# ------------------------------------------------------------------ regions
def test_regions_data_driven_and_disjoint():
    src, person, plate = synth_task()
    reg, meta = R.build_regions(src, person, plate)
    assert reg["r1"].shape == person.shape  # not tied to 832x480 / 49 frames
    assert not (reg["r1"] & reg["r2"]).any()
    assert ((reg["r1"] | reg["r2"]) ^ reg["r3"]).all()
    assert (reg["r1"] | ~person).all(), "R1 must contain the source subject"
    assert meta["shadow_dir"][0] > 0.5, "shadow measured to the right of the feet"
    assert reg["shadow"].any()
    sw = R.sweep(reg)
    assert sw[10].sum() < sw[0].sum() < sw[-10].sum()


def test_regions_need_subject():
    src, person, plate = synth_task()
    with pytest.raises(ValueError):
        R.build_regions(src, np.zeros_like(person), plate)


def test_regions_interpolate_missing_frames():
    src, person, plate = synth_task()
    person[5] = False
    reg, _ = R.build_regions(src, person, plate)
    assert reg["r1"][5].any()


# ------------------------------------------------------------------ semantic
def test_calibrate_fixed_anchors_no_minmax():
    s = np.array([0.0, 0.05, 0.1])
    assert np.allclose(M.calibrate(s, 0.0, 0.1), [0, 0.5, 1])
    # no per-clip min-max: a weak clip stays weak
    assert M.calibrate(np.array([0.0, 0.01]), 0.0, 0.1).max() == pytest.approx(0.1)


def test_cci_cut_vs_ramp_and_reversals():
    n = 49
    g, legs = timing.parse_schedule("sched_sym_242", n)
    cut = (np.arange(n) >= 13) & (np.arange(n) < 37)
    cut = cut.astype(float)
    r_cut = M.cci_legs(cut, cut * 0.1, legs, 0.0)
    r_ramp = M.cci_legs(g, g * 0.1, legs, 0.0)
    assert r_cut[0]["CCI"] == pytest.approx(1.0)
    assert r_ramp[0]["CCI"] < 0.15
    assert r_ramp[0]["raw_magnitude"] == pytest.approx(0.1)
    assert r_ramp[0]["transition_frames"] > 8 and r_cut[0]["transition_frames"] == 0
    wob = g.copy()
    wob[8:18:2] += 0.3
    assert M.cci_legs(wob, wob, legs, 0.0)[0]["reversals"] >= 4


def test_cci_flat_is_none():
    g, legs = timing.parse_schedule("sched_sym_242", 49)
    assert M.cci_legs(np.zeros(49), np.zeros(49), legs, 0.0)[0]["CCI"] is None


# ------------------------------------------------------------------ motion
def test_accel_all_nan_is_none_not_minus_one():
    res = M.accel_stats(np.full((10, 2), np.nan))
    assert res["accel_peak_px"] is None and res["accel_spike_ratio"] is None


def test_accel_ignores_nan_and_finds_jump():
    c = np.stack([np.arange(20.0), np.zeros(20)], 1)
    c[3] = np.nan
    c[12:, 0] += 30
    res = M.accel_stats(c)
    assert res["accel_peak_px"] == pytest.approx(30) and res["accel_peak_frame"] in (11, 12)


def test_motion_consistency():
    c = np.stack([np.arange(20.0) * 3, np.full(20, 50.0)], 1)
    ok = M.motion_consistency(c + 2, c, 60)
    assert ok["dir_cos_median"] == pytest.approx(1) and ok["speed_ratio_median"] == pytest.approx(1)
    frozen = M.motion_consistency(np.repeat(c[:1], 20, 0) + 1e-3 * np.arange(20)[:, None], c, 60)
    assert frozen["speed_ratio_median"] < 0.1


def test_foreground_and_articulation():
    src, person, plate = synth_task()
    reg, _ = R.build_regions(src, person, plate)
    fg = M.foreground_masks(src, plate, reg["r1"] | reg["r2"])
    assert (fg & person).sum() > 0.8 * person.sum()
    c, bottom = M.mask_track(fg)
    assert np.isfinite(c).all() and np.all(np.diff(c[:, 0]) > 0)
    assert M.articulation(src, fg, c) < 5  # rigid translating block: no internal motion


# ------------------------------------------------------------------ fidelity
def test_fidelity_helpers():
    src, person, plate = synth_task()
    reg, _ = R.build_regions(src, person, plate)
    out = src.copy()
    assert M.masked_mse(out, src, reg["r3"]) == 0
    out[:, :10] = 0  # repaint a background strip
    assert M.masked_mse(out, src, reg["r3"]) > 0
    comp = M.composite(out, src, reg["r3"])
    assert M.masked_mse(comp, src, reg["r3"]) == 0
    sp = M.spill_pct(out, src, reg["r1"] | reg["r2"])
    assert sp["spill_pct_max"] > 90
    st = M.r3_flow_stability(src, src, reg["r3"])
    assert st["r3_flow_epe_mean"] == pytest.approx(0, abs=1e-6)


def test_peak_in_legs():
    g, legs = timing.parse_schedule("sched_sym_242", 49)
    series = np.zeros(48)
    series[30] = 0.5
    p = M.peak_in_legs(series, legs, 49)
    assert p[1]["peak"] == 0.5 and p[1]["frame"] == 31 and p[0]["peak"] == 0


# ------------------------------------------------------------------ timing
def test_timing_shift_detected():
    g, legs = timing.parse_schedule("sched_sym_242", 49)
    late = np.concatenate([np.zeros(8), g[:-8]])
    err = timing.timing_errors(late, g, legs)
    assert err["events"]["onset"]["error_frames"] >= 6
    assert timing.timing_errors(g, g, legs)["E_schedule"] == 0


def test_timing_one_way_and_81_frames():
    g, legs = timing.parse_schedule("a2h:30,62", 81)
    assert g[0] == 1 and g[-1] == 0 and len(legs) == 1 and legs[0]["dir"] == -1
    tab = timing.schedule_table("a2h:30,62", 81)
    assert tab["vae_slots"] == 21


# ------------------------------------------------------------------ single body
def test_single_body_components():
    m = np.zeros((100, 200), bool)
    m[20:80, 20:60] = True
    m[20:80, 120:160] = True
    assert single_body.separated(single_body.components(m), 4)
    one = np.zeros((1, 100, 200), bool)
    one[0, 20:80, 20:60] = True
    two = np.repeat(m[None], 4, 0)
    fr = np.zeros((4, 100, 200, 3), np.uint8)
    assert single_body.detect(fr, two, 60)["flag_multi_body"]
    assert not single_body.detect(fr[:1], one, 60)["flag"]


def test_single_body_rider_via_clip_fn():
    fg = np.zeros((4, 100, 100), bool)
    fg[:, 10:90, 30:70] = True
    fr = np.zeros((4, 100, 100, 3), np.uint8)
    fr[:, :37] = 255  # top third bright = "human"
    fn = lambda crops: np.array([0.0 if c.mean() > 128 else 1.0 for c in crops])  # noqa: E731
    res = single_body.detect(fr, fg, 80, clip_fn=fn, calib=lambda s: s)
    assert res["flag_rider"] and res["rider_run"] == 4


# ------------------------------------------------------------------ vlm buckets
@pytest.mark.parametrize("first,second,want", [("A", "B", "consistent_A"), ("B", "A", "consistent_B"),
                                               ("A", "A", "inconsistent"), ("tie", "tie", "tie"),
                                               ("A", "tie", "inconsistent")])
def test_vlm_bucket(first, second, want):
    assert vlm_eval.bucket(first, second) == want


def test_vlm_counts_keep_inconsistent():
    c = vlm_eval.bucket_counts(["inconsistent", "tie", "consistent_A"])
    assert c["inconsistent"] == 1 and sum(c.values()) == 3


# ------------------------------------------------------------------ schema
def _good_result():
    return {"raw_magnitude": 0.05, "s_hat_peak": 0.9, "s_hat_end": 0.1,
            "legs": [{"CCI": 0.2, "reversals": 0}], "lpips_t_bbox_legs": [{"peak": 0.1}],
            "lpips_t_full_legs": [{"peak": 0.05}],
            "timing": {"events": {"onset": {"error_frames": 1}, "hold": {"error_frames": 5}}},
            "r3_lpips_mean": 0.02, "r3_flow_epe_mean": 0.2, "endpoint_dino": 0.95, "spill_pct_max": 0.5,
            "motion": {"speed_ratio_median": 1.0, "path_err_rel": 0.1}, "articulation_ratio": 0.9,
            "single_body": {"flag": False}}


def test_schema_pass_and_each_condition():
    r = _good_result()
    assert schema.conditions(schema.metric_flags(r))["Pass"]
    bad = dict(r, raw_magnitude=0.0)
    assert not schema.conditions(schema.metric_flags(bad))["Complete"]
    bad = dict(r, legs=[{"CCI": 0.9, "reversals": 0}])
    assert not schema.conditions(schema.metric_flags(bad))["Gradual"]
    bad = dict(r, timing={"events": {"onset": {"error_frames": None}}})
    assert not schema.conditions(schema.metric_flags(bad))["OnTime"]
    bad = dict(r, r3_lpips_mean=0.3)
    assert not schema.conditions(schema.metric_flags(bad))["Preserved"]
    bad = dict(r, s_hat_end=0.9)
    assert not schema.conditions(schema.metric_flags(bad))["Return"]
    assert schema.conditions(schema.metric_flags(bad), return_requested=False)["Return"]
    rates = schema.failure_rates([schema.conditions(schema.metric_flags(x)) for x in (r, bad)])
    assert rates["Pass"] == 0.5


# ------------------------------------------------------------------ budget
def test_budget():
    assert budget.cold_start({"diffusion": 10, "sam2": 2})["total_s"] == 12
    assert budget.amortized({"diffusion": 10, "sam2": 4}, n_clips=4) == 11
    runs = [{"method": "a", "seconds": 10, "passed": True}, {"method": "a", "seconds": 10, "passed": False}]
    s = budget.summary(runs, budget_s=15, n=2)["a"]
    assert s["equal_time_n"] == 1 and s["equal_N_pass_rate"] == 0.5


# ------------------------------------------------------------------ human agreement
def test_agreement_stats():
    from eval_bench import analyze_human_ratings as H
    assert H.krippendorff_alpha([[1, 1], [2, 2], [3, 3]], "nominal") == 1
    assert H.krippendorff_alpha([[1, 1], [2, 2], [5, 5]], "ordinal") == 1
    assert H.krippendorff_alpha([[1, 2], [2, 1]], "nominal") < 0
    assert H.fleiss_kappa([[3, 0], [0, 3], [3, 0]]) == 1
    assert H.cohen_kappa([1, 0, 1, 0], [1, 0, 1, 0]) == 1
    assert H.spearman([1, 2, 3, 4], [10, 20, 30, 40]) == 1
    b = H.human_buckets([{"pair": "a|b", "winner": "a"}, {"pair": "a|b", "winner": "a"},
                         {"pair": "c|d", "winner": "c"}, {"pair": "c|d", "winner": "d"}])
    assert b == {"a|b": "consistent_A", "c|d": "inconsistent"}


def test_midpoint_errors_and_flow_rel():
    g, legs = timing.parse_schedule("sched_sym_242", 49)
    assert [abs(m["error_frames"]) <= 1 for m in timing.midpoint_errors(g, legs)] == [True, True]
    late = np.concatenate([np.zeros(8), g[:-8]])
    assert timing.midpoint_errors(late, legs)[0]["error_frames"] >= 7
    assert timing.midpoint_errors(np.zeros(49), legs)[0]["observed"] is None
    assert M.flow_rel(2.0, 4.0) == 0.5 and M.flow_rel(0.5, 0.1) == 0.5 and M.flow_rel(None, 1) is None
    src, person, plate = synth_task()
    reg, _ = R.build_regions(src, person, plate)
    assert M.source_flow_mag(src, reg["r3"]) < 0.5


def test_midpoint_requires_real_crossing():
    g, legs = timing.parse_schedule("sched_sym_242", 49)
    # return leg: trajectory is still below 0.5 early in the search window (outbound not done) -> must not count
    late_out = np.concatenate([np.zeros(14), g[:-14]])
    m = timing.midpoint_errors(late_out, legs)
    assert m[1]["observed"] is None or m[1]["observed"] > 29
