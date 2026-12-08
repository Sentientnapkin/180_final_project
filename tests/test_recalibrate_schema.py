"""Unit tests for scripts/eval_bench/recalibrate_schema.py and the Step 1 credibility helpers (CPU only, no models)."""
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from eval_bench import recalibrate_schema as R  # noqa: E402
from eval_bench import schema  # noqa: E402
from eval_bench.credibility import SHOTS, shot_schedule  # noqa: E402


def fake(lp=0.1, lpf=0.1, mid=0.0, spill=1.0, sb=0, r3=0.01, mag=0.05, peak=0.9, end=None):
    return {"raw_magnitude": mag, "s_hat_peak": peak, "s_hat_end": end,
            "legs": [{"CCI": 0.1, "reversals": 0}], "lpips_t_bbox_legs": [{"peak": lp}],
            "lpips_t_full_legs": [{"peak": lpf}], "timing": {"midpoints": [{"error_frames": mid}], "events": {}},
            "r3_lpips_mean": r3, "r3_flow_epe_rel": 0.1, "endpoint_dino": 0.99, "spill_pct_max": spill,
            "motion": {}, "single_body": {"multi_body_run": sb, "rider_run": 0, "flag": sb >= 3}}


def items():
    return [
        {"id": "g1", "tag": "genuine_morph", "genuine": True, "domain": "static", "r": fake(lp=0.24)},
        {"id": "g2", "tag": "genuine_morph", "genuine": True, "domain": "broadcast", "r": fake(mid=9, spill=12)},
        {"id": "f1", "tag": "cross_dissolve", "genuine": False, "domain": "static", "r": fake(lp=0.29)},
        {"id": "f2", "tag": "rider", "genuine": False, "domain": "static", "r": fake(sb=5)},
        {"id": "f3", "tag": "no_op", "genuine": False, "domain": "static", "r": fake(mag=0.0, peak=0.1)},
    ]


def test_strict_matches_schema():
    for it in items():
        f = schema.metric_flags(it["r"])
        assert R.verdict(it["r"], R.STRICT, it["domain"])["Pass"] == schema.conditions(f, False)["Pass"]


def test_override_thresholds_do_not_mutate_strict():
    before = dict(schema.T)
    schema.metric_flags(fake(), {"lpips_t_bbox": 0.5})
    assert schema.T == before


def test_fast_path_equals_slow_path():
    its = items()
    rng = random.Random(0)
    keys = list(R.GRID)
    for _ in range(300):
        cfg = {k: rng.choice(R.GRID[k]) for k in keys}
        for it in its:
            it.pop("ft", None)
            slow = R.verdict(it["r"], cfg, it["domain"])["Pass"]
            assert R.fast_pass(R.features(it["r"]), cfg, it["domain"]) == slow


def test_selection_zero_far_and_recovers_genuine():
    its = items()
    strict = R.evaluate(its, R.STRICT)
    assert strict["TPR"] == 0.0 and strict["FAR"] == 0.0
    best = R.select(R.sweep(its))
    assert best["FAR"] == 0.0 and best["TPR"] == 1.0
    c = best["cfg"]
    assert 0.24 <= c["lpips_t"] < 0.29  # admits g1, still rejects the cross-dissolve
    assert c["single_body_min"] <= 5     # still catches the rider
    assert c["timing_broadcast"] >= 9 and c["spill_broadcast"] >= 12
    assert c["timing_static"] == R.STRICT["timing_static"]  # tightest: untouched where nothing needs it


def test_domain_and_shot_schedule():
    assert R.domain("uw") == "broadcast" and R.domain("beach49") == "static"
    assert shot_schedule(SHOTS["cal"]) == "h2a:14,52"   # role 28,66 mirrored to output time
    assert shot_schedule(SHOTS["tex"]) == "a2h:18,60"


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
