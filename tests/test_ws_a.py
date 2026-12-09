"""Pure helpers of scripts/next_gen/ws_a.py (no GPU)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "next_gen"))
import ws_a  # noqa: E402


def test_schedule_none_is_passthrough():
    assert ws_a.schedule_scale(None, 3, 0.4, 40) is None


def test_sigma_step_schedule():
    sp = ws_a.SCHEDULES["s_step"]
    assert ws_a.schedule_scale(sp, 0, 1.0, 40) == 1.0
    assert ws_a.schedule_scale(sp, 30, 0.5, 40) == 1.0
    assert ws_a.schedule_scale(sp, 35, 0.49, 40) == 0.5


def test_soft_ramp_is_linear_and_clamped():
    sp = ws_a.SCHEDULES["s_soft"]  # 0.9 above tau 0.6, 0.45 below tau 0.4
    assert abs(ws_a.schedule_scale(sp, 0, 0.9, 40) - 0.9) < 1e-9
    assert abs(ws_a.schedule_scale(sp, 0, 0.1, 40) - 0.45) < 1e-9
    assert abs(ws_a.schedule_scale(sp, 0, 0.5, 40) - 0.675) < 1e-9


def test_frac_schedule_hits_both_halves_of_4_steps():
    sp = ws_a.SCHEDULES["f_step"]
    assert [ws_a.schedule_scale(sp, i, 0.9, 4) for i in range(4)] == [1.0, 1.0, 0.5, 0.5]


def test_capture_steps():
    assert ws_a.capture_steps(40) == [9, 19, 29, 39]
    assert ws_a.capture_steps(4) == [0, 1, 2, 3]
    assert ws_a.capture_steps(40, every=5) == [4, 9, 14, 19, 24, 29, 34, 39]
    assert ws_a.capture_steps(4, every=1) == [0, 1, 2, 3]


def test_job_and_run_name_roundtrip():
    j = ws_a.parse_jobs("beach:full40:2.5:s_step:23")[0]
    assert ws_a.run_name(j) == "full40_cfg2.5_s_step_s23"
    assert ws_a.parse_run_name(ws_a.run_name(j)) == dict(method="full40", cfg=2.5, sched="s_step", seed=23)
    j = ws_a.parse_jobs("cal:lx2v4:1.0:none:0")[0]
    assert ws_a.parse_run_name(ws_a.run_name(j)) == dict(method="lx2v4", cfg=1.0, sched="none", seed=0)


def test_hand_rates():
    hc = {"beach": {"s0": {"1": "G", "5": "D", "lx2v4": "C"}, "s1": {"1": "G+D", "5": "D+L", "lx2v4": "D (mild)"}}}
    assert ws_a.hand_rates(hc, "beach", "5") == dict(n=2, D=1.0, G=0.0, F=1.0)
    assert ws_a.hand_rates(hc, "beach", "1") == dict(n=2, D=0.5, G=1.0, F=1.0)
    assert ws_a.hand_rates(hc, "beach", "lx2v4")["D"] == 0.5
    assert ws_a.hand_rates(hc, "cal", "5") is None


if __name__ == "__main__":
    for k, f in list(globals().items()):
        if k.startswith("test_"):
            f()
    print("ok")
