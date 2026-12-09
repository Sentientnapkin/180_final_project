"""WS-D: the single schedule -> conditioning function (scripts/next_gen/ws_d.py schedule_conditioning)."""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1] / "scripts"
for p in (ROOT, ROOT / "next_gen", ROOT / "football", ROOT / "speed"):
    sys.path.insert(0, str(p))

import ws_d  # noqa: E402
from eval_bench.timing import parse_schedule, requested_events  # noqa: E402


def test_centered_is_identity_and_reproduces_frozen_tables():
    for task, td in ws_d.TASKS_D.items():
        c = ws_d.canonical(task)
        cond = ws_d.schedule_conditioning(task, td["schedules"]["centered"])
        assert cond["identity"]
        assert np.allclose(cond["phi"], np.arange(c["n"]))
        assert np.allclose(cond["progress"], c["progress"])
        assert cond["groups"] == c["groups"]
        assert np.allclose(cond["j3"], c["j3"])
        assert np.allclose(cond["endpoint"], c["endpoint"])
    assert ws_d.schedule_conditioning("beach", "sched_sym_242")["key_frames"] == "0-4,13,21,28,37,44-48"
    assert ws_d.schedule_conditioning("beach", "sched_sym_242")["m_return_slot"] == 9
    assert ws_d.schedule_conditioning("beach", "sched_sym_242")["endpoint_str"] == "1,1,0,0,0,0,0,0,0,0,0,0,1"
    assert ws_d.schedule_conditioning("cal", "h2a:14,52")["key_frames"] == "0-4,16,28,44,68,80"


def test_warp_maps_landmarks():
    phi, inv = ws_d.time_warp("sched_late_fast", "sched_sym_242", 49)  # rt:17,24,33,40 -> rt:5,20,29,44
    assert np.allclose(phi[[0, 17, 24, 33, 40, 48]], [0, 5, 20, 29, 44, 48])
    assert np.all(np.diff(phi) > 0)
    assert np.allclose(inv(phi), np.arange(49))


def test_schedules_shift_every_component_in_order():
    for task, td in ws_d.TASKS_D.items():
        conds = {s: ws_d.schedule_conditioning(task, spec) for s, spec in td["schedules"].items()}
        for s, cond in conds.items():
            assert np.allclose(cond["j3"].sum(1), 1, atol=1e-5)
            assert np.all((cond["endpoint"] >= 0) & (cond["endpoint"] <= 1))
            assert np.all((cond["progress"] >= 0) & (cond["progress"] <= 1))
            flat = [f for g in cond["groups"] for f in g]
            assert flat == sorted(set(flat)) and flat[0] == 0 and flat[-1] == cond["n"] - 1
            # envelope progress leaves 0 at the requested onset (not before) and reaches 1 by the arrival
            g, legs = parse_schedule(cond["spec"], cond["n"])
            ev = requested_events(g, legs)
            p = cond["progress"]
            assert p[: ev["onset"] - 1].max() < 0.02  # canonical clock: human_exit = onset - 1
            assert p[ev["arrival"] + 1] > 0.98
        # half-progress frame of the envelope and the animal-weight centroid move with the requested onset
        half = [int(np.argmax(conds[s]["progress"] >= 0.5)) for s in ws_d.ORDER]
        w_a = [conds[s]["j3"][:, 2] for s in ws_d.ORDER]
        first_a = [int(np.argmax(w > 0.5)) for w in w_a]
        assert half[0] < half[1] < half[2], (task, half)
        assert first_a[0] <= first_a[1] <= first_a[2] and first_a[0] < first_a[2], (task, first_a)
        k = [conds[s]["groups"][1][0] for s in ws_d.ORDER]
        assert k[0] < k[1] < k[2], (task, k)


def test_warp_slots_identity_and_constant():
    phi = np.arange(49, dtype=float)
    W = np.random.default_rng(0).random((13, 3))
    assert np.allclose(ws_d.warp_slots(W, phi), W)
    phi2, _ = ws_d.time_warp("sched_early_long", "sched_sym_242", 49)
    assert np.allclose(ws_d.warp_slots(np.ones((13, 3)), phi2), 1)


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
