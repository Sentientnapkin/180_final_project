"""Pure helpers of the per-frame Qwen-Image-Edit Track 1 baseline (prompt ramp along the requested schedule)."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from eval_bench.frontier import qwen_perframe as q  # noqa: E402
from eval_bench.timing import parse_schedule  # noqa: E402


def test_level_of_monotone_and_bounds():
    gs = np.linspace(0, 1, 201)
    lv = [q.level_of(g) for g in gs]
    assert lv[0] == 0 and lv[-1] == 4
    assert all(b >= a for a, b in zip(lv, lv[1:]))
    assert set(lv) == {0, 1, 2, 3, 4}


def test_prompts_distinct_and_name_animal():
    for task in ("beach", "cal", "tex"):
        ps = [q.level_prompt(task, lv) for lv in range(5)]
        assert len(set(ps)) == 5
        assert q.SUBJECTS[task]["animal"] in ps[2]
        assert "Keep" in ps[0]
        try:
            q.level_prompt(task, 5)
        except ValueError:
            pass
        else:
            raise AssertionError("level 5 must raise")


def test_beach_round_trip_ramp():
    g, _ = parse_schedule("sched_sym_242", 49)
    _, lv = q.ramp_prompts("beach", g)
    assert len(lv) == 49 and lv[0] == 0 and lv[-1] == 0 and max(lv) == 4
    peak = lv.index(4)
    assert all(b >= a for a, b in zip(lv[:peak], lv[1:peak + 1]))  # outbound rises
    last = len(lv) - 1 - lv[::-1].index(4)
    assert all(b <= a for a, b in zip(lv[last:], lv[last + 1:]))  # return falls back to the runner


def test_one_way_directions():
    g, _ = parse_schedule("h2a:14,52", 81)
    _, lv = q.ramp_prompts("cal", g)
    assert lv[0] == 0 and lv[-1] == 4 and all(b >= a for a, b in zip(lv, lv[1:]))
    g, _ = parse_schedule("a2h:18,60", 81)
    _, lv = q.ramp_prompts("tex", g)
    assert lv[0] == 4 and lv[-1] == 0 and all(b <= a for a, b in zip(lv, lv[1:]))


if __name__ == "__main__":
    for k, v in list(globals().items()):
        if k.startswith("test_"):
            v()
            print("ok", k)
