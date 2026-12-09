"""CPU-only tests for scripts/eval_bench/baselines (matched conditioning specs, selection rule, J3 4th condition)."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from eval_bench.baselines import tasks as T  # noqa: E402
from eval_bench.baselines.fair import CONDS, best_of  # noqa: E402


def test_task_specs_are_matched():
    for name, t in T.TASKS.items():
        n = t["n"]
        assert all(0 <= f < n for f in t["human_lock"])
        assert all(0 <= f < n for f in t["keys"])
        assert not set(t["keys"]) & set(t["human_lock"]), name  # keys never overwrite the source locks
        pos = [f for f, _ in t["flf_anchors"]]
        assert pos[0] == 0 and pos[-1] == n - 1 and pos == sorted(pos) and len(pos) == 6
        # every keyed FLF2V anchor is one of the B3 keyframes, at the same frame
        for f, p in t["flf_anchors"]:
            if p is not None:
                assert t["keys"].get(f) == p, (name, f)
        g = T.flf_segment_guidance(t)
        assert g is None or len(g) == 5
    assert T.SEEDS == (0, 1, 2, 3)


def test_best_of_rule():
    def row(seed, n_ok, lp):
        return {"seed": seed, "comp": {"n_ok": n_ok, "lpips_t_bbox": lp, "conds": {k: True for k in CONDS}}}
    rs = [row(0, 4, 0.1), row(1, 5, 0.3), row(2, 5, 0.2), row(3, 3, 0.05)]
    assert best_of(rs)["seed"] == 2


def test_split_return_intermediate_has_four_columns():
    import run_vace_anchored as rva
    w = np.array([[1, 0, 0]] * 5 + [[0.2, 0.5, 0.3]] * 8, np.float32)
    out = rva.split_return_intermediate(w, 9)
    assert out.shape == (13, 4)
    assert np.allclose(out.sum(1), w.sum(1)) and (out[:9, 3] == 0).all() and (out[9:, 1] == 0).all()
