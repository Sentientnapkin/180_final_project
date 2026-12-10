"""CPU-only tests for scripts/eval_bench/frontier (prompt builder, frame-count / resize helpers, Ditto key map)."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from eval_bench.frontier import common as C  # noqa: E402


def _raises(exc, fn, *a):
    try:
        fn(*a)
    except exc:
        return True
    return False


def test_prompts_follow_lucy_guide():
    for task in ("beach", "cal", "tex"):
        p = C.edit_prompt(task)
        assert 20 <= C.word_count(p) <= 30, (task, C.word_count(p))
        assert p.split()[0] in ("Transform", "Replace", "Change", "Add")
        assert task in C.LIMITATIONS
    assert "lion" in C.edit_prompt("beach") and "bear" in C.edit_prompt("cal")
    assert "longhorn" in C.edit_prompt("tex") and "back" in C.edit_prompt("tex")  # a2h direction
    assert "return" in C.LIMITATIONS["beach"]


def test_model_frames_is_wan_valid():
    assert C.model_frames(49) == 49 and C.model_frames(81) == 81
    assert C.model_frames(50) == 49 and C.model_frames(84) == 81
    for n in range(1, 100):
        m = C.model_frames(n)
        assert m <= n and (m - 1) % 4 == 0 and n - m < 4
    assert _raises(ValueError, C.model_frames, 0)


def test_fit_and_resize():
    f = np.arange(5 * 4 * 6 * 3, dtype=np.uint8).reshape(5, 4, 6, 3)
    assert C.fit_frames(f, 3).shape[0] == 3
    g = C.fit_frames(f, 7)
    assert g.shape[0] == 7 and (g[-1] == f[-1]).all() and (g[5] == f[-1]).all()
    big = np.zeros((2, 704, 1280, 3), np.uint8)
    assert C.resize_frames(big, (832, 480)).shape == (2, 480, 832, 3)
    same = np.zeros((2, 480, 832, 3), np.uint8)
    assert C.resize_frames(same) is same
    assert C.to_uint8(np.array([-0.2, 0.5, 1.3])).tolist() == [0, 128, 255]


def test_ditto_key_map():
    assert C.ditto_key_map("vace_blocks.3.self_attn.q.lora_A.default.weight") == ("vace_blocks.3.attn1.to_q", "A")
    assert C.ditto_key_map("vace_blocks.7.cross_attn.o.lora_B.default.weight") == ("vace_blocks.7.attn2.to_out.0", "B")
    assert C.ditto_key_map("vace_blocks.0.ffn.0.lora_A.default.weight") == ("vace_blocks.0.ffn.net.0.proj", "A")
    assert C.ditto_key_map("vace_blocks.0.ffn.2.lora_B.default.weight")[0] == "vace_blocks.0.ffn.net.2"
    assert _raises(KeyError, C.ditto_key_map, "blocks.0.self_attn.q.lora_A.default.weight")
    keys = [f"vace_blocks.{b}.{m}.lora_{ab}.default.weight" for b in range(8)
            for m in ("self_attn.q", "self_attn.k", "self_attn.v", "self_attn.o", "cross_attn.q", "cross_attn.k",
                      "cross_attn.v", "cross_attn.o", "ffn.0", "ffn.2") for ab in "AB"]
    assert len(keys) == 160 and len(C.ditto_pairs(keys)) == 80
    assert _raises(ValueError, C.ditto_pairs, keys[:-1])


def test_run_dir_layout():
    d = C.run_dir("cal", "T1_lucy11", 2)
    assert d.parts[-2:] == ("cal", "T1_lucy11_s2") and d.parts[-3] == "frontier_baselines"


if __name__ == "__main__":
    for k, v in list(globals().items()):
        if k.startswith("test_"):
            v()
            print("ok", k)
