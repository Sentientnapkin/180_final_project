"""Round-2 beach options: 4-way return intermediate, k1-only erosion, K4_HALFFACE mask/prompt."""
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import build_keyframes_qwen as bkq  # noqa: E402
import latent_anchoring as la  # noqa: E402
import run_vace_anchored as rva  # noqa: E402


class ReturnIntermediateTest(unittest.TestCase):
    def test_split_moves_return_m_share_to_fourth_column(self):
        w = la.three_way_slot_weights(13)
        out = rva.split_return_intermediate(w, 9)
        self.assertEqual(out.shape, (13, 4))
        np.testing.assert_allclose(out.sum(1), 1.0, atol=1e-6)
        np.testing.assert_array_equal(out[:9, 3], 0)
        np.testing.assert_array_equal(out[9:, 1], 0)
        np.testing.assert_allclose(out[9:, 3], w[9:, 1])
        np.testing.assert_allclose(out[:, [0, 2]], w[:, [0, 2]])

    def test_attention_weights_only_split_with_return_prompt(self):
        args = SimpleNamespace(xattn_weights=None, xattn_blend="j3", prompt_m_return=None, m_return_from_slot=9)
        self.assertEqual(rva.attention_weights(args, 13).shape, (13, 3))
        args.prompt_m_return = "short tawny fur receding cleanly into dark short hair"
        self.assertEqual(rva.attention_weights(args, 13).shape, (13, 4))

    def test_four_way_processor_matches_separate_attentions(self):
        from diffusers.models.transformers.transformer_wan import WanAttention, WanAttnProcessor
        torch.manual_seed(5)
        base = WanAttnProcessor()
        attn = WanAttention(dim=32, heads=2, dim_head=16, cross_attention_dim_head=16, processor=base).eval()
        slots, per_slot, text_len = 13, 2, 5
        w = rva.split_return_intermediate(la.three_way_slot_weights(slots), 9)
        proc = la.CrossAttnBlendProcessor(base, w, text_len=text_len)
        q = torch.randn(1, slots * per_slot, 32)
        prompts = [torch.randn(1, text_len, 32) for _ in range(4)]
        with torch.no_grad():
            mixed = proc(attn, q, torch.cat(prompts, 1))
            outs = [base(attn, q, p) for p in prompts]
        tw = torch.tensor(w).repeat_interleave(per_slot, 0)
        expect = sum(tw[None, :, i, None] * outs[i] for i in range(4))
        torch.testing.assert_close(mixed, expect, rtol=1e-5, atol=1e-5)


class HalfFaceK4Test(unittest.TestCase):
    def test_prompt_keeps_sneakers_and_bans_long_hair(self):
        p = bkq.K4_HALFFACE.lower()
        for word in ("sneakers", "short", "ruff", "no long hair", "right", "single body"):
            self.assertIn(word, p)

    def test_top_pad_brings_head_into_mask(self):
        h, w = 200, 300
        r1 = np.zeros((h, w), bool)
        r1[40:180, 120:160] = True  # upright runner, head at rows 40-60
        lion = np.zeros((h, w), bool)
        lion[110:180, 80:220] = True  # low, wide lion footprint
        r2 = np.ones((h, w), bool)
        no_pad = bkq.subject_mask(4, r1, lion, r2, mix=0.3)
        pad = bkq.subject_mask(4, r1, lion, r2, mix=0.3, top_pad=bkq.K4_HALFFACE_TOP_PAD)
        self.assertFalse(no_pad[42, 140])
        self.assertTrue(pad[42, 140])

    def test_composite_restores_r3(self):
        src = np.full((60, 80, 3), 200, np.uint8)
        edit = np.zeros_like(src)
        r2 = np.zeros((60, 80), bool)
        r2[20:40, 30:50] = True
        out = bkq.composite(edit, src, r2)
        self.assertTrue((out[r2] == 0).all())
        self.assertEqual(out[0, 0].tolist(), [200, 200, 200])


if __name__ == "__main__":
    unittest.main()
