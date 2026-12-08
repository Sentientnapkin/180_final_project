import json
import sys
import tempfile
import unittest
from argparse import Namespace
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import true_morph_gate as tmg


def numeric_entry(curve, **extra):
    entry = {"peak_adj_lpips": 0.12, "peak_adj_lpips_frame": 20, "peak_transition_lpips": 0.12,
             "preserved_r3_mse": 6e-5, "endpoint_dino_min": 0.95, "fg_spill_pct": 0.0,
             "clip_margin_curve": list(curve), "lpips_jump_curve": [0.05] * (len(curve) - 1)}
    entry.update(extra)
    return entry


class AnimalWindowTest(unittest.TestCase):
    def test_default_windows_follow_stock_j3(self):
        self.assertEqual(tmg.default_animal_window(49), [17, 28])   # slots 5-7
        self.assertEqual(tmg.default_animal_window(81), [33, 44])   # slots 9-11

    def test_window_from_custom_weights(self):
        w_a = [0, 0, 0, 0.15, 0.4, 1, 1, 1, 1, 0.6, 0.35, 0.05, 0]
        self.assertEqual(tmg.animal_window_from_weights(w_a), [17, 36])  # slots 5-9


class NoOpGateTest(unittest.TestCase):
    """Batch 1 GPU 0 failure mode: every number passes because nothing morphs. The gate must still fail."""

    def run_gate(self, numeric, visual):
        with tempfile.TemporaryDirectory() as d:
            (Path(d) / "numeric.json").write_text(json.dumps(numeric))
            (Path(d) / "visual.json").write_text(json.dumps(visual))
            tmg.gate(Namespace(review=d, visual=str(Path(d) / "visual.json"), md=str(Path(d) / "t.md")))
            return json.loads((Path(d) / "gate.json").read_text()), (Path(d) / "t.md").read_text()

    def test_noop_human_clip_hard_fails(self):
        human_only = np.full(49, -0.05)                       # CLIP prefers "human" on every frame
        morph = np.full(49, -0.05)
        morph[14:35] = 0.06                                   # lion across the animal window
        optimistic = {"single_body": True, "progressive_frames": 12, "verdict": "x"}
        result, md = self.run_gate({"noop": numeric_entry(human_only), "morph": numeric_entry(morph)},
                                   {"noop": optimistic, "morph": optimistic})
        self.assertFalse(result["noop"]["pass"])
        self.assertFalse(result["noop"]["checks"]["animal_clip_margin_gt_0"])
        self.assertLess(result["noop"]["animal_clip_margin"], 0)
        self.assertEqual(result["noop"]["animal_window"], [17, 28])
        self.assertTrue(result["morph"]["pass"])
        self.assertIn("animal CLIP margin", md)

    def test_window_stored_by_review_is_used(self):
        curve = np.full(49, -0.05)
        curve[30:37] = 0.08                                   # lion only late in the clip
        result, _ = self.run_gate({"late": numeric_entry(curve, animal_window=[29, 36])},
                                  {"late": {"single_body": True, "progressive_frames": 9}})
        self.assertTrue(result["late"]["checks"]["animal_clip_margin_gt_0"])
        self.assertEqual(result["late"]["animal_window"], [29, 36])


if __name__ == "__main__":
    unittest.main()
