import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "speed"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from bench_metrics import find_value, global_pop_ratio, read_log, seam_joins, seam_pop  # noqa: E402
from interp import fill, gaps, kept_indices, subsample  # noqa: E402


class SeamTest(unittest.TestCase):
    def test_joins_match_chained_plans(self):
        self.assertEqual(seam_joins(49), [13, 21, 28, 37])
        self.assertEqual(seam_joins(81), [21, 37, 44, 61])
        self.assertEqual(seam_joins(81, source_count=49, segment_frames=17), [16, 32, 48, 64])
        with self.assertRaises(ValueError):
            seam_joins(80, source_count=49, segment_frames=17)

    def test_seam_pop_flags_only_the_spike(self):
        diffs = np.ones(48)
        diffs[20] = 5.0  # frame 20 -> 21 jump, at join 21
        pops = {s["join"]: s["pop_ratio"] for s in seam_pop(diffs, [13, 21, 28, 37])}
        self.assertAlmostEqual(pops[21], 5.0)
        self.assertEqual({pops[j] for j in (13, 28, 37)}, {1.0})
        self.assertAlmostEqual(global_pop_ratio(diffs), 5.0)


class LogTest(unittest.TestCase):
    def test_nested_keys_and_aggregate_skipped(self):
        self.assertEqual(find_value({"a": {"sec": 3, "wall_s": 7}}, ("wall_s", "sec")), 7.0)
        with tempfile.TemporaryDirectory() as d:
            mp4 = Path(d) / "v.mp4"
            (Path(d) / "results.json").write_text(json.dumps({"wall_s": 1}))
            self.assertIsNone(read_log(mp4)["wall_s"])
            (Path(d) / "v.json").write_text(json.dumps({"timing": {"wall_s": 12.5}, "peak_vram_gb": 40, "model_calls": 80}))
            log = read_log(mp4)
            self.assertEqual((log["wall_s"], log["model_calls"], log["peak_vram_gb"]), (12.5, 80.0, 40.0))


class InterpShapeTest(unittest.TestCase):
    def test_kept_indices_always_include_last(self):
        self.assertEqual(kept_indices(49, 2), list(range(0, 49, 2)))
        self.assertEqual(len(kept_indices(49, 4)), 13)
        self.assertEqual(kept_indices(10, 4), [0, 4, 8, 9])
        self.assertEqual(gaps(10, 4)[-1], (8, 9, []))

    def test_subsample_fill_roundtrip_linear(self):
        clip = np.random.default_rng(0).integers(0, 256, (49, 8, 12, 3), dtype=np.uint8)
        for stride in (2, 4):
            kept = subsample(clip, stride)
            out = fill(kept, stride, "linear")
            self.assertEqual(out.shape, clip.shape)
            np.testing.assert_array_equal(out[kept_indices(49, stride)], kept)
        # linear motion is reproduced exactly by the cross-fade
        ramp = np.repeat(np.arange(0, 49 * 4, 4, dtype=np.uint8)[:, None, None, None], 3, -1)
        ramp = np.broadcast_to(ramp, (49, 2, 2, 3)).copy()
        np.testing.assert_array_equal(fill(subsample(ramp, 4), 4, "linear"), ramp)

    def test_fill_irregular_tail_and_validation(self):
        clip = np.zeros((10, 4, 4, 3), np.uint8)
        self.assertEqual(fill(subsample(clip, 4), 4, "linear", n_frames=10).shape, clip.shape)
        self.assertEqual(len(fill(subsample(clip, 4), 4, "linear")), 13)  # default n = (kept - 1) * stride + 1
        with self.assertRaises(ValueError):
            fill(subsample(clip, 4), 4, "linear", n_frames=20)  # 20 frames would keep 6, not 4
        with self.assertRaises(ValueError):
            fill(subsample(clip, 4), 4, "nope", n_frames=10)


if __name__ == "__main__":
    unittest.main()
