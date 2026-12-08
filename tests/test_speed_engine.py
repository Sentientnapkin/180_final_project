import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "speed"))

import engine as eng  # noqa: E402


def flow_unipc():
    from diffusers import UniPCMultistepScheduler
    return UniPCMultistepScheduler(prediction_type="flow_prediction", use_flow_sigmas=True, flow_shift=3.0,
                                   solver_order=2, predict_x0=True)


class ScheduleTest(unittest.TestCase):
    def test_full_schedule_unchanged(self):
        sched, info = eng.make_schedule(flow_unipc(), 40)
        self.assertEqual(len(sched.timesteps), 40)
        self.assertEqual(info["start_index"], 0)
        self.assertEqual(info["total"], 40)

    def test_truncation_matches_seam_schedule(self):
        import run_chained_morph as cm
        for sigma, steps in [(0.5, 10), (0.45, 10), (0.7, 20), (0.5, 20)]:
            self.assertEqual(eng.truncated_length(flow_unipc(), sigma, steps),
                             cm.seam_schedule_length(sigma, steps, flow_unipc()))

    def test_truncated_schedule_shape_and_start(self):
        for sigma, steps in [(0.5, 10), (0.5, 12), (0.7, 20), (0.4, 6)]:
            sched, info = eng.make_schedule(flow_unipc(), steps, sigma)
            self.assertEqual(len(sched.timesteps), steps)
            self.assertEqual(len(sched.sigmas), steps + 1)
            self.assertEqual(sched.num_inference_steps, steps)
            self.assertLess(abs(info["start_sigma"] - sigma), 0.02)
            self.assertEqual(info["start_index"], info["total"] - steps)
            full = flow_unipc()
            full.set_timesteps(info["total"])
            np.testing.assert_allclose(sched.sigmas.numpy(), full.sigmas[info["start_index"]:].numpy())
            # the truncated tail still ends at sigma 0 (clean sample)
            self.assertEqual(float(sched.sigmas[-1]), 0.0)

    def test_nearest_index(self):
        sig = [1.0, 0.8, 0.6, 0.5, 0.3, 0.0]
        self.assertEqual(eng.nearest_index(sig, 0.55), 2)  # tie -> noisier
        self.assertEqual(eng.nearest_index(sig, 0.49), 3)
        self.assertEqual(eng.nearest_index(sig, 2.0), 0)
        self.assertEqual(eng.nearest_index(sig, -1), 5)

    def test_cfg_step_count(self):
        self.assertEqual(eng.cfg_step_count(40, 1.0), 40)
        self.assertEqual(eng.cfg_step_count(40, 0.5), 20)
        self.assertEqual(eng.cfg_step_count(40, 0.0), 0)
        self.assertEqual(eng.cfg_step_count(10, 0.33), 4)
        self.assertEqual(eng.cfg_step_count(30, 0.1), 3)  # no float drift (0.1 * 30 = 3.0000000000000004)

    def test_interp_ratios(self):
        r = [1.0, 0.9, 0.8, 0.7]
        np.testing.assert_array_equal(eng.interp_ratios(r, 4), r)
        out = eng.interp_ratios(r, 7)
        self.assertEqual(len(out), 7)
        self.assertAlmostEqual(out[0], 1.0)
        self.assertAlmostEqual(out[-1], 0.7)


class CacheKeyTest(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(0)
        self.video = rng.integers(0, 255, (9, 8, 8, 3), dtype=np.uint8)
        self.mask = np.where(rng.random((9, 8, 8)) > 0.5, 255, 0).astype(np.uint8)

    def test_prompt_key(self):
        self.assertEqual(eng.prompt_key("a lion"), eng.prompt_key("a lion"))
        self.assertNotEqual(eng.prompt_key("a lion"), eng.prompt_key("a lion "))
        self.assertNotEqual(eng.prompt_key("a lion"), eng.prompt_key("a lion", revision="other"))
        self.assertNotEqual(eng.prompt_key(""), eng.prompt_key("x"))

    def test_cond_key_sensitivity(self):
        k = eng.cond_key(self.video, self.mask, 480, 832)
        self.assertEqual(k, eng.cond_key(self.video.copy(), self.mask.copy(), 480, 832))
        v2 = self.video.copy()
        v2[3, 2, 2, 1] ^= 1
        self.assertNotEqual(k, eng.cond_key(v2, self.mask, 480, 832))
        m2 = self.mask.copy()
        m2[0, 0, 0] = 255 - m2[0, 0, 0]
        self.assertNotEqual(k, eng.cond_key(self.video, m2, 480, 832))
        self.assertNotEqual(k, eng.cond_key(self.video, self.mask, 240, 416))
        # shape / dtype are part of the key even when the bytes coincide
        self.assertNotEqual(eng.stable_hash(np.zeros((2, 3), np.uint8)), eng.stable_hash(np.zeros((3, 2), np.uint8)))
        self.assertNotEqual(eng.stable_hash(np.zeros(4, np.uint8)), eng.stable_hash(np.zeros(1, np.uint32)))

    def test_hash_part_boundaries(self):
        self.assertNotEqual(eng.stable_hash("ab", "c"), eng.stable_hash("a", "bc"))
        self.assertNotEqual(eng.stable_hash(["a"], "b"), eng.stable_hash("a", ["b"]))


class HelperTest(unittest.TestCase):
    def test_shifted_init_reflects_about_boundary(self):
        prev = np.arange(17)[:, None, None, None] * np.ones((1, 2, 2, 3), np.uint8)
        init = eng.ChainRenderer.shifted_init_frames(prev.astype(np.uint8), 9)
        self.assertEqual(len(init), 9)
        self.assertEqual(int(init[0, 0, 0, 0]), 16)  # boundary frame first
        self.assertEqual(int(init[-1, 0, 0, 0]), 8)
        short = eng.ChainRenderer.shifted_init_frames(prev[:5].astype(np.uint8), 9)
        self.assertEqual([int(f[0, 0, 0]) for f in short], [4, 3, 2, 1, 0, 0, 0, 0, 0])

    def test_to_uint8_matches_as_rgb_rounding(self):
        x = np.array([-0.1, 0.0, 0.5, 0.501, 1.0, 1.2], np.float32)
        np.testing.assert_array_equal(eng.to_uint8(x), [0, 0, 128, 128, 255, 255])


if __name__ == "__main__":
    unittest.main()
