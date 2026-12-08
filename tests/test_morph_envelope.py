import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import morph_envelope as me
from morph_envelope import animate_envelope, roundtrip_progress


class EnvelopeTest(unittest.TestCase):
    def test_animal_endpoint_excludes_upright_head(self):
        human = np.zeros((17, 120, 160), bool)
        animal = human.copy()
        human[:, 15:100, 66:86] = True
        animal[:, 63:100, 43:112] = True
        shadow = np.zeros_like(human)
        shadow[:, 101, 117] = True
        p = roundtrip_progress(17, 3, 7, 9, 13)
        actual = animate_envelope(human, animal, p, shadow, padding=5)
        self.assertTrue(actual[0, 15, 75])
        self.assertFalse(actual[8, 15, 75])
        self.assertTrue(actual[8, 97, 75])
        self.assertTrue(actual[:, 101, 117].all())
        self.assertTrue(np.array_equal(p, p[::-1]))

    def test_intermediate_lean_respects_facing(self):
        human = np.zeros((5, 120, 160), bool)
        animal = human.copy()
        human[:, 15:100, 66:86] = True
        animal[:, 63:100, 43:112] = True
        progress = [0, 0.5, 1, 0.5, 0]
        left = animate_envelope(human, animal, progress, padding=5, facing="left")
        right = animate_envelope(human, animal, progress, padding=5, facing="right")
        self.assertLess(np.flatnonzero(left[1, 36]).mean(), np.flatnonzero(right[1, 36]).mean())
        self.assertTrue(np.array_equal(left[[0,2,4]], right[[0,2,4]]))


def synthetic(n=49, h=240, w=320):
    """Runner tall/narrow walking right; lion low/wide; a small shadow below the feet."""
    runner = np.zeros((n, h, w), bool)
    lion = np.zeros_like(runner)
    shadow = np.zeros_like(runner)
    for f in range(n):
        x = 60 + 2 * f
        runner[f, 40:200, x:x + 30] = True
        lion[f, 120:200, x - 30:x + 70] = True
        shadow[f, 201:206, x - 10:x + 20] = True
    return runner, lion, shadow


class BuildEnvelopeTest(unittest.TestCase):
    def test_runner_crouch_lion_interpolation_and_invariants(self):
        for n, timing in ((49, (4, 21, 28, 44)), (81, (4, 37, 44, 76))):
            with self.subTest(frames=n):
                runner, lion, shadow = synthetic(n)
                p = roundtrip_progress(n, *timing)
                env, info = me.build_envelope(runner, lion, p, shadow, padding=8)
                report = me.check_envelope(env, p, shadow, info["lion_boxes"], padding=8)
                self.assertEqual(report["max_components"], 1)
                params = info["params"]
                crouch = int(np.argmin(np.abs(p[:n // 2] - 0.5)))
                lion_f = n // 2
                # top-y drops monotonically runner -> crouch -> lion, bottom stays on the ground line
                self.assertLess(params[0, 1], params[crouch, 1])
                self.assertLess(params[crouch, 1], params[lion_f, 1])
                self.assertTrue(np.allclose(params[:, 3], params[0, 3], atol=1.0))
                # lean peaks at the crouch and vanishes at the endpoints and the lion
                self.assertGreater(params[crouch, 4], 0)
                self.assertAlmostEqual(params[0, 4], 0.0)
                self.assertAlmostEqual(params[lion_f, 4], 0.0)
                # no pocket above the lion's back: nothing above lion top - padding - one latent cell
                top = np.flatnonzero(env[lion_f].any(axis=1)).min()
                self.assertGreaterEqual(top, 120 - 8 - 8 - 2)
                self.assertTrue(env[0, 45, 75])  # upright runner head covered at the start
                self.assertFalse(env[lion_f, 45, 60 + 2 * lion_f + 15])  # no upright head room at the lion
                self.assertFalse(np.any(shadow & ~env))
                for chunk in me.vae_chunks(n):
                    for f in chunk:
                        np.testing.assert_array_equal(env[f], env[chunk[0]])
                np.testing.assert_array_equal(me.snap_blocks(env), env)

    def test_static_lion_mask_follows_runner_and_facing(self):
        runner, lion, _ = synthetic(17)
        p = roundtrip_progress(17, 2, 7, 9, 14)
        env_r, info_r = me.build_envelope(runner, lion[0], p, facing="right", chunk_aware=False, padding=4)
        env_l, info_l = me.build_envelope(runner, lion[0], p, facing="left", chunk_aware=False, padding=4)
        lb = info_r["lion_boxes"]
        rb = info_r["runner_boxes"]
        np.testing.assert_allclose((lb[:, 0] + lb[:, 2]) / 2, (rb[:, 0] + rb[:, 2]) / 2)
        self.assertGreater(info_r["params"][4, 4], 0)
        self.assertLess(info_l["params"][4, 4], 0)

    def test_check_envelope_rejects_violations(self):
        runner, lion, shadow = synthetic(17)
        p = roundtrip_progress(17, 2, 7, 9, 14)
        env, info = me.build_envelope(runner, lion, p, shadow, padding=8)
        broken = env.copy()
        broken[2] = False
        with self.assertRaises(AssertionError):
            me.check_envelope(broken, p, shadow, info["lion_boxes"], 8)
        broken = env.copy()
        broken[3, :8, :8] = True  # splits chunk 1-4 and adds a pocket far above
        with self.assertRaises(AssertionError):
            me.check_envelope(broken, p, shadow, info["lion_boxes"], 8)
        with self.assertRaises(AssertionError):
            me.check_envelope(env & ~shadow, p, shadow, None, 8, chunk_aware=False)

    def test_bundle_locks_endpoints_and_keeps_vace_contract(self):
        n, h, w = 17, 240, 320
        runner, lion, shadow = synthetic(n, h, w)
        plate = np.full((n, h, w, 3), 50, np.uint8)
        source = plate.copy()
        source[runner] = 200
        regions = {"r1": runner, "shadow": shadow, "r2": np.ones_like(runner), "animal_alpha": lion.astype(np.float16)}
        task = {"source": source, "clean_plate": plate}
        p = roundtrip_progress(n, 2, 7, 9, 14)
        key = plate[0].copy()
        key[150:200, 80:150] = 230
        keys = [source[0], key, key, key, key, source[-1]]
        video, mask, env, report = me.build_bundle(task, regions, p, keys, "0-1,4,7,9,12,15-16", padding=8)
        self.assertEqual(set(np.unique(mask).tolist()), {0, 255})
        self.assertTrue(np.all(video[mask == 255] == 128))
        np.testing.assert_array_equal(video[[0, 1, 15, 16]], source[[0, 1, 15, 16]])
        self.assertFalse(mask[[0, 1, 15, 16]].any())
        self.assertFalse(np.any((mask == 255) & ~env))
        self.assertEqual(mask[7, 170, 100], 0)  # eroded keyframe subject locked
        self.assertEqual(len(report["key_locks"]), 4)
        self.assertEqual(me.parse_frames("0-4,13,45-48"), [[0, 1, 2, 3, 4], [13], [45, 46, 47, 48]])


if __name__ == "__main__":
    unittest.main()
