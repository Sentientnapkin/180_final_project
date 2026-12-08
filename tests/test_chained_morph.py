import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import run_chained_morph as cm
from run_chained_morph import frame_plan, join, restore_background, vace_conditions


class ChainedMorphTest(unittest.TestCase):
    def test_source_timing_and_single_shared_boundary(self):
        plan = frame_plan(49, 17, [0, 10, 19, 28, 38, 48])
        self.assertEqual(len(join(plan)), 81)
        self.assertEqual([len(p) for p in plan], [17] * 5)
        self.assertEqual([plan[i][-1] for i in range(5)], [10, 19, 28, 38, 48])
        parts = [np.arange(25) + i * 24 for i in range(5)]
        np.testing.assert_array_equal(join(parts), np.arange(121))
        with self.assertRaisesRegex(ValueError, "strictly increasing"):
            frame_plan(49, 17, [0, 10, 10, 28, 38, 48])

    def test_generation_mask_uses_gray_and_plate_between_clean_anchors(self):
        source = np.full((3, 3, 5, 3), 220, np.uint8)
        plate = np.full_like(source, 40)
        r3 = np.zeros(source.shape[:3], bool)
        r3[..., 4] = True
        corridor = np.zeros_like(r3)
        corridor[..., 2:4] = True
        start, end = plate[0], source[-1]
        guide, mask = vace_conditions(plate, source, r3, corridor, start, end)

        np.testing.assert_array_equal(guide[[0, -1]], [start, end])
        self.assertFalse(mask[[0, -1]].any())
        self.assertTrue(np.all(mask[1, :, 2:4] == 255))
        self.assertTrue(np.all(guide[mask == 255] == 128))
        self.assertTrue(np.all(guide[1, :, :2] == 40))
        self.assertTrue(np.all(guide[1, :, 4] == 220))

    def test_background_lock_keeps_subject_and_respects_feather(self):
        source = np.full((1, 40, 80, 3), 200, np.uint8)
        frames = np.zeros_like(source)
        r3 = np.ones(source.shape[:3], bool)
        r3[..., :20] = False
        exact = restore_background(frames, source, r3, 0)
        np.testing.assert_array_equal(exact[r3], source[r3])
        np.testing.assert_array_equal(exact[~r3], frames[~r3])
        feathered = restore_background(frames, source, r3, 6)
        np.testing.assert_array_equal(feathered[~r3], frames[~r3])
        self.assertEqual(feathered[0, 20, 70, 0], 200)  # deep inside R3: source
        self.assertTrue(0 <= feathered[0, 20, 21, 0] < feathered[0, 20, 30, 0] < 200)  # ramp at the border

class TimingAndSeamTest(unittest.TestCase):
    def test_source_timing_for_49_and_81_frames(self):
        for n in (49, 81):
            positions, timeline, segments = cm.plan_segments(n)
            self.assertEqual(len(timeline), n)
            np.testing.assert_array_equal(timeline, np.arange(n))
            self.assertEqual(positions, cm.default_indices(n))
            for first, last, length, src in segments:
                self.assertEqual((length - 1) % 4, 0)
                self.assertGreaterEqual(length, last - first + 1)
                self.assertEqual((src[0], src[-1]), (first, last))
            parts = [cm.resample(np.arange(length) + 1000 * i, last - first + 1)
                     for i, (first, last, length, _) in enumerate(segments)]
            self.assertEqual(len(join(parts)), n)

    def test_uniform_and_stretched_total(self):
        positions, timeline, _ = cm.plan_segments(49, segment_frames=25)
        self.assertEqual((len(timeline), positions[-1]), (121, 120))
        positions, timeline, _ = cm.plan_segments(49, total=81)
        self.assertEqual(len(timeline), 81)
        self.assertEqual(timeline[positions[2]], 21)
        with self.assertRaises(ValueError):
            cm.plan_segments(49, [0, 1, 2, 3, 4, 48])

    def test_resample_keeps_ends_and_seam_weights(self):
        clip = np.arange(17)
        out = cm.resample(clip, 14)
        self.assertEqual((out[0], out[-1], len(out)), (0, 16, 14))
        self.assertTrue(np.all(np.diff(out) > 0))
        w = cm.seam_weights()
        self.assertEqual(len(w), 2 * cm.SEAM_RADIUS + 1)
        self.assertEqual((w[0], w[cm.SEAM_RADIUS], w[-1]), (0, 1, 0))

    def test_seam_schedule_starts_near_target_sigma(self):
        from diffusers import UniPCMultistepScheduler
        s = UniPCMultistepScheduler(prediction_type="flow_prediction", use_flow_sigmas=True, flow_shift=3.0,
                                    predict_x0=True)
        total = cm.seam_schedule_length(0.5, 10, s)
        s.set_timesteps(total)
        self.assertLess(abs(float(s.sigmas[total - 10]) - 0.5), 0.02)
        self.assertGreater(cm.seam_schedule_length(0.3, 10, s), total)


class AnchorCompositeTest(unittest.TestCase):
    def test_corridor_composite_uses_plate_outside_corridor_and_source_in_r3(self):
        key = np.full((40, 80, 3), 250, np.uint8)
        source = np.full_like(key, 100)
        plate = np.full_like(key, 30)
        r3 = np.zeros((40, 80), bool)
        r3[:, 60:] = True
        corridor = np.zeros_like(r3)
        corridor[5:35, 10:40] = True
        out = cm.compose_anchor(key, source, plate, r3, corridor, feather=0)
        self.assertEqual(out[20, 25, 0], 250)   # keyframe subject
        self.assertEqual(out[20, 50, 0], 30)    # plate between corridor and R3
        self.assertEqual(out[20, 70, 0], 100)   # source Region 3
        full = cm.compose_anchor(key, source, plate, r3, corridor, feather=0, composite="full")
        self.assertEqual(full[20, 50, 0], 250)


if __name__ == "__main__":
    unittest.main()
