"""Synthetic checks for edit_mask.py VAE-align / erode / stagger / sparse options.

Run:  python tests/test_edit_mask_options.py
"""
import argparse
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import edit_mask  # noqa: E402
from morph_study_contract import FRAMES, HEIGHT, MID_LOCK, WIDTH  # noqa: E402


def synthetic_task():
    shape = (FRAMES, HEIGHT, WIDTH)
    head, torso, limbs = (np.zeros(shape, bool) for _ in range(3))
    plate = np.full((*shape, 3), 60, np.uint8)
    anchor = plate.copy()
    for f in range(FRAMES):
        x = 200 + 6 * f  # actor travels +x
        torso[f, 200:260, x:x + 80] = True
        head[f, 180:220, x + 80:x + 110] = True
        limbs[f, 260:320, x + 60:x + 75] = True  # front leg
        limbs[f, 260:320, x + 5:x + 20] = True   # hind leg
        anchor[f, 170:330, x - 10:x + 120] = 200  # pasted animal cutout
    source = plate.copy()
    source[head | torso | limbs] = 150
    background = np.ones(shape, bool)
    background[:, 120:380, 150:600] = False
    return {
        "source": source, "anchor": anchor, "clean_plate": plate, "background": background,
        "head": head, "torso": torso, "limbs": limbs, "prompt": np.array("a panther"),
    }


def make_args(**overrides):
    base = dict(
        frame_range=None, region="all", dilate_px=None, wave_speed=None,
        mid_lock=MID_LOCK, seed=0, vae_align="off", erode_locked_px=0,
        stagger_unlock=None, sparse_lock_frames=None,
    )
    base.update(overrides)
    return argparse.Namespace(**base)


class EditMaskOptionsTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.task = synthetic_task()
        cls.default_video, cls.default_mask, _ = edit_mask.build_with_options(cls.task, make_args())

    def test_chunk_math(self):
        self.assertEqual(edit_mask.vae_snap(0, 5), (0, 4))
        self.assertEqual(edit_mask.vae_snap(43, 48), (45, 48))
        self.assertEqual(edit_mask.vae_snap(17, 28), (17, 28))
        self.assertEqual(edit_mask.vae_snap(22, 26), (21, 28))
        self.assertTrue(edit_mask.vae_aligned(17, 28))
        self.assertFalse(edit_mask.vae_aligned(22, 26))

    def test_check_mode_rejects_misaligned(self):
        with self.assertRaises(edit_mask.MisalignedLock):
            edit_mask.build_with_options(self.task, make_args(vae_align="check"))

    def test_options_keep_invariants(self):
        variants = {
            "snap": make_args(vae_align="snap", mid_lock=(17, 28)),
            "erode": make_args(erode_locked_px=6),
            "stagger": make_args(stagger_unlock=(26, 32)),
            "sparse": make_args(sparse_lock_frames=[17, 21, 25, 28]),
            "all": make_args(vae_align="snap", mid_lock=(17, 24), erode_locked_px=4,
                             stagger_unlock=(25, 32), sparse_lock_frames=[17, 21, 24]),
        }
        for name, args in variants.items():
            with self.subTest(name=name):
                video, mask, _ = edit_mask.build_with_options(self.task, args)
                edit_mask.check_invariants(video, mask)
                self.assertEqual(mask.shape[0], FRAMES)

    def test_snap_unlocks_frame_5_and_43(self):
        _, mask, info = edit_mask.build_with_options(self.task, make_args(vae_align="snap"))
        self.assertEqual(info["vae_snapped_locks"]["mid"], [21, 28])
        self.assertTrue(mask[5].any() and mask[43].any())
        self.assertFalse(mask[0:5].any() or mask[45:].any() or mask[21:29].any())

    def test_erode_unlocks_seam_on_animal_frames(self):
        _, mask, _ = edit_mask.build_with_options(self.task, make_args(erode_locked_px=6))
        self.assertFalse(self.default_mask[24].any())
        self.assertTrue(mask[24].any())
        np.testing.assert_array_equal(mask[:22], self.default_mask[:22])

    def test_stagger_unlocks_front_before_hind(self):
        _, mask, _ = edit_mask.build_with_options(self.task, make_args(stagger_unlock=(26, 32)))
        x = 200 + 6 * 26
        head_px, hind_px = (195, x + 95), (300, x + 12)
        self.assertEqual(mask[26][head_px], 255)
        self.assertEqual(mask[26][hind_px], 0)
        self.assertEqual(mask[32][300, 200 + 6 * 32 + 12], 255)

    def test_sparse_generates_between_keys(self):
        keys = [17, 21, 25, 28]
        _, mask, _ = edit_mask.build_with_options(self.task, make_args(sparse_lock_frames=keys))
        for f in keys:
            self.assertFalse(mask[f].any())
        for f in (18, 22, 26, 27):
            self.assertTrue(mask[f].any())


    def test_envelope_corridor_replaces_transition_frames(self):
        args = make_args(corridor_mode="envelope", vae_align="snap", mid_lock=(21, 28))
        video, mask, info = edit_mask.build_with_options(self.task, args)
        edit_mask.check_invariants(video, mask)
        self.assertEqual(info["corridor_mode"], "envelope")
        self.assertEqual(info["envelope_invariants"]["max_components"], 1)
        frames = info["envelope_frames"]
        self.assertTrue(frames and frames[0] > 4 and frames[-1] < 45)
        self.assertFalse(mask[:5].any() or mask[45:].any())
        top = [np.flatnonzero((mask[f] == 255).any(axis=1)).min() for f in (8, 19)]
        self.assertLessEqual(abs(top[0] - (180 - 20)), 16)  # runner box (+20 px padding) early
        self.assertLessEqual(abs(top[1] - (170 - 20)), 16)  # anchor animal box near the lion phase
        np.testing.assert_array_equal(edit_mask.build_with_options(self.task, make_args())[1], self.default_mask)


if __name__ == "__main__":
    unittest.main()
