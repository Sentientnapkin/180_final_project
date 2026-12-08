"""Channel-order checks for anchor building (the replacement-dev blue-lion bug)."""
from pathlib import Path
import sys
import tempfile
import unittest

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import build_anchor_clip  # noqa: E402
import prepare_morph_task  # noqa: E402
from morph.stage3.layers import load_animal_rgba  # noqa: E402

TAN = (200, 150, 90)  # RGB, red-dominant like the lion


class AnchorChannelTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        rgba = np.zeros((20, 30, 4), np.uint8)
        rgba[2:18, 3:27] = (*TAN, 255)
        self.reference = Path(self.tmp.name) / "ref.png"
        cv2.imwrite(str(self.reference), cv2.cvtColor(rgba, cv2.COLOR_RGBA2BGRA))

    def tearDown(self):
        self.tmp.cleanup()

    def test_composite_keeps_rgb_order(self):
        plate = np.full((64, 96, 3), 40, np.uint8)
        mask = np.zeros((64, 96), bool)
        mask[10:42, 20:68] = True
        cutout = build_anchor_clip.premultiplied_cutout(load_animal_rgba(str(self.reference)))
        out = build_anchor_clip.composite_anchor(plate, cutout, mask)
        np.testing.assert_allclose(out[mask].mean(0), TAN, atol=1)
        self.assertTrue(np.all(out[~mask] == 40))

    def test_check_rejects_bgr_anchor(self):
        anchor = np.zeros((1, 8, 8, 3), np.uint8)
        mask = np.ones((1, 8, 8), bool)
        anchor[:] = TAN
        prepare_morph_task.check_anchor_channels(anchor, mask, self.reference)
        anchor[:] = TAN[::-1]
        with self.assertRaises(ValueError):
            prepare_morph_task.check_anchor_channels(anchor, mask, self.reference)


if __name__ == "__main__":
    unittest.main()
