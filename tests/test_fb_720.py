import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "football"))
import fb_720  # noqa: E402
import fb_render  # noqa: E402


def test_up_masks_to_720_nearest():
    m = np.zeros((2, 480, 832), bool)
    m[:, 100:200, 300:400] = True
    u = fb_720.up(m)
    assert u.shape == (2, 720, 1280) and set(np.unique(u)) <= {0, 1}
    assert abs(u.mean() / m.mean() - 1) < 0.05


def test_window_override_cal():
    src, ws = fb_720.window("cal_hl1_81w")
    assert src.name.startswith("cal__") and ws == 45.6875


def test_shot_argv_size_default_and_720():
    b = str(fb_720.RENDERS / "cal_hl1_81w/bundles/c4")
    a = fb_render.shot_argv("cal_hl1_81w", b, 27, 4)
    assert a[a.index("--width") + 1] == "832" and a[a.index("--height") + 1] == "480"
    a = fb_render.shot_argv("cal_hl1_81w", b, 27, 4, size=(1280, 720))
    assert a[a.index("--width") + 1] == "1280" and a[a.index("--height") + 1] == "720"
