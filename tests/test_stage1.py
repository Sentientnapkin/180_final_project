"""Synthetic tests for Stage 1 (no SAM 2 / ProPainter required).

Run:  python tests/test_stage1.py      (or: pytest tests/)
"""
import os
import sys
import tempfile

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from morph.stage1 import (background_difference_masks, estimate_homographies, iou,  # noqa: E402
                          is_static_camera, load_masks, masked_temporal_median,
                          match_plate_to_frames, read_video, save_masks, stabilized_plate,
                          static_plate, write_video)


def _texture(h, w, seed=0):
    """Feature-rich background: blurred multi-scale noise + random rectangles."""
    rng = np.random.default_rng(seed)
    img = np.zeros((h, w, 3), np.float32)
    for s in (4, 16, 48):
        n = rng.random((h // s + 2, w // s + 2, 3)).astype(np.float32)
        img += cv2.resize(n, (w, h), interpolation=cv2.INTER_CUBIC)[:h, :w] * 80
    img = np.clip(img, 0, 255).astype(np.uint8)
    for _ in range(h * w // 2000):
        x, y = rng.integers(0, w - 10), rng.integers(0, h - 10)
        cv2.rectangle(img, (int(x), int(y)), (int(x + rng.integers(4, 20)), int(y + rng.integers(4, 20))),
                      tuple(int(c) for c in rng.integers(0, 255, 3)), -1)
    return img


def make_scene(T=40, H=240, W=320, pan_px=0, speed=None, seed=0, noise=2.0):
    """Ellipse 'runner' crossing a textured scene, optional horizontal camera pan."""
    rng = np.random.default_rng(seed + 1)
    big = _texture(H, W + pan_px * T + 1, seed)
    speed = speed if speed is not None else (W - 60) / T
    frames, masks, bgs = [], [], []
    for t in range(T):
        off = pan_px * t
        bg = big[:, off:off + W].copy()
        f = bg.copy()
        m = np.zeros((H, W), np.uint8)
        cx, cy = int(30 + speed * t), int(H * 0.55 + 8 * np.sin(t / 2))
        cv2.ellipse(m, (cx, cy), (18, 55), 0, 0, 360, 1, -1)
        cv2.circle(m, (cx, cy - 70), 14, 1, -1)
        f[m > 0] = (200, 40, 120)
        f = np.clip(f + rng.normal(0, noise, f.shape), 0, 255).astype(np.uint8)
        frames.append(f), masks.append(m > 0), bgs.append(bg)
    return np.stack(frames), np.stack(masks), np.stack(bgs)


def test_masked_median_beats_plain_when_runner_lingers():
    # slow runner: covers the same pixels for > 50% of the clip -> plain median fails there
    frames, masks, bgs = make_scene(T=30, speed=1.0)
    plain, _ = masked_temporal_median(frames, None)
    plate = static_plate(frames, masks, dilate_px=3)
    region = masks[:20].any(0) & ~plate.unobserved   # pixels the runner sat on
    err_plain = np.abs(plain.astype(float) - bgs[0])[region].mean()
    err_masked = np.abs(plate.plates.astype(float) - bgs[0])[region].mean()
    print(f"  lingering runner: plain-median MAE {err_plain:.1f}  masked-median MAE {err_masked:.1f}")
    assert err_masked < 3.0 and err_plain > 3 * err_masked


def test_static_plate_full_recovery():
    frames, masks, bgs = make_scene(T=40)
    plate = static_plate(frames, masks, dilate_px=3)
    assert not plate.unobserved.any()
    err = np.abs(plate.plates.astype(float) - bgs[0]).mean()
    print(f"  static plate MAE {err:.2f}")
    assert err < 2.0


def test_bgdiff_masks():
    frames, masks, bgs = make_scene(T=40)
    plate = static_plate(frames, None)          # bootstrap without masks
    est = background_difference_masks(frames, plate.plates)
    ious = [iou(a, b) for a, b in zip(est, masks)]
    print(f"  bgdiff mean IoU {np.mean(ious):.3f} (min {np.min(ious):.3f})")
    assert np.mean(ious) > 0.9


def test_static_camera_detected():
    frames, masks, _ = make_scene(T=20)
    Hs, _ = estimate_homographies(frames, masks)
    assert is_static_camera(Hs, frames.shape[1:3])


def test_stabilized_plate_on_pan():
    frames, masks, bgs = make_scene(T=40, pan_px=3)
    Hs, inl = estimate_homographies(frames, masks)
    assert not is_static_camera(Hs, frames.shape[1:3])
    # recovered translation should match the 3 px/frame pan relative to the middle frame
    tx = Hs[:, 0, 2]
    expected = 3.0 * (np.arange(40) - 20)
    assert np.abs(tx - expected).max() < 1.0, (tx - expected)
    plate = stabilized_plate(frames, masks, dilate_px=3)
    errs = []
    for t in range(40):
        ok = ~plate.holes(t)
        ok[:, :4] = ok[:, -4:] = False
        errs.append(np.abs(plate.frame(t).astype(float) - bgs[t])[ok].mean())
    print(f"  stabilized plate MAE mean {np.mean(errs):.2f} max {np.max(errs):.2f}, "
          f"holes {plate.unobserved.mean() * 100:.2f}%")
    assert np.mean(errs) < 6.0


def test_exposure_matching():
    frames, masks, bgs = make_scene(T=30)
    plate = static_plate(frames, masks, dilate_px=3)
    darker = (frames.astype(np.float32) * 0.8).astype(np.uint8)   # clouds roll in
    matched = match_plate_to_frames(plate, darker, masks, dilate_px=3)
    target = (bgs[0].astype(np.float32) * 0.8)
    before = np.abs(plate.plates.astype(float) - target).mean()
    after = np.abs(matched.frame(5).astype(float) - target).mean()
    print(f"  exposure MAE before {before:.1f} after {after:.1f}")
    assert after < before / 3


def test_io_roundtrip():
    frames, masks, _ = make_scene(T=8)
    with tempfile.TemporaryDirectory() as d:
        save_masks(os.path.join(d, "m"), masks)
        assert (load_masks(os.path.join(d, "m")) == masks).all()
        write_video(os.path.join(d, "v.mp4"), frames, 10)
        back, fps = read_video(os.path.join(d, "v.mp4"))
        assert back.shape == frames.shape and abs(fps - 10) < 0.1


if __name__ == "__main__":
    fails = 0
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            try:
                fn()
                print(f"PASS {name}")
            except Exception as e:  # noqa: BLE001
                fails += 1
                print(f"FAIL {name}: {e!r}")
    sys.exit(1 if fails else 0)
