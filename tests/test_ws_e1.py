"""Pure-helper tests for scripts/next_gen/ws_e1.py (Workstream E1: dense geometric proxy -> VACE)."""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT / "scripts", ROOT / "scripts" / "next_gen", ROOT):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import ws_e1 as E  # noqa: E402


def _rect(h=120, w=160, y0=30, y1=90, x0=40, x1=120):
    m = np.zeros((h, w), bool)
    m[y0:y1, x0:x1] = True
    return m


def test_smoothstep_endpoints_monotone():
    x = np.linspace(-0.5, 1.5, 41)
    s = E.smoothstep(x)
    assert s[0] == 0 and s[-1] == 1
    assert np.all(np.diff(s) >= 0)
    assert abs(float(E.smoothstep(0.5)) - 0.5) < 1e-12


def test_segment_of():
    assert E.segment_of(3) is None and E.segment_of(44) is None and E.segment_of(48) is None
    assert E.segment_of(4) == (0, 0.0)
    i, t = E.segment_of(17)
    assert i == 1 and abs(t - 0.5) < 1e-9
    assert E.segment_of(37) == (4, 0.0)


def test_resample_closed_even_spacing():
    sq = np.array([[0, 0], [10, 0], [10, 10], [0, 10]], float)
    r = E.resample_closed(sq, 8)
    assert r.shape == (8, 2)
    d = np.linalg.norm(np.diff(np.vstack([r, r[:1]]), axis=0), axis=1)
    assert np.allclose(d, 5.0)


def test_align_cyclic_recovers_shift():
    t = np.linspace(0, 2 * np.pi, 40, endpoint=False)
    a = np.stack([np.cos(t) * 2, np.sin(t)], 1)
    b = np.roll(a, 7, 0) * 1.5 + 3.0  # shifted start, scaled, translated
    al, k = E.align_cyclic(a, b)
    assert k == 7
    assert np.allclose(E._norm(al), E._norm(a), atol=1e-9)


def test_mask_contour_and_fill_roundtrip():
    m = _rect()
    c = E.mask_contour(m, 64)
    assert c.shape == (64, 2)
    f = E.fill_contour(c, m.shape)
    iou = (f & m).sum() / (f | m).sum()
    assert iou > 0.95


def test_mirror_cut_row_finds_ground():
    m = np.zeros((160, 100), bool)  # frame bottom truncates the reflection (as on the beach keys)
    m[40:120, 30:70] = True     # body, ground at row 120
    m[110:120, 20:80] = True    # wide feet
    m[120:130, 20:80] = True    # mirrored feet
    m[130:160, 30:70] = True    # mirrored body (reflection)
    y = E.mirror_cut_row(m, k=30)
    assert y is not None and abs(y - 120) <= 2
    assert E.mirror_cut_row(np.zeros((160, 100), bool), k=30) is None


def test_encodings_only_touch_generate_pixels():
    rng = np.random.default_rng(0)
    base = rng.integers(0, 255, (60, 80, 3), dtype=np.uint8)
    gen = np.zeros((60, 80), bool)
    gen[10:50, 20:70] = True
    base[gen] = 128
    frame = rng.integers(0, 255, (60, 80, 3), dtype=np.uint8)
    sil = np.zeros((60, 80), bool)
    sil[20:40, 30:60] = True
    for enc in E.ENCODINGS:
        out = E.encode(enc, base, gen, frame, sil)
        assert out.shape == base.shape and out.dtype == np.uint8
        assert np.array_equal(out[~gen], base[~gen]), enc
    s = E.encode_sil(base, gen, sil)
    assert s[30, 45, 0] < 80 and s[12, 22, 0] >= 120          # dark inside, gray far outside
    e = E.encode_edges(base, gen, frame, sil)
    assert set(np.unique(e[gen])) <= {128, 255}
    b = E.encode_blur(base, gen, np.full_like(frame, 228), strength=0.5)
    assert np.all(b[gen] == 178)                                # 128 + 0.5 * (228 - 128)


def test_is_single():
    assert E.is_single("C") and E.is_single("H (tail)") and not E.is_single("D (rider)")
    assert not E.is_single(None) and not E.is_single("G")


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
