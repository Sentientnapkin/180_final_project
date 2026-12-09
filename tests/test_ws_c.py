"""Unit tests for scripts/next_gen/ws_c.py pure functions (low-pass projection, renoise, schedules).

Run: $RT tests/test_ws_c.py   or   PYTHONPATH=... $RT -m pytest tests/test_ws_c.py
"""
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from next_gen import ws_c  # noqa: E402


def test_renoise_endpoints_and_linearity():
    z0, eps = torch.randn(1, 4, 3, 8, 10), torch.randn(1, 4, 3, 8, 10)
    assert torch.allclose(ws_c.renoise(z0, eps, 0.0), z0)
    assert torch.allclose(ws_c.renoise(z0, eps, 1.0), eps)
    assert torch.allclose(ws_c.renoise(z0, eps, 0.3), 0.7 * z0 + 0.3 * eps)


def test_kernel_normalized_symmetric():
    k = ws_c.gaussian_kernel1d(3.0)
    assert abs(k.sum() - 1) < 1e-6 and np.allclose(k, k[::-1]) and len(k) == 19


def test_lowpass_keeps_constant_and_kills_checkerboard():
    c = torch.full((1, 2, 3, 20, 30), 1.7)
    assert torch.allclose(ws_c.gaussian_lowpass(c, 3.0), c, atol=1e-5)
    yy, xx = torch.meshgrid(torch.arange(20), torch.arange(30), indexing="ij")
    chk = ((yy + xx) % 2 * 2 - 1).float().expand(1, 2, 3, 20, 30)
    assert ws_c.gaussian_lowpass(chk, 2.0).abs().max() < 0.01
    assert ws_c.gaussian_lowpass(chk, 0) is chk  # disabled -> identity


def test_lowpass_shape_dtype_and_small_maps():
    z = torch.randn(1, 16, 5, 4, 6, dtype=torch.bfloat16)  # radius 9 > H: replicate padding path
    y = ws_c.gaussian_lowpass(z, 3.0)
    assert y.shape == z.shape and y.dtype == z.dtype


def test_projection_lam1_replaces_low_frequencies():
    torch.manual_seed(0)
    z0, eps = torch.randn(1, 4, 2, 32, 48), torch.randn(1, 4, 2, 32, 48)
    sigma = 0.4
    target = ws_c.renoise(z0, eps, sigma)
    z = torch.randn_like(z0)
    out = ws_c.lowpass_project(z, z0, eps, sigma, 1.0, 3.0)
    lp = lambda x: ws_c.gaussian_lowpass(x, 3.0)  # noqa: E731
    # low-pass of the output equals low-pass(z) + low-pass^2(target - z): closer to the target's low band
    assert (lp(out) - lp(target)).abs().mean() < 0.5 * (lp(z) - lp(target)).abs().mean()
    # high band of z is untouched up to the (target - z) leakage of L
    hp = lambda x: x - lp(x)  # noqa: E731
    assert torch.allclose(hp(out) - hp(z), hp(lp(target - z)), atol=1e-4)
    # lam 0 -> identity; z already on target -> fixed point
    assert torch.equal(ws_c.lowpass_project(z, z0, eps, sigma, 0.0, 3.0), z)
    assert torch.allclose(ws_c.lowpass_project(target, z0, eps, sigma, 1.0, 3.0), target, atol=1e-5)


def test_lam_schedule():
    assert [ws_c.lam_schedule(k, 4) for k in range(5)] == [0.0, 1.0, 0.5, 0.0, 0.0]
    lam = [ws_c.lam_schedule(k, 18, 1.0) for k in range(1, 19)]
    assert lam[0] == 1.0 and lam[9] == 0.0 and all(a >= b for a, b in zip(lam, lam[1:]))

    assert np.allclose([ws_c.lam_schedule(k, 4, 1.0, 0.75) for k in range(1, 5)], [1.0, 2 / 3, 1 / 3, 0.0])


def test_lx2v4_sigmas():
    s = ws_c.lx2v4_sigmas(1.0)
    assert np.allclose(s[:4], [1.0, 0.910, 0.717, 0.024], atol=0.003) and s[-1] == 0.0  # native lx2v4 spacing
    for s0 in (0.3, 0.45, 0.6):
        s = ws_c.lx2v4_sigmas(s0)
        assert len(s) == 5 and s[0] == s0 and all(a > b for a, b in zip(s, s[1:]))


def test_run_meta_and_tag():
    assert ws_c.run_meta("uw_lx_s45_lp3_s7") == ("uw", "lx_s45_lp3", 7)
    assert ws_c.run_meta("tex_native_s0") == ("tex", "native", 0)
    j = {"preset": "full40", "cfg": 2.5, "s0": 0.3, "lp_sigma": 3.0}
    assert ws_c.tag(j) == "f40c25_s30_lp3"
    assert ws_c.tag({"preset": "lx2v4", "s0": 0.45, "lp_sigma": None}) == "lx_s45_none"
    assert ws_c.tag({"preset": "lx2v4", "s0": 0.7, "lp_sigma": 3.0, "lam_frac": 0.75}) == "lx_s70_lp3f75"


if __name__ == "__main__":
    for k, f in list(globals().items()):
        if k.startswith("test_"):
            f()
            print("ok", k)
