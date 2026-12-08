"""Unit tests for diffusion-time latent anchoring (Track A Prototype P)."""
from pathlib import Path
import sys
import unittest

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import latent_anchoring as la  # noqa: E402

H, W = 6, 10  # small latent grid


def r12_map():
    r = np.zeros((la.SLOTS, H, W), np.float32)
    r[:, 1:5, 2:7] = 1.0
    return r


def flow_scheduler(cls=la.AnchoredUniPCMultistepScheduler, steps=40):
    s = cls(num_train_timesteps=1000, beta_schedule="linear", solver_order=2, solver_type="bh2",
            prediction_type="flow_prediction", use_flow_sigmas=True, flow_shift=3.0, predict_x0=True,
            lower_order_final=True, final_sigmas_type="zero")
    s.set_timesteps(steps)
    return s


class SlotGridTest(unittest.TestCase):
    def test_frame_slots(self):
        self.assertEqual(la.frame_slot(0), 0)
        self.assertEqual([la.frame_slot(f) for f in (1, 4, 5, 44, 45, 48)], [1, 1, 2, 11, 12, 12])
        self.assertEqual(sum(len(la.slot_frames(s)) for s in range(la.SLOTS)), 49)

    def test_latent_region_any(self):
        px = np.zeros((49, 16, 24), bool)
        px[6, 9, 17] = True  # frame 6 -> slot 2, cell (1, 2)
        lat = la.latent_region(px)
        self.assertEqual(lat.shape, (13, 2, 3))
        self.assertEqual(lat.sum(), 1.0)
        self.assertEqual(lat[2, 1, 2], 1.0)


class ScheduleTest(unittest.TestCase):
    def test_shapes_and_slot_values(self):
        sched = la.prototype_p_forward(r12_map())
        lam = sched.lambdas(0, 40)
        self.assertEqual(set(lam), {"H", "A"})
        for v in lam.values():
            self.assertEqual(v.shape, (13, H, W))
        inside, outside = (2, 3), (0, 0)
        np.testing.assert_allclose(lam["H"][:, inside[0], inside[1]],
                                   [.85, .85, .85, .5, .15, 0, 0, 0, 0, 0, 0, 0, 0], atol=1e-6)
        np.testing.assert_allclose(lam["A"][:, inside[0], inside[1]],
                                   [0, 0, 0, 0, 0, 0, 0, 0, .15, .5, .85, .85, .85], atol=1e-6)
        np.testing.assert_allclose(lam["H"][:, outside[0], outside[1]], np.full(13, .85), atol=1e-6)
        np.testing.assert_allclose(lam["A"][:, outside[0], outside[1]], 0, atol=1e-6)
        # Slots 6-7 subject region free.
        self.assertEqual(float(lam["H"][6:8, 1:5, 2:7].max() + lam["A"][6:8, 1:5, 2:7].max()), 0.0)

    def test_gamma_gates_r3_only_by_default(self):
        sched = la.prototype_p_forward(r12_map())
        last = sched.lambdas(40, 40)
        np.testing.assert_allclose(last["H"][:, 0, 0], 0, atol=1e-6)  # R3 freed at the end
        self.assertAlmostEqual(float(last["H"][0, 2, 3]), .85)  # subject term not gated
        allg = la.prototype_p_forward(r12_map(), gamma_regions="all").lambdas(40, 40)
        self.assertEqual(float(allg["H"].max() + allg["A"].max()), 0.0)

    def test_max_lambda_scales(self):
        lam = la.prototype_p_forward(r12_map(), max_lambda=0.65).lambdas(0, 40)
        self.assertAlmostEqual(float(lam["H"].max()), 0.65, places=6)
        self.assertAlmostEqual(float(lam["H"][3, 2, 3]), 0.5 * 0.65 / 0.85, places=6)

    def test_sum_bounded(self):
        with self.assertRaises(ValueError):
            la.AnchorSchedule([la.AnchorTerm("H", np.ones(13), np.ones((13, 2, 2), np.float32), False),
                               la.AnchorTerm("A", np.ones(13), np.ones((13, 2, 2), np.float32), False)],
                              max_lambda=0.85)


class GammaTest(unittest.TestCase):
    def test_taper(self):
        n = 40
        g = [la.gamma(i, n, 0.2) for i in range(n + 1)]
        self.assertTrue(all(v == 1.0 for v in g[:33]))  # steps 0..32 (<= 80 %)
        self.assertAlmostEqual(g[36], 0.5)
        self.assertEqual(g[40], 0.0)
        self.assertTrue(all(a >= b for a, b in zip(g, g[1:])))
        self.assertAlmostEqual(la.gamma(28, 40, 0.3), 1.0)
        self.assertAlmostEqual(la.gamma(34, 40, 0.3), 0.5)
        self.assertEqual(la.gamma(40, 40, 0.0), 1.0)


class ProjectionTest(unittest.TestCase):
    def setUp(self):
        g = torch.Generator().manual_seed(0)
        shape = (1, 4, la.SLOTS, H, W)
        self.z, self.eps = torch.randn(shape, generator=g), torch.randn(shape, generator=g)
        self.anchors = {"H": torch.randn(shape, generator=g), "A": torch.randn(shape, generator=g)}

    def test_identity_when_zero(self):
        lam = {k: torch.zeros(la.SLOTS, H, W) for k in self.anchors}
        out = la.project(self.z, 0.4, self.eps, self.anchors, lam)
        self.assertTrue(torch.equal(out, self.z))

    def test_fixed_point_lambda_one(self):
        for k in ("H", "A"):
            lam = {k: torch.ones(la.SLOTS, H, W), ("A" if k == "H" else "H"): torch.zeros(la.SLOTS, H, W)}
            for s in (0.0, 0.3, 0.999):
                out = la.project(self.z, s, self.eps, self.anchors, lam)
                torch.testing.assert_close(out, (1 - s) * self.anchors[k] + s * self.eps, rtol=0, atol=1e-6)

    def test_sigma_one_is_noise(self):
        lam = {"H": torch.full((la.SLOTS, H, W), 0.5), "A": torch.zeros(la.SLOTS, H, W)}
        out = la.project(self.eps, 1.0, self.eps, self.anchors, lam)
        torch.testing.assert_close(out, self.eps)


class SchedulerTest(unittest.TestCase):
    def test_flow_parameterization(self):
        info = la.verify_flow_parameterization(flow_scheduler())
        self.assertEqual(info["num_sigmas"], 41)

    def test_unprojected_matches_parent(self):
        from diffusers import UniPCMultistepScheduler
        a, b = flow_scheduler(), flow_scheduler(UniPCMultistepScheduler)
        g = torch.Generator().manual_seed(1)
        x = torch.randn(1, 4, 3, H, W, generator=g)
        xa, xb = x.clone(), x.clone()
        for t in a.timesteps:
            v = torch.randn(x.shape, generator=g)
            xa = a.step(v, t, xa, return_dict=False)[0]
            xb = b.step(v, t, xb, return_dict=False)[0]
        self.assertTrue(torch.equal(xa, xb))

    def test_full_solver_fixed_point(self):
        """lambda_A = 1 everywhere, no gamma tail: every committed sample (corrector and predictor)
        equals (1 - s) z_A + s eps, through UniPC's multistep history."""
        steps = 20
        sched = flow_scheduler(steps=steps)
        g = torch.Generator().manual_seed(2)
        shape = (1, 4, la.SLOTS, H, W)
        eps, z_a = torch.randn(shape, generator=g), torch.randn(shape, generator=g)
        terms = [la.AnchorTerm("A", np.full(13, la.SPEC_MAX), np.ones((13, H, W), np.float32), False)]
        proj = la.LatentProjector(la.AnchorSchedule(terms, max_lambda=1.0, free_tail=0.0),
                                  {"A": z_a}, eps, steps)
        sched.projector = proj
        x = eps.clone()
        for t in sched.timesteps:
            x = sched.step(torch.randn(shape, generator=g), t, x, return_dict=False)[0]
            s = float(sched.sigmas[sched.step_index])
            torch.testing.assert_close(x, (1 - s) * z_a + s * eps, rtol=0, atol=1e-5)
        torch.testing.assert_close(x, z_a, rtol=0, atol=1e-5)
        self.assertTrue(any(r["kind"] == "corrector" for r in proj.trace))


if __name__ == "__main__":
    unittest.main()
