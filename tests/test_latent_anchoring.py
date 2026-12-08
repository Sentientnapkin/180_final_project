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

    def test_long_clip_slot_grid(self):
        px = np.zeros((81, 16, 24), bool)
        px[80, 9, 17] = True
        self.assertEqual(la.latent_slots(81), 21)
        self.assertEqual(la.slot_frames(20), [77, 78, 79, 80])
        latent = la.latent_region(px)
        self.assertEqual(latent.shape, (21, 2, 3))
        self.assertEqual(latent.sum(), 1)
        self.assertEqual(latent[20, 1, 2], 1)
        with self.assertRaises(ValueError):
            la.latent_region(px[:-1])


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

    def test_endpoints_and_region_three_are_only_anchor_regions(self):
        for slots in (13, 21):
            with self.subTest(slots=slots):
                r12 = np.ones((slots, 3, 3), np.float32)
                r12[:, 0, 0] = 0
                schedule = la.endpoint_background_schedule(r12, max_lambda=0.8)
                self.assertEqual(schedule.anchors, ["H"])
                for step in (0, 32, 40):
                    human = schedule.lambdas(step, 40)["H"]
                    np.testing.assert_allclose(human[[0, 1, -2, -1]], 0.8)
                    np.testing.assert_allclose(human[:, 0, 0], 0.8)
                    np.testing.assert_array_equal(human[2:-2, 1:, :], 0)
                    self.assertEqual(len(schedule.slot_profile(step, 40)["H"]), slots)

    def test_endpoint_weights_free_slot_eleven(self):
        r12 = np.ones((13, 3, 3), np.float32)
        r12[:, 0, 0] = 0
        w = [1, 1] + [0] * 9 + [0.5, 1]
        human = la.endpoint_background_schedule(r12, max_lambda=0.8, endpoint_weights=w).lambdas(0, 40)["H"]
        np.testing.assert_allclose(human[[0, 1, 12], 1:, :], 0.8)
        np.testing.assert_allclose(human[11, 1:, :], 0.4)
        np.testing.assert_allclose(human[:, 0, 0], 0.8)  # Region 3 stays anchored everywhere
        with self.assertRaises(ValueError):
            la.endpoint_background_schedule(r12, endpoint_weights=[1] * 12)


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



def part_maps(h=H, w=W, bands=((1, 2), (2, 4), (4, 5))):
    """Head (top rows), torso (middle), legs (bottom) inside the r12 columns, [13, h, w]."""
    parts = {k: np.zeros((la.SLOTS, h, w), np.float32) for k in ("head", "torso", "legs")}
    for k, (a, b) in zip(("head", "torso", "legs"), bands):
        parts[k][:, a:b, 2:7] = 1
    return parts


class RoundTripClockTest(unittest.TestCase):
    def test_spec_curves(self):
        np.testing.assert_allclose(la.P_RT_H[[0, 1, 11, 12]], 0.85)
        np.testing.assert_allclose(la.P_RT_H[2:11], 0)
        np.testing.assert_allclose(la.P_RT_A[5:8], 0.85)
        self.assertEqual(int((la.P_RT_A > 0).sum()), 3)
        np.testing.assert_allclose(la.P_ASYM_A[4:7], 0.85)
        self.assertEqual(int((la.P_ASYM_A > 0).sum()), 3)

    def test_shift_curve(self):
        c = la.P_RT_A
        np.testing.assert_allclose(np.nonzero(la.shift_curve(c, -1))[0], [4, 5, 6])  # head: early
        np.testing.assert_allclose(np.nonzero(la.shift_curve(c, 1))[0], [6, 7, 8])  # legs: late
        np.testing.assert_allclose(la.shift_curve(la.P_RT_H, 1)[[0, 1, 2, 12]], 0.85)  # edge clamp

    def test_no_parts_equals_prototype_p(self):
        r = r12_map()
        a = la.clock_schedule(r, la.P_FORWARD_H, la.P_FORWARD_A)
        b = la.prototype_p_forward(r)
        for step in (0, 35, 40):
            la_, lb = a.lambdas(step, 40), b.lambdas(step, 40)
            for k in ("H", "A"):
                np.testing.assert_allclose(la_[k], lb[k], atol=1e-6)

    def test_free_mode_hard(self):
        self.assertEqual(la.gamma(40, 40, 0.3, "hard"), 0.0)
        self.assertEqual(la.gamma(28, 40, 0.3, "hard"), 1.0)
        self.assertEqual(la.gamma(29, 40, 0.3, "hard"), 0.0)
        s = la.clock_schedule(r12_map(), la.P_RT_H, la.P_RT_A, max_lambda=0.65, free_tail=0.3,
                              gamma_regions="all", free_mode="hard")
        self.assertAlmostEqual(float(s.lambdas(0, 40)["A"].max()), 0.65, places=5)
        self.assertEqual(float(s.lambdas(35, 40)["A"].max()), 0.0)
        self.assertEqual(float(s.lambdas(35, 40)["H"].max()), 0.0)


class PartClockTest(unittest.TestCase):
    def setUp(self):
        # Taller grid so feathering (sigma 1.5) leaves distinct part cores: head rows 1-5, torso 6-12, legs 13-18.
        self.r = np.zeros((la.SLOTS, 20, 10), np.float32)
        self.r[:, 0:20, 1:9] = 1
        parts = part_maps(20, 10, ((1, 6), (6, 13), (13, 19)))
        self.s = la.clock_schedule(self.r, la.P_RT_H, la.P_RT_A, parts, parts, la.Q_OFFSETS)
        self.lam = self.s.lambdas(0, 40)

    def core(self, key, rows):
        return np.array([self.lam[key][s, rows, 3:6].mean() for s in range(la.SLOTS)])

    def test_staggered_head_torso_legs(self):
        head, torso, legs = self.core("A", 3), self.core("A", 9), self.core("A", 16)
        first = [int(np.argmax(c > 0.4)) for c in (head, torso, legs)]
        self.assertEqual(first, sorted(first))
        self.assertLess(first[0], first[2])  # head adopts the animal before the legs
        hh, hl = self.core("H", 3), self.core("H", 16)
        self.assertLess(hh[1], hl[1])  # head releases the human anchor first (slot 1)
        self.assertGreater(hh[10], hl[10])  # and re-adopts it first on the way back

    def test_bounds(self):
        total = self.lam["H"] + self.lam["A"]
        self.assertLessEqual(float(total.max()), 1.0 + 1e-6)
        self.assertGreaterEqual(min(float(v.min()) for v in self.lam.values()), 0.0)
        np.testing.assert_allclose(self.lam["H"][:, 0, 0], 0.85)  # R3 (column 0) untouched by Q

    def test_feather_partition(self):
        w = la.part_weights(part_maps())
        self.assertLessEqual(float(sum(w.values()).max()), 1.0 + 1e-6)
        self.assertGreater(float(w["head"][0, 2, 4]), 0.0)  # feathered across the head/torso seam

    def test_pixel_part_masks(self):
        f, h, w = 49, 40, 64
        head, torso, limbs = (np.zeros((f, h, w), bool) for _ in range(3))
        head[:, 2:6, 30:36] = True
        torso[:, 6:22, 28:38] = True
        limbs[:, 12:18, 38:42] = True  # arm (above hip)
        limbs[:, 22:38, 29:37] = True  # legs
        rp = la.runner_part_masks(head, torso, limbs)
        self.assertTrue(rp["legs"][0, 30, 32] and not rp["legs"][0, 14, 40])
        self.assertTrue(rp["torso"][0, 14, 40])  # arm rides the torso clock
        bad_head = np.zeros_like(head)
        bad_head[:, 1:3, 0:3] = True  # mis-tracked object far from the body
        self.assertTrue(la.runner_part_masks(bad_head, torso, limbs)["head"][0, 6, 30])
        fg = np.zeros((f, h, w), bool)
        fg[:, 10:30, 10:50] = True
        ap = la.animal_part_masks(fg, "right")
        self.assertTrue(ap["head"][0, 12, 48] and ap["legs"][0, 29, 12] and ap["torso"][0, 15, 20])
        self.assertTrue(la.animal_part_masks(fg, "left")["head"][0, 12, 11])


class CrossAttnBlendTest(unittest.TestCase):
    def test_slot_weights(self):
        w = la.slot_blend_weights(la.P_RT_H, la.P_RT_A)
        np.testing.assert_allclose(w, [0, 0, .25, .5, .75, 1, 1, 1, .75, .5, .25, 0, 0], atol=1e-6)

    def test_processor_blends_per_slot(self):
        from diffusers.models.transformers.transformer_wan import WanAttention, WanAttnProcessor
        torch.manual_seed(0)
        attn = WanAttention(dim=32, heads=2, dim_head=16, cross_attention_dim_head=16,
                            processor=WanAttnProcessor()).eval()
        base = attn.processor
        L, per_slot = 5, 4
        w = np.linspace(0, 1, la.SLOTS)
        proc = la.CrossAttnBlendProcessor(base, w, text_len=L)
        x = torch.randn(1, la.SLOTS * per_slot, 32)
        e_h, e_a = torch.randn(1, L, 32), torch.randn(1, L, 32)
        with torch.no_grad():
            out = proc(attn, x, torch.cat([e_h, e_a], 1))
            o_h, o_a = base(attn, x, e_h), base(attn, x, e_a)
            same = proc(attn, x, torch.cat([e_h, e_h], 1))
            passthrough = proc(attn, x, e_h)
        wt = torch.tensor(w, dtype=torch.float32).repeat_interleave(per_slot)[None, :, None]
        torch.testing.assert_close(out, (1 - wt) * o_h + wt * o_a, rtol=1e-5, atol=1e-5)
        torch.testing.assert_close(out[:, :per_slot], o_h[:, :per_slot])
        torch.testing.assert_close(out[:, -per_slot:], o_a[:, -per_slot:])
        torch.testing.assert_close(same, o_h)
        torch.testing.assert_close(passthrough, o_h)
        self.assertEqual(proc.calls, 1)

    def test_j3_schedule_has_two_intermediate_peaks_and_normalized_weights(self):
        for slots in (13, 21):
            with self.subTest(slots=slots):
                w = la.three_way_slot_weights(slots)
                self.assertEqual(w.shape, (slots, 3))
                np.testing.assert_allclose(w.sum(axis=1), 1.0, atol=1e-6)
                np.testing.assert_allclose(w, w[::-1], atol=1e-6)
                np.testing.assert_array_equal(w[[0, -1]], [[1, 0, 0], [1, 0, 0]])
                np.testing.assert_array_equal(w[slots // 2], [0, 0, 1])
                for half in (w[:slots // 2], w[slots // 2 + 1:]):
                    self.assertGreater(np.count_nonzero(half[:, 1] > 0.1), 1)
                    self.assertGreater(half[:, 1].max(), 0.5)

    def test_j3_processor_matches_separate_attentions_and_cfg_shortcut(self):
        from diffusers.models.transformers.transformer_wan import WanAttention, WanAttnProcessor
        torch.manual_seed(3)
        base = WanAttnProcessor()
        attn = WanAttention(dim=32, heads=2, dim_head=16, cross_attention_dim_head=16, processor=base).eval()
        slots, per_slot, text_len = 21, 2, 5
        weights = la.three_way_slot_weights(slots)
        proc = la.CrossAttnBlendProcessor(base, weights, text_len=text_len)
        queries = torch.randn(1, slots * per_slot, 32)
        prompts = [torch.randn(1, text_len, 32) for _ in range(3)]
        with torch.no_grad():
            mixed = proc(attn, queries, torch.cat(prompts, dim=1))
            negative = proc(attn, queries, torch.cat([prompts[0]] * 3, dim=1))
            reference = [base(attn, queries, prompt) for prompt in prompts]
        token_weights = torch.tensor(weights).repeat_interleave(per_slot, dim=0)
        expected = sum(token_weights[None, :, i, None] * value for i, value in enumerate(reference))
        torch.testing.assert_close(mixed, expected)
        torch.testing.assert_close(negative, reference[0])
        self.assertEqual(proc.calls, 1)


class TestHeroResize(unittest.TestCase):
    def test_resize_frames_keeps_kinds_and_latent_grid(self):
        from run_vace_anchored import resize_frames
        mask = np.zeros((49, 480, 832), np.uint8)
        mask[:, 100:300, 200:500] = 255
        r2 = mask == 255
        rgb = np.full((49, 480, 832, 3), 90, np.uint8)
        m720, r720 = resize_frames(mask, (1280, 720), "mask"), resize_frames(r2, (1280, 720), "mask")
        v720 = resize_frames(rgb, (1280, 720), "rgb")
        self.assertEqual(m720.shape, (49, 720, 1280))
        self.assertEqual(v720.shape, (49, 720, 1280, 3))
        self.assertEqual(r720.dtype, bool)
        self.assertEqual(set(np.unique(m720).tolist()), {0, 255})
        np.testing.assert_array_equal(m720 == 255, r720)
        self.assertAlmostEqual(float(r720.mean()), float(r2.mean()), places=2)
        self.assertEqual(la.latent_region(r720).shape, (la.SLOTS, 90, 160))
        self.assertIs(resize_frames(rgb, (832, 480), "rgb"), rgb)


class J3SpecAndOverrideTest(unittest.TestCase):
    def test_j3_thirteen_slot_bells_follow_spec(self):
        w = la.three_way_slot_weights(13)
        h, m, a = w.T
        self.assertTrue(np.all(np.diff(h[1:6]) < 0))  # w_h ramps down over slots 1-5
        self.assertEqual(h[5], 0)
        self.assertTrue(np.all(m[[2, 3, 4, 5, 7, 8, 9, 10]] > 0.25))  # w_m peaks 2-5 and 7-10
        self.assertTrue(np.all(a[[5, 6, 7]] > 0.5) and np.all(a[:5] == 0))  # w_a peaks 5-7
        self.assertTrue(np.all(np.abs(np.diff(w, axis=0)) <= 0.65))  # wide, overlapping, no hard switch

    def test_j3_twenty_one_slots_are_auto_scaled(self):
        w13, w21 = la.three_way_slot_weights(13), la.three_way_slot_weights(21)
        np.testing.assert_allclose(w21[::5], w13[::3], atol=1e-6)  # shared positions 0, 3, 6, 9, 12
        self.assertLess(np.abs(np.diff(w21, axis=0)).max(), np.abs(np.diff(w13, axis=0)).max())

    def test_weight_override_inline_file_resample_and_validation(self):
        import json
        import tempfile
        rows = [[1, 0, 0], [0.5, 0.5, 0], [0, 0, 2]]
        w = la.load_slot_weights(json.dumps(rows), 3, 3)
        np.testing.assert_allclose(w[2], [0, 0, 1])
        w21 = la.load_slot_weights(json.dumps({"weights": la.three_way_slot_weights(13).tolist()}), 21, 3)
        self.assertEqual(w21.shape, (21, 3))
        np.testing.assert_allclose(w21.sum(1), 1, atol=1e-6)
        with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as fh:
            json.dump([0.0, 0.5, 1.0], fh)
        np.testing.assert_allclose(la.load_slot_weights(fh.name, 3, 2), [[1, 0], [0.5, 0.5], [0, 1]])
        Path(fh.name).unlink()
        for bad in ("[[1, 0], [0, 1]]", "[[1, -1, 1], [0, 0, 1]]", "[[0, 0, 0], [1, 0, 0]]"):
            with self.assertRaises(ValueError):
                la.load_slot_weights(bad, 13, 3)


class RunnerSlotGeneralizationTest(unittest.TestCase):
    def args(self, **kw):
        import argparse
        base = dict(xattn_blend="j3", xattn_weights=None, schedule="p_endpoints", max_lambda=0.85, free_tail=0.0,
                    gamma_regions="r3", free_mode="ramp", part_clocks="none")
        base.update(kw)
        return argparse.Namespace(**base)

    def test_attention_weights_per_slot_count_and_override(self):
        import run_vace_anchored as rv
        for slots in (13, 21):
            self.assertEqual(rv.attention_weights(self.args(), slots).shape, (slots, 3))
            two = rv.attention_weights(self.args(xattn_blend="j", schedule="p_roundtrip"), slots)
            self.assertEqual(two.shape, (slots,))
        override = rv.attention_weights(self.args(xattn_weights="[[1,0,0],[0,1,0],[0,0,1]]"), 21)
        np.testing.assert_allclose(override[10], [0, 1, 0], atol=1e-6)

    def test_schedules_cover_21_slots(self):
        import run_vace_anchored as rv
        r2 = np.zeros((81, 16, 24), bool)
        r2[:, 4:12, 8:16] = True
        for schedule in ("p_forward", "p_roundtrip", "p_roundtrip_asym", "p_endpoints"):
            with self.subTest(schedule=schedule):
                sched, _ = rv.build_schedule(self.args(schedule=schedule, free_tail=0.2), None, {}, r2)
                prof = sched.slot_profile(0, 40)
                self.assertTrue(all(len(v) == 21 for v in prof.values()))
        sched, _ = rv.build_schedule(self.args(), None, {}, r2)
        lam = sched.lambdas(0, 40)["H"]
        self.assertEqual(lam[2:-2, :, 1].max(), 0)  # subject (R1+2) cells free on transition slots
        np.testing.assert_allclose(lam[2:-2, :, [0, 2]], 0.85)  # Region 3 anchored on every slot
        np.testing.assert_allclose(lam[[0, 1, 19, 20]], 0.85)

    def test_p_mode_bg_end_is_endpoint_schedule(self):
        import run_vace_anchored as rv
        args = rv.build_parser().parse_args(["--bundle", "b.npz", "--regions", "r.npz", "--gpu", "4",
                                             "--out_mp4", "/tmp/x.mp4", "--p_mode", "bg_end"])
        self.assertEqual(args.p_mode, "bg_end")
        self.assertEqual(args.schedule, "p_forward")  # main() maps bg_end -> p_endpoints


if __name__ == "__main__":
    unittest.main()
