"""Diffusion-time source/target latent anchoring (Track A Prototype P) for Wan2.1-VACE.

Math (rectified flow, verified against diffusers 0.41 ``UniPCMultistepScheduler`` with
``use_flow_sigmas=True`` / ``prediction_type="flow_prediction"``: ``_sigma_to_alpha_sigma_t(s) =
(1 - s, s)``, sigmas run 1 -> 0 with ``flow_shift`` applied, ``x0 = z - s * v``), so a clean latent
z0 noised to level s with noise eps is ``z_s = (1 - s) z0 + s eps``. With ONE shared eps per run,
every committed sample z at level s is projected

    z <- (1 - lH - lA) z + lH ((1 - s) zH + s eps) + lA ((1 - s) zA + s eps)

where lH / lA are [13, h, w] maps (13 Wan2.1 latent slots x latent grid H/8 x W/8).

Schedules are sums of *terms*: (anchor, per-slot curve[13], region map[13, h, w], gamma-gated?).
Prototype P is three terms (R3 -> H, gated; R1+2 -> H forward taper; R1+2 -> A rise). Wave 3 Q
(async part clocks) adds one term per body part with a slot-shifted curve and a feathered part map;
round-trip / asymmetric schedules are just different curves. ``max_lambda`` rescales all curves
(spec values are written relative to SPEC_MAX = 0.85); ``free_tail`` is the gamma free-tail fraction.

Multistep interaction: UniPC's corrector at step i rebuilds the step-i sample from ``last_sample``
(the step i-1 input) and the model-output (x0) history, discarding whatever was written into the
latents after step i-1 except through the model's prediction. A plain callback_on_step_end
projection is therefore mostly overwritten. ``AnchoredUniPCMultistepScheduler`` instead projects
every sample the solver *commits to*: the corrector output at sigma_i (which becomes
``last_sample`` and the predictor base) and the predictor output at sigma_{i+1} (fed to the
model). The stored x0 history is computed from projected samples, so the solver state stays
self-consistent, and with lambda = 1 every sample is exactly the noised anchor.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import torch
from diffusers import UniPCMultistepScheduler

SLOTS = 13
SPEC_MAX = 0.85
VAE_STRIDE = 8

# Prototype P forward curves (absolute values at max_lambda = SPEC_MAX), slots 0..12.
P_FORWARD_H = np.array([0.85, 0.85, 0.85, 0.50, 0.15, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
P_FORWARD_A = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.15, 0.50, 0.85, 0.85, 0.85])
P_R3_H = np.full(SLOTS, SPEC_MAX)


def frame_slot(frame: int) -> int:
    """Wan2.1 latent slot of pixel frame (0 -> 0; 1-4 -> 1; ...; 45-48 -> 12)."""
    return 0 if frame == 0 else (frame - 1) // 4 + 1


def slot_frames(slot: int) -> list[int]:
    return [0] if slot == 0 else list(range(4 * slot - 3, 4 * slot + 1))


def gamma(step: int, num_steps: int, free_tail: float = 0.2) -> float:
    """Anchor gate for the sample at sigmas[step] (produced by ``step`` solver steps):
    1.0 through the first (1 - free_tail) of the steps, then linear to 0.0 at the last step."""
    if free_tail <= 0:
        return 1.0
    start = (1.0 - free_tail) * num_steps
    if step <= start:
        return 1.0
    return float(max(0.0, (num_steps - step) / (num_steps - start)))


def latent_region(mask_px: np.ndarray, reduce: str = "any") -> np.ndarray:
    """[49, H, W] bool pixel mask -> [13, H/8, W/8] float latent map ('any' or 'mean' per cell/slot)."""
    f, h, w = mask_px.shape
    if f != 49 or h % VAE_STRIDE or w % VAE_STRIDE:
        raise ValueError(f"expected [49, H, W] with H, W multiples of 8, got {mask_px.shape}")
    cells = mask_px.reshape(f, h // VAE_STRIDE, VAE_STRIDE, w // VAE_STRIDE, VAE_STRIDE).astype(np.float32)
    cells = cells.max(axis=(2, 4)) if reduce == "any" else cells.mean(axis=(2, 4))
    out = np.stack([cells[slot_frames(s)].max(0) if reduce == "any" else cells[slot_frames(s)].mean(0)
                    for s in range(SLOTS)])
    return out.astype(np.float32)


@dataclass
class AnchorTerm:
    anchor: str  # key into the anchor dict, e.g. "H" / "A"
    curve: np.ndarray  # [13] absolute lambda at max_lambda = SPEC_MAX
    region: np.ndarray  # [13, h, w] weights in [0, 1]
    gated: bool  # multiply by gamma(step)
    name: str = ""


@dataclass
class AnchorSchedule:
    terms: list[AnchorTerm]
    max_lambda: float = SPEC_MAX
    free_tail: float = 0.2
    _static: dict = field(default_factory=dict, init=False, repr=False)
    _gated: dict = field(default_factory=dict, init=False, repr=False)

    def __post_init__(self):
        scale = self.max_lambda / SPEC_MAX
        for t in self.terms:
            if t.curve.shape != (SLOTS,) or t.region.ndim != 3 or t.region.shape[0] != SLOTS:
                raise ValueError(f"term {t.name}: curve {t.curve.shape}, region {t.region.shape}")
            m = scale * t.curve[:, None, None] * t.region
            bucket = self._gated if t.gated else self._static
            bucket[t.anchor] = bucket.get(t.anchor, 0) + m
        for k in self.anchors:
            self._static.setdefault(k, np.zeros_like(self.terms[0].region))
            self._gated.setdefault(k, np.zeros_like(self.terms[0].region))
        total = sum(self._static[k] + self._gated[k] for k in self.anchors)
        if total.max() > 1 + 1e-6 or min(v.min() for v in (*self._static.values(), *self._gated.values())) < 0:
            raise ValueError("lambda maps must be >= 0 and sum to <= 1 per latent cell")

    @property
    def anchors(self) -> list[str]:
        return sorted({t.anchor for t in self.terms})

    def lambdas(self, step: int, num_steps: int) -> dict[str, np.ndarray]:
        g = gamma(step, num_steps, self.free_tail)
        return {k: self._static[k] + g * self._gated[k] for k in self.anchors}

    def slot_profile(self, step: int = 0, num_steps: int = 1) -> dict[str, list[float]]:
        """Max lambda per slot (diagnostics / plotting)."""
        return {k: [round(float(v[s].max()), 4) for s in range(SLOTS)]
                for k, v in self.lambdas(step, num_steps).items()}


def prototype_p_forward(r12: np.ndarray, max_lambda: float = SPEC_MAX, free_tail: float = 0.2,
                        gamma_regions: str = "r3") -> AnchorSchedule:
    """Prototype P (forward): R3 -> H at 0.85 * gamma on all slots; R1+2 -> H taper / A rise.

    ``gamma_regions='r3'`` is the spec (only the Region-3 term is gamma-gated); ``'all'`` also
    gates the subject terms so the final free_tail of steps is unanchored everywhere."""
    r12 = r12.astype(np.float32)
    r3 = 1.0 - r12
    gate_subject = gamma_regions == "all"
    return AnchorSchedule([
        AnchorTerm("H", P_R3_H.copy(), r3, True, "r3_bg"),
        AnchorTerm("H", P_FORWARD_H.copy(), r12, gate_subject, "r12_human"),
        AnchorTerm("A", P_FORWARD_A.copy(), r12, gate_subject, "r12_animal"),
    ], max_lambda=max_lambda, free_tail=free_tail)


def noised(z0: torch.Tensor, eps: torch.Tensor, sigma: float) -> torch.Tensor:
    return (1.0 - sigma) * z0 + sigma * eps


def project(z: torch.Tensor, sigma: float, eps: torch.Tensor, anchors: dict[str, torch.Tensor],
            lambdas: dict[str, torch.Tensor]) -> torch.Tensor:
    """z <- (1 - sum l) z + sum_k l_k ((1 - s) z_k + s eps). Latents [B, C, T, h, w]; lambdas
    broadcastable ([T, h, w] or [1, 1, T, h, w])."""
    keep = torch.ones((), dtype=z.dtype, device=z.device)
    mix = torch.zeros_like(z)
    for k, lam in lambdas.items():
        lam = lam.to(device=z.device, dtype=z.dtype)
        if lam.ndim == 3:
            lam = lam[None, None]
        keep = keep - lam
        mix = mix + lam * noised(anchors[k].to(z), eps.to(z), sigma)
    return keep * z + mix


class LatentProjector:
    """Callable used by the scheduler: project(sample, step_index) with sigma = sigmas[step_index]."""

    def __init__(self, schedule: AnchorSchedule, anchors: dict[str, torch.Tensor], eps: torch.Tensor,
                 num_steps: int):
        self.schedule, self.anchors, self.eps, self.num_steps = schedule, anchors, eps, num_steps
        self._cache: dict[int, dict[str, torch.Tensor]] = {}
        self.trace: list[dict] = []

    def lambdas(self, step: int, device) -> dict[str, torch.Tensor]:
        if step not in self._cache:
            self._cache[step] = {k: torch.from_numpy(v).to(device)
                                 for k, v in self.schedule.lambdas(step, self.num_steps).items()}
        return self._cache[step]

    def __call__(self, sample: torch.Tensor, step: int, sigma: float, kind: str) -> torch.Tensor:
        lam = self.lambdas(step, sample.device)
        out = project(sample, sigma, self.eps, self.anchors, lam)
        d = (out - sample).float()
        self.trace.append({"step": step, "sigma": round(float(sigma), 5), "kind": kind,
                           "gamma": gamma(step, self.num_steps, self.schedule.free_tail),
                           "delta_rms": round(float(d.pow(2).mean().sqrt()), 5)})
        return out


class AnchoredUniPCMultistepScheduler(UniPCMultistepScheduler):
    """UniPC that projects every committed sample (corrector output at sigma_i, predictor output at
    sigma_{i+1}). With ``projector = None`` it is bit-identical to the parent."""

    projector = None

    def multistep_uni_c_bh_update(self, *args, **kwargs):
        x = super().multistep_uni_c_bh_update(*args, **kwargs)
        if self.projector is not None:
            i = self.step_index
            x = self.projector(x, i, float(self.sigmas[i]), "corrector")
        return x

    def step(self, model_output, timestep, sample, return_dict: bool = True):
        out = super().step(model_output, timestep, sample, return_dict=False)[0]
        if self.projector is not None:
            i = self.step_index  # already advanced: out lives at sigmas[i]
            out = self.projector(out, i, float(self.sigmas[i]), "predictor")
        if not return_dict:
            return (out,)
        from diffusers.schedulers.scheduling_utils import SchedulerOutput
        return SchedulerOutput(prev_sample=out)


def verify_flow_parameterization(scheduler) -> dict:
    """Assert the installed scheduler uses z_s = (1 - s) z0 + s eps with sigmas 1 -> 0."""
    cfg = scheduler.config
    if not (cfg.use_flow_sigmas and cfg.prediction_type == "flow_prediction" and cfg.predict_x0):
        raise RuntimeError(f"unexpected scheduler parameterization: {dict(cfg)}")
    s = torch.tensor(0.37)
    a, b = scheduler._sigma_to_alpha_sigma_t(s)
    if abs(float(a) - 0.63) > 1e-6 or abs(float(b) - 0.37) > 1e-6:
        raise RuntimeError("alpha_t != 1 - sigma or sigma_t != sigma")
    sig = scheduler.sigmas.float()
    if not (sig[0] > 0.999 and float(sig[-1]) == 0.0 and bool((sig[1:] <= sig[:-1]).all())):
        raise RuntimeError("sigmas are not monotone 1 -> 0")
    return {"class": type(scheduler).__name__, "flow_shift": cfg.flow_shift, "solver_order": cfg.solver_order,
            "solver_type": cfg.solver_type, "corrector_disabled_steps": list(cfg.disable_corrector),
            "sigma_first": round(float(sig[0]), 6), "sigma_last_nonzero": round(float(sig[-2]), 6),
            "num_sigmas": len(sig)}


def install_cross_attention_blend(pipe, weights):  # pragma: no cover - Wave 3 hook (J)
    """Hook point for J: per-block A(s) = (1 - w(s)) Attn(Q, K_h, V_h) + w(s) Attn(Q, K_a, V_a) per
    latent slot. Install custom attn2 processors on ``pipe.transformer.blocks[*].attn2`` here."""
    raise NotImplementedError("cross-attention output blending (J) is a Wave 3 extension")
