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
# Wave 3 round trip (runner -> lion -> runner): runner strong 0-1 & 11-12, lion strong 5-7, free 2-4 & 8-10.
P_RT_H = np.array([0.85, 0.85, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.85, 0.85])
P_RT_A = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.85, 0.85, 0.85, 0.0, 0.0, 0.0, 0.0, 0.0])
# Asymmetric round trip: lion peak earlier at 4-6, longer return leg 7-10.
P_ASYM_H = P_RT_H.copy()
P_ASYM_A = np.array([0.0, 0.0, 0.0, 0.0, 0.85, 0.85, 0.85, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
CURVES = {"p_forward": (P_FORWARD_H, P_FORWARD_A), "p_roundtrip": (P_RT_H, P_RT_A),
          "p_roundtrip_asym": (P_ASYM_H, P_ASYM_A)}
# Q async part clocks: slot offset per body part (negative = earlier). The head releases the human
# anchor and adopts the animal anchor one slot early (and on the way back releases the animal and
# re-adopts the human one slot early); torso on the base clock; legs one slot late.
Q_OFFSETS = {"head": -1, "torso": 0, "legs": 1}
Q_FEATHER_SIGMA = 1.5  # latent px


def frame_slot(frame: int) -> int:
    """Wan2.1 latent slot of pixel frame (0 -> 0; 1-4 -> 1; ...; 45-48 -> 12)."""
    return 0 if frame == 0 else (frame - 1) // 4 + 1


def slot_frames(slot: int) -> list[int]:
    return [0] if slot == 0 else list(range(4 * slot - 3, 4 * slot + 1))


def latent_slots(frames: int) -> int:
    """Number of Wan latent slots for a clip with temporal stride four."""
    if frames < 1 or (frames - 1) % 4:
        raise ValueError(f"Wan expects 4n+1 frames, got {frames}")
    return (frames - 1) // 4 + 1


def gamma(step: int, num_steps: int, free_tail: float = 0.2, mode: str = "ramp") -> float:
    """Anchor gate for the sample at sigmas[step] (produced by ``step`` solver steps):
    1.0 through the first (1 - free_tail) of the steps, then ``ramp``: linear to 0.0 at the last
    step, or ``hard``: 0.0 (the final free_tail of the steps is completely unanchored)."""
    if free_tail <= 0:
        return 1.0
    start = (1.0 - free_tail) * num_steps
    if step <= start:
        return 1.0
    if mode == "hard":
        return 0.0
    return float(max(0.0, (num_steps - step) / (num_steps - start)))


def shift_curve(curve: np.ndarray, offset: int) -> np.ndarray:
    """Shift a clock with edge clamping (offset -1 is one slot earlier)."""
    idx = np.clip(np.arange(len(curve)) - offset, 0, len(curve) - 1)
    return np.asarray(curve, np.float32)[idx]


def feather(maps: np.ndarray, sigma: float = Q_FEATHER_SIGMA) -> np.ndarray:
    """Gaussian feather [13, h, w] maps spatially (sigma in latent px; slots are independent)."""
    from scipy.ndimage import gaussian_filter
    return np.clip(gaussian_filter(maps.astype(np.float32), sigma=(0, sigma, sigma), mode="nearest"), 0, 1)


def part_weights(parts: dict[str, np.ndarray], sigma: float = Q_FEATHER_SIGMA) -> dict[str, np.ndarray]:
    """Feathered part maps normalized to a soft partition (sum over parts <= 1 per cell)."""
    f = {k: feather(v, sigma) for k, v in parts.items()}
    total = sum(f.values())
    scale = 1.0 / np.maximum(total, 1.0)
    return {k: v * scale for k, v in f.items()}


def runner_part_masks(head: np.ndarray, torso: np.ndarray, limbs: np.ndarray) -> dict[str, np.ndarray]:
    """SAM 2 head / torso / limbs [49, H, W] -> head, torso (incl. arms), legs. Limb pixels below the
    hip line are legs; limb pixels above it are arms and ride the torso clock. Hip = min(95th-percentile
    torso row, 55% of the body height) so a torso mask that runs down to the feet (road clip) still splits. A head mask that does not touch the dilated torso (a mis-tracked object, as on the road
    clip) is replaced by the top 15% of the runner silhouette."""
    import cv2
    out = {k: np.zeros_like(head) for k in ("head", "torso", "legs")}
    rows = np.arange(head.shape[1])[:, None]
    for f in range(head.shape[0]):
        hd = head[f]
        t_dil = cv2.dilate(torso[f].astype(np.uint8), np.ones((15, 15), np.uint8)).astype(bool)
        if not (hd & t_dil).any() and torso[f].any():
            body = torso[f] | limbs[f]
            ys = np.where(body)[0]
            hd = body & (rows < ys.min() + 0.15 * (ys.max() - ys.min()))
        body = torso[f] | limbs[f]
        ty, by = np.where(torso[f])[0], np.where(body)[0]
        hip = head.shape[1]
        if len(by):
            hip = by.min() + 0.55 * (by.max() - by.min())
            if len(ty):
                hip = min(hip, np.percentile(ty, 95))
        legs = body & (rows >= hip) & ~hd
        out["head"][f] = hd
        out["legs"][f] = legs
        out["torso"][f] = (torso[f] | limbs[f]) & ~legs & ~hd
    return out


def animal_part_masks(fg: np.ndarray, facing: str = "right", head_front: float = 0.28,
                      head_low: float = 0.65, belly: float = 0.60) -> dict[str, np.ndarray]:
    """Animal silhouette [49, H, W] -> head / torso / legs by geometric correspondence in its bbox
    (the animal anchor has no part masks): head = front ``head_front`` of the bbox width above
    ``head_low`` of its height; legs = below the ``belly`` line (outside the head); torso = rest."""
    out = {k: np.zeros_like(fg) for k in ("head", "torso", "legs")}
    for f in range(fg.shape[0]):
        ys, xs = np.where(fg[f])
        if not len(ys):
            continue
        x0, x1, y0, y1 = xs.min(), xs.max(), ys.min(), ys.max()
        u = (np.arange(fg.shape[2]) - x0) / max(x1 - x0, 1)
        if facing == "left":
            u = 1.0 - u
        v = (np.arange(fg.shape[1]) - y0) / max(y1 - y0, 1)
        head = fg[f] & (u[None, :] >= 1 - head_front) & (v[:, None] <= head_low)
        legs = fg[f] & (v[:, None] > belly) & ~head
        out["head"][f], out["legs"][f], out["torso"][f] = head, legs, fg[f] & ~head & ~legs
    return out


def slot_blend_weights(h_curve: np.ndarray, a_curve: np.ndarray) -> np.ndarray:
    """J weight w(s) from the P subject clock: lion share a / (h + a) on anchored slots, linearly
    interpolated across the free (zero-lambda) slots; 0 = human text, 1 = animal text."""
    h, a = np.asarray(h_curve, np.float64), np.asarray(a_curve, np.float64)
    known = (h + a) > 0
    if not known.any():
        raise ValueError("clock has no anchored slot")
    s = np.arange(len(h))
    share = np.where(known, a / np.where(known, h + a, 1), 0)
    return np.interp(s, s[known], share[known]).astype(np.float32)


def _smoothstep(x):
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3.0 - 2.0 * x)


# J-3way bells in 13-slot units of distance from the nearest clip end (0 = slot 0 / 12, 6 = midpoint):
# human plateau to 1 then ramps down to 0 at 5; intermediate is a compact smooth bump on (1, 6)
# peaking around 3-4; animal rises from 4 to a plateau at 6. Normalized, 13 slots give
# w_h ramping down over slots 1-5 (and back up 7-11), w_m peaking 2-5 and 7-10, w_a peaking 5-7.
J3_HUMAN_RAMP = (1.0, 5.0)
J3_MID_BUMP = (3.5, 2.5)  # center, half-width
J3_ANIMAL_RAMP = (4.0, 6.0)


def three_way_slot_weights(slots: int) -> np.ndarray:
    """[slots, 3] (human, intermediate, animal) attention weights for a round trip, rows sum to 1.
    Defined on the 13-slot (49 f) clock and sampled at ``linspace(0, 12, slots)`` so 21 slots (81 f)
    get the same wide, smooth, overlapping bells auto-scaled to the longer clip."""
    if slots < 5:
        raise ValueError("three-way blending needs at least five latent slots")
    position = np.linspace(0.0, SLOTS - 1.0, slots)
    d = np.minimum(position, position[::-1])
    (h0, h1), (mc, mw), (a0, a1) = J3_HUMAN_RAMP, J3_MID_BUMP, J3_ANIMAL_RAMP
    human = 1.0 - _smoothstep((d - h0) / (h1 - h0))
    intermediate = _smoothstep(1.0 - np.abs(d - mc) / mw)
    animal = _smoothstep((d - a0) / (a1 - a0))
    weights = np.stack([human, intermediate, animal], axis=1)
    return (weights / weights.sum(axis=1, keepdims=True)).astype(np.float32)


def load_slot_weights(spec, slots: int, conditions: int) -> np.ndarray:
    """Attention-weight override: a JSON file path or inline JSON. Accepts a list of per-slot rows
    ([w_h, w_a] or [w_h, w_m, w_a]), a list of scalars (2-way animal share), or {"weights": rows}.
    Rows given for a different slot count (e.g. a 13-slot table for 21 slots) are linearly
    resampled; rows are renormalized to sum to 1 and validated."""
    import json
    from pathlib import Path
    text = str(spec).strip()
    data = json.loads(text if text[:1] in "[{" else Path(text).read_text())
    if isinstance(data, dict):
        data = data["weights"]
    w = np.asarray(data, np.float64)
    if w.ndim == 1:
        w = np.stack([1.0 - w, w], axis=1)
    if w.ndim != 2 or w.shape[1] != conditions or len(w) < 2:
        raise ValueError(f"expected rows of {conditions} weights, got shape {w.shape}")
    if not np.isfinite(w).all() or (w < 0).any():
        raise ValueError("weights must be finite and >= 0")
    if len(w) != slots:
        src = np.linspace(0.0, 1.0, len(w))
        dst = np.linspace(0.0, 1.0, slots)
        w = np.stack([np.interp(dst, src, w[:, i]) for i in range(conditions)], axis=1)
    total = w.sum(axis=1, keepdims=True)
    if (total <= 0).any():
        raise ValueError("every slot needs a positive weight")
    return (w / total).astype(np.float32)


def latent_region(mask_px: np.ndarray, reduce: str = "any") -> np.ndarray:
    """Pixel masks to latent maps with 'any' or 'mean' pooling per cell and slot."""
    f, h, w = mask_px.shape
    slots = latent_slots(f)
    if h % VAE_STRIDE or w % VAE_STRIDE:
        raise ValueError(f"expected H, W multiples of 8, got {mask_px.shape}")
    if reduce not in ("any", "mean"):
        raise ValueError(f"unknown latent reduction: {reduce}")
    cells = mask_px.reshape(f, h // VAE_STRIDE, VAE_STRIDE, w // VAE_STRIDE, VAE_STRIDE).astype(np.float32)
    cells = cells.max(axis=(2, 4)) if reduce == "any" else cells.mean(axis=(2, 4))
    out = np.stack([cells[slot_frames(s)].max(0) if reduce == "any" else cells[slot_frames(s)].mean(0)
                    for s in range(slots)])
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
    free_mode: str = "ramp"
    _static: dict = field(default_factory=dict, init=False, repr=False)
    _gated: dict = field(default_factory=dict, init=False, repr=False)

    def __post_init__(self):
        if not self.terms:
            raise ValueError("at least one latent anchor term is required")
        scale = self.max_lambda / SPEC_MAX
        shape = self.terms[0].region.shape
        for t in self.terms:
            if t.region.ndim != 3 or t.region.shape != shape or t.curve.shape != shape[:1]:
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
        g = gamma(step, num_steps, self.free_tail, self.free_mode)
        return {k: self._static[k] + g * self._gated[k] for k in self.anchors}

    def slot_profile(self, step: int = 0, num_steps: int = 1) -> dict[str, list[float]]:
        """Max lambda per slot (diagnostics / plotting)."""
        return {k: [round(float(slot.max()), 4) for slot in v]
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


def endpoint_background_schedule(r12: np.ndarray, max_lambda: float = SPEC_MAX,
                                 free_tail: float = 0.0, gamma_regions: str = "r3",
                                 free_mode: str = "ramp", endpoint_weights=None) -> AnchorSchedule:
    """Anchor human endpoints and immutable background, leaving other subject cells free.

    ``endpoint_weights`` [slots] in [0, 1] scales the whole-frame human term per slot (default: 1 on the
    first two and last two slots). For 49 f, slots 0-1 = frames 0-4 but slots 11-12 = frames 41-48, so the
    default also pins f41-44, which are generated (not pixel-locked) in the envelope bundles."""
    r12 = np.asarray(r12, np.float32)
    if r12.ndim != 3 or len(r12) < 5 or not np.all((r12 >= 0.0) & (r12 <= 1.0)):
        raise ValueError("expected at least five R1+2 slots with values in [0, 1]")
    endpoints = np.zeros(len(r12), np.float32)
    if endpoint_weights is None:
        endpoints[:2] = endpoints[-2:] = SPEC_MAX
    else:
        w = np.asarray(endpoint_weights, np.float32)
        if w.shape != (len(r12),) or np.any((w < 0) | (w > 1)):
            raise ValueError(f"endpoint_weights must be {len(r12)} values in [0, 1]")
        endpoints = SPEC_MAX * w
    return AnchorSchedule([
        AnchorTerm("H", SPEC_MAX - endpoints, 1.0 - r12, True, "r3_bg"),
        AnchorTerm("H", endpoints, np.ones_like(r12), gamma_regions == "all", "endpoint_human"),
    ], max_lambda=max_lambda, free_tail=free_tail, free_mode=free_mode)


def clock_schedule(r12: np.ndarray, h_curve: np.ndarray, a_curve: np.ndarray,
                   h_parts: dict[str, np.ndarray] | None = None, a_parts: dict[str, np.ndarray] | None = None,
                   offsets: dict[str, int] | None = None, max_lambda: float = SPEC_MAX, free_tail: float = 0.2,
                   gamma_regions: str = "r3", free_mode: str = "ramp") -> AnchorSchedule:
    """P with optional Q part clocks. R3 -> H (gated); inside R1+2 each anchor's clock is split over
    a soft partition of feathered part maps (``part_weights``), each part's curve slot-shifted by
    ``offsets[part]``; the remainder of R1+2 follows the unshifted clock. No parts == plain P."""
    r12 = r12.astype(np.float32)
    gate_subject = gamma_regions == "all"
    terms = [AnchorTerm("H", np.full(len(r12), SPEC_MAX), 1.0 - r12, True, "r3_bg")]
    offsets = offsets or {}
    for anchor, curve, parts in (("H", h_curve, h_parts), ("A", a_curve, a_parts)):
        w = part_weights(parts) if parts else {}
        rest = 1.0 - sum(w.values()) if w else np.ones_like(r12)
        for name, wp in w.items():
            terms.append(AnchorTerm(anchor, shift_curve(curve, offsets.get(name, 0)), r12 * wp, gate_subject,
                                    f"r12_{anchor}_{name}"))
        terms.append(AnchorTerm(anchor, np.asarray(curve, np.float32).copy(), r12 * rest, gate_subject,
                                f"r12_{anchor}_rest"))
    return AnchorSchedule(terms, max_lambda=max_lambda, free_tail=free_tail, free_mode=free_mode)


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
                           "gamma": gamma(step, self.num_steps, self.schedule.free_tail, self.schedule.free_mode),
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


class CrossAttnBlendProcessor:
    """Blend separate text attention outputs at each slot-major video token.

    Pipeline prompt embeddings concatenate equal-length text conditions. Blending after
    the affine output projection is equivalent because the weights form a partition.
    Duplicated negative conditions use one stock attention call.
    """

    def __init__(self, base, slot_weights, text_len: int):
        self.base = base
        weights = np.asarray(slot_weights, np.float32)
        if weights.ndim == 1:
            weights = np.stack([1.0 - weights, weights], axis=1)
        if (weights.ndim != 2 or weights.shape[0] < 1 or weights.shape[1] not in (2, 3, 4)
                or not np.all((weights >= 0.0) & (weights <= 1.0))
                or not np.allclose(weights.sum(axis=1), 1.0, atol=1e-6, rtol=0)):
            raise ValueError("expected a per-slot partition of two to four attention weights")
        self.weights = torch.as_tensor(weights)
        self.conditions = weights.shape[1]
        self._token_weights = None
        self.text_len = text_len
        self.calls = 0

    def __call__(self, attn, hidden_states, encoder_hidden_states=None, attention_mask=None, rotary_emb=None):
        if (encoder_hidden_states is None or encoder_hidden_states.shape[1] != self.conditions * self.text_len
                or getattr(attn, "add_k_proj", None) is not None):
            return self.base(attn, hidden_states, encoder_hidden_states, attention_mask, rotary_emb)
        embeddings = encoder_hidden_states.split(self.text_len, dim=1)
        shared_mask = attention_mask is None or attention_mask.shape[-1] != encoder_hidden_states.shape[1]
        if shared_mask and all(torch.equal(embeddings[0], e) for e in embeddings[1:]):
            return self.base(attn, hidden_states, embeddings[0], attention_mask, rotary_emb)
        masks = ((attention_mask,) * self.conditions if shared_mask
                 else attention_mask.split(self.text_len, dim=-1))
        seq = hidden_states.shape[1]
        slots = len(self.weights)
        if seq % slots:
            raise ValueError(f"{seq} video tokens do not split into {slots} latent slots")
        weights = self._token_weights
        if weights is None or weights.device != hidden_states.device or len(weights) != seq:
            weights = self.weights.to(hidden_states.device).repeat_interleave(seq // slots, dim=0)
            self._token_weights = weights
        blended = None
        for i, (embedding, mask) in enumerate(zip(embeddings, masks)):
            output = self.base(attn, hidden_states, embedding, mask, rotary_emb)
            weighted = weights[None, :, i, None] * output.float()
            if blended is None:
                blended = weighted
            else:
                blended.add_(weighted)
        self.calls += 1
        return blended.to(output.dtype)


def install_cross_attention_blend(transformer, slot_weights, text_len: int = 512) -> CrossAttnBlendProcessor:
    """Install one shared ``CrossAttnBlendProcessor`` on every attn2 (main + VACE blocks)."""
    blocks = list(transformer.blocks) + list(getattr(transformer, "vace_blocks", []))
    base = blocks[0].attn2.processor
    if base is None:
        from diffusers.models.transformers.transformer_wan import WanAttnProcessor
        base = WanAttnProcessor()
    proc = CrossAttnBlendProcessor(base, slot_weights, text_len)
    for b in blocks:
        b.attn2.set_processor(proc)
    return proc
