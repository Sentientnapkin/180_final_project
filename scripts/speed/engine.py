#!/usr/bin/env python3
"""Persistent Wan2.1-VACE-14B render engine for speed research (reuse of earlier work).

Loads the pipeline ONCE, fully on GPU (no CPU offload), and renders many jobs. Prompt embeddings and the
encoded VACE conditioning are cached in memory and on disk (``<cache_dir>/prompt_<sha>.pt`` /
``cond_<sha>.pt``). ``Engine.denoise`` re-implements WanVACEPipeline.__call__ step for step, so with all reuse
knobs off it produces the same latents as ``pipe(...)``; ``ChainRenderer`` reproduces
``run_chained_morph.py --mode vace`` (segments, resample/join, seam harmonization, R3 restore).

Knobs (``RenderOptions``): steps, cfg, cfg_until (CFG only for the first fraction of steps), cache
(none | teacache | magcache, threshold), start_sigma + init latent (SDEdit-style: re-noise a given latent and
run only the tail of a flow-UniPC schedule whose last ``steps`` steps start nearest ``start_sigma``; the same
construction run_chained_morph.harmonize uses for seams). Optional torch.compile of the repeated blocks and an
attention backend (e.g. sage) are applied only if available; ``Engine.accel`` reports what happened.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field, replace
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import time

import numpy as np

SCRIPTS = Path(__file__).resolve().parents[1]
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

import run_chained_morph as cm  # noqa: E402  (pure helpers: planning, conditions, seams, restore)
from morph_study_contract import GENERATE_MASK, GRAY_UINT8, HEIGHT, WIDTH  # noqa: E402

VACE_MODEL = "Wan-AI/Wan2.1-VACE-14B-diffusers"
VACE_REVISION = "db79b90c60bbb45ceec9e41b9d5a4df934538ac4"
SEAM_SUFFIX = " Smooth continuous stride through the join."
TEACACHE_THRESHOLD = 0.2
MAGCACHE_THRESHOLD = 0.12
MAGCACHE_K = 2
MAGCACHE_RETENTION = 0.2


# ----------------------------------------------------------------------------------------------------------
# Pure helpers (unit-tested, no GPU)
# ----------------------------------------------------------------------------------------------------------

def stable_hash(*parts) -> str:
    """sha256 over strings / numbers / None / numpy arrays (shape + dtype + bytes) / nested lists."""
    h = hashlib.sha256()

    def feed(x):
        if isinstance(x, np.ndarray):
            h.update(b"nd" + str((x.shape, x.dtype.str)).encode())
            h.update(np.ascontiguousarray(x).tobytes())
        elif isinstance(x, (list, tuple)):
            h.update(b"[%d" % len(x))
            for item in x:
                feed(item)
            h.update(b"]")
        else:
            h.update(b"j" + json.dumps(x, sort_keys=True).encode())
        h.update(b"|")

    for p in parts:
        feed(p)
    return h.hexdigest()[:32]


def prompt_key(text, model=VACE_MODEL, revision=VACE_REVISION, max_len=512) -> str:
    return stable_hash("prompt", model, revision, max_len, text)


def cond_key(video, mask, height, width, model=VACE_MODEL, revision=VACE_REVISION) -> str:
    """Conditioning latents depend on the guide video, the binary mask and the output size only (the VACE
    conditioning_scale is applied inside the transformer, so it is NOT part of the key)."""
    return stable_hash("cond", model, revision, int(height), int(width), video, mask)


def cfg_step_count(steps: int, cfg_until: float) -> int:
    """Number of leading steps that run classifier-free guidance (the rest are conditional-only)."""
    if cfg_until >= 1.0:
        return steps
    if cfg_until <= 0.0:
        return 0
    return min(steps, math.ceil(round(cfg_until * steps, 6)))


def nearest_index(sigmas, target: float) -> int:
    """Index of the sigma nearest ``target`` (ties -> earliest, i.e. the noisier one)."""
    s = np.asarray(sigmas, dtype=np.float64)
    return int(np.argmin(np.abs(s - target)))


def truncated_length(scheduler, start_sigma: float, steps: int, max_total: int = 400) -> int:
    """Schedule length T whose last ``steps`` steps start nearest ``start_sigma`` (generalizes
    run_chained_morph.seam_schedule_length; identical for its range)."""
    best, best_err = steps, float("inf")
    for total in range(steps, max_total + 1):
        scheduler.set_timesteps(total)
        err = abs(float(scheduler.sigmas[total - steps]) - start_sigma)
        if err < best_err:
            best, best_err = total, err
    return best


def new_scheduler(base_scheduler, kind="unipc", shift=None):
    """``unipc``: the pipeline's flow UniPC (optionally with another flow_shift); ``euler``: flow-matching Euler
    with ``shift`` (default 5, the lightx2v / CausVid few-step recipe)."""
    if kind == "euler":
        from diffusers import FlowMatchEulerDiscreteScheduler
        return FlowMatchEulerDiscreteScheduler(shift=5.0 if shift is None else shift)
    if kind != "unipc":
        raise ValueError(f"unknown scheduler {kind}")
    if shift is None:
        return type(base_scheduler).from_config(base_scheduler.config)
    return type(base_scheduler).from_config(base_scheduler.config, flow_shift=shift)


def make_schedule(base_scheduler, steps: int, start_sigma: float | None = None, device=None, kind="unipc",
                  shift=None):
    """Fresh scheduler with timesteps set. Full schedule if ``start_sigma`` is None, otherwise the last
    ``steps`` steps of a length-T schedule (``truncated_length``). Returns (scheduler, info)."""
    sched = new_scheduler(base_scheduler, kind, shift)
    if start_sigma is None:
        sched.set_timesteps(steps, device=device)
        return sched, {"total": steps, "start_index": 0, "start_sigma": float(sched.sigmas[0])}
    probe = new_scheduler(base_scheduler, kind, shift)
    total = truncated_length(probe, start_sigma, steps)
    sched.set_timesteps(total, device=device)
    sched.timesteps = sched.timesteps[-steps:]
    sched.sigmas = sched.sigmas[-steps - 1:]
    sched.num_inference_steps = steps
    return sched, {"total": total, "start_index": total - steps, "start_sigma": float(sched.sigmas[0])}


def interp_ratios(ratios, steps: int):
    """Resample a calibrated per-step magnitude-ratio curve to ``steps`` entries (normalized time)."""
    r = np.asarray(ratios, dtype=np.float64)
    if len(r) == steps:
        return r
    return np.interp(np.linspace(0, 1, steps), np.linspace(0, 1, len(r)), r)


def to_uint8(frames) -> np.ndarray:
    """Pipeline float video in [0, 1] -> uint8 (same rounding as run_chained_morph.as_rgb)."""
    frames = np.asarray(frames)
    if not np.isfinite(frames).all():
        raise ValueError("non-finite generated video")
    return np.rint(np.clip(frames, 0, 1) * 255).astype(np.uint8)


@dataclass
class RenderOptions:
    steps: int = 40
    cfg: float = 5.5
    cfg_until: float = 1.0
    cache: str = "none"            # none | teacache | magcache
    cache_threshold: float | None = None
    start_sigma: float | None = None  # only with an init latent
    scheduler: str = "unipc"       # unipc | euler (few-step distilled LoRA)
    shift: float | None = None     # flow shift override (None: pipeline default 3 / euler 5)

    def as_dict(self):
        return asdict(self)


# ----------------------------------------------------------------------------------------------------------
# Block-residual cache (TeaCache / MagCache), branch- and step-aware
# ----------------------------------------------------------------------------------------------------------

class _SkippableBlocks:
    """Wraps a ModuleList; iterating yields nothing when the cache decided to skip this forward."""

    def __init__(self, blocks, should_skip):
        import torch

        class Wrapped(torch.nn.ModuleList):
            def __iter__(inner):
                return iter(()) if should_skip() else torch.nn.ModuleList.__iter__(inner)

        self.module = Wrapped(blocks)


class BlockCache:
    """Skip the whole block stack (main + VACE blocks) on some forwards and reuse the branch's previous
    residual (output - input of the stack). The loop calls ``set(branch, step)`` before each forward.

    teacache: accumulate the rescaled relative L1 change of the timestep projection (Wan2.1-14B polynomial
      from TeaCache4Wan2.1, as scripts/morph_study_teacache.py); skip while it stays below the threshold.
      Steps < warmup and the final step always compute.
    magcache: accumulate |1 - prod(mag ratio)| using a calibrated per-step residual-norm ratio curve; skip
      while the error stays below the threshold and at most K consecutive skips (MagCache defaults).
    Always records the per-step mean residual L2 norm per branch (for MagCache calibration)."""

    COEFFICIENTS = (-303318.725, 49053.7029, -2655.35115, 58.7365115, -0.315583525)

    def __init__(self, mode, steps, threshold=None, mag_ratios=None, warmup=None, max_skip=MAGCACHE_K):
        if mode not in ("none", "teacache", "magcache"):
            raise ValueError(f"unknown cache mode {mode}")
        if mode == "magcache" and mag_ratios is None:
            raise ValueError("magcache needs calibrated mag_ratios")
        self.mode, self.steps = mode, steps
        self.threshold = threshold if threshold is not None else (
            TEACACHE_THRESHOLD if mode == "teacache" else MAGCACHE_THRESHOLD)
        self.mag_ratios = mag_ratios
        if warmup is None:
            warmup = max(1, round(0.125 * steps)) if mode == "teacache" else max(1, int(MAGCACHE_RETENTION * steps))
        self.warmup, self.max_skip = warmup, max_skip
        self.state = {}
        self.branch, self.step, self.skip, self.input = None, 0, False, None
        self.forwards = self.skipped = 0
        self.norms = {}

    def set(self, branch, step):
        self.branch, self.step = branch, step

    def _st(self):
        return self.state.setdefault(self.branch, {"proj": None, "res": None, "dist": 0.0,
                                                   "ratio": 1.0, "n": 0, "err": 0.0})

    def decide(self, projection):
        st = self._st()
        skip = False
        can = self.mode != "none" and st["res"] is not None and self.warmup <= self.step < self.steps - 1
        if self.mode == "teacache":
            if can:
                prev = st["proj"]
                rel = ((projection - prev).abs().mean() / prev.abs().mean().clamp_min(1e-8)).item()
                d = 0.0
                for c in self.COEFFICIENTS:
                    d = d * rel + c
                st["dist"] += max(0.0, d)
                skip = st["dist"] < self.threshold
            if not skip:
                st["dist"] = 0.0
            st["proj"] = projection
        elif self.mode == "magcache" and can:
            ratios = self.mag_ratios[self.branch]
            st["ratio"] *= float(ratios[self.step])
            st["n"] += 1
            st["err"] += abs(1.0 - st["ratio"])
            skip = st["err"] < self.threshold and st["n"] <= self.max_skip
            if not skip:
                st.update(ratio=1.0, n=0, err=0.0)
        self.skip = skip

    def finish(self, hidden):
        st = self._st()
        self.forwards += 1
        if self.skip:
            self.skipped += 1
            hidden = hidden + st["res"]
        else:
            res = (hidden - self.input.float()).detach()
            st["res"] = res
            self.norms.setdefault(self.branch, {})[self.step] = float(res.norm(dim=-1).mean())
        self.input, self.skip = None, False
        return hidden

    def install(self, model):
        cache = self

        def remember(_m, _i, out):
            cache.input = out.flatten(2).transpose(1, 2)

        def choose(_m, _i, outs):
            cache.decide(outs[1].detach().float())

        def finish(_m, inputs):
            return (cache.finish(inputs[0]), *inputs[1:])

        self._orig = {"blocks": model.blocks, "vace_blocks": model.vace_blocks}
        self._hooks = [model.patch_embedding.register_forward_hook(remember),
                       model.condition_embedder.register_forward_hook(choose),
                       model.norm_out.register_forward_pre_hook(finish)]
        if self.mode != "none":
            for name, blocks in self._orig.items():
                setattr(model, name, _SkippableBlocks(blocks, lambda: cache.skip).module)
        self._model = model
        return self

    def remove(self):
        for name, blocks in self._orig.items():
            setattr(self._model, name, blocks)
        for h in self._hooks:
            h.remove()

    def ratios(self):
        """Per-branch residual-norm ratio curve r[t] = |res_t| / |res_{t-1}| (r[0] = 1)."""
        out = {}
        for b, d in self.norms.items():
            if len(d) == self.steps:
                n = [d[t] for t in range(self.steps)]
                out[b] = [1.0] + [n[t] / n[t - 1] for t in range(1, self.steps)]
        return out


# ----------------------------------------------------------------------------------------------------------
# Engine
# ----------------------------------------------------------------------------------------------------------

SPEED_PYLIBS = Path("/data/backups/rganapa/Sebastian/.cache/speed_pylibs")


def install_sage1():
    """Route maskless, non-causal BF16/FP16 SDPA calls (head dim 64/96/128) through sageattention 1.x
    ``sageattn`` (INT8 QK, FP16 PV, triton). Everything else falls through to the original SDPA."""
    import torch
    if str(SPEED_PYLIBS) not in sys.path:
        sys.path.append(str(SPEED_PYLIBS))
    from sageattention import sageattn
    F = torch.nn.functional
    if getattr(F.scaled_dot_product_attention, "_sage1", False):
        return
    orig = F.scaled_dot_product_attention

    def sdpa(query, key, value, attn_mask=None, dropout_p=0.0, is_causal=False, scale=None, enable_gqa=False):
        if (attn_mask is None and dropout_p == 0.0 and not enable_gqa and query.dtype in (torch.bfloat16, torch.float16)
                and query.dim() == 4 and query.shape[-1] in (64, 96, 128) and query.shape[1] == key.shape[1]):
            return sageattn(query, key, value, tensor_layout="HND", is_causal=is_causal, sm_scale=scale)
        return orig(query, key, value, attn_mask=attn_mask, dropout_p=dropout_p, is_causal=is_causal, scale=scale,
                    enable_gqa=enable_gqa)

    sdpa._sage1 = True
    F.scaled_dot_product_attention = sdpa


class Engine:
    def __init__(self, cache_dir, model=VACE_MODEL, revision=VACE_REVISION, compile=False, attention=None,
                 lora=None, lora_scale=1.0):
        import torch
        from diffusers import AutoencoderKLWan, WanVACEPipeline

        t0 = time.monotonic()
        self.torch = torch
        self.model, self.revision = model, revision
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        vae = AutoencoderKLWan.from_pretrained(model, revision=revision, subfolder="vae", torch_dtype=torch.float32,
                                               local_files_only=True)
        pipe = WanVACEPipeline.from_pretrained(model, revision=revision, vae=vae, torch_dtype=torch.bfloat16,
                                               local_files_only=True)
        if pipe.vae.dtype != torch.float32 or pipe.transformer.dtype != torch.bfloat16:
            raise RuntimeError("expected FP32 VAE and BF16 transformer")
        pipe.to("cuda")
        pipe.set_progress_bar_config(disable=True)
        self.pipe = pipe
        self.device = pipe._execution_device
        self.accel = {"compile": False, "attention": "native"}
        if lora:  # few-step distill LoRA (T2V-14B; touches the main blocks only, VACE blocks untouched): fuse
            # into the base weights and drop the adapter, so the denoiser runs at plain-model cost
            pipe.load_lora_weights(lora, adapter_name="distill")
            pipe.fuse_lora(lora_scale=lora_scale, components=["transformer"])
            pipe.unload_lora_weights()
            self.accel.update(lora=str(lora), lora_scale=lora_scale)
        if attention == "sage1":  # SageAttention 1.x (triton, pip wheel); diffusers' SAGE backend needs >= 2.1.1
            try:
                install_sage1()
                self.accel["attention"] = "sage1"
            except Exception as e:
                self.accel["attention_error"] = f"{type(e).__name__}: {e}"[:200]
        elif attention:
            try:
                pipe.transformer.set_attention_backend(attention)
                self.accel["attention"] = attention
            except Exception as e:  # not installed -> stay on native SDPA
                self.accel["attention_error"] = f"{type(e).__name__}: {e}"[:200]
        if compile:
            try:
                import torch._dynamo
                torch._dynamo.config.cache_size_limit = 64  # crop renders: one graph per (frames, h, w)
                pipe.transformer.compile_repeated_blocks(fullgraph=True)
                self.accel["compile"] = True
            except Exception as e:
                self.accel["compile_error"] = f"{type(e).__name__}: {e}"[:200]
        self._prompts, self._conds = {}, {}
        self.load_seconds = time.monotonic() - t0
        self.counters = {"prompt_hits": 0, "prompt_misses": 0, "cond_hits": 0, "cond_misses": 0}

    # --- caches ------------------------------------------------------------------------------------------
    def _disk(self, kind, key):
        return self.cache_dir / f"{kind}_{key}.pt"

    def _load_or(self, kind, key, memo, build):
        torch = self.torch
        if key in memo:
            self.counters[f"{kind}_hits"] += 1
            return memo[key]
        path = self._disk(kind, key)
        if path.exists():
            value = torch.load(path, map_location=self.device, weights_only=True)
            self.counters[f"{kind}_hits"] += 1
        else:
            value = build()
            tmp = path.with_suffix(f".tmp{os.getpid()}")
            torch.save(value.detach().cpu(), tmp)
            os.replace(tmp, path)
            self.counters[f"{kind}_misses"] += 1
        if len(memo) > 64:
            memo.pop(next(iter(memo)))
        memo[key] = value
        return value

    def prompt_embeds(self, text):
        pipe = self.pipe

        def build():
            emb, _ = pipe.encode_prompt(prompt=text, negative_prompt=None, do_classifier_free_guidance=False,
                                        num_videos_per_prompt=1, max_sequence_length=512, device=self.device)
            return emb.to(pipe.transformer.dtype)

        return self._load_or("prompt", prompt_key(text, self.model, self.revision), self._prompts, build)

    def conditioning(self, video, mask, height, width):
        """Encoded VACE conditioning (inactive | reactive latents | packed mask), BF16, as the pipeline."""
        torch, pipe = self.torch, self.pipe
        if mask.dtype != np.uint8 or not np.isin(mask, (0, GENERATE_MASK)).all():
            raise ValueError("VACE mask must be binary {0, 255}")

        def build():
            from PIL import Image
            v, m, refs = pipe.preprocess_conditions([Image.fromarray(f) for f in video],
                                                    [Image.fromarray(f) for f in mask], None, 1, height, width,
                                                    len(video), torch.float32, self.device)
            lat = pipe.prepare_video_latents(v, m, refs, None, self.device)
            mm = pipe.prepare_masks(m, refs, None)
            return torch.cat([lat, mm], dim=1).to(pipe.transformer.dtype)

        return self._load_or("cond", cond_key(video, mask, height, width, self.model, self.revision),
                             self._conds, build)

    # --- VAE ---------------------------------------------------------------------------------------------
    def encode(self, frames):
        from run_vace_anchored import encode_clip
        return encode_clip(self.pipe, frames, self.device)

    def decode(self, latents):
        torch, pipe = self.torch, self.pipe
        with torch.no_grad():
            z = latents.to(pipe.vae.dtype)
            mean = torch.tensor(pipe.vae.config.latents_mean).view(1, pipe.vae.config.z_dim, 1, 1, 1).to(z.device, z.dtype)
            std = 1.0 / torch.tensor(pipe.vae.config.latents_std).view(1, pipe.vae.config.z_dim, 1, 1, 1).to(z.device, z.dtype)
            video = pipe.vae.decode(z / std + mean, return_dict=False)[0]
            video = pipe.video_processor.postprocess_video(video, output_type="np")
        return to_uint8(video[0])

    # --- denoising ---------------------------------------------------------------------------------------
    def denoise(self, prompt, negative, video, mask, scale, height, width, seed, opts: RenderOptions,
                init_latent=None, generator=None, mag_ratios=None):
        """One WanVACEPipeline call, re-implemented. Returns (final latent fp32 [1,16,T,h,w], stats).

        Fresh start: noise from ``torch.Generator().manual_seed(seed)`` via pipe.prepare_latents (exactly as
        the pipeline). With ``init_latent`` (normalized fp32): noise = randn(generator) and
        z = (1 - s) z0 + s noise at the truncated schedule's first sigma s (exactly as harmonize())."""
        torch, pipe = self.torch, self.pipe
        tr = pipe.transformer
        stats = {"opts": opts.as_dict(), "frames": len(video), "size": [width, height]}
        t0 = time.monotonic()
        with torch.no_grad():
            pe = self.prompt_embeds(prompt)
            use_cfg_any = opts.cfg > 1.0 and opts.cfg_until > 0
            ne = self.prompt_embeds(negative or "") if use_cfg_any else None
            cond = self.conditioning(video, mask, height, width)
            stats["prep_sec"] = round(time.monotonic() - t0, 3)
            nl = len(tr.config.vace_layers)
            scale_t = torch.tensor([scale] * nl).to(device=self.device, dtype=tr.dtype)
            if generator is None:
                generator = torch.Generator().manual_seed(seed)
            if init_latent is None:
                if opts.start_sigma is not None:
                    raise ValueError("start_sigma needs an init latent")
                sched, info = make_schedule(pipe.scheduler, opts.steps, None, self.device, opts.scheduler, opts.shift)
                latents = pipe.prepare_latents(1, tr.config.in_channels, height, width, len(video), torch.float32,
                                               self.device, generator, None)
            else:
                if opts.start_sigma is None:
                    raise ValueError("an init latent needs start_sigma")
                sched, info = make_schedule(pipe.scheduler, opts.steps, opts.start_sigma, self.device, opts.scheduler,
                                            opts.shift)
                z0 = init_latent.to(self.device, torch.float32)
                noise = torch.randn(z0.shape, generator=generator).to(self.device)
                s = info["start_sigma"]
                latents = ((1.0 - s) * z0 + s * noise).to(torch.float32)
            stats["schedule"] = info
            n_cfg = cfg_step_count(opts.steps, opts.cfg_until) if opts.cfg > 1.0 else 0
            ratios = None
            if opts.cache == "magcache":
                ratios = {b: interp_ratios(r, opts.steps) for b, r in mag_ratios.items()}
            cache = BlockCache(opts.cache, opts.steps, opts.cache_threshold, ratios).install(tr)
            torch.cuda.synchronize()
            t1 = time.monotonic()
            try:
                for i, t in enumerate(sched.timesteps):
                    x = latents.to(tr.dtype)
                    ts = t.expand(latents.shape[0])
                    cache.set("cond", i)
                    with tr.cache_context("cond"):
                        pred = tr(hidden_states=x, timestep=ts, encoder_hidden_states=pe,
                                  control_hidden_states=cond, control_hidden_states_scale=scale_t,
                                  attention_kwargs=None, return_dict=False)[0]
                    if i < n_cfg:
                        cache.set("uncond", i)
                        with tr.cache_context("uncond"):
                            unc = tr(hidden_states=x, timestep=ts, encoder_hidden_states=ne,
                                     control_hidden_states=cond, control_hidden_states_scale=scale_t,
                                     attention_kwargs=None, return_dict=False)[0]
                            pred = unc + opts.cfg * (pred - unc)
                    latents = sched.step(pred, t, latents, return_dict=False)[0]
            finally:
                cache.remove()
            torch.cuda.synchronize()
        stats.update(denoise_sec=round(time.monotonic() - t1, 3), model_calls=cache.forwards,
                     full_calls=cache.forwards - cache.skipped, skipped_calls=cache.skipped,
                     tokens_per_call=int(latents.shape[2] * latents.shape[3] * latents.shape[4] // 4),
                     mag_ratios=cache.ratios())
        return latents, stats

    def render(self, prompt, negative, video, mask, scale, height, width, seed, opts, **kw):
        """denoise + decode -> (uint8 frames, latent, stats)."""
        lat, st = self.denoise(prompt, negative, video, mask, scale, height, width, seed, opts, **kw)
        t0 = time.monotonic()
        frames = self.decode(lat)
        st["decode_sec"] = round(time.monotonic() - t0, 3)
        return frames, lat, st


# ----------------------------------------------------------------------------------------------------------
# run_chained_morph.py --mode vace, decomposed so variants can swap pieces
# ----------------------------------------------------------------------------------------------------------

@dataclass
class ChainArgs:
    """Mirror of run_chained_morph.py's CLI (VACE lane)."""
    anchors: list
    source_npz: str
    regions_npz: str
    corridor_npz: str | None = None
    anchor_indices: list | None = None
    total_frames: int | None = None
    segment_frames: int | None = None
    anchor_composite: str = "corridor"
    seam_sigma: float = 0.5
    seam_steps: int = cm.SEAM_STEPS
    negative_prompt: str | None = None
    conditioning_scale: float = 0.85
    seam_harmonize: bool = True
    feather: int = 18
    prompt: str = cm.DEFAULT_PROMPT
    guidance: list = field(default_factory=lambda: list(cm.SEGMENT_GUIDANCE))
    steps: int = 40
    cfg: float = 5.5
    seed: int = 0
    mode: str = "vace"
    endpoint_locks: list | None = None  # (HEAD, TAIL): hold whole source frames <= HEAD and >= TAIL


def reduced_length(span, stride):
    """Wan-valid 4n+1 length (>= 5) nearest span / stride frames (ties -> longer): 14 -> 9, 9/8/10/12 -> 5."""
    target = (span - 1) / stride + 1
    lo = max(5, 4 * int(math.floor((target - 1) / 4)) + 1)
    hi = lo + 4
    return lo if abs(lo - target) < abs(hi - target) else hi


def crop_box(region, margin=32, mult=16, width=WIDTH, height=HEIGHT):
    """Tight render crop around ``region`` [T,H,W] (union over time): bbox + ``margin`` px, each side grown to
    a multiple of ``mult`` (Wan: VAE 8 x patch 2), kept inside the frame. -> (x0, y0, x1, y1)."""
    ys, xs = np.where(np.asarray(region).any(0))
    if not len(xs):
        return 0, 0, width, height
    out = []
    for lo, hi, size in ((xs.min() - margin, xs.max() + 1 + margin, width), (ys.min() - margin, ys.max() + 1 + margin, height)):
        lo, hi = max(0, int(lo)), min(size, int(hi))
        span = min(size, mult * math.ceil((hi - lo) / mult))
        lo = min(max(0, (lo + hi - span) // 2), size - span)
        out.append((lo, lo + span))
    (x0, x1), (y0, y1) = out
    return x0, y0, x1, y1


def paste_crop(background, crop, box, feather=16):
    """Paste ``crop`` [T,h,w,3] into ``background`` [T,H,W,3] at ``box`` with a linear ramp over ``feather`` px
    inside each box side that is not on the frame edge (the crop's VAE-reconstructed plate meets the exact
    plate without a step). The margin of ``crop_box`` must exceed ``feather`` so the subject is untouched."""
    x0, y0, x1, y1 = box
    H, W = background.shape[1:3]
    h, w = y1 - y0, x1 - x0
    ramp = lambda n, lo_edge, hi_edge: np.minimum(  # noqa: E731
        np.ones(n) if lo_edge else (np.arange(n) + 0.5) / feather,
        np.ones(n) if hi_edge else (n - np.arange(n) - 0.5) / feather).clip(0, 1)
    wgt = np.minimum.outer(ramp(h, y0 == 0, y1 == H), ramp(w, x0 == 0, x1 == W)).astype(np.float32)[..., None]
    out = background.copy()
    region = out[:, y0:y1, x0:x1].astype(np.float32)
    out[:, y0:y1, x0:x1] = np.rint(region * (1 - wgt) + crop.astype(np.float32) * wgt).astype(np.uint8)
    return out


def resize_frames(frames, width, height, nearest=False):
    import cv2
    interp = cv2.INTER_NEAREST if nearest else cv2.INTER_AREA
    return np.stack([cv2.resize(f, (width, height), interpolation=interp) for f in frames])


class ChainRenderer:
    def __init__(self, engine: Engine, args: ChainArgs, crop_margin=None):
        """``crop_margin`` (px, None = off): render segments and seams only inside ``crop_box`` of the subject
        corridor over the clip's frames and paste the crop into the uncropped conditioning frame."""
        self.e, self.a, self.crop_margin = engine, args, crop_margin
        ns = type("NS", (), {})()
        for k, v in asdict(args).items():
            setattr(ns, k, v)
        ns.anchors = [Path(p) for p in args.anchors]
        self.source, self.plate, self.r3, self.corridor, self.keys = cm.load_inputs(ns)
        self.positions, self.timeline, self.segments = cm.plan_segments(
            len(self.source), args.anchor_indices, args.total_frames, args.segment_frames)

    def specs(self, stride=1, min_len=5):
        """Per-segment render specs. ``stride`` > 1 (exp 2, real): each segment is generated at reduced frame
        rate, ``reduced_length(span, stride)`` frames over the same source span (anchors unchanged); the
        caller fills it back to the span (``interp.retime``) before ``place``. ``min_len``: never below this
        many frames (9 = 3 latents; segments already that short keep their full rate)."""
        a, out = self.a, []
        s, p, r3, cor = self.source, self.plate, self.r3, self.corridor
        for i, (first, last, length, src) in enumerate(self.segments):
            if stride > 1:
                length = min(length, max(min_len, reduced_length(last - first + 1, stride)))
                src = np.rint(np.linspace(src[0], src[-1], length)).astype(int)
            start, end = [cm.compose_anchor(self.keys[j], s[q], p[q], r3[q], cor[q], a.feather, a.anchor_composite)
                          for j, q in ((i, src[0]), (i + 1, src[-1]))]
            locked = None
            if a.endpoint_locks:
                head, tail = a.endpoint_locks
                locked = (src <= head) | (src >= tail)
                start = s[src[0]] if src[0] <= head else start
                end = s[src[-1]] if src[-1] >= tail else end
            video, mask = (cm.vace_conditions(p[src], s[src], r3[src], cor[src], start, end) if locked is None else
                           cm.vace_conditions(p[src], s[src], r3[src], cor[src], start, end, locked))
            out.append({"index": i, "first": int(first), "last": int(last), "length": int(length), "src": src,
                        "start": start, "end": end, "video": video, "mask": mask, "locked": locked,
                        "prompt": f"{a.prompt} {a.guidance[i]}", "seed": a.seed + i})
        return out

    def base_opts(self, **kw):
        return replace(RenderOptions(steps=self.a.steps, cfg=self.a.cfg), **kw)

    def segment(self, spec, opts=None, init_latent=None, mag_ratios=None, size=None):
        """Render one segment. ``size`` = (w, h) renders a low-res draft (conditioning resized; mask nearest)."""
        opts = opts or self.base_opts()
        video, mask, (w, h) = spec["video"], spec["mask"], size or (WIDTH, HEIGHT)
        box = None
        if self.crop_margin is not None and size is None:
            box = x0, y0, x1, y1 = crop_box(self.corridor[spec["src"]], self.crop_margin)
            video, mask, (w, h) = video[:, y0:y1, x0:x1], mask[:, y0:y1, x0:x1], (x1 - x0, y1 - y0)
        if (w, h) != (WIDTH, HEIGHT) and box is None:
            video = resize_frames(video, w, h)
            mask = np.where(resize_frames(mask, w, h, nearest=True) > 127, GENERATE_MASK, 0).astype(np.uint8)
        frames, lat, st = self.e.render(spec["prompt"], self.a.negative_prompt, video, mask, self.a.conditioning_scale,
                                        h, w, spec["seed"], opts, init_latent=init_latent, mag_ratios=mag_ratios)
        st["segment"] = spec["index"]
        if box is not None:  # paste into the conditioning background (plate, source Region 3)
            src = spec["src"]
            full = np.where(self.r3[src][..., None], self.source[src], self.plate[src])
            frames, st["crop"] = paste_crop(full, frames, box), [int(v) for v in box]
        return frames, lat, st

    def place(self, spec, frames):
        """Exact anchors at the joins, resample to the segment span."""
        clip = frames.copy()
        clip[0], clip[-1] = spec["start"], spec["end"]
        if spec.get("locked") is not None:
            clip[spec["locked"]] = self.source[spec["src"][spec["locked"]]]
        return cm.resample(clip, spec["last"] - spec["first"] + 1)

    def seam_one(self, frames, i, opts=None):
        """Harmonize join i (run_chained_morph.harmonize, via Engine.denoise with an init latent + truncated
        schedule) on ``frames``. -> (start, blended window [2R+1,H,W,3], report, stats) or None."""
        import cv2
        import torch
        a, e = self.a, self.e
        opts = replace(opts or self.base_opts(), steps=a.seam_steps, start_sigma=a.seam_sigma)
        tl = self.timeline
        boundary = self.positions[1:-1][i]
        R = cm.SEAM_RADIUS
        section = slice(boundary - R, boundary + R + 1)
        if section.start < 0 or section.stop > len(frames):
            return None
        source, r3, corridor = self.source[tl[section]], self.r3[tl[section]], self.corridor[tl[section]]
        sample = frames[section].copy()
        mask = corridor & ~r3
        if not mask.any():
            return None
        guide = sample.copy()
        guide[r3] = source[r3]
        guide[mask] = GRAY_UINT8
        x0, y0, x1, y1 = (0, 0, WIDTH, HEIGHT) if self.crop_margin is None else crop_box(mask, self.crop_margin)
        crop = np.s_[:, y0:y1, x0:x1]
        z0 = e.encode(sample[crop])
        generator = torch.Generator().manual_seed(a.seed + 1000 + i)
        edited_c, _, st = e.render(a.prompt + SEAM_SUFFIX, a.negative_prompt, guide[crop],
                                   mask[crop].astype(np.uint8) * GENERATE_MASK, a.conditioning_scale, y1 - y0, x1 - x0,
                                   a.seed + 1000 + i, opts, init_latent=z0, generator=generator)
        edited = sample.copy()
        edited[crop] = edited_c
        if self.crop_margin is not None:
            st["crop"] = [x0, y0, x1, y1]
        temporal = cm.seam_weights()
        out = sample.copy()
        for t in range(len(sample)):
            w = cv2.GaussianBlur(mask[t].astype(np.float32), (0, 0), 4) * mask[t] * temporal[t]
            out[t] = np.rint(sample[t] * (1 - w[..., None]) + edited[t] * w[..., None]).astype(np.uint8)
        report = {"join": int(boundary), "window": [section.start, section.stop - 1],
                  "sigma": round(st["schedule"]["start_sigma"], 4), "schedule": st["schedule"]["total"],
                  "masked_px": int(mask.sum())}
        st["seam"] = i
        return section.start, out, report, st

    def seams(self, frames, opts=None):
        """All joins in order, each on the frames already harmonized at the previous joins."""
        report, stats = [], []
        for i in range(len(self.positions) - 2):
            r = self.seam_one(frames, i, opts)
            if r is None:
                continue
            start, window, rep, st = r
            frames[start:start + len(window)] = window
            report.append(rep)
            stats.append(st)
        return frames, report, stats

    def join_parts(self, parts):
        frames = cm.join(parts)
        if len(frames) != len(self.timeline):
            raise RuntimeError("stitched length does not match the timeline")
        if self.a.endpoint_locks:
            held = (self.timeline <= self.a.endpoint_locks[0]) | (self.timeline >= self.a.endpoint_locks[1])
            frames[held] = self.source[self.timeline[held]]
        return frames

    def finish(self, parts, seam_opts=None, seam_results=None):
        """Join placed segments, harmonize seams, restore R3. -> (raw, preserved, seam report, seam stats).
        ``seam_results``: seam_one outputs computed elsewhere (parallel seams) instead of harmonizing here."""
        frames = self.join_parts(parts)
        report, stats = [], []
        if seam_results is not None:  # harmonized in parallel (each join on the unharmonized frames)
            for start, window, rep, st in seam_results:
                frames[start:start + len(window)] = window
                report.append(rep)
                stats.append(st)
        elif self.a.seam_harmonize:
            frames, report, stats = self.seams(frames, seam_opts)
        tl = self.timeline
        preserved = cm.restore_background(frames, self.source[tl], self.r3[tl], self.a.feather)
        return frames, preserved, report, stats

    # --- reuse strategies ----------------------------------------------------------------------------------
    def keyframed_spec(self, stride=1):
        """Exp 2, single pass: the whole timeline as ONE clip of (len - 1) / stride + 1 frames (49 -> 25 at
        stride 2, both 4n+1) with all six anchors pinned as VACE keyframes at their timeline positions / stride
        (rounded), so the morph timing is fixed by the anchors instead of by per-segment clip lengths. Generated
        frame k sits at output time interp(k, anchor slots, positions); guidance sentences are concatenated."""
        a, s, p, r3, cor, tl = self.a, self.source, self.plate, self.r3, self.corridor, self.timeline
        n = (len(tl) - 1) // stride + 1
        if (n - 1) % 4:
            raise ValueError(f"{n} frames is not Wan-valid (4n+1)")
        pos = np.asarray(self.positions)
        slots = np.rint(pos / stride).astype(int)
        if np.any(np.diff(slots) < 1):
            raise ValueError("anchors collide at this stride")
        t_out = np.interp(np.arange(n), slots, pos)
        src = tl[np.rint(t_out).astype(int)]
        guide = np.where(r3[src][..., None], s[src], p[src])
        gen = cor[src].copy()
        guide[gen] = GRAY_UINT8
        anchors = []
        for j, (k, q) in enumerate(zip(slots, tl[pos])):
            anchors.append(cm.compose_anchor(self.keys[j], s[q], p[q], r3[q], cor[q], a.feather, a.anchor_composite))
            guide[k], gen[k] = anchors[-1], False
        return {"index": 0, "length": int(n), "src": src, "slots": slots.tolist(), "anchors": anchors,
                "video": guide, "mask": gen.astype(np.uint8) * GENERATE_MASK, "stride": stride,
                "prompt": f"{a.prompt} {' '.join(a.guidance)}", "seed": a.seed}

    def keyframed_finish(self, spec, frames, method="rife"):
        """Exact anchors at their slots, then each anchor-to-anchor piece retimed (RIFE) to its span on the
        full-rate timeline (anchors land on their exact output frames), joined; R3 restored. No seams: one clip.
        -> (raw, preserved, retime seconds)."""
        import interp
        frames = frames.copy()
        for k, anchor in zip(spec["slots"], spec["anchors"]):
            frames[k] = anchor
        t = time.monotonic()
        pos, slots = self.positions, spec["slots"]
        parts = []
        for j in range(len(pos) - 1):
            piece = frames[slots[j]:slots[j + 1] + 1]
            span = pos[j + 1] - pos[j] + 1
            parts.append(piece if len(piece) == span else interp.retime(piece, span, method))
        raw = self.join_parts(parts)
        sec = time.monotonic() - t
        tl = self.timeline
        return raw, cm.restore_background(raw, self.source[tl], self.r3[tl], self.a.feather), sec
    def coarse_to_fine(self, spec, draft_size=(416, 240), draft_opts=None, refine_opts=None, upsample="pixel"):
        """Exp3: low-res draft -> upsample (decode/upscale/re-encode, or latent trilinear) -> re-noise at
        refine_opts.start_sigma -> refine_opts.steps full-res steps."""
        import torch
        draft_opts = draft_opts or self.base_opts(steps=30)
        refine_opts = refine_opts or self.base_opts(steps=12, start_sigma=0.5)
        dframes, dlat, dst = self.segment(spec, draft_opts, size=draft_size)
        if upsample == "pixel":
            z0 = self.e.encode(resize_frames(dframes, WIDTH, HEIGHT))
        else:
            z0 = torch.nn.functional.interpolate(dlat, size=(dlat.shape[2], HEIGHT // 8, WIDTH // 8), mode="trilinear",
                                                 align_corners=False)
        frames, lat, rst = self.segment(spec, refine_opts, init_latent=z0)
        return frames, lat, {"draft": dst, "refine": rst, "upsample": upsample}

    @staticmethod
    def shifted_init_frames(prev_frames, length):
        """Exp4: temporally shifted previous segment as the next segment's init. The previous generated clip
        ends on the shared boundary frame, so it is reflected in time about that frame: init[t] =
        prev[-1 - t] (frame 0 = the boundary; the camera tracks and the gait is roughly periodic, so the
        reflected tail is a plausible layout / appearance prior), held on its first frame if too short."""
        idx = np.minimum(np.arange(length), len(prev_frames) - 1)
        return prev_frames[::-1][idx].copy()
