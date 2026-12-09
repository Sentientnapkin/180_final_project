#!/usr/bin/env python3
"""Persistent-engine path for the visual frontier's Recipe 2 (run_vace_anchored.py, latent anchoring + J-3way).

Reproduces ``frontier/run_r2.sh`` (bg_end endpoint anchoring, J-3way cross-attention blend, CFG 5.5, 40-step
flow UniPC, conditioning scale 0.85) with the model loaded once (speed/engine.Engine, fully on GPU), so seeds and
speed knobs can be swept without reloading. run_vace_anchored.py is only imported (its parser, load_inputs,
build_schedule, attention_weights, encode_clip); nothing there is modified.

Differences from ``pipe(...)`` that do not change the math:
  * the denoising loop is Engine.denoise's re-implementation of WanVACEPipeline.__call__ with the anchored
    scheduler and pre-built latents (eps), so it is step-for-step the pipeline's loop;
  * the J-3way processor is a compile-friendly copy of latent_anchoring.CrossAttnBlendProcessor: the
    unconditional branch is flagged by the loop instead of detected with torch.equal (identical result: the
    negative embeddings are the same text repeated), and token weights are precomputed.

Speed knobs (RenderOptions): cache=magcache (ratios calibrated from this recipe's own 40-step render),
cfg_until (CFG truncation), scheduler=euler + the lightx2v distill LoRA fused (worker --lora), compile.
The projector also runs on Euler (projects every committed sample at its sigma, as on UniPC's predictor).

Worker:  anchored.py --gpu G --jobs jobs.json [--lora PATH] [--compile]
  jobs.json: [{"name", "seed", "preset", "out_dir", "bundle"?, "warm"?: bool}, ...]
  Each job writes <out_dir>/out.mp4 and <out_dir>/log.json.
"""
from __future__ import annotations

import argparse
from dataclasses import replace
import json
import os
from pathlib import Path
import sys
import time
import traceback

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))

WORK = Path("/data/backups/rganapa/Sebastian")
FRONTIER = WORK / "morph_runs/visual_experiments/frontier"
CFG_DIR = FRONTIER / "cfg"
TASK = WORK / "morph_runs/inputs_mirror/repo/data/study/replacement-beach-panther/task.npz"
BUNDLE = FRONTIER / "bundles/qwen_lock44_tops"  # Qwen keyframes, pixel lock from f44, --key-top 1,0.85,0.85,0.5
ENDPOINT_FIX = "1,1,0,0,0,0,0,0,0,0,0,0,1"
LORA = ("/mnt/archive/morph-study-180-project/hf/hub/models--Kijai--WanVideo_comfy/snapshots/"
        "8260d429d19fd7a72304cad059160b95d843913f/Lightx2v/lightx2v_T2V_14B_cfg_step_distill_v2_lora_rank64_bf16.safetensors")
MAG_RATIOS = WORK / "morph_runs/speed/phase4/mag_ratios_r2.json"

# name -> (RenderOptions overrides, needs lora)
PRESETS = {
    "full40": (dict(), False),
    "cfg_trunc": (dict(cfg_until=0.5), False),
    "magcache": (dict(cache="magcache", cache_threshold=0.12), False),
    "mag_cfg": (dict(cache="magcache", cache_threshold=0.12, cfg_until=0.5), False),
    "lx2v4": (dict(steps=4, cfg=1.0, scheduler="euler", shift=5.0), True),
    "lx2v8": (dict(steps=8, cfg=1.0, scheduler="euler", shift=5.0), True),
}


def r2_argv(seed, bundle=BUNDLE, steps=40, endpoint_weights=ENDPOINT_FIX, extra=()):
    """run_r2.sh's run_vace_anchored.py argument list as the f6-f9 frontier jobs ran it (PA/PM = *_orig prompts,
    J3 = j3_std, NEG = neg, CS = 0.85)."""
    c = CFG_DIR
    txt = lambda p: Path(p).read_text().strip("\n")  # noqa: E731  ($(cat f) strips trailing newlines)
    return ["--bundle", f"{bundle}/bundle.npz", "--regions", f"{bundle}/regions.npz", "--task", str(TASK),
            "--p_mode", "bg_end", "--xattn_blend", "j3", "--prompt_h", txt(c / "prompt_h.txt"),
            "--prompt_m", txt(c / "prompt_m_orig.txt"), "--prompt_a", txt(c / "prompt_a_orig.txt"),
            "--xattn_weights", str(c / "j3_std.json"), "--animal_facing", "right",
            "--conditioning-scale", "0.85", "--gpu", "0", "--width", "832", "--height", "480",
            "--steps", str(steps), "--no-teacache", "--cfg", "5.5", "--seed", str(seed),
            "--negative-prompt", txt(c / "neg.txt"), "--endpoint_weights", endpoint_weights,
            *extra, "--out_mp4", "/dev/null"]


def parse_anchored(argv):
    """run_vace_anchored.py's parser + the defaults its main() fills in."""
    import run_vace_anchored as rva
    args = rva.build_parser().parse_args(argv)
    if args.p_mode == "bg_end":
        args.schedule = "p_endpoints"
    if args.free_tail is None:
        args.free_tail = 0.0 if args.schedule == "p_endpoints" else 0.2
    args.teacache = False
    return args


class StaticBlend:
    """latent_anchoring.CrossAttnBlendProcessor without data-dependent branches (torch.compile fullgraph)."""

    def __init__(self, base, token_weights, text_len, conditions):
        self.base, self.w, self.text_len, self.conditions = base, token_weights, text_len, conditions
        self.uncond = False

    def __call__(self, attn, hidden_states, encoder_hidden_states=None, attention_mask=None, rotary_emb=None):
        if (encoder_hidden_states is None or encoder_hidden_states.shape[1] != self.conditions * self.text_len
                or getattr(attn, "add_k_proj", None) is not None):
            return self.base(attn, hidden_states, encoder_hidden_states, attention_mask, rotary_emb)
        embeddings = encoder_hidden_states.split(self.text_len, dim=1)
        if self.uncond:  # negative = one text repeated -> one stock call (as the original's torch.equal path)
            return self.base(attn, hidden_states, embeddings[0], attention_mask, rotary_emb)
        blended = None
        for i, embedding in enumerate(embeddings):
            output = self.base(attn, hidden_states, embedding, attention_mask, rotary_emb)
            weighted = self.w[None, :, i, None] * output.float()
            blended = weighted if blended is None else blended + weighted
        return blended.to(output.dtype)


def anchored_euler():
    from diffusers import FlowMatchEulerDiscreteScheduler

    class AnchoredEuler(FlowMatchEulerDiscreteScheduler):
        projector = None

        def step(self, model_output, timestep, sample, return_dict=True, **kw):
            out = super().step(model_output, timestep, sample, return_dict=False, **kw)[0]
            if self.projector is not None:
                i = self.step_index  # advanced: out lives at sigmas[i]
                out = self.projector(out, i, float(self.sigmas[i]), "euler")
            return (out,)
    return AnchoredEuler


class AnchoredRenderer:
    def __init__(self, engine):
        self.e = engine
        self._anchors = {}
        # Optional per-step hooks (default off -> the loop is unchanged). scale_fn(i, sigma, steps) -> VACE context
        # scale for step i (None: keep args.conditioning_scale); x0_fn(i, sigma, steps, x0_hat) receives the
        # predicted clean latent x_t - sigma * v (after CFG) before the scheduler step.
        self.scale_fn = None
        self.x0_fn = None
        # 49 full-res frames through the FP32 VAE do not fit next to DiT + T5 on 80 GB: park T5 on the CPU and
        # bring it back only for an uncached prompt (embeddings are cached in memory and on disk).
        engine.pipe.text_encoder.to("cpu")
        engine.torch.cuda.empty_cache()

    def prompt(self, text):
        import engine as eng
        e = self.e
        key = eng.prompt_key(text, e.model, e.revision)
        if key in e._prompts or e._disk("prompt", key).exists():
            return e.prompt_embeds(text)
        e.pipe.text_encoder.to(e.device)
        try:
            return e.prompt_embeds(text)
        finally:
            e.pipe.text_encoder.to("cpu")
            e.torch.cuda.empty_cache()

    def render(self, args, opts, mag_ratios=None, out_mp4=None, init_frames=None):
        """``init_frames`` (uint8 [N,H,W,3], e.g. a lx2v4 preview) + opts.start_sigma: warm start. The frames are
        VAE-encoded, re-noised with the seed's eps to the truncated schedule's first sigma and only the last
        ``opts.steps`` steps of a flow-UniPC schedule starting nearest start_sigma are run (projector unchanged:
        gamma is 1 for p_endpoints, so the step offset does not matter)."""
        with self.e.torch.no_grad():  # VAE encodes / T5 outside no_grad would keep autograd activations (OOM)
            return self._render(args, opts, mag_ratios, out_mp4, init_frames)

    def _render(self, args, opts, mag_ratios=None, out_mp4=None, init_frames=None):
        import numpy as np
        import torch
        import engine as eng
        import latent_anchoring as la
        import run_vace_anchored as rva

        e, pipe = self.e, self.e.pipe
        tr, dev = pipe.transformer, e.device
        t0 = time.monotonic()
        inp = rva.load_inputs(args)
        video, mask = inp["video"], inp["mask"]
        schedule, _ = rva.build_schedule(args, inp["anchor_a"], inp["task"], inp["r2"])
        slots = la.latent_slots(args.num_frames)
        shape = (1, tr.config.in_channels, slots, args.height // 8, args.width // 8)
        anchors = {}
        for name in schedule.anchors:
            clip = {"H": inp["src"], "A": inp["anchor_a"]}[name]
            key = (name, args.anchor_h or args.task, args.anchor_a, args.width, args.height)
            if key not in self._anchors:
                self._anchors[key] = rva.encode_clip(pipe, clip, dev)
            anchors[name] = self._anchors[key]
            if anchors[name].shape != shape:
                raise ValueError(f"{name} anchor {tuple(anchors[name].shape)} != {shape}")
        eps = torch.randn(shape, generator=torch.Generator().manual_seed(args.seed), dtype=torch.float32).to(dev)

        # J-3way embeddings (positive: h|m|a concatenated, negative: neg x3), as run_vace_anchored.render
        weights = rva.attention_weights(args, slots)
        texts = [args.prompt_h, args.prompt_m, args.prompt_a]
        if getattr(args, "prompt_m_return", None):  # J3 4th condition [h, m, a, m_ret] (rva.attention_weights)
            texts.append(args.prompt_m_return)
        pe = torch.cat([self.prompt(t) for t in texts], 1)
        ne_one = self.prompt(args.negative_prompt or "")
        ne = torch.cat([ne_one] * len(texts), 1)
        text_len = ne_one.shape[1]
        tokens = slots * (args.height // 16) * (args.width // 16)
        tw = torch.as_tensor(np.asarray(weights, np.float32)).to(dev).repeat_interleave(tokens // slots, dim=0)
        blocks = list(tr.blocks) + list(tr.vace_blocks)
        base = blocks[0].attn2.processor
        blend = StaticBlend(base, tw, text_len, len(texts))
        for b in blocks:
            b.attn2.set_processor(blend)

        if opts.scheduler == "euler":
            sched = anchored_euler()(shift=opts.shift or 5.0)
        else:
            sched = la.AnchoredUniPCMultistepScheduler.from_config(pipe.scheduler.config)
        if init_frames is None:
            sched.set_timesteps(opts.steps, device=dev)
            latents = eps.clone()
            warm = None
        else:
            if opts.scheduler == "euler" or opts.start_sigma is None:
                raise ValueError("warm start: flow UniPC with start_sigma")
            probe = la.AnchoredUniPCMultistepScheduler.from_config(pipe.scheduler.config)
            total = eng.truncated_length(probe, opts.start_sigma, opts.steps)
            sched.set_timesteps(total, device=dev)
            sched.timesteps = sched.timesteps[-opts.steps:]
            sched.sigmas = sched.sigmas[-opts.steps - 1:]
            sched.num_inference_steps = opts.steps
            s0 = float(sched.sigmas[0])
            z0 = rva.encode_clip(pipe, init_frames, dev)
            latents = ((1.0 - s0) * z0 + s0 * eps).to(torch.float32)
            warm = {"total": total, "start_sigma": round(s0, 4)}
        projector = la.LatentProjector(schedule, anchors, eps, opts.steps)
        sched.projector = projector

        cond = e.conditioning(video, mask, args.height, args.width)
        scale_t = torch.tensor([args.conditioning_scale] * len(tr.config.vace_layers)).to(dev, tr.dtype)
        n_cfg = eng.cfg_step_count(opts.steps, opts.cfg_until) if opts.cfg > 1.0 else 0
        ratios = ({b: eng.interp_ratios(r, opts.steps) for b, r in mag_ratios.items()}
                  if opts.cache == "magcache" else None)
        cache = eng.BlockCache(opts.cache, opts.steps, opts.cache_threshold, ratios).install(tr)
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
        prep = time.monotonic() - t0
        t1 = time.monotonic()
        try:
            with torch.no_grad():
                for i, t in enumerate(sched.timesteps):
                    x = latents.to(tr.dtype)
                    ts = t.expand(1)
                    if self.scale_fn is not None or self.x0_fn is not None:
                        sig = float(sched.sigmas[i])
                        s_i = self.scale_fn(i, sig, opts.steps) if self.scale_fn is not None else None
                        if s_i is not None:
                            scale_t = torch.full_like(scale_t, float(s_i))
                    cache.set("cond", i)
                    blend.uncond = False
                    with tr.cache_context("cond"):
                        pred = tr(hidden_states=x, timestep=ts, encoder_hidden_states=pe, control_hidden_states=cond,
                                  control_hidden_states_scale=scale_t, attention_kwargs=None, return_dict=False)[0]
                    if i < n_cfg:
                        cache.set("uncond", i)
                        blend.uncond = True
                        with tr.cache_context("uncond"):
                            unc = tr(hidden_states=x, timestep=ts, encoder_hidden_states=ne, control_hidden_states=cond,
                                     control_hidden_states_scale=scale_t, attention_kwargs=None, return_dict=False)[0]
                        pred = unc + opts.cfg * (pred - unc)
                    if self.x0_fn is not None:
                        self.x0_fn(i, sig, opts.steps, latents.float() - sig * pred.float())
                    latents = sched.step(pred, t, latents, return_dict=False)[0]
        finally:
            cache.remove()
            for b in blocks:
                b.attn2.set_processor(base)
        torch.cuda.synchronize()
        denoise = time.monotonic() - t1
        del cond, pe, ne, x, pred
        torch.cuda.empty_cache()
        t2 = time.monotonic()
        with torch.no_grad():
            z = latents.to(pipe.vae.dtype)
            mean = torch.tensor(pipe.vae.config.latents_mean).view(1, -1, 1, 1, 1).to(z.device, z.dtype)
            std = 1.0 / torch.tensor(pipe.vae.config.latents_std).view(1, -1, 1, 1, 1).to(z.device, z.dtype)
            vid = pipe.vae.decode(z / std + mean, return_dict=False)[0]
            frames = pipe.video_processor.postprocess_video(vid, output_type="np")[0]
        decode = time.monotonic() - t2
        if out_mp4:
            from diffusers.utils import export_to_video
            Path(out_mp4).parent.mkdir(parents=True, exist_ok=True)
            export_to_video(frames, str(out_mp4), fps=16)  # same float->uint8 path as run_vace_anchored
        torch.cuda.synchronize()
        stats = dict(opts=opts.as_dict(), seed=args.seed, prep_sec=round(prep, 2), denoise_sec=round(denoise, 2),
                     decode_sec=round(decode, 2), render_sec=round(time.monotonic() - t0, 2),
                     model_calls=cache.forwards, full_calls=cache.forwards - cache.skipped, skipped_calls=cache.skipped,
                     peak_alloc_gb=round(torch.cuda.max_memory_allocated() / 2 ** 30, 1),
                     peak_reserved_gb=round(torch.cuda.max_memory_reserved() / 2 ** 30, 1),
                     mag_ratios=cache.ratios(), warm_start=warm, projections=len(projector.trace), accel=e.accel)
        return frames, stats


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpu", required=True)
    ap.add_argument("--jobs", required=True)
    ap.add_argument("--lora", nargs="?", const=LORA, default=None)
    ap.add_argument("--compile", action="store_true")
    ap.add_argument("--cache-dir", default=str(WORK / "morph_runs/speed/_cache"))
    a = ap.parse_args()
    if os.environ.get("CUDA_VISIBLE_DEVICES") != str(a.gpu):
        raise SystemExit("source scripts/env_gpu.sh <gpu> first (CUDA_VISIBLE_DEVICES must equal --gpu)")
    import engine as eng
    t0 = time.monotonic()
    e = eng.Engine(a.cache_dir, compile=a.compile, lora=a.lora)
    print(json.dumps({"ready": True, "load_sec": round(time.monotonic() - t0, 1), "accel": e.accel}), flush=True)
    r = AnchoredRenderer(e)
    for job in json.loads(Path(a.jobs).read_text()):
        try:
            knobs, needs_lora = PRESETS[job["preset"]]
            if needs_lora != bool(a.lora):
                raise RuntimeError(f"{job['name']}: preset {job['preset']} lora={needs_lora} vs worker {bool(a.lora)}")
            opts = replace(eng.RenderOptions(), **knobs)
            args = parse_anchored(r2_argv(job["seed"], job.get("bundle", BUNDLE), opts.steps))
            mag = json.loads(MAG_RATIOS.read_text()) if opts.cache == "magcache" else None
            out = Path(job["out_dir"])
            if job.get("warm"):  # untimed warm-up (compile / autotune)
                r.render(args, opts, mag)
            init = None
            if job.get("init_mp4"):
                from bench_metrics import read_video
                init = read_video(job["init_mp4"])[0]
                opts = replace(opts, start_sigma=job["start_sigma"], steps=job.get("steps", opts.steps))
            _, st = r.render(args, opts, mag, out / "out.mp4", init)
            st.update(name=job["name"], preset=job["preset"], gpu=a.gpu, warm=bool(job.get("warm")),
                      engine_load_sec=round(e.load_seconds, 1))
            (out / "log.json").write_text(json.dumps(st, indent=1))
            if job.get("save_mag_ratios"):  # calibrate MagCache on this recipe's own full render
                MAG_RATIOS.parent.mkdir(parents=True, exist_ok=True)
                MAG_RATIOS.write_text(json.dumps(st["mag_ratios"]))
            print(json.dumps({k: st[k] for k in ("name", "render_sec", "denoise_sec", "model_calls", "full_calls")}),
                  flush=True)
        except Exception:
            traceback.print_exc()
            print(json.dumps({"name": job.get("name"), "error": traceback.format_exc()[-800:]}), flush=True)


if __name__ == "__main__":
    main()
