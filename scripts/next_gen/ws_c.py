#!/usr/bin/env python3
"""Workstream C (next_gen_opt Phase 2): constrained 480p -> 720p latent refinement.

The accepted 480p morph, LANCZOS-upscaled and composited over the REAL 720p broadcast outside the generate corridor
(= `fb_720.py post`, i.e. football/renders/best/<shot>_hl1_720p.mp4, read-only), is VAE-encoded to z~0, re-noised
with the seed's eps to sigma0 (flow matching: z = (1 - s) z~0 + s eps) and denoised at 1280x720 with the shot's own
VACE conditioning (bundle resized to 720p, the production native-720p path) from sigma0 to 0.

Low-frequency projection (optional): after every committed sample at sigma_k,
    z' = z + lambda_k * L(z~_k - z),   z~_k = (1 - sigma_k) z~0 + sigma_k eps  (same eps)
L = separable 2D Gaussian low-pass over the latent H, W (sigma in latent px; 1 latent px = 8 image px);
lambda_k = lam0 * max(0, 1 - (k - 1) / ceil(N / 2)) over the N refinement steps (k = 1..N): ~1 -> 0 over the first
half. It locks the 480p single-body silhouette / layout and lets fur, face and edges regenerate.

Presets: lx2v4 (4 Euler steps, shift 5, CFG 1, sigmas follow the lx2v4 spacing [.., .024, 0] rescaled to start at
sigma0) | full40 (flow UniPC 40-step schedule, tail from the sigma nearest sigma0, CFG `cfg`). The bg_end endpoint
projector of the recipe is kept (runs before the low-pass projection). engine.py / anchored.py are NOT modified:
the loop below is a copy of AnchoredRenderer._render with the warm start and projection added.

  source scripts/env_gpu.sh G; cd scripts
  $RT -m next_gen.ws_c jobs                                       -> ws_c/jobs/*.json
  $RT -m next_gen.ws_c worker --gpu G --jobs J --preset lx2v4     -> runs/<name>/out.mp4, log.json (skips existing)
  $RT -m next_gen.ws_c post                                       -> runs/<name>/final.mp4 (fb_720 post composite)
  $RT -m next_gen.ws_c score --device cuda                        -> scores.json (eval bench + R1 sharpness)
  $RT -m next_gen.ws_c sheets | zoom | review | report
"""
from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import subprocess
import sys
import time
import traceback
from argparse import Namespace
from dataclasses import replace
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
SCRIPTS = HERE.parent
for p in (SCRIPTS, SCRIPTS / "speed", SCRIPTS / "football"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

WORK = Path("/data/backups/rganapa/Sebastian")
MR = WORK / "morph_runs"
FB = MR / "football/renders"
WS = MR / "next_gen_opt/phase2_algorithms/ws_c"
WSB = MR / "next_gen_opt/phase1_mechanisms/ws_b"
CACHE = MR / "speed/_cache"
DELIV = Path("/data/backups/rganapa/Sebastian/180_final_project/deliverables/next_gen/ws_c")

# shot key -> football dir, bundle (read-only; copied into ws_c/inputs), frozen seed, defenders paste
SHOTS = {
    "uw": {"dir": "uwh_hl1_81w", "bundle": WSB / "inputs/uwh/orig", "seed": 7, "defenders": False,
           "native": {7: WSB / "runs/uwh_A_s7", 0: WSB / "runs/uwh_A_s0", 1: WSB / "runs/uwh_A_s1",
                      2: WSB / "runs/uwh_A_s2"}},
    "tex": {"dir": "tex_hl1_81w", "bundle": FB / "tex_hl1_81w/bundles/b6", "seed": 4, "defenders": True, "native": {}},
}


# ------------------------------------------------------------------------------------------------ pure functions
def renoise(z0, eps, sigma):
    """Flow-matching forward process: z_sigma = (1 - sigma) z0 + sigma eps."""
    return (1.0 - sigma) * z0 + sigma * eps


def gaussian_kernel1d(sigma, truncate=3.0):
    r = max(1, int(math.ceil(truncate * sigma)))
    x = np.arange(-r, r + 1, dtype=np.float64)
    k = np.exp(-0.5 * (x / sigma) ** 2)
    return (k / k.sum()).astype(np.float32)


def gaussian_lowpass(z, sigma):
    """Separable Gaussian low-pass over the last two dims (H, W) of a torch tensor, reflect padding. sigma <= 0 or
    None: identity-free path returns z unchanged."""
    import torch
    import torch.nn.functional as F
    if not sigma or sigma <= 0:
        return z
    shp = z.shape
    h, w = shp[-2:]
    x = z.reshape(-1, 1, h, w).float()
    k = torch.as_tensor(gaussian_kernel1d(sigma), device=z.device)
    r = (len(k) - 1) // 2
    mode = "reflect" if (r < h and r < w) else "replicate"
    x = F.conv2d(F.pad(x, (r, r, 0, 0), mode=mode), k.view(1, 1, 1, -1))
    x = F.conv2d(F.pad(x, (0, 0, r, r), mode=mode), k.view(1, 1, -1, 1))
    return x.reshape(shp).to(z.dtype)


def lowpass_project(z, z0, eps, sigma, lam, lp_sigma):
    """z' = z + lam * L(z~_sigma - z) with z~_sigma = renoise(z0, eps, sigma)."""
    if lam <= 0:
        return z
    zt = renoise(z0.float(), eps.float(), sigma)
    return (z.float() + lam * gaussian_lowpass(zt - z.float(), lp_sigma)).to(z.dtype)


def lam_schedule(k, n_steps, lam0=1.0, frac=0.5):
    """lambda for the k-th committed sample (k = 1..n_steps): lam0 at k = 1, linear to 0 at k = 1 + ceil(frac * n)
    (frac 0.5: over the first half of the steps; 0.75: held longer)."""
    if k < 1:
        return 0.0
    K = max(1, math.ceil(round(frac * n_steps, 6)))
    return float(lam0 * max(0.0, 1.0 - (k - 1) / K))


def lx2v4_sigmas(s0, steps=4, shift=5.0, u_end=0.0049):
    """Euler sigmas for a lx2v4-style refinement from s0: uniform in the unshifted time u (as the native lx2v4
    schedule [1, .910, .717, .024]), shifted, terminal 0 appended."""
    u0 = s0 / (shift - (shift - 1.0) * s0)  # inverse of s = k u / (1 + (k - 1) u)
    u = np.linspace(u0, u_end, steps)
    s = shift * u / (1.0 + (shift - 1.0) * u)
    s[0] = s0
    return [float(x) for x in s] + [0.0]


# ------------------------------------------------------------------------------------------------ rendering
def _txt(p):
    return Path(p).read_text().strip("\n")


def job_args(job, steps):
    import anchored
    import fb_render
    s = SHOTS[job["shot"]]
    return anchored.parse_anchored(fb_render.shot_argv(s["dir"], job["bundle"], job["seed"], steps, 0.85, None,
                                                       (1280, 720)))


def read_frames(path):
    from bench_metrics import read_video
    return read_video(str(path))[0]


def make_refiner(engine):
    import anchored

    class Refiner(anchored.AnchoredRenderer):
        def refine(self, args, opts, init_frames, s0, lam0, lp_sigma, out_mp4, lam_frac=0.5):
            with self.e.torch.no_grad():
                return self._refine(args, opts, init_frames, s0, lam0, lp_sigma, out_mp4, lam_frac)

        def _refine(self, args, opts, init_frames, s0, lam0, lp_sigma, out_mp4, lam_frac=0.5):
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
            eps = torch.randn(shape, generator=torch.Generator().manual_seed(args.seed), dtype=torch.float32).to(dev)
            weights = rva.attention_weights(args, slots)
            texts = [args.prompt_h, args.prompt_m, args.prompt_a]
            if getattr(args, "prompt_m_return", None):
                texts.append(args.prompt_m_return)
            pe = torch.cat([self.prompt(t) for t in texts], 1)
            ne_one = self.prompt(args.negative_prompt or "")
            ne = torch.cat([ne_one] * len(texts), 1)
            text_len = ne_one.shape[1]
            tokens = slots * (args.height // 16) * (args.width // 16)
            tw = torch.as_tensor(np.asarray(weights, np.float32)).to(dev).repeat_interleave(tokens // slots, dim=0)
            blocks = list(tr.blocks) + list(tr.vace_blocks)
            base = blocks[0].attn2.processor
            blend = anchored.StaticBlend(base, tw, text_len, len(texts))
            for b in blocks:
                b.attn2.set_processor(blend)

            z0 = rva.encode_clip(pipe, init_frames, dev)
            if tuple(z0.shape) != shape:
                raise ValueError(f"init latent {tuple(z0.shape)} != {shape}")
            if opts.scheduler == "euler":
                sigmas = lx2v4_sigmas(s0, opts.steps, opts.shift or 5.0)
                timesteps = [s * 1000.0 for s in sigmas[:-1]]
                sched = None
            else:
                sched = la.AnchoredUniPCMultistepScheduler.from_config(pipe.scheduler.config)
                sched.set_timesteps(opts.steps, device=dev)
                sg = sched.sigmas.float().cpu().numpy()
                idx = int(np.argmin(np.abs(sg[:-1] - s0)))
                sched.timesteps = sched.timesteps[idx:]
                sched.sigmas = sched.sigmas[idx:]
                sched.num_inference_steps = len(sched.timesteps)
                sigmas = [float(x) for x in sched.sigmas]
                timesteps = list(sched.timesteps)
            n = len(timesteps)
            s_start = sigmas[0]
            latents = renoise(z0, eps, s_start).to(torch.float32)
            bg = la.LatentProjector(schedule, anchors, eps, n)
            trace = []

            def projector(x, i, sig, kind):
                x = bg(x, i, sig, kind)
                lam = lam_schedule(i, n, lam0, lam_frac) if lp_sigma else 0.0
                if lam > 0:
                    y = lowpass_project(x, z0, eps, sig, lam, lp_sigma)
                    trace.append({"i": i, "sigma": round(sig, 4), "kind": kind, "lam": round(lam, 3),
                                  "delta_rms": round(float((y - x).float().pow(2).mean().sqrt()), 5)})
                    x = y
                return x
            if sched is not None:
                sched.projector = projector
            cond = e.conditioning(video, mask, args.height, args.width)
            scale_t = torch.tensor([args.conditioning_scale] * len(tr.config.vace_layers)).to(dev, tr.dtype)
            use_cfg = opts.cfg > 1.0
            torch.cuda.reset_peak_memory_stats()
            prep = time.monotonic() - t0
            t1 = time.monotonic()
            try:
                for i in range(n):
                    x = latents.to(tr.dtype)
                    t = timesteps[i]
                    ts = (t if torch.is_tensor(t) else torch.tensor(t, device=dev)).to(dev).expand(1)
                    blend.uncond = False
                    pred = tr(hidden_states=x, timestep=ts, encoder_hidden_states=pe, control_hidden_states=cond,
                              control_hidden_states_scale=scale_t, attention_kwargs=None, return_dict=False)[0]
                    if use_cfg:
                        blend.uncond = True
                        unc = tr(hidden_states=x, timestep=ts, encoder_hidden_states=ne, control_hidden_states=cond,
                                 control_hidden_states_scale=scale_t, attention_kwargs=None, return_dict=False)[0]
                        pred = unc + opts.cfg * (pred - unc)
                    if sched is None:
                        latents = latents + (sigmas[i + 1] - sigmas[i]) * pred.float()
                        latents = projector(latents, i + 1, sigmas[i + 1], "euler")
                    else:
                        latents = sched.step(pred, t, latents, return_dict=False)[0]
            finally:
                for b in blocks:
                    b.attn2.set_processor(base)
            torch.cuda.synchronize()
            denoise = time.monotonic() - t1
            del cond, pe, ne
            torch.cuda.empty_cache()
            z = latents.to(pipe.vae.dtype)
            mean = torch.tensor(pipe.vae.config.latents_mean).view(1, -1, 1, 1, 1).to(z.device, z.dtype)
            std = 1.0 / torch.tensor(pipe.vae.config.latents_std).view(1, -1, 1, 1, 1).to(z.device, z.dtype)
            vid = pipe.vae.decode(z / std + mean, return_dict=False)[0]
            frames = pipe.video_processor.postprocess_video(vid, output_type="np")[0]
            from diffusers.utils import export_to_video
            Path(out_mp4).parent.mkdir(parents=True, exist_ok=True)
            export_to_video(frames, str(out_mp4), fps=16)
            return frames, dict(opts=opts.as_dict(), seed=args.seed, s0_requested=s0, sigmas=[round(s, 4) for s in sigmas],
                                n_steps=n, model_calls=n * (2 if use_cfg else 1), lam0=lam0, lp_sigma=lp_sigma,
                                lp_trace=trace, prep_sec=round(prep, 2), denoise_sec=round(denoise, 2),
                                render_sec=round(time.monotonic() - t0, 2),
                                peak_reserved_gb=round(torch.cuda.max_memory_reserved() / 2 ** 30, 1))
    return Refiner(engine)


def cmd_worker(a):
    if os.environ.get("CUDA_VISIBLE_DEVICES") != str(a.gpu):
        raise SystemExit("source scripts/env_gpu.sh <gpu> first")
    import anchored
    import engine as eng
    knobs, needs_lora = anchored.PRESETS[a.preset]
    t0 = time.monotonic()
    e = eng.Engine(str(CACHE), lora=anchored.LORA if needs_lora else None)
    r = make_refiner(e)
    print(json.dumps({"ready": True, "load_sec": round(time.monotonic() - t0, 1)}), flush=True)
    inits = {}
    for job in json.loads(Path(a.jobs).read_text()):
        out = Path(job["out_dir"])
        if (out / "out.mp4").exists():
            continue
        if job["preset"] != a.preset:
            print(json.dumps({"skip_preset": job["name"]}), flush=True)
            continue
        try:
            opts = replace(eng.RenderOptions(), **knobs)
            if "cfg" in job:
                opts = replace(opts, cfg=float(job["cfg"]))
            args = job_args(job, opts.steps)
            out.mkdir(parents=True, exist_ok=True)
            tj = time.monotonic()
            if job.get("s0") is None:  # native 720p from noise (production path)
                _, st = r.render(args, opts, None, out / "out.mp4")
            else:
                if job["init"] not in inits:
                    inits[job["init"]] = read_frames(job["init"])
                _, st = r.refine(args, opts, inits[job["init"]], float(job["s0"]), float(job.get("lam0", 1.0)),
                                 job.get("lp_sigma"), out / "out.mp4",
                                 float(job.get("lam_frac", 0.5)))
            st.update(job=job, wall=round(time.monotonic() - tj, 1))
            (out / "log.json").write_text(json.dumps(st, indent=1, default=str))
            print(json.dumps({"name": job["name"], "wall": st["wall"]}), flush=True)
        except Exception:
            traceback.print_exc()
            print(json.dumps({"job": job["name"], "error": traceback.format_exc()[-800:]}), flush=True)
    print(json.dumps({"worker_done": True}), flush=True)


# ------------------------------------------------------------------------------------------------ jobs
def init_clip(shot):
    return FB / "best" / f"{shot}_hl1_720p.mp4"  # = fb_720 post of the accepted 480p morph (read-only)


def bundle_dir(shot):
    d = WS / "inputs" / shot
    if not (d / "bundle.npz").exists():
        d.mkdir(parents=True, exist_ok=True)
        for f in ("bundle.npz", "regions.npz", "j3_oneway.json", "settings.json"):
            src = SHOTS[shot]["bundle"] / f
            if src.exists():
                shutil.copy2(src, d / f)
    return d


def tag(job):
    if job.get("s0") is None:
        return "native"
    pre = "lx" if job["preset"] == "lx2v4" else f"f40c{str(job['cfg']).replace('.', '')}"
    lp = f"lp{job['lp_sigma']:g}".replace(".", "p") if job.get("lp_sigma") else "none"
    if job.get("lp_sigma") and job.get("lam0", 1.0) != 1.0:
        lp += f"l{job['lam0']:g}".replace(".", "p")
    if job.get("lp_sigma") and job.get("lam_frac", 0.5) != 0.5:
        lp += f"f{int(round(job['lam_frac'] * 100))}"
    return f"{pre}_s{int(round(job['s0'] * 100)):02d}_{lp}"


def build_jobs(cfg_full=2.5):
    jobs = {"lx2v4": [], "full40": []}
    for shot, s in SHOTS.items():
        b = str(bundle_dir(shot))
        seeds = [s["seed"], 0]
        base = dict(shot=shot, bundle=b, init=str(init_clip(shot)))
        cells = []
        for s0 in (0.30, 0.45):
            for lp in (None, 3.0):
                for seed in seeds:
                    cells.append(dict(preset="lx2v4", s0=s0, lp_sigma=lp, seed=seed))
        for lp in (2.0, 4.0):  # low-pass width ablation (frozen seed)
            cells.append(dict(preset="lx2v4", s0=0.45, lp_sigma=lp, seed=s["seed"]))
        for lp in (None, 3.0):  # higher-noise probe: where do riders come back?
            cells.append(dict(preset="lx2v4", s0=0.60, lp_sigma=lp, seed=s["seed"]))
        if not s["native"]:
            for seed in seeds:
                cells.append(dict(preset="lx2v4", s0=None, seed=seed))
        for s0 in (0.30, 0.45):
            for lp in (None, 3.0):
                for seed in seeds:
                    cells.append(dict(preset="full40", s0=s0, lp_sigma=lp, seed=seed, cfg=cfg_full))
        for c in cells:
            j = {**base, **c}
            j["name"] = f"{shot}_{tag(j)}_s{j['seed']}"
            j["out_dir"] = str(WS / "runs" / j["name"])
            jobs[c["preset"]].append(j)
    return jobs


def build_probe():
    """Follow-up probe: lx2v4 s0 in {0.60, 0.70, 0.75}, LP3 held over 75 % of the steps, 4 seeds; no-projection
    ablation at 0.70 / 0.75; tex native 720p s1/s2 (uw natives s1/s2 reused from WS-B)."""
    jobs = {}
    for shot, s in SHOTS.items():
        seeds = [s["seed"], 0, 1, 2]
        base = dict(shot=shot, bundle=str(bundle_dir(shot)), init=str(init_clip(shot)), preset="lx2v4")
        cells = [dict(s0=s0, lp_sigma=3.0, lam_frac=0.75, seed=sd) for s0 in (0.60, 0.70, 0.75) for sd in seeds]
        cells += [dict(s0=s0, lp_sigma=None, seed=sd) for s0 in (0.70, 0.75) for sd in seeds]
        if shot == "tex":
            cells += [dict(s0=None, seed=sd) for sd in (1, 2)]
        lst = []
        for c in cells:
            j = {**base, **c}
            j["name"] = f"{shot}_{tag(j)}_s{j['seed']}"
            j["out_dir"] = str(WS / "runs" / j["name"])
            lst.append(j)
        jobs[shot] = lst
    return jobs


def cmd_jobs(a):
    if a.probe:
        for shot, lst in build_probe().items():
            p = WS / "jobs" / f"probe_{shot}_lx2v4.json"
            p.write_text(json.dumps(lst, indent=1))
            print(p, len(lst))
        for shot, s in SHOTS.items():
            for seed, src in s["native"].items():
                d = WS / "runs" / f"{shot}_native_s{seed}"
                d.mkdir(parents=True, exist_ok=True)
                if not (d / "out.mp4").exists():
                    os.symlink(src / "out.mp4", d / "out.mp4")
                    (d / "reused_from.txt").write_text(str(src) + "\n")
        return
    jobs = build_jobs(a.cfg)
    (WS / "jobs").mkdir(parents=True, exist_ok=True)
    for shot in SHOTS:
        for preset, lst in jobs.items():
            sel = [j for j in lst if j["shot"] == shot]
            p = WS / "jobs" / f"{shot}_{preset}.json"
            p.write_text(json.dumps(sel, indent=1))
            print(p, len(sel))
    # reuse WS-B native 720p renders (same w22 bundle copy, same lx2v4 worker path) for uw
    for shot, s in SHOTS.items():
        for seed, src in s["native"].items():
            d = WS / "runs" / f"{shot}_native_s{seed}"
            d.mkdir(parents=True, exist_ok=True)
            if not (d / "out.mp4").exists():
                os.symlink(src / "out.mp4", d / "out.mp4")
                (d / "reused_from.txt").write_text(str(src) + "\n")
        d = WS / "runs" / f"{shot}_post_s{s['seed']}"
        d.mkdir(parents=True, exist_ok=True)
        if not (d / "final.mp4").exists():
            os.symlink(init_clip(shot), d / "final.mp4")
            (d / "reused_from.txt").write_text(f"fb_720 post baseline (best/{shot}_hl1_720p.mp4)\n")


# ------------------------------------------------------------------------------------------------ post / score
def run_meta(name):
    shot, rest = name.split("_", 1)
    cell, seed = rest.rsplit("_s", 1)
    return shot, cell, int(seed)


def cmd_post(a):
    import fb_720
    for d in sorted((WS / "runs").iterdir()):
        if not (d / "out.mp4").exists() or (d / "final.mp4").exists():
            continue
        if not ((d / "log.json").exists() or (d / "reused_from.txt").exists()):  # render still being written
            continue
        shot, _, _ = run_meta(d.name)
        s = SHOTS[shot]
        ns = Namespace(shot=s["dir"], bundle=bundle_dir(shot), run=d, feather=27.0, defenders=s["defenders"],
                       f0=10, f1=43)
        log = open(d / "post.log", "w")
        so = sys.stdout
        sys.stdout = log
        try:
            fb_720.cmd_post(ns)
        finally:
            sys.stdout = so
            log.close()
        print("post", d.name, flush=True)


def sharpness(frames, r1, frames_sel):
    """Laplacian variance and high-frequency energy (|I - G_2(I)|^2, luma) inside R1, averaged over frames_sel."""
    import cv2
    lv, hf = [], []
    for t in frames_sel:
        m = r1[t]
        if m.sum() < 500:
            continue
        g = cv2.cvtColor(frames[t], cv2.COLOR_RGB2GRAY).astype(np.float32)
        lap = cv2.Laplacian(g, cv2.CV_32F, ksize=3)
        lv.append(float(lap[m].var()))
        hp = g - cv2.GaussianBlur(g, (0, 0), 2.0)
        hf.append(float((hp[m] ** 2).mean()))
    return {"lapvar_r1": round(float(np.mean(lv)), 2) if lv else None,
            "hf_energy_r1": round(float(np.mean(hf)), 3) if hf else None, "n_frames": len(lv)}


def task_for(shot):
    from eval_bench import credibility as cr
    s = cr.SHOTS[shot]
    d = cr.FB / s["dir"] / "assets"
    task = cr.make_task_720(d / "task.npz", cr.S1 / "tasks" / f"{shot}_720.npz", d / "source_720.npy", s["animal"])
    ref = [f"{cr.FB / s['dir'] / 'keyframes/k0.png'}@{80 if s['reverse'] else 0}"]
    return task, ref, s["animal"], cr.shot_schedule(s), not s["reverse"]


def cmd_score(a):
    from eval_bench import credibility as cr
    from eval_bench.common import Models, read_clip
    from eval_bench.score import TaskCtx, score_clip
    models = Models(a.device)
    dst = WS / (a.dst or "scores.json")
    res = json.loads(dst.read_text()) if dst.exists() else {}
    done = json.loads((WS / "scores.json").read_text()) if (WS / "scores.json").exists() else {}
    ctxs = {}
    k, nsh = (int(x) for x in a.shard.split("/"))
    for j, d in enumerate(sorted((WS / "runs").iterdir())):
        if j % nsh != k or (d.name in done and not a.force):
            continue
        f = d / "final.mp4"
        if not f.exists() or (d.name in res and not a.force):
            continue
        shot, cell, seed = run_meta(d.name)
        if shot not in ctxs:
            task, refs, animal, sched, rr = task_for(shot)
            ctxs[shot] = (TaskCtx(task, refs, models, animal=animal), sched, rr, str(task))
        ctx, sched, rr, task = ctxs[shot]
        try:
            r = score_clip(f, ctx, sched)
        except Exception as e:  # noqa: BLE001
            print(d.name, "score error", e, flush=True)
            continue
        fr, _ = read_clip(f, size=(ctx.w, ctx.h))
        n = min(len(fr), ctx.n)
        sel_all = range(n)
        a0, a1 = cr.SHOTS[shot]["timing"]
        if cr.SHOTS[shot]["reverse"]:
            a0, a1 = 80 - a1, 80 - a0
        sm = cr.summarize(r, rr)
        res[d.name] = {"shot": shot, "cell": cell, "seed": seed, "task": task, "schedule": sched, "summary": sm,
                       "single_body": r.get("single_body"),
                       "sharp_all": sharpness(fr, ctx.reg["r1"], sel_all),
                       "sharp_morph": sharpness(fr, ctx.reg["r1"], range(a0, min(a1 + 1, n)))}
        dst.write_text(json.dumps(res, indent=1, default=str))
        print(d.name, "pass", sm["pass_strict"], sm["failed_strict"], "1body", sm["single_body_flag"],
              res[d.name]["sharp_all"], flush=True)
    # source reference sharpness (real 720p broadcast, the player in R1)
    for shot, (ctx, *_rest) in ctxs.items():
        res[f"{shot}_SOURCE"] = {"shot": shot, "cell": "source720", "seed": -1,
                                 "sharp_all": sharpness(ctx.src, ctx.reg["r1"], range(ctx.n))}
    dst.write_text(json.dumps(res, indent=1, default=str))


# ------------------------------------------------------------------------------------------------ visuals
def load_regions(shot):
    import fb_720
    with np.load(bundle_dir(shot) / "regions.npz") as r:
        return fb_720.up(r["r2"].astype(bool) | r["wide"].astype(bool)).astype(bool)


def track_boxes(shot, size, n=81):
    """Fixed-size crop per frame centred on the smoothed centroid of the generate corridor (r2|wide)."""
    g = load_regions(shot)
    cs = []
    for t in range(n):
        ys, xs = np.nonzero(g[min(t, len(g) - 1)])
        cs.append((xs.mean(), ys.mean()) if len(xs) else (640, 360))
    cs = np.array(cs)
    k = np.ones(9) / 9
    cs = np.stack([np.convolve(np.pad(cs[:, i], 4, mode="edge"), k, "valid") for i in range(2)], 1)
    w, h = size
    out = []
    for cx, cy in cs:
        x0 = int(np.clip(cx - w / 2, 0, 1280 - w))
        y0 = int(np.clip(cy - h / 2, 0, 720 - h))
        out.append((x0, y0))
    return out


def label(img, text, scale=0.7):
    import cv2
    im = img.copy()
    cv2.rectangle(im, (0, 0), (im.shape[1], 30), (0, 0, 0), -1)
    cv2.putText(im, text, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, scale, (255, 255, 255), 2, cv2.LINE_AA)
    return im


def write_mp4(path, frames, fps):
    h, w = frames[0].shape[:2]
    p = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}",
                          "-r", str(fps), "-i", "-", "-c:v", "libx264", "-crf", "16", "-pix_fmt", "yuv420p", str(path)],
                         stdin=subprocess.PIPE)
    for f in frames:
        p.stdin.write(np.ascontiguousarray(f).tobytes())
    p.stdin.close()
    p.wait()


DENSE = {"uw": range(26, 81, 3), "tex": range(6, 61, 3)}


def cmd_sheets(a):
    """Hand-check sheets: one per shot (rows = runs), actor-tracked 400x400 crops of the 720p final every 3 f."""
    import cv2
    (WS / "sheets").mkdir(exist_ok=True)
    for shot in SHOTS:
        runs = sorted(d for d in (WS / "runs").iterdir() if d.name.startswith(shot + "_") and (d / "final.mp4").exists())
        if a.runs:  # substring filter, e.g. "_s60_,_s70_,_s75_,native,post"
            runs = [d for d in runs if any(k in d.name for k in a.runs.split(","))]
        boxes = track_boxes(shot, (400, 400))
        rows = []
        for d in runs:
            fr = read_frames(d / "final.mp4")
            tiles = []
            for t in DENSE[shot]:
                x0, y0 = boxes[t]
                tiles.append(cv2.resize(fr[min(t, len(fr) - 1)][y0:y0 + 400, x0:x0 + 400], (160, 160),
                                        interpolation=cv2.INTER_AREA))
            row = np.concatenate(tiles, 1)
            bar = np.full((22, row.shape[1], 3), 255, np.uint8)
            cv2.putText(bar, f"{d.name}  frames {DENSE[shot].start}..{DENSE[shot].stop - 1} step 3", (6, 16),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1, cv2.LINE_AA)
            rows.append(np.concatenate([bar, row], 0))
        out = WS / "sheets" / f"dense_{shot}{a.suffix}.jpg"
        cv2.imwrite(str(out), cv2.cvtColor(np.concatenate(rows, 0), cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 88])
        print(out)


ZOOM = {"uw": (36, 48, 60, 72, 80), "tex": (2, 14, 26, 36, 46)}


def cmd_zoom(a):
    """Zoom strips (2x crop, 320x320 px of 720p -> 640x640) for the chosen runs: rows = runs, cols = frames."""
    import cv2
    (WS / "zoom").mkdir(exist_ok=True)
    for shot in SHOTS:
        names = [n for n in a.runs.split(",") if n.startswith(shot + "_")]
        if not names:
            continue
        boxes = track_boxes(shot, (320, 320))
        rows = []
        for name in names:
            fr = read_frames(WS / "runs" / name / "final.mp4")
            tiles = []
            for t in ZOOM[shot]:
                x0, y0 = boxes[t]
                tiles.append(cv2.resize(fr[t][y0:y0 + 320, x0:x0 + 320], (480, 480), interpolation=cv2.INTER_CUBIC))
            row = np.concatenate(tiles, 1)
            rows.append(label(row, f"{name}   frames {ZOOM[shot]}"))
        out = WS / "zoom" / f"zoom_{shot}{a.suffix}.jpg"
        cv2.imwrite(str(out), cv2.cvtColor(np.concatenate(rows, 0), cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 90])
        print(out)


def cmd_review(a):
    """3-up (or n-up) half-speed review mp4s per shot: actor-tracked 560x560 crops side by side + full-frame stack."""
    import cv2
    (WS / "review").mkdir(exist_ok=True)
    for shot in SHOTS:
        names = [n for n in a.runs.split(",") if n.startswith(shot + "_")]
        if not names:
            continue
        vids = [read_frames(WS / "runs" / n / "final.mp4") for n in names]
        labels = [a.labels.split(",")[i] if a.labels else n for i, n in enumerate(names)]
        n = min(len(v) for v in vids)
        boxes = track_boxes(shot, (560, 560))
        crop, full = [], []
        for t in range(n):
            x0, y0 = boxes[t]
            crop.append(np.concatenate([label(v[t][y0:y0 + 560, x0:x0 + 560], f"{lb}  f{t}", 0.6)
                                        for v, lb in zip(vids, labels)], 1))
            full.append(np.concatenate([label(cv2.resize(v[t], (960, 540), interpolation=cv2.INTER_AREA), f"{lb}  f{t}")
                                        for v, lb in zip(vids, labels)], 0))
        k = len(names)
        write_mp4(WS / "review" / f"{shot}_{k}up_zoom_halfspeed{a.suffix}.mp4", crop, 8)
        write_mp4(WS / "review" / f"{shot}_{k}up_full_halfspeed{a.suffix}.mp4", full, 8)
        for name in names:
            d = WS / "runs" / name
            if not (d / "final_halfspeed.mp4").exists() and (d / "final.mp4").exists():
                subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(d / "final.mp4"), "-filter:v",
                                "setpts=2.0*PTS", "-c:v", "libx264", "-crf", "16", "-pix_fmt", "yuv420p",
                                str(d / "final_halfspeed.mp4")], check=False)
        print(WS / "review", shot)


def cmd_drift(a):
    """Layout drift vs the fb_720 post init: mean |G_16(run) - G_16(post)| (RGB, 0-255) inside the generate corridor
    (Gaussian sigma 16 px = 2 latent px, i.e. the band the projection constrains), plus the unblurred mean |diff|."""
    import cv2
    res = {}
    for shot, s in SHOTS.items():
        g = load_regions(shot)
        post = read_frames(WS / "runs" / f"{shot}_post_s{s['seed']}" / "final.mp4").astype(np.float32)
        bp = np.stack([cv2.GaussianBlur(f, (0, 0), 16) for f in post])
        for d in sorted((WS / "runs").iterdir()):
            if not d.name.startswith(shot + "_") or not (d / "final.mp4").exists() or "_post_" in d.name:
                continue
            fr = read_frames(d / "final.mp4").astype(np.float32)
            n = min(len(fr), len(post), len(g))
            m = g[:n]
            lo = np.stack([cv2.GaussianBlur(f, (0, 0), 16) for f in fr[:n]])
            res[d.name] = {"lowband_absdiff": round(float(np.abs(lo - bp[:n]).mean(-1)[m].mean()), 2),
                           "absdiff": round(float(np.abs(fr[:n] - post[:n]).mean(-1)[m].mean()), 2)}
            print(d.name, res[d.name], flush=True)
    (WS / "drift.json").write_text(json.dumps(res, indent=1))


CELL_ORDER = ["post", "native", "lx_s30_none", "lx_s30_lp3", "lx_s45_none", "lx_s45_lp3", "lx_s45_lp2", "lx_s45_lp4",
              "lx_s60_none", "lx_s60_lp3", "lx_s60_lp3f75", "lx_s70_none", "lx_s70_lp3f75", "lx_s75_none",
              "lx_s75_lp3f75", "f40c25_s30_none", "f40c25_s30_lp3", "f40c25_s45_none", "f40c25_s45_lp3"]
CELL_LABEL = {"post": "fb_720 post (baseline)", "native": "native 720p from noise (lx2v4)", "source720": "real 720p source"}


def cmd_table(a):
    """scores.json + hand_check.json -> table.md, table.json, fig_ws_c_sharpness.png."""
    sc = json.loads((WS / "scores.json").read_text())
    hc_p = WS / "hand_check.json"
    hc = json.loads(hc_p.read_text()) if hc_p.exists() else {}
    rows = {}
    for name, r in sc.items():
        rows.setdefault((r["shot"], r["cell"]), []).append((name, r))
    out, lines = [], []
    hdr = ("| shot | cell | n | seeds | riders (hand) | strict pass | single_body flag | LPIPS-T leg peak | R3 LPIPS | "
           "end DINO | Lap var R1 (all) | Lap var R1 (morph window) | HF energy R1 | vs post Lap var |")
    lines += [hdr, "|" + "---|" * 14]
    post_lv = {s: rows[(s, "post")][0][1]["sharp_all"]["lapvar_r1"] for s in SHOTS if (s, "post") in rows}
    for shot in SHOTS:
        for cell in CELL_ORDER + ["source720"]:
            items = rows.get((shot, cell))
            if not items:
                continue
            g = lambda k, sub="summary": [it[1][sub].get(k) for it in items if it[1].get(sub) and it[1][sub].get(k) is not None]  # noqa: E731
            mean = lambda v: round(float(np.mean(v)), 3) if v else None  # noqa: E731
            seeds = sorted(it[1]["seed"] for it in items)
            rid = [hc.get(it[0], {}).get("label") for it in items]
            nr = sum(1 for x in rid if x in ("R", "D"))
            nh = sum(1 for x in rid if x is not None)
            lv, lvm, hf = mean(g("lapvar_r1", "sharp_all")), mean(g("lapvar_r1", "sharp_morph")), mean(g("hf_energy_r1", "sharp_all"))
            e = {"shot": shot, "cell": cell, "n": len(items), "seeds": seeds,
                 "riders": f"{nr}/{nh}" if nh else "-",
                 "rider_runs": [it[0] for it, x in zip(items, rid) if x in ("R", "D")],
                 "pass": f"{sum(bool(x) for x in g('pass_strict'))}/{len(g('pass_strict'))}" if g("pass_strict") else "-",
                 "single_body": f"{sum(bool(x) for x in g('single_body_flag'))}/{len(g('single_body_flag'))}" if g("pass_strict") else "-",
                 "lpips_t": mean(g("lpips_t_bbox_leg_peak")), "r3": mean(g("r3_lpips")), "dino": mean(g("endpoint_dino")),
                 "lapvar": lv, "lapvar_morph": lvm, "hf": hf,
                 "lapvar_rel_post": round(lv / post_lv[shot], 3) if lv and post_lv.get(shot) else None}
            out.append(e)
            f = lambda v: "-" if v is None else str(v)  # noqa: E731
            lines.append(f"| {shot} | {CELL_LABEL.get(cell, cell)} | {e['n']} | {','.join(map(str, seeds))} | {e['riders']} | "
                         f"{e['pass']} | {e['single_body']} | {f(e['lpips_t'])} | {f(e['r3'])} | {f(e['dino'])} | {f(lv)} | "
                         f"{f(lvm)} | {f(hf)} | {f(e['lapvar_rel_post'])} |")
    (WS / "table.md").write_text("\n".join(lines) + "\n")
    (WS / "table.json").write_text(json.dumps(out, indent=1))
    print("\n".join(lines))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, len(SHOTS), figsize=(13, 4.8), sharey=False)
    for ax, shot in zip(axes, SHOTS):
        es = [e for e in out if e["shot"] == shot and e["lapvar"]]
        cols = ["#9e9e9e" if e["cell"] in ("post", "source720") else "#d08c3a" if e["cell"] == "native"
                else "#3a6fb0" if e["cell"].startswith("lx") else "#4a9a6a" for e in es]
        ax.barh(range(len(es)), [e["lapvar"] for e in es], color=cols)
        ax.set_yticks(range(len(es)))
        ax.set_yticklabels([f"{CELL_LABEL.get(e['cell'], e['cell'])}  [riders {e['riders']}]" for e in es], fontsize=8)
        ax.invert_yaxis()
        if shot in post_lv:
            ax.axvline(post_lv[shot], color="#555", lw=0.8, ls="--")
        ax.set_title(f"{shot}: R1 Laplacian variance (720p final, all frames)", fontsize=10)
        ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(WS / "fig_ws_c_sharpness.png", dpi=130)
    print(WS / "fig_ws_c_sharpness.png")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=("jobs", "worker", "post", "score", "sheets", "zoom", "review", "table", "drift"))
    ap.add_argument("--gpu")
    ap.add_argument("--jobs")
    ap.add_argument("--preset", default="lx2v4")
    ap.add_argument("--cfg", type=float, default=2.5)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--probe", action="store_true")
    ap.add_argument("--suffix", default="")
    ap.add_argument("--dst", default="")
    ap.add_argument("--shard", default="0/1")
    ap.add_argument("--runs", default="")
    ap.add_argument("--labels", default="")
    a = ap.parse_args()
    {"jobs": cmd_jobs, "worker": cmd_worker, "post": cmd_post, "score": cmd_score, "sheets": cmd_sheets,
     "zoom": cmd_zoom, "review": cmd_review, "table": cmd_table, "drift": cmd_drift}[a.cmd](a)


if __name__ == "__main__":
    main()
