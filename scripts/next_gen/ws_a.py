#!/usr/bin/env python3
"""Next-gen Phase 1, Workstream A: why does 4-step lx2v4 (CFG-free) beat 40-step full40?

Reuses the Step-2 fair-baseline B4/B5 path exactly (eval_bench/baselines/render.ours_argv + speed/anchored
AnchoredRenderer + anchored.PRESETS), and only varies: CFG, a per-step VACE context-scale schedule over diffusion time,
and captures the predicted clean latent x0-hat = x_t - sigma * v at a few steps.

  ws_a.py render --gpu G --jobs beach:full40:2.5:none:0,beach:lx2v4:1.0:s_step:23 [--lora --compile] [--x0]
      job = task:method:cfg:sched:seed ; method in full40 | lx2v4 (lx2v4 needs --lora) ; sched in SCHEDULES
  ws_a.py decode --gpu G --runs <run_dir>,...      decode the saved x0-hat latents to x0_step<i>.mp4
  ws_a.py score [--device cuda] [--wait]           uniform R3 composite + score_clip (native, comp) per run
  ws_a.py report                                   WS_A_REPORT tables (json/md fragments) + fig_ws_a_cfg_sweep.png
  ws_a.py evolution --run A --run B --frames ...   ws_a_denoising_evolution.jpg
  ws_a.py review --run A --run B ... --out X.mp4   half-speed labelled review grid
Run from scripts/ after `source env_gpu.sh G`.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
import traceback
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
SCRIPTS = HERE.parent
for p in (SCRIPTS, SCRIPTS / "speed", SCRIPTS / "football"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

OUT = Path("/data/backups/rganapa/Sebastian/morph_runs/next_gen_opt/phase1_mechanisms/ws_a")
RUNS = OUT / "runs"
STEP2 = Path("/data/backups/rganapa/Sebastian/morph_runs/eval_framework/credibility_run/step2_fair_baselines")
CACHE = "/data/backups/rganapa/Sebastian/morph_runs/speed/_cache"
DEFAULT_CFG = 5.5
# extra method presets (no LoRA): the base model on lx2v4's sampler (flow Euler, shift 5) -> isolates the sampler /
# step count from the distillation prior. Merged over anchored.PRESETS at run time (anchored.py itself untouched).
EXTRA_PRESETS = {
    "eu40": (dict(steps=40, scheduler="euler", shift=5.0), False),
    "eu12": (dict(steps=12, scheduler="euler", shift=5.0), False),
}
CONDS = ("Complete", "Return", "SingleBody", "Gradual", "OnTime", "Preserved")

# Context-scale schedules over diffusion time tau. by="sigma": tau = the step's noise level sigma (flow time);
# by="frac": tau = 1 - (i + 0.5) / steps (mid-step fraction of the step budget still to go). scale = hi for tau >= split + ramp/2,
# lo for tau < split - ramp/2, linear in between. "none" keeps the recipe's constant 0.85.
SCHEDULES = {
    "none": None,
    "s_step": dict(by="sigma", hi=1.0, lo=0.5, split=0.5, ramp=0.0),
    "s_soft": dict(by="sigma", hi=0.9, lo=0.45, split=0.5, ramp=0.2),
    "f_step": dict(by="frac", hi=1.0, lo=0.5, split=0.5, ramp=0.0),
    "f_soft": dict(by="frac", hi=0.9, lo=0.45, split=0.5, ramp=0.2),
}


# ------------------------------------------------------------------------------------------------ pure helpers
def tau_of(spec, i, sigma, steps):
    return float(sigma) if spec["by"] == "sigma" else 1.0 - (i + 0.5) / steps


def schedule_scale(spec, i, sigma, steps):
    """Context scale for step i (sigma = that step's noise level) under a SCHEDULES spec; None spec -> None."""
    if spec is None:
        return None
    tau = tau_of(spec, i, sigma, steps)
    hi, lo, split, ramp = spec["hi"], spec["lo"], spec["split"], spec.get("ramp", 0.0)
    if ramp <= 0:
        return hi if tau >= split else lo
    a = min(1.0, max(0.0, (tau - (split - ramp / 2)) / ramp))
    return lo + a * (hi - lo)


def capture_steps(steps, every=None, fracs=(0.25, 0.5, 0.75, 1.0)):
    """Step indices whose x0-hat is saved: every `every`-th step (1-based, always incl. the last), else the steps that
    complete each fraction of the budget (ceil(f * steps) - 1)."""
    if every:
        return sorted({k - 1 for k in range(every, steps + 1, every)} | {steps - 1})
    return sorted({max(0, math.ceil(round(f * steps, 6)) - 1) for f in fracs})


def parse_jobs(spec):
    out = []
    for j in spec.split(","):
        task, method, cfg, sched, seed = j.split(":")
        if sched not in SCHEDULES:
            raise ValueError(f"unknown schedule {sched}")
        out.append(dict(task=task, method=method, cfg=float(cfg), sched=sched, seed=int(seed)))
    return out


def run_name(job):
    return f"{job['method']}_cfg{job['cfg']:g}_{job['sched']}_s{job['seed']}"


def run_dir(job):
    return RUNS / job["task"] / run_name(job)


def parse_run_name(name):
    method, cfg, *rest = name.split("_")
    seed = int(rest[-1][1:])
    sched = "_".join(rest[:-1])
    return dict(method=method, cfg=float(cfg[3:]), sched=sched, seed=seed)


# ------------------------------------------------------------------------------------------------ GPU worker
def cmd_render(a):
    import torch
    from dataclasses import replace
    import anchored
    import engine as eng
    from eval_bench.baselines.render import ours_argv, write_mp4
    t0 = time.monotonic()
    e = eng.Engine(CACHE, compile=a.compile, lora=anchored.LORA if a.lora else None)
    r = anchored.AnchoredRenderer(e)
    load = round(time.monotonic() - t0, 1)
    print(json.dumps({"ready": True, "load_sec": load, "accel": e.accel}), flush=True)
    warmed = False
    for job in parse_jobs(a.jobs):
        d = run_dir(job)
        if (d / "out.mp4").exists():
            continue
        try:
            knobs, needs_lora = {**anchored.PRESETS, **EXTRA_PRESETS}[job["method"]]
            if needs_lora != bool(a.lora):
                raise RuntimeError(f"{job} needs lora={needs_lora}")
            opts = replace(eng.RenderOptions(), **knobs)
            opts = replace(opts, cfg=job["cfg"])
            args = anchored.parse_anchored(ours_argv(job["task"], job["seed"], opts.steps))
            spec = SCHEDULES[job["sched"]]
            trace = []

            def scale_fn(i, sigma, steps, spec=spec, trace=trace):
                s = schedule_scale(spec, i, sigma, steps)
                trace.append(dict(step=i, sigma=round(sigma, 4),
                                  scale=round(s if s is not None else args.conditioning_scale, 4)))
                return s
            caps = {}
            want = set(capture_steps(opts.steps, every=5 if opts.steps >= 20 else 1)) if a.x0 else set()

            def x0_fn(i, sigma, steps, x0, caps=caps, want=want):
                if i in want:
                    caps[i] = (sigma, x0.detach().to("cpu", torch.float16).numpy())
            r.scale_fn = scale_fn
            r.x0_fn = x0_fn if a.x0 else None
            if a.compile and not warmed:
                r.render(args, opts, None)
                warmed = True
                trace.clear()
                caps.clear()
            torch.cuda.reset_peak_memory_stats()
            tj = time.monotonic()
            frames, st = r.render(args, opts, None)
            wall = round(time.monotonic() - tj, 1)
            d.mkdir(parents=True, exist_ok=True)
            write_mp4(d / "out.mp4", eng.to_uint8(frames) if frames.dtype != np.uint8 else frames)
            if caps:
                ks = sorted(caps)
                np.savez(d / "x0_latents.npz", steps=np.array(ks), sigmas=np.array([caps[k][0] for k in ks]),
                         n_steps=opts.steps, **{f"x0_{k}": caps[k][1] for k in ks})
            st.update(job=job, wall=wall, gpu=a.gpu, worker_load_sec=load, scale_trace=trace,
                      base_conditioning_scale=args.conditioning_scale,
                      peak_vram_gb=round(torch.cuda.max_memory_reserved() / 2 ** 30, 1))
            (d / "log.json").write_text(json.dumps(st, indent=1, default=str))
            if caps and a.decode:
                decode_x0(e.pipe, d)
            print(json.dumps({"run": str(d), "render_sec": st["render_sec"]}), flush=True)
        except Exception:
            traceback.print_exc()
            print(json.dumps({"job": job, "error": traceback.format_exc()[-600:]}), flush=True)
        finally:
            r.scale_fn = r.x0_fn = None


def cmd_decode(a):
    """Decode saved x0-hat latents with the Wan VAE (same normalisation as AnchoredRenderer)."""
    import torch
    import engine as eng
    from eval_bench.baselines.render import write_mp4
    from types import SimpleNamespace
    from diffusers import AutoencoderKLWan
    from diffusers.video_processor import VideoProcessor
    vae = AutoencoderKLWan.from_pretrained(eng.VACE_MODEL, revision=eng.VACE_REVISION, subfolder="vae",
                                           torch_dtype=torch.float32, local_files_only=True).to("cuda")
    pipe = SimpleNamespace(vae=vae, video_processor=VideoProcessor(vae_scale_factor=8))  # VAE only: shares a GPU
    for rd in a.runs.split(","):
        decode_x0(pipe, Path(rd))


def decode_x0(pipe, d):
    """x0_latents.npz -> x0_step<i>.mp4 (same latent de-normalisation + postprocess as AnchoredRenderer)."""
    import torch
    import engine as eng
    from eval_bench.baselines.render import write_mp4
    with np.load(d / "x0_latents.npz") as z:
        for k in z["steps"]:
            p = d / f"x0_step{int(k)}.mp4"
            if p.exists():
                continue
            with torch.no_grad():
                lat = torch.from_numpy(z[f"x0_{int(k)}"]).to("cuda", pipe.vae.dtype)
                mean = torch.tensor(pipe.vae.config.latents_mean).view(1, -1, 1, 1, 1).to(lat.device, lat.dtype)
                std = 1.0 / torch.tensor(pipe.vae.config.latents_std).view(1, -1, 1, 1, 1).to(lat.device, lat.dtype)
                vid = pipe.vae.decode(lat / std + mean, return_dict=False)[0]
                fr = pipe.video_processor.postprocess_video(vid, output_type="np")[0]
            del vid
            torch.cuda.empty_cache()
            write_mp4(p, eng.to_uint8(fr))
            print("decoded", p, flush=True)


# ------------------------------------------------------------------------------------------------ scoring
def all_run_dirs():
    for td in sorted(RUNS.glob("*")):
        for d in sorted(td.glob("*")):
            if d.is_dir():
                yield td.name, d


def step2_reuse():
    """Step-2 B4 (full40, cfg 5.5, const 0.85) and B5 (lx2v4) seeds 0-3 renders = the default-CFG points."""
    for task in ("beach", "cal"):
        for arm, method, cfg in (("B4", "full40", DEFAULT_CFG), ("B5", "lx2v4", 1.0)):
            for s in range(4):
                d = STEP2 / task / f"{arm}_s{s}"
                if (d / "score_comp.json").exists():
                    yield task, d, dict(method=method, cfg=cfg, sched="none", seed=s, source="step2_" + arm)


def cmd_score(a):
    from eval_bench.baselines.fair import defender_paste
    from eval_bench.baselines.tasks import TASKS
    from eval_bench.common import Models, read_clip, write_clip
    from eval_bench.metrics import composite
    from eval_bench.score import TaskCtx, score_clip
    models = Models(a.device)
    ctxs = {}
    while True:
        pending = False
        for task, d in all_run_dirs():
            if not (d / "out.mp4").exists():
                pending = True
                continue
            if (d / "score_comp.json").exists() and not a.force:
                continue
            t = TASKS[task]
            if task not in ctxs:
                ctxs[task] = TaskCtx(t["task"], t["score_refs"], models, animal=t["animal"])
            ctx = ctxs[task]
            out, _ = read_clip(d / "out.mp4", size=(ctx.w, ctx.h))
            comp = composite(out, ctx.src, ctx.reg["r3"])
            if t["defenders"]:
                comp = defender_paste(t, comp, ctx.src)
            write_clip(d / "comp.mp4", comp)
            for tag, p in (("native", d / "out.mp4"), ("comp", d / "comp.mp4")):
                r = score_clip(p, ctx, t["schedule"])
                r.update(task=task, run=d.name, view=tag)
                (d / f"score_{tag}.json").write_text(json.dumps(r, indent=1))
            print(task, d.name, "scored", flush=True)
        if not (a.wait and pending):
            break
        time.sleep(60)


def load_rows():
    from eval_bench.baselines.fair import summarize
    rows = []
    for task, d in all_run_dirs():
        if not (d / "score_comp.json").exists():
            continue
        meta = dict(parse_run_name(d.name), source="ws_a")
        rows.append((task, d, meta))
    rows += list(step2_reuse())
    out = []
    for task, d, meta in rows:
        row = dict(task=task, dir=str(d), **meta)
        for tag in ("native", "comp"):
            row[tag] = summarize(json.loads((d / f"score_{tag}.json").read_text()), task == "beach")
        out.append(row)
    return out


# ------------------------------------------------------------------------------------------------ report
def agg(rs, view="comp"):
    n = len(rs)
    g = lambda k: [r[view][k] for r in rs if r[view][k] is not None]  # noqa: E731
    return dict(n=n, passes=sum(r[view]["pass"] for r in rs), sb_flags=sum(r[view]["single_body_flag"] for r in rs),
                sb_cond_fail=sum(not r[view]["conds"]["SingleBody"] for r in rs),
                gradual_fail=sum(not r[view]["conds"]["Gradual"] for r in rs),
                ontime_fail=sum(not r[view]["conds"]["OnTime"] for r in rs),
                lpips_t=float(np.mean(g("lpips_t_bbox"))) if g("lpips_t_bbox") else None,
                r3_lpips_native=float(np.mean([r["native"]["r3_lpips"] for r in rs])),
                E=float(np.mean(g("E_schedule"))), s_hat=float(np.mean(g("s_hat_peak"))),
                seeds=sorted(r["seed"] for r in rs))


def cmd_report(a):
    rows = load_rows()
    # prefer a ws_a render over the step2 reuse for an identical (task, method, cfg, sched, seed)
    key = lambda r: (r["task"], r["method"], r["cfg"], r["sched"], r["seed"])  # noqa: E731
    best = {}
    for r in sorted(rows, key=lambda r: r["source"] == "ws_a"):  # step2 first, ws_a overrides
        best[key(r)] = r
    rows = list(best.values())
    (OUT / "ws_a_rows.json").write_text(json.dumps(rows, indent=1, default=str))
    groups = {}
    for r in rows:
        groups.setdefault((r["task"], r["method"], r["cfg"], r["sched"]), []).append(r)
    lines = ["| task | method | CFG | ctx schedule | n | pass (comp) | pass (native) | SingleBody fail | multi-body flag |"
             " Gradual fail | OnTime fail | LPIPS-T bbox | E_sched | s_hat peak | R3 LPIPS native | seeds |",
             "|" + "---|" * 16]
    summ = {}
    for k in sorted(groups):
        rs = groups[k]
        c, nv = agg(rs, "comp"), agg(rs, "native")
        summ["|".join(map(str, k))] = dict(comp=c, native=nv)
        lines.append(f"| {k[0]} | {k[1]} | {k[2]:g} | {k[3]} | {c['n']} | {c['passes']}/{c['n']} | "
                     f"{nv['passes']}/{nv['n']} | {c['sb_cond_fail']}/{c['n']} | {c['sb_flags']}/{c['n']} | "
                     f"{c['gradual_fail']}/{c['n']} | {c['ontime_fail']}/{c['n']} | {c['lpips_t']:.3f} | "
                     f"{c['E']:.3f} | {c['s_hat']:.3f} | {c['r3_lpips_native']:.3f} | "
                     f"{','.join(map(str, c['seeds']))} |")
    per = ["| task | run | pass | failed conditions | LPIPS-T | E_sched | multi-body flag |", "|---|---|---|---|---|---|---|"]
    for r in sorted(rows, key=lambda r: (r["task"], r["method"], r["sched"], r["cfg"], r["seed"])):
        c = r["comp"]
        per.append(f"| {r['task']} | {r['method']} cfg{r['cfg']:g} {r['sched']} s{r['seed']} ({r['source']}) | "
                   f"{'Y' if c['pass'] else '-'} | {','.join(k for k in CONDS if not c['conds'][k]) or '-'} | "
                   f"{c['lpips_t_bbox']:.3f} | {c['E_schedule']:.3f} | {'Y' if c['single_body_flag'] else '-'} |")
    (OUT / "ws_a_tables.md").write_text("## Aggregate\n\n" + "\n".join(lines) + "\n\n## Per run\n\n" + "\n".join(per)
                                       + "\n")
    (OUT / "ws_a_summary.json").write_text(json.dumps(summ, indent=1))
    fig_cfg(groups)
    print("\n".join(lines))


def hand_rates(hc, task, key):
    """Hand-check rates for one CFG key ('1', '5.5', 'lx2v4', ...): share of seeds coded D (double / rider /
    centaur) and G (ghost / mush). Codes per ws_a/hand_check_cfg.json."""
    codes = [v[key] for v in hc.get(task, {}).values() if key in v]
    if not codes:
        return None
    n = len(codes)
    head = [c.split(" ")[0] for c in codes]
    return dict(n=n, D=sum("D" in h for h in head) / n, G=sum("G" in h for h in head) / n,
                F=sum(any(x in h for x in "DGL") for h in head) / n)


def fig_cfg(groups):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    hcp = OUT / "hand_check_cfg.json"
    hc = json.loads(hcp.read_text()) if hcp.exists() else {}
    tasks = sorted({k[0] for k in groups})
    fig, axes = plt.subplots(len(tasks), 3, figsize=(15, 3.6 * len(tasks)), squeeze=False)
    blue, orange, red, gray = "#2a6fdb", "#e07b00", "#c0392b", "#7f7f7f"
    for ti, task in enumerate(tasks):
        cf = sorted((k for k in groups if k[0] == task and k[1] == "full40" and k[3] == "none"), key=lambda k: k[2])
        lx = [k for k in groups if k[0] == task and k[1] == "lx2v4" and k[2] == 1.0 and k[3] == "none"]
        xs = [k[2] for k in cf]
        ag = [agg(groups[k]) for k in cf]
        ax = axes[ti, 0]
        ax.plot(xs, [g["passes"] / g["n"] for g in ag], "o-", color=blue, label="full40 strict pass rate")
        ax.plot(xs, [g["sb_cond_fail"] / g["n"] for g in ag], "s--", color=orange,
                label="full40 SingleBody-condition fail (heuristic)")
        if lx:
            gl = agg(groups[lx[0]])
            ax.axhline(gl["passes"] / gl["n"], color=blue, lw=1, ls=":", label="lx2v4 pass rate (CFG-free)")
        ax.set_ylim(-0.05, 1.05)
        ax.set_xlabel("CFG (full40)")
        ax.set_ylabel("rate over seeds")
        ax.set_title(f"{task}: strict schema vs CFG")
        ax.legend(fontsize=7, frameon=False)
        ax = axes[ti, 1]
        hx, hd, hg, hf = [], [], [], []
        for x in xs:
            r = hand_rates(hc, task, f"{x:g}")
            if r:
                hx.append(x), hd.append(r["D"]), hg.append(r["G"]), hf.append(r["F"])
        if hx:
            ax.plot(hx, hd, "o-", color=red, label="full40 double / rider / centaur (hand)")
            ax.plot(hx, hg, "s--", color=gray, label="full40 ghost / mush (hand)")
            ax.plot(hx, hf, "^:", color="k", lw=1, label="full40 any failure (double, ghost or no return)")
        r = hand_rates(hc, task, "lx2v4")
        if r:
            ax.axhline(r["F"], color="k", ls=":", lw=1, label=f"lx2v4 any failure (hand) = {r['F']:.2f}")
        ax.set_ylim(-0.05, 1.05)
        ax.set_xlabel("CFG (full40)")
        ax.set_ylabel("share of seeds")
        ax.set_title(f"{task}: hand-checked body structure vs CFG")
        ax.legend(fontsize=7, frameon=False)
        ax = axes[ti, 2]
        ys = [[r["comp"]["lpips_t_bbox"] for r in groups[k]] for k in cf]
        for x, y in zip(xs, ys):
            ax.scatter([x] * len(y), y, color=blue, alpha=0.5, s=14)
        ax.plot(xs, [np.mean(y) for y in ys], "-", color=blue, label="full40 peak LPIPS-T (mean)")
        if lx:
            ax.axhline(np.mean([r["comp"]["lpips_t_bbox"] for r in groups[lx[0]]]), color=blue, ls=":",
                       label="lx2v4")
        ax.axhline(0.20, color=gray, lw=0.8, label="Gradual threshold 0.20")
        ax.set_xlabel("CFG (full40)")
        ax.set_ylabel("peak LPIPS-T in bbox")
        ax.set_title(f"{task}: temporal pop vs CFG")
        ax.legend(fontsize=7, frameon=False)
    fig.tight_layout()
    fig.savefig(OUT / "fig_ws_a_cfg_sweep.png", dpi=130)


def cmd_evolution(a):
    """Grid: rows = (method, step fraction), cols = frames; x0-hat decodes + the final output."""
    import cv2
    from eval_bench.common import read_clip
    frames = [int(f) for f in a.frames.split(",")]
    tw, th = 208, 120
    cx, cy, cw, ch = (int(v) for v in a.crop.split(",")) if a.crop else (0, 0, None, None)
    crop = (lambda f: f[cy:cy + ch, cx:cx + cw]) if a.crop else (lambda f: f)  # noqa: E731
    if a.crop:
        th = round(tw * ch / cw)
    rows = []
    for rd in a.run:
        d = Path(rd)
        with np.load(d / "x0_latents.npz") as z:
            steps, sig, n = list(z["steps"]), list(z["sigmas"]), int(z["n_steps"])
        keep = capture_steps(n)  # 25/50/75/100 %
        for k, s in zip(steps, sig):
            if int(k) not in keep and not a.all_steps:
                continue
            v, _ = read_clip(d / f"x0_step{int(k)}.mp4")
            tiles = [cv2.resize(crop(v[f]), (tw, th), interpolation=cv2.INTER_AREA) for f in frames]
            lab = f"{parse_run_name(d.name)['method']} {round(100 * (int(k) + 1) / n)}% (step {int(k) + 1}/{n}, sigma {s:.2f})"
            rows.append((lab, np.concatenate(tiles, 1)))
        v, _ = read_clip(d / "out.mp4")
        rows.append((f"{parse_run_name(d.name)['method']} final output",
                     np.concatenate([cv2.resize(crop(v[f]), (tw, th), interpolation=cv2.INTER_AREA) for f in frames], 1)))
    lw = 300
    head = np.full((22, lw + tw * len(frames), 3), 255, np.uint8)
    for j, f in enumerate(frames):
        cv2.putText(head, f"f{f}", (lw + j * tw + tw // 2 - 12, 16), 0, 0.5, (0, 0, 0), 1, cv2.LINE_AA)
    out = [head]
    for lab, im in rows:
        side = np.full((th, lw, 3), 255, np.uint8)
        cv2.putText(side, lab[:38], (4, th // 2), 0, 0.42, (0, 0, 0), 1, cv2.LINE_AA)
        if len(lab) > 38:
            cv2.putText(side, lab[38:], (4, th // 2 + 18), 0, 0.42, (0, 0, 0), 1, cv2.LINE_AA)
        out.append(np.concatenate([side, im], 1))
        out.append(np.full((2, lw + tw * len(frames), 3), 255, np.uint8))
    img = np.concatenate(out, 0)
    cv2.imwrite(str(a.out), cv2.cvtColor(img, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 90])
    print(a.out)


def cmd_review(a):
    """Half-speed (8 fps) labelled side-by-side / grid review mp4 of several runs (native output, 416x240 tiles)."""
    import cv2
    from eval_bench.common import read_clip, write_clip
    tiles = []
    for rd in a.run:
        d = Path(rd)
        v, _ = read_clip(d / "out.mp4")
        v = np.stack([cv2.resize(f, (416, 240), interpolation=cv2.INTER_AREA) for f in v])
        for i, f in enumerate(v):
            cv2.putText(f, f"{d.parent.name} {d.name}  f{i}", (4, 16), 0, 0.45, (255, 255, 0), 1, cv2.LINE_AA)
        tiles.append(v)
    n = min(len(t) for t in tiles)
    cols = a.cols
    while len(tiles) % cols:
        tiles.append(np.zeros_like(tiles[0]))
    grid = np.concatenate([np.concatenate([t[:n] for t in tiles[r:r + cols]], 2) for r in range(0, len(tiles), cols)],
                          1)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    write_clip(Path(a.out), grid, fps=8)
    print(a.out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("render", "decode", "score", "report", "evolution", "review"))
    ap.add_argument("--gpu")
    ap.add_argument("--jobs")
    ap.add_argument("--runs")
    ap.add_argument("--lora", action="store_true")
    ap.add_argument("--compile", action="store_true")
    ap.add_argument("--x0", action="store_true", help="save x0-hat latents (every 5th step of 40, every step of 4)")
    ap.add_argument("--decode", action="store_true", help="with --x0: decode them right after each render")
    ap.add_argument("--device", default=None)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--wait", action="store_true")
    ap.add_argument("--run", action="append")
    ap.add_argument("--all-steps", action="store_true", help="evolution: every captured step, not only 25/50/75/100%%")
    ap.add_argument("--frames", default="9,17,25,33,37,41")
    ap.add_argument("--cols", type=int, default=2)
    ap.add_argument("--crop", default=None, help="evolution: x,y,w,h crop of every tile")
    ap.add_argument("--out", default=str(OUT / "ws_a_denoising_evolution.jpg"))
    a = ap.parse_args()
    if a.cmd in ("render", "decode") and os.environ.get("CUDA_VISIBLE_DEVICES") != str(a.gpu):
        raise SystemExit("source scripts/env_gpu.sh <gpu> first")
    dict(render=cmd_render, decode=cmd_decode, score=cmd_score, report=cmd_report, evolution=cmd_evolution, review=cmd_review)[a.cmd](a)


if __name__ == "__main__":
    main()
