#!/usr/bin/env python3
"""Speed-reuse matrix on the chained VACE morph: one persistent engine per GPU, variants scheduled across GPUs.

Run (coordinator; it never touches CUDA itself, it spawns one worker per GPU via scripts/env_gpu.sh):
    $RT scripts/speed/run_matrix.py --gpus 0 1 2 3 4 [--smoke] [--variants ...]
Each variant writes <out-root>/<variant>/{out.mp4, out_raw.mp4, frames_raw.npz, log.json}; the coordinator then
writes <out-root>/summary.json + summary.md (wall time, model calls, VRAM, fidelity vs baseline / original).

Baseline = Wave 3.5 batch 2 recipe 5 (wave3_5/gpu5/chain_vace49_qwenkf), args verbatim from batch2_launch.sh.
"""
import argparse
from dataclasses import asdict, replace
import json
import os
from pathlib import Path
import subprocess
import sys
import threading
import time
import traceback

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))

WORK = Path("/data/backups/rganapa/Sebastian")
W35 = WORK / "morph_runs/visual_experiments/track_a/wave3_5"
OUT_ROOT = WORK / "morph_runs/speed"
ORIGINAL = W35 / "gpu5/chain_vace49_qwenkf"
NEG = "two bodies, rider, man on lion, duplicate head, detached limbs, transparent ghost, pasted cutout, sideways sliding paws"
BASE = dict(
    anchors=[str(W35 / f"keyframes49/k{i}.png") for i in range(6)],
    source_npz=str(WORK / "morph_runs/inputs_mirror/repo/data/study/replacement-beach-panther/task.npz"),
    regions_npz=str(W35 / "gpu0/bundle/regions.npz"),
    conditioning_scale=0.85, seam_harmonize=True, steps=40, seed=0, negative_prompt=NEG,
)
TWEAK = ("natural motion.", "fluid natural motion.")  # attempt_* prompt-word tweak

# Variant knobs (full run). Smoke mode scales the step counts down.
KNOBS = {
    "teacache": dict(threshold=0.2),
    "magcache": dict(threshold=0.12),
    "cfg_trunc": dict(cfg_until=0.5),
    "coarse2fine": dict(draft_size=(416, 240), draft_steps=30, refine_steps=12, refine_sigma=0.5, upsample="pixel"),
    "seg_chain_reuse": dict(steps=20, sigma=0.7),
    "attempt_reuse": dict(steps=20, sigma=0.5, tweak=TWEAK),
    "attempt_scratch": dict(tweak=TWEAK),
}
# Phase 2: stacked configs. cache/threshold/cfg_until as above; stride = exp 2 real (segments generated at
# ~1/stride frame rate, RIFE-retimed to their span); parallel = segments spread over the coordinator's GPUs;
# parallel_seams = the 4 seam harmonizations too (each on the unharmonized join, applied in order);
# warm = one untimed warm-up run first (torch.compile / sage1 JIT).
MAGCFG = dict(cache="magcache", threshold=0.12, cfg_until=0.5)
CONFIGS = {
    "mag_cfg": dict(MAGCFG),
    "exp2_s2": dict(stride=2),
    "stack_par3": dict(MAGCFG, parallel=True),
    "stack_par3_pseams": dict(MAGCFG, parallel=True, parallel_seams=True),
    "stack_s2_par3": dict(MAGCFG, stride=2, parallel=True, parallel_seams=True),
    "baseline_compile": dict(warm=True),
    "baseline_sage1": dict(warm=True),
    "mag_cfg_sage1": dict(MAGCFG, warm=True),
    # run with --compile: the whole parallel schedule runs once untimed under _warm/, then timed
    "stack_par3_pseams_compile": dict(MAGCFG, parallel=True, parallel_seams=True, warm=True),
    "stack_s2_par3_compile": dict(MAGCFG, stride=2, parallel=True, parallel_seams=True, warm=True),
}
# Phase 3. Distill rows run in a worker started with --lora (lightx2v T2V-14B cfg+step distill, fused):
# few steps, no CFG, flow-Euler shift 5, seams with seam_steps on the same scheduler. crop = render segments
# and seams only inside the subject-corridor bbox + margin px (multiple of 16) and paste into the plate.
# keyframed = exp 2 single pass: the whole timeline as one clip (stride 1: 49 f, 2: 25 f) with all six anchors
# pinned at their slots, retimed piecewise anchor-to-anchor (no seams). min_len = exp 2 per segment, never
# below 9 frames (3 latents).
LX4 = dict(steps=4, cfg=1.0, scheduler="euler", shift=5.0, seam_steps=2)
PHASE3 = {
    "lx2v4": dict(LX4, lora=True),
    "lx2v8": dict(LX4, steps=8, seam_steps=4, lora=True),
    "lx2v4_par3_pseams_compile": dict(LX4, lora=True, parallel=True, parallel_seams=True, warm=True),
    "lx2v4_crop_par3_pseams_compile": dict(LX4, lora=True, crop=32, parallel=True, parallel_seams=True, warm=True),
    "crop": dict(crop=32),
    "crop_stack_par3_pseams_compile": dict(MAGCFG, crop=32, parallel=True, parallel_seams=True, warm=True),
    "kf49": dict(keyframed=1),
    "kf25": dict(keyframed=2),
    "exp2_min9": dict(stride=2, min_len=9),
    "kf25_magcfg_compile": dict(MAGCFG, keyframed=2, warm=True),
    "lx2v4_kf25_compile": dict(LX4, lora=True, keyframed=2, warm=True),
}
CONFIGS.update(PHASE3)
KNOBS.update(CONFIGS)
PHASE1 = ["baseline_40step", "teacache", "cfg_trunc", "coarse2fine", "seg_chain_reuse", "attempt_scratch",
          "magcache", "attempt_reuse"]
DEPS = {"magcache": ["baseline_40step"], "attempt_reuse": ["baseline_40step"]}
SINGLE2 = ["mag_cfg", "exp2_s2", "baseline_compile", "baseline_sage1", "mag_cfg_sage1"]
PARALLEL = ["parallel_segments", "stack_par3", "stack_par3_pseams", "stack_s2_par3", "stack_par3_pseams_compile",
            "stack_s2_par3_compile"]
SINGLE3 = ["lx2v4", "lx2v8", "crop", "kf49", "kf25", "exp2_min9", "kf25_magcfg_compile", "lx2v4_kf25_compile"]
PARALLEL += ["lx2v4_par3_pseams_compile", "lx2v4_crop_par3_pseams_compile", "crop_stack_par3_pseams_compile"]
SINGLE2 += SINGLE3
ALL = PHASE1 + SINGLE2 + PARALLEL
OPT_KEYS = ("steps", "cfg", "scheduler", "shift")


# ----------------------------------------------------------------------------------------------------------
# Worker side
# ----------------------------------------------------------------------------------------------------------

def smoke_scale(n, smoke):
    return max(2, n // 10) if smoke else n


def write_outputs(d, raw, preserved):
    import run_chained_morph as cm
    d.mkdir(parents=True, exist_ok=True)
    cm.write_mp4(d / "out_raw.mp4", raw, subprocess.DEVNULL)
    cm.write_mp4(d / "out.mp4", preserved, subprocess.DEVNULL)
    np.savez_compressed(d / "frames_raw.npz", frames=raw)


def call_summary(stats):
    """Aggregate denoise stats -> model calls (all / full / skipped / full-res-equivalent)."""
    out = {"model_calls": 0, "full_calls": 0, "skipped_calls": 0, "full_res_equiv_calls": 0.0, "denoise_sec": 0.0}
    for st in stats:
        w, h = st["size"]
        frac = (w // 8) * (h // 8) / (104 * 60)
        out["model_calls"] += st["model_calls"]
        out["full_calls"] += st["full_calls"]
        out["skipped_calls"] += st["skipped_calls"]
        out["full_res_equiv_calls"] += st["full_calls"] * frac
        out["denoise_sec"] += st["denoise_sec"]
    out["full_res_equiv_calls"] = round(out["full_res_equiv_calls"], 1)
    out["denoise_sec"] = round(out["denoise_sec"], 2)
    return out


def flat_stats(st):
    if "draft" in st:
        return [st["draft"], st["refine"]]
    return [st]


def strip(st):
    st = dict(st)
    st.pop("mag_ratios", None)
    for k in ("draft", "refine"):
        if k in st:
            st[k] = strip(st[k])
    return st


def cfg_opts(base, knobs):
    """RenderOptions for a CONFIGS entry (segments) and for its seams (no block cache on the seams' short
    truncated schedule; cfg_until applies to both, as in cfg_trunc)."""
    seg = replace(base, cfg_until=knobs.get("cfg_until", 1.0))
    if knobs.get("cache"):
        seg = replace(seg, cache=knobs["cache"], cache_threshold=knobs["threshold"])
    return seg, replace(base, cfg_until=knobs.get("cfg_until", 1.0))


def config_segment(r, spec, knobs, base, root):
    """Render + (stride > 1: RIFE-retime to the span) one segment of a CONFIGS variant. -> frames, lat, st."""
    seg_opts, _ = cfg_opts(base, knobs)
    mag = None
    if knobs.get("cache") == "magcache":
        mag = json.loads((root / "baseline_40step" / "mag_ratios.json").read_text())
    frames, lat, st = r.segment(spec, seg_opts, mag_ratios=mag)
    span = spec["last"] - spec["first"] + 1
    if knobs.get("stride", 1) > 1:
        import interp
        t = time.monotonic()
        frames = interp.retime(frames, span, "rife")
        st["retime"] = {"from": int(spec["length"]), "to": int(span), "sec": round(time.monotonic() - t, 3)}
    return frames, lat, st


def run_unit(engine, unit, root, smoke, _warm=False):
    import torch
    import engine as eng

    name, kind = unit["variant"], unit.get("kind", "clip")
    if KNOBS.get(name, {}).get("warm") and not _warm and kind == "clip":
        t = time.monotonic()
        run_unit(engine, unit, root / "_warm", smoke, _warm=True)
        warm_sec = round(time.monotonic() - t, 2)
        res = run_unit(engine, unit, root, smoke, _warm=True)
        log = json.loads((root / name / "log.json").read_text())
        log["warmup_sec"] = warm_sec
        (root / name / "log.json").write_text(json.dumps(log, indent=1))
        return res
    root.mkdir(parents=True, exist_ok=True)
    if root.name == "_warm" and not (root / "baseline_40step").exists():
        try:
            (root / "baseline_40step").symlink_to(root.parent / "baseline_40step")
        except FileExistsError:  # another worker's warm-up made it
            pass
    d = root / name
    d.mkdir(parents=True, exist_ok=True)
    knobs = KNOBS.get(name, {})
    args = dict(BASE)
    if "tweak" in knobs:
        import run_chained_morph as cm
        args["prompt"] = cm.DEFAULT_PROMPT.replace(*knobs["tweak"])
    ca = eng.ChainArgs(**args)
    if smoke:
        ca.steps = 4
    if bool(knobs.get("lora")) != bool(engine.accel.get("lora")):
        raise RuntimeError(f"{name}: lora knob and worker --lora disagree")
    if "seam_steps" in knobs:
        ca.seam_steps = knobs["seam_steps"]
    r = eng.ChainRenderer(engine, ca, crop_margin=knobs.get("crop"))
    stride = knobs.get("stride", 1) if name in CONFIGS else 1
    specs = r.specs(stride, knobs.get("min_len", 5))
    base = replace(r.base_opts(), **{k: knobs[k] for k in OPT_KEYS if k in knobs and not (smoke and k == "steps")})
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    c0 = dict(engine.counters)
    t0 = time.monotonic()
    log = {"variant": name, "kind": kind, "gpu": os.environ.get("CUDA_VISIBLE_DEVICES"), "smoke": smoke,
           "chain_args": {k: v for k, v in asdict(ca).items()}, "knobs": knobs, "accel": engine.accel,
           "engine_load_sec": round(engine.load_seconds, 1)}

    if kind == "seam":  # parallel seams: one join per GPU, on the unharmonized joined frames
        parts = [np.load(d / "parts" / f"seg{sp['index']}.npz")["part"] for sp in specs]
        frames = r.join_parts(parts)
        _, seam_opts = cfg_opts(base, knobs)
        res = r.seam_one(frames, unit["seam"], seam_opts)
        sec = time.monotonic() - t0
        sd = d / "seams"
        sd.mkdir(exist_ok=True)
        start, window, rep, st = res
        np.savez(sd / f"seam{unit['seam']}.npz", start=start, window=window)
        log.update(seam=unit["seam"], seam_sec=round(sec, 2), report=rep, stats=strip(st), **call_summary([st]),
                   peak_alloc_gb=round(torch.cuda.max_memory_allocated() / 2**30, 1),
                   peak_reserved_gb=round(torch.cuda.max_memory_reserved() / 2**30, 1))
        (sd / f"seam{unit['seam']}.json").write_text(json.dumps(log, indent=1))
        return {"variant": name, "seam": unit["seam"], "sec": round(sec, 2)}

    if kind == "segment":  # parallel_segments: one segment per GPU
        spec = specs[unit["segment"]]
        if name in CONFIGS:
            frames, lat, st = config_segment(r, spec, knobs, base, root)
        else:
            frames, lat, st = r.segment(spec, base)
        part = r.place(spec, frames)
        pd = d / "parts"
        pd.mkdir(exist_ok=True)
        np.savez(pd / f"seg{spec['index']}.npz", part=part, frames=frames)
        sec = time.monotonic() - t0
        log.update(segment=spec["index"], segment_sec=round(sec, 2), stats=strip(st), **call_summary([st]),
                   peak_alloc_gb=round(torch.cuda.max_memory_allocated() / 2**30, 1),
                   peak_reserved_gb=round(torch.cuda.max_memory_reserved() / 2**30, 1))
        (pd / f"seg{spec['index']}.json").write_text(json.dumps(log, indent=1))
        return {"variant": name, "segment": spec["index"], "sec": round(sec, 2)}

    if knobs.get("keyframed"):  # exp 2 single pass: one clip, no seams
        spec = r.keyframed_spec(knobs["keyframed"])
        seg_opts, _ = cfg_opts(base, knobs)
        mag = (json.loads((root / "baseline_40step" / "mag_ratios.json").read_text())
               if knobs.get("cache") == "magcache" else None)
        frames, lat, st = r.segment(spec, seg_opts, mag_ratios=mag)
        raw, preserved, retime_sec = r.keyframed_finish(spec, frames)
        torch.cuda.synchronize()
        render_sec = time.monotonic() - t0
        write_outputs(d, raw, preserved)
        np.savez_compressed(d / "frames_generated.npz", frames=frames, slots=spec["slots"])
        log.update(render_sec=round(render_sec, 2), segments_sec_sum=round(render_sec - retime_sec, 2),
                   retime_sec=round(retime_sec, 2), seams_sec=0.0, keyframed={"length": spec["length"],
                                                                              "slots": spec["slots"]},
                   segments_calls=call_summary([st]), seams_calls=call_summary([]), **call_summary([st]),
                   peak_alloc_gb=round(torch.cuda.max_memory_allocated() / 2**30, 1),
                   peak_reserved_gb=round(torch.cuda.max_memory_reserved() / 2**30, 1),
                   cache_counters={k: engine.counters[k] - c0[k] for k in c0}, seams=[],
                   segment_stats=[strip(st)], seam_stats=[])
        (d / "log.json").write_text(json.dumps(log, indent=1))
        return {"variant": name, "render_sec": log["render_sec"], "calls": log["model_calls"]}

    seg_stats, seg_secs, parts, latents = [], [], [], []
    if kind == "finalize":
        for spec in specs:
            parts.append(np.load(d / "parts" / f"seg{spec['index']}.npz")["part"])
    elif name in CONFIGS:
        for spec in specs:
            ts = time.monotonic()
            frames, lat, st = config_segment(r, spec, knobs, base, root)
            parts.append(r.place(spec, frames))
            seg_stats.append(st)
            seg_secs.append(round(time.monotonic() - ts, 2))
    else:
        mag = None
        if name == "magcache":
            mag = json.loads((root / "baseline_40step" / "mag_ratios.json").read_text())
        prev_lat = None
        if name == "attempt_reuse":
            prev_lat = torch.load(root / "baseline_40step" / "segment_latents.pt", weights_only=True)
        prev_frames = None
        for spec in specs:
            ts = time.monotonic()
            if name == "teacache":
                frames, lat, st = r.segment(spec, replace(base, cache="teacache", cache_threshold=knobs["threshold"]))
            elif name == "magcache":
                frames, lat, st = r.segment(spec, replace(base, cache="magcache", cache_threshold=knobs["threshold"]),
                                            mag_ratios=mag)
            elif name == "cfg_trunc":
                frames, lat, st = r.segment(spec, replace(base, cfg_until=knobs["cfg_until"]))
            elif name == "coarse2fine":
                frames, lat, st = r.coarse_to_fine(
                    spec, tuple(knobs["draft_size"]), replace(base, steps=smoke_scale(knobs["draft_steps"], smoke)),
                    replace(base, steps=smoke_scale(knobs["refine_steps"], smoke), start_sigma=knobs["refine_sigma"]),
                    knobs["upsample"])
            elif name == "seg_chain_reuse" and prev_frames is not None:
                init = engine.encode(r.shifted_init_frames(prev_frames, spec["length"]))
                frames, lat, st = r.segment(spec, replace(base, steps=smoke_scale(knobs["steps"], smoke),
                                                          start_sigma=knobs["sigma"]), init_latent=init)
            elif name == "attempt_reuse":
                frames, lat, st = r.segment(spec, replace(base, steps=smoke_scale(knobs["steps"], smoke),
                                                          start_sigma=knobs["sigma"]),
                                            init_latent=prev_lat[spec["index"]])
            else:  # baseline_40step, attempt_scratch, seg_chain_reuse segment 1
                frames, lat, st = r.segment(spec, base)
            clip = frames.copy()
            clip[0], clip[-1] = spec["start"], spec["end"]
            prev_frames = clip
            parts.append(r.place(spec, frames))
            latents.append(lat.detach().cpu())
            seg_stats.append(st)
            seg_secs.append(round(time.monotonic() - ts, 2))
    tseam = time.monotonic()
    seam_opts = replace(base, cfg_until=knobs["cfg_until"]) if name == "cfg_trunc" else base
    if name in CONFIGS:
        seam_opts = cfg_opts(base, knobs)[1]
    seam_results = None
    if kind == "finalize" and knobs.get("parallel_seams"):
        seam_results, seam_logs = [], []
        for i in range(len(specs) - 1):
            z = np.load(d / "seams" / f"seam{i}.npz")
            sl = json.loads((d / "seams" / f"seam{i}.json").read_text())
            seam_logs.append(sl)
            seam_results.append((int(z["start"]), z["window"], sl["report"], sl["stats"]))
    raw, preserved, seams, seam_stats = r.finish(parts, seam_opts, seam_results)
    seam_sec = time.monotonic() - tseam
    torch.cuda.synchronize()
    render_sec = time.monotonic() - t0
    write_outputs(d, raw, preserved)
    flat = [s for st in seg_stats for s in flat_stats(st)]
    if name == "baseline_40step":
        torch.save(latents, d / "segment_latents.pt")
        curves = {}
        for st in seg_stats:
            for b, rr in st.get("mag_ratios", {}).items():
                curves.setdefault(b, []).append(rr)
        (d / "mag_ratios.json").write_text(json.dumps({b: np.mean(v, axis=0).tolist() for b, v in curves.items()}))
    log.update(
        render_sec=round(render_sec, 2), total_sec=round(time.monotonic() - t0, 2), segment_sec=seg_secs,
        segments_sec_sum=round(sum(seg_secs), 2), seams_sec=round(seam_sec, 2),
        segments_calls=call_summary(flat), seams_calls=call_summary(seam_stats), **call_summary(flat + seam_stats),
        peak_alloc_gb=round(torch.cuda.max_memory_allocated() / 2**30, 1),
        peak_reserved_gb=round(torch.cuda.max_memory_reserved() / 2**30, 1),
        cache_counters={k: engine.counters[k] - c0[k] for k in c0}, seams=seams,
        segment_stats=[strip(s) for s in seg_stats], seam_stats=[strip(s) for s in seam_stats])
    if kind == "finalize":
        segs = [json.loads((d / "parts" / f"seg{i}.json").read_text()) for i in range(len(specs))]
        log["parallel_segment_sec"] = [s["segment_sec"] for s in segs]
        log["parallel_segment_gpus"] = [s["gpu"] for s in segs]
        log["segment_stats"] = [s["stats"] for s in segs]
        log["segments_calls"] = call_summary([s["stats"] for s in segs])
        if seam_results is not None:
            log["parallel_seam_sec"] = [s["seam_sec"] for s in seam_logs]
            log["parallel_seam_gpus"] = [s["gpu"] for s in seam_logs]
        # seam calls are already in log (from the stored seam stats); add the segments'
        for k in ("model_calls", "full_calls", "skipped_calls", "full_res_equiv_calls"):
            log[k] += sum(s[k] for s in segs)
        segs = segs + (seam_logs if seam_results is not None else [])
        log["peak_alloc_gb"] = max([log["peak_alloc_gb"]] + [s["peak_alloc_gb"] for s in segs])
        log["peak_reserved_gb"] = max([log["peak_reserved_gb"]] + [s["peak_reserved_gb"] for s in segs])
    (d / "log.json").write_text(json.dumps(log, indent=1))
    return {"variant": name, "render_sec": log["render_sec"], "calls": log["model_calls"]}


def worker_main(a):
    proto = os.fdopen(os.dup(1), "w", buffering=1)
    os.dup2(2, 1)  # stray prints -> worker log
    import engine as eng
    root = Path(a.out_root)
    e = eng.Engine(root / "_cache", compile=a.compile, attention=a.attention, lora=a.lora, lora_scale=a.lora_scale)
    proto.write(json.dumps({"ready": True, "load_sec": round(e.load_seconds, 1), "accel": e.accel}) + "\n")
    for line in sys.stdin:
        unit = json.loads(line)
        try:
            res = run_unit(e, unit, root / unit["subroot"] if unit.get("subroot") else root, a.smoke)
            res["ok"] = True
        except Exception:
            traceback.print_exc()
            res = {"ok": False, "variant": unit["variant"], "error": traceback.format_exc()[-1500:]}
        proto.write(json.dumps(res) + "\n")


# ----------------------------------------------------------------------------------------------------------
# Coordinator side
# ----------------------------------------------------------------------------------------------------------

def read_mp4(path):
    from morph_study_contract import HEIGHT, WIDTH
    raw = subprocess.run(["ffmpeg", "-loglevel", "error", "-i", str(path), "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
                         capture_output=True, check=True).stdout
    return np.frombuffer(raw, np.uint8).reshape(-1, HEIGHT, WIDTH, 3)


_LPIPS = []


def lpips_mean(a, b):
    try:
        import torch
        if not _LPIPS:
            import lpips
            _LPIPS.append(lpips.LPIPS(net="alex", verbose=False).eval())
        net = _LPIPS[0]
        vals = []
        with torch.no_grad():
            for x, y in zip(a, b):
                tx = torch.from_numpy(x).permute(2, 0, 1)[None].float() / 127.5 - 1
                ty = torch.from_numpy(y).permute(2, 0, 1)[None].float() / 127.5 - 1
                vals.append(float(net(tx, ty)))
        return round(float(np.mean(vals)), 4), int(np.argmax(vals)), round(float(np.max(vals)), 4)
    except Exception as e:
        _LPIPS.append(None) if not _LPIPS else None
        return f"unavailable: {type(e).__name__}", None, None


def diff(a, b):
    a16, b16 = a.astype(np.int16), b.astype(np.int16)
    mse = float(np.mean((a16 - b16) ** 2))
    lp, worst, worst_v = lpips_mean(a, b)
    return {"identical": bool(np.array_equal(a, b)), "max_abs": int(np.abs(a16 - b16).max()),
            "mae": round(float(np.mean(np.abs(a16 - b16))), 3),
            "psnr": None if mse == 0 else round(10 * np.log10(255 ** 2 / mse), 2),
            "lpips": lp, "lpips_worst_frame": worst, "lpips_worst": worst_v}


def seg_lengths(stride=1):
    """Generated length per segment of the default 49-frame plan (stride > 1: reduced_length)."""
    import run_chained_morph as cm
    from engine import reduced_length
    _, _, segs = cm.plan_segments(49)
    return [L if stride == 1 else reduced_length(b - a + 1, stride) for a, b, L, _ in segs]


def summarize(root, variants, phase_wall, smoke):
    base_dir = root / "baseline_40step"
    base_raw = np.load(base_dir / "frames_raw.npz")["frames"] if (base_dir / "frames_raw.npz").exists() else None
    rows, out = [], {}
    for v in variants:
        p = root / v / "log.json"
        if not p.exists():
            out[v] = {"error": "missing"}
            continue
        log = json.loads(p.read_text())
        raw = np.load(root / v / "frames_raw.npz")["frames"]
        entry = {k: log.get(k) for k in ("render_sec", "segments_sec_sum", "seams_sec", "segment_sec", "model_calls",
                                         "full_calls", "skipped_calls", "full_res_equiv_calls", "peak_alloc_gb",
                                         "peak_reserved_gb", "engine_load_sec", "accel", "cache_counters")}
        if v in PARALLEL:
            wall_file = root / v / "wall.json"
            pw = (phase_wall or {}).get(v)
            if pw is not None:
                wall_file.write_text(json.dumps({"wall_parallel_sec": pw}))
            elif wall_file.exists():
                pw = json.loads(wall_file.read_text())["wall_parallel_sec"]
            entry["wall_parallel_sec"] = pw
            entry["parallel_segment_sec"] = log.get("parallel_segment_sec")
        if base_raw is not None and v != "baseline_40step":
            entry["vs_baseline_raw"] = diff(raw, base_raw)
        if v == "attempt_reuse" and (root / "attempt_scratch/frames_raw.npz").exists():
            entry["vs_attempt_scratch_raw"] = diff(raw, np.load(root / "attempt_scratch/frames_raw.npz")["frames"])
        out[v] = entry
    if base_raw is not None and not smoke and "baseline_40step" in out:
        out["baseline_40step"]["vs_original_mp4"] = diff(read_mp4(base_dir / "out.mp4"), read_mp4(ORIGINAL / "out.mp4"))
        out["baseline_40step"]["vs_original_raw_mp4"] = diff(read_mp4(base_dir / "out_raw.mp4"),
                                                             read_mp4(ORIGINAL / "out_raw.mp4"))
    (root / "summary.json").write_text(json.dumps(out, indent=1))
    base_t = out.get("baseline_40step", {}).get("render_sec") or float("nan")
    lines = ["| variant | wall s | speedup | model calls (full / skipped) | full-res-equiv calls | peak alloc GB | "
             "LPIPS vs baseline | PSNR vs baseline |", "|---|---|---|---|---|---|---|---|"]
    for v, e in out.items():
        if "error" in e:
            lines.append(f"| {v} | FAILED | | | | | | |")
            continue
        wall = e.get("wall_parallel_sec") or e["render_sec"]
        vb = e.get("vs_baseline_raw", {})
        lines.append(f"| {v} | {wall:.1f} | {base_t / wall:.2f}x | {e['model_calls']} ({e['full_calls']} / "
                     f"{e['skipped_calls']}) | {e['full_res_equiv_calls']} | {e['peak_alloc_gb']} | "
                     f"{vb.get('lpips', '-')} | {vb.get('psnr', '-')} |")
    (root / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines), flush=True)
    return out


def coordinator(a):
    root = Path(a.out_root)
    root.mkdir(parents=True, exist_ok=True)
    variants = a.variants or ALL
    units = [{"variant": v, "kind": "clip", "deps": [d for d in DEPS.get(v, []) if d in variants]}
             for v in PHASE1 + SINGLE2 if v in variants]
    prev = [u["variant"] for u in units]  # parallel variants run alone, one after another, after all clips
    for v in PARALLEL:
        if v not in variants:
            continue
        knobs = KNOBS.get(v, {})
        seg_len = seg_lengths(knobs.get("stride", 1))
        order = sorted(range(len(seg_len)), key=lambda i: -seg_len[i])  # longest first (LPT)
        for sub in (["_warm"] if knobs.get("warm") else []) + [""]:
            tag = f"{sub}/{v}" if sub else v
            segs = [f"{tag}#seg{i}" for i in order]
            units += [{"variant": v, "subroot": sub, "kind": "segment", "segment": i, "id": f"{tag}#seg{i}",
                       "deps": prev} for i in order]
            last = segs
            if knobs.get("parallel_seams"):
                last = [f"{tag}#seam{i}" for i in range(len(seg_len) - 1)]
                units += [{"variant": v, "subroot": sub, "kind": "seam", "seam": i, "id": last[i], "deps": segs}
                          for i in range(len(last))]
            units.append({"variant": v, "subroot": sub, "kind": "finalize", "id": tag, "deps": last})
            prev = [tag]
    for u in units:
        u.setdefault("id", u["variant"])
    cond = threading.Condition()
    done, failed, pending = set(), set(), list(units)
    phase = {}
    logs = root / "_logs"
    logs.mkdir(exist_ok=True)

    def worker(gpu):
        cmd = (f"cd {REPO} && source scripts/env_gpu.sh {gpu} && exec \"$RT\" {HERE / 'run_matrix.py'} --worker "
               f"--out-root {root}" + (" --smoke" if a.smoke else "") + (" --compile" if a.compile else "")
               + (f" --attention {a.attention}" if a.attention else "")
               + (f" --lora {a.lora} --lora-scale {a.lora_scale}" if a.lora else ""))
        with open(logs / f"worker_gpu{gpu}.log", "a") as lf:
            p = subprocess.Popen(["bash", "-c", cmd], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=lf,
                                 text=True, bufsize=1)
            ready = json.loads(p.stdout.readline() or '{"ready": false}')
            print(f"[gpu{gpu}] ready {ready}", flush=True)
            if not ready.get("ready"):
                return
            while True:
                with cond:
                    while True:
                        if not pending:
                            unit = None
                            break
                        ok = [u for u in pending if set(u["deps"]) <= done]
                        dead = [u for u in pending if set(u["deps"]) & failed]
                        for u in dead:
                            pending.remove(u)
                            failed.add(u["id"])
                        if ok:
                            unit = ok[0]
                            pending.remove(unit)
                            break
                        if dead:
                            cond.notify_all()
                            continue
                        cond.wait()
                    if unit is not None and unit["kind"] in ("segment", "seam") and not unit.get("subroot"):
                        phase.setdefault(unit["variant"], {}).setdefault("start", time.monotonic())
                if unit is None:
                    break
                t = time.monotonic()
                print(f"[gpu{gpu}] start {unit['id']}", flush=True)
                p.stdin.write(json.dumps(unit) + "\n")
                res = json.loads(p.stdout.readline() or '{"ok": false, "error": "worker died"}')
                print(f"[gpu{gpu}] done {unit['id']} {time.monotonic() - t:.1f}s {json.dumps(res)[:400]}", flush=True)
                with cond:
                    (done if res.get("ok") else failed).add(unit["id"])
                    if unit["kind"] == "finalize" and not unit.get("subroot"):
                        phase[unit["variant"]]["end"] = time.monotonic()
                    cond.notify_all()
            p.stdin.close()
            p.wait()

    threads = [threading.Thread(target=worker, args=(g,)) for g in a.gpus]
    for th in threads:
        th.start()
    for th in threads:
        th.join()
    wall = {v: round(ph["end"] - ph["start"], 2) for v, ph in phase.items() if "end" in ph}
    for v, w in wall.items():  # write now: summarize (CPU LPIPS) can take minutes
        (root / v / "wall.json").write_text(json.dumps({"wall_parallel_sec": w}))
    print(f"failed: {sorted(failed)}  parallel wall: {wall}", flush=True)
    summarize(root, [v for v in ALL if v in variants or (root / v / "log.json").exists()], wall, a.smoke)
    return int(bool(failed))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gpus", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--variants", nargs="+", choices=ALL)
    ap.add_argument("--out-root", default=None)
    ap.add_argument("--smoke", action="store_true", help="4-step segments, scaled-down reuse steps, out-root _smoke")
    ap.add_argument("--compile", action="store_true", help="torch.compile repeated blocks (if it works)")
    ap.add_argument("--attention", default=None, help="diffusers attention backend, e.g. sage (if installed)")
    ap.add_argument("--lora", default=None, help="fuse this distill LoRA into every worker's transformer")
    ap.add_argument("--lora-scale", type=float, default=1.0)
    ap.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    ap.add_argument("--summarize-only", action="store_true")
    a = ap.parse_args()
    if a.out_root is None:
        a.out_root = str(OUT_ROOT / "_smoke" if a.smoke else OUT_ROOT)
    if a.worker:
        return worker_main(a)
    if a.summarize_only:
        summarize(Path(a.out_root), a.variants or ALL, None, a.smoke)
        return 0
    if any(g not in (1, 2, 4) for g in a.gpus):
        ap.error("only GPUs 1, 2, 4 may be used (0/3/7 and 5/6 belong to other jobs)")
    return coordinator(a)


if __name__ == "__main__":
    raise SystemExit(main())
