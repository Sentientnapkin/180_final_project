#!/usr/bin/env python3
"""Workstream D (next-gen phase 2): counterfactual transformation schedules (temporal controllability).

Same source, animal, seed and recipe (B5 = lx2v4); ONLY the requested schedule changes (Early / Centered / Late).

ONE schedule -> conditioning function (``schedule_conditioning``). Every time-indexed piece of the frozen recipe is
defined once, on the frozen recipe's own (canonical) schedule, and re-timed for a requested schedule by a single
piecewise-linear time warp phi: new frame -> canonical frame that maps the schedule's landmarks
(0, onset a, arrival b[, return onset c, recovery d], n-1) of the requested spec onto the canonical spec's:
  envelope progress    p_new(f)      = p_canon(phi(f))                  (T-v2 envelope clock, morph_envelope)
  source locks         first group   = {f : phi(f) <= last canonical human-lock frame}, last group likewise
  keyframe placement   key frame     = round(phi^-1(canonical key frame)); the SAME key images, re-timed
  J-3way ramps         W_new[slot]   = mean_{f in slot} W_canon[slot(phi(f))]  (per-frame linear interp, renormed)
  endpoint anchoring   e_new[slot]   = the same warp of the canonical per-slot whole-frame anchor weights
  m_return start slot  slot(ceil(phi^-1(first frame of the canonical m_return slot)))      (beach J3 4th condition)
  plate-fill window    (cal) the fb_plate_fill t0/t1 opening evaluated at the warped canonical role frame
Centered = the canonical spec -> phi = identity -> bit-identical to the frozen bundle / weights (asserted in `check`).

Re-timed keys: the keys are Qwen edits of the SOURCE frame at their canonical frame, so their subject pose / position
and background belong to that frame. A key moved to frame f' keeps its subject pixels (|key - plate[f]| > 28, the
bundle's own threshold), translated / scaled with the source runner box (cx, foot, height) from f to f' and composited
over the clean plate of f' (no regeneration; no Qwen calls).

  ws_d.py check                              Centered conditioning == frozen beach / cal bundles (CPU)
  ws_d.py bundles                            build every task x schedule bundle (CPU)
  ws_d.py render --gpu G [--compile]         lx2v4 renders (runs/<task>_<sched>_s<seed>/out.mp4)
  ws_d.py score  [--device cuda]             eval-bench + structural + schedule_eval scoring
  ws_d.py report                             table, figure, stacked mp4s, WS_D_REPORT.md
Run from scripts/ after `source env_gpu.sh G`.
"""
import argparse
import json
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

WORK = Path("/data/backups/rganapa/Sebastian")
MR = WORK / "morph_runs"
OUT = MR / "next_gen_opt/phase2_algorithms/ws_d"
DELIV = WORK / "180_final_project/deliverables/next_gen/ws_d"
FR2 = MR / "visual_experiments/frontier_r2"
FB = MR / "football/renders"
STEP2 = MR / "eval_framework/credibility_run/step2_fair_baselines"
ORDER = ("early", "centered", "late")

# ---------------------------------------------------------------------------------------------- canonical recipes
# beach frontier_r2 hf_soft_k4t50 (settings.json + cfg/j3_k1smooth.json + run_r2b endpoint weights)
BEACH_J3 = [[1, 0, 0], [1, 0, 0], [0.75, 0.25, 0], [0.45, 0.45, 0.1], [0.2, 0.55, 0.25], [0.05, 0.35, 0.6],
            [0, 0.1, 0.9], [0, 0, 1], [0, 0, 1], [0, 0.4, 0.6], [0.1, 0.55, 0.35], [0.5, 0.45, 0.05], [1, 0, 0]]
BEACH_ENDPOINT = [1, 1] + [0] * 10 + [1]

TASKS_D = {
    "beach": dict(n=49, canon="sched_sym_242", seeds=(0, 1),
                  schedules={"early": "sched_early_long", "centered": "sched_sym_242", "late": "sched_late_fast"}),
    # cal: output time (player -> golden bear). Early: onset -8 f, 25 f ramp, 50 f bear hold. Late: onset +20 f,
    # 25 f ramp (compressed), arrival 59 (bear just before the end-zone run-in). Centered = the frozen c4 timing.
    "cal": dict(n=81, canon="h2a:14,52", seeds=(15, 5),
                schedules={"early": "h2a:6,30", "centered": "h2a:14,52", "late": "h2a:34,58"}),
}


def canonical(task):
    """The frozen recipe's time-indexed conditioning, in OUTPUT time."""
    import morph_envelope as me
    if task == "beach":
        kd = FR2 / "beach/keyframes_halfface"
        return dict(
            n=49, spec="sched_sym_242", progress=me.keyed_progress(49, 4, 21, 28, 44),
            groups=me.parse_frames("0-4,13,21,28,37,44-48"), keys=[kd / f"k{i}.png" for i in range(6)],
            j3=np.asarray(BEACH_J3, np.float64), endpoint=np.asarray(BEACH_ENDPOINT, np.float64), m_return_slot=9,
            erode=[12, 7, 7, 7], key_top=[0.70, 0.85, 0.85, 0.50], one_way=False, facing="right",
            frozen=FR2 / "beach/bundles/hf_soft_k4t50")
    if task == "cal":
        from fb_shots import ENDPOINT_OW81, J3_PRESETS
        kd = FB / "cal_hl1_81w/keyframes"
        n = 81
        role_groups = me.parse_frames("0,12,36,52,64,76-80")  # role time (animal first), k0..k5
        groups = [sorted(n - 1 - f for f in g) for g in role_groups[::-1]]  # output time: k5 (source) ... k0
        return dict(
            n=n, spec="h2a:14,52", progress=me.one_way_progress(n, 28, 66)[::-1].copy(),
            groups=groups, keys=[kd / f"k{i}.png" for i in range(6)][::-1],  # output-order key images
            j3=np.asarray(J3_PRESETS["late"][::-1], np.float64),
            endpoint=np.asarray([float(v) for v in ENDPOINT_OW81.split(",")][::-1], np.float64), m_return_slot=None,
            erode=[12, 7, 0, 0], key_top=[1, 0.85, 0.85, 0.5], one_way=True, facing="right",
            fill=dict(t0=28, t1=62, margin=14), frozen=FB / "cal_hl1_81w/bundles/c4", shot="cal_hl1_81w")
    raise KeyError(task)


# ---------------------------------------------------------------------------------------------- schedule -> warp
def landmarks(spec, n):
    """Schedule landmarks in frames: rt -> (0, a, b, c, d, n-1); one-way -> (0, a, b, n-1)."""
    from eval_bench.timing import SCHEDULES, parse_schedule
    parse_schedule(spec, n)  # validates
    kind, _, args = SCHEDULES.get(spec, spec).partition(":")
    v = [int(x) for x in args.split(",")]
    if kind not in ("rt", "h2a", "a2h"):
        raise ValueError(f"no landmarks for {spec}")
    return (kind, np.asarray([0, *v, n - 1], np.float64))


def time_warp(spec, canon_spec, n):
    """phi[f] = canonical frame (float) for each frame f of the requested schedule; phi_inv(x) the inverse."""
    k1, L = landmarks(spec, n)
    k0, Lc = landmarks(canon_spec, n)
    if k1 != k0:
        raise ValueError(f"schedule kind {k1} != canonical {k0}")
    phi = np.interp(np.arange(n, dtype=np.float64), L, Lc)
    return phi, (lambda x: np.interp(x, Lc, L))


def vae_slot(f):
    f = np.asarray(f)
    return np.where(f == 0, 0, (f + 3) // 4)


def warp_slots(W, phi):
    """Per-slot table [S, C] -> per-frame (constant inside a slot) -> sampled at phi (linear) -> slot means."""
    W = np.asarray(W, np.float64)
    if W.ndim == 1:
        W = W[:, None]
    n = len(phi)
    slots = vae_slot(np.arange(n))
    per_frame = W[slots]
    sampled = np.stack([np.interp(phi, np.arange(n), per_frame[:, c]) for c in range(W.shape[1])], 1)
    out = np.stack([sampled[slots == s].mean(0) for s in range(int(slots.max()) + 1)])
    return out


def schedule_conditioning(task, spec):
    """THE schedule -> conditioning function: everything time-indexed is the canonical recipe re-timed by phi."""
    c = canonical(task)
    n = c["n"]
    phi, phi_inv = time_warp(spec, c["spec"], n)
    ident = np.allclose(phi, np.arange(n))
    frames = np.arange(n)
    progress = np.interp(phi, frames, c["progress"])
    g0, gl = c["groups"][0], c["groups"][-1]
    first = [int(f) for f in frames if phi[f] <= max(g0) + 1e-9]
    last = [int(f) for f in frames if phi[f] >= min(gl) - 1e-9]
    interior = [[int(np.floor(phi_inv(g[0]) + 0.5))] for g in c["groups"][1:-1]]
    groups = [first, *interior, last]
    flat = [g[0] for g in groups[1:-1]]
    if not (max(first) < flat[0] and all(a < b for a, b in zip(flat[:-1], flat[1:])) and flat[-1] < min(last)):
        raise ValueError(f"{task} {spec}: key groups collide {groups}")
    j3 = warp_slots(c["j3"], phi)
    j3 = j3 / j3.sum(1, keepdims=True)
    endpoint = warp_slots(c["endpoint"], phi)[:, 0]
    out = dict(task=task, spec=spec, n=n, identity=bool(ident), phi=phi, progress=progress, groups=groups,
               key_src_frames=[g[0] for g in c["groups"]], key_frames=fmt_groups(groups),
               j3=np.round(j3, 6), endpoint=np.round(endpoint, 6), endpoint_str=",".join(fmt_w(v) for v in endpoint))
    if c["m_return_slot"] is not None:
        first_frame = 4 * c["m_return_slot"] - 3
        out["m_return_slot"] = int(vae_slot(int(np.ceil(phi_inv(first_frame) - 1e-9))))
    if "fill" in c:  # canonical ROLE frame for every role frame of the new schedule (role r <-> output n-1-r)
        out["fill_role_canon"] = (n - 1) - phi[::-1]
    return out


def fmt_w(v):
    v = round(float(v), 6)
    return str(int(v)) if v == int(v) else f"{v:g}"


def fmt_groups(groups):
    return ",".join(f"{g[0]}-{g[-1]}" if len(g) > 1 else str(g[0]) for g in groups)


# ---------------------------------------------------------------------------------------------- bundles
def runner_track(r1):
    """(cx, foot_y, height) per frame from the source runner masks (morph_envelope._boxes: smoothed)."""
    import morph_envelope as me
    b = me._boxes(r1.astype(bool))
    return b[:, 0], b[:, 1], b[:, 3]


def retime_key(rgb, plate, fc, fn, track, threshold=28):
    """Move a key's subject (|key - plate[fc]| > threshold, the bundle's own lock threshold) from frame fc to fn
    following the source runner box; composite over plate[fn]."""
    import cv2
    from build_beach_bundle import animal_fg
    if fc == fn:
        return rgb
    cx, foot, h = track
    fg = animal_fg(rgb[None], plate[fc:fc + 1], threshold=threshold)[0]
    fg = cv2.dilate(fg.astype(np.uint8), np.ones((5, 5), np.uint8))
    s = float(np.clip(h[fn] / max(h[fc], 1.0), 0.8, 1.25))
    M = np.array([[s, 0, cx[fn] - s * cx[fc]], [0, s, foot[fn] - s * foot[fc]]], np.float32)
    H, W = fg.shape
    wr = cv2.warpAffine(rgb, M, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    wm = cv2.warpAffine(fg, M, (W, H), flags=cv2.INTER_NEAREST) > 0
    out = plate[fn].copy()
    out[wm] = wr[wm]
    return out


def _read_rgb(p, shape):
    import cv2
    im = cv2.imread(str(p), cv2.IMREAD_COLOR)
    if im.shape[:2] != shape[:2]:
        im = cv2.resize(im, (shape[1], shape[0]), interpolation=cv2.INTER_AREA)
    return cv2.cvtColor(im, cv2.COLOR_BGR2RGB)


def plate_fill_warped(video, mask, plate, foot, canon_role, t0, t1, margin):
    """fb_plate_fill.fill (role time) with each role frame's opening evaluated at its canonical role frame."""
    import cv2
    from fb_plate_fill import _rows
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * margin + 1,) * 2)
    stats = []
    for f in range(len(video)):
        rc = float(canon_role[f])
        if rc >= t1 - 1e-9:
            continue
        gen = mask[f] > 127
        if not gen.any():
            stats.append(0.0)
            continue
        fp = cv2.dilate((foot[f] > 0.5).astype(np.uint8), k).astype(bool)
        region = gen & ~fp
        if rc >= t0 - 1e-9:
            fy, _ = _rows(fp)
            ey, _ = _rows(gen)
            if fy is None or ey is None:
                continue
            t = (rc - t0 + 1) / max(t1 - t0, 1)
            cut = int(round(fy - t * (fy - ey)))
            rows = np.zeros_like(region)
            rows[:max(cut, 0)] = True
            region &= rows
        video[f][region] = plate[f][region]
        mask[f][region] = 0
        stats.append(round(float(region.mean() * 100), 2))
    return stats


def build_conditioning_bundle(task, spec, out_dir):
    """Schedule -> bundle.npz / regions.npz / j3.json / conditioning.json in out_dir (no hand edits per schedule)."""
    import cv2
    import morph_envelope as me
    from morph_study_bundle import write_npz
    cond = schedule_conditioning(task, spec)
    c = canonical(task)
    n = c["n"]
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    with np.load(c["frozen"] / "bundle.npz") as z:
        metadata = z["metadata"]
    if task == "beach":
        from eval_bench.baselines.tasks import TASKS
        with np.load(TASKS["beach"]["task"]) as t:
            T = {k: t[k] for k in ("source", "clean_plate", "head", "torso", "limbs")}
        with np.load(c["frozen"] / "regions.npz") as r:
            R = {k: r[k] for k in r.files if k != "corridor"}
        keys = [_read_rgb(p, T["source"].shape[1:]) for p in c["keys"]]
        track = runner_track(R["r1"])
        retimed = []
        for i in range(1, 5):
            fc, fn = cond["key_src_frames"][i], cond["groups"][i][0]
            keys[i] = retime_key(keys[i], T["clean_plate"], fc, fn, track)
            retimed.append({"key": f"k{i}", "from": fc, "to": fn})
        video, mask, env, rep = me.build_bundle(T, R, cond["progress"], keys, cond["key_frames"], None, c["facing"],
                                                20, 0.25, c["erode"], key_top=c["key_top"], one_way=False)
        write_npz(out_dir / "bundle.npz", video=video, mask=mask, metadata=metadata)
        write_npz(out_dir / "regions.npz", **{**R, "corridor": env})
        j3 = cond["j3"]
    else:
        d = FB / c["shot"]
        with np.load(d / "assets/task.npz") as t:
            src, plate = t["source"], t["clean_plate"]
        with np.load(d / "assets/regions.npz") as r:
            R = {k: r[k] for k in r.files}
        # role time = reversed output time (fb_render.reversed_inputs / flip_bundle)
        Tr = {"source": src[::-1].copy(), "clean_plate": plate[::-1].copy()}
        Rr = {k: (v[::-1].copy() if v.ndim >= 3 and len(v) == n else v) for k, v in R.items()}
        kk = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (31, 31))  # fb_render.lion_env_mask runner_px=15
        lion = np.stack([fp | cv2.dilate(x.astype(np.uint8), kk).astype(bool)
                         for fp, x in zip(Rr["animal_alpha"] > 0.5, Rr["r1"].astype(bool))])
        lion = lion.astype(np.float32) > 0.5
        keys_out = [_read_rgb(p, src.shape[1:]) for p in c["keys"]]  # output order: k5 .. k0
        track = runner_track(R["r1"])
        retimed = []
        role_erode = c["erode"]  # role order k1..k4 -> output keys index 4..1
        for i in range(1, 5):
            role_k = 5 - i
            if role_erode[role_k - 1] <= 0:
                continue
            fc, fn = cond["key_src_frames"][i], cond["groups"][i][0]
            keys_out[i] = retime_key(keys_out[i], plate, fc, fn, track)
            retimed.append({"key": f"k{role_k}", "from": fc, "to": fn})
        role_groups = [sorted(n - 1 - f for f in g) for g in cond["groups"][::-1]]
        role_keys = keys_out[::-1]
        progress_role = cond["progress"][::-1].copy()
        video, mask, env, rep = me.build_bundle(Tr, Rr, progress_role, role_keys, fmt_groups(role_groups), lion,
                                                c["facing"], 20, 0.25, c["erode"], key_top=c["key_top"], one_way=True)
        fl = c["fill"]
        rep["plate_fill_pct"] = plate_fill_warped(video, mask, Tr["clean_plate"], Rr["animal_alpha"],
                                                  cond["fill_role_canon"], fl["t0"], fl["t1"], fl["margin"])
        video, mask, env = video[::-1].copy(), mask[::-1].copy(), env[::-1].copy()
        write_npz(out_dir / "bundle.npz", video=video, mask=mask, metadata=metadata)
        write_npz(out_dir / "regions.npz", **{**R, "corridor": env})
        j3 = cond["j3"]
        (out_dir / "j3_oneway.json").write_text(json.dumps({"weights": j3.tolist()}))
    (out_dir / "j3.json").write_text(json.dumps({"weights": j3.tolist()}))
    meta = {k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in cond.items() if k not in ("phi",)}
    meta.update(phi=np.round(cond["phi"], 3).tolist(), retimed_keys=retimed,
                invariants={k: v for k, v in rep.items() if k not in ("boxes",)},
                generate_pct=round(100 * float((mask == 255).mean()), 3))
    (out_dir / "conditioning.json").write_text(json.dumps(meta, indent=1, default=float) + "\n")
    envelope_sheet(video, mask, cond, out_dir / "conditioning.jpg")
    return cond


def envelope_sheet(video, mask, cond, path):
    import cv2
    n = len(video)
    tiles = []
    for f in np.linspace(0, n - 1, 14).round().astype(int):
        im = video[f].copy()
        im[mask[f] == 255] = (im[mask[f] == 255] * 0.4 + np.array([0, 160, 255]) * 0.6).astype(np.uint8)
        im = cv2.cvtColor(cv2.resize(im, (208, 120), interpolation=cv2.INTER_AREA), cv2.COLOR_RGB2BGR)
        key = any(f in g for g in cond["groups"][1:-1])
        cv2.putText(im, f"f{f} p={cond['progress'][f]:.2f}{' KEY' if key else ''}", (3, 13),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
        tiles.append(im)
    cv2.imwrite(str(path), np.vstack([np.hstack(tiles[:7]), np.hstack(tiles[7:])]))


def bundle_dir(task, sched):
    return OUT / "bundles" / f"{task}_{sched}"


def run_dir(task, sched, seed):
    return OUT / "runs" / f"{task}_{sched}_s{seed}"


def cmd_bundles(a):
    for task, td in TASKS_D.items():
        if a.task and task != a.task:
            continue
        for sched, spec in td["schedules"].items():
            t0 = time.monotonic()
            cond = build_conditioning_bundle(task, spec, bundle_dir(task, sched))
            print(json.dumps({"task": task, "sched": sched, "spec": spec, "key_frames": cond["key_frames"],
                              "endpoint": cond["endpoint_str"], "m_return_slot": cond.get("m_return_slot"),
                              "sec": round(time.monotonic() - t0, 1)}), flush=True)


def cmd_check(a):
    """Centered (identity warp) must reproduce the frozen bundles and weights exactly."""
    import tempfile
    res = {}
    for task, td in TASKS_D.items():
        c = canonical(task)
        cond = schedule_conditioning(task, td["schedules"]["centered"])
        assert cond["identity"], task
        assert np.allclose(cond["j3"], c["j3"]) and np.allclose(cond["endpoint"], c["endpoint"]), task
        d = Path(tempfile.mkdtemp(dir=os.environ.get("TMPDIR")))
        build_conditioning_bundle(task, td["schedules"]["centered"], d)
        r = {}
        with np.load(d / "bundle.npz") as x, np.load(c["frozen"] / "bundle.npz") as y:
            for k in ("video", "mask"):
                r[k + "_equal"] = bool(np.array_equal(x[k], y[k]))
                r[k + "_diff_px"] = int((x[k] != y[k]).reshape(len(x[k]), -1).any(-1).sum()) if not r[k + "_equal"] \
                    else 0
        with np.load(d / "regions.npz") as x, np.load(c["frozen"] / "regions.npz") as y:
            r["regions_equal"] = {k: bool(np.array_equal(x[k], y[k])) for k in y.files if k in x.files}
        if task == "cal":
            fz = json.loads((c["frozen"] / "j3_oneway.json").read_text())["weights"]
            r["j3_equal_frozen_file"] = bool(np.allclose(np.asarray(fz), cond["j3"]))
        else:
            fz = json.loads((FR2 / "cfg/j3_k1smooth.json").read_text())["weights"]
            r["j3_equal_frozen_file"] = bool(np.allclose(np.asarray(fz), cond["j3"]))
        r["endpoint"] = cond["endpoint_str"]
        res[task] = r
        print(task, json.dumps(r), flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "centered_identity_check.json").write_text(json.dumps(res, indent=1))


# ---------------------------------------------------------------------------------------------- render
def run_argv(task, sched, seed, steps):
    from eval_bench.baselines.render import beach_argv
    cond = json.loads((bundle_dir(task, sched) / "conditioning.json").read_text())
    b = bundle_dir(task, sched)
    if task == "beach":
        argv = beach_argv(seed, steps)
        argv += ["--m_return_from_slot", str(cond["m_return_slot"])]
    else:
        import fb_render
        argv = fb_render.shot_argv(canonical(task)["shot"], str(b), seed, steps)  # reads b/j3_oneway.json
    rep = {"--bundle": f"{b}/bundle.npz", "--regions": f"{b}/regions.npz", "--xattn_weights": str(b / "j3.json"),
           "--endpoint_weights": cond["endpoint_str"]}
    for k, v in rep.items():
        argv[argv.index(k) + 1] = v
    return argv


def cmd_render(a):
    import torch
    from dataclasses import replace
    import anchored
    import engine as eng
    from eval_bench.baselines.render import write_mp4
    if os.environ.get("CUDA_VISIBLE_DEVICES") != str(a.gpu):
        raise SystemExit("source scripts/env_gpu.sh <gpu> first")
    e = eng.Engine(str(MR / "speed/_cache"), compile=a.compile, lora=anchored.LORA)
    r = anchored.AnchoredRenderer(e)
    knobs, _ = anchored.PRESETS["lx2v4"]
    opts = replace(eng.RenderOptions(), **knobs)
    warmed = not a.compile
    jobs = []
    for task, td in TASKS_D.items():
        if a.task and task != a.task:
            continue
        seeds = [int(s) for s in a.seeds.split(",")] if a.seeds else td["seeds"]
        for seed in seeds:
            for sched in ORDER:
                jobs.append((task, sched, seed))
    for task, sched, seed in jobs:
        d = run_dir(task, sched, seed)
        if (d / "out.mp4").exists():
            continue
        try:
            args = anchored.parse_anchored(run_argv(task, sched, seed, opts.steps))
            if not warmed:
                r.render(args, opts, None)
                warmed = True
            torch.cuda.reset_peak_memory_stats()
            t0 = time.monotonic()
            frames, st = r.render(args, opts, None)
            st.update(task=task, sched=sched, spec=TASKS_D[task]["schedules"][sched], seed=seed, gpu=a.gpu,
                      wall=round(time.monotonic() - t0, 1), compile=a.compile, preset="lx2v4",
                      peak_vram_gb=round(torch.cuda.max_memory_reserved() / 2 ** 30, 1),
                      argv_overrides={"bundle": str(bundle_dir(task, sched))})
            d.mkdir(parents=True, exist_ok=True)
            write_mp4(d / "out.mp4", eng.to_uint8(frames) if frames.dtype != np.uint8 else frames)
            (d / "log.json").write_text(json.dumps(st, indent=1, default=str))
            print(json.dumps({"run": d.name, "render_sec": st["render_sec"]}), flush=True)
        except Exception:
            traceback.print_exc()
            print(json.dumps({"job": [task, sched, seed], "error": traceback.format_exc()[-600:]}), flush=True)


# ---------------------------------------------------------------------------------------------- score
def all_runs():
    for task, td in TASKS_D.items():
        for seed in td["seeds"]:
            for sched in ORDER:
                yield task, sched, seed


def cmd_score(a):
    from eval_bench import structural as ST
    from eval_bench.baselines.fair import summarize
    from eval_bench.baselines.tasks import TASKS
    from eval_bench.common import Models, read_clip, write_clip
    from eval_bench.eval_v2 import Task as V2Task, load_clip
    from eval_bench.metrics import composite
    from eval_bench.score import TaskCtx, score_clip
    models = Models(a.device)
    ctxs, v2 = {}, {}
    for task, sched, seed in all_runs():
        d = run_dir(task, sched, seed)
        if not (d / "out.mp4").exists() or ((d / "score.json").exists() and not a.force):
            continue
        t = TASKS[task]
        spec = TASKS_D[task]["schedules"][sched]
        if task not in ctxs:
            ctxs[task] = TaskCtx(t["task"], t["score_refs"], models, animal=t["animal"])
            v2[task] = V2Task(t["task"])
        ctx, vt = ctxs[task], v2[task]
        out, _ = read_clip(d / "out.mp4", size=(ctx.w, ctx.h))
        write_clip(d / "comp.mp4", composite(out, ctx.src, ctx.reg["r3"]))
        rec = {"task": task, "sched": sched, "seed": seed, "spec": spec}
        for tag, p in (("native", d / "out.mp4"), ("comp", d / "comp.mp4")):
            r = score_clip(p, ctx, spec)
            (d / f"score_{tag}.json").write_text(json.dumps(r, indent=1))
            rec[tag] = summarize(r, task == "beach")
            rec[tag]["s_hat"] = r["s_hat"]
        fg = ST.generated_fg(load_clip(d / "out.mp4", vt), vt.plate, vt.allowed, vt.reg["geo"], vt.height,
                             vt.nontarget)
        sd = ST.detect(fg, vt.height, allowed=vt.allowed)
        rec["structural"] = {k: sd.get(k) for k in ("flag", "fired", "bad_runs")}
        (d / "score.json").write_text(json.dumps(rec, indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist")
                                                 else str(o)))
        print(task, sched, seed, "pass", rec["comp"]["pass"], "struct", sd.get("flag"), flush=True)


# ---------------------------------------------------------------------------------------------- report
def load_scores():
    rows = {}
    for task, sched, seed in all_runs():
        p = run_dir(task, sched, seed) / "score.json"
        if p.exists():
            rows[(task, sched, seed)] = json.loads(p.read_text())
    return rows


def counterfactual(rows, view="comp"):
    from eval_bench.schedule_eval import score_counterfactual
    res = {}
    for task, td in TASKS_D.items():
        for seed in td["seeds"]:
            rs = [rows.get((task, s, seed)) for s in ORDER]
            if any(r is None for r in rs):
                continue
            cf = score_counterfactual([r[view]["s_hat"] for r in rs], [td["schedules"][s] for s in ORDER],
                                      names=list(ORDER))
            res[f"{task}_s{seed}"] = cf
    return res


def fig_curves(rows, path, view="comp"):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from eval_bench.timing import parse_schedule, smooth
    cols = {"early": "#2a6fdb", "centered": "#444444", "late": "#d9480f"}
    panels = [(t, s) for t, td in TASKS_D.items() for s in td["seeds"] if all((t, x, s) in rows for x in ORDER)]
    fig, axes = plt.subplots(1, len(panels), figsize=(5.2 * len(panels), 3.8), squeeze=False)
    for ax, (task, seed) in zip(axes[0], panels):
        td = TASKS_D[task]
        for sched in ORDER:
            r = rows[(task, sched, seed)]
            g, _ = parse_schedule(td["schedules"][sched], td["n"])
            sh = smooth(np.asarray(r[view]["s_hat"], float))
            ax.plot(g, color=cols[sched], ls="--", lw=1.2, alpha=0.8)
            ax.plot(sh, color=cols[sched], lw=2, label=f"{sched} ({td['schedules'][sched]})")
        ax.axhline(0.15, color="0.8", lw=0.8)
        ax.axhline(0.85, color="0.8", lw=0.8)
        ax.set_title(f"{task} seed {seed}: measured (solid) vs requested (dashed)", fontsize=9)
        ax.set_xlabel("frame")
        ax.set_ylabel("calibrated progress ŝ")
        ax.set_ylim(-0.3, 1.35)
        ax.legend(fontsize=7, loc="upper right" if task == "cal" else "lower center")
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def stacked_mp4(task, seed, path, slow=False):
    import cv2
    from eval_bench.common import read_clip, write_clip
    from eval_bench.timing import parse_schedule
    td = TASKS_D[task]
    rows = []
    for sched in ORDER:
        fr, _ = read_clip(run_dir(task, sched, seed) / "out.mp4")
        g, _ = parse_schedule(td["schedules"][sched], td["n"])
        lab = []
        for f, im in enumerate(fr):
            im = im.copy()
            txt = f"{sched.upper()}  {td['schedules'][sched]}  f{f:02d}  requested g={g[f]:.2f}"
            cv2.rectangle(im, (0, 0), (im.shape[1], 26), (0, 0, 0), -1)
            cv2.putText(im, txt, (8, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
            w = im.shape[1]
            cv2.rectangle(im, (0, im.shape[0] - 8), (int(w * g[f]), im.shape[0]), (255, 170, 0), -1)
            lab.append(im)
        rows.append(np.stack(lab))
    st = np.concatenate(rows, 1)
    if slow:
        st = np.repeat(st, 2, 0)
    write_clip(Path(path), st, fps=16)


def strip(task, seed, path, every=4):
    import cv2
    from eval_bench.common import read_clip
    rows = []
    for sched in ORDER:
        fr, _ = read_clip(run_dir(task, sched, seed) / "out.mp4")
        idx = list(range(0, len(fr), every))
        tiles = []
        for f in idx:
            t = cv2.resize(fr[f], (208, 120), interpolation=cv2.INTER_AREA)
            cv2.putText(t, f"{sched[0].upper()} f{f}", (3, 13), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
            tiles.append(t)
        rows.append(np.hstack(tiles))
    cv2.imwrite(str(path), cv2.cvtColor(np.vstack(rows), cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 88])


def cmd_report(a):
    rows = load_scores()
    cf = counterfactual(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "ws_d_results.json").write_text(json.dumps({"counterfactual": cf, "rows": {
        f"{k[0]}_{k[1]}_s{k[2]}": {kk: vv for kk, vv in v.items()} for k, v in rows.items()}}, indent=1,
        default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)))
    fig_curves(rows, OUT / "fig_counterfactual_schedules.png")
    for task, td in TASKS_D.items():
        for i, seed in enumerate(td["seeds"]):
            if not all((task, s, seed) in rows for s in ORDER):
                continue
            name = "beach" if task == "beach" else "football"
            sfx = "" if i == 0 else f"_s{seed}"
            stacked_mp4(task, seed, OUT / f"ws_d_counterfactual_{name}{sfx}.mp4")
            stacked_mp4(task, seed, OUT / f"ws_d_counterfactual_{name}{sfx}_halfspeed.mp4", slow=True)
            strip(task, seed, OUT / f"strip_{task}_s{seed}.jpg")
    lines = ["| clip | schedule | spec | onset req→meas (err) | mid req→meas (err) | arrival req→meas (err) | "
             "return / recovery req→meas | max |bnd err| | E_sched | pass | single-body (v1 / struct) |",
             "|---|---|---|---|---|---|---|---|---|---|---|"]
    for key, c in cf.items():
        task, seed = key.split("_s")
        for sched in ORDER:
            p = c["per_render"][sched]
            r = rows[(task, sched, int(seed))]
            rq, ob, be = p["requested"], p["observed"], p["boundary_error"]

            def ev(k):
                if rq.get(k) is None:
                    return "–"
                return f"{rq[k]}→{ob[k] if ob[k] is not None else 'never'} ({be.get(k) if be.get(k) is not None else '–'})"
            ret = (f"{ev('return_onset')} / {ev('recovery')}" if rq.get("return_onset") is not None else "–")
            mid = f"{p['requested_mid']:g}→{p['observed_mid'] if p['observed_mid'] is not None else 'never'} " \
                  f"({p['mid_error'] if p['mid_error'] is not None else '–'})"
            sb = "multi" if r["comp"]["single_body_flag"] else "single"
            st = "FLAG" if r["structural"]["flag"] else "ok"
            lines.append(f"| {key} | {sched} | `{p['spec']}` | {ev('onset')} | {mid} | {ev('arrival')} | {ret} | "
                         f"{p['max_abs_boundary_error'] if p['max_abs_boundary_error'] is not None else '–'} | "
                         f"{p['E_schedule']:.3f} | {'PASS' if r['comp']['pass'] else 'fail'} "
                         f"({r['comp']['n_ok']}/6) | {sb} / {st} |")
    summ = ["| clip | monotonic onset / mid / arrival | shift gain (mid) | mean max |bnd err| | E_sched mean | "
            "max pairwise curve L1 | collapse |", "|---|---|---|---|---|---|---|"]
    for key, c in cf.items():
        summ.append(f"| {key} | {c['monotonic_onset']} / {c['monotonic_mid']} / {c['monotonic_arrival']} | "
                    f"{c['shift_gain']} | {c['mean_abs_boundary_error']} | {c['E_schedule_mean']} | "
                    f"{c['max_pairwise_curve_L1']} | {c['timing_collapse']} |")
    sup = ["| clip | schedule | return onset req→meas (err) | recovery req→meas (err) |", "|---|---|---|---|"]
    for key, c in cf.items():
        task, seed = key.split("_s")
        if TASKS_D[task]["schedules"]["centered"].startswith("h2a"):
            continue
        for sched in ORDER:
            p = c["per_render"][sched]
            ro, rc = return_after_arrival(rows[(task, sched, int(seed))]["comp"]["s_hat"], p["observed"]["arrival"])
            rq = p["requested"]
            f = (lambda q, m: f"{q}→{m if m is not None else 'never'} ({m - q if m is not None else '–'})")
            sup.append(f"| {key} | {sched} | {f(rq['return_onset'], ro)} | {f(rq['recovery'], rc)} |")
    (OUT / "ws_d_table.md").write_text("\n".join(lines) + "\n\n" + "\n".join(summ) + "\n\n" + "\n".join(sup) + "\n")
    print("\n".join(lines) + "\n\n" + "\n".join(summ) + "\n\n" + "\n".join(sup))


def return_after_arrival(s_hat, arrival):
    """Supplementary return events: timing.observed_events searches return crossings within +-16 f of the requested
    return leg, which for a short animal hold starts BEFORE the animal has arrived (it then reports the outbound
    ramp's own sub-0.85 frames as the return). Here: same thresholds / 2-frame persistence, searched after the
    observed arrival only."""
    from eval_bench.timing import HI, LO, smooth
    if arrival is None:
        return None, None
    s = smooth(np.asarray(s_hat, float))
    ro = next((t for t in range(arrival + 1, len(s) - 1) if (s[t:t + 2] < HI).all()), None)
    rc = None if ro is None else next((t for t in range(ro, len(s) - 1) if (s[t:t + 2] < LO).all()), None)
    return ro, rc


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=("check", "bundles", "render", "score", "report"))
    ap.add_argument("--gpu")
    ap.add_argument("--task")
    ap.add_argument("--seeds")
    ap.add_argument("--compile", action="store_true")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    {"check": cmd_check, "bundles": cmd_bundles, "render": cmd_render, "score": cmd_score,
     "report": cmd_report}[a.cmd](a)


if __name__ == "__main__":
    main()
