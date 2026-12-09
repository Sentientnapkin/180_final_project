#!/usr/bin/env python3
"""Fair baseline benchmark (credibility run, Step 2): B0 control, uniform post, scoring, budgets, report, figures.

  fair.py b0                       deterministic cross-dissolve control (CPU) for every task / seed
  fair.py score [--device cuda]    every <task>/<arm>_s<seed>/out.mp4 -> comp.mp4 (uniform bench-R3 composite; tex:
                                   + the same real-defender paste for every arm) -> score_native.json, score_comp.json
  fair.py report                   FAIR_BASELINE_REPORT.md, fair_baselines.json, qualitative_*.jpg, fig_failure_modes.png
Run from scripts/:  $RT -m eval_bench.baselines.fair <cmd>
"""
import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np

from .. import budget, schema
from ..common import read_clip, write_clip
from .tasks import ARM_NAMES, ARMS, EXTRA_B5_SEEDS, FB, OUT, SEEDS, TASKS, run_dir

# measured upstream stage costs (speed/football_speed/RESULTS.md, cal c4, GPU 2): reused as the per-task estimate
UPSTREAM = {"sam2_plate": 206.4, "keyframes": 46.9, "bundle": 33.5}
STAGES_BY_ARM = {  # which upstream stages each arm needs (sam2/plate: the uniform R3 composite needs the mask)
    "B0": ("sam2_plate", "keyframes"), "B1": ("sam2_plate", "keyframes"), "B2": ("sam2_plate",),
    "B3": ("sam2_plate", "keyframes"), "B4": ("sam2_plate", "keyframes", "bundle"),
    "B5": ("sam2_plate", "keyframes", "bundle")}
CONDS = ("Complete", "Return", "SingleBody", "Gradual", "OnTime", "Preserved")


def task_arrays(t):
    with np.load(t["task"]) as z:
        src = z["source"]
        plate = z["clean_plate"] if "clean_plate" in z.files else None
    return src, plate


# ------------------------------------------------------------------------------------------------ B0
def cmd_b0(a):
    """Alpha blend source -> animal along the requested schedule g(t). The animal target is the task's own
    in-scene animal keyframe, its subject (pixels differing from the clean plate) translated each frame by the
    source subject's centroid motion and pasted over the clean plate. Deterministic: seeds 0-3 are identical."""
    from ..regions import load_task
    from ..timing import parse_schedule
    for name, t in TASKS.items():
        src, person, plate, _ = load_task(t["task"])
        if plate is None:
            plate = np.median(src, 0).astype(np.uint8)[None].repeat(len(src), 0)
        n, h, w = person.shape
        g, _ = parse_schedule(t["schedule"], n)
        fk, path = t["animal_key"]
        k = cv2.cvtColor(cv2.resize(cv2.imread(str(path)), (w, h)), cv2.COLOR_BGR2RGB)
        sprite = np.abs(k.astype(np.int16) - plate[fk].astype(np.int16)).max(-1) > 40
        sprite = cv2.morphologyEx(sprite.astype(np.uint8), cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
        nl, lab, st, _ = cv2.connectedComponentsWithStats(sprite)
        sprite = (lab == 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))).astype(np.float32)
        cen = [np.array(np.nonzero(m)).mean(1)[::-1] if m.any() else None for m in person]
        ok = [i for i, c in enumerate(cen) if c is not None]
        cen = [c if c is not None else cen[min(ok, key=lambda j: abs(j - i))] for i, c in enumerate(cen)]
        out = np.empty_like(src)
        for i in range(n):
            dx, dy = cen[i] - cen[fk]
            M = np.float32([[1, 0, dx], [0, 1, dy]])
            kt = cv2.warpAffine(k, M, (w, h), borderMode=cv2.BORDER_REPLICATE)
            at = cv2.GaussianBlur(cv2.warpAffine(sprite, M, (w, h)), (7, 7), 0)[..., None]
            tgt = at * kt + (1 - at) * plate[i]
            out[i] = np.clip((1 - g[i]) * src[i] + g[i] * tgt, 0, 255).astype(np.uint8)
        for s in SEEDS:
            d = run_dir(name, "B0", s)
            d.mkdir(parents=True, exist_ok=True)
            write_clip(d / "out.mp4", out)
            (d / "log.json").write_text(json.dumps(dict(task=name, arm="B0", seed=s, render_sec=0.0, wall=0.0,
                                                        worker_load_sec=0.0, peak_vram_gb=0.0, attempts=1,
                                                        note="deterministic; identical for every seed")))
        print(name, "B0 done")


# ------------------------------------------------------------------------------------------------ uniform post
def defender_paste(t, frames, src):
    """tex only: the real diving defenders pasted back exactly as fb_defenders.py paste (f10-43, minus the
    runner, ~2 px feather), applied to EVERY arm."""
    d = FB / t["shot"]
    with np.load(d / "assets/defenders.npz") as z:
        m = z["defender"].copy()
    with np.load(d / "assets/task.npz") as z:
        runner = z["runner"]
    m[:10] = False
    m[43:] = False
    m &= ~runner.astype(bool)
    out = frames.copy()
    for f in range(min(len(out), len(m))):
        if m[f].any():
            al = cv2.GaussianBlur(m[f].astype(np.float32), (5, 5), 0)[..., None]
            out[f] = np.clip(al * src[f] + (1 - al) * out[f], 0, 255).astype(np.uint8)
    return out


def all_runs(extra=True):
    for name in TASKS:
        for arm in ARMS:
            seeds = SEEDS + (EXTRA_B5_SEEDS if extra and arm == "B5" else ())
            for s in seeds:
                yield name, arm, s


def cmd_score(a):
    from ..common import Models
    from ..metrics import composite
    from ..score import TaskCtx, score_clip
    models = Models(a.device)
    ctxs = {}
    pending = True
    while pending:  # keep picking up renders as the GPU workers finish them
        pending = False
        for name, arm, s in all_runs():
            d = run_dir(name, arm, s)
            if not (d / "out.mp4").exists():
                pending = pending or a.wait
                continue
            if (d / "score_comp.json").exists() and not a.force:
                continue
            t = TASKS[name]
            if name not in ctxs:
                ctxs[name] = TaskCtx(t["task"], t["score_refs"], models, animal=t["animal"])
                (OUT / f"regions_{name}.json").write_text(json.dumps(ctxs[name].meta, indent=1))
            ctx = ctxs[name]
            t0 = time.monotonic()
            out, _ = read_clip(d / "out.mp4", size=(ctx.w, ctx.h))
            if len(out) != ctx.n:
                raise ValueError(f"{d}: {len(out)} frames != {ctx.n}")
            comp = composite(out, ctx.src, ctx.reg["r3"])
            if t["defenders"]:
                comp = defender_paste(t, comp, ctx.src)
            write_clip(d / "comp.mp4", comp)
            comp_sec = round(time.monotonic() - t0, 2)
            for tag, p in (("native", d / "out.mp4"), ("comp", d / "comp.mp4")):
                r = score_clip(p, ctx, t["schedule"])
                r.update(task=name, arm=arm, seed=s, view=tag, composite_sec=comp_sec)
                (d / f"score_{tag}.json").write_text(json.dumps(r, indent=1))
            print(name, arm, s, "scored", flush=True)
        if pending:
            time.sleep(60)


# ------------------------------------------------------------------------------------------------ report
def summarize(r, return_requested):
    f = schema.metric_flags(r)
    c = schema.conditions(f, return_requested)
    mids = r["timing"].get("midpoints") or []
    terr = [abs(m["error_frames"]) for m in mids if m.get("error_frames") is not None]
    pk = [p["peak"] for p in r.get("lpips_t_bbox_legs", []) if p.get("peak") is not None]
    cci = [leg["CCI"] for leg in r.get("legs", []) if leg.get("CCI") is not None]
    return {"pass": bool(c["Pass"]), "conds": {k: bool(c[k]) for k in CONDS}, "n_ok": sum(bool(c[k]) for k in CONDS),
            "s_hat_peak": r["s_hat_peak"], "raw_mag": r["raw_magnitude"], "E_schedule": r["timing"]["E_schedule"],
            "timing_err": max(terr) if terr else None, "lpips_t_bbox": max(pk) if pk else None,
            "cci": max(cci) if cci else None, "r3_lpips": r["r3_lpips_mean"], "r3_mse": r["r3_mse"],
            "endpoint_dino": r["endpoint_dino"], "spill": r["spill_pct_max"],
            "single_body_flag": bool(r["single_body"].get("flag")), "flags": f}


def load_rows():
    rows = []
    for name, arm, s in all_runs():
        d = run_dir(name, arm, s)
        if not (d / "score_comp.json").exists():
            continue
        lg = json.loads((d / "log.json").read_text())
        row = dict(task=name, arm=arm, seed=s, log=lg)
        for tag in ("native", "comp"):
            row[tag] = summarize(json.loads((d / f"score_{tag}.json").read_text()), name == "beach")
        row["composite_sec"] = json.loads((d / "score_comp.json").read_text()).get("composite_sec", 0)
        rows.append(row)
    return rows


def budget_row(rows, task, arm):
    rs = [r for r in rows if r["task"] == task and r["arm"] == arm and r["seed"] in SEEDS]
    if not rs:
        return None
    lg = rs[0]["log"]
    warm = float(np.median([r["log"]["render_sec"] for r in rs]))
    up = {k: UPSTREAM[k] for k in STAGES_BY_ARM[arm]}
    stages = {"sam2": up.get("sam2_plate", 0), "keyframes": up.get("keyframes", 0) + up.get("bundle", 0),
              "screening": 0, "diffusion": warm + lg.get("worker_load_sec", 0) + (lg.get("compile_warmup_sec") or 0),
              "composite": float(np.median([r["composite_sec"] for r in rs])), "api": 0}
    stages_am = dict(stages, diffusion=warm)
    return {"warm_render_s": round(warm, 1), "worker_load_s": lg.get("worker_load_sec", 0),
            "compile_warmup_s": lg.get("compile_warmup_sec"),
            "cold_start_s": budget.cold_start(stages)["total_s"],
            "amortized_s_4clips": budget.amortized(stages_am, shared=("sam2", "keyframes"), n_clips=4),
            "peak_vram_gb": max(r["log"].get("peak_vram_gb", 0) for r in rs), "attempts": len(rs),
            "upstream_stages": up}


def ms(v):
    v = [x for x in v if x is not None]
    if not v:
        return "n/a"
    return f"{np.mean(v):.3f}±{np.std(v):.3f}" if len(v) > 1 else f"{v[0]:.3f}"


def best_of(rs, view="comp"):
    """Equal-N selection with a method-independent rule: most schema conditions met, then lowest LPIPS-T peak."""
    return min(rs, key=lambda r: (-r[view]["n_ok"], r[view]["lpips_t_bbox"] if r[view]["lpips_t_bbox"] is not None
                                  else 9))


METRICS = [("pass", "Pass"), ("s_hat_peak", "ŝ peak"), ("raw_mag", "raw CLIP mag"), ("E_schedule", "E_sched"),
           ("timing_err", "timing err (f)"), ("lpips_t_bbox", "LPIPS-T bbox"), ("cci", "CCI"),
           ("r3_lpips", "R3 LPIPS"), ("endpoint_dino", "endpt DINO"), ("spill", "spill %"),
           ("single_body_flag", "multi-body flag")]


def cmd_report(a):
    rows = load_rows()
    L = ["# Fair, matched-conditioning baseline benchmark (credibility run, Step 2)", "",
         "Tasks: **T1 beach** 49 f runner→lion→runner (`sched_sym_242`), **T2 cal** player→golden bear (81 f, "
         "`h2a:14,52`), **T3 tex** longhorn→player (81 f, `a2h:18,60`, same real-defender paste for every arm). "
         "Seeds **0,1,2,3** for every stochastic arm, no selection. All renders 832×480. Scored with "
         "`eval_bench/score.py` (same task, refs and schedules as the Step 1 finals) on the **native** output "
         "and on the **uniform R3 composite** (bench R3 from the source mask only, identical for every arm). "
         "Pass = the pre-registered strict conjunctive schema (`schema.py` T); Return is required only on beach.", "",
         "| Arm | What it is |", "|---|---|"]
    L += [f"| {k} | {v} |" for k, v in ARM_NAMES.items()]
    L += ["| B6 | Ditto / Lucy-Edit: see the B6 note below |", ""]
    out = {"rows": [{k: v for k, v in r.items() if k != "log"} | {"render_sec": r["log"].get("render_sec")}
                    for r in rows]}

    # ---- view 1: single-sample, mean ± std over seeds 0-3, per task, both views
    for view in ("comp", "native"):
        L += [f"## View 1, single-sample ({'uniform R3 composite' if view == 'comp' else 'native, no composite'}):"
              " mean ± std over seeds 0-3", ""]
        L += ["| task | arm | " + " | ".join(m[1] for m in METRICS) + " |", "|" + "---|" * (len(METRICS) + 2)]
        for task in TASKS:
            for arm in ARMS:
                rs = [r for r in rows if r["task"] == task and r["arm"] == arm and r["seed"] in SEEDS]
                if not rs:
                    continue
                cells = []
                for key, _ in METRICS:
                    vals = [float(r[view][key]) for r in rs if r[view][key] is not None]
                    cells.append(f"{int(sum(vals))}/{len(rs)}" if key in ("pass", "single_body_flag") else ms(vals))
                hl = "**" if arm in ("B3", "B4", "B5") else ""
                L.append(f"| {task} | {hl}{arm}{hl} | " + " | ".join(cells) + " |")
        L.append("")
    # macro over tasks (task = unit): pass rate + key metrics, composite view
    L += ["### Task-macro summary (each task weighted equally; composite view unless noted)", "",
          "| arm | pass rate (comp) | pass rate (native) | ŝ peak | E_sched | LPIPS-T bbox | R3 LPIPS native | "
          "conditions met (of 6) |", "|---|---|---|---|---|---|---|---|"]
    macro = {}
    for arm in ARMS:
        per = []
        for task in TASKS:
            rs = [r for r in rows if r["task"] == task and r["arm"] == arm and r["seed"] in SEEDS]
            if rs:
                per.append({k: np.mean([float(r[v][m]) for r in rs if r[v][m] is not None] or [np.nan])
                            for k, (v, m) in {"pc": ("comp", "pass"), "pn": ("native", "pass"),
                                              "sh": ("comp", "s_hat_peak"), "es": ("comp", "E_schedule"),
                                              "lp": ("comp", "lpips_t_bbox"), "r3": ("native", "r3_lpips"),
                                              "ok": ("comp", "n_ok")}.items()})
        if per:
            m = {k: float(np.nanmean([p[k] for p in per])) for k in per[0]}
            macro[arm] = m | {"tasks": len(per)}
            hl = "**" if arm in ("B3", "B4", "B5") else ""
            L.append(f"| {hl}{arm}{hl} | {m['pc']:.2f} | {m['pn']:.2f} | {m['sh']:.3f} | {m['es']:.3f} | "
                     f"{m['lp']:.3f} | {m['r3']:.4f} | {m['ok']:.2f} |")
    out["macro"] = macro
    L.append("")

    # ---- view 2: equal-N best-of-4
    L += ["## View 2, equal-N (best-of-4, seeds 0-3)", "",
          "Selection rule (method-independent): most schema conditions met (composite view), then lowest peak "
          "LPIPS-T. `pass@4` = at least one of the 4 seeds passes.", "",
          "| task | arm | pass@4 (comp) | pass@4 (native) | best seed | best: conditions failed | ŝ peak | "
          "LPIPS-T bbox | E_sched |", "|---|---|---|---|---|---|---|---|---|"]
    best = {}
    for task in TASKS:
        for arm in ARMS:
            rs = [r for r in rows if r["task"] == task and r["arm"] == arm and r["seed"] in SEEDS]
            if not rs:
                continue
            b = best_of(rs)
            best[(task, arm)] = b
            failed = ",".join(k for k in CONDS if not b["comp"]["conds"][k]) or "none"
            hl = "**" if arm in ("B3", "B4", "B5") else ""
            L.append(f"| {task} | {hl}{arm}{hl} | {int(any(r['comp']['pass'] for r in rs))} | "
                     f"{int(any(r['native']['pass'] for r in rs))} | s{b['seed']} | {failed} | "
                     f"{b['comp']['s_hat_peak']:.3f} | {b['comp']['lpips_t_bbox'] or 0:.3f} | "
                     f"{b['comp']['E_schedule']:.3f} |")
    out["best_of_4"] = {f"{t}/{a}": b["seed"] for (t, a), b in best.items()}
    L.append("")

    # ---- view 3: equal wall-clock
    L += ["## View 3, equal wall-clock (warm diffusion GPU-seconds per task)", "",
          "Budget = the warm render time of ONE sample of the reference arm; B5 gets every lx2v4 seed (0, 1, 2, ...) "
          "that fits in the same GPU-seconds (cap 16 seeds). Compile warm-up and model load are listed in the budget "
          "table (cold start), not in the warm budget.", "",
          "| task | reference (1 sample) | budget s | B5 warm s/sample | B5 N in budget | B5 pass@N (comp) | "
          "B5 pass rate in N | reference pass (seed 0, comp) |", "|---|---|---|---|---|---|---|---|"]
    eqt = {}
    for task in TASKS:
        b5 = sorted([r for r in rows if r["task"] == task and r["arm"] == "B5"], key=lambda r: r["seed"])
        if not b5:
            continue
        t5 = float(np.median([r["log"]["render_sec"] for r in b5]))
        for ref in ("B4", "B2", "B3", "B1"):
            rr = [r for r in rows if r["task"] == task and r["arm"] == ref and r["seed"] in SEEDS]
            if not rr:
                continue
            bud = float(np.median([r["log"]["render_sec"] for r in rr]))
            n = int(min(len(b5), bud // t5))
            sel = b5[:n]
            p_any = int(any(r["comp"]["pass"] for r in sel)) if sel else 0
            rate = np.mean([r["comp"]["pass"] for r in sel]) if sel else float("nan")
            r0 = next((r for r in rr if r["seed"] == 0), rr[0])
            eqt[f"{task}/{ref}"] = dict(budget_s=round(bud, 1), b5_s=round(t5, 1), n=n, pass_at_n=p_any,
                                        rate=None if not sel else round(float(rate), 3),
                                        ref_pass=int(r0["comp"]["pass"]))
            L.append(f"| {task} | {ref} | {bud:.0f} | {t5:.1f} | {n}{' (all rendered)' if n == len(b5) else ''} | "
                     f"{p_any} | {rate:.2f} | {int(r0['comp']['pass'])} |")
    out["equal_time"] = eqt
    L.append("")

    # ---- budgets
    L += ["## Budget (budget.py)", "",
          "Cold start = upstream stages the arm needs (SAM 2 + plate 206.4 s, Qwen keys 46.9 s, bundle + plate fill "
          "33.5 s; measured on cal c4 in speed/football_speed, reused as the estimate for every task) + model load "
          "(+ compile warm-up) + one warm render + composite. Amortized = per clip when 4 clips share the upstream "
          "stages and one loaded model.", "",
          "| task | arm | warm render s | model load s | compile warm-up s | cold start s | amortized s (4 clips) | "
          "peak VRAM GB | attempts |", "|---|---|---|---|---|---|---|---|---|"]
    bud = {}
    for task in TASKS:
        for arm in ARMS:
            b = budget_row(rows, task, arm)
            if b:
                bud[f"{task}/{arm}"] = b
                L.append(f"| {task} | {arm} | {b['warm_render_s']} | {b['worker_load_s']} | "
                         f"{b['compile_warmup_s'] or '-'} | {b['cold_start_s']} | {b['amortized_s_4clips']} | "
                         f"{b['peak_vram_gb']} | {b['attempts']} |")
    out["budget"] = bud
    L.append("")

    # ---- Ours vs B3
    L += ["## Ours vs B3 (does conditioning on our keyframes alone explain the gain?)", ""]
    for task in TASKS:
        parts = []
        for arm in ("B3", "B4", "B5"):
            rs = [r for r in rows if r["task"] == task and r["arm"] == arm and r["seed"] in SEEDS]
            if rs:
                parts.append(f"{arm}: pass {sum(r['comp']['pass'] for r in rs)}/{len(rs)}, conditions met "
                             f"{np.mean([r['comp']['n_ok'] for r in rs]):.2f}/6, multi-body flags "
                             f"{sum(r['comp']['single_body_flag'] for r in rs)}/{len(rs)}, LPIPS-T "
                             f"{ms([r['comp']['lpips_t_bbox'] for r in rs])}")
        L.append(f"- **{task}**: " + "; ".join(parts))
    L.append("")
    note = OUT / "B6_NOTE.md"
    L += ["## B6 (Ditto / Lucy-Edit)", "", note.read_text().strip() if note.exists() else "(pending)", ""]
    notes = OUT / "REPORT_NOTES.md"
    if notes.exists():
        L += [notes.read_text().strip(), ""]
    (OUT / "FAIR_BASELINE_REPORT.md").write_text("\n".join(L) + "\n")
    (OUT / "fair_baselines.json").write_text(json.dumps(out, indent=1, default=str))
    qualitative(best)
    fig_failure_modes(rows)
    print("report written", len(rows), "rows")


def qualitative(best, cols=7, tw=176):
    from ..timing import parse_schedule
    for task, t in TASKS.items():
        n = t["n"]
        g, legs = parse_schedule(t["schedule"], n)
        lo, hi = max(0, legs[0]["start"] - 4), min(n - 1, legs[-1]["end"] + 4)
        idx = np.round(np.linspace(lo, hi, cols)).astype(int)
        th = int(tw * 480 / 832)
        rows = []
        for arm in ARMS:
            b = best.get((task, arm))
            if b is None:
                continue
            v, _ = read_clip(run_dir(task, arm, b["seed"]) / "comp.mp4", size=(tw, th))
            strip = np.concatenate([v[i] for i in idx], 1)
            lab = np.full((th, 120, 3), 255, np.uint8)
            cv2.putText(lab, arm, (8, th // 2 - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (20, 20, 20), 2)
            cv2.putText(lab, f"s{b['seed']} {'PASS' if b['comp']['pass'] else 'fail'}", (8, th // 2 + 20),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (60, 60, 60), 1)
            rows.append(np.concatenate([lab, strip], 1))
        if not rows:
            continue
        head = np.full((22, rows[0].shape[1], 3), 255, np.uint8)
        for j, i in enumerate(idx):
            cv2.putText(head, f"f{i}", (120 + j * tw + 4, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (60, 60, 60), 1)
        im = np.concatenate([head] + rows, 0)
        cv2.imwrite(str(OUT / f"qualitative_{task}.jpg"), cv2.cvtColor(im, cv2.COLOR_RGB2BGR),
                    [cv2.IMWRITE_JPEG_QUALITY, 88])


def fig_failure_modes(rows):
    """Heatmap: per arm (rows) x schema condition (cols), % of the 12 seed-0-3 renders (3 tasks x 4) failing it,
    composite view. One sequential hue (light = rarely fails, dark = usually fails), value printed in each cell."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap
    cols = list(CONDS) + ["multi-body flag", "Pass"]
    arms = [a for a in ARMS if any(r["arm"] == a for r in rows)]
    M = np.zeros((len(arms), len(cols)))
    N = []
    for i, arm in enumerate(arms):
        rs = [r for r in rows if r["arm"] == arm and r["seed"] in SEEDS]
        N.append(len(rs))
        for j, c in enumerate(cols):
            if c == "Pass":
                M[i, j] = 100 * np.mean([not r["comp"]["pass"] for r in rs])
            elif c == "multi-body flag":
                M[i, j] = 100 * np.mean([r["comp"]["single_body_flag"] for r in rs])
            else:
                M[i, j] = 100 * np.mean([not r["comp"]["conds"][c] for r in rs])
    cmap = LinearSegmentedColormap.from_list("blue", ["#f7fbff", "#cce3fd", "#84b9f3", "#338ced", "#1b64be",
                                                      "#0e3d7e"])
    fig, ax = plt.subplots(figsize=(11, 0.55 * len(arms) + 1.6), dpi=200)
    ax.imshow(M, cmap=cmap, vmin=0, vmax=100, aspect="auto")
    for i in range(len(arms)):
        for j in range(len(cols)):
            ax.text(j, i, f"{M[i, j]:.0f}", ha="center", va="center", fontsize=9,
                    color="white" if M[i, j] > 55 else "#1a1a1a")
    ax.set_xticks(range(len(cols)), [c if c != "Pass" else "not Pass" for c in cols], fontsize=8.5)
    ax.set_yticks(range(len(arms)), [f"{a} {ARM_NAMES[a]} (n={n})" for a, n in zip(arms, N)], fontsize=8.5)
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_xticks(np.arange(-.5, len(cols)), minor=True)
    ax.set_yticks(np.arange(-.5, len(arms)), minor=True)
    ax.grid(which="minor", color="white", linewidth=2)
    ax.set_title("Failure rate (%) per schema condition, uniform R3 composite, seeds 0-3 x 3 tasks", fontsize=10,
                 loc="left", color="#1a1a1a")
    fig.tight_layout()
    fig.savefig(OUT / "fig_failure_modes.png")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("b0", "score", "report"))
    ap.add_argument("--device", default=None)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--wait", action="store_true", help="score: keep polling until every expected render exists")
    a = ap.parse_args()
    {"b0": cmd_b0, "score": cmd_score, "report": cmd_report}[a.cmd](a)


if __name__ == "__main__":
    main()
