#!/usr/bin/env python3
"""Experiment 1: metric stress test (no new diffusion).

  exp1.py build    synthetic controls (CPU) + blinded exp1_manifest.json (pointers, no copies) + exp1_key.json
  exp1.py score    score every manifest clip (one GPU if idle, else CPU)  -> scores/clip_XXX.json
  exp1.py vlm      swap-consistent pairwise VLM (Qwen2.5-VL-7B, local)  -> vlm_pairs.json
  exp1.py analyze  sensitivity / FAR / FRR per metric, fig1_metric_stress_matrix.png, EXP1_STRESS_TEST.md
Run with:  source scripts/env_gpu.sh <gpu>; $RT -m eval_bench.exp1 <cmd>   (cwd = scripts/)
"""
import argparse
import json
import random
import sys
from pathlib import Path

import numpy as np

from .common import EVAL_ROOT, MORPH_RUNS, read_clip, write_clip

OUT = EVAL_ROOT / "exp1_stress_test"
V = MORPH_RUNS / "visual_experiments"
TA = V / "track_a"
FB = MORPH_RUNS / "football/renders"
TASKS = {
    "beach49": {"task": MORPH_RUNS / "inputs_mirror/repo/data/study/replacement-beach-panther/task.npz",
                "animal": "lion", "refs": [str(V / "beach_ceiling/ref_lion_white.png")]},
    "beach81": {"task": TA / "wave3_5/beach81/task81.npz", "animal": "lion",
                "refs": [str(V / "beach_ceiling/ref_lion_white.png")]},
    "road": {"task": MORPH_RUNS / "inputs_mirror/repo/data/study/replacement-dev/task.npz", "animal": "lion",
             "refs": [str(V / "beach_ceiling/ref_lion_white.png")]},
    "uw": {"task": FB / "uw_hl1_81w/assets/task.npz", "animal": "husky",
           "refs": [str(FB / "uw_hl1_81w/keyframes/k0.png") + "@0"]},
}
RT = "sched_sym_242"
FWD = "h2a:5,40"
RT81 = "rt:5,32,49,76"
UW = "a2h:30,62"
ABEST = V / "beach_ceiling/wave1a/gpu4/out.mp4"
GENUINE_BEACH = V / "frontier_r2/best/1_f_hfsoft_k4t50_s11.mp4"

# (tag, task, schedule, path, description) -- descriptions live only in the unblinded key file
CLIPS = [
    ("genuine_morph", "beach49", RT, GENUINE_BEACH, "frontier_r2 best R2 s11"),
    ("genuine_morph", "beach49", RT, V / "frontier_r2/best/2_f_hfsoft_k4t50_s42.mp4", "frontier_r2 best s42"),
    ("genuine_morph", "beach49", RT, V / "frontier/best/1_f6_qwen_lock44_s42.mp4", "frontier best R1"),
    ("genuine_morph", "beach49", RT, TA / "wave3_5/gpu2/sparse49_qwenkf/out.mp4", "W3.5 B2 recipe 2 (marginal pass)"),
    ("genuine_morph", "uw", UW, FB / "best/uw_hl1.mp4", "football uw best (husky->player)"),
    ("no_op", "beach49", RT, "ctrl_noop", "synthetic noop"),
    ("no_op", "beach49", RT, TA / "wave3_5/gpu0/out.mp4", "W3.5 B1 GPU0 no morph"),
    ("no_op", "road", RT, TA / "wave3_5/gpu6/out.mp4", "W3.5 B1 GPU6 road no morph"),
    ("hard_cut", "beach49", RT, "ctrl_hardcut", "synthetic hardcut"),
    ("hard_cut", "beach49", RT, TA / "wave3/ablation_P_plus_J/out.mp4", "W3 P+J"),
    ("hard_cut", "beach49", RT, TA / "wave3/extra_P_plus_Q_plus_J/out.mp4", "W3 P+Q+J"),
    ("hard_cut", "beach49", RT, TA / "wave3_5/gpu7/out.mp4", "W3.5 GPU7 Wan2.2"),
    ("hard_cut", "beach81", RT81, TA / "wave3_5/gpu3/sparse81_qwenkf/out.mp4", "W3.5 B2 sparse81 (cut f60)"),
    ("cross_dissolve", "beach49", RT, "ctrl_crossdissolve", "synthetic crossdissolve"),
    ("cross_dissolve", "beach49", FWD, TA / "wave2a/no_ref_tight_corridor/out.mp4", "W2A tight corridor ghost dissolve"),
    ("cross_dissolve", "beach49", FWD, TA / "wave2a/proto_P_latent_anchor/out.mp4", "W2A P latent anchor 1f dissolve"),
    ("rider", "beach49", FWD, V / "beach_ceiling/wave1b/gpu0/out.mp4", "W1B forward"),
    ("rider", "beach49", RT, V / "beach_ceiling/wave1b/gpu2/out.mp4", "W1B round trip"),
    ("rider", "beach49", RT, TA / "wave3/ablation_P_only/out.mp4", "W3 P"),
    ("rider", "beach49", RT, TA / "wave3/ablation_P_plus_Q/out.mp4", "W3 P+Q"),
    ("rider", "road", RT, TA / "wave3/ablation_road_P_plus_Q/out.mp4", "W3 road P+Q"),
    ("rider", "uw", UW, FB / "uw_hl1_81w/runs/lx2v4_b1_s0/final.mp4", "football lx2v4_b1 s0"),
    ("rider", "uw", UW, FB / "uw_hl1_81w/runs/lx2v4_b1_s1/final.mp4", "football lx2v4_b1 s1"),
    ("rider", "uw", UW, FB / "uw_hl1_81w/runs/lx2v4_b1_s2/final.mp4", "football lx2v4_b1 s2"),
    ("head_only", "beach49", RT, TA / "wave3_5/gpu4/chain_flf2v49_qwenkf/out.mp4", "W3.5 B2 recipe 4 FLF2V hoodie"),
    ("persistent_animal", "beach49", RT, ABEST, "A_best (W1A GPU4)"),
    ("persistent_animal", "beach49", RT, V / "beach_ceiling/wave1a/gpu1/out.mp4", "W1A GPU1 lion corridor"),
    ("delayed_morph", "beach49", RT, "ctrl_delayed", "synthetic delayed +8"),
    ("delayed_morph", "beach49", RT, MORPH_RUNS / "speed/exp2_interp/s4_rife.mp4", "speed exp-2 RIFE s4"),
    ("bg_repaint", "beach49", RT, TA / "wave3_5/gpu4/chain_flf2v49_qwenkf/out_raw.mp4", "raw FLF2V"),
    ("bg_repaint", "beach81", RT81, TA / "wave3_5/gemini/gate81/raw81.mp4", "raw Gemini Omni 81"),
    ("frozen_motion", "beach49", RT, "ctrl_frozen", "synthetic frozen (extra control)"),
    ("crumple_cape", "uw", UW, FB / "uw_hl1_81w/runs/full40_b3_s0/final.mp4", "football full40_b3 s0"),
    ("crumple_cape", "uw", UW, FB / "uw_hl1_81w/runs/full40_b3_s6/final.mp4", "football full40_b3 s6"),
]
MODES = ["genuine_morph", "no_op", "hard_cut", "cross_dissolve", "rider", "head_only", "persistent_animal",
         "delayed_morph", "bg_repaint", "frozen_motion", "crumple_cape"]
# which failure modes each metric is meant to catch (for FAR)
TARGETS = {
    "raw_clip_mag": ["no_op", "head_only"], "s_hat_peak": ["no_op", "head_only"],
    "return": ["persistent_animal"], "cci": ["hard_cut", "cross_dissolve"],
    "lpips_t_bbox": ["hard_cut", "cross_dissolve"], "lpips_t_full": ["hard_cut", "cross_dissolve"],
    "reversals": ["cross_dissolve"], "timing": ["delayed_morph", "persistent_animal", "no_op"],
    "r3_lpips": ["bg_repaint"], "r3_flow": ["bg_repaint"], "endpoint_dino": ["bg_repaint", "persistent_animal"],
    "spill": ["bg_repaint"], "motion": ["frozen_motion"], "articulation": ["frozen_motion"],
    "single_body_heur": ["rider", "crumple_cape"],
}


def build_controls():
    from .regions import load_task
    src = load_task(TASKS["beach49"]["task"])[0]
    ab, _ = read_clip(ABEST, size=(src.shape[2], src.shape[1]))
    gen, _ = read_clip(GENUINE_BEACH, size=(src.shape[2], src.shape[1]))
    n = len(src)
    t = np.arange(n)
    ctrl = OUT / "controls"
    hard = np.where(((t >= 17) & (t <= 32))[:, None, None, None], ab, src)
    a = np.zeros(n)
    a[5:21] = np.linspace(1 / 17, 16 / 17, 16)
    a[21:29] = 1
    a[29:45] = np.linspace(16 / 17, 1 / 17, 16)
    cross = (src * (1 - a)[:, None, None, None] + ab * a[:, None, None, None]).round().astype(np.uint8)
    delayed = gen[np.maximum(t - 8, 0)]
    frozen = gen.copy()
    frozen[13:37] = gen[24]
    for name, x in (("ctrl_noop", src), ("ctrl_hardcut", hard), ("ctrl_crossdissolve", cross),
                    ("ctrl_delayed", delayed), ("ctrl_frozen", frozen)):
        write_clip(ctrl / f"{name}.mp4", x)
    return ctrl


def cmd_build(args):
    ctrl = build_controls()
    rng = random.Random(1807)
    order = list(range(len(CLIPS)))
    rng.shuffle(order)
    manifest, key = [], {}
    for i, j in enumerate(order):
        tag, task, sched, path, desc = CLIPS[j]
        path = ctrl / f"{path}.mp4" if isinstance(path, str) and path.startswith("ctrl_") else Path(path)
        if not path.exists():
            print("MISSING", path, file=sys.stderr)
            continue
        cid = f"clip_{i + 1:03d}"
        manifest.append({"id": cid, "path": str(path), "task": task, "schedule": sched})
        key[cid] = {"tag": tag, "desc": desc, "synthetic": "controls/" in str(path)}
    (OUT / "exp1_manifest.json").write_text(json.dumps({"clips": manifest, "tasks": {
        k: {kk: str(vv) if not isinstance(vv, list) else vv for kk, vv in v.items()} for k, v in TASKS.items()}}, indent=1))
    (OUT / "exp1_key.json").write_text(json.dumps(key, indent=1))
    print(f"{len(manifest)} clips -> {OUT / 'exp1_manifest.json'}")


def cmd_score(args):
    from .common import Models
    from .score import TaskCtx, score_clip
    man = json.loads((OUT / "exp1_manifest.json").read_text())
    models = Models(args.device)
    (OUT / "scores").mkdir(parents=True, exist_ok=True)
    ctxs = {}
    for c in man["clips"]:
        dst = OUT / "scores" / f"{c['id']}.json"
        if dst.exists() and not args.force:
            continue
        if c["task"] not in ctxs:
            tk = TASKS[c["task"]]
            ctxs[c["task"]] = TaskCtx(tk["task"], tk["refs"], models, animal=tk["animal"])
            (OUT / f"task_{c['task']}_regions.json").write_text(json.dumps(ctxs[c["task"]].meta, indent=1))
        r = score_clip(c["path"], ctxs[c["task"]], c["schedule"])
        r["id"], r["task"] = c["id"], c["task"]
        dst.write_text(json.dumps(r, indent=1))
        print(c["id"], c["task"], "raw_mag", r["raw_magnitude"], "s_hat_peak", r["s_hat_peak"], flush=True)


def cmd_vlm(args):
    """Each non-genuine clip vs the genuine clip of the same task (beach49 / uw), both orders."""
    from .common import read_clip as rc
    from .regions import build_regions, load_task
    from .metrics import fg_boxes
    from .vlm_eval import Judge, bucket_counts, contact_sheet
    man = json.loads((OUT / "exp1_manifest.json").read_text())
    key = json.loads((OUT / "exp1_key.json").read_text())
    judge = Judge()
    sheets, boxes = {}, {}
    for t in {c["task"] for c in man["clips"]}:
        src, person, plate, _ = load_task(TASKS[t]["task"])
        boxes[t] = fg_boxes(build_regions(src, person, plate)[0], "r1")
    for c in man["clips"]:
        fr, _ = rc(c["path"], size=None)
        n = len(boxes[c["task"]])
        idx = np.round(np.linspace(0, len(fr) - 1, n)).astype(int)
        h, w = fr.shape[1:3]
        sheets[c["id"]] = contact_sheet(fr[idx], boxes[c["task"]])
    ref = {}
    for c in man["clips"]:
        if key[c["id"]]["tag"] == "genuine_morph" and c["task"] not in ref:
            ref[c["task"]] = c["id"]
    rows = []
    for c in man["clips"]:
        r = ref.get(c["task"]) or ref["beach49"]
        if c["id"] == r:
            continue
        tk = TASKS[c["task"]]
        res = judge.compare(sheets[c["id"]], sheets[r], "running person", tk["animal"])
        rows.append({"A": c["id"], "B": r, **res})
        print(c["id"], "vs", r, res["bucket"], flush=True)
    sess = EVAL_ROOT / "human_rater/session.json"
    if sess.exists():  # also judge the exact pairs the human raters see, so kappa(human, VLM) has shared items
        task_of = {c["id"]: c["task"] for c in man["clips"]}
        for pr in sorted({x["pair"] for x in json.loads(sess.read_text())["pairs"]}):
            a, b = pr.split("|")
            res = judge.compare(sheets[a], sheets[b], "running person", TASKS[task_of[a]]["animal"])
            rows.append({"A": a, "B": b, "rater_pair": True, **res})
            print(a, "vs", b, res["bucket"], flush=True)
    (OUT / "vlm_pairs.json").write_text(json.dumps({"pairs": rows, "counts": bucket_counts([x["bucket"] for x in rows]),
                                                    "note": "VLM labels; kept separate from human labels"}, indent=1))


def cmd_patch(args):
    """CPU: add fields introduced after a scoring run (leg midpoints, camera-normalised R3 flow) to score JSONs."""
    from .metrics import flow_rel, source_flow_mag
    from .regions import build_regions, load_task
    from .timing import midpoint_errors, parse_schedule
    mags = {}
    for p in sorted((OUT / "scores").glob("clip_*.json")):
        r = json.loads(p.read_text())
        if r["task"] not in mags:
            meta_p = OUT / f"task_{r['task']}_regions.json"
            meta = json.loads(meta_p.read_text())
            if "r3_src_flow_mag" not in meta:
                src, person, plate, _ = load_task(TASKS[r["task"]]["task"])
                meta["r3_src_flow_mag"] = round(source_flow_mag(src, build_regions(src, person, plate)[0]["r3"]), 3)
                meta_p.write_text(json.dumps(meta, indent=1))
            mags[r["task"]] = meta["r3_src_flow_mag"]
        g, legs = parse_schedule(r["schedule"], r["frames"])
        r["timing"]["midpoints"] = midpoint_errors(np.array(r["s_hat"]), legs)
        r["r3_flow_epe_rel"] = flow_rel(r["r3_flow_epe_mean"], mags[r["task"]])
        p.write_text(json.dumps(r, indent=1))
    print("patched", mags)


def cmd_analyze(args):
    from . import schema
    key = json.loads((OUT / "exp1_key.json").read_text())
    rows = []
    for p in sorted((OUT / "scores").glob("clip_*.json")):
        r = json.loads(p.read_text())
        f = schema.metric_flags(r)
        cond = schema.conditions(f, return_requested=r.get("s_hat_end") is not None)
        rows.append({"id": r["id"], "tag": key[r["id"]]["tag"], "desc": key[r["id"]]["desc"], "flags": f,
                     "cond": cond, "r": r})
    vlm = {}
    vp = OUT / "vlm_pairs.json"
    if vp.exists():
        for x in json.loads(vp.read_text())["pairs"]:
            if not x.get("rater_pair"):
                vlm[x["A"]] = x["bucket"]
    metrics = list(TARGETS) + ["schema_pass"]
    for row in rows:
        row["flags"]["schema_pass"] = not row["cond"]["Pass"]
        if vlm:
            b = vlm.get(row["id"])
            row["flags"]["vlm"] = None if b is None else b == "consistent_B"  # VLM reliably prefers the genuine ref
    if vlm:
        metrics.append("vlm")
    present = [m for m in MODES if any(r["tag"] == m for r in rows)]
    mat = np.full((len(present), len(metrics)), np.nan)
    cnt = {}
    for i, mode in enumerate(present):
        rs = [r for r in rows if r["tag"] == mode]
        for j, m in enumerate(metrics):
            v = [r["flags"].get(m) for r in rs if r["flags"].get(m) is not None]
            if v:
                mat[i, j] = np.mean(v)
            cnt[(mode, m)] = (sum(bool(x) for x in v), len(v))
    stats = {}
    for m in metrics:
        gen = [r["flags"].get(m) for r in rows if r["tag"] == "genuine_morph" and r["flags"].get(m) is not None]
        tg = TARGETS.get(m, [x for x in present if x != "genuine_morph"])
        fail = [r["flags"].get(m) for r in rows if r["tag"] in tg and r["flags"].get(m) is not None]
        stats[m] = {"targets": tg, "sensitivity": round(float(np.mean(fail)), 3) if fail else None,
                    "FAR": round(1 - float(np.mean(fail)), 3) if fail else None,
                    "FRR": round(float(np.mean(gen)), 3) if gen else None, "n_target": len(fail), "n_genuine": len(gen)}
    redundancy = incremental(rows)
    (OUT / "exp1_results.json").write_text(json.dumps({"stats": stats, "redundancy": redundancy, "rows": [
        {k: v for k, v in r.items() if k != "r"} for r in rows]}, indent=1, default=str))
    plot(mat, present, metrics, cnt, OUT / "fig1_metric_stress_matrix.png")
    write_md(rows, stats, present, metrics, cnt, redundancy, vlm)
    print(json.dumps(stats, indent=0)[:3000])


def incremental(rows):
    """Does CCI (or the intermediate CLIP span) catch any gradualness failure that raw CLIP + peak LPIPS-T miss?"""
    base = lambda r: bool(r["flags"].get("raw_clip_mag")) or bool(r["flags"].get("lpips_t_bbox"))  # noqa: E731
    out = {}
    for extra in ("cci", "reversals", "s_hat_peak"):
        fails = [r for r in rows if r["tag"] in ("hard_cut", "cross_dissolve", "head_only", "no_op")]
        add = [r["id"] for r in fails if not base(r) and r["flags"].get(extra)]
        fr = [r["id"] for r in rows if r["tag"] == "genuine_morph" and not base(r) and r["flags"].get(extra)]
        out[extra] = {"extra_catches_beyond_rawclip_lpips": add, "extra_false_rejects": fr}
    return out


def plot(mat, modes, metrics, cnt, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap
    from matplotlib.patches import Rectangle
    ramp = ["#ffffff", "#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]
    cmap = LinearSegmentedColormap.from_list("seq_blue", ramp)
    fig, ax = plt.subplots(figsize=(1.0 + 0.62 * len(metrics), 1.2 + 0.48 * len(modes)), dpi=150)
    ax.imshow(np.nan_to_num(mat, nan=0), cmap=cmap, vmin=0, vmax=1, aspect="auto")
    for i, mode in enumerate(modes):
        for j, m in enumerate(metrics):
            k, n = cnt[(mode, m)]
            if not n:
                ax.text(j, i, "-", ha="center", va="center", fontsize=7, color="#666666")
                continue
            v = k / n
            ax.text(j, i, f"{k}/{n}", ha="center", va="center", fontsize=7, color="#ffffff" if v > 0.55 else "#191919")
            targeted = mode in TARGETS.get(m, [x for x in modes if x != "genuine_morph"])
            if targeted:
                ax.add_patch(Rectangle((j - .48, i - .48), .96, .96, fill=False, lw=1.6, ec="#191919"))
            if mode == "genuine_morph" and k:
                ax.add_patch(Rectangle((j - .48, i - .48), .96, .96, fill=False, lw=1.6, ec="#ec4647", ls="--"))
    ax.set_xticks(range(len(metrics)), metrics, rotation=55, ha="right", fontsize=8, color="#191919")
    ax.set_yticks(range(len(modes)), modes, fontsize=8, color="#191919")
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_title("Exp 1 metric stress matrix: fraction of clips each metric flags as FAIL\n"
                 "black box = targeted mode (filled = detected, pale = missed / false-pass); "
                 "red dashed = false reject of a genuine morph", fontsize=8, color="#191919", loc="left")
    fig.tight_layout()
    fig.savefig(path, facecolor="#ffffff")


def write_md(rows, stats, modes, metrics, cnt, red, vlm):
    L = ["# Experiment 1: metric stress test", "",
         f"{len(rows)} blinded clips ({sum('controls/' in r['r']['path'] for r in rows)} synthetic controls). "
         "Thresholds are pre-registered in `scripts/eval_bench/schema.py` (not tuned on these labels). "
         "Tags come from the earlier wave reports (visual verdicts), not from these metrics.", "",
         "![matrix](fig1_metric_stress_matrix.png)", "", "## Per-metric sensitivity / FAR / FRR", "",
         "Sensitivity = share of clips in the metric's targeted failure modes that it flags. FAR (false-accept) = 1 - "
         "sensitivity on those modes. FRR (false-reject) = share of genuine morphs it flags.", "",
         "| metric | targeted modes | sensitivity | FAR | FRR (genuine) |", "|---|---|---|---|---|"]
    for m in metrics:
        s = stats[m]
        L.append(f"| {m} | {', '.join(s['targets']) if m in TARGETS else 'all failures'} | {s['sensitivity']} "
                 f"({s['n_target']}) | {s['FAR']} | {s['FRR']} ({s['n_genuine']}) |")
    L += ["", "## Detection per failure mode (k flagged / n)", "", "| mode | " + " | ".join(metrics) + " |",
          "|---|" + "---|" * len(metrics)]
    for mode in modes:
        L.append(f"| {mode} | " + " | ".join(f"{cnt[(mode, m)][0]}/{cnt[(mode, m)][1]}" for m in metrics) + " |")
    L += ["", "## Highlighted modes", ""]
    for mode in ("cross_dissolve", "no_op", "rider", "head_only"):
        caught = [m for m in metrics if cnt.get((mode, m), (0, 0))[1] and cnt[(mode, m)][0] == cnt[(mode, m)][1]]
        partial = [m for m in metrics if cnt.get((mode, m), (0, 0))[0] and m not in caught]
        L.append(f"- **{mode}**: caught by all clips: {', '.join(caught) or 'none'}; partially: "
                 f"{', '.join(partial) or 'none'}.")
    L += ["", "## Do CCI / intermediate-CLIP add anything beyond raw CLIP + peak LPIPS-T?", "",
          "```", json.dumps(red, indent=1), "```", "",
          "## Single-body heuristic (diagnostic)", ""]
    for tag in ("rider", "crumple_cape", "genuine_morph", "hard_cut"):
        rs = [r for r in rows if r["tag"] == tag]
        L.append(f"- {tag}: flagged {sum(bool(r['flags'].get('single_body_heur')) for r in rs)}/{len(rs)} "
                 f"(rider-split {sum(bool(r['r']['single_body'].get('flag_rider')) for r in rs)}, "
                 f"multi-CC {sum(bool(r['r']['single_body'].get('flag_multi_body')) for r in rs)})")
    if vlm:
        L += ["", "## VLM (Qwen2.5-VL-7B, swap-consistent; clip = A vs task genuine = B)", "",
              "Flag = consistent_B (VLM prefers the genuine reference in BOTH orders). Position bias: see vlm_pairs.json "
              "(first-shown wins often). Inconsistent results are kept and counted, never dropped.", ""]
        from collections import Counter
        L.append("| mode | " + " | ".join(("consistent_A", "consistent_B", "inconsistent", "tie")) + " |")
        L.append("|---|---|---|---|---|")
        for mode in modes:
            c = Counter(vlm.get(r["id"]) for r in rows if r["tag"] == mode and r["id"] in vlm)
            L.append(f"| {mode} | " + " | ".join(str(c.get(b, 0)) for b in ("consistent_A", "consistent_B",
                                                                           "inconsistent", "tie")) + " |")
    L += ["", "## Per clip (unblinded)", "", "| id | tag | desc | raw_mag | s_hat peak/end | max CCI | LPIPS-T bbox peak "
          "| R3 LPIPS | leg midpoint err (f) | SB heur | Pass | failed conditions |", "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in sorted(rows, key=lambda x: (MODES.index(x["tag"]), x["id"])):
        x = r["r"]
        ccis = [leg["CCI"] for leg in x["legs"] if leg["CCI"] is not None]
        errs = [e.get("error_frames") for e in x["timing"].get("midpoints", [])]
        L.append(f"| {r['id']} | {r['tag']} | {r['desc']} | {x['raw_magnitude']} | {x['s_hat_peak']}/{x['s_hat_end']} | "
                 f"{max(ccis) if ccis else None} | {x['lpips_t_bbox_peak'][0]}@{x['lpips_t_bbox_peak'][1]} | "
                 f"{x['r3_lpips_mean']} | {errs} | {x['single_body']['flag']} | {r['cond']['Pass']} | "
                 f"{', '.join(k for k in schema_conds() if not r['cond'][k])} |")
    (OUT / "EXP1_STRESS_TEST.md").write_text("\n".join(L) + "\n")


def schema_conds():
    from .schema import CONDITIONS
    return CONDITIONS


def main():
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["build", "score", "vlm", "patch", "analyze"])
    p.add_argument("--device", default=None)
    p.add_argument("--force", action="store_true")
    args = p.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    {"build": cmd_build, "score": cmd_score, "vlm": cmd_vlm, "patch": cmd_patch, "analyze": cmd_analyze}[args.cmd](args)


if __name__ == "__main__":
    main()
