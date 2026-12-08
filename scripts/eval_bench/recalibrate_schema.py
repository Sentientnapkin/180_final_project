#!/usr/bin/env python3
"""Recalibrate the conjunctive pass schema (credibility run, Step 3).

Calibration set = the 34 labeled Exp 1 clips (29 failures + 5 genuine) + the 4 football finals (480p, genuine).
Step 2 runs are HELD OUT: they are only re-scored with the frozen result, never used to choose thresholds.

Knobs swept (everything else stays at the strict, pre-registered schema.T):
  lpips_t      Gradual cutoff 0.15..0.30, on the subject crop (lpips_t_bbox) or the full frame (lpips_t_full)
  timing       |leg 50%-midpoint error| tolerance, separately for the 49f static beach/road tasks and the 81f (5 s)
               broadcast football tasks
  spill        spill % cutoff, separately for static-camera and broadcast-camera tasks
  single_body  min consecutive multi-body / rider frames for the SingleBody flag
Selection: minimise FAR on the failures (a failure clip that passes = a false accept), then maximise TPR on the
genuine morphs, then prefer the TIGHTEST setting (closest to strict). FAR is also reported per failure mode.

  recalibrate_schema.py calibrate   -> step3_calibration/calibrated_thresholds.json, fig_threshold_roc.png, sweep.json
  recalibrate_schema.py rescore     -> step3_calibration/rescore_strict_vs_recalibrated.{json,md}
                                       (Step 1 finals + beach720 audit + Step 2 held-out runs if they exist)
Run:  cd scripts; $RT -m eval_bench.recalibrate_schema <cmd>
"""
import argparse
import itertools
import json
from pathlib import Path

import numpy as np

from . import schema
from .common import EVAL_ROOT

OUT = EVAL_ROOT / "credibility_run/step3_calibration"
EXP1 = EVAL_ROOT / "exp1_stress_test"
S1 = EVAL_ROOT / "credibility_run/step1_finals"
S2 = EVAL_ROOT / "credibility_run/step2_fair_baselines"
BROADCAST_TASKS = ("uw", "tex", "psu", "cal", "football")

GRID = {
    "lpips_t": [round(x, 2) for x in np.arange(0.15, 0.301, 0.01)],
    "lpips_src": ["bbox", "full"],
    "timing_static": [4, 5, 6, 8],
    "timing_broadcast": [4, 6, 8, 10, 12, 14, 16],
    "spill_static": [5.0, 7.5, 10.0],
    "spill_broadcast": [5.0, 10.0, 15.0, 20.0, 30.0],
    "single_body_min": [2, 3, 4, 5, 6, 8],
}
STRICT = {"lpips_t": schema.T["lpips_t_bbox"], "lpips_src": "bbox", "timing_static": schema.T["timing_frames"],
          "timing_broadcast": schema.T["timing_frames"], "spill_static": schema.T["spill_pct"],
          "spill_broadcast": schema.T["spill_pct"], "single_body_min": 3}
# order of "tightness" for tie-breaking: smaller distance to STRICT (normalised per knob) is tighter
SCALE = {"lpips_t": 0.15, "timing_static": 4, "timing_broadcast": 12, "spill_static": 5, "spill_broadcast": 25,
         "single_body_min": 6}


def domain(task):
    return "broadcast" if any(task.startswith(k) for k in BROADCAST_TASKS) else "static"


def flags_for(r, cfg, dom):
    """Metric flags under a knob setting (cfg) for one scored clip r (full score dict)."""
    t = {"timing_frames": cfg[f"timing_{dom}"], "spill_pct": cfg[f"spill_{dom}"], "lpips_t_bbox": cfg["lpips_t"]}
    f = schema.metric_flags(r, t)
    if cfg["lpips_src"] == "full":  # Gradual on the full-frame LPIPS-T instead of the subject crop
        f["lpips_t_bbox"] = f["lpips_t_full"]
    sb = r.get("single_body") or {}
    if "multi_body_run" in sb:
        k = cfg["single_body_min"]
        f["single_body_heur"] = bool(sb["multi_body_run"] >= k or sb.get("rider_run", 0) >= k)
    return f


def verdict(r, cfg, dom):
    f = flags_for(r, cfg, dom)
    return schema.conditions(f, return_requested=r.get("s_hat_end") is not None)


def features(r):
    """Knob-independent part of the verdict + the raw values the knobs threshold (for a fast sweep)."""
    f = schema.metric_flags(r)
    c = schema.conditions(f, return_requested=r.get("s_hat_end") is not None)
    fixed = c["Complete"] and c["Return"] and not f.get("cci") and not any(
        f.get(k) for k in ("r3_lpips", "r3_flow", "endpoint_dino"))
    pk = lambda key: max([p["peak"] for p in r.get(key, []) if p.get("peak") is not None], default=None)  # noqa: E731
    mids = r.get("timing", {}).get("midpoints")
    if mids is not None:
        errs = [abs(e["error_frames"]) if e.get("error_frames") is not None else 99 for e in mids]
    else:
        errs = [abs(e["error_frames"]) if e.get("error_frames") is not None else 99
                for k, e in r.get("timing", {}).get("events", {}).items() if k != "hold"]
    sb = r.get("single_body") or {}
    return {"fixed": fixed, "lp_bbox": pk("lpips_t_bbox_legs"), "lp_full": pk("lpips_t_full_legs"),
            "timing": max(errs) if errs else None, "spill": r.get("spill_pct_max"),
            "sb_run": max(sb.get("multi_body_run", 0), sb.get("rider_run", 0)) if "multi_body_run" in sb else None,
            "sb_flag": sb.get("flag")}


def fast_pass(ft, cfg, dom):
    if not ft["fixed"]:
        return False
    lp = ft["lp_bbox"] if cfg["lpips_src"] == "bbox" else ft["lp_full"]
    if lp is not None and lp > cfg["lpips_t"]:
        return False
    if ft["timing"] is not None and ft["timing"] > cfg[f"timing_{dom}"]:
        return False
    if ft["spill"] is not None and ft["spill"] > cfg[f"spill_{dom}"]:
        return False
    sb = ft["sb_flag"] if ft["sb_run"] is None else ft["sb_run"] >= cfg["single_body_min"]
    return not sb


def evaluate(items, cfg):
    """items: [{id, tag, genuine, domain, r}] -> FAR / TPR / slipped failures."""
    for i in items:
        if "ft" not in i:
            i["ft"] = features(i["r"])
    fails = [i for i in items if not i["genuine"]]
    gen = [i for i in items if i["genuine"]]
    slip = [i for i in fails if fast_pass(i["ft"], cfg, i["domain"])]
    tp = [i for i in gen if fast_pass(i["ft"], cfg, i["domain"])]
    return {"FAR": len(slip) / max(len(fails), 1), "TPR": len(tp) / max(len(gen), 1),
            "slipped": [f"{i['id']}:{i['tag']}" for i in slip], "passed_genuine": [i["id"] for i in tp]}


def tightness(cfg):
    d = sum(abs(cfg[k] - STRICT[k]) / SCALE[k] for k in SCALE)
    return d + (0.25 if cfg["lpips_src"] != STRICT["lpips_src"] else 0.0)


def sweep(items, grid=GRID):
    keys = list(grid)
    rows = []
    for vals in itertools.product(*(grid[k] for k in keys)):
        cfg = dict(zip(keys, vals))
        rows.append({"cfg": cfg, **evaluate(items, cfg), "tightness": round(tightness(cfg), 4)})
    return rows


def select(rows):
    """Min FAR, then max TPR, then tightest."""
    return sorted(rows, key=lambda x: (x["FAR"], -x["TPR"], x["tightness"]))[0]


def thresholds_from(cfg):
    return {"lpips_t": cfg["lpips_t"], "lpips_t_on": "subject crop (R1uR2 bbox)" if cfg["lpips_src"] == "bbox"
            else "full frame", "timing_frames": {"static_49f": cfg["timing_static"], "broadcast_81f": cfg["timing_broadcast"]},
            "spill_pct": {"static": cfg["spill_static"], "broadcast": cfg["spill_broadcast"]},
            "single_body_min_frames": cfg["single_body_min"],
            "unchanged_from_strict": {k: v for k, v in schema.T.items() if k not in ("lpips_t_bbox", "timing_frames", "spill_pct")}}


# ------------------------------------------------------------------------------------------------ data loading
def load_calibration():
    key = json.loads((EXP1 / "exp1_key.json").read_text())
    man = {c["id"]: c for c in json.loads((EXP1 / "exp1_manifest.json").read_text())["clips"]}
    items = []
    for cid, k in sorted(key.items()):
        p = EXP1 / "scores" / f"{cid}.json"
        if not p.exists():
            continue
        items.append({"id": cid, "tag": k["tag"], "genuine": k["tag"] == "genuine_morph",
                      "domain": domain(man[cid]["task"]), "r": json.loads(p.read_text()), "src": "exp1"})
    fin = S1 / "football_finals_scores.json"
    if fin.exists():
        for tag, e in json.loads(fin.read_text()).items():
            if e["res"] == "480p":
                items.append({"id": f"final_{tag}", "tag": "genuine_morph", "genuine": True, "domain": "broadcast",
                              "r": e["full"], "src": "football_final"})
    return items


def load_heldout():
    """Step 1 (720p finals, beach720 audit) and Step 2 (held-out baselines) score files -> [(id, domain, r)]."""
    out = []
    fin = S1 / "football_finals_scores.json"
    if fin.exists():
        out += [(f"final_{k}", "broadcast", e["full"]) for k, e in json.loads(fin.read_text()).items()]
    b7 = S1 / "beach720_audit.json"
    if b7.exists():
        out += [(f"beach720_{k}", "static", e["full"]) for k, e in json.loads(b7.read_text()).items()]
    if S2.exists():  # Step 2: any score JSON with the score.py layout (s_hat, legs, timing); task from its name / field
        for p in sorted(S2.rglob("*.json")):
            try:
                r = json.loads(p.read_text())
            except (json.JSONDecodeError, UnicodeDecodeError):
                continue
            for rid, rr in _score_dicts(r, p):
                task = str(rr.get("task") or rid)
                out.append((f"s2:{rid}", "broadcast" if any(t in task.lower() for t in ("cal", "tex", "uw", "psu", "t2", "t3"))
                            else "static", rr))
    return out


def _score_dicts(r, p):
    if isinstance(r, dict) and "timing" in r and "legs" in r:
        yield str(p.relative_to(S2).with_suffix("")), r
    elif isinstance(r, dict):
        for k, v in r.items():
            if isinstance(v, dict) and "timing" in v and "legs" in v:
                yield f"{p.relative_to(S2).with_suffix('')}/{k}", v
            elif isinstance(v, dict) and isinstance(v.get("full"), dict) and "timing" in v["full"]:
                yield f"{p.relative_to(S2).with_suffix('')}/{k}", v["full"]


# ------------------------------------------------------------------------------------------------ commands
def plot(rows, best, strict, items, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), dpi=200)
    ax = axes[0]
    far = np.array([r["FAR"] for r in rows])
    tpr = np.array([r["TPR"] for r in rows])
    ax.scatter(far * 100, tpr * 100, s=6, c="#b8c4d6", alpha=0.35, label=f"all {len(rows)} settings", rasterized=True)
    pts = {}
    for f_, t_ in zip(far, tpr):  # Pareto frontier (min FAR, max TPR)
        pts[f_] = max(pts.get(f_, 0), t_)
    xs = sorted(pts)
    ys = np.maximum.accumulate([pts[x] for x in xs])
    ax.step(np.array(xs) * 100, ys * 100, where="post", color="#3b6fb6", lw=1.6, label="frontier")
    ax.scatter([strict["FAR"] * 100], [strict["TPR"] * 100], marker="s", s=60, c="#c0392b", zorder=5, label="strict (pre-registered)")
    ax.scatter([best["FAR"] * 100], [best["TPR"] * 100], marker="*", s=160, c="#1e8449", zorder=6, label="recalibrated (frozen)")
    n_f = sum(not i["genuine"] for i in items)
    n_g = sum(i["genuine"] for i in items)
    ax.set_xlabel(f"FAR: failures accepted, % of {n_f}")
    ax.set_ylabel(f"TPR: genuine morphs accepted, % of {n_g}")
    ax.set_title("Pass-schema threshold sweep")
    ax.set_xlim(-2, max(30, far.max() * 100 + 2))
    ax.set_ylim(-3, 103)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7, loc="lower right")
    ax = axes[1]  # the knob that matters: LPIPS-T cutoff, crop vs full frame, others at the frozen setting
    base = best["cfg"]
    for src, col in (("bbox", "#3b6fb6"), ("full", "#d68910")):
        ev = [evaluate(items, {**base, "lpips_src": src, "lpips_t": v}) for v in GRID["lpips_t"]]
        ax.plot(GRID["lpips_t"], [e["TPR"] * 100 for e in ev], "-o", ms=3, color=col, label=f"TPR, {src}")
        ax.plot(GRID["lpips_t"], [e["FAR"] * 100 for e in ev], "--", color=col, label=f"FAR, {src}")
    ax.axvline(schema.T["lpips_t_bbox"], color="#c0392b", lw=1, ls=":", label="strict 0.20")
    ax.axvline(base["lpips_t"], color="#1e8449", lw=1, ls=":", label=f"frozen {base['lpips_t']}")
    ax.set_xlabel("Gradual: peak in-leg LPIPS-T cutoff")
    ax.set_ylabel("%")
    ax.set_title("LPIPS-T cutoff (other knobs at the frozen setting)")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7, loc="center right")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def cmd_calibrate(args):
    OUT.mkdir(parents=True, exist_ok=True)
    items = load_calibration()
    rows = sweep(items)
    strict = {"cfg": STRICT, **evaluate(items, STRICT)}
    best = select(rows)
    per_item = {i["id"]: {"tag": i["tag"], "domain": i["domain"], "src": i["src"],
                          "strict": verdict(i["r"], STRICT, i["domain"]),
                          "recalibrated": verdict(i["r"], best["cfg"], i["domain"])} for i in items}
    res = {"n_failures": sum(not i["genuine"] for i in items), "n_genuine": sum(i["genuine"] for i in items),
           "strict": strict, "recalibrated": {k: v for k, v in best.items()},
           "thresholds": thresholds_from(best["cfg"]), "per_item": per_item,
           "frontier_at_far0": sorted({r["TPR"] for r in rows if r["FAR"] == 0}, reverse=True)[:3],
           "note": "Step 2 runs held out (not used for selection)."}
    (OUT / "calibrated_thresholds.json").write_text(json.dumps(res, indent=1))
    (OUT / "sweep.json").write_text(json.dumps([{**r["cfg"], "FAR": r["FAR"], "TPR": r["TPR"],
                                                  "tightness": r["tightness"]} for r in rows]))
    plot(rows, best, strict, items, OUT / "fig_threshold_roc.png")
    print(json.dumps({k: res[k] for k in ("n_failures", "n_genuine", "thresholds")}, indent=1))
    print("strict FAR/TPR", strict["FAR"], strict["TPR"], "-> recalibrated", best["FAR"], best["TPR"], best["slipped"])


def cmd_rescore(args):
    cal = json.loads((OUT / "calibrated_thresholds.json").read_text())
    cfg = cal["recalibrated"]["cfg"]
    rows = []
    for rid, dom, r in load_heldout():
        s, c = verdict(r, STRICT, dom), verdict(r, cfg, dom)
        rows.append({"id": rid, "domain": dom, "strict_pass": s["Pass"], "recal_pass": c["Pass"],
                     "strict_failed": [k for k in schema.CONDITIONS if not s[k]],
                     "recal_failed": [k for k in schema.CONDITIONS if not c[k]]})
    (OUT / "rescore_strict_vs_recalibrated.json").write_text(json.dumps(rows, indent=1))
    L = ["# Re-score: strict vs recalibrated schema (side by side; old numbers are not rewritten)", "",
         "Strict = pre-registered `schema.T`. Recalibrated = `calibrated_thresholds.json` (chosen on Exp 1 + the 4 "
         "football finals at 480p; Step 1 720p, beach720 and Step 2 items are held out).", "",
         "| item | domain | strict | failed (strict) | recalibrated | failed (recal) |", "|---|---|---|---|---|---|"]
    for r in rows:
        L.append(f"| {r['id']} | {r['domain']} | {'PASS' if r['strict_pass'] else 'fail'} | {', '.join(r['strict_failed']) or '-'} | "
                 f"{'PASS' if r['recal_pass'] else 'fail'} | {', '.join(r['recal_failed']) or '-'} |")
    (OUT / "rescore_strict_vs_recalibrated.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["calibrate", "rescore"])
    a = ap.parse_args()
    {"calibrate": cmd_calibrate, "rescore": cmd_rescore}[a.cmd](a)


if __name__ == "__main__":
    main()
