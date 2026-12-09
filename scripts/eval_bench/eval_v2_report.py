"""Eval v2 report: before/after tables, FAR, structural TP/FP/FN + sensitivity, schedule_eval synthetic checks,
held-out status, figures. Called by `eval_v2 report` (CPU only, reads phase3_eval_v2/clips/*.json)."""
import json
from pathlib import Path

import cv2
import numpy as np

from . import schedule_eval as SE
from . import schema
from . import structural as ST

BEFORE, AFTER, INK, INK2, GRID = "#f47230", "#257de0", "#191919", "#6b6b6b", "#e6e6e6"


def _load(out):
    """Clip records with flags_v2 / cond_v2 re-derived from the stored v1 + v2 metrics (current schema logic)."""
    from .eval_v2 import beach_items, exp1_items, finals_items, flags_v2
    v1 = {(i["set"], i["id"]): i["v1"] for g in (exp1_items, finals_items, beach_items) for i in g()}
    recs = [json.loads(p.read_text()) for p in sorted((out / "clips").glob("*.json"))]
    from . import motion_eval as ME
    for p_, r in zip(sorted((out / "clips").glob("*.json")), recs):
        o = str(float(ME.OVERHANG))  # spill at the current OVERHANG (all values are stored in overhang_sens)
        r["v2"]["spill_cam_pct_max"] = r["v2"]["overhang_sens"][o]
        r["v2"]["spill_ladder"]["full"] = r["v2"]["overhang_sens"][o]
        r["v2"]["overhang_pct_max"] = round(r["v2"]["spill_ladder"]["tol_align_nontarget"] - r["v2"]["overhang_sens"][o], 2)
        r["flags_v2"] = flags_v2(v1[(r["set"], r["id"])], r["v2"])
        r["cond_v2"] = schema.conditions(r["flags_v2"], return_requested=r["rr"])
        p_.write_text(json.dumps(r, indent=1, default=str))  # keep the per-clip json in sync with the schema
    return {(r["set"], r["id"]): r for r in recs}


def struct_label(r):
    """True = structural failure, False = single body, None = unlabeled / secondary."""
    if r["set"] == "exp1":
        if r["tag"] in ("rider", "cross_dissolve"):
            return True
        if r["tag"] == "crumple_cape":
            return None
        return False
    if r["set"] == "football":
        return False
    return r.get("struct_label")


def confusion(rows, key):
    tp = [r for r in rows if struct_label(r) is True and key(r)]
    fn = [r for r in rows if struct_label(r) is True and not key(r)]
    fp = [r for r in rows if struct_label(r) is False and key(r)]
    tn = [r for r in rows if struct_label(r) is False and not key(r)]
    return tp, fp, fn, tn


def failed(c):
    return [k for k in schema.CONDITIONS if not c[k]]


def verdict_v2(r):
    """PASS / PASS* (structural review) / failed conditions."""
    c = r["cond_v2"]
    if not c["Pass"]:
        return ", ".join(failed(c))
    sd = r["v2"]["structural"]
    return f"PASS* (structural review: {sd['bad_runs']})" if sd["flag"] else "PASS"


def beach_table(R):
    L = ["| seed | visual label | v1 failed | v2 verdict | spill v1 -> v2 | LPIPS-T leg v1 -> excess | structural runs |",
         "|---|---|---|---|---|---|---|"]
    lab = {True: "double body", False: "single body", None: "ambiguous / accepted hero"}
    for (s, i), r in sorted(R.items()):
        if s != "beach720":
            continue
        v2 = r["v2"]
        L.append(f"| {i} | {lab[r.get('struct_label')]} | {', '.join(failed(r['cond_v1'])) or 'PASS'} | {verdict_v2(r)} | "
                 f"{_fmt(r['v1_spill'], 2)} -> {_fmt(v2['spill_cam_pct_max'], 2)} | {_fmt(r['v1_lpips_t_bbox_leg_peak'])} -> "
                 f"{_fmt(leg_peak(v2.get('lpips_t_excess_legs')))} | {v2['structural']['bad_runs'] or '-'} |")
    return L


def _fmt(v, nd=3):
    if v is None:
        return "-"
    if isinstance(v, bool):
        return "yes" if v else "no"
    if isinstance(v, float):
        return f"{v:.{nd}f}"
    return str(v)


def leg_peak(lst):
    v = [p["peak"] for p in lst or [] if p.get("peak") is not None]
    return max(v) if v else None


def football_table(R):
    L = ["| clip | cam px/f (med/max) | spill v1 | +1px tol | +align | +non-target | +overhang 0.15 h (v2) | overhang share (pp) | "
         "LPIPS-T leg peak v1 -> excess-over-source (gated) | MC diag (out / src peak) | R3 LPIPS v1 -> aligned | R3 tLPIPS-MC excess | failed v1 | failed v2 |",
         "|" + "---|" * 14]
    rows = []
    for (s, i), r in sorted(R.items()):
        if s != "football":
            continue
        v2, lad, m = r["v2"], r["v2"]["spill_ladder"], r["task_meta"]
        L.append(f"| {i} | {m['cam_disp_px_median']:.1f}/{m['cam_disp_px_max']:.1f} | {lad['v1']:.1f} | {lad['tol']:.1f} | "
                 f"{lad['tol_align']:.1f} | {lad['tol_align_nontarget']:.1f} | **{lad['full']:.1f}** | "
                 f"{v2['overhang_pct_max']:.1f} | {_fmt(r['v1_lpips_t_bbox_leg_peak'])} -> **{_fmt(leg_peak(v2.get('lpips_t_excess_legs')))}** | "
                 f"{_fmt(leg_peak(v2['lpips_t_mc_legs']))} / {_fmt(v2['lpips_t_mc_src_peak'])} | {_fmt(r['v1_r3_lpips'])} -> **{_fmt(min(r['v1_r3_lpips'], v2['r3_lpips_aligned']))}** | "
                 f"{_fmt(v2['r3_tlpips_mc_excess_mean'], 4)} | {', '.join(failed(r['cond_v1'])) or 'PASS'} | "
                 f"{verdict_v2(r)} |")
        rows.append(r)
    return L, rows


def exp1_tables(R):
    rows = [r for (s, _), r in sorted(R.items()) if s == "exp1"]
    fails = [r for r in rows if r["tag"] != "genuine_morph"]
    gen = [r for r in rows if r["tag"] == "genuine_morph"]
    far1 = sum(r["cond_v1"]["Pass"] for r in fails)
    far2 = sum(r["cond_v2"]["Pass"] for r in fails)
    for r in rows:  # variant: camera-compensated inputs AND structural gating SingleBody
        f = dict(r["flags_v2"])
        f["single_body_heur"] = bool(f.get("single_body_v1")) or bool(f.get("structural"))
        r["cond_v2_nostruct"] = schema.conditions(f, return_requested=r["rr"])
    far2n = sum(r["cond_v2_nostruct"]["Pass"] for r in fails)
    L = [f"Failure controls passing (FAR): v1 **{far1}/{len(fails)}**, v2 **{far2}/{len(fails)}**, "
         f"v2 + structural gating SingleBody **{far2n}/{len(fails)}**. "
         f"Genuine morphs passing: v1 {sum(r['cond_v1']['Pass'] for r in gen)}/{len(gen)}, "
         f"v2 {sum(r['cond_v2']['Pass'] for r in gen)}/{len(gen)}, "
         f"v2 + structural gating {sum(r['cond_v2_nostruct']['Pass'] for r in gen)}/{len(gen)}.", "",
         "| id | tag | desc | spill v1 -> v2 | LPIPS-T leg v1 -> excess | R3 LPIPS v1 -> v2 | structural (runs) | "
         "v1 failed | v2 failed |", "|" + "---|" * 9]
    for r in sorted(rows, key=lambda x: (x["tag"], x["id"])):
        v2 = r["v2"]
        sd = v2["structural"]
        L.append(f"| {r['id']} | {r['tag']} | {r['desc']} | {_fmt(r['v1_spill'], 1)} -> {_fmt(v2['spill_cam_pct_max'], 1)} | "
                 f"{_fmt(r['v1_lpips_t_bbox_leg_peak'])} -> {_fmt(leg_peak(v2.get('lpips_t_excess_legs')))} | "
                 f"{_fmt(r['v1_r3_lpips'])} -> {_fmt(min(r['v1_r3_lpips'], v2['r3_lpips_aligned']))} | "
                 f"{','.join(sd['fired']) or '-'} {sd['bad_runs'] or ''} | {', '.join(failed(r['cond_v1'])) or 'PASS'} | "
                 f"{verdict_v2(r)} |")
    # per-metric detection on targeted modes (v2 inputs)
    from .exp1 import TARGETS
    met = ["spill", "lpips_t_bbox", "r3_lpips", "single_body_heur", "structural"]
    L += ["", "| metric | targets | v1 sensitivity | v2 sensitivity | v1 FRR (genuine) | v2 FRR (genuine) |",
          "|---|---|---|---|---|---|"]
    stats = {}
    for m in met:
        tg = TARGETS.get(m, TARGETS["single_body_heur"])
        t1 = [r["flags_v1"].get(m) for r in rows if r["tag"] in tg and r["flags_v1"].get(m) is not None]
        t2 = [r["flags_v2"].get(m) for r in rows if r["tag"] in tg and r["flags_v2"].get(m) is not None]
        g1 = [r["flags_v1"].get(m) for r in gen if r["flags_v1"].get(m) is not None]
        g2 = [r["flags_v2"].get(m) for r in gen if r["flags_v2"].get(m) is not None]
        f = lambda v: f"{sum(map(bool, v))}/{len(v)}" if v else "-"  # noqa: E731
        stats[m] = {"targets": tg, "v1_sens": f(t1), "v2_sens": f(t2), "v1_frr": f(g1), "v2_frr": f(g2)}
        L.append(f"| {m} | {', '.join(tg)} | {f(t1)} | {f(t2)} | {f(g1)} | {f(g2)} |")
    return L, {"far_v1": far1, "far_v2": far2, "far_v2_structgate": far2n,
               "genuine_pass_v2_structgate": sum(r["cond_v2_nostruct"]["Pass"] for r in gen),
               "slipped_v2_structgate": [r["id"] for r in fails if r["cond_v2_nostruct"]["Pass"]], "n_fail": len(fails), "genuine_pass_v1": sum(r['cond_v1']['Pass'] for r in gen),
               "genuine_pass_v2": sum(r['cond_v2']['Pass'] for r in gen), "n_genuine": len(gen), "metric_stats": stats,
               "slipped_v2": [r["id"] for r in fails if r["cond_v2"]["Pass"]]}


def structural_section(R):
    rows = list(R.values())
    out = {}
    L = []
    for name, key in (("v1 single_body.py (CC + CLIP split)", lambda r: bool(r["flags_v1"].get("single_body_heur"))),
                      ("v2 structural.py", lambda r: bool(r["v2"]["structural"]["flag"])),
                      ("v1 OR structural", lambda r: bool(r["flags_v2"].get("single_body_v1")) or bool(r["v2"]["structural"]["flag"]))):
        tp, fp, fn, tn = confusion(rows, key)
        out[name] = {"TP": len(tp), "FP": len(fp), "FN": len(fn), "TN": len(tn),
                     "FP_ids": [f"{r['set']}:{r['id']}" for r in fp], "FN_ids": [f"{r['set']}:{r['id']}" for r in fn]}
        L.append(f"| {name} | {len(tp)} | {len(fp)} | {len(fn)} | {len(tn)} | {', '.join(out[name]['FP_ids']) or '-'} | "
                 f"{', '.join(out[name]['FN_ids']) or '-'} |")
    hdr = ["| detector | TP | FP | FN | TN | FP clips | FN clips |", "|---|---|---|---|---|---|---|"]
    # by-subset breakdown (structural)
    sub = ["", "| subset | positives flagged | negatives flagged |", "|---|---|---|"]
    for s in ("exp1", "football", "beach720"):
        rs = [r for r in rows if r["set"] == s]
        pos = [r for r in rs if struct_label(r) is True]
        neg = [r for r in rs if struct_label(r) is False]
        sub.append(f"| {s} | {sum(r['v2']['structural']['flag'] for r in pos)}/{len(pos)} | "
                   f"{sum(r['v2']['structural']['flag'] for r in neg)}/{len(neg)} |")
    sec = [r for r in rows if struct_label(r) is None]
    sub.append("")
    sub.append("Unlabeled / secondary: " + ", ".join(
        f"{r['set']}:{r['id']} ({r['tag']}) -> {'flag' if r['v2']['structural']['flag'] else 'clean'} "
        f"{r['v2']['structural']['fired']} {r['v2']['structural']['bad_runs']}" for r in sec))
    # sensitivity (one parameter at a time)
    sens = ["", "| parameter | value | TP | FP | FN |", "|---|---|---|---|---|"]
    out["sensitivity"] = {}
    for p, vals in ST.GRID.items():
        for v in vals:
            k = lambda r, p=p, v=v: bool(r["v2"]["structural"]["sensitivity"][p][str(v)])  # noqa: E731
            tp, fp, fn, _ = confusion(rows, k)
            d = "**" if v == ST.DEFAULTS[p] else ""
            sens.append(f"| {p} | {d}{v}{d} | {len(tp)} | {len(fp)} | {len(fn)} |")
            out["sensitivity"][f"{p}={v}"] = {"TP": len(tp), "FP": len(fp), "FN": len(fn)}
    # cue breakdown on positives
    cues = ["", "| clip | label | fired cues | flagged runs |", "|---|---|---|---|"]
    for r in sorted(rows, key=lambda x: (x["set"], x["id"])):
        lab = struct_label(r)
        sd = r["v2"]["structural"]
        if lab is True or sd["flag"]:
            cues.append(f"| {r['set']}:{r['id']} ({r['tag']}) | {lab} | {', '.join(sd['fired']) or '-'} | {sd['bad_runs']} |")
    return hdr + L + sub + sens + cues, out


def schedule_section():
    specs = ["h2a:6,22", "h2a:16,32", "h2a:26,42"]
    cases = {
        "ideal (+1 f lag, noise 0.03)": [SE.synthetic_curve(s, 49, lag=1, noise=0.03, seed=i) for i, s in enumerate(specs)],
        "late model (+6 f lag)": [SE.synthetic_curve(s, 49, lag=6, noise=0.03, seed=i) for i, s in enumerate(specs)],
        "timing collapse (same curve)": [SE.synthetic_curve(specs[1], 49, noise=0.02, seed=0) + 0.01 * i for i in range(3)],
        "order swap": [SE.synthetic_curve(s, 49) for s in specs[::-1]],
        "never completes (amp 0.3)": [SE.synthetic_curve(s, 49, amp=0.3) for s in specs],
        "noisy (noise 0.15)": [SE.synthetic_curve(s, 49, noise=0.15, seed=7 + i) for i, s in enumerate(specs)],
    }
    L = ["| synthetic case | monotonic (onset & arrival) | monotonic mid | shift gain | mean max boundary err (f) | "
         "E_schedule mean | collapse |", "|---|---|---|---|---|---|---|"]
    res = {}
    for name, curves in cases.items():
        r = SE.score_counterfactual(curves, specs, ["early", "centered", "late"])
        res[name] = {k: r[k] for k in ("monotonic", "monotonic_mid", "shift_gain", "mean_abs_boundary_error",
                                       "E_schedule_mean", "timing_collapse")}
        L.append(f"| {name} | {_fmt(r['monotonic'])} | {_fmt(r['monotonic_mid'])} | {_fmt(r['shift_gain'])} | "
                 f"{_fmt(r['mean_abs_boundary_error'])} | {_fmt(r['E_schedule_mean'])} | {_fmt(r['timing_collapse'])} |")
    return L, res


# ------------------------------------------------------------------------------------------------ figures
def fig_football(rows, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    names = [r["id"].replace("_", " ") for r in rows]
    panels = [("Spill outside R1∪R2 (% of strong changes)", [r["v2"]["spill_ladder"]["v1"] for r in rows],
               [r["v2"]["spill_cam_pct_max"] for r in rows], schema.T["spill_pct"]),
              ("LPIPS-T peak in the morph leg (v2: excess over source)", [r["v1_lpips_t_bbox_leg_peak"] for r in rows],
               [leg_peak(r["v2"].get("lpips_t_excess_legs")) for r in rows], schema.T["lpips_t_bbox"]),
              ("R3 LPIPS vs source (v2: min(raw, aligned))", [r["v1_r3_lpips"] for r in rows],
               [min(r["v1_r3_lpips"], r["v2"]["r3_lpips_aligned"]) for r in rows],
               schema.T["r3_lpips"])]
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.2), dpi=150, sharey=True)
    y = np.arange(len(rows))
    for ax, (title, a, b, thr) in zip(axes, panels):
        ax.barh(y - 0.2, a, height=0.36, color=BEFORE, label="v1 (raw)", edgecolor="white", linewidth=1)
        ax.barh(y + 0.2, b, height=0.36, color=AFTER, label="v2 (camera-compensated)", edgecolor="white", linewidth=1)
        ax.axvline(thr, color=INK, ls="--", lw=1)
        ax.text(thr, len(rows) - 0.4, f" threshold {thr}", color=INK, fontsize=7, va="bottom")
        ax.set_title(title, fontsize=9, color=INK, loc="left")
        ax.grid(axis="x", color=GRID, lw=0.6)
        ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        ax.tick_params(colors=INK2, labelsize=8)
    axes[0].set_yticks(y, names)
    axes[0].invert_yaxis()
    axes[0].legend(loc="lower right", fontsize=7, frameon=False)
    fig.suptitle("Football finals: v1 vs camera-compensated v2 inputs (same schema.T thresholds)", fontsize=10,
                 color=INK, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(path, facecolor="white")
    plt.close(fig)


def fig_seed3(out, rec, path, frames=range(14, 38)):
    from .common import read_clip
    z = np.load(out / "fg" / "beach720_s3.npz")
    shape = tuple(z["shape"])
    fg = np.unpackbits(z["fg"], axis=-1)[..., :shape[2]].astype(bool)
    fr, _ = read_clip(rec["path"], size=(shape[2], shape[1]))
    sd = rec["v2"]["structural"]
    bad = set(sd["bad_frames"])
    tiles = []
    for t in frames:
        im = fr[t].copy()
        m = fg[t]
        edge = m & ~cv2.erode(m.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
        im[edge] = (37, 125, 224)
        pf = sd["per_frame"][t]
        if pf.get("peaks"):
            ys = np.where(m)[0]
            for x in pf["peaks"]:
                cv2.drawMarker(im, (int(x), int(ys.min()) - 12), (244, 114, 48), cv2.MARKER_TRIANGLE_DOWN, 18, 3)
        ys, xs = np.where(m)
        x0, x1 = max(0, xs.min() - 30), min(shape[2], xs.max() + 30)
        y0, y1 = max(0, ys.min() - 30), min(shape[1], ys.max() + 10)
        c = cv2.resize(im[y0:y1, x0:x1], (240, int(240 * (y1 - y0) / (x1 - x0))))
        c = cv2.resize(c, (240, 170))
        bar = np.full((22, 240, 3), 255, np.uint8)
        lab = f"f{t}  " + ("FLAG " + ",".join(k for k in ST.CUES if pf.get(k)) if t in bad else
                           ",".join(k for k in ST.CUES if pf.get(k)) or "-")
        cv2.putText(bar, lab, (4, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (25, 25, 25), 1, cv2.LINE_AA)
        tile = np.concatenate([bar, c], 0)
        if t in bad:
            tile = cv2.copyMakeBorder(tile[3:-3, 3:-3], 3, 3, 3, 3, cv2.BORDER_CONSTANT, value=(236, 70, 71))
        tiles.append(tile)
    rows = [np.concatenate(tiles[i:i + 8], 1) for i in range(0, len(tiles), 8)]
    head = np.full((30, rows[0].shape[1], 3), 255, np.uint8)
    cv2.putText(head, "Beach 720p seed 3 (hero720_hfsoft_k4t50_s3), structural.py: blue = generated fg outline, "
                "orange = top-profile peaks, red border = flagged run", (6, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                (25, 25, 25), 1, cv2.LINE_AA)
    cv2.imwrite(str(path), cv2.cvtColor(np.concatenate([head] + rows, 0), cv2.COLOR_RGB2BGR))


def write_report(out):
    out = Path(out)
    R = _load(out)
    fb_L, fb_rows = football_table(R)
    e1_L, e1 = exp1_tables(R)
    st_L, st = structural_section(R)
    sc_L, sc = schedule_section()
    fig_football(fb_rows, out / "fig_eval_v2_football_before_after.png")
    s3 = R.get(("beach720", "s3"))
    if s3:
        fig_seed3(out, s3, out / "fig_structural_seed3.png")
    spec = json.loads((out / "heldout_spec.json").read_text()) if (out / "heldout_spec.json").exists() else None
    res = {"football": {r["id"]: {"cond_v1": r["cond_v1"], "cond_v2": r["cond_v2"], "spill_ladder": r["v2"]["spill_ladder"],
                                  "overhang_sens": r["v2"]["overhang_sens"],
                                  "lpips_t_leg_v1": r["v1_lpips_t_bbox_leg_peak"],
                                  "lpips_t_leg_excess": leg_peak(r["v2"].get("lpips_t_excess_legs")),
                                  "lpips_t_leg_mc_diag": leg_peak(r["v2"]["lpips_t_mc_legs"]),
                                  "r3_lpips_v1": r["v1_r3_lpips"], "r3_lpips_aligned": r["v2"]["r3_lpips_aligned"],
                                  "spill_cam_series": r["v2"].get("spill_cam_series")} for r in fb_rows},
           "exp1": e1, "structural": st, "schedule_synthetic": sc,
           "seed3": None if not s3 else {k: s3["v2"]["structural"][k] for k in ("flag", "fired", "bad_runs", "two_peaks_frames",
                                                                                "sensitivity")}}
    (out / "eval_v2_results.json").write_text(json.dumps(res, indent=1, default=str))
    md = ["# Eval v2 results tables (auto-generated by `eval_v2 report`)", "", "## Football finals", ""] + fb_L + \
         ["", "## Beach 720p seeds (scored on the 832x480 bench task)", ""] + beach_table(R) + \
         ["", "## Exp 1 (34 clips)", ""] + e1_L + ["", "## Structural detector", ""] + st_L + \
         ["", "## schedule_eval on synthetic curves", ""] + sc_L
    if spec:
        md += ["", "## Held-out spec", "", f"frozen sha256 `{spec['frozen_sha256'][:16]}...`; tuning sources "
               f"{len(spec['tuning_sources'])}; held-out {len(spec['heldout'])}; excluded {len(spec['excluded'])}.", "",
               "| id | status | frames | fingerprint |", "|---|---|---|---|"]
        md += [f"| {h['id']} | {h['status']} | {h.get('frames', '-')} | {h['fingerprint']} |" for h in spec["heldout"]]
    (out / "EVAL_V2_TABLES.md").write_text("\n".join(md) + "\n")
    print(json.dumps({"far": [e1["far_v1"], e1["far_v2"], e1["n_fail"]], "slipped": e1["slipped_v2"],
                      "struct": {k: {kk: v[kk] for kk in ("TP", "FP", "FN")} for k, v in st.items() if k != "sensitivity"}},
                     indent=1))
