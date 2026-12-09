#!/usr/bin/env python3
"""Workstream B: factorial table (markdown) + fig_ws_b_factorial.png from ws_b/hand_check.json and ws_b/scores.json.

  $RT next_gen/ws_b_report.py   -> ws_b/factorial_table.md, ws_b/factorial.json, ws_b/fig_ws_b_factorial.png
"""
import json
from pathlib import Path

import numpy as np

WS = Path("/data/backups/rganapa/Sebastian/morph_runs/next_gen_opt/phase1_mechanisms/ws_b")
CELLS = [("c480", "832x480 control"), ("M", "1040x592"), ("H", "1152x656"), ("A", "1280x720 (current)"),
         ("B", "720 + margins x1.5"), ("C", "720 + matched locks"), ("D", "720 + margins x1.5 + matched locks"),
         ("E", "720 + flow shift 7.5")]
SHOTS = [("beach", "Beach"), ("uwh", "Washington")]


def collect():
    hand = json.loads((WS / "hand_check.json").read_text())
    scores = json.loads((WS / "scores.json").read_text()) if (WS / "scores.json").exists() else {}
    rows = []
    for shot, _ in SHOTS:
        for cell, desc in CELLS:
            names = sorted(k for k in hand if k.startswith(f"{shot}_{cell}_s"))
            if not names:
                continue
            lab = [hand[k][0] for k in names]
            sc = [scores[k]["summary"] for k in names if k in scores]
            mean = lambda key: (round(float(np.mean([s[key] for s in sc if s.get(key) is not None])), 3)  # noqa: E731
                                if any(s.get(key) is not None for s in sc) else None)
            rows.append({
                "shot": shot, "cell": cell, "desc": desc, "n": len(names), "seeds": [int(k.rsplit("_s", 1)[1]) for k in names],
                "rider": sum(x == "rider" for x in lab), "ghost": sum(x == "ghost" for x in lab),
                "any_double": sum(x in ("rider", "ghost") for x in lab),
                "rider_seeds": [int(k.rsplit("_s", 1)[1]) for k in names if hand[k][0] == "rider"],
                "n_scored": len(sc), "strict_pass": sum(bool(s["pass_strict"]) for s in sc),
                "single_body_flag": sum(bool(s.get("single_body_flag")) for s in sc),
                "lpips_t_leg_peak": mean("lpips_t_bbox_leg_peak"), "r3_lpips": mean("r3_lpips"),
                "endpoint_dino": mean("endpoint_dino"), "single_body_bad_rate": mean("single_body_bad_rate")})
    return rows


def table(rows):
    md = ["| shot | cell | setting | n | riders (hand) | + ghost doubles | any double | strict pass | single_body flag | "
          "LPIPS-T leg peak | R3 LPIPS | end DINO |", "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        f = lambda v: "-" if v is None else f"{v:.3f}"  # noqa: E731
        md.append(f"| {r['shot']} | {r['cell']} | {r['desc']} | {r['n']} | **{r['rider']}/{r['n']}**"
                  f"{' (s' + ','.join(map(str, r['rider_seeds'])) + ')' if r['rider_seeds'] else ''} | {r['ghost']} | "
                  f"{r['any_double']}/{r['n']} | {r['strict_pass']}/{r['n_scored']} | {r['single_body_flag']}/{r['n_scored']} | "
                  f"{f(r['lpips_t_leg_peak'])} | {f(r['r3_lpips'])} | {f(r['endpoint_dino'])} |")
    return "\n".join(md)


def figure(rows, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    colors = {"beach": "#257de0", "uwh": "#f47230"}  # reference palette slots 1-2
    cells = [c for c, _ in CELLS if any(r["cell"] == c for r in rows)]
    descs = {c: d for c, d in CELLS}
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.6), sharey=True)
    for ax, (key, title) in zip(axes, [("rider", "Solid riders (hand check)"),
                                       ("any_double", "Any double body (riders + ghost doubles)")]):
        x = np.arange(len(cells))
        w = 0.38
        for i, (shot, name) in enumerate(SHOTS):
            vals, ns = [], []
            for c in cells:
                r = next((r for r in rows if r["shot"] == shot and r["cell"] == c), None)
                vals.append(r[key] / r["n"] if r else np.nan)
                ns.append(f"{r[key]}/{r['n']}" if r else "")
            pos = x + (i - 0.5) * (w + 0.02)
            bars = ax.bar(pos, vals, w, color=colors[shot], label=name, zorder=3)
            for b, t, v in zip(bars, ns, vals):
                if t:
                    ax.text(b.get_x() + b.get_width() / 2, (0 if np.isnan(v) else v) + 0.02, t, ha="center",
                            va="bottom", fontsize=8, color="#333333")
        ax.set_xticks(x)
        ax.set_xticklabels([f"{c}\n{descs[c]}" for c in cells], fontsize=7.5)
        ax.set_title(title, fontsize=11, loc="left")
        ax.set_ylim(0, 1.15)
        ax.grid(axis="y", color="#e6e6e6", zorder=0)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    axes[0].set_ylabel("share of seeds")
    axes[0].legend(frameon=False, fontsize=9, loc="upper left")
    fig.suptitle("Native-720p rider factorial (lx2v4, CFG 1.0, same 480p-built bundle resized in run_vace_anchored)",
                 fontsize=11, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(out, dpi=150)


def main():
    rows = collect()
    (WS / "factorial.json").write_text(json.dumps(rows, indent=1))
    (WS / "factorial_table.md").write_text(table(rows) + "\n")
    figure(rows, WS / "fig_ws_b_factorial.png")
    print(table(rows))


if __name__ == "__main__":
    main()
