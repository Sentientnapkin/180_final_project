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


SHORT = {"c480": "c480\n832x480", "M": "M\n1040x592", "H": "H\n1152x656", "A": "A\n720 current",
         "B": "B\n720 margins\nx1.5", "C": "C\n720 matched\nlocks", "D": "D\n720 B+C", "E": "E\n720 shift\n7.5"}


def rate(shot, cell, seeds=None, key="rider"):
    hand = json.loads((WS / "hand_check.json").read_text())
    names = [k for k in hand if k.startswith(f"{shot}_{cell}_s")
             and (seeds is None or int(k.rsplit("_s", 1)[1]) in seeds)]
    if not names:
        return None, ""
    bad = sum(hand[k][0] in (("rider",) if key == "rider" else ("rider", "ghost")) for k in names)
    return bad / len(names), f"{bad}/{len(names)}"


def figure(rows, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    colors = {"beach": "#257de0", "uwh": "#f47230"}  # reference palette slots 1-2
    panels = [("Seeds 0-3, every cell: solid riders", [c for c, _ in CELLS], (0, 1, 2, 3), "rider"),
              ("Seeds 0-3, every cell: any double body (riders + ghosts)", [c for c, _ in CELLS], (0, 1, 2, 3), "any"),
              ("Dose-response, all seeds: riders", ["c480", "M", "H", "A"], None, "rider")]
    fig, axes = plt.subplots(1, 3, figsize=(17, 4.8), sharey=True, gridspec_kw={"width_ratios": [8, 8, 4]})
    for ax, (title, cells, seeds, key) in zip(axes, panels):
        x = np.arange(len(cells))
        w = 0.38
        for i, (shot, name) in enumerate(SHOTS):
            res = [rate(shot, c, seeds, key) for c in cells]
            pos = x + (i - 0.5) * (w + 0.02)
            vals = [np.nan if r[0] is None else r[0] for r in res]
            bars = ax.bar(pos, vals, w, color=colors[shot], label=name, zorder=3)
            for b, (v, t) in zip(bars, res):
                if t:
                    ax.text(b.get_x() + b.get_width() / 2, (v or 0) + 0.02, t, ha="center", va="bottom", fontsize=7.5,
                            color="#333333")
        ax.set_xticks(x)
        ax.set_xticklabels([SHORT[c] for c in cells], fontsize=7.5)
        ax.set_title(title, fontsize=10, loc="left")
        ax.set_ylim(0, 1.15)
        ax.grid(axis="y", color="#e6e6e6", zorder=0)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
    axes[0].set_ylabel("share of seeds (hand check)")
    axes[0].legend(frameon=False, fontsize=9, loc="upper left")
    fig.suptitle("WS-B native-720p rider study (lx2v4, CFG 1.0; the same 480p-built bundle resized by run_vace_anchored)",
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
