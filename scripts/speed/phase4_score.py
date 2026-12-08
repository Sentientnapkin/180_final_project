#!/usr/bin/env python3
"""Phase 4 preview-then-finalize scoring: True Morph Gate numerics + bench_metrics flicker / pop per clip, then
preview-vs-final rank agreement.

  phase4_score.py score   --tier preview --root DIR [--gpu G]   # DIR/<tier>/s<seed>/out.mp4 -> DIR/<tier>_scores.json
  phase4_score.py analyze --root DIR                            # -> DIR/ANALYSIS.md + DIR/analysis.json

Per clip (gate metrics on the Region-3-preserved clip, as true_morph_gate review):
  peak_adj_lpips (gate < 0.20), endpoint_dino_min (> 0.90), animal_clip_margin (> 0), preserved_r3_mse,
  fg_spill_pct, numeric gate pass;
  k1_pop = max adjacent-frame LPIPS over f4-f16 (the outbound jump around the k1 lock at f13, where the
  frontier's seed-dependent failures sit: peak frames 7-13);
  flicker_warp_err, global_pop_ratio (bench_metrics.Scorer; a single 49-frame render has no chained seams, so
  'seam pop' is the clip's max/median frame-diff ratio).
Composite (lower = better): mean rank over peak_adj_lpips, k1_pop, endpoint_dino (desc), animal margin (desc),
flicker, global_pop, + N if the numeric gate fails (gate failures sort last).
"""
import argparse
import json
from pathlib import Path
import subprocess
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
from anchored import BUNDLE, CFG_DIR, TASK  # noqa: E402

K1_WINDOW = (4, 16)  # lpips_jump_curve[i] = LPIPS(f_i, f_{i+1}); f4..f16 brackets the k1 lock (f13)
METRICS = [("peak_adj_lpips", 1), ("k1_pop", 1), ("endpoint_dino_min", -1), ("animal_clip_margin", -1),
           ("flicker_warp_err", 1), ("global_pop_ratio", 1)]


def gate_pass(m):
    return (m["peak_adj_lpips"] < 0.20 and m["preserved_r3_mse"] < 0.004 and m["endpoint_dino_min"] > 0.90
            and m["fg_spill_pct"] < 1.0 and m["animal_clip_margin"] > 0)


def score(a):
    root = Path(a.root)
    clips = sorted((root / a.tier).glob("s*/out.mp4"), key=lambda p: int(p.parent.name[1:]))
    review = root / f"{a.tier}_review"
    if not (review / "numeric.json").exists() or a.force:
        cmd = [sys.executable, str(HERE.parent / "true_morph_gate.py"), "review", "--task", str(TASK),
               "--regions", f"{BUNDLE}/regions.npz", "--out", str(review), "--animal-weights",
               str(CFG_DIR / "j3_std.json")] + [f"{p.parent.name}={p}" for p in clips]
        subprocess.run(cmd, check=True, cwd=HERE.parent)
    numeric = json.loads((review / "numeric.json").read_text())
    from bench_metrics import Scorer, read_video
    sc = Scorer()
    rows = {}
    for p in clips:
        label = p.parent.name
        m = numeric[label]
        frames, _ = read_video(p)
        b = sc.score(frames, joins=[], animal_window=m["animal_window"])
        lj = m["lpips_jump_curve"]
        row = {k: m[k] for k in ("peak_adj_lpips", "peak_adj_lpips_frame", "endpoint_dino_min", "animal_clip_margin",
                                 "preserved_r3_mse", "fg_spill_pct", "self_flow_instability_peak")}
        row.update(k1_pop=round(max(lj[K1_WINDOW[0]:K1_WINDOW[1] + 1]), 4),
                   k1_pop_frame=K1_WINDOW[0] + int(np.argmax(lj[K1_WINDOW[0]:K1_WINDOW[1] + 1])),
                   flicker_warp_err=b["flicker_warp_err"], global_pop_ratio=b["global_pop_ratio"],
                   seed=int(label[1:]), mp4=str(p))
        log = p.parent / "log.json"
        if log.exists():
            row["render_sec"] = json.loads(log.read_text())["render_sec"]
        row["gate_pass"] = gate_pass(row)
        rows[label] = row
        print(label, {k: row[k] for k in ("peak_adj_lpips", "k1_pop", "endpoint_dino_min", "gate_pass")}, flush=True)
    (root / f"{a.tier}_scores.json").write_text(json.dumps({"backends": sc.backends(), "rows": rows}, indent=1))


def ranks(values, sign):
    from scipy.stats import rankdata
    return rankdata(sign * np.asarray(values, float))


def composite(rows, labels):
    n = len(labels)
    r = np.mean([ranks([rows[l][k] for l in labels], s) for k, s in METRICS], axis=0)
    return {l: float(r[i] + (0 if rows[l]["gate_pass"] else n)) for i, l in enumerate(labels)}


def analyze(a):
    from scipy.stats import spearmanr
    root = Path(a.root)
    pre = json.loads((root / "preview_scores.json").read_text())["rows"]
    fin = json.loads((root / "final_scores.json").read_text())["rows"]
    labels = sorted(set(pre) & set(fin), key=lambda l: int(l[1:]))
    cp, cf = composite(pre, labels), composite(fin, labels)
    out = {"n": len(labels), "per_metric": {}}
    lines = [f"# Phase 4 preview (lx2v4) vs final (40-step) — {len(labels)} seeds", "",
             "| metric | Spearman rho | p |", "|---|---|---|"]
    for k, _ in METRICS + [("composite", 1)]:
        x = [cp[l] for l in labels] if k == "composite" else [pre[l][k] for l in labels]
        y = [cf[l] for l in labels] if k == "composite" else [fin[l][k] for l in labels]
        rho, p = spearmanr(x, y)
        out["per_metric"][k] = {"rho": round(float(rho), 3), "p": round(float(p), 4)}
        lines.append(f"| {k} | {rho:+.3f} | {p:.3g} |")
    gp = [pre[l]["gate_pass"] for l in labels]
    gf = [fin[l]["gate_pass"] for l in labels]
    agree = sum(x == y for x, y in zip(gp, gf))
    top_p = sorted(labels, key=lambda l: cp[l])[:3]
    top_f = sorted(labels, key=lambda l: cf[l])[:3]
    top6_p = sorted(labels, key=lambda l: cp[l])[:6]
    out.update(gate_pass_preview=sum(gp), gate_pass_final=sum(gf), gate_agreement=agree, top3_preview=top_p,
               top3_final=top_f, top3_overlap=len(set(top_p) & set(top_f)),
               final_top3_in_preview_top6=len(set(top_f) & set(top6_p)),
               preview_top3_final_ranks=[sorted(labels, key=lambda l: cf[l]).index(l) + 1 for l in top_p])
    lines += ["", f"Numeric gate pass: preview {sum(gp)}/{len(labels)}, final {sum(gf)}/{len(labels)}, "
              f"same verdict on {agree}/{len(labels)} seeds.",
              f"Top-3 by composite: preview {top_p}, final {top_f}; overlap {out['top3_overlap']}/3; "
              f"final top-3 inside preview top-6: {out['final_top3_in_preview_top6']}/3; preview top-3 sit at final "
              f"ranks {out['preview_top3_final_ranks']}.", "",
              "| seed | prev peak | prev k1 | prev gate | prev comp | final peak | final k1 | final DINO | final margin | "
              "final flicker | final gpop | final gate | final comp |", "|" + "---|" * 13]
    for l in sorted(labels, key=lambda l: cf[l]):
        p, f = pre[l], fin[l]
        lines.append(f"| {l} | {p['peak_adj_lpips']:.3f}@{p['peak_adj_lpips_frame']} | {p['k1_pop']:.3f} | "
                     f"{'PASS' if p['gate_pass'] else 'fail'} | {cp[l]:.2f} | {f['peak_adj_lpips']:.3f}@"
                     f"{f['peak_adj_lpips_frame']} | {f['k1_pop']:.3f} | {f['endpoint_dino_min']:.3f} | "
                     f"{f['animal_clip_margin']:+.3f} | {f['flicker_warp_err']:.2f} | {f['global_pop_ratio']:.2f} | "
                     f"{'PASS' if f['gate_pass'] else 'fail'} | {cf[l]:.2f} |")
    # every scored preview tier (lx2v4 = 'preview', plus e.g. preview_lx2v8 / preview_magcfg) vs final
    tiers = {}
    for path in sorted(root.glob("preview*_scores.json")):
        tier = path.name[:-len("_scores.json")]
        rows = json.loads(path.read_text())["rows"]
        common = [l for l in labels if l in rows]
        if len(common) < 5:
            continue
        ct, cfc = composite(rows, common), composite(fin, common)
        rho = {k: round(float(spearmanr([ct[l] if k == "composite" else rows[l][k] for l in common],
                                        [cfc[l] if k == "composite" else fin[l][k] for l in common])[0]), 3)
               for k in [m for m, _ in METRICS] + ["composite"]}
        t3 = sorted(common, key=lambda l: ct[l])[:3]
        f3 = sorted(common, key=lambda l: cfc[l])[:3]
        secs = [rows[l]["render_sec"] for l in common if "render_sec" in rows[l]]
        tiers[tier] = dict(n=len(common), rho=rho, top3=t3, top3_final=f3, top3_overlap=len(set(t3) & set(f3)),
                           final_top3_in_top6=len(set(f3) & set(sorted(common, key=lambda l: ct[l])[:6])),
                           gate_agreement=sum(rows[l]["gate_pass"] == fin[l]["gate_pass"] for l in common),
                           median_render_sec=float(np.median(secs)) if secs else None)
    if tiers:
        names = [m for m, _ in METRICS] + ["composite"]
        lines += ["", "## Preview tiers vs final (Spearman rho per metric)", "",
                  "| tier | n | median s/clip | " + " | ".join(names) + " | top-3 overlap | final top-3 in tier top-6 | "
                  "gate agree |", "|" + "---|" * (len(names) + 6)]
        for t, d in tiers.items():
            lines.append(f"| {t} | {d['n']} | {d['median_render_sec']} | " + " | ".join(f"{d['rho'][k]:+.2f}" for k in names)
                         + f" | {d['top3_overlap']}/3 | {d['final_top3_in_top6']}/3 | {d['gate_agreement']}/{d['n']} |")
        lines.append("")
        lines.append("('preview' = lx2v4 4-step distill LoRA + compile.)")
    out["tiers"] = tiers
    out["composite_preview"], out["composite_final"] = cp, cf
    (root / "analysis.json").write_text(json.dumps(out, indent=1))
    (root / "ANALYSIS.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


def contact_sheet(frames, path, title, first=6, last=46, step=2, cols=7, scale=0.32, x0=64, x1=768):
    import cv2
    tiles = []
    for i in range(first, last + 1, step):
        t = cv2.resize(frames[i][:, x0:x1], None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        cv2.putText(t, f"f{i}", (4, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
        tiles.append(t)
    while len(tiles) % cols:
        tiles.append(np.zeros_like(tiles[0]))
    grid = np.concatenate([np.concatenate(tiles[r:r + cols], 1) for r in range(0, len(tiles), cols)], 0)
    head = np.zeros((26, grid.shape[1], 3), np.uint8)
    cv2.putText(head, title, (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.imwrite(str(path), cv2.cvtColor(np.concatenate([head, grid], 0), cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 90])


def best(a):
    """Top-3 final seeds by composite -> <root>/best_seeds/{i_sN.mp4, i_sN_halfspeed.mp4, i_sN_contact_f6-46.jpg}."""
    import shutil
    from bench_metrics import read_video
    root = Path(a.root)
    an = json.loads((root / "analysis.json").read_text())
    fin = json.loads((root / "final_scores.json").read_text())["rows"]
    cf = an["composite_final"]
    d = root / "best_seeds"
    d.mkdir(exist_ok=True)
    lines = ["# Phase 4 best full-quality seeds (Recipe 2 + endpoint fix, 40-step UniPC, engine path)", "",
             "Ranked by the final-tier composite (see ../ANALYSIS.md). Raw render, half-speed (8 fps) raw render, "
             "contact sheet of the Region-3-preserved clip f6-f46 every 2nd frame.", ""]
    for i, label in enumerate(sorted(cf, key=cf.get)[:a.n], 1):
        row = fin[label]
        src = Path(row["mp4"])
        stem = f"{i}_r2_{label}"
        shutil.copy(src, d / f"{stem}.mp4")
        shutil.copy(root / "final_review" / label / "out_halfspeed.mp4", d / f"{stem}_halfspeed.mp4")
        frames, _ = read_video(root / "final_review" / label / "preserved.mp4")
        contact_sheet(frames, d / f"{stem}_contact_f6-46.jpg",
                      f"{stem}  peak adjLPIPS {row['peak_adj_lpips']:.3f}@f{row['peak_adj_lpips_frame']}  "
                      f"DINO {row['endpoint_dino_min']:.3f}  margin {row['animal_clip_margin']:+.3f}")
        lines.append(f"{i}. `{stem}.mp4` — seed {row['seed']}: peak adj LPIPS {row['peak_adj_lpips']:.3f} @f"
                     f"{row['peak_adj_lpips_frame']}, k1 pop {row['k1_pop']:.3f}, endpoint DINO "
                     f"{row['endpoint_dino_min']:.3f}, animal margin {row['animal_clip_margin']:+.3f}, flicker "
                     f"{row['flicker_warp_err']:.2f}, global pop {row['global_pop_ratio']:.2f}, numeric gate "
                     f"{'PASS' if row['gate_pass'] else 'FAIL'}. Reproduce: `run_r2.sh <name> "
                     f"bundles/qwen_lock44_tops {row['seed']} <gpu> --endpoint_weights 1,1,0,0,0,0,0,0,0,0,0,0,1`.")
    (d / "README.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("score")
    s.add_argument("--tier", required=True)
    s.add_argument("--root", required=True)
    s.add_argument("--force", action="store_true")
    z = sub.add_parser("analyze")
    z.add_argument("--root", required=True)
    b = sub.add_parser("best")
    b.add_argument("--root", required=True)
    b.add_argument("--n", type=int, default=3)
    a = ap.parse_args()
    {"score": score, "analyze": analyze, "best": best}[a.cmd](a)


if __name__ == "__main__":
    main()
