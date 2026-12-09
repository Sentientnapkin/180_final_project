#!/usr/bin/env python3
"""Inter-rater agreement and human-vs-metric / human-vs-VLM agreement for the blinded rater exports.

  analyze_human_ratings.py [--ratings human_rater/ratings] [--out human_rater/agreement.json]
Krippendorff's alpha (ordinal for 1-5 properties, nominal for pass/fail and tags), Fleiss' kappa (pass/fail),
Cohen's kappa human-majority vs metric schema Pass, Spearman of mean human score vs metric quantities, and
pairwise: human 4-bucket swap counts, Cohen's kappa human vs VLM buckets on shared pairs.
"""
import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path("/data/backups/rganapa/Sebastian/morph_runs/eval_framework")


def krippendorff_alpha(data, level="nominal"):
    """data: units x raters array with np.nan for missing. Nominal / ordinal (rank-based) / interval."""
    data = np.asarray(data, float)
    units = [u[np.isfinite(u)] for u in data]
    units = [u for u in units if len(u) >= 2]
    if not units:
        return None
    vals = np.unique(np.concatenate(units))
    if level == "ordinal":
        counts = Counter(np.concatenate(units).tolist())
        cum, rank = 0.0, {}
        for v in vals:
            rank[v] = cum + (counts[v] - 1) / 2.0
            cum += counts[v]
        units = [np.array([rank[x] for x in u]) for u in units]
    def delta(a, b):
        return (a != b).astype(float) if level == "nominal" else (a - b) ** 2
    n = sum(len(u) for u in units)
    do = sum(delta(u[:, None], u[None, :]).sum() / (len(u) - 1) for u in units) / n
    allv = np.concatenate(units)
    de = delta(allv[:, None], allv[None, :]).sum() / (n * (n - 1))
    return None if de == 0 else round(float(1 - do / de), 4)


def fleiss_kappa(table):
    """table: units x categories counts (equal raters per unit)."""
    t = np.asarray(table, float)
    t = t[t.sum(1) > 1]
    if not len(t):
        return None
    n = t.sum(1)[0]
    p = t.sum(0) / t.sum()
    pi = ((t ** 2).sum(1) - n) / (n * (n - 1))
    pe = (p ** 2).sum()
    return None if pe == 1 else round(float((pi.mean() - pe) / (1 - pe)), 4)


def cohen_kappa(a, b):
    a, b = list(a), list(b)
    if not a:
        return None
    cats = sorted(set(a) | set(b), key=str)
    po = np.mean([x == y for x, y in zip(a, b)])
    pe = sum((a.count(c) / len(a)) * (b.count(c) / len(b)) for c in cats)
    return None if pe == 1 else round(float((po - pe) / (1 - pe)), 4)


def spearman(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    ok = np.isfinite(x) & np.isfinite(y)
    if ok.sum() < 3:
        return None
    rx, ry = np.argsort(np.argsort(x[ok])), np.argsort(np.argsort(y[ok]))
    return round(float(np.corrcoef(rx, ry)[0, 1]), 4)


def human_buckets(pairs):
    """pairs: list of {pair, left, right, winner} (both orders) -> {pair: bucket} using vlm_eval semantics."""
    by = {}
    for p in pairs:
        by.setdefault(p["pair"], []).append(p)
    out = {}
    for k, ps in by.items():
        a, b = k.split("|")
        if len(ps) < 2:
            continue
        w = [p["winner"] for p in ps[:2]]
        out[k] = ("tie" if w == ["tie", "tie"] else "consistent_A" if w == [a, a] else
                  "consistent_B" if w == [b, b] else "inconsistent")
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ratings", default=str(ROOT / "human_rater/ratings"))
    p.add_argument("--out", default=str(ROOT / "human_rater/agreement.json"))
    p.add_argument("--results", default=str(ROOT / "exp1_stress_test/exp1_results.json"),
                   help="metric rows {rows: [{id, cond, flags}]} keyed by the rated clip / item ids")
    p.add_argument("--vlm", default=str(ROOT / "exp1_stress_test/vlm_pairs.json"))
    a = p.parse_args()
    raters = {f.stem: json.loads(f.read_text()) for f in sorted(Path(a.ratings).glob("rater_*.json"))}
    if not raters:
        raise SystemExit("no rater_*.json yet")
    clips = sorted({c for r in raters.values() for c in r.get("rubric", {})})
    names = list(raters)
    res = {"raters": names, "n_clips": len(clips), "alpha": {}}
    props = sorted({k for r in raters.values() for v in r["rubric"].values() for k in v["props"]})
    for prop in props:
        m = [[raters[n]["rubric"].get(c, {}).get("props", {}).get(prop, np.nan) for n in names] for c in clips]
        res["alpha"][prop] = krippendorff_alpha(m, "ordinal")
    pf = [[float(raters[n]["rubric"][c]["pass"]) if c in raters[n]["rubric"] else np.nan for n in names] for c in clips]
    res["alpha"]["pass"] = krippendorff_alpha(pf, "nominal")
    full = [row for row in pf if all(np.isfinite(row))]
    res["fleiss_pass"] = fleiss_kappa([[sum(x == 1 for x in r), sum(x == 0 for x in r)] for r in full])
    maj = {c: np.nanmean(r) >= 0.5 for c, r in zip(clips, pf) if np.isfinite(r).any()}
    mean_score = {c: np.nanmean([np.mean(list(raters[n]["rubric"][c]["props"].values())) for n in names
                                 if c in raters[n]["rubric"]]) for c in clips}
    scores = Path(a.results)
    if scores.exists():
        rows = {r["id"]: r for r in json.loads(scores.read_text())["rows"]}
        shared = [c for c in clips if c in rows]
        res["n_shared_with_metrics"] = len(shared)
        res["kappa_human_vs_schema_pass"] = cohen_kappa([maj[c] for c in shared], [rows[c]["cond"]["Pass"] for c in shared])
        res["per_metric_kappa"] = {m: cohen_kappa([not maj[c] for c in shared], [bool(rows[c]["flags"].get(m)) for c in shared])
                                   for m in rows[shared[0]]["flags"]} if shared else {}
        res["spearman_human_score_vs_n_failed_conditions"] = spearman(
            [mean_score[c] for c in shared], [sum(not v for k, v in rows[c]["cond"].items() if k != "Pass") for c in shared])
    hb = {n: human_buckets(list(r.get("pairs", {}).values())) for n, r in raters.items()}
    res["human_pair_buckets"] = {n: dict(Counter(v.values())) for n, v in hb.items()}
    vlm = Path(a.vlm)
    if vlm.exists():
        vb = {f"{x['A']}|{x['B']}": x["bucket"] for x in json.loads(vlm.read_text())["pairs"]}
        vb.update({f"{x['B']}|{x['A']}": {"consistent_A": "consistent_B", "consistent_B": "consistent_A"}.get(x["bucket"], x["bucket"])
                   for x in json.loads(vlm.read_text())["pairs"]})
        res["kappa_human_vs_vlm"] = {n: cohen_kappa([v[k] for k in v if k in vb], [vb[k] for k in v if k in vb]) for n, v in hb.items()}
        vc = {c: x["pass"] for c, x in json.loads(vlm.read_text()).get("clips", {}).items() if x.get("pass") is not None}
        if vc:  # single-clip VLM verdicts (vlm_deck.py) vs the human majority pass
            sc = [c for c in clips if c in vc and c in maj]
            res["n_clips_vlm"] = len(sc)
            res["kappa_human_pass_vs_vlm_pass"] = cohen_kappa([bool(maj[c]) for c in sc], [vc[c] for c in sc])
    Path(a.out).write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
