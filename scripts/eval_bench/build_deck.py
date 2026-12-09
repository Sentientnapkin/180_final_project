#!/usr/bin/env python3
"""Blinded human-rating deck (credibility run, Step 4) -> credibility_run/step4_human_deck/.

  Part A (8-property rubric, full speed + 0.5x toggle + 9-frame strip):
    10 Exp 1 anchors (one per failure mode, real clips preferred, + 1 genuine beach morph), the 4 football finals
    (720p), and the Step 2 best-of-4 of B1 / B2 / B3 / B5 on Beach and Cal (added once STEP2 DONE).
  Part B (pairwise, both orders -> 4 swap buckets): Ours (B5, else B4) vs B3 / B1 / B2 on Beach, Cal, Tex (8 pairs).

Every clip gets a blinded id item_001.. (shuffled, fixed seed); media/ and strips/ hold symlinks / strips under those
ids only. deck.json (served as session.json) has ids + task only; deck_key.json (never served) maps ids to sources.
deck_metric_rows.json gives analyze_human_ratings.py --results the strict + recalibrated schema verdicts per item.

  build_deck.py [--step2 best_of_4.json]     best_of_4.json: {"beach": {"B1": mp4, ...}, "cal": {...}, "tex": {...}}
Run:  cd scripts; $RT -m eval_bench.build_deck
"""
import argparse
import json
import random
import subprocess
from pathlib import Path

from .common import EVAL_ROOT, MORPH_RUNS

DECK = EVAL_ROOT / "credibility_run/step4_human_deck"
EXP1 = EVAL_ROOT / "exp1_stress_test"
S1 = EVAL_ROOT / "credibility_run/step1_finals"
S3 = EVAL_ROOT / "credibility_run/step3_calibration"
FAIL_MODES = ["no_op", "hard_cut", "cross_dissolve", "rider", "head_only", "persistent_animal", "delayed_morph",
              "bg_repaint", "crumple_cape"]
PAIR_PLAN = [("beach", "B3"), ("beach", "B1"), ("beach", "B2"), ("cal", "B3"), ("cal", "B1"), ("cal", "B2"),
             ("tex", "B3"), ("tex", "B1")]
PART_A_ARMS = ("B1", "B2", "B3", "B5")


def exp1_anchors():
    key = json.loads((EXP1 / "exp1_key.json").read_text())
    man = {c["id"]: c for c in json.loads((EXP1 / "exp1_manifest.json").read_text())["clips"]}
    out = []
    for mode in FAIL_MODES + ["genuine_morph"]:
        cands = [cid for cid in sorted(key) if key[cid]["tag"] == mode and cid in man]
        if mode == "genuine_morph":
            cands = [c for c in cands if man[c]["task"] == "beach49"]
        cands.sort(key=lambda c: (key[c]["synthetic"], man[c]["task"] != "beach49", c))  # real, beach first
        c = cands[0]
        out.append({"src": "exp1", "ref": c, "tag": mode, "path": man[c]["path"], "task": man[c]["task"],
                    "desc": key[c]["desc"]})
    return out


def football_finals():
    fb = MORPH_RUNS / "football/renders/best"
    return [{"src": "football_final", "ref": f"final_{s}_720p", "tag": "final", "path": str(fb / f"{s}_hl1_720p.mp4"),
             "task": s, "desc": f"football final {s} 720p"} for s in ("uw", "tex", "psu", "cal")]


def _norm(best):
    """best_of_4 entries may be an mp4 path or {"mp4": path, "score": score-json path}."""
    out, scores = {}, {}
    for task, arms in best.items():
        for arm, v in arms.items():
            out.setdefault(task, {})[arm] = v["mp4"] if isinstance(v, dict) else v
            if isinstance(v, dict) and v.get("score"):
                scores[f"{task}_{arm}_best4"] = v["score"]
    return out, scores


def step2_items(best):
    a, pairs = [], []
    for task in ("beach", "cal"):
        for arm in PART_A_ARMS:
            p = best.get(task, {}).get(arm)
            if p:
                a.append({"src": "step2", "ref": f"{task}_{arm}_best4", "tag": arm, "path": p, "task": task,
                          "desc": f"Step 2 {arm} best-of-4 on {task}"})
    for task, base in PAIR_PLAN:
        ours = best.get(task, {}).get("B5") or best.get(task, {}).get("B4")
        other = best.get(task, {}).get(base)
        if ours and other:
            ours_arm = "B5" if best[task].get("B5") else "B4"
            pairs.append((task, ours_arm, ours, base, other))
    return a, pairs


def make_strip(src, dst):
    if dst.exists():
        return
    n = int(subprocess.run(["ffprobe", "-v", "error", "-count_packets", "-select_streams", "v:0", "-show_entries",
                            "stream=nb_read_packets", "-of", "csv=p=0", str(src)], capture_output=True,
                           text=True).stdout.strip() or 49)
    step = max(1, (n - 1) // 8)
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(src), "-vf",
                    f"select='not(mod(n\\,{step}))',scale=240:-2,tile=9x1", "-frames:v", "1", "-q:v", "4", str(dst)],
                   check=True)


def metric_rows(key):
    """Strict + recalibrated verdicts per item (from the Step 1 / Step 3 / Exp 1 score files)."""
    from . import recalibrate_schema as R
    cal = json.loads((S3 / "calibrated_thresholds.json").read_text()) if (S3 / "calibrated_thresholds.json").exists() else None
    scores = {}
    for cid in {v["ref"] for v in key.values() if v["src"] == "exp1"}:
        scores[cid] = (json.loads((EXP1 / "scores" / f"{cid}.json").read_text()), None)
    fin = S1 / "football_finals_scores.json"
    if fin.exists():
        for k, e in json.loads(fin.read_text()).items():
            scores[f"final_{k}"] = (e["full"], "broadcast")
    for k, v in key.items():
        if v["src"] == "step2" and v.get("score"):
            scores[v["ref"]] = (json.loads(Path(v["score"]).read_text()), None)
    rows = []
    man = {c["id"]: c for c in json.loads((EXP1 / "exp1_manifest.json").read_text())["clips"]}
    for item, v in sorted(key.items()):
        if v["ref"] not in scores:
            continue
        r, dom = scores[v["ref"]]
        if isinstance(r, dict) and "full" in r and "timing" not in r:
            r = r["full"]
        dom = dom or R.domain(man[v["ref"]]["task"] if v["ref"] in man else v["task"])
        s = R.verdict(r, R.STRICT, dom)
        row = {"id": item, "cond": s, "flags": R.flags_for(r, R.STRICT, dom)}
        if cal:
            row["cond_recalibrated"] = R.verdict(r, cal["recalibrated"]["cfg"], dom)
        rows.append(row)
    return rows


def build(best=None, seed=180):
    best, s2scores = _norm(best or {})
    a_items = exp1_anchors() + football_finals()
    s2a, s2pairs = step2_items(best)
    a_items += s2a
    pair_clips = []
    for task, oa, op, ba, bp in s2pairs:
        for arm, p in ((oa, op), (ba, bp)):
            ref = f"{task}_{arm}_best4"
            if not any(x["ref"] == ref for x in a_items + pair_clips):
                pair_clips.append({"src": "step2", "ref": ref, "tag": arm, "path": p, "task": task,
                                   "desc": f"Step 2 {arm} best-of-4 on {task} (Part B only)", "part_b_only": True})
    allc = a_items + pair_clips
    for c in allc:
        if c["ref"] in s2scores:
            c["score"] = s2scores[c["ref"]]
    for c in allc:
        if not Path(c["path"]).exists():
            raise FileNotFoundError(c["path"])
    rng = random.Random(seed)
    order = list(range(len(allc)))
    rng.shuffle(order)
    key = {}
    for i, j in enumerate(order):
        key[f"item_{i + 1:03d}"] = allc[j]
    by_ref = {v["ref"]: k for k, v in key.items()}
    for d in ("media", "strips", "ratings"):
        (DECK / d).mkdir(parents=True, exist_ok=True)
    for f in (DECK / "media").glob("item_*.mp4"):
        f.unlink()
    for item, c in key.items():
        link = DECK / "media" / f"{item}.mp4"
        link.symlink_to(c["path"])
        strip = DECK / "strips" / f"{item}.jpg"
        if strip.exists():
            strip.unlink()
        make_strip(c["path"], strip)
    clips = [{"id": k, "task": v["task"]} for k, v in sorted(key.items()) if not v.get("part_b_only")]
    pairs = []
    for task, oa, op, ba, bp in s2pairs:
        x, y = by_ref[f"{task}_{oa}_best4"], by_ref[f"{task}_{ba}_best4"]
        a, b = sorted([x, y])
        pairs += [{"pair": f"{a}|{b}", "left": a, "right": b}, {"pair": f"{a}|{b}", "left": b, "right": a}]
    rng.shuffle(pairs)
    deck = {"clips": clips, "pairs": pairs, "version": "credibility_run step4",
            "note": "blinded; ids only. Part A = clips (rubric), Part B = pairs (both orders)."}
    (DECK / "deck.json").write_text(json.dumps(deck, indent=1))
    (DECK / "deck_key.json").write_text(json.dumps(key, indent=1))
    (DECK / "deck_metric_rows.json").write_text(json.dumps({"rows": metric_rows(key)}, indent=1))
    print(f"Part A {len(clips)} clips, Part B {len(pairs)} trials ({len(pairs) // 2} pairs), {len(key)} media -> {DECK}")
    return deck, key


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--step2", help="best_of_4.json from Step 2 ({task: {arm: mp4}})")
    a = ap.parse_args()
    build(json.loads(Path(a.step2).read_text()) if a.step2 else None)


if __name__ == "__main__":
    main()
