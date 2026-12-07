#!/usr/bin/env python3
"""Summarize real study results by split, with paired token and score deltas."""

import argparse
import json
from pathlib import Path
from statistics import mean

ARMS = ("geodesic", "keyframe_vace", "stitched_flf2v", "no_skill", "with_skill")
AGENTS = ("no_skill", "with_skill")
GATES = ("fmt", "end", "mid", "cut")


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def ordered_task(task):
    rows = {}
    tokens = {}
    for arm in ARMS:
        result = read_json(task[arm])
        if arm in AGENTS:
            tokens[arm] = sum(turn["usage"].get("total_tokens", 0) for turn in result["turns"])
            best = result["best"]
            result = best["evaluation"] if best is not None else None
        rows[arm] = result
    return rows, tokens


def passed(result):
    return result is not None and all(result["gates"][name] for name in GATES)


def summarize(tasks, tournament):
    lines = ["# Morph-repair study results", ""]
    for split in ("dev", "held_out"):
        subset = [task for task in tasks if task["split"] == split]
        lines.extend([f"## {'Development' if split == 'dev' else 'Held-out transfer'} (N={len(subset)})", ""])
        lines.extend([
            "| Task | Arm | Gates (fmt/end/mid/cut) | Quantitative score | Policy tokens |",
            "| --- | --- | --- | ---: | ---: |",
        ])
        paired_scores = []
        token_deltas = []
        for task in subset:
            results, tokens = ordered_task(task)
            for arm, result in results.items():
                gates = "/".join(str(result["gates"][gate]) for gate in GATES) if result else "—"
                score = result["s_quant"] if result else None
                score_text = f"{score:.4f}" if score is not None else "—"
                lines.append(f"| {task['task']} | {arm} | {gates} | {score_text} | {tokens.get(arm, '—')} |")
            control, skill = (results[arm] for arm in AGENTS)
            if passed(control) and passed(skill):
                paired_scores.append(skill["s_quant"] - control["s_quant"])
            token_deltas.append(tokens["with_skill"] - tokens["no_skill"])
        lines.append("")
        if paired_scores:
            lines.append(f"Mean paired score change with skill was {mean(paired_scores):+.4f} "
                         f"across {len(paired_scores)} pairs that passed all gates.")
        if token_deltas:
            lines.append(f"Mean paired token change with skill was {mean(token_deltas):+.1f}.")
        lines.append("")

        if tournament and split in tournament["totals"]:
            lines.extend(["| Blinded matchup | First wins | Second wins | Ties |",
                          "| --- | ---: | ---: | ---: |"])
            for matchup, counts in tournament["totals"][split].items():
                left, right = matchup.split(" vs ")
                lines.append(f"| {matchup} | {counts[left]} | {counts[right]} | {counts['tie']} |")
            lines.append("")
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tasks", required=True, type=Path, help="JSON task manifest with one result path per arm.")
    parser.add_argument("--tournament", type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    tasks = read_json(args.tasks)
    tournament = read_json(args.tournament) if args.tournament else None
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(summarize(tasks, tournament), encoding="utf-8")
    print(json.dumps({"tasks": len(tasks), "out": str(args.out)}))


if __name__ == "__main__":
    main()
