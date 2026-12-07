#!/usr/bin/env python3
"""Judge repaired transition grids using two blinded A/B orders per task."""

import argparse
import json
from pathlib import Path
import random

from run_morph_agent import image_data, invoke

RUBRIC = """Judge only double limbs, detached appendages, and seam halos.
Each comparison has two grids with six chronological transition frames.
Each pair lists zero-based image indices in A, B order. Choose A or B for
fewer or less severe defects, or tie.
Return JSON with "choices" (one "A", "B", or "tie" for each pair in order)
and "usage" containing input and output token counts."""


def judge_task(task, policy, rng, log):
    if not all(Path(task[name]).is_file() for name in ("with_skill", "no_skill", "baseline")):
        raise ValueError(f"missing comparison grid for {task['task']}")

    matchups = [("with_skill", "no_skill"), ("with_skill", "baseline"), ("no_skill", "baseline")]
    rng.shuffle(matchups)
    orders = [rng.sample(pair, 2) for pair in matchups]
    names = ["with_skill", "no_skill", "baseline"]
    payloads = {name: image_data(task[name]) for name in names}

    for swap in range(2):
        pair_order = orders if swap == 0 else [order[::-1] for order in orders]
        rng.shuffle(names)
        import sys
        reply = invoke([sys.executable, str(policy)], [], log, {
            "system": RUBRIC, "images": [payloads[name] for name in names],
            "pairs": [[names.index(name) for name in pair] for pair in pair_order],
        })
        if len(reply["choices"]) != len(pair_order):
            raise ValueError("judge returned the wrong number of decisions")
        judgments = {}
        for matchup, pair, vote in zip(matchups, pair_order, reply["choices"]):
            if vote not in ("A", "B", "tie"):
                raise ValueError("invalid judge vote")
            judgments[" vs ".join(matchup)] = "tie" if vote == "tie" else pair["AB".index(vote)]
        yield {
            "task": task["task"], "split": task["split"], "order": pair_order,
            "judgments": judgments, "usage": reply["usage"],
        }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tasks", required=True, type=Path, help="JSON array with task, split, and three grid paths.")
    parser.add_argument("--policy", required=True, type=Path, help="Executable accepting judge JSON on stdin.")
    parser.add_argument("--seed", required=True, type=int)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    tasks = json.loads(args.tasks.read_text(encoding="utf-8"))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    log = args.out.with_suffix(".log")
    rng = random.Random(args.seed)
    votes = [
        vote for task in tasks
        for vote in judge_task(task, args.policy.resolve(), rng, log)
    ]
    totals = {}
    for vote in votes:
        split = totals.setdefault(vote["split"], {})
        for matchup, winner in vote["judgments"].items():
            left, right = matchup.split(" vs ")
            counts = split.setdefault(matchup, {left: 0, right: 0, "tie": 0})
            counts[winner] += 1
    args.out.write_text(json.dumps({"totals": totals, "votes": votes}, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"calls": len(votes), "out": str(args.out)}))


if __name__ == "__main__":
    main()
