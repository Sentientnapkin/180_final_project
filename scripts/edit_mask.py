#!/usr/bin/env python3
"""Build a lossless mask bundle from the clean source clip and animal anchors."""

import json
from pathlib import Path
import re

from morph_study_contract import (
    FRAMES,
    MID_LOCK,
    StudyParser,
    emit_error,
    frame_range,
    nonnegative_int,
)


def main():
    parser = StudyParser(description=__doc__)
    parser.add_argument("--task", required=True, help="Study task ID.")
    parser.add_argument("--out_bundle", required=True, help="Destination bundle path.")
    parser.add_argument(
        "--frame_range", type=frame_range,
        help="Frame range to edit, zero-based and inclusive (FIRST:LAST).",
    )
    parser.add_argument(
        "--region", choices=("all", "limbs", "torso", "head"), default="all",
        help="Body region to edit (default: %(default)s).",
    )
    parser.add_argument("--dilate_px", type=nonnegative_int, help="Mask dilation in pixels.")
    parser.add_argument("--wave_speed", type=float, help="Geodesic wave speed.")
    parser.add_argument(
        "--mid_lock", type=frame_range, default=MID_LOCK,
        help=f"Zero-based inclusive midpoint lock (default: {MID_LOCK[0]}:{MID_LOCK[1]}).",
    )
    parser.add_argument("--seed", type=nonnegative_int, help="Random seed for the mask edit.")
    args = parser.parse_args()
    if not re.fullmatch(r"[A-Za-z0-9_-]+", args.task):
        parser.error("invalid task ID")
    task_path = Path(__file__).resolve().parents[1] / "data" / "study" / args.task / "task.npz"
    if not task_path.is_file():
        emit_error("task_data_missing")
        return 1

    import numpy as np

    from morph_study_bundle import REGIONS, build_conditioning, write_bundle

    try:
        with np.load(task_path, allow_pickle=False) as task:
            video, mask = build_conditioning(
                task["source"], task["anchor"], {region: task[region] for region in REGIONS}, args,
                alpha=task.get("geodesic_alpha"),
            )
            prompt = task["prompt"].item()
            if not isinstance(prompt, str) or not prompt.strip():
                raise ValueError("invalid_prompt")
        write_bundle(args.out_bundle, video, mask, args.task, prompt)
    except (OSError, KeyError, ValueError):
        emit_error("invalid_task_or_bundle")
        return 1

    print(json.dumps({
        "bundle": args.out_bundle,
        "frames": FRAMES,
        "masked_ratio": float(np.count_nonzero(mask) / mask.size),
    }, separators=(",", ":")))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
