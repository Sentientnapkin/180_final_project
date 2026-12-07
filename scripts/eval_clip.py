#!/usr/bin/env python3
"""Score a study clip and export its transition grid."""

from contextlib import redirect_stderr, redirect_stdout
import json
from pathlib import Path
import re
import traceback

from morph_study_contract import StudyParser, emit_error


def main():
    parser = StudyParser(description=__doc__)
    parser.add_argument("--mp4", required=True, help="MP4 to score.")
    parser.add_argument("--task", required=True, help="Study task ID.")
    parser.add_argument("--out_dir", required=True, help="Destination directory for evaluation artifacts.")
    args = parser.parse_args()
    if not re.fullmatch(r"[A-Za-z0-9_-]+", args.task):
        parser.error("invalid task ID")
    mp4 = Path(args.mp4)
    if not mp4.is_file():
        emit_error("clip_missing")
        return 1
    out_dir = Path(args.out_dir)
    try:
        out_dir.mkdir(parents=True, exist_ok=True)
        with (out_dir / f"{mp4.stem}_eval.log").open("w", encoding="utf-8") as log:
            with redirect_stdout(log), redirect_stderr(log):
                try:
                    diagnostics = {}
                    result = evaluate(mp4, args.task, out_dir, diagnostics)
                    sidecar = out_dir / f"{mp4.stem}_diagnostics.json"
                    sidecar.write_text(json.dumps(diagnostics) + "\n", encoding="utf-8")
                    receipt = out_dir / f"{mp4.stem}_eval.json"
                    receipt.write_text(json.dumps(result) + "\n", encoding="utf-8")
                except Exception:
                    traceback.print_exc(file=log)
                    raise
    except Exception:
        emit_error("evaluation_failed")
        return 1
    print(json.dumps(result, separators=(",", ":")))
    return 0


def evaluate(mp4, task_id, out_dir, diagnostics=None):
    import numpy as np
    from morph_study_eval import read_study_clip, score, write_grid

    frames = read_study_clip(mp4)
    result = {"run_id": mp4.stem}
    if diagnostics is not None:
        diagnostics.update(run_id=mp4.stem, task=task_id, format_valid=frames is not None)
    if frames is None:
        result.update(
            gates={"fmt": 0, "end": 0, "mid": 0, "cut": 0},
            max_jump_f=None, s_quant=None, grid=None,
        )
        return result

    import torch

    task_path = Path(__file__).resolve().parents[1] / "data" / "study" / task_id / "task.npz"
    with np.load(task_path, allow_pickle=False) as task:
        result.update(score(frames, task, "cuda" if torch.cuda.is_available() else "cpu", diagnostics))
    grid = out_dir / f"{mp4.stem}_grid.jpg"
    write_grid(frames, grid)
    result["grid"] = str(grid)
    return result


if __name__ == "__main__":
    raise SystemExit(main())
