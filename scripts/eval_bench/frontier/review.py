#!/usr/bin/env python3
"""Review assets for Agent Q's Track 1 runs (CPU only): per run a half-speed review mp4 (review_half.mp4, 8 fps) and
strip.jpg (8 evenly spaced frames, frame index labelled); per task a qualitative grid PNG
(frontier_baselines/<task>/qualitative_<task>_agentQ.png: source row + one row per arm/seed).

  review.py [--arms T1_qwen_perframe,T1_wan22_vace,T1_wan22_vace_keys]
"""
import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

SCRIPTS = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(SCRIPTS))
from eval_bench.common import read_clip, write_clip  # noqa: E402

FRONTIER = Path("/data/backups/rganapa/Sebastian/morph_runs/eval_framework/credibility_run/frontier_baselines")
ARMS = ("T1_qwen_perframe", "T1_wan22_vace", "T1_wan22_vace_keys")


def pick(n, k):
    return np.linspace(0, n - 1, k).round().astype(int)


def strip(frames, k=8, tw=208):
    th = int(round(frames.shape[1] * tw / frames.shape[2]))
    tiles = []
    for i in pick(len(frames), k):
        im = cv2.resize(frames[i], (tw, th), interpolation=cv2.INTER_AREA)
        cv2.putText(im, f"f{i}", (4, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 1, cv2.LINE_AA)
        tiles.append(im)
    return np.concatenate(tiles, 1)


def label(w, text, h=24):
    lab = np.zeros((h, w, 3), np.uint8)
    cv2.putText(lab, text, (6, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
    return lab


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arms", default=",".join(ARMS))
    a = ap.parse_args()
    from eval_bench.baselines.tasks import TASKS
    for task, t in TASKS.items():
        with np.load(t["task"]) as z:
            src = z["source"]
        s0 = strip(src)
        rows = [label(s0.shape[1], f"{task}: source ({t['direction']}, {t['schedule']})"), s0]
        for arm in a.arms.split(","):
            for d in sorted((FRONTIER / task).glob(f"{arm}_s*")):
                if not (d / "out.mp4").exists():
                    continue
                v, _ = read_clip(d / "out.mp4")
                if not (d / "review_half.mp4").exists():
                    write_clip(d / "review_half.mp4", v, fps=8)
                s = strip(v)
                cv2.imwrite(str(d / "strip.jpg"), cv2.cvtColor(s, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 90])
                rows += [label(s.shape[1], d.name), s]
        if len(rows) > 2:
            out = FRONTIER / task / f"qualitative_{task}_agentQ.png"
            cv2.imwrite(str(out), cv2.cvtColor(np.concatenate(rows, 0), cv2.COLOR_RGB2BGR))
            print(out)


if __name__ == "__main__":
    main()
