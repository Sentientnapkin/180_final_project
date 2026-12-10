#!/usr/bin/env python3
"""Review assets for the Track 1 frontier runs (no scoring).

Per run dir: review_halfspeed.mp4 (source | output side by side, 8 fps = half of the 16 fps clip) and strip.jpg
(source row over output row at f0 / 25% / 50% / 75% / end). Per task: qualitative_<task>.png grid, one row per
(arm, seed) plus the source row, same five frames.

  python viz.py [--tasks beach,cal,tex] [--arms T1_lucy11,T1_ditto_local]
"""
import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from eval_bench.frontier.common import ARMS, FPS, OUT, SEEDS, load_source, run_dir, write_mp4  # noqa: E402


def read_mp4(path):
    cap = cv2.VideoCapture(str(path))
    out = []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        out.append(cv2.cvtColor(f, cv2.COLOR_BGR2RGB))
    return np.stack(out)


def picks(n):
    return [0, round((n - 1) * .25), round((n - 1) * .5), round((n - 1) * .75), n - 1]


def label(img, text, scale=0.6):
    img = img.copy()
    cv2.putText(img, text, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), 3, cv2.LINE_AA)
    cv2.putText(img, text, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, scale, (255, 255, 255), 1, cv2.LINE_AA)
    return img


def row(frames, idx, w, tag=None):
    h = round(frames.shape[1] * w / frames.shape[2])
    cells = [label(cv2.resize(frames[i], (w, h), interpolation=cv2.INTER_AREA), f"f{i}") for i in idx]
    r = np.concatenate(cells, 1)
    return _tag(r, tag) if tag else r


def _tag(r, tag):
    bar = np.full((24, r.shape[1], 3), 255, np.uint8)
    cv2.putText(bar, tag, (6, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1, cv2.LINE_AA)
    return np.concatenate([bar, r], 0)


def save_rgb(path, img):
    params = [cv2.IMWRITE_JPEG_QUALITY, 90] if str(path).endswith(".jpg") else []
    cv2.imwrite(str(path), cv2.cvtColor(img, cv2.COLOR_RGB2BGR), params)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", default="beach,cal,tex")
    ap.add_argument("--arms", default="T1_lucy11,T1_ditto_local,T1_ditto_global")
    a = ap.parse_args()
    for task in a.tasks.split(","):
        t, src = load_source(task)
        idx = picks(t["n"])
        rows = [row(src, idx, 256, f"{task} source")]
        for arm in a.arms.split(","):
            assert arm in ARMS, arm
            for s in SEEDS:
                d = run_dir(task, arm, s)
                if not (d / "out.mp4").exists():
                    continue
                out = read_mp4(d / "out.mp4")
                n = min(len(out), len(src))
                if not (d / "review_halfspeed.mp4").exists():
                    sbs = np.concatenate([np.stack([label(f, "source") for f in src[:n]]),
                                          np.stack([label(f, f"{arm} s{s}") for f in out[:n]])], 2)
                    write_mp4(d / "review_halfspeed.mp4", sbs, fps=FPS // 2)
                save_rgb(d / "strip.jpg", np.concatenate([row(src, idx, 320, "source"),
                                                          row(out, idx, 320, f"{task} {arm} s{s}")], 0))
                rows.append(row(out, idx, 256, f"{arm} s{s}"))
        save_rgb(OUT / f"qualitative_{task}.png", np.concatenate(rows, 0))
        print(task, len(rows) - 1, "runs", flush=True)


if __name__ == "__main__":
    main()
