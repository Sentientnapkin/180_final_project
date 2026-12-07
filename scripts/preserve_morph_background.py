#!/usr/bin/env python3
"""Experimental preservation composite for a rendered study clip.

Keep the raw render for comparison. The task background is the observed area
outside the dilated union of the human and animal masks.
"""
import argparse
from pathlib import Path
import subprocess

import cv2
import numpy as np

from morph_study_contract import ENDPOINT_LOCKS, FPS, FRAMES, HEIGHT, WIDTH
from morph_study_eval import read_study_clip


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--task_npz', type=Path, required=True)
    parser.add_argument('--input', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--feather', type=float, default=8.0)
    args = parser.parse_args()
    if args.feather <= 0:
        parser.error('feather must be positive')
    frames = read_study_clip(args.input)
    if frames is None:
        parser.error('input does not meet the study video format')
    with np.load(args.task_npz, allow_pickle=False) as task:
        source = task['source']
        background = task['background']
    if source.shape != frames.shape or background.shape != frames.shape[:-1]:
        parser.error('task and video are not aligned')
    for i in range(FRAMES):
        if any(first <= i <= last for first, last in ENDPOINT_LOCKS):
            frames[i] = source[i]
        else:
            weight = cv2.GaussianBlur(background[i].astype(np.float32), (0, 0), args.feather)[..., None]
            frames[i] = np.clip(frames[i] * (1 - weight) + source[i] * weight, 0, 255).astype(np.uint8)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run([
        'ffmpeg', '-loglevel', 'error', '-y', '-f', 'rawvideo', '-pix_fmt', 'rgb24',
        '-s', f'{WIDTH}x{HEIGHT}', '-r', str(FPS), '-i', '-', '-c:v', 'libx264',
        '-crf', '12', '-pix_fmt', 'yuv420p', str(args.output),
    ], input=frames.tobytes(), check=True)


if __name__ == '__main__':
    main()
