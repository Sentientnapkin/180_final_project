#!/usr/bin/env python3
"""Experimental preservation composite for a rendered study clip.

Keep the raw render for comparison. Frames are handled in three ways:
  * transition frames (--transition, default 5:16 and 29:44): source background
    is restored only strictly outside a wide actor region = convex hull of the
    union of runner + lion + shadow masks, dilated by --hull_dilate_px, with a
    Gaussian feather (--transition_feather) that ramps up outside that region;
  * other endpoint-lock frames: copied from the source;
  * all remaining frames: task background feathered onto the render (--feather).
Transition ranges take precedence over endpoint locks where they overlap.

With --eval_task, the raw input and the preserved output are both scored and
written to <eval_dir>/eval_raw.json and <eval_dir>/eval_preserved.json.
"""
import argparse
import json
from pathlib import Path
import subprocess

import cv2
import numpy as np

from morph_study_contract import ENDPOINT_LOCKS, FPS, FRAMES, HEIGHT, WIDTH, frame_range
from morph_study_eval import read_study_clip

DEFAULT_TRANSITIONS = ((5, 16), (29, 44))


def load_masks(path, name, parser):
    """(49,H,W) masks from a .npy, or from one array of an .npz given as 'file.npz:key'."""
    if path is None:
        return None
    file, sep, key = str(path).rpartition(':')
    if sep and file.endswith('.npz'):
        with np.load(file, allow_pickle=False) as z:
            masks = z[key]
    else:
        masks = np.load(path, allow_pickle=False)
    if masks.shape != (FRAMES, HEIGHT, WIDTH):
        parser.error(f'{name} must have shape {(FRAMES, HEIGHT, WIDTH)}')
    return masks.astype(bool)


def shift_down(mask, pixels):
    """Union of the mask with copies shifted 1..pixels rows down (a cast-shadow band)."""
    if pixels <= 0:
        return mask
    kernel = np.zeros((2 * pixels + 1, 1), np.uint8)
    kernel[:pixels + 1] = 1  # anchor at center: picks up rows above -> extends downward
    return cv2.dilate(mask.astype(np.uint8), kernel).astype(bool)


def wide_region(union, dilate_px):
    """Filled convex hull of all actor pixels, dilated by dilate_px."""
    region = np.zeros(union.shape, np.uint8)
    if not union.any():
        return region.astype(bool)
    contours, _ = cv2.findContours(union.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    hull = cv2.convexHull(np.concatenate(contours))
    cv2.fillConvexPoly(region, hull, 1)
    if dilate_px > 0:
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * dilate_px + 1,) * 2)
        region = cv2.dilate(region, kernel)
    return region.astype(bool)


def outside_weight(preserved, feather):
    """Blend weight that is exactly 0 on/inside the region and ramps to 1 ~2*feather px outside."""
    radius = int(round(feather))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1,) * 2)
    core = cv2.erode(preserved.astype(np.uint8), kernel, borderType=cv2.BORDER_REPLICATE)
    weight = cv2.GaussianBlur(core.astype(np.float32), (0, 0), feather / 3)
    return weight * preserved


def write_clip(frames, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run([
        'ffmpeg', '-loglevel', 'error', '-y', '-f', 'rawvideo', '-pix_fmt', 'rgb24',
        '-s', f'{WIDTH}x{HEIGHT}', '-r', str(FPS), '-i', '-', '-c:v', 'libx264',
        '-crf', '12', '-pix_fmt', 'yuv420p', str(path),
    ], input=frames.tobytes(), check=True)


def run_eval(mp4, task_id, eval_dir, label):
    from eval_clip import evaluate

    work = eval_dir / label  # separate grid/log dirs so raw and preserved never collide
    work.mkdir(parents=True, exist_ok=True)
    diagnostics = {}
    result = evaluate(Path(mp4), task_id, work, diagnostics)
    result['variant'] = label
    (eval_dir / f'eval_{label}.json').write_text(json.dumps(result) + '\n', encoding='utf-8')
    (eval_dir / f'diagnostics_{label}.json').write_text(json.dumps(diagnostics) + '\n', encoding='utf-8')
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--task_npz', type=Path, required=True)
    parser.add_argument('--input', type=Path, required=True, help='Raw render (kept untouched).')
    parser.add_argument('--output', type=Path, required=True, help='Preserved MP4.')
    parser.add_argument('--feather', type=float, default=8.0,
                        help='Gaussian sigma for non-transition frames (default: %(default)s).')
    parser.add_argument('--transition', type=frame_range, action='append', metavar='FIRST:LAST',
                        help='Inclusive transition range; repeatable (default: 5:16 and 29:44).')
    parser.add_argument('--hull_dilate_px', type=int, default=40,
                        help='Dilation of the actor convex hull on transition frames (default: %(default)s).')
    parser.add_argument('--transition_feather', type=float, default=18.0,
                        help='Feather width in px outside the hull on transition frames (default: %(default)s).')
    parser.add_argument('--runner_masks', type=Path,
                        help='Optional (49,H,W) runner masks .npy or file.npz:key (default: task head|torso|limbs).')
    parser.add_argument('--lion_masks', type=Path,
                        help='Optional (49,H,W) lion masks .npy (default: complement of the task background, '
                             'which covers the dilated runner+animal union).')
    parser.add_argument('--shadow_masks', type=Path,
                        help='Optional (49,H,W) shadow masks .npy (default: actor union extended '
                             '--shadow_down_px downward).')
    parser.add_argument('--shadow_down_px', type=int, default=40,
                        help='Synthetic shadow band height when --shadow_masks is absent (default: %(default)s).')
    parser.add_argument('--no_task_background', action='store_true',
                        help='On transition frames restore everywhere outside the wide region, not only where '
                             'the task background mask is set (use with explicit --lion_masks/--shadow_masks).')
    parser.add_argument('--save_region', type=Path, help='Optional .npy to save the per-frame wide regions.')
    parser.add_argument('--eval_task', help='Study task ID; if set, score raw and preserved clips.')
    parser.add_argument('--eval_dir', type=Path,
                        help='Eval output dir (default: <output dir>/eval_<output stem>).')
    args = parser.parse_args()
    if args.no_task_background and not args.transition:
        parser.error('--no_task_background needs explicit --transition ranges')
    if args.feather <= 0 or args.transition_feather <= 0:
        parser.error('feather values must be positive')
    if args.hull_dilate_px < 0 or args.shadow_down_px < 0:
        parser.error('pixel sizes must be nonnegative')
    transitions = tuple(args.transition) if args.transition else DEFAULT_TRANSITIONS

    frames = read_study_clip(args.input)
    if frames is None:
        parser.error('input does not meet the study video format')
    with np.load(args.task_npz, allow_pickle=False) as task:
        source = task['source']
        background = task['background']
        parts = [task[k] for k in ('head', 'torso', 'limbs') if k in task.files]
    if source.shape != frames.shape or background.shape != frames.shape[:-1]:
        parser.error('task and video are not aligned')
    runner = load_masks(args.runner_masks, 'runner_masks', parser)
    if runner is None:
        runner = np.logical_or.reduce(parts) if parts else np.zeros_like(background)
    lion = load_masks(args.lion_masks, 'lion_masks', parser)
    if lion is None:
        lion = ~background
    shadow = load_masks(args.shadow_masks, 'shadow_masks', parser)

    regions = np.zeros_like(background)
    stats = []
    for i in range(FRAMES):
        if any(first <= i <= last for first, last in transitions):
            union = runner[i] | lion[i]
            union |= shadow[i] if shadow is not None else shift_down(union, args.shadow_down_px)
            regions[i] = wide_region(union, args.hull_dilate_px)
            keep = ~regions[i] if args.no_task_background else ~regions[i] & background[i]
            weight = outside_weight(keep, args.transition_feather)[..., None]
            stats.append(float((~regions[i]).mean()))
        elif any(first <= i <= last for first, last in ENDPOINT_LOCKS):
            frames[i] = source[i]
            continue
        else:
            weight = cv2.GaussianBlur(background[i].astype(np.float32), (0, 0), args.feather)[..., None]
        frames[i] = np.clip(frames[i] * (1 - weight) + source[i] * weight, 0, 255).astype(np.uint8)
    write_clip(frames, args.output)
    if args.save_region:
        args.save_region.parent.mkdir(parents=True, exist_ok=True)
        np.save(args.save_region, regions)

    summary = {'output': str(args.output), 'transitions': [list(t) for t in transitions],
               'mean_preserved_fraction_transition': float(np.mean(stats)) if stats else None}
    if args.eval_task:
        eval_dir = args.eval_dir or args.output.parent / f'eval_{args.output.stem}'
        eval_dir.mkdir(parents=True, exist_ok=True)
        raw = run_eval(args.input, args.eval_task, eval_dir, 'raw')
        preserved = run_eval(args.output, args.eval_task, eval_dir, 'preserved')
        summary.update(eval_raw=str(eval_dir / 'eval_raw.json'),
                       eval_preserved=str(eval_dir / 'eval_preserved.json'),
                       gates_raw=raw.get('gates'), gates_preserved=preserved.get('gates'))
    print(json.dumps(summary))


if __name__ == '__main__':
    main()
