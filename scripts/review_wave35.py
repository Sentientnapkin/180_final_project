#!/usr/bin/env python3
"""Prepare Wave 3.5 R3 composites, dense review sheets, videos and metrics.

The numerical checks are only part of the True Morph Gate. Single-body,
anatomical evolution and smoothness are manual judgments.
"""
import argparse
import json
import re
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np

from beach_wave_metrics import H, W, read_clip


def windows_for(n, text):
    text = text or {49: '8:22,28:42', 81: '10:36,45:71'}.get(n)
    if not text:
        raise ValueError('provide --transition-windows for this frame count')
    try:
        windows = [tuple(map(int, piece.split(':'))) for piece in text.split(',')]
        if len(windows) != 2 or any(len(w) != 2 or not 0 <= w[0] < w[1] < n for w in windows):
            raise ValueError()
    except ValueError:
        raise ValueError('expected two valid inclusive windows a:b,c:d') from None
    return windows


def write_mp4(path, frames, fps):
    path.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(['ffmpeg', '-loglevel', 'error', '-y', '-f', 'rawvideo', '-pix_fmt', 'rgb24',
                    '-s', f'{W}x{H}', '-r', str(fps), '-i', '-', '-an', '-c:v', 'libx264',
                    '-crf', '12', '-pix_fmt', 'yuv420p', str(path)],
                   input=np.ascontiguousarray(frames).tobytes(), check=True)


def strip(frames, r2, first, last, path):
    tile_w, tile_h, label_h, cols = 208, 120, 22, 5
    ids = list(range(first, last + 1))
    sheet = np.full((((len(ids) + cols - 1) // cols) * (tile_h + label_h), cols * tile_w, 3), 245, np.uint8)
    # One common bounding box avoids visual movement introduced by per-frame crop tracking.
    y, x = np.where(np.any(r2[first:last + 1], axis=0))
    if not len(x):
        raise ValueError('empty R2 within transition window')
    pad = 40
    x0, x1 = max(0, int(x.min()) - pad), min(W, int(x.max()) + 1 + pad)
    y0, y1 = max(0, int(y.min()) - pad), min(H, int(y.max()) + 1 + pad)
    for idx, frame in enumerate(ids):
        crop = frames[frame, y0:y1, x0:x1]
        scale = min(tile_w / crop.shape[1], tile_h / crop.shape[0])
        tile = cv2.resize(crop, (max(1, int(crop.shape[1] * scale)), max(1, int(crop.shape[0] * scale))))
        row, col = divmod(idx, cols)
        yy, xx = row * (tile_h + label_h), col * tile_w
        sheet[yy:yy + tile_h, xx:xx + tile_w] = 24
        sheet[yy:yy + tile.shape[0], xx:xx + tile.shape[1]] = tile
        cv2.putText(sheet, f'f{frame}', (xx + 5, yy + tile_h + 16), cv2.FONT_HERSHEY_SIMPLEX, .48, (20, 20, 20), 1, cv2.LINE_AA)
    if not cv2.imwrite(str(path), cv2.cvtColor(sheet, cv2.COLOR_RGB2BGR)):
        raise OSError(f'cannot write {path}')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--task', type=Path, required=True)
    p.add_argument('--regions', type=Path, required=True)
    p.add_argument('--out_dir', type=Path, required=True)
    p.add_argument('--animal', default='lion')
    p.add_argument('--abest', type=Path)
    p.add_argument('--transition-windows', help='inclusive ranges a:b,c:d; required except 49/81 frames')
    p.add_argument('clips', nargs='+', help='label=raw.mp4; optional :animal:start,end for endpoint targets')
    args = p.parse_args()
    with np.load(args.task, allow_pickle=False) as task:
        source = task['source']
    with np.load(args.regions, allow_pickle=False) as region:
        r2, wide = region['r2'], region['wide']
    n = len(source)
    if source.shape != (n, H, W, 3) or r2.shape != (n, H, W) or wide.shape != r2.shape:
        p.error('source, R2 and wide must have matching frame count and 832x480 size')
    if r2.dtype != bool or wide.dtype != bool:
        p.error('R2 and wide must be boolean')
    try:
        windows = windows_for(n, args.transition_windows)
    except ValueError as exc:
        p.error(str(exc))
    args.out_dir.mkdir(parents=True, exist_ok=True)
    specs, labels, overview = [], set(), []
    for spec in args.clips:
        label, sep, rest = spec.partition('=')
        if not sep or not re.fullmatch(r'[A-Za-z0-9_.-]+', label) or label in labels:
            p.error('clip labels must be unique and use letters, digits, dot, underscore or dash')
        labels.add(label)
        path, _, opts = rest.partition(':')
        animal, _, ends = opts.partition(':')
        animal, ends = animal or args.animal, ends or 'src,src'
        frames, native = read_clip(path)
        if len(frames) != n:
            p.error(f'{label}: {len(frames)} frames but task has {n}; no truncation or temporal resampling performed')
        run = args.out_dir / label
        run.mkdir(exist_ok=True)
        r3 = ~(r2 | wide)
        preserved = frames.copy()
        preserved[r3] = source[r3]
        preserved_path = run / 'preserved.mp4'
        write_mp4(preserved_path, preserved, 16)
        write_mp4(run / 'out_halfspeed.mp4', frames, 8)
        write_mp4(run / 'preserved_halfspeed.mp4', preserved, 8)
        for kind, images in [('raw', frames), ('preserved', preserved)]:
            for i, (first, last) in enumerate(windows, 1):
                strip(images, r2, first, last, run / f'{kind}_transition{i}_f{first}-{last}.jpg')
        overview.append((label, preserved[n // 2]))
        specs += [f'{label}={path}:{animal}:{ends}', f'P:{label}={preserved_path}:{animal}:{ends}']
    tile_w, tile_h = 320, 185
    sheet = np.full((len(overview) * tile_h, tile_w, 3), 245, np.uint8)
    for i, (label, frame) in enumerate(overview):
        sheet[i * tile_h:i * tile_h + 160] = cv2.resize(frame, (tile_w, 160))
        cv2.putText(sheet, label, (5, i * tile_h + 178), cv2.FONT_HERSHEY_SIMPLEX, .5, (20, 20, 20), 1, cv2.LINE_AA)
    cv2.imwrite(str(args.out_dir / 'comparison_wave3_5.jpg'), cv2.cvtColor(sheet, cv2.COLOR_RGB2BGR))
    window_arg = ','.join(f'{a}:{b}' for a, b in windows)
    cmd = [sys.executable, str(Path(__file__).with_name('beach_wave_metrics.py')), '--task', str(args.task),
           '--regions', str(args.regions), '--out', str(args.out_dir / 'metrics.json'), '--plot',
           str(args.out_dir / 'clip_curves.png'), '--transition-windows', window_arg]
    if args.abest:
        cmd += ['--abest', str(args.abest)]
    subprocess.run(cmd + specs, check=True)
    data = json.loads((args.out_dir / 'metrics.json').read_text())
    gates = {}
    for label in labels:
        raw, preserved = data['clips'][label], data['clips']['P:' + label]
        if 'error' in raw or 'error' in preserved:
            gates[label] = {'error': 'metrics unavailable', 'overall': 'not assessed'}
            continue
        gates[label] = {
            'peak_transition_lpips_lt_0_20': preserved['peak_transition_lpips_jump'] < .20,
            'peak_transition_lpips_lt_0_16_strong_target': preserved['peak_transition_lpips_jump'] < .16,
            'preserved_r3_mse_lt_0_004': preserved['r3_background_mse'] < .004,
            'preserved_endpoint_dino_gt_0_90': preserved['endpoint_dino_cos_min'] > .90,
            'raw_estimated_spill_lt_1_pct': raw['fg_spill_outside_r2hull_pct_max'] < 1,
            'curve_smooth_monotonic': 'manual review required',
            'single_body_and_eight_progressive_frames': 'manual review required',
            'overall': 'not assessed; visual review required',
            'spill_note': 'heuristic based on image changes; inspect for missed subject spill',
        }
    (args.out_dir / 'numerical_gate_checks.json').write_text(json.dumps(gates, indent=2) + '\n')
    print(json.dumps({'metrics': str(args.out_dir / 'metrics.json'), 'checks': str(args.out_dir / 'numerical_gate_checks.json')}))


if __name__ == '__main__':
    main()
