#!/usr/bin/env python3
"""Composite a Kruger lion gait cutout onto the runner road clip.

Adapted from /mnt/archive/morph-study-180-project/replacement/dev/gait-round/build_gait.py.
With default flags the output task.npz matches the original. Optional extras:
  --speed-mult      sample the lion's gait stride faster/slower (e.g. 1.5)
  --color-match lab match the cutout's Lab mean/std to the road around it
  --motion-blur-px  horizontal box motion blur on the cutout before compositing
All writes go to --out_task / --out_dir; the archive inputs are only read.
"""
import argparse
import json
from pathlib import Path
import sys

import cv2
import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from morph_study_bundle import write_npz  # noqa: E402

ARCHIVE_DIR = Path('/mnt/archive/morph-study-180-project/replacement/dev/gait-round')


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--reference', type=Path, default=ARCHIVE_DIR / 'left_reference.mp4',
                   help='Lion gait reference clip (default: %(default)s).')
    p.add_argument('--lion_masks', type=Path, default=ARCHIVE_DIR / 'lion_masks.npy',
                   help='Cached SAM 2 lion masks (read if present; otherwise segmented and saved to '
                        '<out_dir>/lion_masks.npy). Default: %(default)s.')
    p.add_argument('--task_in', type=Path, default=REPO / 'data/study/replacement-dev-clean/task.npz',
                   help='Runner road task to composite onto (default: %(default)s).')
    p.add_argument('--out_task', type=Path, default=REPO / 'data/study/replacement-dev-gait/task.npz',
                   help='Output task.npz (default: %(default)s).')
    p.add_argument('--out_dir', type=Path, default=None,
                   help='Directory for gait_anchors.jpg, gait_provenance.json and newly segmented masks '
                        '(default: parent of --out_task).')
    p.add_argument('--speed-mult', type=float, default=1.0,
                   help='Gait stride sampling rate multiplier; 1.5 cycles the lion legs 1.5x faster to '
                        'match runner dx/dt. Reference frames stay clamped to 3..19 (default: %(default)s).')
    p.add_argument('--color-match', choices=('none', 'lab'), default='none',
                   help='Match cutout Lab mean/std to the road background (default: %(default)s).')
    p.add_argument('--color-match-strength', type=float, default=1.0,
                   help='Blend 0..1 between original and Lab-matched cutout colors (default: %(default)s).')
    p.add_argument('--color-match-ring-px', type=int, default=40,
                   help='Width of the background ring around the cutout used for target stats '
                        '(default: %(default)s).')
    p.add_argument('--color-match-channels', default='Lab',
                   help='Which Lab channels to match, e.g. "L" for luminance only (default: %(default)s).')
    p.add_argument('--motion-blur-px', type=int, choices=(0, 1, 2), default=0,
                   help='Horizontal motion blur radius in px applied to the cutout (default: %(default)s).')
    args = p.parse_args()
    if args.speed_mult <= 0:
        p.error('--speed-mult must be positive')
    if not 0 <= args.color_match_strength <= 1:
        p.error('--color-match-strength must be within 0..1')
    if not args.color_match_channels or set(args.color_match_channels) - set('Lab'):
        p.error('--color-match-channels must be a subset of "Lab"')
    if args.out_dir is None:
        args.out_dir = args.out_task.parent
    return args


def reference_index(index, speed_mult):
    # speed_mult == 1 reproduces the original int(np.clip(index-24+11, 3, 19)).
    return int(np.clip(np.rint(11 + (index - 24) * speed_mult), 3, 19))


def lab_stats(lab, weight):
    w = weight.reshape(-1).astype(np.float64)
    flat = lab.reshape(-1, 3).astype(np.float64)
    total = w.sum()
    if total < 1:
        raise ValueError('empty region for Lab statistics')
    mean = (flat * w[:, None]).sum(0) / total
    std = np.sqrt((((flat - mean) ** 2) * w[:, None]).sum(0) / total) + 1e-6
    return mean, std


def main():
    args = parse_args()
    from morph.stage1 import read_video

    frames, _ = read_video(str(args.reference))
    if args.lion_masks.exists():
        masks = np.load(args.lion_masks)
    else:
        from morph.stage1 import Prompt, SAM2VideoSegmenter
        segmenter = SAM2VideoSegmenter()
        prompts = [Prompt(frame=0, box=[134, 5, 473, 328]),
                   Prompt(frame=22, points=[[240, 99], [352, 120], [457, 264]], labels=[1, 1, 0])]
        masks = segmenter.segment(frames, prompts, postprocess=False)['runner']
        args.out_dir.mkdir(parents=True, exist_ok=True)
        np.save(args.out_dir / 'lion_masks.npy', masks)

    with np.load(args.task_in, allow_pickle=False) as task:
        arrays = {key: task[key] for key in task.files}
    # One fixed isotropic scale preserves step excursions and body proportions.
    selected = slice(3, 20)
    boxes = np.array([cv2.boundingRect(mask.astype(np.uint8)) for mask in masks])
    for x, y, w, h in boxes[selected]:
        if h < 200 or w < 180:
            raise ValueError('Lion tracking failed')
    scale = 185 / np.median(boxes[selected, 3])
    # Estimate the center of the ribcage and ground from the smooth silhouette box.
    centers = boxes[:, 0] + .53 * boxes[:, 2]
    ground = boxes[:, 1] + boxes[:, 3]
    centers = cv2.GaussianBlur(centers.astype(float)[None, :], (0, 0), 2).ravel()
    ground = cv2.GaussianBlur(ground.astype(float)[None, :], (0, 0), 2).ravel()

    count = len(arrays['anchor'])
    height, width = arrays['anchor'].shape[1:3]
    # Pass 1: warp the cutout (premultiplied rgb + alpha) for every output frame.
    warped = []
    for index in range(count):
        ref = reference_index(index, args.speed_mult)
        src_alpha = cv2.GaussianBlur(masks[ref].astype(np.float32), (0, 0), .85)
        rgb = frames[ref].astype(np.float32) * src_alpha[..., None]
        center = 431 - (index - 24) * 1.75
        transform = np.array([[scale, 0, center - scale * centers[ref]], [0, scale, 381 - scale * ground[ref]]])
        rgb = cv2.warpAffine(rgb, transform, (width, height))
        alpha = cv2.warpAffine(src_alpha, transform, (width, height))
        warped.append((rgb, alpha, center))

    color_info = None
    if args.color_match == 'lab':
        # Global (clip-wide) stats keep the correction temporally stable.
        ring_kernel = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE, (2 * args.color_match_ring_px + 1,) * 2)
        src_lab, src_w, dst_lab, dst_w = [], [], [], []
        for index, (rgb, alpha, _) in enumerate(warped):
            solid = alpha > .5
            if not solid.any():
                continue
            unprem = rgb[solid] / alpha[solid][:, None]
            src_lab.append(cv2.cvtColor((unprem / 255)[None].astype(np.float32), cv2.COLOR_RGB2LAB)[0])
            src_w.append(alpha[solid])
            near = cv2.dilate((alpha > .03).astype(np.uint8), ring_kernel).astype(bool) & (alpha <= .03)
            plate = arrays['clean_plate'][index].astype(np.float32) / 255
            dst_lab.append(cv2.cvtColor(plate[near][None], cv2.COLOR_RGB2LAB)[0])
            dst_w.append(np.ones(near.sum(), np.float32))
        mu_s, sd_s = lab_stats(np.concatenate(src_lab), np.concatenate(src_w))
        mu_t, sd_t = lab_stats(np.concatenate(dst_lab), np.concatenate(dst_w))
        use = np.array([c in args.color_match_channels for c in 'Lab'])
        gain = np.where(use, sd_t / sd_s, 1.0).astype(np.float32)
        offset = np.where(use, mu_t - mu_s * sd_t / sd_s, 0.0).astype(np.float32)
        color_info = {'src_mean': mu_s.tolist(), 'src_std': sd_s.tolist(),
                      'dst_mean': mu_t.tolist(), 'dst_std': sd_t.tolist(),
                      'channels': args.color_match_channels, 'strength': args.color_match_strength}
        for index, (rgb, alpha, center) in enumerate(warped):
            visible = alpha > 1e-3
            if not visible.any():
                continue
            unprem = rgb[visible] / alpha[visible][:, None] / 255
            lab = cv2.cvtColor(unprem[None].astype(np.float32), cv2.COLOR_RGB2LAB)[0]
            matched = cv2.cvtColor((lab * gain + offset)[None].astype(np.float32), cv2.COLOR_LAB2RGB)[0]
            mixed = unprem + args.color_match_strength * (np.clip(matched, 0, 1) - unprem)
            rgb[visible] = mixed * 255 * alpha[visible][:, None]

    if args.motion_blur_px:
        size = 2 * args.motion_blur_px + 1
        kernel = np.full((1, size), 1.0 / size, np.float32)
        warped = [(cv2.filter2D(rgb, -1, kernel), cv2.filter2D(alpha, -1, kernel), center)
                  for rgb, alpha, center in warped]

    # Pass 2: composite onto the road plate (unchanged from the original).
    anchors = arrays['anchor'].copy()
    supports = arrays['background'].copy()
    for index, (rgb, alpha, center) in enumerate(warped):
        plate = arrays['clean_plate'][index].astype(np.float32)
        # Soft local contact shadow, strongest at ground level.
        shadow = np.zeros_like(alpha)
        cv2.ellipse(shadow, (round(center + 10), 382), (58, 3), 0, 0, 360, .29, -1, cv2.LINE_AA)
        shadow = cv2.GaussianBlur(shadow, (0, 0), 2.0)
        rgb = rgb + plate * ((1 - alpha) * (1 - shadow))[..., None]
        anchors[index] = np.rint(rgb).clip(0, 255).astype(np.uint8)
        if 7 <= index <= 41:
            envelope = cv2.dilate((alpha > .03).astype(np.uint8),
                                  cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (45, 45)))
            supports[index] &= ~envelope.astype(bool)

    arrays['anchor'] = anchors
    arrays['background'] = supports
    write_npz(args.out_task, **arrays)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    preview = np.concatenate([cv2.resize(anchors[i, 170:411, 245:620], (250, 161)) for i in (18, 21, 24, 27, 30)],
                             axis=1)
    cv2.imwrite(str(args.out_dir / 'gait_anchors.jpg'), cv2.cvtColor(preview, cv2.COLOR_RGB2BGR))
    provenance = {
        'source': 'https://commons.wikimedia.org/wiki/File:Lion_(Panthera_leo)_walking_on_the_road.webm',
        'source_interval_s': [49, 52],
        'changes': 'excerpt, SAM 2 foreground, stabilized scale and placement, local contact shadow, road composite',
    }
    options = {'speed_mult': args.speed_mult, 'color_match': args.color_match,
               'motion_blur_px': args.motion_blur_px}
    if options != {'speed_mult': 1.0, 'color_match': 'none', 'motion_blur_px': 0}:
        provenance['options'] = options
        if color_info:
            provenance['color_match_stats'] = color_info
    (args.out_dir / 'gait_provenance.json').write_text(json.dumps(provenance, indent=2) + '\n')
    print(json.dumps({'task': str(args.out_task), 'out_dir': str(args.out_dir), **options}))


if __name__ == '__main__':
    main()
