#!/usr/bin/env python3
"""T-v2 single-body morph envelope (Wave 3.5) and a 4n+1-frame envelope bundle builder.

``build_envelope`` gives, per frame, ONE ground-aligned quadrilateral whose top-y / bottom-y /
left-x / right-x and torso lean interpolate runner box -> crouching mid-drop box -> low lion box
(monotone C1 PCHIP through the three key boxes, driven by an eased progress clock 0 -> 1 -> 0), so
the generate region never leaves a pocket above the lion's back (no room for a rider) and never
holds an upright runner beside the lion. The measured shadow mask (regions.npz ``shadow``) is
unioned in. VAE-chunk aware: masks are snapped to 8 px latent cells and unioned over each Wan
temporal chunk (frame 0, 1-4, 5-8, ...), so a latent slot never mixes generate / preserve frames
for the same cell. ``check_envelope`` asserts the invariants.

``animate_envelope`` / ``roundtrip_progress`` are the earlier (Wave 3.5 prep) linear version, kept
unchanged for existing callers.

CLI (any 4n+1 frame task, e.g. 49 or 81):
  morph_envelope.py --task task.npz --regions regions.npz --out DIR [--lion-mp4 A.mp4]
      [--timing 4,21,28,44] [--keyframes k0.png ... k5.png --key-frames 0-4,13,21,28,37,45-48]
writes DIR/bundle.npz (VACE bundle: endpoints = source, envelope = 255 / RGB 128, rest = clean
plate), DIR/regions.npz (input regions + ``corridor``), DIR/settings.json (prompts h/m/a, timing)
and DIR/envelope.jpg.
"""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np


def _boxes(subject):
    bounds = np.asarray([cv2.boundingRect(m.astype(np.uint8)) for m in subject], dtype=float)
    valid = np.flatnonzero(np.all(bounds[:, 2:] >= 2, axis=1))
    if not valid.size:
        raise ValueError("the envelope needs a visible subject")
    indices = np.arange(len(subject))
    bounds = np.stack([np.interp(indices, valid, bounds[valid, j]) for j in range(4)], axis=1)
    bounds[:, :2] += bounds[:, 2:] * [0.5, 1.0]
    return cv2.GaussianBlur(bounds[:, None, :], (1, 5), 0)[:, 0, :]


def animate_envelope(human, animal, progress, shadow=None, padding=20, facing="right"):
    """Interpolate one tilted box between silhouettes, keeping the feet on the ground."""
    if human.shape != animal.shape or len(progress) != len(human):
        raise ValueError("masks and progress must have the same frame count")
    if shadow is not None and shadow.shape != human.shape:
        raise ValueError("shadow masks must align to subjects")
    if facing not in ("left", "right"):
        raise ValueError("unknown screen direction")
    progress = np.asarray(progress, dtype=float)
    if not np.isfinite(progress).all() or np.any((progress < 0) | (progress > 1)):
        raise ValueError("progress must be finite and in [0, 1]")
    hbox, abox = _boxes(human), _boxes(animal)
    out = np.zeros(human.shape, dtype=np.uint8)
    for i, p in enumerate(progress):
        center, ground, width, height = hbox[i] * (1 - p) + abox[i] * p
        bottom = ground + padding * 0.55
        top = ground - height - padding
        # The middle pose leans in the direction of travel. Keep the feet at bottom.
        lean = (1 if facing == "right" else -1) * height * 0.28 * np.sin(np.pi * p)
        extent = width / 2 + padding
        polygon = np.rint([
            (center - extent, bottom), (center + extent, bottom),
            (center + extent + lean, top), (center - extent + lean, top),
        ]).astype(np.int32)
        cv2.fillConvexPoly(out[i], polygon, 1)
    return out.astype(bool) if shadow is None else out.astype(bool) | shadow


def roundtrip_progress(count, human_exit, animal_enter, animal_exit, human_enter):
    """A smoothstep into and out of the lion phase at explicit frame positions."""
    if not 0 <= human_exit < animal_enter <= animal_exit < human_enter < count:
        raise ValueError("invalid envelope timing")
    t = np.arange(count, dtype=float)
    enter = np.clip((t - human_exit) / (animal_enter - human_exit), 0, 1)
    leave = np.clip((human_enter - t) / (human_enter - animal_exit), 0, 1)
    p = np.minimum(enter, leave)
    return p * p * (3 - 2 * p)


BLOCK = 8


def vae_chunks(count):
    """Wan temporal chunks: [0], [1-4], [5-8], ... for a 4n+1 frame clip."""
    if count < 1 or (count - 1) % 4:
        raise ValueError(f"expected 4n+1 frames, got {count}")
    return [[0]] + [list(range(4 * c - 3, 4 * c + 1)) for c in range(1, (count - 1) // 4 + 1)]


def subject_boxes(masks, smooth=1.0, lo=0.5, hi=99.5):
    """Per-frame robust box [left, top, right, bottom] (percentiles of the mask pixels), empty
    frames interpolated, optionally Gaussian-smoothed over time (sigma in frames)."""
    masks = np.asarray(masks, bool)
    boxes = np.full((len(masks), 4), np.nan)
    for i, m in enumerate(masks):
        ys, xs = np.nonzero(m)
        if len(ys) >= 4:
            boxes[i] = (np.percentile(xs, lo), np.percentile(ys, lo), np.percentile(xs, hi), np.percentile(ys, hi))
    valid = np.flatnonzero(~np.isnan(boxes[:, 0]))
    if not valid.size:
        raise ValueError("the envelope needs a visible subject")
    t = np.arange(len(masks))
    boxes = np.stack([np.interp(t, valid, boxes[valid, j]) for j in range(4)], axis=1)
    if smooth > 0 and len(boxes) > 1:
        from scipy.ndimage import gaussian_filter1d
        boxes = gaussian_filter1d(boxes, smooth, axis=0, mode="nearest")
    return boxes


def align_lion_boxes(lion, runner):
    """A static lion box (one mask) follows the runner: centre x and ground (bottom) per frame."""
    lion = np.broadcast_to(lion, runner.shape).astype(float).copy()
    width = lion[:, 2] - lion[:, 0]
    height = lion[:, 3] - lion[:, 1]
    cx = (runner[:, 0] + runner[:, 2]) / 2
    lion[:, 0], lion[:, 2] = cx - width / 2, cx + width / 2
    lion[:, 3] = runner[:, 3]
    lion[:, 1] = lion[:, 3] - height
    return lion


def crouch_boxes(runner, lion, facing="right", drop=0.6, front=0.65, back=0.4):
    """Mid-drop crouch box: top dropped ``drop`` of the way to the lion's back, forward edge
    ``front`` / rear edge ``back`` of the way to the lion's, bottom on the lower ground line."""
    runner, lion = np.asarray(runner, float), np.asarray(lion, float)
    out = np.empty_like(runner)
    fi, bi = (2, 0) if facing == "right" else (0, 2)
    out[:, 1] = runner[:, 1] + drop * (lion[:, 1] - runner[:, 1])
    out[:, 3] = np.maximum(runner[:, 3], lion[:, 3])
    out[:, fi] = runner[:, fi] + front * (lion[:, fi] - runner[:, fi])
    out[:, bi] = runner[:, bi] + back * (lion[:, bi] - runner[:, bi])
    return out


def envelope_params(runner, lion, progress, facing="right", crouch=None, lean=0.25):
    """Per-frame [left, top, right, bottom, lean_px]: PCHIP through runner (p=0), crouch (p=0.5)
    and lion (p=1) boxes; torso lean (fraction of the height, toward ``facing``) 0 -> lean -> 0."""
    from scipy.interpolate import PchipInterpolator
    progress = np.asarray(progress, float)
    if progress.ndim != 1 or len(progress) != len(runner) or len(lion) != len(runner):
        raise ValueError("boxes and progress must have the same frame count")
    if not np.isfinite(progress).all() or np.any((progress < 0) | (progress > 1)):
        raise ValueError("progress must be finite and in [0, 1]")
    if facing not in ("left", "right"):
        raise ValueError("unknown screen direction")
    crouch = crouch_boxes(runner, lion, facing) if crouch is None else np.asarray(crouch, float)
    out = np.empty((len(progress), 5))
    sign = 1.0 if facing == "right" else -1.0
    knots = np.array([0.0, 0.5, 1.0])
    for i, p in enumerate(progress):
        keys = np.stack([runner[i], crouch[i], lion[i]])
        out[i, :4] = PchipInterpolator(knots, keys, axis=0)(p)
        height = out[i, 3] - out[i, 1]
        out[i, 4] = sign * lean * height * float(PchipInterpolator(knots, [0.0, 1.0, 0.0])(p))
    return out


def snap_blocks(mask, block=BLOCK):
    """Grow [..., H, W] masks to whole block x block cells (VAE spatial stride)."""
    *lead, h, w = mask.shape
    if h % block or w % block:
        raise ValueError("mask size must be a multiple of the block")
    cells = mask.reshape(*lead, h // block, block, w // block, block).any(axis=(-3, -1))
    return np.repeat(np.repeat(cells, block, -2), block, -1)


def chunk_union(mask, frames=None):
    """Union each Wan temporal chunk's masks over its member frames (only ``frames`` if given)."""
    out = mask.copy()
    selected = np.ones(len(mask), bool) if frames is None else np.asarray(frames, bool)
    for chunk in vae_chunks(len(mask)):
        members = [f for f in chunk if selected[f]]
        if len(members) > 1:
            out[members] = mask[members].any(axis=0)
    return out


def chunk_intersection(mask):
    """Intersect each Wan temporal chunk's masks (a region valid for every frame of the chunk)."""
    out = mask.copy()
    for chunk in vae_chunks(len(mask)):
        out[chunk] = mask[chunk].all(axis=0)
    return out


def rasterize(params, shape, padding=20):
    """One filled quadrilateral per frame (feet on the bottom edge, top sheared by lean)."""
    out = np.zeros((len(params), *shape), np.uint8)
    for i, (left, top, right, bottom, lean) in enumerate(params):
        bottom, top = bottom + 0.55 * padding, top - padding
        left, right = left - padding, right + padding
        poly = np.rint([(left, bottom), (right, bottom), (right + lean, top), (left + lean, top)]).astype(np.int32)
        cv2.fillConvexPoly(out[i], poly, 1)
    return out.astype(bool)


def build_envelope(runner, lion, progress, shadow=None, padding=20, facing="right", crouch=None, lean=0.25,
                   shadow_px=8, allowed=None, chunk_aware=True, block=BLOCK, smooth=1.0):
    """-> (envelope [N, H, W] bool, info). ``runner`` [N, H, W] masks; ``lion`` [N, H, W] masks or one
    [H, W] anchor mask (its box then follows the runner's centre and ground line); ``progress`` [N]
    in [0, 1] (0 runner, 0.5 crouch, 1 lion); ``shadow`` [N, H, W] measured shadow (unioned, dilated
    ``shadow_px``); ``allowed`` optional [N, H, W] clip region (e.g. ~R3)."""
    runner = np.asarray(runner, bool)
    if runner.ndim != 3:
        raise ValueError("runner masks must be [N, H, W]")
    lion = np.asarray(lion, bool)
    rbox = subject_boxes(runner, smooth)
    if lion.ndim == 2:
        lbox = align_lion_boxes(subject_boxes(lion[None], 0)[0], rbox)
    elif lion.shape == runner.shape:
        lbox = subject_boxes(lion, smooth)
    else:
        raise ValueError("lion mask must be [H, W] or aligned to the runner masks")
    params = envelope_params(rbox, lbox, progress, facing, crouch, lean)
    core = rasterize(params, runner.shape[1:], padding)
    extra = np.zeros_like(core)
    if shadow is not None:
        shadow = np.asarray(shadow, bool)
        if shadow.shape != runner.shape:
            raise ValueError("shadow masks must align to the runner masks")
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * shadow_px + 1,) * 2)
        extra = np.stack([cv2.dilate(s.astype(np.uint8), kernel).astype(bool) for s in shadow]) if shadow_px else shadow
    env = core | extra
    if allowed is not None:
        allowed = np.asarray(allowed, bool)
        if chunk_aware:
            allowed = chunk_intersection(allowed)
        env &= allowed
    if chunk_aware:
        env = chunk_union(snap_blocks(env, block))
        if allowed is not None:
            env &= allowed
    info = {"params": params, "runner_boxes": rbox, "lion_boxes": lbox, "core": core}
    return env, info


def check_envelope(env, progress, shadow=None, lion_boxes=None, padding=20, chunk_aware=True, allowed=None,
                   block=BLOCK):
    """Assert envelope invariants; returns a small report dict."""
    env = np.asarray(env)
    assert env.dtype == bool and env.ndim == 3, "envelope must be boolean [N, H, W]"
    progress = np.asarray(progress, float)
    assert len(progress) == len(env), "progress / envelope frame count mismatch"
    assert env.reshape(len(env), -1).any(axis=1).all(), "every frame needs a non-empty envelope"
    if allowed is not None:
        allowed = np.asarray(allowed, bool)
        if chunk_aware:
            allowed = chunk_intersection(allowed)
        assert not np.any(env & ~allowed), "envelope leaks outside the allowed region"
    if shadow is not None:
        need = np.asarray(shadow, bool) if allowed is None else np.asarray(shadow, bool) & allowed
        assert not np.any(need & ~env), "measured shadow must lie inside the envelope"
    if chunk_aware:
        for chunk in vae_chunks(len(env)):
            assert all(np.array_equal(env[chunk[0]], env[f]) for f in chunk), f"chunk {chunk} not constant"
        if allowed is None:
            assert np.array_equal(snap_blocks(env, block), env), "envelope not snapped to latent cells"
    components = []
    for frame in env:
        n, _ = cv2.connectedComponents(frame.astype(np.uint8))
        components.append(n - 1)
    pocket = []
    if lion_boxes is not None:
        for chunk in vae_chunks(len(env)):
            if all(progress[f] >= 1.0 - 1e-6 for f in chunk):
                rows = np.flatnonzero(env[chunk[0]].any(axis=1))
                lion_top = min(lion_boxes[f][1] for f in chunk)
                gap = lion_top - rows.min() if len(rows) else 0
                pocket.append(float(gap))
                assert gap <= padding + 2 * block + 1, f"pocket of {gap:.0f} px above the lion back in {chunk}"
    return {"frames": len(env), "max_components": int(max(components)), "lion_top_gap_px": pocket,
            "generate_pct": round(100 * float(env.mean()), 3)}


def one_way_progress(count, animal_exit, human_enter):
    """Animal -> human only: progress 1 up to ``animal_exit``, smoothstep to 0 at ``human_enter``."""
    if not 0 <= animal_exit < human_enter < count:
        raise ValueError("invalid one-way timing")
    t = np.arange(count, dtype=float)
    p = np.clip((human_enter - t) / (human_enter - animal_exit), 0, 1)
    return p * p * (3 - 2 * p)


def keyed_progress(count, human_exit, animal_enter, animal_exit, human_enter):
    """Same clock as ``roundtrip_progress`` (smoothstep in / out), any 4n+1 length."""
    return roundtrip_progress(count, human_exit, animal_enter, animal_exit, human_enter)


def parse_frames(spec):
    """'0-4,13,21,28,37,45-48' -> [[0..4], [13], [21], [28], [37], [45..48]]."""
    groups = []
    for item in spec.split(","):
        a, _, b = item.strip().partition("-")
        groups.append(list(range(int(a), int(b or a) + 1)))
    return groups


def default_timing(count):
    """human_exit, animal_enter, animal_exit, human_enter for the Wave 3.5 keyframe plans
    (49 f: k0 0-4, k2 21, k3 28, k5 45-48; 81 f: k0 0-4, k2/k3 37-44, k5 77-80)."""
    if count == 49:
        return 4, 21, 28, 44
    if count == 81:
        return 4, 37, 44, 76
    scale = (count - 1) / 48
    return 4, int(round(21 * scale)), int(round(28 * scale)), count - 5


def default_key_frames(count):
    if count == 49:
        return "0-4,13,21,28,37,45-48"
    if count == 81:
        return "0-4,21,37,44,61,77-80"
    raise ValueError("pass --key-frames for clips that are not 49 or 81 frames")


def _read_rgb(path, shape):
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None or image.shape != shape:
        raise ValueError(f"{path}: expected an aligned {shape[1]}x{shape[0]} image")
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def _read_mp4(path, count, shape):
    cap = cv2.VideoCapture(str(path))
    frames = []
    while len(frames) < count:
        ok, f = cap.read()
        if not ok:
            break
        if f.shape != shape:
            f = cv2.resize(f, shape[1::-1], interpolation=cv2.INTER_AREA)
        frames.append(cv2.cvtColor(f, cv2.COLOR_BGR2RGB))
    cap.release()
    if len(frames) != count:
        raise ValueError(f"{path}: expected {count} frames, got {len(frames)}")
    return np.stack(frames)


def build_bundle(task, regions, progress, keyframes=None, key_frames=None, lion=None, facing="right", padding=20,
                 lean=0.25, key_erode=7, key_threshold=28, key_top=None, one_way=False):
    """-> video, mask, envelope, report. Endpoint key groups (first / last) lock the whole source
    frame; interior key frames lock the eroded keyframe subject (|k - plate| > threshold) inside the
    envelope; everything else is clean plate with the envelope generated."""
    from build_beach_bundle import animal_fg
    from morph_study_contract import GENERATE_MASK, GRAY_UINT8, PRESERVE_MASK

    source, plate = task["source"], task["clean_plate"]
    n = len(source)
    runner = regions["r1"].astype(bool) if "r1" in regions else (task["head"] | task["torso"] | task["limbs"])
    if lion is None:
        if "animal_alpha" not in regions:
            raise ValueError("no lion mask: pass --lion-mp4 / --lion-mask or provide regions animal_alpha")
        lion = regions["animal_alpha"].astype(np.float32) > 0.5
    shadow = regions["shadow"].astype(bool) if "shadow" in regions else None
    allowed = None
    if "r2" in regions:
        allowed = regions["r2"].astype(bool) | (regions["wide"].astype(bool) if "wide" in regions else False)
        if "r3" in regions:
            allowed &= ~regions["r3"].astype(bool)
    env, info = build_envelope(runner, lion, progress, shadow, padding, facing, lean=lean, allowed=allowed)
    report = check_envelope(env, progress, shadow, info["lion_boxes"], padding, allowed=allowed)
    video = plate.copy()
    mask = np.where(env, GENERATE_MASK, PRESERVE_MASK).astype(np.uint8)
    groups = parse_frames(key_frames) if key_frames else []
    if groups:
        if groups[0][0] != 0 or groups[-1][-1] != n - 1:
            raise ValueError("first / last key groups must start at 0 and end at the last frame")
        for f in (groups[-1] if one_way else groups[0] + groups[-1]):  # one-way: k0 is the animal keyframe
            mask[f] = PRESERVE_MASK
            video[f] = source[f]
        if keyframes is not None:
            if len(keyframes) != len(groups):
                raise ValueError("one keyframe image per key group")
            locks = []
            erode = list(key_erode) if np.ndim(key_erode) else [key_erode] * (len(groups) - 2)
            if len(erode) != len(groups) - 2:
                raise ValueError("one key_erode size per interior key group")
            tops = list(key_top) if key_top is not None else [1.0] * len(erode)
            if len(tops) != len(erode):
                raise ValueError("one key_top fraction per interior key group")
            pairs = list(zip(keyframes[1:-1], groups[1:-1], erode, tops))
            if one_way:  # lock the k0 animal subject (eroded like k1) on the first group
                pairs.insert(0, (keyframes[0], groups[0], erode[0], 1.0))
            for rgb, group, size, top in pairs:
                if size <= 0:  # 0 = no lock for this key (frame stays generated)
                    continue
                for f in group:
                    fg = animal_fg(rgb[None], plate[f:f + 1], threshold=key_threshold)[0]
                    keep = cv2.erode(fg.astype(np.uint8), np.ones((size,) * 2, np.uint8)).astype(bool) & env[f]
                    if top < 1.0 and keep.any():  # lock only the upper part (e.g. no barefoot legs from k4)
                        rows = np.where(keep.any(1))[0]
                        keep[int(rows[0] + top * (rows[-1] - rows[0])) + 1:] = False
                    if keep.sum() < 128:
                        raise ValueError(f"empty keyframe lock at frame {f}")
                    video[f, keep] = rgb[keep]
                    mask[f, keep] = PRESERVE_MASK
                    locks.append({"frame": f, "locked_px": int(keep.sum())})
            report["key_locks"] = locks
    video[mask == GENERATE_MASK] = GRAY_UINT8
    assert set(np.unique(mask).tolist()) <= {PRESERVE_MASK, GENERATE_MASK}, "mask must be 0 / 255"
    assert np.all(video[mask == GENERATE_MASK] == GRAY_UINT8), "RGB under 255 must be 128"
    assert not np.any((mask == GENERATE_MASK) & ~env), "generate region must lie inside the envelope"
    return video, mask, env, {**report, "boxes": info}


def main(argv=None):
    from build_beach_bundle import PROMPTS, animal_fg
    from morph_study_bundle import write_bundle, write_npz

    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--task", type=Path, required=True, help="task.npz: source, clean_plate (+ head/torso/limbs).")
    p.add_argument("--regions", type=Path, required=True, help="regions.npz: r1, r2, wide, shadow (+ animal_alpha).")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--lion-mp4", type=Path, help="Lion anchor render (aligned, same frame count) -> per-frame silhouette.")
    p.add_argument("--lion-mask", help="Static lion anchor mask: PNG, or file.npz:key ([H, W] or [N, H, W]).")
    p.add_argument("--lion-keyframe", help="F:path.png - static lion silhouette = |keyframe - clean_plate[F]| "
                   "(e.g. 21:k2.png); its box follows the runner's centre and ground line.")
    p.add_argument("--timing", help="human_exit,animal_enter,animal_exit,human_enter (defaults per 49/81 f); "
                   "with --one-way: animal_exit,human_enter.")
    p.add_argument("--one-way", action="store_true", help="Animal -> human only (football): the first key group "
                   "locks the k0 animal keyframe subject instead of the source; only the last group is source.")
    p.add_argument("--key-frames", help="Key groups k0..k5, e.g. 0-4,13,21,28,37,45-48 (defaults per 49/81 f).")
    p.add_argument("--keyframes", type=Path, nargs=6, help="k0..k5 PNGs; k1..k4 subjects are locked (eroded).")
    p.add_argument("--facing", choices=("left", "right"), default="right")
    p.add_argument("--padding", type=int, default=20)
    p.add_argument("--lean", type=float, default=0.25, help="Crouch torso lean (fraction of envelope height).")
    p.add_argument("--prompt", help="Bundle prompt (default: build_beach_bundle roundtrip_single).")
    p.add_argument("--key-erode", default="7", help="Square erosion (px) of the k1..k4 locks: one size, or one per "
                   "interior key, e.g. 27,7,7,27 (= k1/k4 eroded ~10 px further inward); 0 = no lock for that key.")
    p.add_argument("--k1-erode-px", type=int, help="Override the k1 lock erosion only (px), e.g. 12; the other "
                   "interior keys keep --key-erode.")
    p.add_argument("--key-top", help="Per interior key: lock only the top fraction of the subject's rows, "
                   "e.g. 1,1,1,0.55 (k4 legs stay generated).")
    args = p.parse_args(argv)
    with np.load(args.task, allow_pickle=False) as t:
        task = {k: t[k] for k in t.files if k in ("source", "clean_plate", "head", "torso", "limbs")}
    with np.load(args.regions, allow_pickle=False) as r:
        regions = {k: r[k] for k in r.files}
    n = len(task["source"])
    if args.one_way:
        timing = [int(v) for v in args.timing.split(",")]
        progress = one_way_progress(n, *timing)
    else:
        timing = [int(v) for v in args.timing.split(",")] if args.timing else list(default_timing(n))
        progress = keyed_progress(n, *timing)
    lion = None
    if args.lion_mp4:
        lion = animal_fg(_read_mp4(args.lion_mp4, n, task["source"].shape[1:]), task["clean_plate"])
    elif args.lion_keyframe:
        frame, _, path = args.lion_keyframe.partition(":")
        rgb = _read_rgb(path, task["source"].shape[1:])
        lion = animal_fg(rgb[None], task["clean_plate"][int(frame):int(frame) + 1], threshold=28)[0]
        if lion.sum() < 256:
            raise ValueError("no lion silhouette in --lion-keyframe")
    elif args.lion_mask:
        file, _, key = args.lion_mask.rpartition(":") if args.lion_mask.count(":") else (args.lion_mask, "", "")
        if str(file).endswith(".npz"):
            with np.load(file, allow_pickle=False) as z:
                lion = z[key].astype(np.float32) > 0.5
        else:
            lion = cv2.imread(args.lion_mask, cv2.IMREAD_GRAYSCALE) > 127
    keys = [_read_rgb(k, task["source"].shape[1:]) for k in args.keyframes] if args.keyframes else None
    key_frames = args.key_frames or default_key_frames(n)
    erode = [int(v) for v in args.key_erode.split(",")]
    if args.k1_erode_px is not None:
        erode = (erode * 4)[:4] if len(erode) == 1 else erode
        erode[0] = args.k1_erode_px
    video, mask, env, report = build_bundle(task, regions, progress, keys, key_frames, lion, args.facing,
                                            args.padding, args.lean, erode if len(erode) > 1 else erode[0],
                                            key_top=[float(v) for v in args.key_top.split(",")] if args.key_top else None,
                                            one_way=args.one_way)
    boxes = report.pop("boxes")
    args.out.mkdir(parents=True, exist_ok=True)
    direction = (lambda s: s.replace("to the right", f"to the {args.facing}"))
    prompts = {"h": direction(PROMPTS["single_runner"]), "a": direction(PROMPTS["single_lion"]),
               "m": ("single creature mid-stride crouching low onto all fours on a backlit beach, human runner's "
                     "shoulders broadening into golden lion mane and muscular forelimbs touching the sand, seamless "
                     "organic transition, bright golden rim light, natural motion blur")}
    write_bundle(args.out / "bundle.npz", video, mask, "wave3_5-envelope", args.prompt or direction(PROMPTS["roundtrip_single"]))
    write_npz(args.out / "regions.npz", **{**regions, "corridor": env})
    settings = {"frames": n, "timing": timing, "key_frames": key_frames, "key_erode": args.key_erode, "k1_erode_px": args.k1_erode_px, "key_top": args.key_top, "one_way": args.one_way, "facing": args.facing,
                "padding": args.padding, "lean": args.lean, "keyframes": [str(k) for k in args.keyframes or []],
                "progress": np.round(progress, 4).tolist(), "prompts": prompts, "invariants": report,
                "envelope_params": np.round(boxes["params"], 1).tolist(),
                "generate_pct": round(100 * float((mask == 255).mean()), 3)}
    (args.out / "settings.json").write_text(json.dumps(settings, indent=1) + "\n")
    tiles = []
    for f in np.linspace(0, n - 1, 12).round().astype(int):
        im = task["source"][f].copy()
        for m, color in ((env[f], (60, 255, 120)), (mask[f] == 0, None)):
            if color is None:
                continue
            contours, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(im, contours, -1, color, 2)
        if "shadow" in regions:
            im[regions["shadow"][f].astype(bool)] = (255, 0, 255)
        im = cv2.cvtColor(cv2.resize(im, (208, 120), interpolation=cv2.INTER_AREA), cv2.COLOR_RGB2BGR)
        cv2.putText(im, f"{f} p={progress[f]:.2f}", (4, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
        tiles.append(im)
    cv2.imwrite(str(args.out / "envelope.jpg"), np.vstack([np.hstack(tiles[:6]), np.hstack(tiles[6:])]))
    print(json.dumps({"out": str(args.out), "frames": n, "generate_pct": settings["generate_pct"],
                      "invariants": {k: v for k, v in report.items() if k != "key_locks"}}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
