#!/usr/bin/env python3
"""Beach-ceiling Step 1 audit + Wave 1A VACE bundles for the replacement-beach-panther clip.

Two subcommands:

* ``audit``: measure runner facing / centroid dx/dt / frame-edge contact, estimate the real
  ground-shadow direction from source-vs-plate darkening below the feet, report clean-plate
  unobserved %, build the 3-region spatial mask (R1 subject, R2 interaction zone, R3 immutable
  background), place an animal footprint aligned to the runner's centroid track, write
  ``regions.npz``, white-padded reference images and an overlay contact sheet.
* ``bundle``: write a VACE bundle (existing ``morph_study_bundle`` format) for one variant:
  ``recon`` (source, mask 0 everywhere), ``corridor`` (clean plate, R2 corridor = 255 / RGB 128),
  ``wide`` (corridor + expanded vertical ground-contact band), ``sparse`` (corridor, with the
  eroded animal composite locked on a few single frames), ``transition`` (Wave 1B: corridor
  plus lock windows taken from the source runner, an A_best render, or a hybrid anchor; see
  --locks). Mask invariants are asserted (0 = preserve, 255 = generate, RGB under 255 == 128)
  and multi-frame lock windows must snap to the Wan2.1 13-slot latent grid.
* ``hybrid``: build a posed/warped mid-transition hybrid anchor (runner legs + forward-pitched
  torso + A_best lion head/mane/forelimbs) for one frame; writes an RGB+alpha .npz and a preview.

All arrays are RGB uint8. Reference PNGs are RGBA read through PIL (no BGR swap).
"""

import argparse
import json
from pathlib import Path
import sys

import cv2
import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
from morph_study_bundle import validate_conditioning, write_bundle  # noqa: E402
from morph_study_contract import FRAMES, GENERATE_MASK, GRAY_UINT8, HEIGHT, PRESERVE_MASK, WIDTH  # noqa: E402

MIRROR = Path("/data/backups/rganapa/Sebastian/morph_runs/inputs_mirror")
TASK = MIRROR / "repo/data/study/replacement-beach-panther/task.npz"
HOLDOUT = MIRROR / "archive/replacement/holdout-assets"
REFERENCES = {
    "lion": MIRROR / "archive/replacement/dev/assets/lion_reference.png",
    "panther": HOLDOUT / "panther_reference.png",
}
RIGS = {
    "lion": MIRROR / "archive/replacement/dev/assets/lion_rig.json",
    "panther": HOLDOUT / "panther_rig.json",
}
PLATE_HOLES = HOLDOUT / "source6_stage1/plate_holes"  # beach-panther = runner2_6.mp4 (s 6-9)
SOURCE_FRAMES = 75
SUBJECT_DILATE = 40
ANIMAL_HEIGHT_RATIO = 0.62  # animal cutout bbox height / median runner height
NEGATIVE = ("extra limbs, double legs, hybrid human legs, sudden jump cut, pasted cutout, "
            "glowing red artifact, floating paws, blur")
PROMPTS = {
    "runner": ("A man in a dark blue hoodie and black shorts running to the right along a wet sandy "
               "beach at sunrise, side view, steady tracking camera, natural stride, feet striking the "
               "wet sand with soft reflections, overcast sky and gentle ocean waves behind him."),
    "lion": ("A photorealistic adult male lion with a tan coat and dark mane running to the right along "
             "a wet sandy beach at sunrise, side view, steady tracking camera, natural four-legged "
             "gallop, paws striking the wet sand and kicking up small sprays, soft contact shadows and "
             "reflections on the sand, overcast sky and gentle ocean waves behind it."),
    "panther": ("A photorealistic black panther running to the right along a wet sandy beach at "
                "sunrise, side view, steady tracking camera, natural four-legged gallop, sleek black "
                "coat, paws striking the wet sand and kicking up small sprays, soft contact shadows and "
                "reflections on the sand, overcast sky and gentle ocean waves behind it."),
}
_LION = ("a photorealistic adult male lion with a tan coat and dark mane")
_MAN = "a man in a dark blue hoodie and black shorts"
_SCENE = ("side view, steady tracking camera, wet sandy beach at sunrise, feet and paws striking the "
          "wet sand with soft contact shadows and reflections, overcast sky and gentle ocean waves behind.")
PROMPTS.update({
    "forward": (f"{_MAN.capitalize()} runs to the right along a wet sandy beach; mid-stride he leans forward, "
                f"drops onto all fours and keeps running as {_LION} in a natural four-legged gallop, one "
                f"continuous shot, {_SCENE}"),
    "reverse": (f"{_LION.capitalize()} runs to the right along a wet sandy beach; mid-stride it rises onto its "
                f"hind legs and keeps running upright as {_MAN} with a natural running stride, one continuous "
                f"shot, {_SCENE}"),
    "roundtrip": (f"{_MAN.capitalize()} runs to the right along a wet sandy beach; he leans forward and runs "
                  f"on all fours as {_LION} in a natural gallop, then rises again and finishes the run "
                  f"upright as the man, one continuous shot, {_SCENE}"),
})
# Wave 2A anti-duplicate prompt: one subject at all times, backlit coastal light, sand contact.
PROMPTS["forward_single"] = (
    "One single figure only: a man in a dark blue hoodie and black shorts runs to the right along a wet "
    "sandy beach; in one continuous motion he leans forward, drops onto all fours and the same single "
    f"body keeps running as {_LION} in a natural four-legged gallop. Only one subject is ever in frame. "
    "Side view, steady tracking camera, sunlit backlit coastal rim lighting, feet and paws pressing into "
    "the wet sand with soft contact shadows and reflections, gentle ocean waves behind.")
# Wave 3 round-trip anti-duplicate prompt (no morph vocabulary).
PROMPTS["roundtrip_single"] = (
    "One single figure only: a man in a dark blue hoodie and black shorts runs to the right along a wet "
    "sandy beach; in one continuous motion he leans forward, drops onto all fours and the same single body "
    f"runs on as {_LION} in a natural four-legged gallop, then rises back onto two legs and finishes the run "
    "upright as the same man. Only one subject is ever in frame. Side view, steady tracking camera, sunlit "
    "backlit coastal rim lighting, feet and paws pressing into the wet sand with soft contact shadows and "
    "reflections, gentle ocean waves behind.")
# Wave 3 J text conditions (one subject each) and M two-beat lunge choreography.
PROMPTS["single_runner"] = (
    "One single figure only: a man in a dark blue hoodie and black shorts runs to the right along a wet sandy "
    "beach with a natural running stride. Side view, steady tracking camera, sunlit backlit coastal rim "
    "lighting, feet pressing into the wet sand with soft contact shadows and reflections, gentle ocean waves behind.")
PROMPTS["single_lion"] = (
    f"One single animal only: {_LION} runs to the right along a wet sandy beach in a natural four-legged gallop. "
    "Side view, steady tracking camera, sunlit backlit coastal rim lighting, paws pressing into the wet sand "
    "with soft contact shadows and reflections, gentle ocean waves behind.")
PROMPTS["roundtrip_lunge"] = (
    "One single figure only, two beats. Beat one: a man in a dark blue hoodie and black shorts runs to the right "
    "along a wet sandy beach, lunges low and forward, hands reaching for the sand, and the same single body "
    f"lands in a four-legged gallop as {_LION}. Beat two: the lion pushes up off its forepaws, rises onto two "
    "legs and the same body finishes the run upright as the man. Only one subject is ever in frame. Side view, "
    "steady tracking camera, sunlit backlit coastal rim lighting, feet and paws pressing into the wet sand with "
    "soft contact shadows and reflections, gentle ocean waves behind.")
# Wan2.1 latent slots: 0 = frame 0, then 4-frame chunks 1-4 ... 45-48.
LATENT_STARTS = {0} | set(range(1, FRAMES, 4))
LATENT_ENDS = {0} | set(range(4, FRAMES, 4))


def kernel(radius):
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1, 2 * radius + 1))


def dilate(mask, radius):
    return cv2.dilate(mask.astype(np.uint8), kernel(radius)).astype(bool) if radius > 0 else mask.copy()


def erode(mask, radius):
    return cv2.erode(mask.astype(np.uint8), kernel(radius)).astype(bool) if radius > 0 else mask.copy()


def hull(mask):
    out = np.zeros(mask.shape, np.uint8)
    pts = cv2.findNonZero(mask.astype(np.uint8))
    if pts is not None:
        cv2.fillConvexPoly(out, cv2.convexHull(pts), 1)
    return out.astype(bool)


def snap_blocks(mask, block=8):
    """Grow a [H, W] mask to whole block x block cells (VAE spatial stride)."""
    h, w = mask.shape
    cells = mask.reshape(h // block, block, w // block, block).any(axis=(1, 3))
    return np.repeat(np.repeat(cells, block, 0), block, 1)


def load_task():
    with np.load(TASK, allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


def load_cutout(animal):
    rgba = np.array(Image.open(REFERENCES[animal]).convert("RGBA"))
    ys, xs = np.where(rgba[..., 3] > 4)
    return rgba[ys.min():ys.max() + 1, xs.min():xs.max() + 1]


def white_reference(animal, flip, out_path):
    """RGBA cutout -> RGB on white, padded (not stretched) to the 832x480 aspect."""
    rgba = load_cutout(animal).astype(np.float32) / 255
    if flip:
        rgba = rgba[:, ::-1]
    rgb = rgba[..., :3] * rgba[..., 3:] + (1 - rgba[..., 3:])
    h, w = rgb.shape[:2]
    scale = min(0.9 * WIDTH / w, 0.9 * HEIGHT / h)
    nw, nh = int(w * scale), int(h * scale)
    canvas = np.ones((HEIGHT, WIDTH, 3), np.float32)
    x0, y0 = (WIDTH - nw) // 2, (HEIGHT - nh) // 2
    canvas[y0:y0 + nh, x0:x0 + nw] = cv2.resize(rgb, (nw, nh), interpolation=cv2.INTER_AREA)
    Image.fromarray(np.rint(canvas * 255).astype(np.uint8)).save(out_path)
    return out_path


def centroid_track(fg):
    cx = np.array([np.where(fg[f])[1].mean() for f in range(FRAMES)])
    cy = np.array([np.where(fg[f])[0].mean() for f in range(FRAMES)])
    foot = np.array([np.where(fg[f])[0].max() for f in range(FRAMES)])
    top = np.array([np.where(fg[f])[0].min() for f in range(FRAMES)])
    return cx, cy, foot, top


def shadow_analysis(task, fg):
    """Darkening of source vs clean plate just below/around the feet, outside the runner."""
    src = task["source"].astype(np.float32).mean(-1)
    plate = task["clean_plate"].astype(np.float32).mean(-1)
    diff = src - plate
    _, _, foot, _ = centroid_track(fg)
    vecs, areas, shadow = [], [], np.zeros_like(fg)
    for f in range(FRAMES):
        ys, xs = np.where(fg[f])
        low = ys > foot[f] - 0.12 * (ys.max() - ys.min())  # lowest 12 % = feet
        fx, fy = xs[low].mean(), ys[low].mean()
        band = np.zeros_like(fg[f])
        band[max(0, int(foot[f]) - 40):, max(0, int(xs.min()) - 120):int(xs.max()) + 120] = True
        cand = band & ~dilate(fg[f], 3) & (diff[f] < -18)
        n, lab, stats, _ = cv2.connectedComponentsWithStats(cand.astype(np.uint8))
        keep = np.zeros_like(cand)
        near_feet = dilate(fg[f] & (np.arange(HEIGHT)[:, None] > foot[f] - 0.12 * (ys.max() - ys.min())), 30)
        for i in range(1, n):
            comp = lab == i
            if stats[i, cv2.CC_STAT_AREA] >= 15 and (comp & near_feet).any():
                keep |= comp
        shadow[f] = keep
        if keep.sum() >= 15:
            sy, sx = np.where(keep)
            vecs.append((sx.mean() - fx, sy.mean() - fy))
            areas.append(int(keep.sum()))
    vecs = np.array(vecs) if vecs else np.zeros((0, 2))
    mean = vecs.mean(0) if len(vecs) else np.array([0.0, 1.0])
    return shadow, mean, len(vecs), int(np.median(areas)) if areas else 0


def animal_boxes(animal, cx_fit, foot_fit, runner_h):
    """Animal cutout alpha placed per frame: centered on the runner centroid fit, feet on the foot line."""
    rgba = load_cutout(animal)
    h = int(round(ANIMAL_HEIGHT_RATIO * runner_h))
    w = int(round(h * rgba.shape[1] / rgba.shape[0]))
    cut = cv2.resize(rgba, (w, h), interpolation=cv2.INTER_AREA)
    alpha = np.zeros((FRAMES, HEIGHT, WIDTH), np.float32)
    color = np.zeros((FRAMES, HEIGHT, WIDTH, 3), np.float32)
    for f in range(FRAMES):
        x0 = int(round(cx_fit[f] - w / 2))
        y1 = int(round(min(foot_fit[f], HEIGHT - 4)))
        y0 = y1 - h
        sx0, sy0 = max(0, -x0), max(0, -y0)
        dx0, dy0 = max(0, x0), max(0, y0)
        dx1, dy1 = min(WIDTH, x0 + w), min(HEIGHT, y0 + h)
        patch = cut[sy0:sy0 + dy1 - dy0, sx0:sx0 + dx1 - dx0].astype(np.float32) / 255
        alpha[f, dy0:dy1, dx0:dx1] = patch[..., 3]
        color[f, dy0:dy1, dx0:dx1] = patch[..., :3]
    return alpha, color, (w, h)


def regions(task, animal="lion"):
    fg = task["head"] | task["torso"] | task["limbs"]
    cx, cy, foot, top = centroid_track(fg)
    t = np.arange(FRAMES)
    dxdt, cx0 = np.polyfit(t, cx, 1)
    dfdt, foot0 = np.polyfit(t, foot, 1)
    cx_fit, foot_fit = cx0 + dxdt * t, foot0 + dfdt * t
    runner_h = float(np.median(foot - top))
    shadow, svec, sframes, sarea = shadow_analysis(task, fg)
    ang = float(np.degrees(np.arctan2(svec[1], svec[0])))
    unit = svec / (np.linalg.norm(svec) + 1e-6)
    alpha, color, size = animal_boxes(animal, cx_fit, foot_fit, runner_h)
    animal_sil = alpha > 0.5
    r1 = fg
    r2 = np.zeros_like(fg)
    wide = np.zeros_like(fg)
    for f in range(FRAMES):
        subject = r1[f] | hull(animal_sil[f])
        # Directional footprint: the lowest 15 % of the subject swept along the shadow direction
        # (>= 60 px; at least straight down), plus detected shadow pixels.
        low = subject & (np.arange(HEIGHT)[:, None] > foot_fit[f] - 0.15 * runner_h)
        sweep = np.zeros_like(low)
        for step in range(0, 61, 6):
            for d in (unit, np.array([0.0, 1.0])):
                m = np.float32([[1, 0, step * d[0]], [0, 1, step * d[1]]])
                sweep |= cv2.warpAffine(low.astype(np.uint8), m, (WIDTH, HEIGHT)).astype(bool)
        r2[f] = dilate(subject, SUBJECT_DILATE) | dilate(sweep | shadow[f], 16)
        # Wide: hull of R2 + vertical ground-contact band from mid-body to the bottom edge.
        ys, xs = np.where(r2[f])
        band = np.zeros_like(r2[f])
        band[int(foot_fit[f] - 0.45 * runner_h):, max(0, xs.min() - 48):min(WIDTH, xs.max() + 48)] = True
        wide[f] = dilate(hull(r2[f]), 24) | band
        r2[f] = snap_blocks(r2[f])
        wide[f] = snap_blocks(wide[f]) | r2[f]
    info = {
        "facing": "right",
        "centroid_dx_dt_px_per_frame": round(float(dxdt), 3),
        "centroid_x_first_last": [round(float(cx[0]), 1), round(float(cx[-1]), 1)],
        "foot_line_dy_dt_px_per_frame": round(float(dfdt), 3),
        "runner_height_px_median": round(runner_h, 1),
        "shadow_vector_px_mean": [round(float(svec[0]), 1), round(float(svec[1]), 1)],
        "shadow_direction_deg_image": round(ang, 1),
        "shadow_frames_detected": sframes,
        "shadow_area_px_median": sarea,
        "animal_box_wh": list(size),
    }
    return dict(r1=r1, r2=r2, wide=wide, shadow=shadow, animal_alpha=alpha, animal_color=color,
                cx=cx, cx_fit=cx_fit, foot=foot, foot_fit=foot_fit), info


def facing_check(task, fg):
    """Head part centroid vs torso centroid in x: head ahead of torso => facing that way."""
    dx = [np.where(task["head"][f])[1].mean() - np.where(task["torso"][f])[1].mean()
          for f in range(FRAMES) if task["head"][f].any() and task["torso"][f].any()]
    return float(np.mean(dx))


def plate_unobserved():
    idx = np.rint(np.linspace(0, SOURCE_FRAMES - 1, FRAMES)).astype(int)
    files = sorted(PLATE_HOLES.glob("*.png"))
    if len(files) < SOURCE_FRAMES:
        return None
    fr = [cv2.imread(str(files[i]), cv2.IMREAD_GRAYSCALE) > 127 for i in idx]
    return float(np.mean([m.mean() for m in fr]))


def cmd_audit(args):
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    task = load_task()
    fg = task["head"] | task["torso"] | task["limbs"]
    reg, info = regions(task, "lion")
    head_dx = facing_check(task, fg)
    info["facing"] = "right" if head_dx > 0 else "left"
    info["head_minus_torso_x_px"] = round(head_dx, 1)
    edges = {
        "left": [int(f) for f in range(FRAMES) if fg[f][:, 0].any()],
        "right": [int(f) for f in range(FRAMES) if fg[f][:, -1].any()],
        "top": [int(f) for f in range(FRAMES) if fg[f][0].any()],
        "bottom": [int(f) for f in range(FRAMES) if fg[f][-1].any()],
    }
    rigs = {a: json.loads(Path(RIGS[a]).read_text())["facing"] for a in RIGS}
    refs = {}
    for animal in REFERENCES:
        flip = rigs[animal] != info["facing"]
        cut = load_cutout(animal)
        vis = cut[..., 3] > 128
        refs[animal] = {
            "source": str(REFERENCES[animal]),
            "rig_facing": rigs[animal],
            "flipped": flip,
            "mean_rgb_visible": [round(float(v), 1) for v in cut[vis][:, :3].mean(0)],
            "white_padded": str(white_reference(animal, flip, out / f"ref_{animal}_white.png")),
        }
    plate = task["clean_plate"].astype(np.float32)
    src = task["source"].astype(np.float32)
    bg = task["background"]
    np.savez_compressed(out / "regions.npz", r1=reg["r1"], r2=reg["r2"], wide=reg["wide"],
                        shadow=reg["shadow"], animal_alpha=reg["animal_alpha"].astype(np.float16),
                        cx_fit=reg["cx_fit"], foot_fit=reg["foot_fit"])
    r3 = ~reg["r2"]
    audit = {
        "task_npz": str(TASK),
        "source_clip": "runner2_original_attachment.mp4 s6-9 -> holdout-assets/runner2_6.mp4 (75f@25fps 960x540) "
                       "-> 49f@16fps 832x480 (np.rint(linspace(0,74,49)))",
        **info,
        "runner_in_frame": {"edge_contact_frames": edges,
                            "note": "feet touch bottom edge only in the listed frames"},
        "clean_plate": {
            "unobserved_pct_stage1_meta": 0.556,
            "unobserved_pct_resampled_49f": None if plate_unobserved() is None else round(100 * plate_unobserved(), 3),
            "plate_vs_source_mse_on_background": float(np.mean(((src - plate) / 255) ** 2, axis=-1)[bg].mean()),
            "non_background_pct": round(100 * float((~bg).mean()), 2),
        },
        "references": refs,
        "regions": {
            "path": str(out / "regions.npz"),
            "r1_pct": round(100 * float(reg["r1"].mean()), 2),
            "r2_pct": round(100 * float(reg["r2"].mean()), 2),
            "wide_pct": round(100 * float(reg["wide"].mean()), 2),
            "r3_pct": round(100 * float(r3.mean()), 2),
            "definition": "R1 = runner head|torso|limbs; R2 = dilate(R1 U hull(placed animal), 40) U "
                          "dilate(feet swept 0-60px along shadow dir and straight down U detected shadow, 16), "
                          "snapped to 8px VAE cells; R3 = not R2. wide = dilate(hull(R2),24) U ground band.",
        },
    }
    (out / "step1_audit.json").write_text(json.dumps(audit, indent=2))
    # Overlay sheet.
    tiles = []
    for f in (0, 8, 16, 24, 32, 40, 48):
        img = task["source"][f].astype(np.float32)
        ov = img.copy()
        ov[reg["wide"][f] & ~reg["r2"][f]] = 0.6 * ov[reg["wide"][f] & ~reg["r2"][f]] + 0.4 * np.array([60, 60, 255])
        ov[reg["r2"][f]] = 0.55 * ov[reg["r2"][f]] + 0.45 * np.array([255, 200, 0])
        ov[reg["r1"][f]] = 0.45 * ov[reg["r1"][f]] + 0.55 * np.array([0, 220, 0])
        ov[reg["shadow"][f]] = np.array([255, 0, 255])
        a = reg["animal_alpha"][f] > 0.5
        edge = a & ~erode(a, 2)
        ov[edge] = np.array([255, 0, 0])
        ov = ov.astype(np.uint8)
        cv2.putText(ov, f"f{f}", (10, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255, 255, 255), 3)
        tiles.append(cv2.resize(ov, (416, 240), interpolation=cv2.INTER_AREA))
    tiles.append(np.full_like(tiles[0], 30))
    legend = tiles[-1]
    for i, (txt, col) in enumerate([("R1 runner (green)", (0, 220, 0)), ("R2 interaction (amber)", (255, 200, 0)),
                                    ("wide extra (blue)", (60, 60, 255)), ("shadow px (magenta)", (255, 0, 255)),
                                    ("animal footprint (red)", (255, 0, 0)), ("R3 = untouched", (255, 255, 255))]):
        cv2.putText(legend, txt, (10, 30 + 34 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.7, col, 2)
    sheet = np.concatenate([np.concatenate(tiles[:4], 1), np.concatenate(tiles[4:], 1)], 0)
    cv2.imwrite(str(Path(args.out) / "step1_regions.jpg"), cv2.cvtColor(sheet, cv2.COLOR_RGB2BGR))
    print(json.dumps({"audit": str(out / "step1_audit.json")}))


def read_mp4(path):
    cap = cv2.VideoCapture(str(path))
    frames = []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        frames.append(cv2.cvtColor(f, cv2.COLOR_BGR2RGB))
    cap.release()
    frames = np.stack(frames)
    if frames.shape != (FRAMES, HEIGHT, WIDTH, 3):
        raise ValueError(f"{path}: expected {(FRAMES, HEIGHT, WIDTH, 3)}, got {frames.shape}")
    return frames


def animal_fg(frames, plate, threshold=45):
    """Generated animal silhouette per frame: largest component of |render - clean plate| > threshold."""
    out = np.zeros(frames.shape[:3], bool)
    for f in range(len(frames)):
        d = np.abs(frames[f].astype(np.int16) - plate[f].astype(np.int16)).max(-1) > threshold
        d = cv2.morphologyEx(d.astype(np.uint8), cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
        d = cv2.morphologyEx(d, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
        n, lab, stats, _ = cv2.connectedComponentsWithStats(d)
        if n > 1:
            out[f] = lab == 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    return out


def roundtrip_phase(f, out=(5, 20), back=(29, 44)):
    """Animal share of the round-trip corridor subject: 0 -> 1 over ``out``, 1 in between, 1 -> 0
    over ``back``, 0 outside (runner locks)."""
    if f < out[0] or f > back[1]:
        return 0.0
    if f <= out[1]:
        return (f - out[0]) / max(out[1] - out[0], 1)
    if f < back[0]:
        return 1.0
    return (back[1] - f) / max(back[1] - back[0], 1)


def tight_corridor(reg, dilate_px=16, shadow_px=8, sweep_px=24, free=(5, 40), roundtrip=False):
    """Moving single-body corridor. Per frame ONE convex hull whose subject follows the transition:
    runner R1 only in the first quarter of the free span ``free``, hull(R1 U placed animal footprint)
    in the middle half, animal footprint only in the last quarter (no room left for an upright
    runner beside the lion, or a lion beside the runner). Dilated by ``dilate_px``, plus the measured
    shadow (dilated ``shadow_px``) and a short straight-down foot-contact sweep; snapped to 8 px VAE
    cells and clipped to R2 so Region 3 is unchanged. ``roundtrip``: the animal share follows
    ``roundtrip_phase`` (runner 5-8, union 9-16, animal 17-32, union 33-40, runner 41-44)."""
    r1, r2, shadow = reg["r1"], reg["r2"], reg["shadow"]
    animal = reg["animal_alpha"].astype(np.float32) > 0.5
    out = np.zeros_like(r2)
    for f in range(FRAMES):
        w = roundtrip_phase(f) if roundtrip else (f - free[0]) / max(free[1] - free[0], 1)
        subject = r1[f] if w < 0.25 else animal[f] if w > 0.75 else r1[f] | animal[f]
        body = hull(subject)
        low = body & (np.arange(HEIGHT)[:, None] > np.where(body)[0].max() - 12)
        sweep = low.copy()
        for step in range(4, sweep_px + 1, 4):
            sweep[step:] |= low[:-step]
        out[f] = snap_blocks(dilate(body, dilate_px) | dilate(shadow[f] | sweep, shadow_px)) & r2[f]
    return out


def envelope_corridor(reg, args):
    """T-v2 envelope corridor (see morph_envelope.build_envelope): runner R1 -> crouch -> placed animal
    footprint, eased by --envelope_timing, unioned with the measured shadow, clipped to R2 U wide,
    VAE-chunk aware; invariants asserted."""
    from morph_envelope import build_envelope, check_envelope, roundtrip_progress
    timing = [int(v) for v in args.envelope_timing.split(",")]
    progress = roundtrip_progress(FRAMES, *timing)
    allowed = reg["r2"] | reg["wide"]
    env, info = build_envelope(reg["r1"], reg["animal_alpha"].astype(np.float32) > 0.5, progress, reg["shadow"],
                               args.envelope_padding, args.envelope_facing, allowed=allowed)
    check_envelope(env, progress, reg["shadow"], info["lion_boxes"], args.envelope_padding, allowed=allowed)
    return env


def parse_locks(spec):
    """'0-4:src,41-48:abest,21:abest_fg' -> [(first, last, mode)]; windows must snap to latent slots."""
    locks = []
    for item in spec.split(","):
        rng, mode = item.split(":")
        first, _, last = rng.partition("-")
        first, last = int(first), int(last or first)
        if mode not in ("src", "abest", "abest_fg", "hybrid"):
            raise ValueError(f"unknown lock mode {mode}")
        if first != last and (first not in LATENT_STARTS or last not in LATENT_ENDS):
            raise ValueError(f"lock window {first}-{last} does not snap to the 13-slot latent grid")
        locks.append((first, last, mode))
    return locks


def transition_bundle(task, r2, args):
    """Corridor (R2 generated, R3 = clean plate) + lock windows.

    src      : whole frame = source runner frame, mask 0.
    abest    : whole frame = A_best render frame, mask 0.
    abest_fg : A_best animal silhouette eroded by --erode_px preserved; rest of R2 generated.
    hybrid   : --hybrid anchor RGB where alpha > 0.5, eroded by --erode_px, preserved.
    """
    video = task["clean_plate"].copy()
    mask = np.where(r2, GENERATE_MASK, PRESERVE_MASK).astype(np.uint8)
    video[r2] = GRAY_UINT8
    locks = parse_locks(args.locks)
    abest = read_mp4(args.abest) if any(m.startswith("abest") for _, _, m in locks) else None
    fg = animal_fg(abest, task["clean_plate"]) if any(m == "abest_fg" for _, _, m in locks) else None
    hyb = np.load(args.hybrid) if any(m == "hybrid" for _, _, m in locks) else None
    report = []
    for first, last, mode in locks:
        for f in range(first, last + 1):
            if mode in ("src", "abest"):
                video[f] = task["source"][f] if mode == "src" else abest[f]
                mask[f] = PRESERVE_MASK
                continue
            if mode == "abest_fg":
                rgb, keep = abest[f], erode(fg[f], args.erode_px)
            else:
                if int(hyb["frame"]) != f:
                    raise ValueError(f"hybrid anchor is for frame {int(hyb['frame'])}, not {f}")
                rgb, keep = hyb["rgb"], erode(hyb["alpha"] > 0.5, args.erode_px)
            video[f][keep] = rgb[keep]
            mask[f][keep] = PRESERVE_MASK
            report.append({"frame": f, "mode": mode, "locked_px": int(keep.sum())})
    return video, mask, PROMPTS[args.prompt], {"locks": locks, "partial_locks": report}


def cmd_hybrid(args):
    """Posed/warped hybrid anchor: runner legs in place, upper body pitched forward about the hip,
    head replaced by the A_best lion's front (head, mane, forelimbs), forepaws on the foot line."""
    task = load_task()
    f = args.frame
    src, plate = task["source"][f], task["clean_plate"][f]
    head, torso, limbs = task["head"][f], task["torso"][f], task["limbs"][f]
    runner = head | torso | limbs
    ys, xs = np.where(torso)
    hip_y = int(np.percentile(ys, 95))
    hip_x = float(xs[ys >= hip_y - 10].mean())
    foot_y = int(np.where(runner)[0].max())
    lower = limbs & (np.arange(HEIGHT)[:, None] >= hip_y - 12)
    upper = torso & ~lower  # torso only; head and arms are dropped (the lion front replaces them)
    rot = cv2.getRotationMatrix2D((hip_x, float(hip_y)), -args.tilt_deg, 1.0)  # negative = top pitches right
    up_rgb = cv2.warpAffine(src, rot, (WIDTH, HEIGHT), flags=cv2.INTER_LINEAR)
    up_a = cv2.warpAffine(upper.astype(np.float32), rot, (WIDTH, HEIGHT), flags=cv2.INTER_LINEAR)
    abest = read_mp4(args.abest)
    lion = animal_fg(abest[f:f + 1], task["clean_plate"][f:f + 1])[0]
    lys, lxs = np.where(lion)
    lx0, lx1 = lxs.min(), lxs.max()
    front = lion & (np.arange(WIDTH)[None, :] >= lx0 + args.front_frac * (lx1 - lx0))
    fys, fxs = np.where(front)
    # Translate the lion front so its rear edge overlaps the pitched torso's leading top and its
    # lowest forepaw pixel sits on the runner's foot line.
    tys, txs = np.where(up_a > 0.5)
    shoulder_x = float(np.percentile(txs, 80))
    dx = shoulder_x - args.overlap_px - fxs.min()
    dy = foot_y - fys.max()
    shift = np.float32([[1, 0, dx], [0, 1, dy]])
    fr_rgb = cv2.warpAffine(abest[f], shift, (WIDTH, HEIGHT), flags=cv2.INTER_LINEAR)
    fr_a = cv2.warpAffine(front.astype(np.float32), shift, (WIDTH, HEIGHT), flags=cv2.INTER_LINEAR)
    # Feather the lion front's rear seam so it blends into the torso.
    seam = np.clip((np.arange(WIDTH)[None, :] - (fxs.min() + dx)) / max(args.seam_px, 1), 0, 1)
    fr_a = fr_a * seam
    out = plate.astype(np.float32)
    for rgb, a in ((src, lower.astype(np.float32)), (up_rgb, up_a), (fr_rgb, fr_a)):
        a = cv2.GaussianBlur(a, (0, 0), 1.0)[..., None]
        out = rgb.astype(np.float32) * a + out * (1 - a)
    alpha = np.clip(lower + (up_a > 0.5) + (fr_a > 0.5), 0, 1).astype(np.float32)
    alpha = cv2.morphologyEx(alpha, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
    rgb = np.clip(out, 0, 255).astype(np.uint8)
    np.savez_compressed(args.out, rgb=rgb, alpha=alpha, frame=f)
    preview = rgb.copy()
    edge = (alpha > 0.5) & ~erode(alpha > 0.5, 2)
    lock = erode(alpha > 0.5, args.erode_px)
    lock_edge = lock & ~erode(lock, 2)
    preview[edge] = (255, 0, 0)
    preview[lock_edge] = (0, 255, 0)
    side = np.concatenate([src, abest[f], preview], 1)
    cv2.imwrite(str(Path(args.out).with_suffix(".jpg")), cv2.cvtColor(side, cv2.COLOR_RGB2BGR))
    info = {"frame": f, "tilt_deg": args.tilt_deg, "hip_xy": [round(hip_x, 1), hip_y], "foot_y": foot_y,
            "lion_front_frac": args.front_frac, "lion_shift_px": [round(float(dx), 1), round(float(dy), 1)],
            "overlap_px": args.overlap_px, "seam_px": args.seam_px, "alpha_px": int((alpha > 0.5).sum()),
            "lock_px_eroded": int(lock.sum()), "erode_px": args.erode_px}
    print(json.dumps(info))


def cmd_bundle(args):
    task = load_task()
    with np.load(args.regions) as z:
        r2, wide = z["r2"], z["wide"]
        if args.corridor in ("tight", "tight_rt"):
            r2 = tight_corridor({k: z[k] for k in ("r1", "r2", "shadow", "animal_alpha")}, args.tight_dilate,
                                roundtrip=args.corridor == "tight_rt")
        elif args.corridor == "envelope":
            r2 = envelope_corridor({k: z[k] for k in ("r1", "r2", "wide", "shadow", "animal_alpha")}, args)
    reg, _ = regions(task, args.animal) if args.variant == "sparse" else (None, None)
    extra = {}
    if args.variant == "transition":
        video, mask, prompt, extra = transition_bundle(task, r2, args)
    elif args.variant == "recon":
        video = task["source"].copy()
        mask = np.full((FRAMES, HEIGHT, WIDTH), PRESERVE_MASK, np.uint8)
        prompt = PROMPTS["runner"]
    else:
        corridor = wide if args.variant == "wide" else r2
        video = task["clean_plate"].copy()
        mask = np.where(corridor, GENERATE_MASK, PRESERVE_MASK).astype(np.uint8)
        video[corridor] = GRAY_UINT8
        prompt = PROMPTS[args.animal]
        if args.variant == "sparse":
            frames = [int(v) for v in args.lock_frames.split(",")]
            alpha, color = reg["animal_alpha"], reg["animal_color"]
            plate = task["clean_plate"].astype(np.float32) / 255
            for f in frames:
                comp = color[f] * alpha[f][..., None] + plate[f] * (1 - alpha[f][..., None])
                lock = erode(alpha[f] > 0.5, args.erode_px)
                video[f][lock] = np.rint(comp[lock] * 255).astype(np.uint8)
                mask[f][lock] = PRESERVE_MASK
    validate_conditioning(video, mask)
    assert set(np.unique(mask).tolist()) <= {PRESERVE_MASK, GENERATE_MASK}
    assert np.all(video[mask == GENERATE_MASK] == GRAY_UINT8)
    write_bundle(args.out, video, mask, f"beach-{args.variant}-{args.animal}", prompt)
    print(json.dumps({"bundle": args.out, "variant": args.variant, "animal": args.animal,
                      "generate_pct": round(100 * float((mask == GENERATE_MASK).mean()), 2),
                      "fully_locked_frames": [int(f) for f in range(FRAMES) if not (mask[f] == GENERATE_MASK).any()],
                      "prompt": prompt, **extra}))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("audit")
    a.add_argument("--out", required=True)
    b = sub.add_parser("bundle")
    b.add_argument("--variant", choices=("recon", "corridor", "wide", "sparse", "transition"), required=True)
    b.add_argument("--animal", choices=tuple(REFERENCES), default="lion")
    b.add_argument("--regions", required=True, help="regions.npz from the audit.")
    b.add_argument("--lock_frames", default="0,24,48", help="Sparse single-frame animal locks.")
    b.add_argument("--erode_px", type=int, default=10)
    b.add_argument("--locks", help="transition: e.g. '0-4:src,41-48:abest' (modes src|abest|abest_fg|hybrid).")
    b.add_argument("--abest", help="transition: A_best render MP4 (832x480, 49 f).")
    b.add_argument("--hybrid", help="transition: hybrid anchor .npz from the hybrid subcommand.")
    b.add_argument("--prompt", choices=tuple(PROMPTS), default="forward", help="transition prompt key.")
    b.add_argument("--corridor", choices=("r2", "tight", "tight_rt", "envelope"), default="r2",
                   help="transition/corridor generate region: audit R2, the tight single-body corridor, or the "
                        "T-v2 runner -> crouch -> lion envelope.")
    b.add_argument("--envelope_timing", default="4,21,28,44",
                   help="envelope: human_exit,animal_enter,animal_exit,human_enter frames.")
    b.add_argument("--envelope_padding", type=int, default=20)
    b.add_argument("--envelope_facing", choices=("left", "right"), default="right")
    b.add_argument("--tight_dilate", type=int, default=16, help="tight corridor hull dilation (px).")
    b.add_argument("--out", required=True)
    h = sub.add_parser("hybrid")
    h.add_argument("--abest", required=True)
    h.add_argument("--frame", type=int, default=20)
    h.add_argument("--tilt_deg", type=float, default=35.0)
    h.add_argument("--front_frac", type=float, default=0.5, help="Lion front = x beyond this bbox fraction.")
    h.add_argument("--overlap_px", type=int, default=30)
    h.add_argument("--seam_px", type=int, default=24)
    h.add_argument("--erode_px", type=int, default=8)
    h.add_argument("--out", required=True)
    args = parser.parse_args()
    return {"audit": cmd_audit, "bundle": cmd_bundle, "hybrid": cmd_hybrid}[args.cmd](args)


if __name__ == "__main__":
    main()
