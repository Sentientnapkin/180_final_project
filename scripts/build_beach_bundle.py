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
  eroded animal composite locked on a few single frames). Mask invariants are asserted
  (0 = preserve, 255 = generate, RGB under 255 == 128) before writing.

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


def cmd_bundle(args):
    task = load_task()
    with np.load(args.regions) as z:
        r2, wide = z["r2"], z["wide"]
    reg, _ = regions(task, args.animal) if args.variant == "sparse" else (None, None)
    if args.variant == "recon":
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
                      "prompt": prompt}))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("audit")
    a.add_argument("--out", required=True)
    b = sub.add_parser("bundle")
    b.add_argument("--variant", choices=("recon", "corridor", "wide", "sparse"), required=True)
    b.add_argument("--animal", choices=tuple(REFERENCES), default="lion")
    b.add_argument("--regions", required=True, help="regions.npz from the audit.")
    b.add_argument("--lock_frames", default="0,24,48", help="Sparse single-frame animal locks.")
    b.add_argument("--erode_px", type=int, default=10)
    b.add_argument("--out", required=True)
    args = parser.parse_args()
    return cmd_audit(args) if args.cmd == "audit" else cmd_bundle(args)


if __name__ == "__main__":
    main()
