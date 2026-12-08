#!/usr/bin/env python3
"""True Morph Gate tooling (Wave 3.5+): bundle invariants, dense review material, gate evaluation.

Subcommands
  check-bundle  Assert VACE bundle mask invariants before a render:
                mask is 0/255 with RGB 128 under 255; generate never touches Region 3 (= ~(r2 | wide));
                mask constant within each VAE chunk (frame 0, then 1-4, 5-8, ...); every generated frame
                is one connected component; endpoint frames (--locked, default first 5 / last 4) are
                fully preserved; regions 'shadow' lies inside generate on generated frames.
  review        For each label=raw.mp4: feathered Region-3 composite (preserve_morph_background
                .outside_weight, --feather px) -> preserved.mp4, out_halfspeed.mp4 (8 fps),
                dense zoom strips of EVERY frame in the transition windows (49 f: 8-22, 28-42;
                81 f: 10-36, 45-71) cropped to the union corridor box, then the 7-metric suite
                (beach_wave_metrics.py on raw and 'P:' preserved) -> metrics.json + numeric.json.
  gate          Combine numeric.json with a visual verdict JSON written by the reviewer after viewing
                the strips (single_body: bool, progressive_frames: int, verdict, notes) -> gate.json
                and a Markdown table row per run.

Gate (all must hold): single body (visual); >= 8 consecutive progressive-evolution frames (visual);
peak adjacent LPIPS of the preserved clip < 0.20; preserved R3 MSE < 0.004; endpoint DINOv2 min
> 0.90; fg spill (raw) < 1 %; positive animal margin: mean foreground CLIP(animal) - CLIP(human) of the
preserved clip over the run's animal window > 0. The animal window is the frames of the latent slots
whose J-3way animal weight is >= 0.5 (slot 0 = frame 0, slot s = frames 4s-3..4s); it defaults to the
stock J-3way schedule for the clip length (49 f: f17-28), can be set per run with review --animal-window
a:b or --animal-weights FILE (J-3way JSON rows), and is stored in numeric.json. A no-op human clip
(no lion ever appears) fails this check regardless of the visual verdict.

Usage
  true_morph_gate.py check-bundle --bundle B.npz --regions R.npz [--locked 0-4,45-48]
  true_morph_gate.py review --task T.npz --regions R.npz --out DIR label=raw.mp4[:animal] ...
  true_morph_gate.py gate --review DIR --visual visual.json [--md table.md]
"""

import argparse
import json
from pathlib import Path
import subprocess
import sys

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

DEFAULT_WINDOWS = {49: [(8, 22), (28, 42)], 81: [(10, 36), (45, 71)]}
THRESH = {"peak_adj_lpips": 0.20, "preserved_r3_mse": 0.004, "endpoint_dino": 0.90, "fg_spill_pct": 1.0,
          "progressive_frames": 8, "animal_clip_margin": 0.0}
# Stock J-3way schedule (copied from latent_anchoring so the gate stays torch-free; keep in sync).
_J3_SLOTS, _J3_ANIMAL_RAMP = 13, (4.0, 6.0)


def _smoothstep(x):
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3.0 - 2.0 * x)


def slot_frames(slot):
    return (0, 0) if slot == 0 else (4 * slot - 3, 4 * slot)


def animal_window_from_weights(w_a, threshold=0.5):
    """Frames [first, last] covered by the latent slots whose animal weight is >= threshold."""
    slots = np.flatnonzero(np.asarray(w_a, float) >= threshold)
    if not len(slots):
        raise ValueError("no slot reaches the animal-weight threshold")
    return [slot_frames(int(slots[0]))[0], slot_frames(int(slots[-1]))[1]]


def default_animal_window(n_frames):
    """Animal window of the stock J-3way schedule (three_way_slot_weights) for an n-frame clip."""
    slots = (n_frames - 1) // 4 + 1
    pos = np.linspace(0.0, _J3_SLOTS - 1.0, slots)
    d = np.minimum(pos, pos[::-1])
    a0, a1 = _J3_ANIMAL_RAMP
    human = 1.0 - _smoothstep((d - 1.0) / 4.0)
    mid = _smoothstep(1.0 - np.abs(d - 3.5) / 2.5)
    animal = _smoothstep((d - a0) / (a1 - a0))
    return animal_window_from_weights(animal / (human + mid + animal))


def animal_margin(curve, window):
    """Mean foreground CLIP(animal) - CLIP(human) over window [a, b] (inclusive)."""
    a, b = window
    return float(np.mean(np.asarray(curve, float)[a:b + 1]))


def parse_ranges(text):
    out = []
    for part in text.split(","):
        a, _, b = part.partition("-")
        out.extend(range(int(a), int(b or a) + 1))
    return out


def parse_windows(text, n):
    if not text:
        if n not in DEFAULT_WINDOWS:
            raise SystemExit(f"--windows required for {n} frames")
        return DEFAULT_WINDOWS[n]
    wins = [tuple(map(int, p.split(":"))) for p in text.split(",")]
    for a, b in wins:
        if not 0 <= a < b < n:
            raise SystemExit(f"bad window {a}:{b}")
    return wins


# ----------------------------------------------------------------------------------------- check-bundle
def check_bundle(args):
    with np.load(args.bundle, allow_pickle=False) as b:
        video, mask = b["video"], b["mask"]
    with np.load(args.regions, allow_pickle=False) as r:
        r2, wide = r["r2"].astype(bool), r["wide"].astype(bool)
        shadow = r["shadow"].astype(bool) if "shadow" in r.files else None
    n = len(mask)
    assert video.shape == (n, 480, 832, 3) and mask.shape == (n, 480, 832), (video.shape, mask.shape)
    assert (n - 1) % 4 == 0, f"{n} frames is not 4k+1"
    assert r2.shape == mask.shape and wide.shape == mask.shape, "regions must match bundle"
    assert np.isin(mask, (0, 255)).all(), "mask must be 0/255"
    gen = mask == 255
    assert (video[gen] == 128).all(), "RGB must be 128 under generate"
    r3 = ~(r2 | wide)
    assert not (gen & r3).any(), f"generate touches R3 in {int((gen & r3).sum())} px"
    for c0 in range(1, n, 4):
        chunk = gen[c0:c0 + 4]
        assert (chunk == chunk[0]).all(), f"mask not constant in VAE chunk {c0}-{c0 + 3}"
    locked = parse_ranges(args.locked) if args.locked else list(range(5)) + list(range(n - 4, n))
    assert not gen[locked].any(), "locked endpoint frames contain generate pixels"
    comps, shadow_out = [], []
    for f in range(n):
        if not gen[f].any():
            continue
        k, _ = cv2.connectedComponents(gen[f].astype(np.uint8), connectivity=8)
        comps.append(k - 1)
        if shadow is not None:
            shadow_out.append(int((shadow[f] & ~gen[f]).sum()))
    assert comps and max(comps) == 1, f"generate must be one component per frame, got max {max(comps or [0])}"
    if shadow is not None:
        assert max(shadow_out) == 0, f"shadow outside generate (max {max(shadow_out)} px)"
    rep = {"bundle": str(args.bundle), "frames": n, "generate_pct": round(100 * float(gen.mean()), 2),
           "generated_frames": int(gen.reshape(n, -1).any(1).sum()), "locked_frames": locked,
           "max_components": max(comps), "r3_overlap_px": 0, "chunk_constant": True,
           "rgb128_under_generate": True, "shadow_inside": shadow is not None, "ok": True}
    print(json.dumps(rep))
    if args.out:
        Path(args.out).write_text(json.dumps(rep, indent=2) + "\n")


# ------------------------------------------------------------------------------------------------ review
def write_mp4(path, frames, fps):
    path.parent.mkdir(parents=True, exist_ok=True)
    h, w = frames.shape[1:3]
    subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}",
                    "-r", str(fps), "-i", "-", "-an", "-c:v", "libx264", "-crf", "12", "-pix_fmt", "yuv420p",
                    str(path)], input=np.ascontiguousarray(frames).tobytes(), check=True)


def zoom_strip(frames, box_mask, first, last, path, title, cols=5, tile_w=330):
    """Every frame first..last, cropped to the union box of box_mask over the window (fixed crop, so
    apparent motion is real motion), tiled cols wide with frame labels."""
    ys, xs = np.where(box_mask[first:last + 1].any(0))
    h_img, w_img = frames.shape[1:3]
    pad = 16
    x0, x1 = max(0, xs.min() - pad), min(w_img, xs.max() + 1 + pad)
    y0, y1 = max(0, ys.min() - pad), min(h_img, ys.max() + 1 + pad)
    tile_h = int(round(tile_w * (y1 - y0) / (x1 - x0)))
    ids = list(range(first, last + 1))
    rows = (len(ids) + cols - 1) // cols
    lab, head = 20, 26
    sheet = np.full((head + rows * (tile_h + lab), cols * tile_w, 3), 250, np.uint8)
    cv2.putText(sheet, title, (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (20, 20, 20), 1, cv2.LINE_AA)
    for i, f in enumerate(ids):
        r, c = divmod(i, cols)
        tile = cv2.resize(frames[f, y0:y1, x0:x1], (tile_w, tile_h), interpolation=cv2.INTER_AREA)
        yy = head + r * (tile_h + lab)
        sheet[yy:yy + tile_h, c * tile_w:(c + 1) * tile_w] = tile
        cv2.putText(sheet, f"f{f}", (c * tile_w + 4, yy + tile_h + 15), cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                    (20, 20, 20), 1, cv2.LINE_AA)
    cv2.imwrite(str(path), cv2.cvtColor(sheet, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 92])


def review(args):
    from beach_wave_metrics import read_clip
    from preserve_morph_background import outside_weight

    with np.load(args.task, allow_pickle=False) as t:
        source = t["source"]
    with np.load(args.regions, allow_pickle=False) as r:
        r2, wide = r["r2"].astype(bool), r["wide"].astype(bool)
        corridor = r["corridor"].astype(bool) if "corridor" in r.files else (r2 | wide)
    n = len(source)
    windows = parse_windows(args.windows, n)
    if args.animal_window:
        animal_window = [int(x) for x in args.animal_window.split(":")]
    elif args.animal_weights:
        from latent_anchoring import load_slot_weights
        animal_window = animal_window_from_weights(load_slot_weights(args.animal_weights, (n - 1) // 4 + 1, 3)[:, 2])
    else:
        animal_window = default_animal_window(n)
    r3 = ~(r2 | wide)
    weight = np.stack([outside_weight(r3[f], args.feather) for f in range(n)])[..., None]
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    specs = []
    for spec in args.clips:
        label, _, rest = spec.partition("=")
        path, _, animal = rest.partition(":")
        animal = animal or args.animal
        frames, _ = read_clip(path)
        if len(frames) != n:
            raise SystemExit(f"{label}: {len(frames)} frames, task has {n}")
        d = out / label
        d.mkdir(exist_ok=True)
        pres = np.clip(weight * source + (1 - weight) * frames, 0, 255).round().astype(np.uint8)
        write_mp4(d / "preserved.mp4", pres, 16)
        write_mp4(d / "out_halfspeed.mp4", frames, 8)
        write_mp4(d / "preserved_halfspeed.mp4", pres, 8)
        for i, (a, b) in enumerate(windows, 1):
            zoom_strip(pres, corridor, a, b, d / f"zoom_t{i}_f{a}-{b}.jpg", f"{label}  transition {i}  f{a}-f{b}")
        specs += [f"{label}={path}:{animal}", f"P:{label}={d / 'preserved.mp4'}:{animal}"]
    win_txt = ",".join(f"{a}:{b}" for a, b in windows)
    subprocess.run([sys.executable, str(HERE / "beach_wave_metrics.py"), "--task", str(args.task), "--regions",
                    str(args.regions), "--out", str(out / "metrics.json"), "--plot", str(out / "clip_curves.png"),
                    "--transition-windows", win_txt] + specs, check=True)
    data = json.loads((out / "metrics.json").read_text())["clips"]
    numeric = {}
    for spec in args.clips:
        label = spec.partition("=")[0]
        raw, p = data[label], data[f"P:{label}"]
        if "error" in raw or "error" in p:
            numeric[label] = {"error": raw.get("error") or p.get("error")}
            continue
        numeric[label] = {
            "peak_adj_lpips": p["peak_lpips_jump"], "peak_adj_lpips_frame": p["peak_lpips_frame"],
            "peak_transition_lpips": p.get("peak_transition_lpips_jump"),
            "preserved_r3_mse": p["r3_background_mse"], "raw_r3_mse": raw["r3_background_mse"],
            "endpoint_dino_min": p["endpoint_dino_cos_min"], "fg_spill_pct": raw["fg_spill_outside_r2hull_pct_max"],
            "clip_margin_curve": p["clip_margin_curve"], "lpips_jump_curve": p["lpips_jump_curve"],
            "self_flow_instability_peak": p.get("self_flow_instability_peak"),
            "centroid_accel_spike_ratio": p.get("centroid_accel_spike_ratio"),
            "windows": windows, "animal_window": animal_window,
            "animal_clip_margin": round(animal_margin(p["clip_margin_curve"], animal_window), 4),
        }
    (out / "numeric.json").write_text(json.dumps(numeric, indent=2) + "\n")
    print(json.dumps({label: {k: v for k, v in m.items() if not k.endswith("_curve")} for label, m in numeric.items()}))


# -------------------------------------------------------------------------------------------------- gate
def gate(args):
    numeric = json.loads((Path(args.review) / "numeric.json").read_text())
    visual = json.loads(Path(args.visual).read_text())
    rows, result = [], {}
    for label, m in numeric.items():
        v = visual.get(label, {})
        window = v.get("animal_window") or m.get("animal_window") or default_animal_window(len(m["clip_margin_curve"]))
        margin = animal_margin(m["clip_margin_curve"], window)
        checks = {
            "single_body": v.get("single_body"),
            "progressive_ge_8": None if v.get("progressive_frames") is None
            else v["progressive_frames"] >= THRESH["progressive_frames"],
            "peak_adj_lpips_lt_0.20": m["peak_adj_lpips"] < THRESH["peak_adj_lpips"],
            "preserved_r3_mse_lt_0.004": m["preserved_r3_mse"] < THRESH["preserved_r3_mse"],
            "endpoint_dino_gt_0.90": m["endpoint_dino_min"] > THRESH["endpoint_dino"],
            "fg_spill_lt_1pct": m["fg_spill_pct"] < THRESH["fg_spill_pct"],
            "animal_clip_margin_gt_0": margin > THRESH["animal_clip_margin"],
        }
        passed = all(c is True for c in checks.values())
        result[label] = {"checks": checks, "pass": passed, "verdict": v.get("verdict"), "notes": v.get("notes"),
                         "numeric": {k: m[k] for k in ("peak_adj_lpips", "peak_adj_lpips_frame",
                                                       "peak_transition_lpips", "preserved_r3_mse",
                                                       "endpoint_dino_min", "fg_spill_pct")},
                         "animal_window": list(window), "animal_clip_margin": round(margin, 4)}
        yn = lambda c: "?" if c is None else ("Y" if c else "N")  # noqa: E731
        rows.append(f"| {label} | {yn(checks['single_body'])} | {v.get('progressive_frames', '?')} "
                    f"{yn(checks['progressive_ge_8'])} | {m['peak_adj_lpips']:.3f} @f{m['peak_adj_lpips_frame']} "
                    f"{yn(checks['peak_adj_lpips_lt_0.20'])} | {m['preserved_r3_mse']:.5f} "
                    f"{yn(checks['preserved_r3_mse_lt_0.004'])} | {m['endpoint_dino_min']:.3f} "
                    f"{yn(checks['endpoint_dino_gt_0.90'])} | {m['fg_spill_pct']:.2f} {yn(checks['fg_spill_lt_1pct'])} "
                    f"| {margin:+.3f} f{window[0]}-{window[1]} {yn(checks['animal_clip_margin_gt_0'])} "
                    f"| {v.get('verdict', '?')} | **{'PASS' if passed else 'FAIL'}** |")
    head = ("| run | single body | progressive frames (>=8) | peak adj LPIPS (<0.20) | preserved R3 MSE (<0.004) "
            "| endpoint DINO (>0.90) | fg spill % (<1) | animal CLIP margin (>0) | visual verdict | gate |\n"
            "|---|---|---|---|---|---|---|---|---|---|")
    md = head + "\n" + "\n".join(rows) + "\n"
    (Path(args.review) / "gate.json").write_text(json.dumps(result, indent=2) + "\n")
    if args.md:
        Path(args.md).write_text(md)
    print(md)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("check-bundle")
    c.add_argument("--bundle", required=True)
    c.add_argument("--regions", required=True)
    c.add_argument("--locked", help="Frames that must be fully preserved, e.g. 0-4,45-48 (default first 5 / last 4).")
    c.add_argument("--out")
    r = sub.add_parser("review")
    r.add_argument("--task", required=True)
    r.add_argument("--regions", required=True, help="regions.npz (r2, wide[, corridor]) matching the render")
    r.add_argument("--out", required=True)
    r.add_argument("--windows", help="Transition windows a:b,c:d (defaults for 49/81 frames).")
    r.add_argument("--animal", default="lion")
    r.add_argument("--feather", type=float, default=18.0, help="R3 composite feather (px).")
    r.add_argument("--animal-window", help="Animal window a:b (frames, inclusive) for the CLIP margin check.")
    r.add_argument("--animal-weights", help="J-3way weights JSON/file; animal window = slots with w_a >= 0.5.")
    r.add_argument("clips", nargs="+", help="label=raw.mp4[:animal]")
    g = sub.add_parser("gate")
    g.add_argument("--review", required=True, help="review --out dir (numeric.json)")
    g.add_argument("--visual", required=True, help="JSON {label: {single_body, progressive_frames, verdict, notes}}")
    g.add_argument("--md")
    args = p.parse_args()
    {"check-bundle": check_bundle, "review": review, "gate": gate}[args.cmd](args)


if __name__ == "__main__":
    main()
