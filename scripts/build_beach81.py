#!/usr/bin/env python3
"""Wave 3.5 Step 1.2: 81-frame (4x20+1, 832x480, 16 fps) Beach Runner task + measured regions.

Inputs: a 960x540 frame folder cut from runner2_original_attachment.mp4 (125 source frames @ 25 fps)
and its Stage 1 output (SAM 2 runner + 6 parts, stabilized-median clean plate). Resamples to 81 frames
exactly like prepare_morph_task.py does for the 49-frame clip (rint(linspace), INTER_AREA / NEAREST,
observed source pixels outside the 65 px dilated actor pasted into the plate), then runs the Step 1
beach audit region builder (R1 / R2 / wide / measured down-and-back shadow / placed lion footprint)
with FRAMES = 81. Writes task81.npz, regions81.npz, audit81.json, regions81.jpg, source81.mp4 and
clean_plate81.mp4. No animal anchor is stored (keyframes provide it).
"""
import argparse
import json
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from morph.stage1 import load_masks  # noqa: E402
import build_beach_bundle as bb  # noqa: E402
from morph_study_bundle import write_npz  # noqa: E402

W, H, N = 832, 480, 81


def read_folder(path):
    files = sorted(Path(path).glob("*.png"))
    return np.stack([cv2.cvtColor(cv2.imread(str(f)), cv2.COLOR_BGR2RGB) for f in files])


def resize(frames, idx, mask=False):
    interp = cv2.INTER_NEAREST if mask else cv2.INTER_AREA
    out = np.stack([cv2.resize(frames[i].astype(np.uint8), (W, H), interpolation=interp) for i in idx])
    return out.astype(bool) if mask else out


def write_mp4(path, frames, fps=16):
    p = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s",
                          f"{W}x{H}", "-r", str(fps), "-i", "-", "-c:v", "libx264", "-crf", "10", "-pix_fmt",
                          "yuv420p", str(path)], stdin=subprocess.PIPE)
    p.communicate(np.ascontiguousarray(frames).tobytes())


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--frames", required=True, type=Path, help="960x540 PNG folder (125 frames @ 25 fps)")
    ap.add_argument("--stage1", required=True, type=Path)
    ap.add_argument("--start_seconds", type=float, required=True, help="source time of frame 0 (for the log)")
    ap.add_argument("--out", required=True, type=Path)
    args = ap.parse_args()
    out = args.out
    out.mkdir(parents=True, exist_ok=True)

    src_full = read_folder(args.frames)
    count = len(src_full)
    idx = np.rint(np.linspace(0, count - 1, N)).astype(int)
    mroot = args.stage1 / "masks"
    m = lambda name: resize(load_masks(str(mroot / name)), idx, mask=True)  # noqa: E731
    head, torso = m("head"), m("torso")
    limbs = np.logical_or.reduce([m(p.name) for p in sorted(mroot.iterdir())
                                  if p.is_dir() and p.name.startswith(("arm", "leg"))])
    runner = m("runner")
    fg = head | torso | limbs
    torso |= runner & ~fg
    union = runner | head | torso | limbs
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (65, 65))
    background = np.stack([~cv2.dilate(x.astype(np.uint8), kernel).astype(bool) for x in union])
    source = resize(src_full, idx)
    plate = resize(read_folder(args.stage1 / "plate"), idx)
    plate[background] = source[background]
    prompt = "A side view of a runner smoothly transforming into a lion and back, continuous motion."
    write_npz(out / "task81.npz", source=source, clean_plate=plate, background=background, prompt=prompt,
              animal="lion", head=head, torso=torso, limbs=limbs)

    bb.FRAMES = N  # region builder is frame-count generic apart from this module constant
    task = {"source": source, "clean_plate": plate, "head": head, "torso": torso, "limbs": limbs}
    reg, info = bb.regions(task, "lion")
    info["facing"] = "right" if bb.facing_check(task, head | torso | limbs) > 0 else "left"
    np.savez_compressed(out / "regions81.npz", r1=reg["r1"], r2=reg["r2"], wide=reg["wide"], shadow=reg["shadow"],
                        animal_alpha=reg["animal_alpha"].astype(np.float16), cx_fit=reg["cx_fit"],
                        foot_fit=reg["foot_fit"])
    r1 = reg["r1"]
    edges = {"left": [int(f) for f in range(N) if r1[f][:, :2].any()],
             "right": [int(f) for f in range(N) if r1[f][:, -2:].any()],
             "top": [int(f) for f in range(N) if r1[f][:2].any()],
             "bottom": [int(f) for f in range(N) if r1[f][-2:].any()]}
    t_src = args.start_seconds + idx / 25.0
    audit = {
        "source": "runner2_original_attachment.mp4 3840x2160 25 fps",
        "window_seconds": [round(float(t_src[0]), 4), round(float(t_src[-1]), 4)],
        "source_frames_25fps": [int(round(args.start_seconds * 25)), int(round(args.start_seconds * 25)) + count - 1],
        "resample": f"{count} frames 960x540 -> {N} frames {W}x{H} @ 16 fps via rint(linspace(0,{count - 1},{N}))",
        "latent_slots": (N - 1) // 4 + 1,
        **info,
        "edge_contact_frames_2px": edges,
        "clean_plate": {
            "stage1_meta": json.loads((args.stage1 / "meta.json").read_text()),
            "plate_vs_source_mse_on_background": float(np.mean(((source.astype(np.float32) - plate) / 255) ** 2, -1)[background].mean()),
            "non_background_pct": round(100 * float((~background).mean()), 2),
        },
        "regions": {"r1_pct": round(100 * float(r1.mean()), 2), "r2_pct": round(100 * float(reg["r2"].mean()), 2),
                    "wide_pct": round(100 * float(reg["wide"].mean()), 2),
                    "r3_pct": round(100 * float((~reg["r2"]).mean()), 2),
                    "shadow_px_frames": int(sum(reg["shadow"][f].any() for f in range(N)))},
        "paths": {k: str(out / v) for k, v in {"task": "task81.npz", "regions": "regions81.npz",
                                                 "source_mp4": "source81.mp4", "plate_mp4": "clean_plate81.mp4",
                                                 "sheet": "regions81.jpg"}.items()},
    }
    (out / "audit81.json").write_text(json.dumps(audit, indent=2))
    write_mp4(out / "source81.mp4", source)
    write_mp4(out / "clean_plate81.mp4", plate)
    tiles = []
    for f in (0, 10, 20, 30, 40, 50, 60, 70, 80):
        ov = source[f].astype(np.float32)
        wx = reg["wide"][f] & ~reg["r2"][f]
        ov[wx] = 0.6 * ov[wx] + 0.4 * np.array([60, 60, 255])
        ov[reg["r2"][f]] = 0.55 * ov[reg["r2"][f]] + 0.45 * np.array([255, 200, 0])
        ov[r1[f]] = 0.45 * ov[r1[f]] + 0.55 * np.array([0, 220, 0])
        ov[reg["shadow"][f]] = (255, 0, 255)
        a = reg["animal_alpha"][f] > 0.5
        ov[a & ~bb.erode(a, 2)] = (255, 0, 0)
        ov = ov.astype(np.uint8)
        cv2.putText(ov, f"f{f}", (10, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255, 255, 255), 3)
        tiles.append(cv2.resize(ov, (416, 240), interpolation=cv2.INTER_AREA))
    sheet = np.concatenate([np.concatenate(tiles[i:i + 3], 1) for i in (0, 3, 6)], 0)
    cv2.imwrite(str(out / "regions81.jpg"), cv2.cvtColor(sheet, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 90])
    print(json.dumps({k: audit[k] for k in ("window_seconds", "facing", "shadow_vector_px_mean",
                                            "edge_contact_frames_2px", "regions")}))


if __name__ == "__main__":
    main()
