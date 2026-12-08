#!/usr/bin/env python3
"""Phase-3 eyeballing aids for the speed matrix.

  sheets.py sheet VARIANT [VARIANT ...]   -> <root>/<variant>/sheet.png: baseline row over variant row(s),
                                            every 3rd frame (f0..f48), subject area, plus a |diff| row
  sheets.py crop-edge VARIANT [...]       -> crop-border step metric for crop renders (JSON on stdout and
                                            <root>/<variant>/crop_edge.json)

crop-edge: for every segment / seam crop box in the variant's log, the mean |I(inside) - I(outside)| across
the box border (1 px each side, border sides that touch the frame edge skipped) over the frames that box
covers, on the variant and on the baseline at the same pixels. ratio = variant / baseline: ~1 = the paste
leaves no visible step; > 1 = a seam line at the crop edge. Measured on out_raw (before the R3 restore) and
out (final).
"""
import argparse
import json
from pathlib import Path
import subprocess
import sys

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
ROOT = Path("/data/backups/rganapa/Sebastian/morph_runs/speed")
X0, X1 = 64, 768  # subject area (r2 union x 64-719)


def read_mp4(path):
    raw = subprocess.run(["ffmpeg", "-loglevel", "error", "-i", str(path), "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
                         capture_output=True, check=True).stdout
    return np.frombuffer(raw, np.uint8).reshape(-1, 480, 832, 3)


def label(img, text):
    img = img.copy()
    cv2.putText(img, text, (6, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 3, cv2.LINE_AA)
    cv2.putText(img, text, (6, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
    return img


def sheet(root, variant, step=3, scale=0.3):
    base = read_mp4(root / "baseline_40step" / "out.mp4")
    var = read_mp4(root / variant / "out.mp4")
    idx = list(range(0, len(base), step))
    if idx[-1] != len(base) - 1:
        idx.append(len(base) - 1)

    def row(frames, name):
        tiles = []
        for i in idx:
            t = cv2.resize(frames[i][:, X0:X1], None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
            tiles.append(label(t, f"{name} f{i}" if i == 0 else f"f{i}"))
        return np.concatenate(tiles, 1)

    diff = np.clip(np.abs(var.astype(np.int16) - base).sum(-1) * 2, 0, 255).astype(np.uint8)
    diff = np.repeat(diff[..., None], 3, -1)
    img = np.concatenate([row(base, "baseline"), row(var, variant), row(diff, "|diff|")], 0)
    out = root / variant / "sheet.png"
    cv2.imwrite(str(out), cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
    return out


def border_step(frames, box, t_range):
    x0, y0, x1, y1 = box
    h, w = frames.shape[1:3]
    f = frames[t_range[0]:t_range[1] + 1].astype(np.float32)
    steps = []
    if x0 > 0:
        steps.append(np.abs(f[:, y0:y1, x0] - f[:, y0:y1, x0 - 1]).mean())
    if x1 < w:
        steps.append(np.abs(f[:, y0:y1, x1 - 1] - f[:, y0:y1, x1]).mean())
    if y0 > 0:
        steps.append(np.abs(f[:, y0, x0:x1] - f[:, y0 - 1, x0:x1]).mean())
    if y1 < h:
        steps.append(np.abs(f[:, y1 - 1, x0:x1] - f[:, y1, x0:x1]).mean())
    return float(np.mean(steps)) if steps else None


def crop_edge(root, variant):
    import run_chained_morph as cm
    log = json.loads((root / variant / "log.json").read_text())
    positions, _, segs = cm.plan_segments(49)
    boxes = []
    for st in log.get("segment_stats", []):
        if "crop" in st:
            a, b = segs[st["segment"]][:2]
            boxes.append(("seg%d" % st["segment"], st["crop"], (a, b)))
    for st, rep in zip(log.get("seam_stats", []), log.get("seams", [])):
        if "crop" in st:
            boxes.append(("seam%d" % st["seam"], st["crop"], tuple(rep["window"])))
    out = {}
    for kind in ("out_raw", "out"):
        v = read_mp4(root / variant / f"{kind}.mp4")
        b = read_mp4(root / "baseline_40step" / f"{kind}.mp4")
        rows = {}
        for name, box, tr in boxes:
            sv, sb = border_step(v, box, tr), border_step(b, box, tr)
            rows[name] = {"box": box, "frames": list(tr), "step": round(sv, 3), "baseline_step": round(sb, 3),
                          "ratio": round(sv / max(sb, 1e-6), 3)}
        ratios = [r["ratio"] for r in rows.values()]
        out[kind] = {"boxes": rows, "ratio_mean": round(float(np.mean(ratios)), 3) if ratios else None,
                     "ratio_max": round(float(np.max(ratios)), 3) if ratios else None}
    (root / variant / "crop_edge.json").write_text(json.dumps(out, indent=1))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["sheet", "crop-edge"])
    ap.add_argument("variants", nargs="+")
    ap.add_argument("--root", default=str(ROOT))
    a = ap.parse_args()
    root = Path(a.root)
    for v in a.variants:
        if a.cmd == "sheet":
            print(sheet(root, v))
        else:
            r = crop_edge(root, v)
            print(v, {k: (r[k]["ratio_mean"], r[k]["ratio_max"]) for k in r})


if __name__ == "__main__":
    main()
