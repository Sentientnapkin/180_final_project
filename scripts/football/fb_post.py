#!/usr/bin/env python3
"""Football render post: real-pixel composite, payoff pixel lock, dense contact sheet, True Morph Gate review.

final.mp4 = render inside the shot's generate corridor (regions r2 | wide, feathered like the gate's
'preserved' clip) + REAL source everywhere else (other players, crowd, score bug), and the last key group
(e.g. f44-48, the payoff) is the untouched source frame. Reports the seam jump at the lock boundary.

  fb_post.py --shot uw_hl1 --bundle renders/uw_hl1/bundles/b1 --run DIR [--gate] [--label NAME]
"""
import argparse
import json
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
from fb_shots import RENDERS, SHOTS  # noqa: E402


def read(path):
    cap = cv2.VideoCapture(str(path))
    fr = []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        fr.append(cv2.cvtColor(f, cv2.COLOR_BGR2RGB))
    return np.stack(fr)


def write(path, frames, fps=16):
    h, w = frames.shape[1:3]
    p = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}", "-r",
                          str(fps), "-i", "-", "-c:v", "libx264", "-crf", "14", "-preset", "slow", "-pix_fmt", "yuv420p",
                          str(path)], stdin=subprocess.PIPE)
    p.stdin.write(np.ascontiguousarray(frames).tobytes())
    p.stdin.close()
    p.wait()


def sheet(frames, path, cols=7, tw=300, label=""):
    n = len(frames)
    th = int(tw * frames.shape[1] / frames.shape[2])
    tiles = []
    for i in range(n):
        t = cv2.resize(frames[i], (tw, th), interpolation=cv2.INTER_AREA)
        cv2.putText(t, f"{i}", (4, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 0), 2)
        tiles.append(t)
    tiles += [np.zeros_like(tiles[0])] * (-n % cols)
    g = np.concatenate([np.concatenate(tiles[i:i + cols], 1) for i in range(0, len(tiles), cols)], 0)
    if label:
        cv2.putText(g, label, (8, g.shape[0] - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    cv2.imwrite(str(path), cv2.cvtColor(g, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 85])


def zoom_sheet(frames, corridor, path, cols=7, tw=220):
    """Dense crops around the corridor bbox (union over the clip) for the single-body / snap check."""
    ys, xs = np.where(corridor.any(0))
    y0, y1, x0, x1 = ys.min(), ys.max(), xs.min(), xs.max()
    crops = frames[:, y0:y1 + 1, x0:x1 + 1]
    sheet(crops, path, cols, tw)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--shot", required=True)
    ap.add_argument("--bundle", type=Path, required=True)
    ap.add_argument("--run", type=Path, required=True)
    ap.add_argument("--gate", action="store_true")
    ap.add_argument("--label")
    ap.add_argument("--feather", type=float, default=18.0)
    a = ap.parse_args()
    from preserve_morph_background import outside_weight
    s = SHOTS[a.shot]
    with np.load(RENDERS / a.shot / "assets/task.npz") as t:
        src = t["source"]
    with np.load(a.bundle / "regions.npz") as r:
        r2, wide, corridor = r["r2"].astype(bool), r["wide"].astype(bool), r["corridor"].astype(bool)
    raw = read(a.run / "out.mp4")
    n = len(src)
    assert len(raw) == n, (len(raw), n)
    r3 = ~(r2 | wide)
    wgt = np.stack([outside_weight(r3[f], a.feather) for f in range(n)])[..., None]
    fin = np.clip(wgt * src + (1 - wgt) * raw, 0, 255).round().astype(np.uint8)
    lock = [int(x) for x in s["key_frames"].split(",")[-1].split("-")]
    lock = list(range(lock[0], lock[-1] + 1))
    rev = bool(s.get("reverse"))
    if rev:  # human -> animal: the real frames are locked at the START
        lock = sorted(n - 1 - f for f in lock)
    fin[lock] = src[lock]
    write(a.run / "final.mp4", fin)
    write(a.run / "final_halfspeed.mp4", fin, 8)
    sheet(fin, a.run / "sheet.jpg", label=a.label or a.run.name)
    zoom_sheet(fin, corridor, a.run / "zoom.jpg")
    d = np.abs(fin[1:].astype(np.int16) - fin[:-1].astype(np.int16)).mean((1, 2, 3))
    m = corridor[:-1] | corridor[1:]
    dc = [float(np.abs(fin[i + 1].astype(np.int16) - fin[i].astype(np.int16))[m[i]].mean()) for i in range(n - 1)]
    rep = {"lock_frames": lock, "payoff_exact": bool(np.array_equal(fin[lock], src[lock])),
           "seam_corridor_absdiff": {(f"{lock[-1]}->{lock[-1] + 1}" if rev else f"{lock[0] - 1}->{lock[0]}"):
                                     round(dc[lock[-1]] if rev else dc[lock[0] - 1], 2),
                                     "median_other": round(float(np.median(dc)), 2), "max": round(max(dc), 2),
                                     "argmax": int(np.argmax(dc))},
           "frame_absdiff_max": round(float(d.max()), 2)}
    (a.run / "post.json").write_text(json.dumps(rep, indent=1))
    print(json.dumps(rep))
    if a.gate:
        from fb_shots import ANIMAL_TEXT
        animal = ANIMAL_TEXT[s["animal"]][1]
        label = a.label or a.run.name
        tl = s["timing"].split(",")
        if s.get("twoway"):  # human_exit, animal_enter, animal_exit, human_enter
            tl = [tl[1], tl[2]]
        ae, he = int(tl[0]), int(tl[1])
        win, awin = f"{max(0, ae - 4)}:{min(he + 8, n - 1)}", f"0:{ae}"
        if rev:
            win, awin = f"{max(0, n - 1 - he - 8)}:{n - 1 - ae + 4}", f"{n - 1 - ae}:{n - 1}"
        cmd = [sys.executable, str(HERE.parent / "true_morph_gate.py"), "review", "--task", str(RENDERS / a.shot / "assets/task.npz"),
               "--regions", str(a.bundle / "regions.npz"), "--out", str(a.run / "review"), "--animal", animal,
               "--windows", *(["0:" + tl[0], f"{tl[1]}:{lock[0]}"] if s.get("twoway") else [win]),
               "--animal-window", f"{tl[0]}:{tl[1]}" if s.get("twoway") else awin,
               f"{label}={a.run / 'out.mp4'}"]
        with open(a.run / "review.log", "w") as log:
            rc = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT).returncode
        print(json.dumps({"gate_review_rc": rc}))


if __name__ == "__main__":
    main()
