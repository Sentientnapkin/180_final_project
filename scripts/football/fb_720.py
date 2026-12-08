#!/usr/bin/env python3
"""720p promotion helpers for the 81-frame football windows.

  fb_720.py src  --shot psu_hl1_81w                 -> renders/<shot>/assets/source_720.npy (+ alignment check vs task.npz)
  fb_720.py post --shot S --bundle DIR --run DIR [--defenders]   -> <run>/final.mp4, final_halfspeed.mp4, sheet.jpg

The 480p windows are a 1248x720 centre crop of the 1280x720 broadcast scaled to 832x480; the 720p source is the same
crop scaled to 1280x720 (2.6% horizontal stretch, like the beach hero). The render (out.mp4, 1280x720, made from the
480p bundle resized by run_vace_anchored) is composited inside the generate corridor (regions r2|wide, upscaled
nearest, feather x1.5) over the REAL 720p source; the payoff key group is the untouched 720p source frame.
--defenders pastes the real tracked defenders (assets/defenders.npz, fb_defenders.py) back with a ~3 px feather.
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
from fb_shots import ROOT, RENDERS, SHOTS  # noqa: E402

W, H = 1280, 720
VF = ("crop=w='min(iw,ih*832/480)':h='min(iw,ih*832/480)*480/832':x='(iw-ow)/2':y='(ih-oh)/2',"
      f"scale={W}:{H}:flags=lanczos,setsar=1,fps=16")


WIN_OVERRIDE = {"cal_hl1": 45.6875}  # cal window moved (fb_shots: 45.6875-50.6875 s)


def window(shot):
    sid = shot.replace("_81w", "")
    for line in (ROOT / "tools/plays_81w.txt").read_text().splitlines():
        p = line.split()
        if p and p[0] == sid:
            return ROOT / "raw/hl" / p[1], WIN_OVERRIDE.get(sid, float(p[5]))
    raise SystemExit(f"{sid} not in tools/plays_81w.txt")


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
    p = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}",
                          "-r", str(fps), "-i", "-", "-c:v", "libx264", "-crf", "14", "-pix_fmt", "yuv420p", str(path)],
                         stdin=subprocess.PIPE)
    p.stdin.write(np.ascontiguousarray(frames).tobytes())
    p.stdin.close()
    p.wait()


def up(m, interp=cv2.INTER_NEAREST):
    return np.stack([cv2.resize(x.astype(np.uint8), (W, H), interpolation=interp) for x in m])


def cmd_src(a):
    src, ws = window(a.shot)
    ws = a.start if a.start is not None else ws
    out = RENDERS / a.shot / "assets/source_720.npy"
    raw = subprocess.run(["ffmpeg", "-v", "error", "-ss", str(ws), "-i", str(src), "-an", "-vf", VF, "-frames:v", "81",
                          "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], capture_output=True, check=True).stdout
    v = np.frombuffer(raw, np.uint8).reshape(-1, H, W, 3)
    with np.load(RENDERS / a.shot / "assets/task.npz") as t:
        s480 = t["source"]
    n = min(len(v), len(s480))
    dn = np.stack([cv2.resize(f, (832, 480), interpolation=cv2.INTER_AREA) for f in v[:n]]).astype(np.float32)
    err = np.abs(dn - s480[:n]).mean((1, 2, 3))
    # off-by-one check: the 720p frame i should match 480p frame i better than i+-1
    sh = {k: float(np.abs(dn[max(0, k):n + min(0, k)] - s480[max(0, -k):n - max(0, k)]).mean()) for k in (-1, 0, 1)}
    np.save(out, v)
    rep = {"frames": len(v), "absdiff_vs_480_mean": round(float(err.mean()), 2), "max": round(float(err.max()), 2),
           "shift_absdiff": {k: round(x, 2) for k, x in sh.items()}}
    print(out, json.dumps(rep))


def cmd_post(a):
    from preserve_morph_background import outside_weight
    s = SHOTS[a.shot]
    src = np.load(RENDERS / a.shot / "assets/source_720.npy")
    with np.load(a.bundle / "regions.npz") as r:
        r2, wide = up(r["r2"].astype(bool)), up(r["wide"].astype(bool))
    raw = read(a.run / "out.mp4")
    if raw.shape[1:3] != (H, W):
        raw = np.stack([cv2.resize(f, (W, H), interpolation=cv2.INTER_LANCZOS4) for f in raw])
    n = len(raw)
    assert len(src) >= n, (len(src), n)
    src = src[:n]
    r3 = ~((r2 | wide) > 0)
    wgt = np.stack([outside_weight(r3[f], a.feather) for f in range(n)])[..., None]
    fin = np.clip(wgt * src + (1 - wgt) * raw, 0, 255).round().astype(np.uint8)
    if a.defenders:
        import fb_defenders
        m, _ = fb_defenders.defender_mask(RENDERS / a.shot, a.f0, a.f1)
        m = up(m)
        for f in range(min(n, len(m))):
            if m[f].any():
                al = cv2.GaussianBlur(m[f].astype(np.float32), (7, 7), 0)[..., None]
                fin[f] = np.clip(al * src[f] + (1 - al) * fin[f], 0, 255).astype(np.uint8)
    lock = [int(x) for x in s["key_frames"].split(",")[-1].split("-")]
    lock = list(range(lock[0], lock[-1] + 1))
    if s.get("reverse"):
        lock = sorted(n - 1 - f for f in lock)
    fin[lock] = src[lock]
    write(a.run / "final.mp4", fin)
    write(a.run / "final_halfspeed.mp4", fin, 8)
    d = np.abs(fin[1:].astype(np.int16) - fin[:-1].astype(np.int16)).mean((1, 2, 3))
    rep = {"size": [W, H], "lock_frames": lock, "frame_absdiff_max": round(float(d.max()), 2),
           "frame_absdiff_argmax": int(d.argmax()), "defenders": bool(a.defenders)}
    (a.run / "post.json").write_text(json.dumps(rep, indent=1))
    print(json.dumps(rep))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=("src", "post"))
    ap.add_argument("--shot", required=True)
    ap.add_argument("--bundle", type=Path)
    ap.add_argument("--run", type=Path)
    ap.add_argument("--feather", type=float, default=27.0)
    ap.add_argument("--defenders", action="store_true")
    ap.add_argument("--start", type=float, help="override the window start (s) in raw/hl")
    ap.add_argument("--f0", type=int, default=10)
    ap.add_argument("--f1", type=int, default=43)
    a = ap.parse_args()
    {"src": cmd_src, "post": cmd_post}[a.cmd](a)


if __name__ == "__main__":
    main()
