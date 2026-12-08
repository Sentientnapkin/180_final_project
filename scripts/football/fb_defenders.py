#!/usr/bin/env python3
"""Keep real defenders real: SAM 2 tracks extra defenders the shot's `other` mask missed, then (a) locks them in a
bundle (mask=0, video=source) and (b) composites the real defender back over a finished render (2 px feather) where
the defender is in front of / beside the generated mascot. Pixels of the real carrier are never touched.

  fb_defenders.py track  --shot tex_hl1_81w --prompts defenders.json [--f0 10 --f1 43]   -> assets/defenders.npz
  fb_defenders.py lock   --shot tex_hl1_81w --src b6 --dst b7                               -> bundles/b7
  fb_defenders.py paste  --shot tex_hl1_81w --run runs/<name>                               -> <run>/final_def.mp4

defenders.json: stage1 Prompt list, obj "defender" (several frames allowed, box + points).
"""
import argparse
import shutil
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE.parent.parent))
from fb_shots import RENDERS, SHOTS  # noqa: E402


def defender_mask(d, f0, f1):
    with np.load(d / "assets/defenders.npz") as z:
        m = z["defender"].copy()
    m[:f0] = False
    m[f1:] = False
    with np.load(d / "assets/task.npz") as t:
        runner, source = t["runner"], t["source"]
    m &= ~runner
    return m, source


def cmd_track(a, d):
    from morph.stage1 import SAM2VideoSegmenter, load_prompts
    with np.load(d / "assets/task.npz") as t:
        src = t["source"]
    seg = SAM2VideoSegmenter("facebook/sam2.1-hiera-large")
    masks = seg.segment(src, load_prompts(a.prompts), exclusive_parts=False)
    m = masks["defender"]
    m[:a.f0] = False
    m[a.f1:] = False
    np.savez_compressed(d / "assets/defenders.npz", defender=m)
    print("defender px per 4th frame:", m.sum((1, 2))[a.f0:a.f1:4].tolist())
    sh = d / "sheets"
    sh.mkdir(exist_ok=True)
    tiles = []
    for f in range(a.f0, a.f1, max(1, (a.f1 - a.f0) // 8)):
        s = src[f].copy()
        cs, _ = cv2.findContours(m[f].astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        cv2.drawContours(s, cs, -1, (255, 255, 0), 2)
        cv2.putText(s, str(f), (8, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 0), 2)
        tiles.append(cv2.resize(s, (s.shape[1] // 2, s.shape[0] // 2)))
    while len(tiles) % 3:
        tiles.append(np.zeros_like(tiles[0]))
    rows = [np.hstack(tiles[i:i + 3]) for i in range(0, len(tiles), 3)]
    cv2.imwrite(str(sh / "defenders_track.jpg"), np.vstack(rows)[:, :, ::-1])


def cmd_lock(a, d):
    from morph_study_bundle import write_npz
    m, source = defender_mask(d, a.f0, a.f1)
    m = np.stack([cv2.dilate(x.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool) for x in m])
    with np.load(d / "assets/task.npz") as t:
        m &= ~t["runner"]
    src, dst = d / "bundles" / a.src, d / "bundles" / a.dst
    if dst.exists():
        shutil.rmtree(dst)
    shutil.copytree(src, dst)
    with np.load(dst / "bundle.npz") as b:
        bd = {k: b[k] for k in b.files}
    if SHOTS[a.shot].get("reverse"):
        sys.exit("lock: reverse shots not supported (bundle is stored forward; check orientation first)")
    hit = m & (bd["mask"] > 127)
    bd["video"][hit] = source[hit]
    bd["mask"][hit] = 0
    write_npz(dst / "bundle.npz", **bd)
    print("locked defender px per 4th frame:", hit.sum((1, 2))[a.f0:a.f1:4].tolist())


def read_video(p):
    cap = cv2.VideoCapture(str(p))
    out = []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        out.append(f[:, :, ::-1])
    return np.stack(out)


def cmd_paste(a, d):
    m, source = defender_mask(d, a.f0, a.f1)
    run = Path(a.run) if Path(a.run).is_absolute() else d / a.run
    v = read_video(run / "final.mp4")
    n = min(len(v), len(m))
    for f in range(n):
        if not m[f].any():
            continue
        al = cv2.GaussianBlur(m[f].astype(np.float32), (5, 5), 0)[..., None]  # ~2 px feather
        v[f] = np.clip(al * source[f] + (1 - al) * v[f], 0, 255).astype(np.uint8)
    out = run / "final_def.mp4"
    h, w = v.shape[1:3]
    p = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}",
                          "-r", "16", "-i", "-", "-c:v", "libx264", "-crf", "14", "-pix_fmt", "yuv420p", str(out)],
                         stdin=subprocess.PIPE)
    p.stdin.write(np.ascontiguousarray(v).tobytes())
    p.stdin.close()
    p.wait()
    print(out)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=("track", "lock", "paste"))
    ap.add_argument("--shot", required=True)
    ap.add_argument("--prompts")
    ap.add_argument("--src")
    ap.add_argument("--dst")
    ap.add_argument("--run")
    ap.add_argument("--f0", type=int, default=10)
    ap.add_argument("--f1", type=int, default=43)
    a = ap.parse_args()
    d = RENDERS / a.shot
    {"track": cmd_track, "lock": cmd_lock, "paste": cmd_paste}[a.cmd](a, d)


if __name__ == "__main__":
    main()
