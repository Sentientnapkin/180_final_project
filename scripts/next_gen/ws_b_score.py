#!/usr/bin/env python3
"""Workstream B: score the factorial renders with the eval bench (strict schema + single_body + LPIPS-T + R3), exactly
as credibility.py Step 1 scores the beach 720p audit / football finals (same schedules, references, 720p tasks built by
credibility.make_task_720), and build hand-check montages + half-speed mp4s.

  cd scripts; $RT -m next_gen.ws_b_score score --device cuda [--wait N]   -> ws_b/scores.json
  $RT -m next_gen.ws_b_score sheets                                      -> ws_b/sheets/<shot>_<cell>.jpg
  $RT -m next_gen.ws_b_score halfspeed --runs name,name                  -> runs/<name>/out_halfspeed.mp4, strip.jpg
"""
import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from eval_bench import credibility as cr  # noqa: E402
from eval_bench.common import read_clip  # noqa: E402

WS = Path("/data/backups/rganapa/Sebastian/morph_runs/next_gen_opt/phase1_mechanisms/ws_b")
UW = cr.SHOTS["uw"]
FRAMES = {"beach": (8, 12, 16, 20, 24, 28, 32, 36, 40, 44), "uwh": (24, 32, 38, 44, 50, 56, 62, 68, 74, 80)}


def run_meta(name):
    shot, cell, seed = name.rsplit("_", 2)
    return shot, cell, int(seed[1:])


def task_for(shot, res):
    if shot == "beach":
        if res == "480":
            return cr.BEACH_TASK, [str(cr.BEACH_REF)], "lion", cr.BEACH_SCHED, True
        t = cr.make_task_720(cr.BEACH_TASK, WS / "tasks/beach49_720_upscaled.npz", None, "lion")
        return t, [str(cr.BEACH_REF)], "lion", cr.BEACH_SCHED, True
    d = cr.FB / UW["dir"] / "assets"
    ref = [f"{cr.FB / UW['dir'] / 'keyframes/k0.png'}@80"]
    t = d / "task.npz" if res == "480" else cr.make_task_720(d / "task.npz", WS / "tasks/uwh_720.npz",
                                                             d / "source_720.npy", UW["animal"])
    return t, ref, UW["animal"], cr.shot_schedule(UW), False


def cmd_score(a):
    from eval_bench.common import Models
    from eval_bench.score import TaskCtx, score_clip
    models = Models(a.device)
    dst = WS / "scores.json"
    res = json.loads(dst.read_text()) if dst.exists() else {}
    ctxs = {}
    idle = 0
    while True:
        todo = [p.parent for p in sorted((WS / "runs").glob("*/out.mp4")) if p.parent.name not in res]
        if not todo:
            if idle >= a.wait:
                break
            time.sleep(30)
            idle += 1
            continue
        idle = 0
        for d in todo:
            shot, cell, seed = run_meta(d.name)
            res_tag = "480" if cell.endswith("480") else "720"
            key = (shot, res_tag)
            if key not in ctxs:
                task, refs, animal, sched, rr = task_for(shot, res_tag)
                ctxs[key] = (TaskCtx(task, refs, models, animal=animal), sched, rr, str(task))
            ctx, sched, rr, task = ctxs[key]
            try:
                r = score_clip(d / "out.mp4", ctx, sched)
            except Exception as e:  # noqa: BLE001
                print(d.name, "score error", e, flush=True)
                continue
            sm = cr.summarize(r, rr)
            res[d.name] = {"shot": shot, "cell": cell, "seed": seed, "res": res_tag, "task": task, "schedule": sched,
                           "summary": sm, "single_body": r.get("single_body")}
            dst.write_text(json.dumps(res, indent=1, default=str))
            print(d.name, "pass", sm["pass_strict"], sm["failed_strict"], "1body", sm["single_body_flag"], flush=True)


def tile_row(clip, frames, th=150):
    fr, _ = read_clip(clip, size=(int(th * 832 / 480), th))
    return np.concatenate([fr[min(t, len(fr) - 1)] for t in frames], 1)


def bar(text, w, h=22):
    b = np.full((h, w, 3), 255, np.uint8)
    cv2.putText(b, text, (6, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1, cv2.LINE_AA)
    return b


def cmd_sheets(a):
    (WS / "sheets").mkdir(exist_ok=True)
    runs = sorted(p.parent for p in (WS / "runs").glob("*/out.mp4"))
    groups = {}
    for d in runs:
        shot, cell, seed = run_meta(d.name)
        groups.setdefault((shot, seed), []).append((cell, d))
    order = ["c480", "A", "B", "C", "D", "E", "B480"]
    for (shot, seed), items in sorted(groups.items()):
        items.sort(key=lambda x: order.index(x[0]) if x[0] in order else 99)
        rows = []
        for cell, d in items:
            row = tile_row(d / "out.mp4", FRAMES[shot], a.th)
            rows.append(np.concatenate([bar(f"{shot} s{seed} {cell}   frames {FRAMES[shot]}", row.shape[1]), row], 0))
        out = WS / "sheets" / f"{shot}_s{seed}.jpg"
        cv2.imwrite(str(out), cv2.cvtColor(np.concatenate(rows, 0), cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 88])
        print(out)


DENSE = {"beach": (range(10, 42, 2), (150, 60, 660, 470)), "uwh": (range(20, 68, 3), (0, 90, 470, 470))}


def cmd_dense(a):
    """Hand-check sheets: one per shot x cell, rows = seeds, columns = the transition window every 2-3 frames,
    cropped (480p coordinates) to the actor."""
    (WS / "sheets").mkdir(exist_ok=True)
    runs = sorted(p.parent for p in (WS / "runs").glob("*/out.mp4"))
    groups = {}
    for d in runs:
        shot, cell, seed = run_meta(d.name)
        groups.setdefault((shot, cell), []).append((seed, d))
    for (shot, cell), items in sorted(groups.items()):
        frames, (x0, y0, x1, y1) = DENSE[shot]
        rows = []
        for seed, d in sorted(items):
            fr, _ = read_clip(d / "out.mp4", size=(832, 480))
            tiles = [cv2.resize(fr[min(t, len(fr) - 1)][y0:y1, x0:x1], None, fx=a.scale, fy=a.scale,
                                interpolation=cv2.INTER_AREA) for t in frames]
            row = np.concatenate(tiles, 1)
            rows.append(np.concatenate([bar(f"{shot} {cell} s{seed}  frames {list(frames)}", row.shape[1]), row], 0))
        out = WS / "sheets" / f"dense_{shot}_{cell}.jpg"
        cv2.imwrite(str(out), cv2.cvtColor(np.concatenate(rows, 0), cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 88])
        print(out)


def cmd_halfspeed(a):
    for name in a.runs.split(","):
        d = WS / "runs" / name
        shot, _, _ = run_meta(name)
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(d / "out.mp4"), "-filter:v", "setpts=2.0*PTS",
                        "-c:v", "libx264", "-crf", "16", "-pix_fmt", "yuv420p", str(d / "out_halfspeed.mp4")], check=True)
        row = tile_row(d / "out.mp4", FRAMES[shot], 240)
        cv2.imwrite(str(d / "strip.jpg"), cv2.cvtColor(np.concatenate([bar(name, row.shape[1]), row], 0),
                                                       cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 90])
        print(d)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=("score", "sheets", "dense", "halfspeed"))
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--wait", type=int, default=0, help="idle 30 s polls before exiting (score)")
    ap.add_argument("--th", type=int, default=150)
    ap.add_argument("--runs", default="")
    ap.add_argument("--scale", type=float, default=0.32)
    a = ap.parse_args()
    {"score": cmd_score, "sheets": cmd_sheets, "dense": cmd_dense, "halfspeed": cmd_halfspeed}[a.cmd](a)


if __name__ == "__main__":
    main()
