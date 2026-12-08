#!/usr/bin/env python3
"""Write a fb_render.py worker jobs.json: fb_jobs.py --shot S --bundle NAME --seeds 0,1,.. --preset lx2v4 --tag T > jobs.json"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from fb_shots import RENDERS  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--shot", required=True)
ap.add_argument("--bundle", required=True)
ap.add_argument("--seeds", required=True)
ap.add_argument("--preset", default="lx2v4")
ap.add_argument("--tag", default="")
ap.add_argument("--cs", type=float, default=0.85)
ap.add_argument("--size", default="832x480", help="WxH, e.g. 1280x720 (masks/inputs resized by run_vace_anchored)")
a = ap.parse_args()
b = RENDERS / a.shot / "bundles" / a.bundle
print(json.dumps([{"shot": a.shot, "bundle": str(b), "seed": int(s), "preset": a.preset, "cs": a.cs,
                   "size": [int(x) for x in a.size.split("x")],
                   "out_dir": str(RENDERS / a.shot / "runs" / f"{a.preset}_{a.bundle}{a.tag}_s{s}")}
                  for s in a.seeds.split(",")], indent=1))
