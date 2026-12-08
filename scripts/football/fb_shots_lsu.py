#!/usr/bin/env python3
"""LSU two-subject bonus shot (candidates/lsu2_1: Ja'Marr Chase vs Trevon Diggs, LSU at Alabama 2019).

Two single-subject one-way ANIMAL -> HUMAN sub-shots on the SAME 81 f window (lsu2_1_81w), composited by fb_layer.py:
  lsu2_A: Chase (#1, white) is the carrier -> TIGER;   Diggs is an "other" (stays real in this layer)
  lsu2_B: Diggs (#7, crimson) is the carrier -> ELEPHANT (wide footprint); Chase is an "other"
Both run right; they overlap ~f24-42 and again at the catch (f68-80). The animals hold through ~f28, the transition
runs f28-66 (J3 "late", plate-fill 28..62), and f72-80 (the catch at ~f74) are locked to the real frames.

Registered by a one-line import at the end of fb_shots.py.  Asset helper (SAM 2 + footprint, GPU):
  source scripts/env_gpu.sh G; $RT football/fb_shots_lsu.py assets --shot lsu2_A
"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from fb_shots import ANIMAL_TEXT, RENDERS, ROOT, SHOTS, SIDE_R, ow_shot  # noqa: E402

ANIMAL_TEXT.setdefault("elephant", (
    "a photorealistic African elephant with wrinkled grey skin, large ears, a long trunk and short ivory tusks",
    "elephant", "wrinkled grey"))
# fb_assets footprint (height, length, extra top) in carrier heights: WIDE for the elephant's bulk
ELEPHANT_BOX = (1.0, 1.8, 0.12)

SOURCE = ROOT / "candidates" / "lsu2_1_81w.mp4"
CATCH_LOCK = (72, 80)  # real frames (the catch at ~f74) locked in both layers and exact in the composite
SCENE = ("a sunny college football field with green turf, white yard lines, a crimson SEC logo and a crimson "
         "sideline crowd")
LSU_COMMON = dict(idx=(0, 12, 36, 52, 64, 80), key_frames="0-4,12,36,52,64,72-80",
                  pipe_timing="28,66", pipe_pf=(28, 62), pipe_j3="late", pair="lsu2_1", catch_lock=CATCH_LOCK)
SHOTS.update({
    "lsu2_A": ow_shot("tiger", "LSU", "a white number 1 jersey with purple and gold numbers, gold football pants and "
                      "a gold helmet", SIDE_R, SCENE, "right", **LSU_COMMON),
    "lsu2_B": ow_shot("elephant", "Alabama", "a crimson number 7 jersey with white numbers, white football pants and "
                      "a crimson helmet", SIDE_R, SCENE, "right", **LSU_COMMON),
})

# SAM 2 prompts at f0 (832x480): Chase left (helmet ~290,105), Diggs right (helmet ~485,105); a third player top-left;
# the referee enters bottom-right ~f16.
_CHASE = {"frame": 0, "points": [[292, 108], [270, 160], [262, 210], [235, 265]], "labels": [1, 1, 1, 1],
          "box": [185, 85, 322, 310]}
_DIGGS = {"frame": 0, "points": [[485, 108], [520, 160], [512, 220], [528, 270]], "labels": [1, 1, 1, 1],
          "box": [458, 85, 575, 297]}
_REST = [{"obj": "o_top", "frame": 0, "points": [[215, 40], [220, 90]], "labels": [1, 1], "box": [168, 0, 268, 140]},
         {"obj": "o_far", "frame": 0, "points": [[80, 20]], "labels": [1], "box": [45, 0, 110, 60]},
         {"obj": "ref", "frame": 16, "points": [[735, 430]], "labels": [1], "box": [690, 370, 790, 480]}]


def prompts(shot):
    run, oth = (_CHASE, _DIGGS) if shot == "lsu2_A" else (_DIGGS, _CHASE)
    return [{"obj": "runner", **run}, {"obj": "o_pair", **oth}, *_REST]


def cmd_assets(shot, pad):
    import fb_assets
    fb_assets.ANIMALS.setdefault("elephant", ELEPHANT_BOX)
    link = fb_assets.CAND / f"{shot}.mp4"  # fb_assets reads candidates/<shot>.mp4
    if not link.exists():
        link.symlink_to(SOURCE.name)
    out = RENDERS / shot / "assets"
    out.mkdir(parents=True, exist_ok=True)
    (out / "prompts.json").write_text(json.dumps(prompts(shot), indent=1))
    sys.argv = ["fb_assets.py", "--shot", shot, "--animal", SHOTS[shot]["animal"], "--prompts", str(out / "prompts.json"),
                "--out", str(out), "--bug-rows", "40", "--shadow", "--pad", str(pad)]
    fb_assets.main()


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["assets"])
    ap.add_argument("--shot", required=True, choices=["lsu2_A", "lsu2_B"])
    ap.add_argument("--pad", type=int, default=None, help="footprint dilation (default 24 tiger / 34 elephant)")
    a = ap.parse_args()
    cmd_assets(a.shot, a.pad or (34 if a.shot == "lsu2_B" else 24))
