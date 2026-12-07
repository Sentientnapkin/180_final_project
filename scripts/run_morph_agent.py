#!/usr/bin/env python3
"""Run a paired, three-turn morph-repair study from frozen task inputs."""

import argparse
from base64 import b64encode
import hashlib
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys

from morph_study_contract import ENDPOINT_LOCKS, FRAMES, SCORED_STEPS

SCRIPTS = Path(__file__).resolve().parent
DEFAULT_STEPS = SCORED_STEPS  # run_vace.py study default
DIRECTIVES = """Improve cross-species transitions by reducing double limbs, detached appendages and seam halos.
Turn 1 uses the default mask. Turn 2 selects one localized patch. Turn 3 may refine or keep the best prior result.
Every patch renders from the original task. Respond with JSON containing action "patch" or "keep"
and "usage" with input and output token counts.
For patch, provide an object "patch" with inclusive frame_range as a string like "10:20" and region, plus optional dilate_px,
wave_speed and mid_lock (also a string like "22:26"). At most one image from the latest turn is available."""


def invoke(program, args, log, request=None, env=None):
    process = subprocess.run(
        [*program, *args], input=json.dumps(request) if request is not None else None,
        capture_output=True, text=True, check=False, env=env,
    )
    with log.open("a", encoding="utf-8") as notes:
        notes.write(process.stderr)
        if process.returncode:
            notes.write(process.stdout)
    if process.returncode:
        raise RuntimeError(f"{program[-1]} failed with exit status {process.returncode}")
    return json.loads(process.stdout)


def image_data(path):
    return "data:image/jpeg;base64," + b64encode(Path(path).read_bytes()).decode("ascii")


def checked_range(value):
    if not isinstance(value, str) or not re.fullmatch(r"[0-9]{1,2}:[0-9]{1,2}", value):
        raise ValueError("expected inclusive frame range")
    start, end = map(int, value.split(":"))
    if not 0 <= start <= end < FRAMES:
        raise ValueError("frame range outside study clip")


def patch_flags(patch):
    if not {"frame_range", "region"} <= patch.keys():
        raise ValueError("a localized patch requires a frame range and a region")
    if set(patch) - {"frame_range", "region", "dilate_px", "wave_speed", "mid_lock"}:
        raise ValueError("unknown patch parameter")
    if patch["region"] not in ("all", "limbs", "torso", "head"):
        raise ValueError("unknown patch region")
    checked_range(patch["frame_range"])
    if "mid_lock" in patch:
        checked_range(patch["mid_lock"])
        first, last = map(int, patch["mid_lock"].split(":"))
        if first <= ENDPOINT_LOCKS[0][1] or last >= ENDPOINT_LOCKS[1][0]:
            raise ValueError("mid_lock must not overlap the endpoint locks")
    if "dilate_px" in patch and not re.fullmatch(r"[0-9]+", str(patch["dilate_px"])):
        raise ValueError("dilate_px must be a nonnegative integer")
    if "wave_speed" in patch:
        try:
            speed = float(patch["wave_speed"])
        except (TypeError, ValueError) as exc:
            raise ValueError("wave_speed must be a nonnegative finite number") from exc
        if not math.isfinite(speed) or speed < 0:
            raise ValueError("wave_speed must be a nonnegative finite number")
    return [word for key, value in patch.items() for word in (f"--{key}", str(value))]


MANIFEST_NAME = "run_manifest.json"
MANIFEST_KEYS = ("task", "seed", "skill_sha256", "steps", "teacache")
OUTPUT_PATTERNS = ("trajectory.json", "turn*.npz", "turn*.mp4", "agent.log")


def expected_manifest(args):
    return {
        "task": args.task,
        "seed": args.seed,
        "skill_sha256": hashlib.sha256(args.skill.read_bytes()).hexdigest(),
        "steps": args.steps if args.steps is not None else DEFAULT_STEPS,
        "teacache": not args.no_teacache,
    }


def guard_out_dir(args):
    """Refuse to resume or overwrite an output directory made with different inputs."""
    manifest_path = args.out_dir / MANIFEST_NAME
    expected = expected_manifest(args)
    if manifest_path.exists():
        saved = json.loads(manifest_path.read_text())
        diffs = [
            f"{key}: saved={saved.get(key)!r} requested={expected[key]!r}"
            for key in MANIFEST_KEYS if saved.get(key) != expected[key]
        ]
        if diffs:
            raise SystemExit(
                f"error: {manifest_path} does not match this run; refusing to resume.\n  "
                + "\n  ".join(diffs)
                + "\nUse a new --out_dir for a changed task, seed, skill, steps or teacache setting."
            )
        return
    existing = [
        path for pattern in OUTPUT_PATTERNS for path in args.out_dir.rglob(pattern)
    ] if args.out_dir.exists() else []
    if existing and not args.adopt_existing:
        raise SystemExit(
            f"error: {args.out_dir} already holds outputs (e.g. {existing[0]}) but no {MANIFEST_NAME}; "
            "refusing to resume or overwrite an unverified experiment. Use a new --out_dir, or pass "
            "--adopt_existing if you have checked these outputs match the requested task, seed and skill."
        )
    args.out_dir.mkdir(parents=True, exist_ok=True)
    tmp = manifest_path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps({**expected, "skill": str(args.skill)}, indent=2) + "\n")
    tmp.replace(manifest_path)


def run_arm(args, system, out_dir):
    out_dir.mkdir(parents=True, exist_ok=True)
    log = out_dir / "agent.log"
    summary_path = out_dir / "trajectory.json"
    trajectory = json.loads(summary_path.read_text())["turns"] if summary_path.exists() else []
    patch = {}
    eligible = [r for r in trajectory if "evaluation" in r and all(r["evaluation"]["gates"].values())]
    best = max(eligible, key=lambda r: r["evaluation"]["s_quant"], default=None)
    for turn in range(len(trajectory) + 1, 4):
        usage = {}
        if turn > 1:
            evaluation = trajectory[-1]["evaluation"]
            visible = evaluation["gates"]["fmt"] and evaluation["gates"]["mid"]
            observations = [
                {
                    "turn": record["turn"], "patch": record["patch"],
                    "gates": record["evaluation"]["gates"],
                    "max_jump_f": record["evaluation"]["max_jump_f"],
                    "s_quant": record["evaluation"]["s_quant"],
                }
                for record in trajectory
            ]
            request = {
                "system": system, "turn": turn, "task": args.task,
                "observations": observations,
                "images": [image_data(evaluation["grid"])] if visible else [],
            }
            for attempt in range(3):
                reply = invoke(
                    [sys.executable, str(args.policy)], [], log, request,
                    env={**os.environ, "CUDA_VISIBLE_DEVICES": str(args.gpu)},
                )
                for key, value in reply["usage"].items():
                    if key in ("input_tokens", "output_tokens", "total_tokens"):
                        usage[key] = usage.get(key, 0) + value
                    else:
                        usage[key] = value
                usage["attempts"] = attempt + 1
                if reply.get("action") == "keep" and turn == 3:
                    break
                try:
                    if reply.get("action") != "patch" or not isinstance(reply.get("patch"), dict):
                        raise ValueError("expected a patch object")
                    patch = reply["patch"]
                    for key in ("frame_range", "mid_lock"):
                        value = patch.get(key)
                        if isinstance(value, list) and len(value) == 2 and all(type(x) is int for x in value):
                            patch[key] = f"{value[0]}:{value[1]}"
                    patch_flags(patch)
                    break
                except ValueError as exc:
                    with log.open("a", encoding="utf-8") as notes:
                        notes.write(f"Invalid policy response: {reply!r}; {exc}\n")
                    request["validation_error"] = str(exc) + "; allowed patch keys: frame_range, region, dilate_px, wave_speed, mid_lock. Return a corrected response."
            else:
                raise ValueError("policy failed to provide a valid patch after three attempts")
            if reply["action"] == "keep" and turn == 3:
                trajectory.append({"turn": turn, "action": "keep", "usage": usage})
                break
            if reply["action"] != "patch":
                raise ValueError("expected a patch")
            patch = reply["patch"]

        bundle = out_dir / f"turn{turn}.npz"
        output = out_dir / f"turn{turn}.mp4"
        edit_args = ["--task", args.task, "--out_bundle", str(bundle), "--seed", str(args.seed)]
        if patch:
            edit_args.extend(patch_flags(patch))
        invoke([sys.executable, str(SCRIPTS / "edit_mask.py")], edit_args, log)
        render_args = [
            "--bundle", str(bundle), "--out_mp4", str(output), "--gpu", str(args.gpu),
            "--seed", str(args.seed), "--no-teacache" if args.no_teacache else "--teacache",
        ]
        if args.steps is not None:
            render_args.extend(["--steps", str(args.steps)])
        render = invoke([sys.executable, str(SCRIPTS / "run_vace.py")], render_args, log)
        evaluation = invoke([sys.executable, str(SCRIPTS / "eval_clip.py")], [
            "--mp4", str(output), "--task", args.task, "--out_dir", str(out_dir),
        ], log, env={**os.environ, "CUDA_VISIBLE_DEVICES": str(args.gpu)})
        record = {"turn": turn, "patch": patch, "render": render, "evaluation": evaluation, "usage": usage}
        trajectory.append(record)

        if all(evaluation["gates"].values()):
            if best is None or evaluation["s_quant"] > best["evaluation"]["s_quant"]:
                best = record
        summary_path.write_text(json.dumps({"turns": trajectory, "best": best}, indent=2) + "\n")
    summary_path.write_text(json.dumps({"turns": trajectory, "best": best}, indent=2) + "\n")
    return best


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", required=True)
    parser.add_argument("--gpu", required=True, type=int, choices=range(8))
    parser.add_argument("--seed", required=True, type=int)
    parser.add_argument("--out_dir", required=True, type=Path)
    parser.add_argument("--policy", required=True, type=Path, help="Executable accepting policy JSON on stdin.")
    parser.add_argument("--skill", type=Path, default=Path("skills/morph_repair/SKILL.md"))
    parser.add_argument("--steps", type=int, default=None,
                        help=f"Render steps passed to run_vace.py (default: run_vace default, {DEFAULT_STEPS}).")
    parser.add_argument("--no_teacache", action="store_true", help="Render without TeaCache (default: TeaCache on).")
    parser.add_argument("--adopt_existing", action="store_true",
                        help=f"Write {MANIFEST_NAME} into an existing pre-manifest output directory and resume it.")
    args = parser.parse_args()
    args.policy = args.policy.resolve()
    skill = args.skill.read_text(encoding="utf-8")
    import tiktoken

    if len(skill.splitlines()) >= 120 or len(tiktoken.get_encoding("o200k_base").encode(skill)) >= 1200:
        parser.error("the dev-frozen skill must be shorter than 120 lines and 1,200 tokens")
    system = DIRECTIVES + "\n\n" + "\n".join(
        subprocess.check_output([sys.executable, str(SCRIPTS / script), "--help"], text=True)
        for script in ("edit_mask.py", "run_vace.py", "eval_clip.py")
    )

    guard_out_dir(args)
    results = {}
    for arm, prompt in (("no_skill", system), ("with_skill", system + "\n\n" + skill)):
        results[arm] = run_arm(args, prompt, args.out_dir / arm)
    print(json.dumps({arm: result["turn"] if result else None for arm, result in results.items()}))


if __name__ == "__main__":
    main()
