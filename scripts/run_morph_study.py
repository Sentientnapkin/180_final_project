#!/usr/bin/env python3
"""Run the dev baselines, or run the full study after freezing the dev skill."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
import os
from pathlib import Path
from queue import Empty, Queue
import subprocess
import sys

SCRIPTS = Path(__file__).resolve().parent
ROOT = SCRIPTS.parent
BASELINES = ("geodesic", "keyframe_vace", "stitched_flf2v")


def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def invoke(script, args, log, gpu=None):
    env = os.environ.copy()
    if gpu is not None:
        env["CUDA_VISIBLE_DEVICES"] = str(gpu)
        env["MORPH_POLICY_GPU"] = str(gpu)
    process = subprocess.run(
        [sys.executable, str(SCRIPTS / script), *map(str, args)],
        capture_output=True, text=True, check=False, env=env,
    )
    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open("a", encoding="utf-8") as output:
        output.write(process.stdout)
        output.write(process.stderr)
    if process.returncode:
        raise RuntimeError(f"{script} failed. See {log}")
    return json.loads(process.stdout)


def validate_manifest(tasks, split):
    dev = [task for task in tasks if task["split"] == "dev"]
    held_out = [task for task in tasks if task["split"] == "held_out"]
    if len(dev) != 1 or (split == "all" and (len(held_out) != 4 or len(tasks) != 5)):
        raise ValueError("expected one dev task and four held-out tasks")
    selected = tasks if split == "all" else dev
    ids = [item["task"] for item in selected]
    if len(ids) != len(set(ids)):
        raise ValueError("task IDs must be unique")
    for item in selected:
        task = item["task"]
        if not task or any(not (c.isascii() and (c.isalnum() or c in "-_")) for c in task):
            raise ValueError(f"invalid task ID: {task!r}")
        location = ROOT / "data" / "study" / task
        if not (location / "task.npz").is_file() or not (location / "geodesic.mp4").is_file():
            raise ValueError(f"missing task.npz or geodesic.mp4 for {task}")
        if type(item["seed"]) is not int or item["seed"] < 0:
            raise ValueError(f"invalid seed for {task}")
    return selected


def prepare_jobs(tasks, out_dir):
    jobs = []
    for item in tasks:
        task = item["task"]
        seed = item["seed"]
        path = out_dir / task
        original = path / "default.npz"
        keyframes = path / "keyframes.npz"
        log = path / "baseline.log"
        invoke("edit_mask.py", ["--task", task, "--out_bundle", original, "--seed", seed], log)
        invoke("make_morph_keyframe_bundle.py", ["--bundle", original, "--out_bundle", keyframes], log)
        jobs.extend([
            {"mode": "vace", "bundle": str(keyframes), "out_mp4": str(path / "keyframe_vace.mp4"), "seed": seed},
            {"mode": "flf2v", "bundle": str(original), "out_mp4": str(path / "stitched_flf2v.mp4"), "seed": seed},
        ])
    return jobs


def baseline_rows(tasks, out_dir, gpu):
    rows = []
    for item in tasks:
        task = item["task"]
        path = out_dir / task
        row = {"task": task, "split": item["split"]}
        for baseline in BASELINES:
            video = ROOT / "data" / "study" / task / "geodesic.mp4" if baseline == "geodesic" else path / f"{baseline}.mp4"
            invoke("eval_clip.py", ["--mp4", video, "--task", task, "--out_dir", path], path / "baseline.log", gpu)
            row[baseline] = str(path / f"{baseline}_eval.json")
        rows.append(row)
    return rows


def agent_rows(tasks, rows, out_dir, gpus, policy, skill):
    queue = Queue()
    for task, row in zip(tasks, rows):
        queue.put((task, row))

    def worker(gpu):
        while True:
            try:
                item, row = queue.get_nowait()
            except Empty:
                return
            path = out_dir / item["task"]
            agents = path / "agents"
            invoke("run_morph_agent.py", [
                "--task", item["task"], "--gpu", gpu, "--seed", item["seed"], "--out_dir", agents,
                "--policy", policy, "--skill", skill,
            ], path / "agent.log", gpu)
            for arm in ("no_skill", "with_skill"):
                row[arm] = str(agents / arm / "trajectory.json")

    with ThreadPoolExecutor(max_workers=len(gpus)) as executor:
        list(executor.map(worker, gpus))


def tournament_rows(rows):
    judged = []
    excluded = []
    for row in rows:
        scalars = [json.loads(Path(row[name]).read_text(encoding="utf-8")) for name in BASELINES]
        available = [score for score in scalars if score["gates"]["fmt"] and score["grid"]]
        item = {"task": row["task"], "split": row["split"]}
        if available:
            baseline = max(available, key=lambda score: (all(score["gates"].values()), score["s_quant"]))
            item["baseline"] = baseline["grid"]
        for arm in ("no_skill", "with_skill"):
            record = json.loads(Path(row[arm]).read_text(encoding="utf-8"))
            if record["best"] is not None:
                item[arm] = record["best"]["evaluation"]["grid"]
        if {"baseline", "no_skill", "with_skill"} <= item.keys():
            judged.append(item)
        else:
            excluded.append(item["task"])
    return judged, excluded


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--out_dir", required=True, type=Path)
    parser.add_argument("--phase", choices=("dev", "all"), default="dev")
    parser.add_argument("--gpus", nargs="+", type=int, choices=range(8), default=list(range(8)))
    parser.add_argument("--policy", type=Path)
    parser.add_argument("--judge", type=Path)
    parser.add_argument("--skill", type=Path, default=ROOT / "skills" / "morph_repair" / "SKILL.md")
    args = parser.parse_args()
    if len(set(args.gpus)) != len(args.gpus):
        parser.error("duplicate GPUs")
    out = args.out_dir.resolve()
    if args.phase == "all":
        if not (args.policy and args.skill.is_file()):
            parser.error("full study requires a policy executable and dev-frozen skill")
        if not (out / "dev_baselines.json").is_file():
            parser.error("run dev baselines before running the full study")

    raw = json.loads(args.manifest.read_text(encoding="utf-8"))
    try:
        tasks = validate_manifest(raw, args.phase)
    except (KeyError, TypeError, ValueError) as exc:
        parser.error(str(exc))

    if args.phase == "all":
        frozen = {"skill_sha256": sha256(args.skill.read_bytes()).hexdigest(), "tasks": raw}
        freeze_file = out / "study_freeze.json"
        if freeze_file.is_file() and json.loads(freeze_file.read_text(encoding="utf-8")) != frozen:
            parser.error("skill or manifest changed since the study was frozen")
        write_json(freeze_file, frozen)

    jobs = out / "render_jobs.json"
    write_json(jobs, prepare_jobs(tasks, out))
    invoke("dispatch_morph_renders.py", ["--jobs", jobs, "--gpus", *args.gpus], out / "dispatch.log")
    rows = baseline_rows(tasks, out, args.gpus[0])
    if args.phase == "dev":
        write_json(out / "dev_baselines.json", rows)
        print(json.dumps({"phase": "dev", "tasks": len(rows), "out": str(out)}))
        return

    agent_rows(tasks, rows, out, args.gpus, args.policy.resolve(), args.skill.resolve())
    measured = out / "results.json"
    write_json(measured, rows)
    judged, excluded = tournament_rows(rows)
    tournament = out / "tournament.json"
    if judged:
        tournament_manifest = out / "tournament_tasks.json"
        write_json(tournament_manifest, judged)
        invoke("run_morph_tournament.py", [
            "--tasks", tournament_manifest, "--policy", (args.judge or args.policy).resolve(),
            "--seed", 0, "--out", tournament,
        ], out / "tournament.log", args.gpus[0])
    write_json(out / "tournament_exclusions.json", excluded)
    invocation = ["--tasks", measured, "--out", out / "report.md"]
    if judged:
        invocation.extend(["--tournament", tournament])
    invoke("summarize_morph_study.py", invocation, out / "report.log")
    print(json.dumps({"phase": "all", "tasks": len(rows), "judged": len(judged), "out": str(out)}))


if __name__ == "__main__":
    main()
