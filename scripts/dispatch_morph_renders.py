#!/usr/bin/env python3
"""Dispatch a batch of independent study renders with one worker per GPU."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
from queue import Empty, Queue
import subprocess
import sys

RUNNERS = {"vace": "run_vace.py", "flf2v": "run_flf2v.py"}


def run_job(job, gpu):
    script = Path(__file__).with_name(RUNNERS[job["mode"]])
    cmd = [
        sys.executable, str(script), "--bundle", job["bundle"], "--out_mp4", job["out_mp4"],
        "--gpu", str(gpu), "--seed", str(job["seed"]),
    ]
    if job.get("smoke"):
        cmd.extend(["--cfg", "1.0", "--steps", "4"])
    else:
        cmd.append("--teacache")
    process = subprocess.run(cmd, capture_output=True, text=True, check=False)
    try:
        response = json.loads(process.stdout)
        if not isinstance(response, dict):
            raise ValueError("JSON response must be an object")
    except ValueError:
        response = {"error": "invalid_renderer_response"}
        # Retain diagnostics without sending raw renderer output to the coordinator.
        with Path(job["out_mp4"] + ".dispatch.log").open("w", encoding="utf-8") as log:
            log.write(process.stdout)
            log.write(process.stderr)
    return {**response, "gpu": gpu, "exit_code": process.returncode}


def worker(queue, gpu):
    completed = []
    while True:
        try:
            job = queue.get_nowait()
        except Empty:
            return completed
        path = Path(job["out_mp4"])
        path.parent.mkdir(parents=True, exist_ok=True)
        result = run_job(job, gpu)
        result_path = path.with_suffix(path.suffix + ".json")
        temporary = result_path.with_suffix(".json.tmp")
        temporary.write_text(json.dumps({**result, "job": job}) + "\n", encoding="utf-8")
        temporary.replace(result_path)
        completed.append(result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", type=Path, required=True, help="JSON array of render jobs.")
    parser.add_argument("--gpus", nargs="+", type=int, choices=range(8), default=list(range(8)))
    args = parser.parse_args()
    jobs = json.loads(args.jobs.read_text(encoding="utf-8"))
    outputs = [Path(job["out_mp4"]).resolve() for job in jobs]
    if len(set(args.gpus)) != len(args.gpus) or len(set(outputs)) != len(outputs):
        parser.error("duplicate GPU or output path")

    queue = Queue()
    skipped = 0
    for job, path in zip(jobs, outputs):
        if job["mode"] not in RUNNERS or (job.get("smoke") and job["mode"] != "vace"):
            parser.error("invalid render mode")
        receipt = path.with_suffix(path.suffix + ".json")
        if path.is_file() and receipt.is_file():
            result = json.loads(receipt.read_text(encoding="utf-8"))
            if result.get("exit_code") == 0 and result.get("job") == job:
                skipped += 1
                continue
        queue.put(job)

    with ThreadPoolExecutor(max_workers=len(args.gpus)) as workers:
        results = [result for batch in workers.map(lambda gpu: worker(queue, gpu), args.gpus)
                   for result in batch]
    succeeded = sum(result["exit_code"] == 0 for result in results)
    failed = len(results) - succeeded
    print(json.dumps({"succeeded": succeeded, "failed": failed, "skipped": skipped}))
    return int(failed > 0)


if __name__ == "__main__":
    raise SystemExit(main())
