#!/bin/bash
# One-command Tier 2 scoring: any of beach.mp4 / cal.mp4 / texas.mp4 dropped into
#   morph_runs/eval_framework/credibility_run/tier2_commercial/
# is resized to 832x480, trimmed (optional --trim name=start:end seconds) and uniformly resampled to the task window
# (beach 49 f, cal / texas 81 f), then scored raw + uniform-R3 composite with the fair scorer, Eval v2 (cal / texas)
# and VBench-style metrics; the existing Gemini Omni beach clip is scored as a reference (--no-gemini to skip).
# Writes tier2_commercial/scored/<name>/ and tier2_commercial/TIER2_SCORES.md.
#
# usage: scripts/eval_bench/score_tier2.sh [GPU] [--trim cal=0.5:5.5 ...] [--no-gemini]
set -euo pipefail
G=${1:-7}
[ $# -gt 0 ] && shift
export TMPDIR=/data/backups/rganapa/Sebastian/.tmp
U=$(nvidia-smi --query-gpu=index,uuid --format=csv,noheader | awk -F', ' -v g="$G" '$1==g{print $2}')
for p in $(nvidia-smi --query-compute-apps=gpu_uuid,pid --format=csv,noheader | awk -F', ' -v u="$U" '$1==u{print $2}'); do
  if ps -o args= -p "$p" | grep -qE "vjepa2|run_v0|updown"; then echo "GPU $G carries a user job (pid $p): pick another GPU"; exit 3; fi
done
cd "$(dirname "$0")/.."
source env_gpu.sh "$G" >/dev/null
export TMPDIR=/data/backups/rganapa/Sebastian/.tmp
exec "$RT" -m eval_bench.baselines.frontier_score tier2 "$@"
