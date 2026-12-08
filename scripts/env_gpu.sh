# Per-GPU runtime environment for morph-study jobs.
# Usage: source scripts/env_gpu.sh <gpu_id>
# Gives each GPU job its own TMPDIR / CUDA / Triton caches so parallel jobs never share them.

if [ -z "${1:-}" ]; then
  echo "usage: source scripts/env_gpu.sh <gpu_id>" >&2
  return 2 2>/dev/null || exit 2
fi

export GPU_ID="$1"
export CUDA_VISIBLE_DEVICES="$GPU_ID"
export WORK_ROOT="${WORK_ROOT:-/data/backups/rganapa/Sebastian}"
export ARCHIVE_ROOT=/mnt/archive/morph-study-180-project
export RT="$ARCHIVE_ROOT/runtime/bin/python"
# Package resolution for $RT: the archive venv was created with include-system-site-packages = true
# on top of the vjepa2 conda env. diffusers 0.41.0 / torch 2.14.1 / huggingface_hub 1.33.0 live in the
# venv, but transformers 5.5.3 / accelerate 1.13.0 / tokenizers 0.22.2 were never installed into it and
# resolve from $RT_BASE_SITE. That is what the formal study ran with (requirements-study.txt pins
# transformers==5.5.3), so the base env stays on sys.path on purpose. Only stray sources are cut:
# PYTHONPATH and the per-user site dir (~/.local/... holds an unrelated wasmtime).
export RT_BASE_SITE=/home/rganapa/miniforge3/envs/vjepa2/lib/python3.10/site-packages
unset PYTHONPATH PYTHONHOME
export PYTHONNOUSERSITE=1
export HF_HOME="$ARCHIVE_ROOT/hf"
export HF_HUB_OFFLINE=1
export OMP_NUM_THREADS=4
export TORCH_HOME="$WORK_ROOT/.cache/torch"
export TIKTOKEN_CACHE_DIR="$WORK_ROOT/.cache/tiktoken"

_gpu_cache="$WORK_ROOT/.cache/gpu_${GPU_ID}"
export TMPDIR="$_gpu_cache/tmp"
export CUDA_CACHE_PATH="$_gpu_cache/cuda"
export TRITON_CACHE_DIR="$_gpu_cache/triton"
# CUDA_CACHE_DISABLE is honored if already set in the caller's environment; uncomment to force it:
# export CUDA_CACHE_DISABLE=1

mkdir -p "$TMPDIR" "$CUDA_CACHE_PATH" "$TRITON_CACHE_DIR" "$TORCH_HOME" "$TIKTOKEN_CACHE_DIR" \
  "$WORK_ROOT/morph_runs/visual_experiments" \
  "$WORK_ROOT/morph_runs/formal_study_resume" \
  "$WORK_ROOT/morph_runs/inputs_mirror"
unset _gpu_cache

# Offline tiktoken needs the o200k_base file; seed it once from the archive cache.
if [ -z "$(ls -A "$TIKTOKEN_CACHE_DIR" 2>/dev/null)" ] && [ -d "$ARCHIVE_ROOT/replacement/tiktoken-cache" ]; then
  cp -n "$ARCHIVE_ROOT/replacement/tiktoken-cache/"* "$TIKTOKEN_CACHE_DIR/" 2>/dev/null || true
fi
