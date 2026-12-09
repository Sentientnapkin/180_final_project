#!/bin/bash
# ws_a_run.sh <gpu> <logname> <ws_a.py args...> : refuse a GPU carrying vjepa2/run_v0, then run one ws_a worker.
G=$1; L=$2; shift 2
export TMPDIR=/data/backups/rganapa/Sebastian/.tmp
U=$(nvidia-smi --query-gpu=index,uuid --format=csv,noheader | awk -F', ' -v g=$G '$1==g{print $2}')
for p in $(nvidia-smi --query-compute-apps=gpu_uuid,pid --format=csv,noheader | awk -F', ' -v u=$U '$1==u{print $2}'); do
  if ps -o args= -p $p | grep -qE "vjepa2|run_v0"; then echo "GPU $G busy with vjepa2/run_v0 (pid $p): skip"; exit 3; fi
done
cd /data/backups/rganapa/Sebastian/180_final_project/scripts; source env_gpu.sh $G >/dev/null
export TMPDIR=/data/backups/rganapa/Sebastian/.tmp TORCHINDUCTOR_COMPILE_THREADS=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
D=/data/backups/rganapa/Sebastian/morph_runs/next_gen_opt/phase1_mechanisms/ws_a/logs; mkdir -p $D
echo "$(date -u +%H:%M:%S) start g$G $*" >> $D/$L.log
$RT next_gen/ws_a.py "$@" --gpu $G >> $D/$L.log 2>&1
echo "$(date -u +%H:%M:%S) exit $? g$G" >> $D/$L.log
