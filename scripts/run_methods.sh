#!/usr/bin/env bash
# Run src/agent.py (method conditions) for all 6 models, one queue per GPU.
# Run this on a GPU node, e.g. inside an allocation:
#   srun --overlap --jobid <JOBID> bash scripts/run_methods.sh results/methods
#   GPUS=0 srun --overlap --jobid <JOBID> bash scripts/run_methods.sh logs/smoke_methods T1-06,T2-03,T5-01
# Args: OUT_DIR [IDS]   (IDS = comma-separated item ids; empty = all 50)
# Env:  CONDITIONS (default rulebook,tool,fewshot,verify,sc3)
#       GPUS (default "0 1"; use "0" when another job uses GPU 1)
#       MODELS (default: all 6, biggest first)
#       DATA (default data/dataset.csv)
#       PYTHON (default: python on PATH)
# Tested with conda env vllm_env (vLLM 0.24.0); vllm_study fails on glibc 2.28 nodes (llguidance).
set -uo pipefail
cd "$(dirname "$0")/.."

OUT=${1:?usage: run_methods.sh OUT_DIR [IDS]}
IDS=${2:-}
CONDITIONS=${CONDITIONS:-rulebook,tool,fewshot,verify,sc3}
read -r -a GPU_LIST <<< "${GPUS:-0 1}"
read -r -a MODEL_LIST <<< "${MODELS:-qwen3-14b gemma4-12b midm2-base gemma4-e4b qwen3-8b midm2-mini}"
PY=${PYTHON:-python}
# The FlashInfer sampler JIT-compiles kernels and needs nvcc, which the nodes lack.
export VLLM_USE_FLASHINFER_SAMPLER=0
export CUDA_DEVICE_ORDER=PCI_BUS_ID   # GPU index = nvidia-smi index
mkdir -p "$OUT/_logs"

run_queue() {
  local gpu=$1; shift
  for m in "$@"; do
    echo "=== $(date '+%F %T') GPU$gpu start $m"
    CUDA_VISIBLE_DEVICES=$gpu "$PY" src/agent.py --model "$m" --out "$OUT" \
      --conditions "$CONDITIONS" ${IDS:+--ids "$IDS"} ${DATA:+--data "$DATA"} > "$OUT/_logs/$m.log" 2>&1
    local rc=$?
    echo "=== $(date '+%F %T') GPU$gpu end   $m (exit $rc)"
  done
}

# Deal models round-robin over the GPUs (one sequential queue per GPU).
n=${#GPU_LIST[@]}
for ((g = 0; g < n; g++)); do
  q=()
  for ((i = g; i < ${#MODEL_LIST[@]}; i += n)); do q+=("${MODEL_LIST[$i]}"); done
  run_queue "${GPU_LIST[$g]}" "${q[@]}" &
done
wait
echo "=== $(date '+%F %T') all done"
