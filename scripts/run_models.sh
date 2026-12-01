#!/usr/bin/env bash
# Run src/infer.py for several models, one queue per GPU (2 GPUs).
# Run this on a GPU node, e.g. inside an allocation:
#   srun --overlap --jobid <JOBID> bash scripts/run_models.sh results/vanilla
#   srun --overlap --jobid <JOBID> bash scripts/run_models.sh logs/smoke T1-06,T2-03,T5-01
# Args: OUT_DIR [IDS]   (IDS = comma-separated item ids; empty = all 50)
# Env:  PROMPT (default vanilla_system), PYTHON (default: python on PATH)
# Tested with conda env vllm_env (vLLM 0.24.0); vllm_study fails on glibc 2.28 nodes (llguidance).
set -uo pipefail
cd "$(dirname "$0")/.."

OUT=${1:?usage: run_models.sh OUT_DIR [IDS]}
IDS=${2:-}
PROMPT=${PROMPT:-vanilla_system}
PY=${PYTHON:-python}
# The FlashInfer sampler JIT-compiles kernels and needs nvcc, which the nodes lack;
# greedy decoding does not need it, so use vLLM's built-in sampler.
export VLLM_USE_FLASHINFER_SAMPLER=0
mkdir -p "$OUT/_logs"

# Biggest models first, balanced across the two GPUs.
GPU0=(qwen3-14b gemma4-e4b midm2-mini)
GPU1=(gemma4-12b midm2-base qwen3-8b)

run_queue() {
  local gpu=$1; shift
  for m in "$@"; do
    echo "=== $(date '+%F %T') GPU$gpu start $m"
    CUDA_VISIBLE_DEVICES=$gpu "$PY" src/infer.py --model "$m" --out "$OUT" \
      --prompt "$PROMPT" ${IDS:+--ids "$IDS"} > "$OUT/_logs/$m.log" 2>&1
    local rc=$?
    echo "=== $(date '+%F %T') GPU$gpu end   $m (exit $rc)"
  done
}

run_queue 0 "${GPU0[@]}" &
run_queue 1 "${GPU1[@]}" &
wait
echo "=== $(date '+%F %T') all done"
