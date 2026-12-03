#!/usr/bin/env bash
# Method screening (development stage): run the conditions of configs/method_screening.json
# for a queue of models on one GPU (CUDA_VISIBLE_DEVICES).
set -euo pipefail
cd "$(dirname "$0")/.."
OUT=${1:-results/method_screening_v1}
if [[ $# -gt 0 ]]; then shift; fi
MODELS=("$@")
if [[ ${#MODELS[@]} -eq 0 ]]; then
  MODELS=(gemma4-12b qwen3-14b midm2-base gemma4-e4b qwen3-8b midm2-mini)
fi
PY=${PYTHON:-python}
export VLLM_USE_FLASHINFER_SAMPLER=0
export TOKENIZERS_PARALLELISM=false
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export HF_HUB_OFFLINE=1
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
mkdir -p "$OUT/_logs"
for model in "${MODELS[@]}"; do
  echo "START $model"
  "$PY" -u src/experiment_methods.py --model "$model" --out "$OUT" --resume >> "$OUT/_logs/$model.log" 2>&1
  echo "FINISH $model"
done
