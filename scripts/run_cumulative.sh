#!/usr/bin/env bash
# Cumulative evaluation (src/pipeline.py): one model per GPU, all conditions per model load,
# then the acrostic false-positive check set (C2, C3) for the same model.
# Run inside an allocation, e.g.
#   GPUS="0 1" MODELS="qwen3-14b gemma4-12b" RUN=1 srun --overlap --jobid <JOBID> bash scripts/run_cumulative.sh
# Env: GPUS, MODELS (paired in order), RUN (default 1), CONDITIONS (default C0,C1,C2,C3),
#      OUT (default results/cumulative), IDS, PYTHON, SKIP_FP=1 (skip the false-positive set),
#      FP_CONDITIONS (default C2,C3)
set -uo pipefail
cd "$(dirname "$0")/.."
read -r -a GPU_LIST <<< "${GPUS:?set GPUS}"
read -r -a MODEL_LIST <<< "${MODELS:?set MODELS}"
RUN=${RUN:-1}
CONDITIONS=${CONDITIONS:-C0,C1,C2,C3}
OUT=${OUT:-results/cumulative}
PY=${PYTHON:-python}
export VLLM_USE_FLASHINFER_SAMPLER=0
export CUDA_DEVICE_ORDER=PCI_BUS_ID
mkdir -p "$OUT/_logs"
for ((i = 0; i < ${#MODEL_LIST[@]}; i++)); do
  m=${MODEL_LIST[$i]}; g=${GPU_LIST[$((i % ${#GPU_LIST[@]}))]}
  (
    echo "=== $(date '+%F %T') GPU$g start $m run$RUN"
    CUDA_VISIBLE_DEVICES=$g "$PY" src/pipeline.py --model "$m" --run "$RUN" --out "$OUT" \
      --conditions "$CONDITIONS" ${IDS:+--ids "$IDS"} > "$OUT/_logs/${m}_run${RUN}_${CONDITIONS//,/-}.log" 2>&1
    rc=$?
    if [ -z "${IDS:-}" ] && [ -z "${SKIP_FP:-}" ]; then
      CUDA_VISIBLE_DEVICES=$g "$PY" src/pipeline.py --model "$m" --run "$RUN" \
        --out logs/acro_fp/cumulative --data logs/acro_fp/acro_fp.csv --conditions "${FP_CONDITIONS:-C2,C3}" \
        > "$OUT/_logs/${m}_run${RUN}_fp_${FP_CONDITIONS:-C2-C3}.log" 2>&1
    fi
    echo "=== $(date '+%F %T') GPU$g end   $m run$RUN (exit $rc)"
  ) &
done
wait
echo "=== $(date '+%F %T') all done"
