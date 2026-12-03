#!/usr/bin/env bash
# Cumulative evaluation (src/pipeline.py): one model per GPU, all conditions per model load,
# then the acrostic false-positive check set (C2, C3) for the same model.
# Run inside an allocation, e.g.
#   GPUS="0 1" MODELS="qwen3-14b gemma4-12b" RUN=1 srun --overlap --jobid <JOBID> bash scripts/run_cumulative.sh
# Env: GPUS, MODELS (paired in order), RUN (default 1), CONDITIONS (default C0,C1,C2,C3),
#      OUT (default results/cumulative), IDS, PYTHON, SKIP_FP=1 (skip the false-positive set),
#      FP_CONDITIONS (default C2,C3), DATA (default data/dataset.csv), FEWSHOT (default
#      knowledge/fewshot.json), FP_OUT (default results/acro_fp/cumulative), TOOL (M1 tool variant,
#      default final; v2 = tool before 2026-12-02), VLM_FILES (comma list of vision-tool
#      transcriptions, default = pipeline default = v1 files)
#   v3: DATA=data/v3/dataset_v3.csv FEWSHOT=knowledge/fewshot_v3.json OUT=results/v3/cumulative
#       FP_OUT=results/v3/acro_fp/cumulative FP_CONDITIONS=C2sg,C3s
#   v3 vision tool: + VLM_FILES=results/v3/vlm_tool/qwen3vl-8b/{items,fewshot,acro_fp}/transcriptions.jsonl
#       (comma-joined), CONDITIONS=m4,m14,m24,m34,m124,m134,m234,m1234 FP_CONDITIONS=m24,m124,m234,m1234
set -uo pipefail
cd "$(dirname "$0")/.."
read -r -a GPU_LIST <<< "${GPUS:?set GPUS}"
read -r -a MODEL_LIST <<< "${MODELS:?set MODELS}"
RUN=${RUN:-1}
CONDITIONS=${CONDITIONS:-C0,C1,C2,C3}
OUT=${OUT:-results/cumulative}
DATA=${DATA:-data/dataset.csv}
FEWSHOT=${FEWSHOT:-knowledge/fewshot.json}
FP_OUT=${FP_OUT:-results/acro_fp/cumulative}
TOOL=${TOOL:-final}   # M1 tool variant (src/hangul_tools.py)
PY=${PYTHON:-python}
export VLLM_USE_FLASHINFER_SAMPLER=0
export CUDA_DEVICE_ORDER=PCI_BUS_ID
mkdir -p "$OUT/_logs"
for ((i = 0; i < ${#MODEL_LIST[@]}; i++)); do
  m=${MODEL_LIST[$i]}; g=${GPU_LIST[$((i % ${#GPU_LIST[@]}))]}
  (
    echo "=== $(date '+%F %T') GPU$g start $m run$RUN"
    CUDA_VISIBLE_DEVICES=$g "$PY" src/pipeline.py --model "$m" --run "$RUN" --out "$OUT" \
      --data "$DATA" --fewshot "$FEWSHOT" --tool-variant "$TOOL" ${VLM_FILES:+--vlm-files "$VLM_FILES"} --conditions "$CONDITIONS" ${IDS:+--ids "$IDS"} > "$OUT/_logs/${m}_run${RUN}_${CONDITIONS//,/-}.log" 2>&1
    rc=$?
    if [ -z "${IDS:-}" ] && [ -z "${SKIP_FP:-}" ]; then
      CUDA_VISIBLE_DEVICES=$g "$PY" src/pipeline.py --model "$m" --run "$RUN" \
        --out "$FP_OUT" --data data/acro_fp.csv --fewshot "$FEWSHOT" --tool-variant "$TOOL" ${VLM_FILES:+--vlm-files "$VLM_FILES"} --conditions "${FP_CONDITIONS:-C2,C3}" \
        > "$OUT/_logs/${m}_run${RUN}_fp_${FP_CONDITIONS:-C2-C3}.log" 2>&1
    fi
    echo "=== $(date '+%F %T') GPU$g end   $m run$RUN (exit $rc)"
  ) &
done
wait
echo "=== $(date '+%F %T') all done"
