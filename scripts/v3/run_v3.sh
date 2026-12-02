#!/usr/bin/env bash
# v3 전체 실행, GPU 1장에서 순서대로 (GPU 여러 장이면 scripts/run_cumulative.sh에 DATA·FEWSHOT·OUT·FP_OUT을 준다).
# 이미 GPU를 잡은 셸(srun/salloc 안, 또는 GPU 서버)에서:  bash scripts/v3/run_v3.sh
#   1) 모델별로 run 1~3, 조건 CONDS → results/v3/cumulative/run<k>/<조건>/<모델>/
#      + 세로드립 오탐 세트(data/acro_fp.csv)   → results/v3/acro_fp/cumulative/
#   2) 채점 → <조건 폴더>/summary_v3.csv, summary_v3_by_type.csv
# 환경 변수
#   PY      파이썬 (기본: python)
#   MODELS  모델 이름 (configs/models.yaml), 기본 6개. 예: MODELS="qwen3-8b gemma4-e4b"
#   RUNS    반복 번호, 기본 "1 2 3"
#   CONDS   조건, 기본 최종 사슬 + 순서 분석용 조합 (VLM 조건 제외)
#   SMOKE=1 문항 2개, C0만, run 1로 빠르게 동작만 확인
set -euo pipefail
cd "$(dirname "$0")/../.."
PY=${PY:-python}
MODELS=${MODELS:-"gemma4-e4b gemma4-12b qwen3-8b qwen3-14b midm2-mini midm2-base"}
RUNS=${RUNS:-"1 2 3"}
CONDS=${CONDS:-C0,C1sg,C2sg,C3s,m2,m3,m13,m23,C0sg}
FP_CONDS=${FP_CONDS:-C2sg,C3s}
export VLLM_USE_FLASHINFER_SAMPLER=0 CUDA_DEVICE_ORDER=PCI_BUS_ID
mkdir -p results/v3/_logs

if [ "${SMOKE:-0}" = 1 ]; then
  m=${MODELS%% *}
  $PY scripts/v3/run_pipeline_v3.py --model "$m" --run 1 --conditions C0 --ids T1-01,T5-01 \
    --out results/v3/smoke
  echo "smoke OK: results/v3/smoke/run1/C0/$m/outputs.jsonl"
  exit 0
fi

for m in $MODELS; do
  for k in $RUNS; do
    echo "=== $(date '+%F %T') $m run$k"
    $PY scripts/v3/run_pipeline_v3.py --model "$m" --run "$k" --conditions "$CONDS" \
      2>&1 | tee -a "results/v3/_logs/${m}.log"
    $PY scripts/v3/run_pipeline_v3.py --model "$m" --run "$k" --conditions "$FP_CONDS" \
      --data data/acro_fp.csv --out results/v3/acro_fp/cumulative \
      2>&1 | tee -a "results/v3/_logs/${m}.log"
  done
done

echo "=== $(date '+%F %T') scoring"
$PY data/v3/score_v3.py results/v3/cumulative 2>&1 | tee results/v3/_logs/score.log
echo "=== $(date '+%F %T') done"
