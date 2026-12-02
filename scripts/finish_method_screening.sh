#!/usr/bin/env bash
# Wait for this experiment only, then run the shared scorer on the assigned GPU.
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PYTHON:-/home1/hanjiin28/miniconda3/envs/vllm_env/bin/python}
until "$PY" - <<'PY'
import json,pathlib,sys
root=pathlib.Path('results/method_screening_v1')
conditions=json.loads(pathlib.Path('configs/method_screening.json').read_text())['conditions']
models=['gemma4-12b','gemma4-e4b','qwen3-14b','qwen3-8b','midm2-base','midm2-mini']
sys.exit(0 if all((root/c/m/'meta.json').exists() for c in conditions for m in models) else 1)
PY
do
  sleep 10
done
bash scripts/score_method_screening.sh results/method_screening_v1
"$PY" src/evaluate_method_screening.py
