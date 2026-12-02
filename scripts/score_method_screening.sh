#!/usr/bin/env bash
# Agent 2: use the shared official evaluator, after all 6 x 50 outputs exist.
set -euo pipefail
cd "$(dirname "$0")/.."
OUT=${1:-results/method_screening_v1}
PY=${PYTHON:-/home1/hanjiin28/miniconda3/envs/vllm_env/bin/python}
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export HF_HUB_OFFLINE=1
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export TOKENIZERS_PARALLELISM=false
"$PY" - "$OUT" <<'PY'
import csv,json,pathlib,sys,yaml
root=pathlib.Path(sys.argv[1])
models=yaml.safe_load(pathlib.Path('configs/models.yaml').read_text())['models']
data={r['id']:r for r in csv.DictReader(open('data/dataset.csv'))}
cfg=json.loads(pathlib.Path('configs/method_screening.json').read_text())
weights=yaml.safe_load(pathlib.Path('configs/metrics.yaml').read_text())['weights']
assert weights=={'alpha':0.4,'beta':0.4,'gamma':0.2}
for c in cfg['conditions']:
 for model in models:
  p=root/c/model/'outputs.jsonl'
  rows=[json.loads(l) for l in p.read_text().splitlines()]
  assert len(rows)==50 and {r['id'] for r in rows}==set(data),p
  for r in rows:
   d=data[r['id']]
   assert r['model']==model and r['condition']==c
   assert r['input']==d['obfuscated_text'] and r['gold_answer']==d['gold_answer']
   assert r['gold_rating']==int(d['gold_rating'])
print('PASS: 7 conditions x 6 models x 50 outputs; official weights 0.4/0.4/0.2')
PY
for condition in hint grammar tools_only grammar_tools refine3 multi3_medoid multi3_judge; do
  echo "SCORE $condition"
  "$PY" -u src/metrics.py "$OUT/$condition"
done
