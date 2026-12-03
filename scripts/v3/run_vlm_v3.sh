#!/usr/bin/env bash
# Vision tool (M4, src/vlm_reader.py) for v3: Qwen3-VL-8B transcribes rendered images of the v3 items,
# the v3 few-shot inputs (FS-k) and the acrostic false-positive set (FP-k). One transcription per
# text, greedy, shared by all six models (identical input). Same reader prompt as v1 (v1 prompt).
#   1) render (needs Noto Sans CJK and STIX fonts):  RENDER=1 bash scripts/v3/run_vlm_v3.sh
#   2) transcribe on a GPU:                          GPU=0 bash scripts/v3/run_vlm_v3.sh
set -euo pipefail
cd "$(dirname "$0")/../.."
O=results/v3/vlm_tool/qwen3vl-8b
PY=${PYTHON:-python}
if [ -n "${RENDER:-}" ]; then
  python3 src/vlm_reader.py --render-only --data data/v3/dataset_v3.csv --out $O/items
  python3 src/vlm_reader.py --render-only --fewshot --fewshot-file knowledge/fewshot_v3.json --out $O/fewshot
  python3 src/vlm_reader.py --render-only --data data/acro_fp.csv --out $O/acro_fp
  exit
fi
export VLLM_USE_FLASHINFER_SAMPLER=0 CUDA_DEVICE_ORDER=PCI_BUS_ID HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES=${GPU:-0}
"$PY" src/vlm_reader.py --data data/v3/dataset_v3.csv --out $O/items
"$PY" src/vlm_reader.py --fewshot --fewshot-file knowledge/fewshot_v3.json --out $O/fewshot
"$PY" src/vlm_reader.py --data data/acro_fp.csv --out $O/acro_fp
