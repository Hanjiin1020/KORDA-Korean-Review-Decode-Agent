#!/usr/bin/env bash
# Download the 6 evaluation models (README section 3) into the Hugging Face cache.
# Already-downloaded files are skipped, so it is safe to re-run.
# Usage: bash scripts/download_models.sh
set -euo pipefail

MODELS=(
  google/gemma-4-E4B-it                    # gemma4-e4b
  google/gemma-4-12B-it                    # gemma4-12b
  Qwen/Qwen3-8B                            # qwen3-8b
  Qwen/Qwen3-14B                           # qwen3-14b
  K-intelligence/Midm-2.0-Mini-Instruct    # midm2-mini
  K-intelligence/Midm-2.0-Base-Instruct    # midm2-base
)

for m in "${MODELS[@]}"; do
  echo "=== $(date '+%F %T') $m"
  hf download "$m" --exclude "*.pth" --exclude "original/*" --exclude "*.gguf"
done
echo "=== $(date '+%F %T') all done"
