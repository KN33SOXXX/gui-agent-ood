#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."

MODE="${1:---smoke}"
CONFIG="${CONFIG:-configs/rl/rejection_sft_smoke.yaml}"

echo "=== Training Rejection SFT ($MODE) ==="

DRY_RUN=""
SMOKE=""
if [[ "$MODE" == "--dry-run" ]]; then DRY_RUN="--dry-run"; fi
if [[ "$MODE" == "--smoke" ]]; then SMOKE="--smoke"; fi

python -m gui_skill_lab.cli train-rejection-sft \
  --config "$CONFIG" \
  $DRY_RUN $SMOKE
