#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."

MODE="${1:---dry-run}"
CONFIG="${CONFIG:-configs/rl/dpo_smoke.yaml}"

echo "=== Training DPO ($MODE) ==="

DRY_RUN=""
SMOKE=""
if [[ "$MODE" == "--dry-run" ]]; then DRY_RUN="--dry-run"; fi
if [[ "$MODE" == "--smoke" ]]; then SMOKE="--smoke"; fi

python -m gui_skill_lab.cli train-dpo \
  --config "$CONFIG" \
  $DRY_RUN $SMOKE
