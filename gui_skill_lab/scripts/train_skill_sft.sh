#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."

MODE="${1:---smoke}"
CONFIG="${CONFIG:-configs/sft/skill_sft_smoke.yaml}"

echo "=== Training Skill SFT ($MODE) ==="
echo "Config: $CONFIG"

DRY_RUN=""
SMOKE=""
if [[ "$MODE" == "--dry-run" ]]; then DRY_RUN="--dry-run"; fi
if [[ "$MODE" == "--smoke" ]]; then SMOKE="--smoke"; fi

python -m gui_skill_lab.cli train-sft \
  --config "$CONFIG" \
  $DRY_RUN $SMOKE
