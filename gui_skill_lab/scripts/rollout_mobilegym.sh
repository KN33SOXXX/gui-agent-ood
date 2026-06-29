#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."

MODE="${1:---smoke}"
CONFIG="${CONFIG:-configs/rollout/mobilegym_smoke.yaml}"

echo "=== MobileGym Rollout ($MODE) ==="
echo "Config: $CONFIG"

DRY_RUN=""
SMOKE=""
if [[ "$MODE" == "--dry-run" ]]; then DRY_RUN="--dry-run"; fi
if [[ "$MODE" == "--smoke" ]]; then SMOKE="--smoke"; fi

python -m gui_skill_lab.cli rollout \
  --config "$CONFIG" \
  $DRY_RUN $SMOKE
