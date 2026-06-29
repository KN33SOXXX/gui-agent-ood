#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."

echo "=== Training GRPO (dry-run only) ==="
echo "Note: GRPO full training is not yet implemented."

python -m gui_skill_lab.cli train-grpo \
  --config configs/rl/grpo_smoke.yaml \
  --dry-run
