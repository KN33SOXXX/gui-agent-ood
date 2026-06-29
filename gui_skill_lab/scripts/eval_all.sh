#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."

echo "=== Running Evaluation (dry-run) ==="

python -m gui_skill_lab.cli eval \
  --config configs/eval/final_eval_suite.yaml \
  --dry-run
