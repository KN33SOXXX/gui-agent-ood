#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."

echo "=== OSWorld Adaptation (dry-run only) ==="
echo "Note: OSWorld environment is not installed."

python -m gui_skill_lab.cli rollout \
  --config configs/rollout/osworld_source_smoke.yaml \
  --dry-run
