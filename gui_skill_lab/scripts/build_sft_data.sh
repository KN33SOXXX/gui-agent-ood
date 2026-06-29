#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."

SKILLBANK="${SKILLBANK:-outputs/skillbank_v0_smoke}"
OUTPUT="${OUTPUT:-outputs/sft/skill_sft_smoke.jsonl}"

echo "=== Building SFT data ==="
echo "SkillBank: $SKILLBANK"
echo "Output: $OUTPUT"

python -m gui_skill_lab.cli build-sft-data \
  --config configs/sft/skill_sft_smoke.yaml \
  --skillbank "$SKILLBANK" \
  --output "$OUTPUT"
