#!/bin/bash
# Run full skill extraction pipeline (smoke test)
set -e
cd "$(dirname "$0")/.."
python -m gui_skill_lab.cli extract-skills \
  --config configs/skill_extraction/smoke_test.yaml
