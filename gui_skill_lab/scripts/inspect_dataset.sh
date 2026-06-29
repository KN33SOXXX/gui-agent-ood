#!/bin/bash
# Inspect dataset statistics
set -e
cd "$(dirname "$0")/.."
python -m gui_skill_lab.cli inspect-dataset \
  --config configs/skill_extraction/smoke_test.yaml
