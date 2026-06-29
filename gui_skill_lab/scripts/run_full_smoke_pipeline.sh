#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."

echo "========================================"
echo "  Full Smoke Pipeline"
echo "========================================"

echo ""
echo "--- Stage 1: Check SkillBank ---"
if [ -d "outputs/skillbank_v0_smoke/skills" ]; then
    echo "SkillBank exists: $(ls outputs/skillbank_v0_smoke/skills/ | wc -l) skills"
else
    echo "No SkillBank found. Run extract-skills first."
    exit 1
fi

echo ""
echo "--- Stage 2: Build SFT data ---"
python -m gui_skill_lab.cli build-sft-data \
  --config configs/sft/skill_sft_smoke.yaml \
  --skillbank outputs/skillbank_v0_smoke \
  --output outputs/sft/skill_sft_smoke.jsonl

echo ""
echo "--- Stage 3: Train SFT (dry-run) ---"
python -m gui_skill_lab.cli train-sft \
  --config configs/sft/skill_sft_smoke.yaml \
  --dry-run

echo ""
echo "--- Stage 4: Infer on sample (dry-run) ---"
python -m gui_skill_lab.cli infer-on-sample \
  --skillbank outputs/skillbank_v0_smoke \
  --model outputs/models/model_sft_v0 \
  --sample outputs/sft/skill_sft_smoke.jsonl \
  --index 0 \
  --dry-run

echo ""
echo "--- Stage 5: MobileGym rollout (dry-run) ---"
python -m gui_skill_lab.cli rollout \
  --config configs/rollout/mobilegym_smoke.yaml \
  --dry-run

echo ""
echo "--- Stage 6: Build RL data (dry-run) ---"
python -m gui_skill_lab.cli build-rejection-sft-data \
  --rollouts outputs/rollouts/mobilegym_smoke \
  --output outputs/rl_data/rejection_sft_smoke.jsonl \
  --dry-run

echo ""
echo "--- Stage 7: Eval (dry-run) ---"
python -m gui_skill_lab.cli eval \
  --config configs/eval/final_eval_suite.yaml \
  --dry-run

echo ""
echo "=== Smoke Pipeline Complete ==="
