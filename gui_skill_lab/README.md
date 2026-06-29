# gui_skill_lab

MAS-based multimodal procedural skill extraction + training framework for zero-shot/OOD GUI agents.

## Complete Experiment Pipeline

```
Stage 1: OpenCUA-Ubuntu + Mind2Web → MAS → SkillBank-v0
Stage 2: SkillBank-v0 → skill-conditioned SFT data
Stage 3: Skill-SFT data → LoRA SFT 7B VLM → Model-SFT-v0
Stage 4: Skill-conditioned inference runtime
Stage 5: Model-SFT-v0 + SkillBank → MobileGym self-sampling rollouts
Stage 6: Rollouts → Rejection SFT / DPO / GRPO → Model-MobileRL-v1
Stage 7: Model-MobileRL-v1 → OSWorld-source adaptation → Model-MobileDesktopRL-v2
Stage 8: Final evaluation (MobileGym test, OSWorld-heldout, macOSWorld, AndroidWorld)
Stage 9: Experiment tracking, reports, ablations
```

## Quick Start

```bash
cd gui_skill_lab
pip install -e ".[dev]"

# Smoke test everything:
bash scripts/run_full_smoke_pipeline.sh

# Or run a full experiment:
python -m gui_skill_lab.cli run-experiment \
  --config configs/experiments/exp_00_smoke_full_pipeline.yaml

# Run tests
pytest -q  # 48 tests
```

## Individual Commands

```bash
# Stage 1: Skill extraction (MAS)
python -m gui_skill_lab.cli inspect-dataset --config configs/skill_extraction/smoke_test_synthetic.yaml
python -m gui_skill_lab.cli segment-trajectories --config configs/skill_extraction/smoke_test_synthetic.yaml
python -m gui_skill_lab.cli extract-skills --config configs/skill_extraction/smoke_test_synthetic.yaml

# Stage 2: Build SFT data
python -m gui_skill_lab.cli build-sft-data \
  --config configs/sft/skill_sft_smoke.yaml \
  --skillbank outputs/skillbank_v0_smoke \
  --output outputs/sft/skill_sft_smoke.jsonl

# Stage 3: LoRA SFT training (smoke/dry-run)
python -m gui_skill_lab.cli train-sft \
  --config configs/sft/skill_sft_smoke.yaml --dry-run
python -m gui_skill_lab.cli train-sft \
  --config configs/sft/skill_sft_qwen7b.yaml --smoke

# Stage 4: Inference
python -m gui_skill_lab.cli infer-on-sample \
  --skillbank outputs/skillbank_v0_smoke \
  --model outputs/models/model_sft_v0 \
  --sample outputs/sft/skill_sft_smoke.jsonl --index 0 --dry-run

# Stage 5: MobileGym rollout
python -m gui_skill_lab.cli rollout \
  --config configs/rollout/mobilegym_smoke.yaml --dry-run

# Stage 6: RL data builders + training
python -m gui_skill_lab.cli build-rejection-sft-data \
  --rollouts outputs/rollouts/mobilegym_smoke \
  --output outputs/rl_data/rejection_sft_smoke.jsonl --dry-run
python -m gui_skill_lab.cli build-preference-data \
  --rollouts outputs/rollouts/mobilegym_smoke \
  --output outputs/rl_data/dpo_smoke.jsonl --dry-run
python -m gui_skill_lab.cli train-rejection-sft \
  --config configs/rl/rejection_sft_smoke.yaml --dry-run
python -m gui_skill_lab.cli train-dpo \
  --config configs/rl/dpo_smoke.yaml --dry-run
python -m gui_skill_lab.cli train-grpo \
  --config configs/rl/grpo_smoke.yaml --dry-run

# Stage 7: OSWorld adaptation
python -m gui_skill_lab.cli rollout \
  --config configs/rollout/osworld_source_smoke.yaml --dry-run

# Stage 8: Evaluation
python -m gui_skill_lab.cli eval \
  --config configs/eval/final_eval_suite.yaml --dry-run
```

## Output: SkillBank-v0

```
outputs/skillbank_v0/
  manifest.json          # skill list and metadata
  audit_report.json      # audit warnings
  skill_index.json       # skill lookup by ID
  tag_index.json         # tags → skill IDs
  source_index.json      # trajectory → skills
  skills/<skill_id>/
    skill.json          # full MultimodalSkillPackage
    SKILL.md            # human-readable skill card
    state_cards.json    # per-state cues and verification
    keyframes/           # reference images (focused crops)
```

## SFT Data Output

```
outputs/sft/
  skill_sft_v0.jsonl    # Training data (4 sample types)
  stats.json            # Distribution statistics
  data_manifest.json    # Provenance tracking
  config_snapshot.yaml  # Config reproducibility
```

## Model Output

```
outputs/models/model_sft_v0/
  adapter_model/             # LoRA weights
  training_manifest.json     # Training metadata
  train_stats.json           # Training metrics
  logs/
```

## Rollout Output

```
outputs/rollouts/mobilegym_train/
  episodes/<episode_id>.json  # Per-episode trajectories
  rollout_manifest.json        # Rollout metadata
  stats.json                   # Aggregated stats
  config_snapshot.yaml
```

## Avoiding Train/Test Leakage

The framework enforces:
- `SplitGuard`: rejects `test/heldout/eval` splits from training contexts
- `LeakageGuard`: blocks OOD-only envs (macOSWorld, AndroidWorld) from training
- Source trajectory/segment IDs tracked in all data for auditability
- Config `block_test_split` and `fail_on_raw_replay` audit checks
- Rollout episodes carry `split` + `env` metadata
- All SFT samples carry source trajectory/segment provenance

## Adding New Datasets

1. New adapter class implementing `BaseDatasetAdapter`
2. Registration via `@register("dataset_name")`
3. A config entry

Stub adapters exist: `mobilegym`, `osworld`, `androidworld`, `macosworld`.

## Adding New Environments

1. New env class implementing `BaseEnv`
2. Registration via `@register_env("env_name")`
3. Config entry in `configs/rollout/` or `configs/eval/`

## Current Limitations

- **Heuristic MAS**: Rule-based templates, pluggable for LLM/embedding-based later
- **Heuristic SkillRetriever/StateMatcher**: Keyword-based, replaceable with VLM/embedding
- **DPO/GRPO trainers are stubs**: Interface ready, full training logic TODO
- **OSWorld/AndroidWorld/macOSWorld not installed**: Adapters are mock stubs
- **GRPO full training**: Config schema and interface ready, training loop TODO
- **VLM model inference**: Currently mock/dry-run only; real model inference needs GPU + model weights

## What's Real vs Stub

| Component | Status |
|-----------|--------|
| MAS skill extraction (9 stages) | **Real** — heuristic, runs on real data |
| SkillBank-v0 export | **Real** — full JSON/MD export |
| SFT data builder | **Real** — 4 sample types with stats |
| SFT training | **Smoke** — dry-run works, full needs GPU + transformers |
| Inference runtime | **Smoke** — retriever/matcher/prompt real, model call mock |
| MobileGym rollout | **Smoke** — dry-run works, full needs MobileGym server |
| Rejection SFT / DPO builders | **Real** — works on rollout files |
| DPO trainer | **Stub** — dry-run/smoke, full TODO |
| GRPO trainer | **Stub** — config + interface, full TODO |
| OSWorld adaptation | **Smoke** — dry-run, env not installed |
| macOSWorld / AndroidWorld eval | **Stub** — dry-run only |
| Split/leakage guards | **Real** — validates all training contexts |
| Experiment runner | **Real** — multi-stage, manifest, summary |
