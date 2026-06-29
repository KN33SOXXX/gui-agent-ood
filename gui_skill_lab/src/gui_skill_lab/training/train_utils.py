"""Training utilities — manifest, stats, dry-run support."""

import json
import logging
from pathlib import Path
from datetime import datetime

logger = logging.getLogger(__name__)


def save_training_manifest(output_dir: str, config: dict, model_info: dict):
    manifest = {
        "timestamp": datetime.now().isoformat(),
        "config_snapshot": config,
        "model_info": model_info,
    }
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "training_manifest.json", "w") as f:
        json.dump(manifest, f, indent=2, default=str)
    logger.info(f"Training manifest saved to {out / 'training_manifest.json'}")


def save_train_stats(output_dir: str, stats: dict):
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "train_stats.json", "w") as f:
        json.dump(stats, f, indent=2, default=str)


def dry_run_check(model_cfg: dict, data_cfg: dict, training_cfg: dict) -> list[str]:
    """Check configs and paths without running training. Returns list of issues."""
    issues = []

    model_path = model_cfg.get("model_name_or_path", "")
    if model_path and not Path(model_path).exists():
        if not model_path.startswith(("Qwen", "qwen", "huggingface", "/")):
            issues.append(f"Model path looks like HF hub ID: {model_path} (will download)")
        else:
            issues.append(f"Model path not found locally: {model_path}")

    train_jsonl = data_cfg.get("train_jsonl", "")
    if train_jsonl and not Path(train_jsonl).exists():
        issues.append(f"Train data not found: {train_jsonl}")

    output_dir = training_cfg.get("output_dir", "")
    if output_dir:
        Path(output_dir).mkdir(parents=True, exist_ok=True)

    logger.info(f"Dry-run: {len(issues)} issues found")
    return issues
