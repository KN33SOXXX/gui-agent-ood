"""Manifest — experiment tracking."""

import json
import subprocess
from pathlib import Path
from datetime import datetime


def build_experiment_manifest(output_dir: str, experiment_cfg: dict,
                               stage_results: list[dict]) -> str:
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    git_commit = ""
    try:
        git_commit = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"], text=True, timeout=5
        ).strip()
    except Exception:
        git_commit = "unknown"

    manifest = {
        "experiment_name": experiment_cfg.get("name", "unknown"),
        "timestamp": datetime.now().isoformat(),
        "git_commit": git_commit,
        "seed": experiment_cfg.get("seed", 42),
        "stages": stage_results,
    }
    with open(out / "manifest.json", "w") as f:
        json.dump(manifest, f, indent=2, default=str)
    return str(out / "manifest.json")
