"""Smoke test for experiment runner."""

import tempfile
from pathlib import Path
import yaml
from gui_skill_lab.experiment.runner import run_experiment


def test_experiment_runner_smoke():
    config = {
        "experiment": {"name": "test_exp", "seed": 42},
        "stages": [
            {"name": "train_sft", "enabled": True, "mode": "dry_run"},
            {"name": "eval", "enabled": False, "mode": "dry_run"},
        ],
    }
    with tempfile.TemporaryDirectory() as d:
        cfg_path = Path(d) / "exp.yaml"
        with open(cfg_path, "w") as f:
            yaml.dump(config, f)

        out = run_experiment(str(cfg_path))
        assert Path(out).exists()
        assert (Path(out) / "manifest.json").exists()
        assert (Path(out) / "summary.md").exists()
