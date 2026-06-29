"""Experiment runner — executes multi-stage experiments."""

import logging
import yaml
from pathlib import Path
from datetime import datetime
from gui_skill_lab.experiment.stage_registry import run_stage
from gui_skill_lab.experiment.manifest import build_experiment_manifest
from gui_skill_lab.utils.config import save_config_snapshot

logger = logging.getLogger(__name__)


def run_experiment(config_path: str) -> str:
    """Run a multi-stage experiment from config."""
    with open(config_path) as f:
        cfg = yaml.safe_load(f)

    exp_cfg = cfg.get("experiment", {})
    output_dir = exp_cfg.get("output_dir",
        f"outputs/experiments/{exp_cfg.get('name', 'exp')}_{datetime.now().strftime('%Y%m%d_%H%M%S')}")
    Path(output_dir).mkdir(parents=True, exist_ok=True)

    # save config snapshot
    with open(Path(output_dir) / "experiment_config.yaml", "w") as f:
        yaml.dump(cfg, f, default_flow_style=False)

    stages = cfg.get("stages", [])
    stage_results = []

    for stage_cfg in stages:
        if not stage_cfg.get("enabled", True):
            stage_results.append({"stage": stage_cfg["name"], "status": "skipped"})
            continue

        logger.info(f"=== Stage: {stage_cfg['name']} ===")
        try:
            result = run_stage(stage_cfg["name"], stage_cfg,
                              stage_cfg.get("mode", "run"))
            stage_results.append({"stage": stage_cfg["name"], "status": "completed",
                                 "result": result})
        except Exception as e:
            logger.error(f"Stage {stage_cfg['name']} failed: {e}")
            stage_results.append({"stage": stage_cfg["name"], "status": "failed",
                                 "error": str(e)})

    build_experiment_manifest(output_dir, exp_cfg, stage_results)

    # Build summary
    _build_experiment_summary(output_dir, exp_cfg, stage_results)

    logger.info(f"Experiment complete: {output_dir}")
    return output_dir


def _build_experiment_summary(output_dir: str, exp_cfg: dict, stage_results: list):
    lines = [f"# {exp_cfg.get('name', 'Experiment')}",
             f"Timestamp: {datetime.now().isoformat()}", "",
             "## Stages"]
    for r in stage_results:
        status = r.get("status", "unknown")
        lines.append(f"- [{status}] {r['stage']}")
    (Path(output_dir) / "summary.md").write_text("\n".join(lines) + "\n")
