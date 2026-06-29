"""Unified evaluator for all environments."""

import json
import logging
from pathlib import Path
from datetime import datetime

from gui_skill_lab.evaluation.metrics import compute_metrics
from gui_skill_lab.evaluation.report_builder import build_report

logger = logging.getLogger(__name__)


def run_evaluation(eval_cfg: dict, dry_run: bool = False, smoke: bool = False) -> str:
    """Run evaluation across environments and models."""
    suite_name = eval_cfg.get("suite_name", "eval_suite")
    output_dir = Path(eval_cfg.get("output_dir", f"outputs/eval/{suite_name}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"))
    output_dir.mkdir(parents=True, exist_ok=True)

    if dry_run:
        logger.info(f"[DRY-RUN] Evaluation suite: {suite_name}")
        models = eval_cfg.get("models", [])
        envs = eval_cfg.get("environments", [])
        logger.info(f"  Models ({len(models)}): {[m['name'] for m in models]}")
        logger.info(f"  Environments ({len(envs)}): {[(e['name'], e.get('split','test')) for e in envs]}")
        print(f"[DRY-RUN] Evaluation suite: {suite_name}")
        print(f"  Models ({len(models)}): {[m['name'] for m in models]}")
        print(f"  Environments ({len(envs)}): {[(e['name'], e.get('split','test')) for e in envs]}")
        return str(output_dir)

    results = {}
    for model in eval_cfg.get("models", []):
        model_name = model["name"]
        model_results = []
        for env_cfg in eval_cfg.get("environments", []):
            env_name = env_cfg["name"]
            env_split = env_cfg.get("split", "test")

            if smoke:
                env_results = _eval_smoke(env_name, env_split, model, eval_cfg)
            else:
                env_results = _eval_env(env_name, env_split, model, eval_cfg)

            model_results.extend(env_results)
        results[model_name] = model_results

    # Save results
    raw_dir = output_dir / "raw_results"
    raw_dir.mkdir(parents=True, exist_ok=True)
    with open(raw_dir / "all_results.json", "w") as f:
        json.dump(results, f, indent=2, default=str)

    metrics = compute_metrics(results)
    with open(output_dir / "metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)

    # Per-task results
    with open(output_dir / "per_task_results.jsonl", "w") as f:
        for model_name, model_results in results.items():
            for r in model_results:
                r["model"] = model_name
                f.write(json.dumps(r, default=str) + "\n")

    build_report(eval_cfg, metrics, output_dir)

    # Manifest
    manifest = {
        "suite_name": suite_name,
        "timestamp": datetime.now().isoformat(),
        "dry_run": dry_run,
        "smoke": smoke,
        "num_models": len(eval_cfg.get("models", [])),
        "num_environments": len(eval_cfg.get("environments", [])),
    }
    with open(output_dir / "eval_manifest.json", "w") as f:
        json.dump(manifest, f, indent=2)

    logger.info(f"Evaluation complete: {output_dir}")
    return str(output_dir)


def _eval_env(env_name: str, split: str, model: dict, eval_cfg: dict) -> list[dict]:
    from gui_skill_lab.envs.env_registry import get_env
    from gui_skill_lab.inference.policy_runner import PolicyRunner

    env_cls = get_env(env_name)
    env = env_cls(split=split, dry_run=True)
    tasks = env.get_tasks(split)
    if not tasks:
        logger.warning(f"No tasks for {env_name}/{split}. Env may not be installed.")
        return []

    runner = PolicyRunner(
        skillbank_path=eval_cfg.get("skillbank", {}).get("path", ""),
        model_path=model["path"],
        top_k_skills=eval_cfg.get("skillbank", {}).get("top_k_skills", 5),
        dry_run=True,
    )

    results = []
    for task in tasks[:3]:
        result = runner.step(task["instruction"])
        results.append({"task_id": task["task_id"], "success": False,
                       "result": result, "note": "mock_env"})
    return results


def _eval_smoke(env_name: str, split: str, model: dict, eval_cfg: dict) -> list[dict]:
    return [{"task_id": "smoke_0", "success": False, "note": "smoke_run"}]
