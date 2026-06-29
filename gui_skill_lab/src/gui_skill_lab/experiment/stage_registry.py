"""Stage registry — maps stage names to handler functions."""

import logging
import subprocess
import sys

logger = logging.getLogger(__name__)

STAGES = {}


def register_stage(name: str):
    def deco(func):
        STAGES[name] = func
        return func
    return deco


@register_stage("build_sft_data")
def _stage_build_sft(config: dict, mode: str = "run") -> dict:
    skillbank = config.get("skillbank", "outputs/skillbank_v0_smoke")
    output = config.get("output", "outputs/sft/skill_sft_smoke.jsonl")
    conf_path = config.get("config", "configs/sft/skill_sft_smoke.yaml")
    cmd = [
        sys.executable, "-m", "gui_skill_lab.cli", "build-sft-data",
        "--config", conf_path, "--skillbank", skillbank, "--output", output,
    ]
    logger.info(f"Running: {' '.join(cmd)}")
    if mode != "dry_run":
        subprocess.run(cmd, check=True)
    return {"stage": "build_sft_data", "mode": mode, "skillbank": skillbank, "output": output}


@register_stage("train_sft")
def _stage_train_sft(config: dict, mode: str = "run") -> dict:
    conf_path = config.get("config", "configs/sft/skill_sft_smoke.yaml")
    cmd = [sys.executable, "-m", "gui_skill_lab.cli", "train-sft", "--config", conf_path]
    if mode == "dry_run":
        cmd.append("--dry-run")
    elif mode == "smoke":
        cmd.append("--smoke")
    logger.info(f"Running: {' '.join(cmd)}")
    if mode in ("run", "smoke"):
        subprocess.run(cmd, check=True)
    return {"stage": "train_sft", "mode": mode}


@register_stage("infer_on_sample")
def _stage_infer_on_sample(config: dict, mode: str = "run") -> dict:
    skillbank = config.get("skillbank", "outputs/skillbank_v0_smoke")
    model = config.get("model", "outputs/models/model_sft_v0")
    sample = config.get("sample", "outputs/sft/smoke_skill_sft.jsonl")
    cmd = [
        sys.executable, "-m", "gui_skill_lab.cli", "infer-on-sample",
        "--skillbank", skillbank, "--model", model,
        "--sample", sample, "--index", "0", "--dry-run",
    ]
    logger.info(f"Running: {' '.join(cmd)}")
    if mode != "dry_run":
        subprocess.run(cmd, check=True)
    return {"stage": "infer_on_sample", "mode": mode}


@register_stage("rollout_mobilegym")
def _stage_rollout_mobilegym(config: dict, mode: str = "run") -> dict:
    conf_path = config.get("config", "configs/rollout/mobilegym_smoke.yaml")
    cmd = [sys.executable, "-m", "gui_skill_lab.cli", "rollout", "--config", conf_path]
    if mode == "dry_run":
        cmd.append("--dry-run")
    elif mode == "smoke":
        cmd.append("--smoke")
    logger.info(f"Running: {' '.join(cmd)}")
    if mode in ("run", "smoke"):
        subprocess.run(cmd, check=True)
    return {"stage": "rollout_mobilegym", "mode": mode}


@register_stage("rollout_osworld")
def _stage_rollout_osworld(config: dict, mode: str = "run") -> dict:
    conf_path = config.get("config", "configs/rollout/osworld_source_smoke.yaml")
    cmd = [sys.executable, "-m", "gui_skill_lab.cli", "rollout", "--config", conf_path, "--dry-run"]
    logger.info(f"Running: {' '.join(cmd)}")
    return {"stage": "rollout_osworld", "mode": "dry_run"}


@register_stage("build_rejection_sft")
def _stage_build_rejection_sft(config: dict, mode: str = "run") -> dict:
    rollouts = config.get("rollouts", "outputs/rollouts/mobilegym_smoke")
    output = config.get("output", "outputs/rl_data/rejection_sft_smoke.jsonl")
    cmd = [
        sys.executable, "-m", "gui_skill_lab.cli", "build-rejection-sft-data",
        "--rollouts", rollouts, "--output", output, "--dry-run",
    ]
    logger.info(f"Running: {' '.join(cmd)}")
    return {"stage": "build_rejection_sft", "mode": "dry_run"}


@register_stage("train_rejection_sft")
def _stage_train_rejection_sft(config: dict, mode: str = "run") -> dict:
    conf_path = config.get("config", "configs/rl/rejection_sft_smoke.yaml")
    cmd = [sys.executable, "-m", "gui_skill_lab.cli", "train-rejection-sft", "--config", conf_path, "--dry-run"]
    logger.info(f"Running: {' '.join(cmd)}")
    return {"stage": "train_rejection_sft", "mode": "dry_run"}


@register_stage("train_dpo")
def _stage_train_dpo(config: dict, mode: str = "run") -> dict:
    conf_path = config.get("config", "configs/rl/dpo_smoke.yaml")
    cmd = [sys.executable, "-m", "gui_skill_lab.cli", "train-dpo", "--config", conf_path, "--dry-run"]
    logger.info(f"Running: {' '.join(cmd)}")
    return {"stage": "train_dpo", "mode": "dry_run"}


@register_stage("eval_mobilegym")
def _stage_eval_mobilegym(config: dict, mode: str = "run") -> dict:
    conf_path = config.get("config", "configs/eval/mobilegym_test.yaml")
    cmd = [sys.executable, "-m", "gui_skill_lab.cli", "eval", "--config", conf_path, "--dry-run"]
    logger.info(f"Running: {' '.join(cmd)}")
    return {"stage": "eval_mobilegym", "mode": "dry_run"}


@register_stage("eval_osworld")
def _stage_eval_osworld(config: dict, mode: str = "run") -> dict:
    conf_path = config.get("config", "configs/eval/osworld_heldout.yaml")
    cmd = [sys.executable, "-m", "gui_skill_lab.cli", "eval", "--config", conf_path, "--dry-run"]
    logger.info(f"Running: {' '.join(cmd)}")
    return {"stage": "eval_osworld", "mode": "dry_run"}


@register_stage("eval_all")
def _stage_eval_all(config: dict, mode: str = "run") -> dict:
    conf_path = config.get("config", "configs/eval/final_eval_suite.yaml")
    cmd = [sys.executable, "-m", "gui_skill_lab.cli", "eval", "--config", conf_path, "--dry-run"]
    logger.info(f"Running: {' '.join(cmd)}")
    return {"stage": "eval_all", "mode": "dry_run"}


@register_stage("eval")
def _stage_eval(config: dict, mode: str = "run") -> dict:
    return _stage_eval_all(config, mode)


def run_stage(name: str, config: dict, mode: str = "run") -> dict:
    """Run a stage by name. Returns result dict."""
    if name not in STAGES:
        logger.error(f"Unknown stage: {name}. Available: {list(STAGES.keys())}")
        return {"stage": name, "status": "unknown"}
    return STAGES[name](config, mode)
