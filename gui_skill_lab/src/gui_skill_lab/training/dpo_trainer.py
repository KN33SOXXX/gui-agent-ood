"""Stubs for DPO and GRPO trainers — interface defined, full impl later."""

import logging

logger = logging.getLogger(__name__)


def run_dpo_training(model_cfg: dict, data_cfg: dict, training_cfg: dict,
                     runtime: dict) -> str:
    output_dir = training_cfg.get("output_dir", "outputs/models/model_mobile_pref_v1_5")
    dry_run = runtime.get("dry_run", False)
    smoke = runtime.get("smoke", False)

    if dry_run:
        logger.info(f"[DRY-RUN] DPO training: model={model_cfg.get('model_name_or_path')}, "
                    f"data={data_cfg.get('train_jsonl')}, output={output_dir}")
        return output_dir

    if smoke:
        logger.info(f"[SMOKE] DPO: would train 1 step -> {output_dir}")
        return output_dir

    logger.warning("DPO full training not yet implemented. "
                   "Interface ready. To implement: load preference pairs, run DPO trainer.")
    return output_dir


def run_grpo_training(model_cfg: dict, data_cfg: dict, training_cfg: dict,
                      runtime: dict) -> str:
    output_dir = training_cfg.get("output_dir", "outputs/models/model_mobile_rl_v1")
    dry_run = runtime.get("dry_run", False)
    smoke = runtime.get("smoke", False)

    if dry_run:
        logger.info(f"[DRY-RUN] GRPO training: model={model_cfg.get('model_name_or_path')}, "
                    f"data={data_cfg.get('train_jsonl')}, output={output_dir}")
        return output_dir

    if smoke:
        logger.info(f"[SMOKE] GRPO: would run 1 group -> {output_dir}")
        return output_dir

    logger.warning("GRPO training not yet implemented. Interface ready. "
                   "TODO: implement group-based policy gradient with reward normalization.")
    return output_dir
