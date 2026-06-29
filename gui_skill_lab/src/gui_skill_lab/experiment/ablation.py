"""Ablation config helpers."""

import logging

logger = logging.getLogger(__name__)


def build_ablation_configs(base_config: dict, ablations: list[dict]) -> list[dict]:
    """Build a list of configs for controlled ablation experiments.
    ponytail: each ablation overrides one key in base config."""
    configs = [dict(base_config)]
    for ab in ablations:
        new_cfg = dict(base_config)
        for k, v in ab.items():
            new_cfg[k] = v
        configs.append(new_cfg)
    return configs
