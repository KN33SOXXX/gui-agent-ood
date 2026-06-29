"""Leakage guard — checks that eval data doesn't enter training."""

import logging

logger = logging.getLogger(__name__)

FORBIDDEN_ENVS_IN_TRAINING = {"mobilegym": "test", "osworld": "heldout",
                                "macosworld": "*", "androidworld": "*"}


class LeakageGuard:
    def __init__(self, allow_warning_only: bool = False):
        self.allow_warning = allow_warning_only

    def check_env_for_training(self, env_name: str, split: str = "train") -> bool:
        """Check if an env/split combo is safe for training data."""
        forbidden_split = FORBIDDEN_ENVS_IN_TRAINING.get(env_name)
        if forbidden_split is None:
            return True
        if forbidden_split == "*":
            msg = f"{env_name} is OOD-only. Should NOT enter training."
            if self.allow_warning:
                logger.warning(msg)
                return True
            raise ValueError(msg)
        if split == forbidden_split:
            msg = f"{env_name}/{split} is eval split. Should NOT enter training."
            if self.allow_warning:
                logger.warning(msg)
                return True
            raise ValueError(msg)
        return True

    def check_source_ids(self, source_ids: list[str], eval_ids: set[str],
                          context: str = "") -> bool:
        overlap = set(source_ids) & eval_ids
        if overlap:
            msg = f"Leakage: {len(overlap)} eval IDs in {context}"
            if self.allow_warning:
                logger.warning(msg)
                return True
            raise ValueError(msg)
        return True
