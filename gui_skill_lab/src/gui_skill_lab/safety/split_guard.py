"""Split guard — prevents train data from leaking into eval."""

import logging

logger = logging.getLogger(__name__)

EVAL_SPLITS = {"test", "heldout", "eval", "val"}


class SplitGuard:
    def __init__(self, allow_warning_only: bool = False):
        self.allow_warning = allow_warning_only

    def check_split(self, split: str, context: str = "") -> bool:
        """Returns True if split is safe to use. Raises or warns if eval split detected."""
        if split and split.lower() in EVAL_SPLITS:
            msg = f"EVAL split '{split}' detected in training context: {context}"
            if self.allow_warning:
                logger.warning(msg)
                return True
            raise ValueError(f"Split leak: {msg}")
        return True
