"""Action sanity checker — validates action before execution."""

import logging
from gui_skill_lab.schemas.action import UnifiedAction

logger = logging.getLogger(__name__)


def check_action_sanity(action: UnifiedAction) -> list[str]:
    """Return list of warnings for suspicious actions."""
    warnings = []
    if action.action_type == "CLICK" or action.action_type == "DOUBLE_CLICK":
        if action.x is None or action.y is None:
            warnings.append("Click action missing coordinates")
        elif not (0 <= action.x <= 1 and 0 <= action.y <= 1):
            warnings.append(f"Coordinates outside [0,1]: ({action.x}, {action.y})")
        elif action.x == 0.0 and action.y == 0.0:
            warnings.append("Suspicious (0,0) coordinates")

    if action.action_type == "TYPE" and not action.text:
        warnings.append("TYPE action has no text")

    if action.action_type == "UNKNOWN":
        warnings.append("Unknown action type")

    if action.action_type in ("DONE", "FAIL") and action.x is None and action.y is None:
        pass  # ok for terminal actions

    return warnings
