"""Action parser — parses model output into unified action."""

import re
import logging
from typing import Optional
from gui_skill_lab.schemas.action import UnifiedAction

logger = logging.getLogger(__name__)

# ponytail: regex-based parsing, robust to format variations
_RE_SELECT_SKILL = re.compile(r"SELECT_SKILL:\s*(\S+)")
_RE_STATE = re.compile(r"STATE:\s*(\S+)")
_RE_SUBGOAL = re.compile(r"SUBGOAL:\s*(.+)")
_RE_ACTION = re.compile(r"ACTION:\s*(.+)")
_RE_CLICK = re.compile(r"CLICK\s*\(\s*([\d.]+)\s*,\s*([\d.]+)\s*\)", re.IGNORECASE)
_RE_TYPE = re.compile(r"TYPE\s*\(\s*(.+)\s*\)", re.IGNORECASE)
_RE_SCROLL = re.compile(r"SCROLL\s*\(\s*(\w+)\s*\)", re.IGNORECASE)
_RE_HOTKEY = re.compile(r"HOTKEY\s*\(\s*(.+)\s*\)", re.IGNORECASE)


def parse_model_output(text: str) -> dict:
    """Parse structured output from VLM. Returns dict with skill, state, subgoal, action."""
    result = {
        "selected_skill": _re_first(_RE_SELECT_SKILL, text),
        "state_id": _re_first(_RE_STATE, text),
        "subgoal": _re_first(_RE_SUBGOAL, text),
        "action": None,
        "raw_text": text,
    }

    action_text = _re_first(_RE_ACTION, text)
    if action_text:
        result["action"] = parse_action_text(action_text.strip())

    return result


def parse_action_text(text: str) -> UnifiedAction:
    """Parse action text like 'CLICK(0.42,0.51)' into UnifiedAction."""
    upper = text.strip().upper()

    # DONE / FAIL / WAIT
    if upper in ("DONE", "FAIL", "WAIT"):
        return UnifiedAction(action_type=upper)

    # CLICK(x,y)
    m = _RE_CLICK.search(text)
    if m:
        return UnifiedAction(action_type="CLICK", x=float(m.group(1)), y=float(m.group(2)))

    # DOUBLE_CLICK(x,y)
    m = re.search(r"DOUBLE_CLICK\s*\(\s*([\d.]+)\s*,\s*([\d.]+)\s*\)", text, re.IGNORECASE)
    if m:
        return UnifiedAction(action_type="DOUBLE_CLICK", x=float(m.group(1)), y=float(m.group(2)))

    # TYPE(text)
    m = _RE_TYPE.search(text)
    if m:
        return UnifiedAction(action_type="TYPE", text=m.group(1).strip().strip("'\""))

    # SCROLL(direction)
    m = _RE_SCROLL.search(text)
    if m:
        return UnifiedAction(action_type="SCROLL", direction=m.group(1).lower())

    # HOTKEY(keys)
    m = _RE_HOTKEY.search(text)
    if m:
        keys = [k.strip() for k in m.group(1).split("+")]
        return UnifiedAction(action_type="HOTKEY", keys=keys)

    logger.warning(f"Unparseable action: {text[:100]}")
    return UnifiedAction(action_type="UNKNOWN", metadata={"raw": text})


def _re_first(pattern, text: str) -> Optional[str]:
    m = pattern.search(text)
    return m.group(1).strip() if m else None
