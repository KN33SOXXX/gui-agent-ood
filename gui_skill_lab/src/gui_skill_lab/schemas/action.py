"""Unified action schema — dataset-agnostic."""

from typing import ClassVar, Optional, Set
from pydantic import BaseModel, Field


class UnifiedAction(BaseModel):
    action_type: str
    x: Optional[float] = None
    y: Optional[float] = None
    text: Optional[str] = None
    keys: Optional[list[str]] = None
    direction: Optional[str] = None
    raw_action: Optional[dict] = None
    metadata: dict = Field(default_factory=dict)

    VALID_TYPES: ClassVar[Set[str]] = {
        "CLICK", "DOUBLE_CLICK", "RIGHT_CLICK", "TYPE", "SCROLL",
        "DRAG", "HOTKEY", "PRESS", "WAIT", "DONE", "FAIL",
        "BACK", "HOME", "SELECT", "UNKNOWN",
    }
