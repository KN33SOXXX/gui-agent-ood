"""Unified trajectory, observation, and step schemas."""

from typing import Optional
from pydantic import BaseModel, Field


class UnifiedObservation(BaseModel):
    observation_id: str
    screenshot_path: Optional[str] = None
    ui_tree_path: Optional[str] = None
    dom_path: Optional[str] = None
    text_summary: Optional[str] = None
    width: Optional[int] = None
    height: Optional[int] = None
    metadata: dict = Field(default_factory=dict)


class UnifiedStep(BaseModel):
    step_id: str
    observation: Optional[UnifiedObservation] = None
    action: "Optional[UnifiedAction]" = None
    before_observation: Optional[UnifiedObservation] = None
    after_observation: Optional[UnifiedObservation] = None
    metadata: dict = Field(default_factory=dict)


class UnifiedTrajectory(BaseModel):
    trajectory_id: str
    dataset: str
    platform: str
    domain: Optional[str] = None
    app: Optional[str] = None
    website: Optional[str] = None
    instruction: str
    split: Optional[str] = None
    task_completed: Optional[bool] = None
    steps: list[UnifiedStep] = Field(default_factory=list)
    metadata: dict = Field(default_factory=dict)


# resolve forward ref
from gui_skill_lab.schemas.action import UnifiedAction  # noqa: E402
UnifiedStep.model_rebuild()
