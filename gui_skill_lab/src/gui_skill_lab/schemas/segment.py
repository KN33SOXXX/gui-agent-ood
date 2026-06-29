"""Procedural segment — output of trajectory segmenter."""

from typing import Optional
from pydantic import BaseModel, Field
from gui_skill_lab.schemas.trajectory import UnifiedStep, UnifiedObservation


class ProceduralSegment(BaseModel):
    segment_id: str
    trajectory_id: str
    dataset: str
    platform: str
    instruction: str
    start_step_id: str
    end_step_id: str
    steps: list[UnifiedStep] = Field(default_factory=list)

    segment_type: Optional[str] = None
    intent_summary: Optional[str] = None
    action_pattern: list[str] = Field(default_factory=list)
    before_state: Optional[UnifiedObservation] = None
    after_state: Optional[UnifiedObservation] = None
    metadata: dict = Field(default_factory=dict)
