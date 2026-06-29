"""Multimodal skill package schemas."""

from typing import Optional
from pydantic import BaseModel, Field


class StateCard(BaseModel):
    state_id: str
    name: str
    procedure_step_ref: Optional[str] = None

    when_to_use: list[str] = Field(default_factory=list)
    when_not_to_use: list[str] = Field(default_factory=list)
    visible_cues: list[str] = Field(default_factory=list)
    verification_cues: list[str] = Field(default_factory=list)

    expected_action_types: list[str] = Field(default_factory=list)
    risk_notes: list[str] = Field(default_factory=list)

    keyframe_ids: list[str] = Field(default_factory=list)
    metadata: dict = Field(default_factory=dict)


class KeyframeBundle(BaseModel):
    keyframe_id: str
    state_id: str
    source_trajectory_id: str
    source_segment_id: Optional[str] = None
    source_step_id: Optional[str] = None

    full_frame_path: Optional[str] = None
    focus_crop_path: Optional[str] = None
    before_frame_path: Optional[str] = None
    after_frame_path: Optional[str] = None

    crop_bbox: Optional[list[float]] = None
    visual_cue: Optional[str] = None
    verification_cue: Optional[str] = None

    metadata: dict = Field(default_factory=dict)


class MultimodalSkillPackage(BaseModel):
    skill_id: str
    name: str
    description: str

    platform_scope: list[str] = Field(default_factory=list)
    domain_scope: list[str] = Field(default_factory=list)
    app_scope: list[str] = Field(default_factory=list)
    source_datasets: list[str] = Field(default_factory=list)
    source_trajectory_ids: list[str] = Field(default_factory=list)
    source_segment_ids: list[str] = Field(default_factory=list)

    when_to_use: list[str] = Field(default_factory=list)
    when_not_to_use: list[str] = Field(default_factory=list)
    preconditions: list[str] = Field(default_factory=list)
    procedure: list[str] = Field(default_factory=list)
    verification: list[str] = Field(default_factory=list)
    failure_modes: list[str] = Field(default_factory=list)

    state_cards: list[StateCard] = Field(default_factory=list)
    keyframes: list[KeyframeBundle] = Field(default_factory=list)
    examples: list[dict] = Field(default_factory=list)
    negatives: list[dict] = Field(default_factory=list)
    utility_scores: dict = Field(default_factory=dict)
    metadata: dict = Field(default_factory=dict)
