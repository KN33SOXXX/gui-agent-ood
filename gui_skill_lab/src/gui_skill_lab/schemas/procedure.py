"""Procedure cluster schema."""

from pydantic import BaseModel, Field


class ProcedureCluster(BaseModel):
    cluster_id: str
    procedure_type: str
    platforms: list[str] = Field(default_factory=list)
    domains: list[str] = Field(default_factory=list)
    apps: list[str] = Field(default_factory=list)
    websites: list[str] = Field(default_factory=list)
    segment_ids: list[str] = Field(default_factory=list)
    representative_segment_ids: list[str] = Field(default_factory=list)
    positive_pairs: list[tuple[str, str]] = Field(default_factory=list)
    weak_negative_ids: list[str] = Field(default_factory=list)
    hard_negative_ids: list[str] = Field(default_factory=list)
    failure_risk_notes: list[str] = Field(default_factory=list)
    metadata: dict = Field(default_factory=dict)
