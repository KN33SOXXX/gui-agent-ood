"""Dataset inspection report schema."""

from pydantic import BaseModel, Field


class DatasetInspectionReport(BaseModel):
    dataset_name: str
    num_discovered: int = 0
    num_loadable: int = 0
    platform: str = ""
    domain_distribution: dict = Field(default_factory=dict)
    app_distribution: dict = Field(default_factory=dict)
    avg_trajectory_length: float = 0.0
    num_missing_screenshots: int = 0
    num_missing_ui_trees: int = 0
    num_missing_dom: int = 0
    action_type_distribution: dict = Field(default_factory=dict)
    notes: list[str] = Field(default_factory=list)
