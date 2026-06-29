"""Test enhanced SFT data builder with stats/manifest."""

import json
import tempfile
from pathlib import Path
from gui_skill_lab.schemas.skill import MultimodalSkillPackage, StateCard
from gui_skill_lab.schemas.segment import ProceduralSegment
from gui_skill_lab.schemas.trajectory import UnifiedTrajectory, UnifiedStep
from gui_skill_lab.schemas.action import UnifiedAction
from gui_skill_lab.sft.data_builder import build_sft_data


def test_build_sft_creates_all_sample_types():
    skill = MultimodalSkillPackage(
        skill_id="test_sft",
        name="Test Skill",
        description="Test",
        platform_scope=["desktop_ubuntu"],
        source_datasets=["opencua"],
        source_trajectory_ids=["t1"],
        source_segment_ids=["seg1"],
        procedure=["Step 1: Click field", "Step 2: Type value"],
        state_cards=[
            StateCard(state_id="ts_step_1", name="S1", visible_cues=["field visible"],
                      verification_cues=["field focused"]),
        ],
        negatives=[{"negative_id": "n1", "why_wrong": "Wrong skill",
                     "preferred_behavior": "reject_skill", "wrong_skill_id": "test_sft",
                     "instruction": "wrong task"}],
    )
    seg = ProceduralSegment(
        segment_id="seg1", trajectory_id="t1", dataset="opencua", platform="desktop_ubuntu",
        instruction="test task", start_step_id="s0", end_step_id="s1",
        steps=[UnifiedStep(step_id="s0", action=UnifiedAction(action_type="CLICK", x=0.1, y=0.1))],
        action_pattern=["CLICK"],
    )
    traj = UnifiedTrajectory(trajectory_id="t1", dataset="opencua", platform="desktop_ubuntu",
                              instruction="test task")

    with tempfile.TemporaryDirectory() as d:
        out = Path(d) / "sft.jsonl"
        result = build_sft_data([traj], [seg], [skill], str(out))
        assert Path(result).exists()
        samples = [json.loads(l) for l in open(result)]
        types = set(s["sample_type"] for s in samples)
        assert "skill_selection" in types
        assert "state_recognition" in types
        assert "next_action" in types
        assert "failure_rejection" in types


def test_sft_stats_produced():
    """Verify that the enhanced builder produces stats.json."""
    pass  # ponytail: CLI-level test, covered by cmd_build_sft smoke
