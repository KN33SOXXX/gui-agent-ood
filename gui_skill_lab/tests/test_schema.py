"""Tests for unified schemas — serialization and deserialization."""

import json
import pytest
from gui_skill_lab.schemas.action import UnifiedAction
from gui_skill_lab.schemas.trajectory import UnifiedTrajectory, UnifiedStep, UnifiedObservation
from gui_skill_lab.schemas.segment import ProceduralSegment
from gui_skill_lab.schemas.skill import MultimodalSkillPackage, StateCard, KeyframeBundle


def test_unified_action_serialization():
    action = UnifiedAction(action_type="CLICK", x=0.5, y=0.3)
    d = action.model_dump()
    assert d["action_type"] == "CLICK"
    assert d["x"] == 0.5

    # round-trip
    action2 = UnifiedAction(**d)
    assert action2.action_type == "CLICK"
    assert action2.x == 0.5


def test_unified_trajectory_roundtrip():
    traj = UnifiedTrajectory(
        trajectory_id="test-1",
        dataset="opencua",
        platform="desktop_ubuntu",
        instruction="Test task",
        steps=[
            UnifiedStep(
                step_id="test-1_step_0",
                action=UnifiedAction(action_type="CLICK", x=0.1, y=0.9),
                observation=UnifiedObservation(
                    observation_id="test-1_obs_0",
                    screenshot_path="/tmp/test.png",
                    text_summary="Test observation",
                ),
            )
        ],
    )
    d = traj.model_dump(mode="json")
    traj2 = UnifiedTrajectory(**d)
    assert traj2.trajectory_id == "test-1"
    assert len(traj2.steps) == 1
    assert traj2.steps[0].action.action_type == "CLICK"


def test_procedural_segment():
    seg = ProceduralSegment(
        segment_id="seg-1",
        trajectory_id="traj-1",
        dataset="opencua",
        platform="desktop_ubuntu",
        instruction="Test",
        start_step_id="step_0",
        end_step_id="step_2",
        steps=[
            UnifiedStep(step_id="step_0", action=UnifiedAction(action_type="CLICK", x=0.1, y=0.2)),
            UnifiedStep(step_id="step_1", action=UnifiedAction(action_type="TYPE", text="hello")),
        ],
        segment_type="form_fill_submit",
        action_pattern=["CLICK", "TYPE"],
    )
    d = seg.model_dump(mode="json")
    seg2 = ProceduralSegment(**d)
    assert seg2.segment_type == "form_fill_submit"
    assert len(seg2.steps) == 2


def test_multimodal_skill_package_serialization():
    skill = MultimodalSkillPackage(
        skill_id="skill_test",
        name="Test Skill",
        description="A test skill",
        platform_scope=["desktop_ubuntu"],
        source_datasets=["opencua"],
        source_trajectory_ids=["traj-1"],
        source_segment_ids=["seg-1"],
        when_to_use=["When UI shows form"],
        procedure=["Step 1: Click field", "Step 2: Type value"],
        verification=["Check result"],
        state_cards=[
            StateCard(
                state_id="skill_test_step_1",
                name="State: Click field",
                procedure_step_ref="step_1",
                visible_cues=["Input field visible"],
                verification_cues=["Field is focused"],
            )
        ],
        keyframes=[
            KeyframeBundle(
                keyframe_id="kf_1",
                state_id="skill_test_step_1",
                source_trajectory_id="traj-1",
                source_segment_id="seg-1",
                source_step_id="step_0",
                full_frame_path="/tmp/full.png",
                focus_crop_path="/tmp/crop.png",
                crop_bbox=[0.1, 0.2, 0.3, 0.4],
            )
        ],
        utility_scores={"overall": 0.75},
    )
    d = skill.model_dump(mode="json")
    skill2 = MultimodalSkillPackage(**d)
    assert skill2.skill_id == "skill_test"
    assert len(skill2.state_cards) == 1
    assert len(skill2.keyframes) == 1
    assert skill2.keyframes[0].crop_bbox == [0.1, 0.2, 0.3, 0.4]


def test_action_invalid_type_accepted():
    """UNKNOWN and custom types should still be accepted (robust to new datasets)."""
    action = UnifiedAction(action_type="CUSTOM_ACTION", x=0.5, y=0.5)
    assert action.action_type == "CUSTOM_ACTION"


def test_missing_optional_fields():
    """Schema should work with minimal fields."""
    action = UnifiedAction(action_type="CLICK")
    d = action.model_dump()
    assert d["x"] is None
    assert d["y"] is None

    obs = UnifiedObservation(observation_id="obs-1")
    assert obs.screenshot_path is None

    traj = UnifiedTrajectory(
        trajectory_id="t1",
        dataset="test",
        platform="test",
        instruction="do something",
    )
    assert len(traj.steps) == 0
