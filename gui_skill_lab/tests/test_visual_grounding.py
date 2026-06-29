"""Test visual grounding — with and without images."""

import tempfile
from pathlib import Path
from gui_skill_lab.schemas.skill import MultimodalSkillPackage
from gui_skill_lab.schemas.segment import ProceduralSegment
from gui_skill_lab.schemas.trajectory import UnifiedStep
from gui_skill_lab.schemas.action import UnifiedAction
from gui_skill_lab.mas.visual_grounding_agent import VisualGroundingAgent


def test_visual_grounding_text_only_fallback():
    """Without images, should still produce state cards but mark visual_evidence=missing."""
    skill = MultimodalSkillPackage(
        skill_id="test_skill",
        name="Test",
        description="Test skill",
        source_segment_ids=["seg-1"],
        procedure=["Step 1: Click something"],
    )
    seg = ProceduralSegment(
        segment_id="seg-1",
        trajectory_id="traj-1",
        dataset="test",
        platform="test",
        instruction="Test instruction",
        start_step_id="s0",
        end_step_id="s1",
        steps=[
            UnifiedStep(step_id="s0", action=UnifiedAction(action_type="CLICK", x=0.5, y=0.5)),
        ],
        action_pattern=["CLICK"],
    )

    with tempfile.TemporaryDirectory() as tmpdir:
        agent = VisualGroundingAgent(
            copy_images_to_skillbank=False,
            generate_focus_crops=False,
            allow_text_only_fallback=True,
        )
        result = agent.run([skill], [seg], tmpdir)
        assert len(result) == 1
        assert len(result[0].state_cards) >= 0  # may have state cards
        assert result[0].metadata.get("visual_evidence") == "missing", \
            "Should mark visual_evidence as missing when no images"


def test_visual_grounding_generates_state_cards():
    """Should generate state cards for each procedure step."""
    skill = MultimodalSkillPackage(
        skill_id="test_skill_2",
        name="Test Skill 2",
        description="Test",
        source_segment_ids=["seg-1"],
        procedure=["Step 1: Click field", "Step 2: Type value", "Step 3: Submit"],
    )
    seg = ProceduralSegment(
        segment_id="seg-1",
        trajectory_id="traj-1",
        dataset="test",
        platform="test",
        instruction="Test",
        start_step_id="s0",
        end_step_id="s2",
        steps=[
            UnifiedStep(step_id="s0", action=UnifiedAction(action_type="CLICK", x=0.1, y=0.1)),
            UnifiedStep(step_id="s1", action=UnifiedAction(action_type="TYPE", text="test")),
            UnifiedStep(step_id="s2", action=UnifiedAction(action_type="CLICK", x=0.9, y=0.9)),
        ],
        action_pattern=["CLICK", "TYPE", "CLICK"],
    )

    with tempfile.TemporaryDirectory() as tmpdir:
        agent = VisualGroundingAgent(
            copy_images_to_skillbank=False,
            generate_focus_crops=False,
            allow_text_only_fallback=True,
        )
        result = agent.run([skill], [seg], tmpdir)
        assert len(result) == 1
        # state cards generated per procedure step
        assert len(result[0].state_cards) == len(skill.procedure)
