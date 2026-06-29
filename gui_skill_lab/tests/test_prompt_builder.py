"""Test prompt builder constructs correct formats."""

from gui_skill_lab.inference.prompt_builder import PromptBuilder
from gui_skill_lab.schemas.skill import MultimodalSkillPackage, StateCard


def test_prompt_builder_basic():
    builder = PromptBuilder()
    prompt = builder.build(
        instruction="Search for a product",
        observation_path="/tmp/screen.png",
    )
    assert prompt["system"]
    assert "Search for a product" in prompt["user"]
    assert "/tmp/screen.png" in prompt["images"]


def test_prompt_builder_with_skill():
    builder = PromptBuilder()
    skill = MultimodalSkillPackage(
        skill_id="s1", name="Search", description="Search and filter",
        procedure=["Step 1: Type query", "Step 2: Click search"],
        preconditions=["Search bar visible"],
    )
    prompt = builder.build(instruction="Find item", skill=skill)
    assert "Search" in prompt["user"]
    assert "Type query" in prompt["user"]
    assert "Step 2" in prompt["user"]


def test_prompt_builder_with_state_card():
    builder = PromptBuilder()
    state = StateCard(
        state_id="st1", name="Input state",
        visible_cues=["input field", "cursor"], verification_cues=["text entered"],
    )
    prompt = builder.build(instruction="Type text", state_card=state)
    assert "input field" in prompt["user"]
    assert "cursor" in prompt["user"]


def test_prompt_builder_no_image():
    builder = PromptBuilder()
    prompt = builder.build(instruction="test")
    assert prompt["images"] == []
