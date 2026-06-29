"""Test skill export — skill.json, SKILL.md, state_cards.json, keyframes dir."""

import tempfile
from pathlib import Path
from gui_skill_lab.schemas.skill import MultimodalSkillPackage, StateCard
from gui_skill_lab.mas.skill_library_manager import SkillLibraryManager


def test_skill_export_creates_files():
    skill = MultimodalSkillPackage(
        skill_id="test_export",
        name="Export Test Skill",
        description="A skill for testing export",
        platform_scope=["desktop_ubuntu"],
        source_datasets=["opencua"],
        source_trajectory_ids=["traj-1"],
        source_segment_ids=["seg-1"],
        when_to_use=["When form is visible"],
        procedure=["Step 1: Do something"],
        verification=["Check result"],
        failure_modes=["Wrong element"],
        state_cards=[
            StateCard(
                state_id="test_export_step_1",
                name="State: Do something",
                visible_cues=["Element visible"],
            )
        ],
        utility_scores={"overall": 0.7},
    )

    with tempfile.TemporaryDirectory() as tmpdir:
        manager = SkillLibraryManager()
        out = manager.run([skill], tmpdir)

        # Check files exist
        assert (Path(out) / "manifest.json").exists()
        assert (Path(out) / "skill_index.json").exists()
        assert (Path(out) / "tag_index.json").exists()
        assert (Path(out) / "source_index.json").exists()
        assert (Path(out) / "audit_report.json").exists()

        skill_dir = Path(out) / "skills" / "test_export"
        assert skill_dir.exists()
        assert (skill_dir / "skill.json").exists()
        assert (skill_dir / "SKILL.md").exists()
        assert (skill_dir / "state_cards.json").exists()
        assert (skill_dir / "keyframes").exists()

        # Check content
        import json
        with open(skill_dir / "skill.json") as f:
            data = json.load(f)
        assert data["skill_id"] == "test_export"
        assert data["name"] == "Export Test Skill"

        with open(skill_dir / "SKILL.md") as f:
            md = f.read()
        assert "Export Test Skill" in md
        assert "When to Use" in md

        with open(skill_dir / "state_cards.json") as f:
            cards = json.load(f)
        assert len(cards) == 1
        assert cards[0]["state_id"] == "test_export_step_1"
