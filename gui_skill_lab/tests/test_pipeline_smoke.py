"""Full pipeline smoke test — 2-5 tiny trajectories produce at least 1 skill."""

import json
import tempfile
from pathlib import Path
from gui_skill_lab.utils.config import Config
from gui_skill_lab.mas.pipeline import extract_skills

# ponytail: minimal smoke test config using synthetic adapters
_SMOKE_CONFIG = {
    "project": {
        "name": "gui_skill_lab_smoke",
        "output_dir": "",  # will be set to tempdir
        "random_seed": 42,
    },
    "datasets": [
        {
            "name": "synthetic_opencua",
            "root": str(Path(__file__).parent / "fixtures" / "tiny_dataset"),
            "platform": "desktop_ubuntu",
            "max_trajectories": 10,
            "include_domains": [],
        },
        {
            "name": "synthetic_mind2web",
            "root": str(Path(__file__).parent / "fixtures" / "tiny_dataset"),
            "platform": "web",
            "split": "train",
            "max_trajectories": 10,
            "include_domains": [],
        },
    ],
    "sampling": {
        "strategy": "stratified",
        "max_total_trajectories": 20,
        "prefer_success": True,
    },
    "segmentation": {
        "min_segment_steps": 1,
        "max_segment_steps": 12,
        "drop_trivial_segments": False,  # allow all in smoke test
    },
    "clustering": {
        "backend": "heuristic",
        "min_cluster_size": 1,  # low threshold for tiny data
        "enable_cross_source_alignment": True,
    },
    "contrastive_mining": {
        "enable_positive_pairs": True,
        "enable_weak_negatives": True,
        "enable_hard_negatives": True,
    },
    "visual_grounding": {
        "enabled": True,
        "copy_images_to_skillbank": False,
        "generate_focus_crops": False,
        "crop_margin_ratio": 0.20,
        "max_keyframes_per_state": 1,
        "allow_text_only_fallback": True,
    },
    "mas": {
        "backend": "heuristic",
        "max_skills": 20,
    },
    "utility": {
        "enabled": True,
        "heldout_ratio": 0.2,
        "min_overall_score": 0.0,  # keep all for smoke
    },
    "audit": {
        "block_test_split": False,
        "fail_on_raw_replay": False,
        "fail_on_missing_source_ids": False,
    },
}


def test_pipeline_smoke():
    with tempfile.TemporaryDirectory() as tmpdir:
        config = dict(_SMOKE_CONFIG)
        config["project"]["output_dir"] = tmpdir
        cfg = Config(config)

        summary = extract_skills(cfg)

        assert summary["num_trajectories"] > 0, "Should load at least 1 trajectory"
        assert summary["num_segments"] > 0, "Should produce at least 1 segment"
        assert summary["num_drafted_skills"] >= 1, "Should draft at least 1 skill"
        assert Path(summary["output_path"]).exists()

        # Verify skillbank output
        manifest_path = Path(tmpdir) / "manifest.json"
        assert manifest_path.exists()
        with open(manifest_path) as f:
            manifest = json.load(f)
        assert manifest["num_skills"] >= 1

        # Verify skills directory
        skills_dir = Path(tmpdir) / "skills"
        assert skills_dir.exists()
        skill_dirs = list(skills_dir.iterdir())
        assert len(skill_dirs) >= 1
        for sd in skill_dirs:
            assert (sd / "skill.json").exists()
            assert (sd / "SKILL.md").exists()
            assert (sd / "state_cards.json").exists()
