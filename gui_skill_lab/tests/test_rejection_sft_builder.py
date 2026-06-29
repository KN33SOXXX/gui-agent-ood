"""Test rejection SFT data builder."""

import json
import tempfile
from pathlib import Path
from gui_skill_lab.rl_data.rejection_sft_builder import build_rejection_sft


def test_build_rejection_sft_dry_run():
    with tempfile.TemporaryDirectory() as d:
        out = Path(d) / "rejection.jsonl"
        result = build_rejection_sft("/nonexistent/rollouts", str(out), dry_run=True)
        assert Path(result).exists()


def test_build_rejection_sft_from_fixtures():
    with tempfile.TemporaryDirectory() as d:
        rollouts = Path(d) / "fixture_rollouts"
        eps_dir = rollouts / "episodes"
        eps_dir.mkdir(parents=True)
        ep = {
            "episode_id": "ep_001",
            "env": "mobilegym",
            "task_id": "t1",
            "task_instruction": "test task",
            "final_status": "success",
            "total_reward": 1.0,
            "steps": [
                {"step_id": 0, "observation_path": "", "selected_skill": "s1",
                 "parsed_action": "CLICK(0.5,0.5)", "reward": 1.0},
            ],
        }
        (eps_dir / "ep_001.json").write_text(json.dumps(ep))

        out = Path(d) / "rejection.jsonl"
        result = build_rejection_sft(str(rollouts), str(out),
                                      selection_cfg={"include_status": ["success"], "min_total_reward": 0.5})
        assert Path(result).exists()
        samples = [json.loads(l) for l in open(result)]
        assert len(samples) > 0
        assert samples[0]["sample_type"] == "rejection_sft"
