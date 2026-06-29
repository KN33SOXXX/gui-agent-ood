"""Test preference pair builder."""

import json
import tempfile
from pathlib import Path
from gui_skill_lab.rl_data.preference_pair_builder import build_preference_pairs


def test_build_preference_pairs_dry_run():
    with tempfile.TemporaryDirectory() as d:
        out = Path(d) / "pairs.jsonl"
        result = build_preference_pairs("/nonexistent", str(out), dry_run=True)
        assert Path(result).exists()


def test_build_preference_pairs_from_fixtures():
    with tempfile.TemporaryDirectory() as d:
        rollouts = Path(d) / "fixture_rollouts"
        eps_dir = rollouts / "episodes"
        eps_dir.mkdir(parents=True)

        success_ep = {"episode_id": "ep_s", "task_id": "t1", "task_instruction": "test",
                       "final_status": "success", "total_reward": 1.0}
        fail_ep = {"episode_id": "ep_f", "task_id": "t1", "task_instruction": "test",
                    "final_status": "fail", "total_reward": 0.0}
        (eps_dir / "ep_s.json").write_text(json.dumps(success_ep))
        (eps_dir / "ep_f.json").write_text(json.dumps(fail_ep))

        out = Path(d) / "pairs.jsonl"
        result = build_preference_pairs(str(rollouts), str(out))
        assert Path(result).exists()
        pairs = [json.loads(l) for l in open(result)]
        assert len(pairs) > 0
        assert pairs[0]["pair_id"] == "pair_t1"
