"""Test rollout episode schema."""

import json
from datetime import datetime


def test_episode_schema():
    ep = {
        "episode_id": "ep_test",
        "env": "mobilegym",
        "task_id": "task_1",
        "task_instruction": "Do something",
        "split": "train",
        "initial_state_id": "init",
        "model_id": "model_v0",
        "skillbank_id": "sb_v0",
        "steps": [
            {
                "step_id": 0,
                "observation_path": "/tmp/obs.png",
                "selected_skill": "skill_1",
                "matched_state_card": "state_1",
                "model_output": "CLICK(0.5,0.5)",
                "parsed_action": "CLICK(0.5,0.5)",
                "env_action": "click at (0.5, 0.5)",
                "reward": 1.0,
                "info": {},
            }
        ],
        "final_status": "success",
        "total_reward": 1.0,
        "metrics": {},
    }
    # round-trip
    s = json.dumps(ep, default=str)
    ep2 = json.loads(s)
    assert ep2["episode_id"] == "ep_test"
    assert ep2["final_status"] == "success"
    assert len(ep2["steps"]) == 1
    assert ep2["steps"][0]["reward"] == 1.0


def test_episode_schema_all_statuses():
    for status in ["success", "fail", "partial", "false_done", "side_effect", "timeout", "invalid_action"]:
        ep = {"episode_id": f"ep_{status}", "final_status": status, "steps": [], "total_reward": 0.0}
        assert ep["final_status"] == status
