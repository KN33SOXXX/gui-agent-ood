"""Rollout worker — runs one episode of skill-conditioned policy."""

import logging
import json
from pathlib import Path
from datetime import datetime

logger = logging.getLogger(__name__)


class RolloutWorker:
    """Runs a single episode: env + policy loop."""

    def __init__(self, env, policy_runner, max_steps: int = 20,
                 temperature: float = 0.7, dry_run: bool = False):
        self.env = env
        self.runner = policy_runner
        self.max_steps = max_steps
        self.temperature = temperature
        self.dry_run = dry_run

    def run_episode(self, task: dict) -> dict:
        task_id = task["task_id"]
        instruction = task.get("instruction", "")

        if self.dry_run:
            return self._dry_episode(task_id, instruction)

        obs = self.env.reset(task_id)
        steps = []
        total_reward = 0.0
        final_status = "timeout"

        for step_idx in range(self.max_steps):
            obs_summary = obs.get("text_summary", "")
            obs_path = obs.get("observation_path", "")

            result = self.runner.step(
                instruction, obs_path, obs_summary,
                history=[s.get("parsed_action") for s in steps],
            )

            env_result = self.env.step({
                "action_type": getattr(result.get("action"), "action_type", "UNKNOWN") if result.get("action") else "UNKNOWN",
                "x": getattr(result.get("action"), "x", None) if result.get("action") else None,
                "y": getattr(result.get("action"), "y", None) if result.get("action") else None,
                "text": getattr(result.get("action"), "text", None) if result.get("action") else None,
            })

            reward = env_result.get("reward", 0.0)
            total_reward += reward

            step = {
                "step_id": step_idx,
                "observation_path": obs_path,
                "selected_skill": result.get("selected_skill"),
                "matched_state_card": result.get("state_id"),
                "model_output": result.get("raw_text", ""),
                "parsed_action": str(result.get("action")),
                "reward": reward,
                "info": env_result.get("info", {}),
            }
            steps.append(step)
            obs = env_result.get("observation", {})
            if env_result.get("done"):
                final_status = "success" if total_reward > 0 else "fail"
                break

        return {
            "episode_id": f"ep_{task_id}_{datetime.now().strftime('%Y%m%d_%H%M%S')}",
            "env": self.env.name,
            "task_id": task_id,
            "task_instruction": instruction,
            "split": getattr(self.env, "split", "train"),
            "steps": steps,
            "final_status": final_status,
            "total_reward": total_reward,
            "metrics": {},
        }

    def _dry_episode(self, task_id: str, instruction: str) -> dict:
        return {
            "episode_id": f"dry_{task_id}",
            "env": self.env.name,
            "task_id": task_id,
            "task_instruction": instruction,
            "split": getattr(self.env, "split", "train"),
            "steps": [{"step_id": 0, "reward": 0.0, "parsed_action": "DRY_RUN"}],
            "final_status": "dry_run",
            "total_reward": 0.0,
            "metrics": {},
        }
