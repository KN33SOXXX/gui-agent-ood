"""Trajectory logger — saves rollout episodes."""

import json
from pathlib import Path


class TrajectoryLogger:
    def __init__(self, output_dir: str):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def save_episode(self, episode: dict):
        path = self.output_dir / f"{episode['episode_id']}.json"
        with open(path, "w") as f:
            json.dump(episode, f, indent=2, default=str)
        return str(path)
