"""Rollout manager — orchestrates multi-episode rollouts."""

import json
import logging
from pathlib import Path
from datetime import datetime
from gui_skill_lab.rollout.rollout_worker import RolloutWorker

logger = logging.getLogger(__name__)


class RolloutManager:
    def __init__(self, env, policy_runner, sampling_cfg: dict, output_dir: str,
                 dry_run: bool = False, smoke: bool = False):
        self.env = env
        self.sampling_cfg = sampling_cfg
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.dry_run = dry_run
        self.smoke = smoke

        self.worker = RolloutWorker(
            env, policy_runner,
            max_steps=sampling_cfg.get("max_steps_per_episode", 20),
            temperature=sampling_cfg.get("temperature", 0.7),
            dry_run=dry_run,
        )

    def run(self) -> str:
        tasks = self.env.get_tasks(self.env.split if hasattr(self.env, "split") else "train")
        if self.smoke:
            tasks = tasks[:1]

        logger.info(f"RolloutManager: {len(tasks)} tasks, smoke={self.smoke}, dry_run={self.dry_run}")

        episodes_dir = self.output_dir / "episodes"
        episodes_dir.mkdir(parents=True, exist_ok=True)

        all_episodes = []
        for task in tasks:
            num_rollouts = min(self.sampling_cfg.get("num_rollouts_per_instance", 1), 1 if self.smoke else 5)
            for r in range(num_rollouts):
                ep = self.worker.run_episode(task)
                all_episodes.append(ep)
                with open(episodes_dir / f"{ep['episode_id']}.json", "w") as f:
                    json.dump(ep, f, indent=2, default=str)

        # manifest
        manifest = {
            "timestamp": datetime.now().isoformat(),
            "env": self.env.name,
            "num_episodes": len(all_episodes),
            "statuses": {},
            "dry_run": self.dry_run,
            "smoke": self.smoke,
        }
        for ep in all_episodes:
            s = ep["final_status"]
            manifest["statuses"][s] = manifest["statuses"].get(s, 0) + 1
        with open(self.output_dir / "rollout_manifest.json", "w") as f:
            json.dump(manifest, f, indent=2)

        # stats
        stats = {
            "num_episodes": len(all_episodes),
            "status_distribution": manifest["statuses"],
            "avg_reward": sum(ep["total_reward"] for ep in all_episodes) / max(len(all_episodes), 1),
        }
        with open(self.output_dir / "stats.json", "w") as f:
            json.dump(stats, f, indent=2)

        logger.info(f"Rollout complete: {len(all_episodes)} episodes -> {self.output_dir}")
        return str(self.output_dir)
