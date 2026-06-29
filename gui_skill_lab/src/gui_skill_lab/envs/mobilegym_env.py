"""MobileGym environment adapter."""

import logging
from gui_skill_lab.envs.base_env import BaseEnv
from gui_skill_lab.envs.env_registry import register_env

logger = logging.getLogger(__name__)


@register_env("mobilegym")
class MobileGymEnv(BaseEnv):
    name = "mobilegym"

    def __init__(self, env_url: str = "http://localhost:4173", split: str = "train",
                 task_ids: list = None, max_tasks: int = 20, max_steps: int = 20,
                 dry_run: bool = False, **_kwargs):
        self.env_url = env_url
        self.split = split
        self.task_ids = task_ids or []
        self.max_tasks = max_tasks
        self.max_steps_per_episode = max_steps
        self.dry_run = dry_run
        self._available = False

        if not dry_run:
            self._check_availability()

    def _check_availability(self):
        try:
            import requests
            r = requests.get(self.env_url, timeout=3)
            self._available = r.status_code < 500
        except Exception as e:
            logger.warning(f"MobileGym not reachable at {self.env_url}: {e}")
            self._available = False

    def get_tasks(self, split: str) -> list[dict]:
        if self.dry_run:
            return [{"task_id": f"mg_task_{i}", "instruction": f"MobileGym task {i}"}
                    for i in range(min(3, self.max_tasks))]
        if not self._available:
            raise RuntimeError(f"MobileGym not available at {self.env_url}. "
                             "Start MobileGym server or use --dry-run.")
        # ponytail: placeholder — full impl needs MobileGym API
        logger.warning("MobileGym.get_tasks returns mock data. Implement MobileGym API calls.")
        return [{"task_id": f"mg_task_{i}", "instruction": f"MobileGym task {i}"}
                for i in range(min(20, self.max_tasks))]

    def reset(self, task_id: str) -> dict:
        return {"task_id": task_id, "observation_path": "", "text_summary": "MobileGym screen",
                "done": False, "info": {}}

    def step(self, action: dict) -> dict:
        return {"observation": {}, "reward": 0.0, "done": False, "info": {}}
