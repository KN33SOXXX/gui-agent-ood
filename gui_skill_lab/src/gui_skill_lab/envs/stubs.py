"""OSWorld / AndroidWorld / macOSWorld env stubs."""

import logging
from gui_skill_lab.envs.base_env import BaseEnv
from gui_skill_lab.envs.env_registry import register_env

logger = logging.getLogger(__name__)


@register_env("osworld")
class OSWorldEnv(BaseEnv):
    name = "osworld"

    def __init__(self, split: str = "source", task_file: str = "", max_tasks: int = 30,
                 max_steps: int = 30, dry_run: bool = False, **_kwargs):
        self.split = split
        self.task_file = task_file
        self.max_tasks = max_tasks
        self.max_steps_per_episode = max_steps
        self.dry_run = dry_run

    def get_tasks(self, split: str) -> list[dict]:
        if self.dry_run:
            return [{"task_id": f"osw_{i}", "instruction": f"OSWorld task {i}"}
                    for i in range(3)]
        logger.warning("OSWorld.get_tasks: OSWorld not installed. "
                      "Install OSWorld or use --dry-run.")
        return []

    def reset(self, task_id: str) -> dict:
        return {"task_id": task_id, "observation_path": "", "done": False, "info": {}}

    def step(self, action: dict) -> dict:
        return {"observation": {}, "reward": 0.0, "done": False, "info": {}}


@register_env("androidworld")
class AndroidWorldEnv(BaseEnv):
    name = "androidworld"

    def __init__(self, split: str = "test", dry_run: bool = False, **_kwargs):
        self.split = split
        self.dry_run = dry_run

    def get_tasks(self, split: str) -> list[dict]:
        logger.warning("AndroidWorld not installed. OOD eval only — stub.")
        return []

    def reset(self, task_id: str) -> dict:
        return {"task_id": task_id}

    def step(self, action: dict) -> dict:
        return {"reward": 0.0, "done": False}


@register_env("macosworld")
class MacOSWorldEnv(BaseEnv):
    name = "macosworld"

    def __init__(self, split: str = "test", dry_run: bool = False, **_kwargs):
        self.split = split
        self.dry_run = dry_run

    def get_tasks(self, split: str) -> list[dict]:
        logger.warning("macOSWorld not installed. OOD eval only — stub.")
        return []

    def reset(self, task_id: str) -> dict:
        return {"task_id": task_id}

    def step(self, action: dict) -> dict:
        return {"reward": 0.0, "done": False}
