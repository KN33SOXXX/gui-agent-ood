"""Base environment interface."""

from abc import ABC, abstractmethod
from typing import Optional


class BaseEnv(ABC):
    name: str = "base"

    @abstractmethod
    def get_tasks(self, split: str) -> list[dict]:
        """Return list of task descriptors: {task_id, instruction, ...}."""
        ...

    @abstractmethod
    def reset(self, task_id: str) -> dict:
        """Reset env for a task. Returns initial observation dict."""
        ...

    @abstractmethod
    def step(self, action: dict) -> dict:
        """Execute action. Returns {observation, reward, done, info}."""
        ...

    def close(self):
        pass
