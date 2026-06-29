"""Base dataset adapter interface."""

from abc import ABC, abstractmethod
from typing import Iterator, Optional
from gui_skill_lab.schemas.trajectory import UnifiedTrajectory


class BaseDatasetAdapter(ABC):
    name: str = ""

    @abstractmethod
    def discover(self) -> list[dict]:
        """Return list of raw item descriptors (paths/ids)."""
        ...

    @abstractmethod
    def load_trajectory(self, item: dict) -> UnifiedTrajectory:
        """Load a single trajectory from a raw item descriptor."""
        ...

    def iter_trajectories(self, limit: Optional[int] = None) -> Iterator[UnifiedTrajectory]:
        items = self.discover()
        if limit is not None:
            items = items[:limit]
        for item in items:
            try:
                yield self.load_trajectory(item)
            except Exception as e:
                import logging
                logging.getLogger(__name__).warning(
                    f"[{self.name}] Failed to load trajectory: {e}"
                )
