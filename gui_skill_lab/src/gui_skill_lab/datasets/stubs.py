"""Stub adapters for future datasets."""

from gui_skill_lab.datasets.base import BaseDatasetAdapter
from gui_skill_lab.datasets.registry import register


@register("mobilegym")
class MobileGymAdapter(BaseDatasetAdapter):
    """Future adapter for MobileGym rollout logs and train/test tasks."""
    name = "mobilegym"

    def discover(self) -> list[dict]:
        raise NotImplementedError("MobileGym adapter not yet implemented")

    def load_trajectory(self, item: dict):
        raise NotImplementedError("MobileGym adapter not yet implemented")


@register("osworld")
class OSWorldAdapter(BaseDatasetAdapter):
    """Future adapter for OSWorld task logs and source/heldout splits."""
    name = "osworld"

    def discover(self) -> list[dict]:
        raise NotImplementedError("OSWorld adapter not yet implemented")

    def load_trajectory(self, item: dict):
        raise NotImplementedError("OSWorld adapter not yet implemented")


@register("androidworld")
class AndroidWorldAdapter(BaseDatasetAdapter):
    """Future adapter for AndroidWorld rollout logs and evaluation tasks."""
    name = "androidworld"

    def discover(self) -> list[dict]:
        raise NotImplementedError("AndroidWorld adapter not yet implemented")

    def load_trajectory(self, item: dict):
        raise NotImplementedError("AndroidWorld adapter not yet implemented")


@register("macosworld")
class MacOSWorldAdapter(BaseDatasetAdapter):
    """Future adapter for macOSWorld evaluation logs."""
    name = "macosworld"

    def discover(self) -> list[dict]:
        raise NotImplementedError("MacOSWorld adapter not yet implemented")

    def load_trajectory(self, item: dict):
        raise NotImplementedError("MacOSWorld adapter not yet implemented")
