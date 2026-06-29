"""Synthetic dataset adapter for smoke tests — reads from fixture directory."""

import json
import logging
from pathlib import Path
from typing import Optional

from gui_skill_lab.datasets.base import BaseDatasetAdapter
from gui_skill_lab.datasets.registry import register
from gui_skill_lab.datasets.opencua_adapter import OpenCUAAdapter
from gui_skill_lab.datasets.mind2web_adapter import Mind2WebAdapter
from gui_skill_lab.schemas.trajectory import UnifiedTrajectory

logger = logging.getLogger(__name__)


@register("synthetic_opencua")
class SyntheticOpenCUAAdapter(OpenCUAAdapter):
    """ponytail: reuse OpenCUA adapter with fixture path override."""
    name = "synthetic_opencua"

    def __init__(self, root: str, platform: str = "desktop_ubuntu",
                 max_trajectories: Optional[int] = None,
                 include_domains: Optional[list[str]] = None,
                 **_kwargs):
        self.root = Path(root)
        self.platform = platform
        self.max_trajectories = max_trajectories
        self.include_domains = include_domains or []
        self._image_dir = self.root  # images not expected in fixtures

    def discover(self) -> list[dict]:
        items = []
        for fpath in sorted(self.root.glob("tiny_opencua*.jsonl")):
            with open(fpath) as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        items.append(json.loads(line))
                    except json.JSONDecodeError:
                        pass
        if self.max_trajectories:
            items = items[:self.max_trajectories]
        logger.info(f"[synthetic_opencua] Discovered {len(items)} trajectories")
        return items


@register("synthetic_mind2web")
class SyntheticMind2WebAdapter(Mind2WebAdapter):
    """ponytail: reuse Mind2Web adapter with fixture path override."""
    name = "synthetic_mind2web"

    def __init__(self, root: str, split: str = "train", platform: str = "web",
                 max_trajectories: Optional[int] = None,
                 include_domains: Optional[list[str]] = None,
                 **_kwargs):
        self.root = Path(root)
        self.split = split
        self.platform = platform
        self.max_trajectories = max_trajectories
        self.include_domains = include_domains or []

    def discover(self) -> list[dict]:
        items = []
        for fpath in sorted(self.root.glob("tiny_mind2web*.json")):
            try:
                raw = json.loads(fpath.read_text())
                if isinstance(raw, list):
                    items.extend(raw)
                else:
                    items.append(raw)
            except json.JSONDecodeError:
                pass
        if self.max_trajectories:
            items = items[:self.max_trajectories]
        logger.info(f"[synthetic_mind2web] Discovered {len(items)} trajectories")
        return items
