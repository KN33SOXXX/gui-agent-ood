"""Mind2Web adapter — parses web operation trajectories into unified schema."""

import json
import logging
from pathlib import Path
from typing import Optional

from gui_skill_lab.datasets.base import BaseDatasetAdapter
from gui_skill_lab.datasets.registry import register
from gui_skill_lab.schemas.action import UnifiedAction
from gui_skill_lab.schemas.trajectory import UnifiedTrajectory, UnifiedStep, UnifiedObservation

logger = logging.getLogger(__name__)


def _parse_bbox(attributes_str: str) -> Optional[list[float]]:
    """Parse bounding_box_rect from Mind2Web candidate attributes JSON string."""
    try:
        attrs = json.loads(attributes_str)
        rect = attrs.get("bounding_box_rect", "")
        if rect:
            parts = [float(x) for x in rect.split(",")]
            if len(parts) == 4:
                return parts  # x, y, w, h
    except (json.JSONDecodeError, ValueError):
        pass
    return None


@register("mind2web")
class Mind2WebAdapter(BaseDatasetAdapter):
    name = "mind2web"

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
        data_dir = self.root / "data" / self.split
        if not data_dir.exists():
            logger.error(f"Mind2Web data dir not found: {data_dir}")
            return []

        items = []
        for fpath in sorted(data_dir.glob("*.json")):
            try:
                raw = json.loads(fpath.read_text())
                if isinstance(raw, list):
                    for entry in raw:
                        if self.include_domains and entry.get("domain") not in self.include_domains:
                            continue
                        items.append(entry)
                else:
                    items.append(raw)
            except json.JSONDecodeError as e:
                logger.warning(f"Skip unparseable file {fpath}: {e}")

            if self.max_trajectories and len(items) >= self.max_trajectories:
                break

        if self.max_trajectories:
            items = items[:self.max_trajectories]

        logger.info(f"[mind2web] Discovered {len(items)} trajectories")
        return items

    def load_trajectory(self, item: dict) -> UnifiedTrajectory:
        tid = item.get("annotation_id", "")
        steps = []
        missing_dom = 0

        for i, action_raw in enumerate(item.get("actions", [])):
            op = action_raw.get("operation", {})
            if isinstance(op, dict):
                op_type = op.get("op", op.get("original_op", "UNKNOWN")).upper()
                op_value = op.get("value", "")
            else:
                op_type = str(op).upper()
                op_value = ""

            pos_cands = action_raw.get("pos_candidates", [])
            target_bbox = None
            if pos_cands and isinstance(pos_cands[0], dict):
                attrs = pos_cands[0].get("attributes", "")
                target_bbox = _parse_bbox(attrs)

            action = self._map_action(op_type, op_value, target_bbox, action_raw)

            has_dom = bool(action_raw.get("cleaned_html"))
            if not has_dom:
                missing_dom += 1

            obs = UnifiedObservation(
                observation_id=f"{tid}_obs_{i}",
                text_summary=action_raw.get("cleaned_html", "")[:500] if has_dom else None,
                metadata={
                    "has_raw_html": bool(action_raw.get("raw_html")),
                    "has_cleaned_html": has_dom,
                    "website": item.get("website", ""),
                },
            )
            if target_bbox:
                obs.width = 1280  # ponytail: Mind2Web default viewport
                obs.height = 1080

            step = UnifiedStep(
                step_id=f"{tid}_step_{i}",
                observation=obs,
                action=action,
                metadata={
                    "action_uid": action_raw.get("action_uid", ""),
                    "num_pos_candidates": len(action_raw.get("pos_candidates", [])),
                    "num_neg_candidates": len(action_raw.get("neg_candidates", [])),
                },
            )
            steps.append(step)

        if missing_dom:
            logger.warning(f"[mind2web] {tid}: {missing_dom} actions missing DOM")

        return UnifiedTrajectory(
            trajectory_id=tid,
            dataset="mind2web",
            platform=self.platform,
            domain=item.get("domain", ""),
            website=item.get("website", ""),
            instruction=item.get("confirmed_task", ""),
            split=self.split,
            steps=steps,
            metadata={
                "subdomain": item.get("subdomain", ""),
                "action_reprs": item.get("action_reprs", []),
            },
        )

    def _map_action(self, op_type: str, op_value: str, bbox: Optional[list[float]],
                    raw_action: dict) -> UnifiedAction:
        action = UnifiedAction(
            action_type=op_type if op_type in UnifiedAction.VALID_TYPES else "UNKNOWN",
            text=op_value if op_value else None,
            raw_action={
                "operation": raw_action.get("operation"),
                "pos_candidates_count": len(raw_action.get("pos_candidates", [])),
                "neg_candidates_count": len(raw_action.get("neg_candidates", [])),
            },
        )
        if op_type == "TYPE":
            action.action_type = "TYPE"
            action.text = op_value
        elif bbox and op_type in ("CLICK", "DOUBLE_CLICK"):
            action.x = (bbox[0] + bbox[2] / 2) / 1280
            action.y = (bbox[1] + bbox[3] / 2) / 1080
        elif bbox:
            action.x = bbox[0]
            action.y = bbox[1]
        return action
