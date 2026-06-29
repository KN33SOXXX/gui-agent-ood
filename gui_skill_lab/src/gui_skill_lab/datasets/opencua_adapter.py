"""OpenCUA AgentNet adapter — parses pyautogui trajectories into unified schema."""

import json
import logging
import re
import os
from pathlib import Path
from typing import Optional

from gui_skill_lab.datasets.base import BaseDatasetAdapter
from gui_skill_lab.datasets.registry import register
from gui_skill_lab.schemas.action import UnifiedAction
from gui_skill_lab.schemas.trajectory import UnifiedTrajectory, UnifiedStep, UnifiedObservation
from gui_skill_lab.utils.io import read_jsonl

logger = logging.getLogger(__name__)

# ponytail: parse pyautogui code with regex, no AST or heavy parser
_PYAUTOGUI_CLICK = re.compile(r"pyautogui\.click\(x=([\d.]+),\s*y=([\d.]+)")
_PYAUTOGUI_DCLICK = re.compile(r"pyautogui\.doubleClick\(x=([\d.]+),\s*y=([\d.]+)")
_PYAUTOGUI_TRIPLECLICK = re.compile(r"computer\.tripleClick\(x=([\d.]+),\s*y=([\d.]+)")
_PYAUTOGUI_RIGHT = re.compile(r"pyautogui\.rightClick\(x=([\d.]+),\s*y=([\d.]+)")
_PYAUTOGUI_TYPE = re.compile(r"pyautogui\.typewrite\(['\"](.+?)['\"]")
_PYAUTOGUI_WRITE = re.compile(r"pyautogui\.write\(message=['\"](.+?)['\"]")
_PYAUTOGUI_WRITE_SIMPLE = re.compile(r"pyautogui\.write\(['\"](.+?)['\"]")
_PYAUTOGUI_SCROLL = re.compile(r"pyautogui\.scroll\((-?[\d]+)")
_PYAUTOGUI_HOTKEY_LIST = re.compile(r"pyautogui\.hotkey\(\[(.+?)\]")
_PYAUTOGUI_HOTKEY_STR = re.compile(r"pyautogui\.hotkey\(['\"](.+?)['\"]")
_PYAUTOGUI_PRESS = re.compile(r"pyautogui\.press\(['\"](.+?)['\"]")
_PYAUTOGUI_DRAG = re.compile(r"pyautogui\.drag\(x=([\d.]+),\s*y=([\d.]+)")
_PYAUTOGUI_DRAGTO = re.compile(r"pyautogui\.dragTo\(x=([\d.]+),\s*y=([\d.]+)")
_PYAUTOGUI_MOVETO = re.compile(r"pyautogui\.moveTo\(x=([\d.]+),\s*y=([\d.]+)")
_PYAUTOGUI_SLEEP = re.compile(r"(pyautogui\.sleep|time\.sleep|computer\.wait)\(([\d.]*)")
_PYAUTOGUI_TERMINATE = re.compile(r"computer\.terminate\(status='success'")
_PYAUTOGUI_DONE = re.compile(r"task_completed", re.IGNORECASE)
_PYAUTOGUI_FAIL = re.compile(r"task_failed|FAIL", re.IGNORECASE)

# Metadata set that OpenCUA doesn't capture but we might infer
_OFFICE_FILE_APPS = {"libreoffice", "microsoft excel", "microsoft word", "microsoft powerpoint"}


@register("opencua")
class OpenCUAAdapter(BaseDatasetAdapter):
    name = "opencua"

    def __init__(self, root: str, platform: str = "desktop_ubuntu",
                 max_trajectories: Optional[int] = None,
                 include_domains: Optional[list[str]] = None,
                 **_kwargs):
        self.root = Path(root)
        self.platform = platform
        self.max_trajectories = max_trajectories
        self.include_domains = include_domains or []
        self._image_dir = self.root / "ubuntu_images" / "images"

    def discover(self) -> list[dict]:
        jsonl_path = self.root / "agentnet_ubuntu_5k.jsonl"
        if not jsonl_path.exists():
            logger.error(f"OpenCUA jsonl not found: {jsonl_path}")
            return []

        items = []
        for raw in read_jsonl(str(jsonl_path)):
            if self.include_domains:
                domain = self._infer_domain(raw)
                if domain not in self.include_domains:
                    continue
            items.append(raw)
            if self.max_trajectories and len(items) >= self.max_trajectories:
                break

        logger.info(f"[opencua] Discovered {len(items)} trajectories")
        return items

    def load_trajectory(self, item: dict) -> UnifiedTrajectory:
        tid = item.get("task_id", "")
        steps = []
        missing_images = 0
        missing_obs = 0

        for i, step_raw in enumerate(item.get("traj", [])):
            v = step_raw.get("value", {})
            code = v.get("code", "")
            action = self._parse_pyautogui(code, v)
            if action is None:
                continue  # ponytail: skip non-actions (moveTo, empty, etc.)
            if action.action_type == "UNKNOWN":
                step = UnifiedStep(step_id=f"{tid}_step_{i}",
                                   action=action,
                                   metadata={"raw_code": code})
                steps.append(step)
                continue

            img_name = step_raw.get("image", "")
            img_path = str(self._image_dir / img_name) if img_name else None
            if img_path and not os.path.exists(img_path):
                logger.warning(f"[opencua] Screenshot missing: {img_path}")
                missing_images += 1

            obs_text = v.get("observation", "")
            if not obs_text:
                missing_obs += 1

            obs = UnifiedObservation(
                observation_id=f"{tid}_obs_{i}",
                screenshot_path=img_path,
                text_summary=obs_text[:500] if obs_text else None,
                metadata={"raw_image_name": img_name, "step_index": i},
            )

            step = UnifiedStep(
                step_id=f"{tid}_step_{i}",
                observation=obs,
                action=action,
                metadata={
                    "raw_thought": v.get("thought", ""),
                    "raw_reflection": v.get("reflection", ""),
                    "last_step_correct": v.get("last_step_correct"),
                    "last_step_redundant": v.get("last_step_redundant"),
                },
            )
            steps.append(step)

        if missing_images:
            logger.warning(f"[opencua] {tid}: {missing_images} missing screenshots")
        if missing_obs:
            logger.warning(f"[opencua] {tid}: {missing_obs} missing observations")

        return UnifiedTrajectory(
            trajectory_id=tid,
            dataset="opencua",
            platform=self.platform,
            domain=item.get("domain", self._infer_domain(item)),
            instruction=item.get("instruction", ""),
            task_completed=item.get("task_completed"),
            steps=steps,
            metadata={
                "alignment_score": item.get("alignment_score"),
                "efficiency_score": item.get("efficiency_score"),
                "task_difficulty": item.get("task_difficulty"),
                "reason": item.get("reason", ""),
            },
        )

    def _parse_pyautogui(self, code: str, raw_value: dict) -> Optional[UnifiedAction]:
        if not code:
            return None

        # terminate (OpenCUA agent wrapper stop signal)
        if _PYAUTOGUI_TERMINATE.search(code):
            return UnifiedAction(action_type="DONE", raw_action=raw_value)

        # sleep / wait
        m = _PYAUTOGUI_SLEEP.search(code)
        if m:
            duration = float(m.group(2)) if m.group(2) else 1.0
            return UnifiedAction(action_type="WAIT", metadata={"duration": duration, "raw_code": code})

        # done marker
        if _PYAUTOGUI_DONE.search(code):
            return UnifiedAction(action_type="DONE", raw_action=raw_value)

        # fail marker
        if _PYAUTOGUI_FAIL.search(code):
            return UnifiedAction(action_type="FAIL", raw_action=raw_value)

        # double click / triple click
        m = _PYAUTOGUI_DCLICK.search(code)
        if m:
            return UnifiedAction(action_type="DOUBLE_CLICK", x=float(m.group(1)), y=float(m.group(2)),
                                raw_action={"code": code})
        m = _PYAUTOGUI_TRIPLECLICK.search(code)
        if m:
            return UnifiedAction(action_type="DOUBLE_CLICK", x=float(m.group(1)), y=float(m.group(2)),
                                raw_action={"code": code, "note": "tripleClick mapped to DOUBLE_CLICK"})

        # right click
        m = _PYAUTOGUI_RIGHT.search(code)
        if m:
            return UnifiedAction(action_type="RIGHT_CLICK", x=float(m.group(1)), y=float(m.group(2)),
                                raw_action={"code": code})

        # click
        m = _PYAUTOGUI_CLICK.search(code)
        if m:
            return UnifiedAction(action_type="CLICK", x=float(m.group(1)), y=float(m.group(2)),
                                raw_action={"code": code})

        # typewrite / write
        m = _PYAUTOGUI_TYPE.search(code) or _PYAUTOGUI_WRITE.search(code) or _PYAUTOGUI_WRITE_SIMPLE.search(code)
        if m:
            return UnifiedAction(action_type="TYPE", text=m.group(1), raw_action={"code": code})

        # scroll
        m = _PYAUTOGUI_SCROLL.search(code)
        if m:
            direction = "up" if int(m.group(1)) > 0 else "down"
            return UnifiedAction(action_type="SCROLL", direction=direction,
                                metadata={"clicks": int(m.group(1))}, raw_action={"code": code})

        # hotkey (both list and string forms)
        m = _PYAUTOGUI_HOTKEY_LIST.search(code) or _PYAUTOGUI_HOTKEY_STR.search(code)
        if m:
            raw = m.group(1)
            keys = [k.strip().strip("'\"") for k in raw.split(",")]
            return UnifiedAction(action_type="HOTKEY", keys=keys, raw_action={"code": code})

        # press
        m = _PYAUTOGUI_PRESS.search(code)
        if m:
            return UnifiedAction(action_type="PRESS", keys=[m.group(1)], raw_action={"code": code})

        # dragTo (used in OpenCUA; often paired with preceding moveTo)
        m = _PYAUTOGUI_DRAGTO.search(code)
        if m:
            return UnifiedAction(action_type="DRAG", x=float(m.group(1)), y=float(m.group(2)),
                                raw_action={"code": code})

        # drag
        m = _PYAUTOGUI_DRAG.search(code)
        if m:
            return UnifiedAction(action_type="DRAG", x=float(m.group(1)), y=float(m.group(2)),
                                raw_action={"code": code})

        # moveTo — ponytail: pure cursor move, skip as non-action
        if _PYAUTOGUI_MOVETO.search(code):
            return None  # caller will skip this step entirely

        return UnifiedAction(action_type="UNKNOWN", raw_action={"code": code, "raw_value": raw_value})

    def _infer_domain(self, item: dict) -> str:
        # ponytail: quick inference from instruction/task data
        domain = item.get("domain", "")
        if domain and domain != "infeasible":
            return domain
        # try from metadata
        return item.get("system", "ubuntu")
