"""Trajectory segmenter — cuts trajectories into procedural segments."""

import logging
from typing import Optional
from gui_skill_lab.mas.base_agent import HeuristicAgent
from gui_skill_lab.schemas.trajectory import UnifiedTrajectory, UnifiedStep
from gui_skill_lab.schemas.segment import ProceduralSegment
from gui_skill_lab.utils.hashing import hash_text

logger = logging.getLogger(__name__)

# ponytail: heuristic action-to-intent mapping
_ACTION_PATTERN_RULES = [
    # (action_type_sequence, segment_type, intent_label)
    (["TYPE", "CLICK"], "form_fill_submit", "Fill and submit a form"),
    (["CLICK", "TYPE", "CLICK"], "search_filter_sort", "Search and filter results"),
    (["CLICK", "SCROLL", "CLICK"], "browse_select", "Browse and select an item"),
    (["TYPE", "HOTKEY"], "text_shortcut", "Type text and use shortcut"),
    (["HOTKEY"], "keyboard_shortcut", "Invoke keyboard shortcut"),
    (["CLICK", "TYPE"], "input_interaction", "Click to focus and type input"),
    (["CLICK", "CLICK", "CLICK"], "multi_click_navigate", "Navigate through multiple clicks"),
    (["DRAG"], "drag_operation", "Drag an element"),
    (["RIGHT_CLICK", "CLICK"], "context_menu_action", "Open context menu and select"),
]


class TrajectorySegmenter(HeuristicAgent):
    name = "trajectory_segmenter"

    def __init__(self, min_segment_steps: int = 2, max_segment_steps: int = 15,
                 drop_trivial_segments: bool = True):
        self.min_segment_steps = min_segment_steps
        self.max_segment_steps = max_segment_steps
        self.drop_trivial = drop_trivial_segments

    def run(self, trajectories: list[UnifiedTrajectory]) -> list[ProceduralSegment]:
        segments = []
        for traj in trajectories:
            segs = self._segment_trajectory(traj)
            segments.extend(segs)
        logger.info(f"Segmenter: {len(trajectories)} trajectories -> {len(segments)} segments")
        return segments

    def _segment_trajectory(self, traj: UnifiedTrajectory) -> list[ProceduralSegment]:
        """Sliding window over steps, matched against action pattern rules."""
        steps = traj.steps
        if len(steps) < self.min_segment_steps:
            return []

        segments = []
        i = 0
        while i <= len(steps) - self.min_segment_steps:
            best_match = None
            best_len = 0
            for window_size in range(self.min_segment_steps, min(self.max_segment_steps + 1, len(steps) - i + 1)):
                window = steps[i:i + window_size]
                action_types = [s.action.action_type for s in window if s.action]
                if len(action_types) < self.min_segment_steps:
                    continue
                matched = self._match_pattern(action_types)
                if matched and window_size > best_len:
                    best_match = matched
                    best_len = window_size

            if best_match:
                window = steps[i:i + best_len]
                seg = self._build_segment(traj, window, i, best_match)
                if not self._is_trivial(seg):
                    segments.append(seg)
                i += best_len
            else:
                i += 1

        # ponytail: if no segments found, make the whole thing one segment
        if not segments and len(steps) >= self.min_segment_steps:
            action_types = [s.action.action_type for s in steps if s.action]
            matched = self._match_pattern(action_types) or ("composite", "Composite procedure")
            seg = self._build_segment(traj, steps, 0, matched)
            if not self._is_trivial(seg):
                segments.append(seg)

        return segments

    def _match_pattern(self, action_types: list[str]) -> Optional[tuple[str, str]]:
        for pattern, seg_type, intent in _ACTION_PATTERN_RULES:
            if self._subsequence_match(pattern, action_types):
                return (seg_type, intent)
        return None

    def _subsequence_match(self, pattern: list[str], actions: list[str]) -> bool:
        """Check if pattern appears as contiguous subsequence."""
        plen = len(pattern)
        for i in range(len(actions) - plen + 1):
            if actions[i:i + plen] == pattern:
                return True
        return False

    def _build_segment(self, traj: UnifiedTrajectory, steps: list[UnifiedStep],
                       start_idx: int, match_info: tuple[str, str]) -> ProceduralSegment:
        seg_type, intent = match_info
        sid = hash_text(f"{traj.trajectory_id}_{start_idx}_{len(steps)}")
        action_pattern = [s.action.action_type for s in steps if s.action]

        return ProceduralSegment(
            segment_id=sid,
            trajectory_id=traj.trajectory_id,
            dataset=traj.dataset,
            platform=traj.platform,
            instruction=traj.instruction[:300],
            start_step_id=steps[0].step_id,
            end_step_id=steps[-1].step_id,
            steps=list(steps),
            segment_type=seg_type,
            intent_summary=intent,
            action_pattern=action_pattern,
            before_state=steps[0].observation if steps else None,
            after_state=steps[-1].observation if steps else None,
            metadata={
                "trajectory_platform": traj.platform,
                "trajectory_domain": traj.domain,
                "trajectory_app": traj.app,
                "trajectory_website": traj.website,
                "source_start_idx": start_idx,
            },
        )

    def _is_trivial(self, seg: ProceduralSegment) -> bool:
        if not self.drop_trivial:
            return False
        # ponytail: all WAIT/UNKNOWN = trivial
        if all(a in ("WAIT", "UNKNOWN") for a in seg.action_pattern):
            return True
        # only 1 action type repeated
        if len(set(seg.action_pattern)) == 1 and len(seg.action_pattern) <= 2:
            return True
        return False
