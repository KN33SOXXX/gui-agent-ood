"""Keyframe selector — picks representative frames from segments."""

from gui_skill_lab.schemas.segment import ProceduralSegment
from gui_skill_lab.schemas.trajectory import UnifiedStep


def select_keyframes(segment: ProceduralSegment, max_frames: int = 3) -> list[UnifiedStep]:
    """Return up to max_frames steps that have screenshots."""
    candidates = [s for s in segment.steps
                  if s.observation and s.observation.screenshot_path]
    if not candidates:
        candidates = list(segment.steps)
    return candidates[:max_frames]
