"""Trajectory filters."""

from gui_skill_lab.schemas.trajectory import UnifiedTrajectory


def filter_by_min_steps(traj: UnifiedTrajectory, min_steps: int = 2) -> bool:
    return len(traj.steps) >= min_steps


def filter_by_completion(traj: UnifiedTrajectory, prefer_success: bool = True) -> bool:
    if not prefer_success:
        return True
    return traj.task_completed is not False


def filter_by_platform(traj: UnifiedTrajectory, platforms: list[str]) -> bool:
    if not platforms:
        return True
    return traj.platform in platforms
