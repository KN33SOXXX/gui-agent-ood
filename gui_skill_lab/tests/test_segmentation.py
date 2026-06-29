"""Test trajectory segmentation."""

import json
from pathlib import Path
from gui_skill_lab.datasets.synthetic_adapter import SyntheticOpenCUAAdapter
from gui_skill_lab.mas.trajectory_segmenter import TrajectorySegmenter

FIXTURE_DIR = Path(__file__).parent / "fixtures" / "tiny_dataset"


def test_segmentation_produces_segments():
    adapter = SyntheticOpenCUAAdapter(root=str(FIXTURE_DIR))
    trajs = []
    for item in adapter.discover():
        trajs.append(adapter.load_trajectory(item))

    segmenter = TrajectorySegmenter(min_segment_steps=2, max_segment_steps=12)
    segments = segmenter.run(trajs)

    assert len(segments) > 0, "Should produce at least one segment"
    for seg in segments:
        assert seg.segment_id
        assert seg.trajectory_id
        assert len(seg.steps) >= 2
        assert len(seg.action_pattern) > 0


def test_trivial_segments_dropped():
    """WAIT-only trajectories should produce no segments."""
    from gui_skill_lab.schemas.trajectory import UnifiedTrajectory, UnifiedStep
    from gui_skill_lab.schemas.action import UnifiedAction

    traj = UnifiedTrajectory(
        trajectory_id="wait_only",
        dataset="test",
        platform="test",
        instruction="just wait",
        steps=[
            UnifiedStep(step_id="s0", action=UnifiedAction(action_type="WAIT")),
            UnifiedStep(step_id="s1", action=UnifiedAction(action_type="WAIT")),
            UnifiedStep(step_id="s2", action=UnifiedAction(action_type="WAIT")),
        ],
    )
    segmenter = TrajectorySegmenter(min_segment_steps=2, drop_trivial_segments=True)
    segments = segmenter.run([traj])
    assert len(segments) == 0, "All-WAIT trajectory should produce no segments"


def test_clicks_produce_segments():
    """Click-only trajectory should produce segments."""
    from gui_skill_lab.schemas.trajectory import UnifiedTrajectory, UnifiedStep
    from gui_skill_lab.schemas.action import UnifiedAction

    traj = UnifiedTrajectory(
        trajectory_id="click_nav",
        dataset="test",
        platform="test",
        instruction="navigate menus",
        steps=[
            UnifiedStep(step_id="s0", action=UnifiedAction(action_type="CLICK", x=0.1, y=0.2)),
            UnifiedStep(step_id="s1", action=UnifiedAction(action_type="CLICK", x=0.3, y=0.4)),
            UnifiedStep(step_id="s2", action=UnifiedAction(action_type="CLICK", x=0.5, y=0.6)),
        ],
    )
    segmenter = TrajectorySegmenter(min_segment_steps=2, drop_trivial_segments=True)
    segments = segmenter.run([traj])
    assert len(segments) > 0, "Click trajectory should produce segments"
