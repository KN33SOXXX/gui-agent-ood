"""Smoke test for synthetic dataset adapters."""

import os
from pathlib import Path
from gui_skill_lab.datasets.synthetic_adapter import SyntheticOpenCUAAdapter, SyntheticMind2WebAdapter

FIXTURE_DIR = Path(__file__).parent / "fixtures" / "tiny_dataset"


def test_synthetic_opencua_discover():
    adapter = SyntheticOpenCUAAdapter(root=str(FIXTURE_DIR))
    items = adapter.discover()
    assert len(items) > 0, "Should find at least one fixture trajectory"
    assert isinstance(items, list)


def test_synthetic_opencua_load():
    adapter = SyntheticOpenCUAAdapter(root=str(FIXTURE_DIR))
    items = adapter.discover()
    traj = adapter.load_trajectory(items[0])
    assert traj.dataset == "opencua"
    assert traj.platform == "desktop_ubuntu"
    assert len(traj.steps) > 0
    assert traj.instruction != ""


def test_synthetic_opencua_action_parsing():
    adapter = SyntheticOpenCUAAdapter(root=str(FIXTURE_DIR))
    items = adapter.discover()
    traj = adapter.load_trajectory(items[0])
    actions = [s.action for s in traj.steps if s.action]
    assert len(actions) > 0
    # first action in tiny_001 is CLICK
    assert any(a.action_type == "CLICK" for a in actions)
    # should have a TYPE action (from 2+2)
    assert any(a.action_type == "TYPE" for a in actions)


def test_synthetic_mind2web_discover():
    adapter = SyntheticMind2WebAdapter(root=str(FIXTURE_DIR))
    items = adapter.discover()
    assert len(items) > 0


def test_synthetic_mind2web_load():
    adapter = SyntheticMind2WebAdapter(root=str(FIXTURE_DIR))
    items = adapter.discover()
    traj = adapter.load_trajectory(items[0])
    assert traj.dataset == "mind2web"
    assert traj.platform == "web"
    assert len(traj.steps) > 0
    assert traj.instruction != ""
