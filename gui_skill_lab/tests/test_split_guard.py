"""Test split guard and leakage guard."""

import pytest
from gui_skill_lab.safety.split_guard import SplitGuard
from gui_skill_lab.safety.leakage_guard import LeakageGuard


def test_split_guard_allows_train():
    g = SplitGuard()
    assert g.check_split("train", "SFT data")
    assert g.check_split("source", "rollout")


def test_split_guard_rejects_test():
    g = SplitGuard()
    with pytest.raises(ValueError, match="Split leak"):
        g.check_split("test", "Training data")


def test_split_guard_warn_only():
    g = SplitGuard(allow_warning_only=True)
    assert g.check_split("test", "Training data")  # should not raise


def test_leakage_guard_macosworld_training():
    g = LeakageGuard()
    with pytest.raises(ValueError, match="OOD-only"):
        g.check_env_for_training("macosworld", "train")


def test_leakage_guard_mobilegym_test_training():
    g = LeakageGuard()
    with pytest.raises(ValueError, match="eval split"):
        g.check_env_for_training("mobilegym", "test")


def test_leakage_guard_allows_safe_env():
    g = LeakageGuard()
    assert g.check_env_for_training("mobilegym", "train")


def test_leakage_guard_check_source_ids():
    g = LeakageGuard()
    with pytest.raises(ValueError, match="Leakage"):
        g.check_source_ids(["s1", "s2"], {"s1", "s3"}, "SFT data")
