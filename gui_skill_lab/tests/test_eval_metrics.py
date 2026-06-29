"""Test evaluation metrics computation."""

from gui_skill_lab.evaluation.metrics import compute_metrics


def test_compute_metrics_empty():
    m = compute_metrics({})
    assert m == {}


def test_compute_metrics_basic():
    results = {
        "model_a": [
            {"task_id": "t1", "success": True},
            {"task_id": "t2", "success": False},
            {"task_id": "t3", "success": True},
        ],
        "model_b": [
            {"task_id": "t1", "success": False},
        ],
    }
    m = compute_metrics(results)
    assert abs(m["model_a"]["success_rate"] - 2/3) < 0.01
    assert m["model_a"]["num_results"] == 3
    assert m["model_b"]["success_rate"] == 0.0
    assert m["model_b"]["num_results"] == 1
