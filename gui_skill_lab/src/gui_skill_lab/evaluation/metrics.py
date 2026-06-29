"""Evaluation metrics computation."""


def compute_metrics(results: dict) -> dict:
    """Compute aggregate metrics from per-model results."""
    metrics = {}
    for model_name, model_results in results.items():
        total = len(model_results)
        if total == 0:
            metrics[model_name] = {"success_rate": 0.0, "num_results": 0}
            continue

        success = sum(1 for r in model_results if r.get("success"))
        metrics[model_name] = {
            "success_rate": round(success / total, 3) if total else 0.0,
            "num_results": total,
            "num_success": success,
            "num_fail": total - success,
        }
    return metrics
