"""Result loader — loads raw eval results from disk."""

import json
from pathlib import Path


def load_per_task_results(eval_dir: str) -> list[dict]:
    path = Path(eval_dir) / "per_task_results.jsonl"
    if not path.exists():
        return []
    results = []
    with open(path) as f:
        for line in f:
            if line.strip():
                results.append(json.loads(line))
    return results
