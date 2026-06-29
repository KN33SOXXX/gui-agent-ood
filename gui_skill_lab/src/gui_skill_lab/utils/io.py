"""JSON/JSONL I/O utilities."""

import json
import logging
from pathlib import Path
from typing import Iterator

logger = logging.getLogger(__name__)


def read_jsonl(path: str) -> Iterator[dict]:
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                yield json.loads(line)
            except json.JSONDecodeError as e:
                logger.warning(f"Skip malformed line in {path}: {e}")


def write_jsonl(path: str, items: list[dict]):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        for item in items:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")
    logger.info(f"Wrote {len(items)} items to {path}")


def read_json(path: str) -> dict:
    with open(path) as f:
        return json.load(f)


def write_json(path: str, data):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(data, f, indent=2, ensure_ascii=False, default=str)


def save_model_json(model, path: str):
    """Save a pydantic model as JSON."""
    write_json(path, model.model_dump(exclude_defaults=False))
