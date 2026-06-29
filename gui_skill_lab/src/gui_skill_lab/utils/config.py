"""YAML config loader with CLI override support."""

from pathlib import Path
from typing import Any, Optional
import yaml
import logging

logger = logging.getLogger(__name__)


class Config:
    """ponytail: thin wrapper over dict, no attrs magic."""

    def __init__(self, data: dict):
        self._data = data

    def __getitem__(self, key: str) -> Any:
        return self._data[key]

    def get(self, key: str, default: Any = None) -> Any:
        v = self._data
        for part in key.split("."):
            if isinstance(v, dict):
                v = v.get(part)
                if v is None:
                    return default
            else:
                return default
        return v

    def __contains__(self, key: str) -> bool:
        return self.get(key) is not None

    def to_dict(self) -> dict:
        return self._data


def load_config(path: str, overrides: Optional[dict] = None) -> Config:
    with open(path) as f:
        data = yaml.safe_load(f)
    if overrides:
        _deep_merge(data, overrides)
    return Config(data)


def save_config_snapshot(cfg: Config, output_dir: str) -> str:
    import json
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    snapshot_path = out / "config_snapshot.yaml"
    with open(snapshot_path, "w") as f:
        yaml.dump(cfg.to_dict(), f, default_flow_style=False, allow_unicode=True)
    logger.info(f"Config snapshot saved to {snapshot_path}")
    return str(snapshot_path)


def _deep_merge(base: dict, overrides: dict):
    for k, v in overrides.items():
        if isinstance(v, dict) and isinstance(base.get(k), dict):
            _deep_merge(base[k], v)
        else:
            base[k] = v
