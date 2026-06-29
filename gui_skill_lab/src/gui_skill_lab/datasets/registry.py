"""Dataset adapter registry — look up adapter by name."""

from typing import Type
from gui_skill_lab.datasets.base import BaseDatasetAdapter

_registry: dict[str, Type[BaseDatasetAdapter]] = {}


def register(name: str):
    def decorator(cls):
        _registry[name] = cls
        return cls
    return decorator


def get_adapter(name: str) -> Type[BaseDatasetAdapter]:
    if name not in _registry:
        raise KeyError(f"Unknown dataset adapter: {name}. Available: {list(_registry.keys())}")
    return _registry[name]


def list_adapters() -> list[str]:
    return list(_registry.keys())
