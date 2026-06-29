"""Environment registry."""

from typing import Type
from gui_skill_lab.envs.base_env import BaseEnv

_registry: dict[str, Type[BaseEnv]] = {}


def register_env(name: str):
    def decorator(cls):
        _registry[name] = cls
        return cls
    return decorator


def get_env(name: str) -> Type[BaseEnv]:
    if name not in _registry:
        raise KeyError(f"Unknown env: {name}. Available: {list(_registry.keys())}")
    return _registry[name]


def list_envs() -> list[str]:
    return list(_registry.keys())
