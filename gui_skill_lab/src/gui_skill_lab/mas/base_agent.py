"""Base agent interface for pluggable MAS modules."""

from abc import ABC, abstractmethod
from typing import Any


class BaseAgent(ABC):
    name: str = "base"

    @abstractmethod
    def run(self, input_data: Any, **kwargs) -> Any:
        ...


class HeuristicAgent(BaseAgent):
    """Marker: heuristic implementation, replaceable with LLM/embedding-based later."""
    name = "heuristic"
