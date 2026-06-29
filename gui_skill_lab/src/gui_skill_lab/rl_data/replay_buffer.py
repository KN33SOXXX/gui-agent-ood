"""Replay buffer stub."""

import logging

logger = logging.getLogger(__name__)


class ReplayBuffer:
    def __init__(self, max_size: int = 10000):
        self.max_size = max_size
        self._buffer = []

    def add(self, episode: dict):
        self._buffer.append(episode)
        if len(self._buffer) > self.max_size:
            self._buffer.pop(0)

    def sample(self, n: int) -> list[dict]:
        import random
        return random.sample(self._buffer, min(n, len(self._buffer)))

    def __len__(self):
        return len(self._buffer)
