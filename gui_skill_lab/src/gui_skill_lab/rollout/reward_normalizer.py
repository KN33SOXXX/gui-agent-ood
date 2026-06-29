"""Reward normalizer — scales rewards for RL."""


class RewardNormalizer:
    def __init__(self, clip_range: float = 1.0):
        self.clip_range = clip_range
        self._mean = 0.0
        self._var = 1.0
        self._n = 0

    def update(self, reward: float):
        self._n += 1
        delta = reward - self._mean
        self._mean += delta / self._n
        self._var += delta * (reward - self._mean)

    def normalize(self, reward: float) -> float:
        std = (self._var / max(self._n, 1)) ** 0.5 + 1e-8
        return max(-self.clip_range, min(self.clip_range, (reward - self._mean) / std))
