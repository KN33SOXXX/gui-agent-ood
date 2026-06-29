"""Stratified sampler — keeps distribution across platforms/domains."""

import random
from collections import defaultdict
from gui_skill_lab.schemas.trajectory import UnifiedTrajectory


def stratified_sample(trajectories: list[UnifiedTrajectory], max_total: int,
                      random_seed: int = 42) -> list[UnifiedTrajectory]:
    if len(trajectories) <= max_total:
        return list(trajectories)

    rng = random.Random(random_seed)
    buckets = defaultdict(list)
    for t in trajectories:
        key = f"{t.platform}:{t.dataset}"
        buckets[key].append(t)

    result = []
    # ponytail: round-robin from buckets
    while len(result) < max_total and buckets:
        empty_keys = []
        for key, bucket in buckets.items():
            if bucket:
                result.append(bucket.pop(rng.randint(0, len(bucket) - 1)))
                if len(result) >= max_total:
                    break
            else:
                empty_keys.append(key)
        for k in empty_keys:
            del buckets[k]

    rng.shuffle(result)
    return result[:max_total]
