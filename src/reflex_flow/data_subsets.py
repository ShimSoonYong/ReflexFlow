from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Sequence

import numpy as np


def select_episode_indices(
    total_episodes: int,
    fraction: float,
    seed: int = 42,
    stratify_labels: Sequence[str | int] | None = None,
) -> list[int]:
    """Deterministically select a fraction of episode indices for data-efficiency runs.

    When ``stratify_labels`` is provided (e.g., task IDs in multi-task LIBERO), each
    label group contributes at least 1 episode and roughly ``fraction`` of its episodes.
    Returned indices are sorted in ascending order.
    """
    if total_episodes <= 0:
        raise ValueError(f"total_episodes must be positive, got {total_episodes}")
    if not (0.0 < fraction <= 1.0):
        raise ValueError(f"fraction must be in (0, 1], got {fraction}")

    if fraction >= 1.0:
        return list(range(total_episodes))

    rng = np.random.default_rng(seed)

    if stratify_labels is None:
        k = max(1, int(round(total_episodes * fraction)))
        k = min(k, total_episodes)
        chosen = rng.choice(total_episodes, size=k, replace=False)
        return sorted(int(i) for i in chosen)

    if len(stratify_labels) != total_episodes:
        raise ValueError(
            f"stratify_labels length ({len(stratify_labels)}) must equal "
            f"total_episodes ({total_episodes})"
        )

    groups: dict[str | int, list[int]] = defaultdict(list)
    for idx, label in enumerate(stratify_labels):
        groups[label].append(idx)

    selected: list[int] = []
    for label in sorted(groups.keys(), key=str):
        members = groups[label]
        k = max(1, int(math.floor(len(members) * fraction + 0.5)))
        k = min(k, len(members))
        picked = rng.choice(members, size=k, replace=False)
        selected.extend(int(i) for i in picked)

    return sorted(selected)
