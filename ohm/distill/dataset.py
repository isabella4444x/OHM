"""Windowed loader for expert rollout distillation."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from ohm.distill.schema import DistillEpisode


class DistillDataset:
    def __init__(
        self,
        root: str | Path,
        horizon: int,
        condition_offsets: tuple[int, ...] = (0, 1, 2, 4, 8),
    ):
        self.horizon = horizon
        self.condition_offsets = condition_offsets
        self.episodes = [DistillEpisode.load(path) for path in sorted(Path(root).glob("*.npz"))]
        self.index: list[tuple[int, int]] = []
        required = max(horizon - 1, max(condition_offsets, default=0))
        for episode_idx, episode in enumerate(self.episodes):
            for start in range(episode.action.shape[0] - required):
                self.index.append((episode_idx, start))

    def __len__(self) -> int:
        return len(self.index)

    def __getitem__(self, index: int) -> dict[str, np.ndarray]:
        episode_idx, start = self.index[index]
        episode = self.episodes[episode_idx]
        condition_indices = np.asarray([start + offset for offset in self.condition_offsets])
        return {
            "observation": episode.observation[start],
            "condition": episode.condition[condition_indices],
            "action": episode.action[start : start + self.horizon],
        }
