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
        self.contract = self._validate_contract()
        self.index: list[tuple[int, int]] = []
        required = max(horizon - 1, max(condition_offsets, default=0))
        for episode_idx, episode in enumerate(self.episodes):
            for start in range(episode.action.shape[0] - required):
                self.index.append((episode_idx, start))

    def _validate_contract(self) -> dict[str, object]:
        """Require all processed trajectories to use the same explicit field contract."""
        if not self.episodes:
            return {}
        first = self.episodes[0]
        contract = {
            "observation_dim": int(first.observation.shape[1]),
            "condition_dim": int(first.condition.shape[1]),
            "action_dim": int(first.action.shape[1]),
            "observation_fields": first.metadata.get("observation_fields"),
            "condition_fields": first.metadata.get("condition_fields"),
            "action_field": first.metadata.get("action_field"),
            "observation_slices": first.metadata.get("observation_slices"),
            "condition_slices": first.metadata.get("condition_slices"),
        }
        for index, episode in enumerate(self.episodes[1:], start=1):
            candidate = {
                "observation_dim": int(episode.observation.shape[1]),
                "condition_dim": int(episode.condition.shape[1]),
                "action_dim": int(episode.action.shape[1]),
                "observation_fields": episode.metadata.get("observation_fields"),
                "condition_fields": episode.metadata.get("condition_fields"),
                "action_field": episode.metadata.get("action_field"),
                "observation_slices": episode.metadata.get("observation_slices"),
                "condition_slices": episode.metadata.get("condition_slices"),
            }
            if candidate != contract:
                raise ValueError(
                    f"Processed trajectory {index} has a different student data contract: "
                    f"{candidate} != {contract}"
                )
        return contract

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
