"""Episode-preserving replay buffer used by synchronous OHM DAgger."""

from __future__ import annotations

from collections import deque
from collections.abc import Mapping, Sequence
import random
from typing import Any

import numpy as np


OBS_FIELDS = ("proprio", "observation_pointcloud", "synthetic_robot_pointcloud")
COND_FIELDS = ("motion_condition", "condition_pointcloud")
REQUIRED_FIELDS = (*OBS_FIELDS, *COND_FIELDS, "expert_action", "action_loss_mask")


class DAggerReplayBuffer:
    """A bounded replay of complete episodes.

    Complete episodes are kept so DP3 temporal windows never cross reset
    boundaries. Capacity is measured in transitions; the oldest whole episode
    is evicted first.
    """

    def __init__(self, capacity: int, seed: int = 42) -> None:
        if capacity <= 0:
            raise ValueError("capacity must be positive")
        self.capacity = int(capacity)
        self._episodes: deque[dict[str, np.ndarray]] = deque()
        self._num_steps = 0
        self._rng = random.Random(seed)

    def __len__(self) -> int:
        return self._num_steps

    @property
    def num_episodes(self) -> int:
        return len(self._episodes)

    @property
    def episodes(self) -> tuple[Mapping[str, np.ndarray], ...]:
        return tuple(self._episodes)

    def add_episode(self, episode: Mapping[str, np.ndarray]) -> int:
        missing = [field for field in REQUIRED_FIELDS if field not in episode]
        if missing:
            raise KeyError(f"DAgger episode is missing fields: {missing}")

        arrays = {field: np.asarray(episode[field], dtype=np.float32) for field in REQUIRED_FIELDS}
        lengths = {array.shape[0] for array in arrays.values()}
        if len(lengths) != 1:
            raise ValueError(f"DAgger episode fields have inconsistent lengths: {sorted(lengths)}")
        length = lengths.pop()
        if length <= 0:
            return 0

        # One overlong episode is still useful; retain its newest contiguous tail.
        if length > self.capacity:
            arrays = {field: array[-self.capacity :].copy() for field, array in arrays.items()}
            length = self.capacity
        else:
            arrays = {field: array.copy() for field, array in arrays.items()}

        while self._episodes and self._num_steps + length > self.capacity:
            removed = self._episodes.popleft()
            self._num_steps -= int(removed["expert_action"].shape[0])
        self._episodes.append(arrays)
        self._num_steps += length
        return length

    def sample_batch(
        self,
        batch_size: int,
        *,
        horizon: int,
        n_obs_steps: int,
        n_action_steps: int,
        future_cond_offsets: Sequence[int] = (),
        action_clip: Sequence[float] | None = None,
        device: str | Any = "cpu",
    ) -> dict[str, Any]:
        """Sample with the same temporal alignment as ``OHMDP3Dataset``."""
        import torch

        if not self._episodes:
            raise RuntimeError("Cannot sample an empty DAgger replay buffer")
        if batch_size <= 0 or horizon <= 0 or n_obs_steps <= 0 or n_action_steps <= 0:
            raise ValueError("batch_size, horizon, n_obs_steps and n_action_steps must be positive")

        offsets = tuple(sorted({int(value) for value in future_cond_offsets}))
        if any(value < 0 for value in offsets):
            raise ValueError("future_cond_offsets must be non-negative")
        sample_horizon = max(horizon, max(offsets, default=-1) + 1)
        pad_before = n_obs_steps - 1
        pad_after = n_action_steps - 1

        candidates: list[tuple[int, int]] = []
        for episode_id, episode in enumerate(self._episodes):
            length = int(episode["expert_action"].shape[0])
            min_start = -pad_before
            max_start = length - sample_horizon + pad_after
            if max_start < min_start:
                max_start = min_start
            candidates.extend((episode_id, start) for start in range(min_start, max_start + 1))
        if not candidates:
            raise RuntimeError("DAgger replay contains no sampleable windows")

        obs_batch = {field: [] for field in OBS_FIELDS}
        cond_batch = {field: [] for field in COND_FIELDS}
        future_batch = {field: [] for field in COND_FIELDS} if offsets else None
        action_batch: list[np.ndarray] = []
        mask_batch: list[np.ndarray] = []

        for _ in range(batch_size):
            episode_id, start = self._rng.choice(candidates)
            episode = self._episodes[episode_id]
            length = int(episode["expert_action"].shape[0])
            seq_idx = np.clip(start + np.arange(horizon), 0, length - 1)
            obs_idx = seq_idx[:n_obs_steps]
            for field in OBS_FIELDS:
                obs_batch[field].append(episode[field][obs_idx])
            for field in COND_FIELDS:
                cond_batch[field].append(episode[field][seq_idx])
            action = episode["expert_action"][seq_idx]
            if action_clip is not None:
                action = np.clip(action, float(action_clip[0]), float(action_clip[1]))
            action_batch.append(action.astype(np.float32, copy=False))
            mask_batch.append(episode["action_loss_mask"][seq_idx])
            if future_batch is not None:
                future_idx = np.clip(start + np.asarray(offsets), 0, length - 1)
                for field in COND_FIELDS:
                    future_batch[field].append(episode[field][future_idx])

        def tensor(values: list[np.ndarray]):
            return torch.as_tensor(np.stack(values), device=device, dtype=torch.float32)

        batch: dict[str, Any] = {
            "obs": {field: tensor(values) for field, values in obs_batch.items()},
            "cond": {field: tensor(values) for field, values in cond_batch.items()},
            "action": tensor(action_batch),
            "action_loss_mask": tensor(mask_batch),
        }
        if future_batch is not None:
            batch["future_cond"] = {
                field: tensor(values) for field, values in future_batch.items()
            }
        return batch

    def summary(self) -> dict[str, int]:
        return {
            "capacity": self.capacity,
            "num_steps": self._num_steps,
            "num_episodes": len(self._episodes),
        }
