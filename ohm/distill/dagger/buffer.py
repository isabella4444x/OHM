"""Reset-boundary-preserving replay buffer used by OHM DAgger."""

from __future__ import annotations

from collections import deque
from collections.abc import Mapping, Sequence
import random
from typing import Any

import numpy as np


OBS_FIELDS = ("proprio", "observation_pointcloud", "synthetic_robot_pointcloud")
COND_FIELDS = ("motion_condition", "condition_pointcloud")
REQUIRED_FIELDS = (*OBS_FIELDS, *COND_FIELDS, "expert_action", "action_loss_mask")
PROVENANCE_FIELDS = ("offline", "online")
ROLLOUT_CONTROLLERS = ("offline", "expert", "student", "mixed")


class DAggerReplayBuffer:
    """A bounded replay of contiguous per-environment segments.

    A segment may end at ``done`` or at the collection transition budget. This
    preserves DP3 temporal boundaries without requiring a complete episode.
    Capacity is measured in transitions; the oldest whole segment is evicted
    first.
    """

    def __init__(self, capacity: int, seed: int = 42) -> None:
        if capacity <= 0:
            raise ValueError("capacity must be positive")
        self.capacity = int(capacity)
        self._episodes: deque[dict[str, np.ndarray]] = deque()
        self._episode_provenance: deque[str] = deque()
        self._episode_rollout_controllers: deque[str] = deque()
        self._num_steps = 0
        self._rng = random.Random(seed)

    def __len__(self) -> int:
        return self._num_steps

    def clear(self) -> None:
        """Discard every retained episode and its bookkeeping metadata."""
        self._episodes.clear()
        self._episode_provenance.clear()
        self._episode_rollout_controllers.clear()
        self._num_steps = 0

    def empty_like(self) -> "DAggerReplayBuffer":
        return DAggerReplayBuffer(self.capacity)

    def retain_fraction_from(
        self, source: "DAggerReplayBuffer", fraction: float, seed: int
    ) -> dict[str, int | float]:
        """Keep whole segments from a finished collection for future rounds."""
        rng = random.Random(seed)
        records = list(source.episode_records)
        retained_steps = retained_episodes = 0
        controller_steps = {name: 0 for name in ROLLOUT_CONTROLLERS}
        controller_episodes = {name: 0 for name in ROLLOUT_CONTROLLERS}
        # Pure expert anchors are recollected every round. Keep only states
        # visited by the student (including teacher_mix episodes) for replay.
        for controller in ("student", "mixed"):
            bucket = [record for record in records if record[2] == controller]
            rng.shuffle(bucket)
            count = round(len(bucket) * fraction)
            for episode, provenance, label in bucket[:count]:
                steps = self.add_episode(
                    episode, provenance=provenance, rollout_controller=label
                )
                retained_steps += steps
                retained_episodes += 1
                controller_steps[controller] += steps
                controller_episodes[controller] += 1
        return {
            "buffer_retained_steps": retained_steps,
            "buffer_retained_episodes": retained_episodes,
            "buffer_retained_step_fraction": retained_steps / max(len(source), 1),
            **{f"buffer_retained_{name}_steps": count
               for name, count in controller_steps.items()},
            **{f"buffer_retained_{name}_episodes": count
               for name, count in controller_episodes.items()},
        }

    @property
    def num_episodes(self) -> int:
        return len(self._episodes)

    @property
    def episodes(self) -> tuple[Mapping[str, np.ndarray], ...]:
        return tuple(self._episodes)

    @property
    def episode_records(
        self,
    ) -> tuple[tuple[Mapping[str, np.ndarray], str, str], ...]:
        """Return episodes with source/controller metadata for worker transfer."""
        return tuple(
            zip(
                self._episodes,
                self._episode_provenance,
                self._episode_rollout_controllers,
                strict=True,
            )
        )

    def add_episode(
        self,
        episode: Mapping[str, np.ndarray],
        *,
        provenance: str = "online",
        rollout_controller: str | None = None,
    ) -> int:
        if provenance not in PROVENANCE_FIELDS:
            raise ValueError(
                f"provenance must be one of {PROVENANCE_FIELDS}, got {provenance!r}"
            )
        if rollout_controller is None:
            rollout_controller = "offline" if provenance == "offline" else "mixed"
        if rollout_controller not in ROLLOUT_CONTROLLERS:
            raise ValueError(
                f"rollout_controller must be one of {ROLLOUT_CONTROLLERS}, "
                f"got {rollout_controller!r}"
            )
        missing = [field for field in REQUIRED_FIELDS if field not in episode]
        if missing:
            raise KeyError(f"DAgger episode is missing fields: {missing}")

        fields = (*REQUIRED_FIELDS, *(("depth_image",) if "depth_image" in episode else ()))
        arrays = {field: np.asarray(episode[field], dtype=np.float32) for field in fields}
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
            self._episode_provenance.popleft()
            self._episode_rollout_controllers.popleft()
            self._num_steps -= int(removed["expert_action"].shape[0])
        self._episodes.append(arrays)
        self._episode_provenance.append(provenance)
        self._episode_rollout_controllers.append(rollout_controller)
        self._num_steps += length
        return length

    def sample_batch(
        self,
        batch_size: int,
        *,
        horizon: int,
        n_obs_steps: int,
        n_action_steps: int,
        n_prio_steps: int | None = None,
        future_cond_offsets: Sequence[int] = (),
        action_clip: Sequence[float] | None = None,
        device: str | Any = "cpu",
        return_provenance: bool = False,
        return_rollout_controller: bool = False,
        windows: Sequence[tuple[int, int]] | None = None,
    ) -> dict[str, Any]:
        """Sample with the same temporal alignment as ``OHMDP3Dataset``."""
        import torch

        if not self._episodes:
            raise RuntimeError("Cannot sample an empty DAgger replay buffer")
        if batch_size <= 0 or horizon <= 0 or n_obs_steps <= 0 or n_action_steps <= 0:
            raise ValueError("batch_size, horizon, n_obs_steps and n_action_steps must be positive")

        offsets = tuple(sorted({int(value) for value in future_cond_offsets}))
        n_prio_steps = n_obs_steps if n_prio_steps is None else int(n_prio_steps)
        if n_prio_steps < 1:
            raise ValueError("n_prio_steps must be positive")
        if any(value < 0 for value in offsets):
            raise ValueError("future_cond_offsets must be non-negative")
        sample_horizon = max(horizon, max(offsets, default=-1) + 1)
        pad_before = n_obs_steps - 1
        pad_after = n_action_steps - 1

        if windows is None:
            candidates = self.window_candidates(
                horizon=horizon,
                n_obs_steps=n_obs_steps,
                n_action_steps=n_action_steps,
                future_cond_offsets=offsets,
            )
            if not candidates:
                raise RuntimeError("DAgger replay contains no sampleable windows")
            selected_windows = [self._rng.choice(candidates) for _ in range(batch_size)]
        else:
            selected_windows = list(windows)
        if not selected_windows:
            raise ValueError("windows must not be empty when explicitly supplied")
        if windows is not None and len(selected_windows) != batch_size:
            raise ValueError(
                f"batch_size={batch_size} does not match {len(selected_windows)} windows"
            )

        selected_have_depth = ["depth_image" in self._episodes[eid] for eid, _ in selected_windows]
        if any(selected_have_depth) and not all(selected_have_depth):
            raise ValueError("Cannot mix replay episodes with and without depth_image in one batch")
        obs_fields = (*OBS_FIELDS, *(("depth_image",) if all(selected_have_depth) else ()))
        obs_batch = {field: [] for field in obs_fields}
        cond_batch = {field: [] for field in COND_FIELDS}
        future_batch = {field: [] for field in COND_FIELDS} if offsets else None
        action_batch: list[np.ndarray] = []
        mask_batch: list[np.ndarray] = []
        provenance_batch: list[str] = []
        rollout_controller_batch: list[str] = []

        for episode_id, start in selected_windows:
            episode = self._episodes[episode_id]
            provenance_batch.append(self._episode_provenance[episode_id])
            rollout_controller_batch.append(
                self._episode_rollout_controllers[episode_id]
            )
            length = int(episode["expert_action"].shape[0])
            seq_idx = np.clip(start + np.arange(horizon), 0, length - 1)
            obs_idx = seq_idx[:n_obs_steps]
            prio_idx = np.clip(start + n_obs_steps - n_prio_steps + np.arange(n_prio_steps), 0, length - 1)
            for field in obs_fields:
                obs_batch[field].append(episode[field][prio_idx if field == "proprio" else obs_idx])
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
        if return_provenance:
            # This is trainer bookkeeping only; it is removed before the batch
            # reaches the DP3 model.
            batch["_provenance"] = provenance_batch
        if return_rollout_controller:
            # Trainer-only metadata; remove it before calling the DP3 model.
            batch["_rollout_controller"] = rollout_controller_batch
        return batch

    def window_candidates(
        self,
        *,
        horizon: int,
        n_obs_steps: int,
        n_action_steps: int,
        future_cond_offsets: Sequence[int] = (),
    ) -> list[tuple[int, int]]:
        """Enumerate all valid padded temporal windows without sampling."""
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
            candidates.extend(
                (episode_id, start)
                for start in range(min_start, max_start + 1)
            )
        return candidates

    def provenance_summary(self) -> dict[str, int | float]:
        """Return exact source composition of the currently retained replay."""
        step_counts = {source: 0 for source in PROVENANCE_FIELDS}
        episode_counts = {source: 0 for source in PROVENANCE_FIELDS}
        controller_step_counts = {source: 0 for source in ROLLOUT_CONTROLLERS}
        controller_episode_counts = {source: 0 for source in ROLLOUT_CONTROLLERS}
        for episode, source, controller in zip(
            self._episodes,
            self._episode_provenance,
            self._episode_rollout_controllers,
            strict=True,
        ):
            step_counts[source] += int(episode["expert_action"].shape[0])
            episode_counts[source] += 1
            controller_step_counts[controller] += int(episode["expert_action"].shape[0])
            controller_episode_counts[controller] += 1
        total = max(int(self._num_steps), 1)
        result: dict[str, int | float] = {}
        for source in PROVENANCE_FIELDS:
            if step_counts[source] <= 0:
                continue
            result[f"{source}_steps"] = step_counts[source]
            result[f"{source}_episodes"] = episode_counts[source]
            result[f"{source}_fraction"] = step_counts[source] / total
        for controller in ROLLOUT_CONTROLLERS:
            if controller_step_counts[controller] <= 0:
                continue
            result[f"{controller}_rollout_steps"] = controller_step_counts[controller]
            result[f"{controller}_rollout_episodes"] = controller_episode_counts[controller]
        return result

    def summary(self) -> dict[str, int]:
        return {
            "capacity": self.capacity,
            "num_steps": self._num_steps,
            "num_episodes": len(self._episodes),
            **self.provenance_summary(),
        }
