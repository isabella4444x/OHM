"""Portable rollout schema between OHM experts and students."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np


@dataclass
class DistillEpisode:
    """One expert rollout with student observation, condition, and target action."""

    observation: np.ndarray
    condition: np.ndarray
    action: np.ndarray
    metadata: dict[str, object] = field(default_factory=dict)

    def validate(self) -> None:
        lengths = {x.shape[0] for x in (self.observation, self.condition, self.action)}
        if len(lengths) != 1:
            raise ValueError(f"Episode fields have inconsistent lengths: {sorted(lengths)}")
        if any(x.ndim != 2 for x in (self.observation, self.condition, self.action)):
            raise ValueError("observation, condition, and action must be rank-2 [T, D] arrays")

    def save(self, path: str | Path) -> Path:
        self.validate()
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            path,
            observation=self.observation.astype(np.float32),
            condition=self.condition.astype(np.float32),
            action=self.action.astype(np.float32),
            metadata=np.asarray(json.dumps(self.metadata)),
        )
        return path

    @classmethod
    def load(cls, path: str | Path) -> "DistillEpisode":
        with np.load(path, allow_pickle=False) as data:
            episode = cls(
                observation=data["observation"],
                condition=data["condition"],
                action=data["action"],
                metadata=json.loads(str(data["metadata"])),
            )
        episode.validate()
        return episode
