"""Human motion dataset adapters for retargeting."""

from __future__ import annotations

from pathlib import Path

import numpy as np


class HumanMotionDataset:
    """Loads world-space human joint trajectories shaped ``[T, J, 3]``."""

    def __init__(self, root: str | Path, pattern: str = "**/*"):
        self.paths = sorted(
            path for path in Path(root).glob(pattern) if path.suffix in {".npy", ".npz"}
        )
        if not self.paths:
            raise FileNotFoundError(f"No .npy or .npz human motions found under {root}")

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, index: int) -> dict[str, object]:
        path = self.paths[index]
        if path.suffix == ".npy":
            joints = np.load(path, allow_pickle=False)
            metadata: dict[str, object] = {}
        else:
            with np.load(path, allow_pickle=False) as data:
                key = "global_joint_positions" if "global_joint_positions" in data else "joints"
                if key not in data:
                    raise ValueError(f"{path} must contain 'global_joint_positions' or 'joints'")
                joints = np.asarray(data[key])
                metadata = {name: np.asarray(data[name]).tolist() for name in data.files if name != key}
        if joints.ndim != 3 or joints.shape[-1] != 3:
            raise ValueError(f"{path} must contain world joints shaped [T, J, 3]")
        return {"name": path.stem, "joints": joints.astype(np.float32), "metadata": metadata}
