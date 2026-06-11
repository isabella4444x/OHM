"""OHM robot-motion format used by tracking environments and training."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

REQUIRED_FIELDS = (
    "fps",
    "joint_pos",
    "joint_vel",
    "body_pos_w",
    "body_quat_w",
    "body_lin_vel_w",
    "body_ang_vel_w",
    "joint_names",
    "body_names",
)


@dataclass
class RobotMotion:
    fps: float
    joint_pos: np.ndarray
    joint_vel: np.ndarray
    body_pos_w: np.ndarray
    body_quat_w: np.ndarray
    body_lin_vel_w: np.ndarray
    body_ang_vel_w: np.ndarray
    joint_names: np.ndarray
    body_names: np.ndarray

    def validate(self) -> None:
        frames = self.joint_pos.shape[0]
        temporal = (
            self.joint_vel,
            self.body_pos_w,
            self.body_quat_w,
            self.body_lin_vel_w,
            self.body_ang_vel_w,
        )
        if any(value.shape[0] != frames for value in temporal):
            raise ValueError("All robot-motion fields must have the same frame count")
        if self.joint_pos.shape[1] != len(self.joint_names) + 7:
            raise ValueError("joint_pos must be [root_xyz, root_wxyz, joints]")
        if self.joint_vel.shape[1] != len(self.joint_names) + 6:
            raise ValueError("joint_vel must be [root_linear, root_angular, joints]")
        if self.body_pos_w.shape[1] != len(self.body_names):
            raise ValueError("body_pos_w and body_names disagree")

    @property
    def frames(self) -> int:
        return self.joint_pos.shape[0]

    @classmethod
    def load(cls, path: str | Path) -> "RobotMotion":
        with np.load(path, allow_pickle=False) as data:
            missing = sorted(set(REQUIRED_FIELDS) - set(data.files))
            if missing:
                raise ValueError(f"Missing OHM robot-motion fields: {missing}")
            motion = cls(**{key: np.asarray(data[key]) for key in REQUIRED_FIELDS})
        motion.fps = float(np.asarray(motion.fps).reshape(-1)[0])
        motion.validate()
        return motion

    def save(self, path: str | Path) -> Path:
        self.validate()
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path, **{key: getattr(self, key) for key in REQUIRED_FIELDS})
        return path
