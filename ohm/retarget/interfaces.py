"""Interfaces for morphology-aware motion retargeting."""

from __future__ import annotations

from typing import Protocol

import numpy as np

from ohm.retarget.motion import RobotMotion


class Retargeter(Protocol):
    def retarget(self, human_joints: np.ndarray, fps: float) -> RobotMotion:
        """Convert world-space human joints into a dynamically usable robot motion."""
