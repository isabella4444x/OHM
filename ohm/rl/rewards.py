"""Reference tracking reward primitives."""

from __future__ import annotations

import numpy as np


def exponential_tracking_reward(error: np.ndarray, scale: float) -> float:
    return float(np.exp(-scale * np.square(error).mean()))


def action_rate_penalty(action: np.ndarray, previous_action: np.ndarray) -> float:
    return float(np.square(action - previous_action).mean())
