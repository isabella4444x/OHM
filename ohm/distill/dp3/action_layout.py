from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ActionLayout:
    left_wrist: slice
    right_wrist: slice
    left_hand: slice
    right_hand: slice


def get_action_layout(action_dim: int, wrist_action_dim: int = 6) -> ActionLayout:
    if action_dim % 2 != 0 or action_dim <= 2 * wrist_action_dim:
        raise ValueError(f"Hand-specific augmentation requires an even bimanual action dim, got {action_dim}.")
    per_hand = action_dim // 2
    hand_dim = per_hand - wrist_action_dim
    return ActionLayout(
        left_wrist=slice(0, wrist_action_dim),
        right_wrist=slice(wrist_action_dim, 2 * wrist_action_dim),
        left_hand=slice(2 * wrist_action_dim, 2 * wrist_action_dim + hand_dim),
        right_hand=slice(2 * wrist_action_dim + hand_dim, action_dim),
    )
