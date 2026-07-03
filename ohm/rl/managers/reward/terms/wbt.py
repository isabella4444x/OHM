"""Reward terms for Whole Body Tracking tasks."""

from __future__ import annotations

import re
from typing import TYPE_CHECKING, List

import torch

from ohm.rl.config_types.reward import RewardTermCfg
from ohm.rl.managers.command.terms.wbt import MotionCommand
from ohm.rl.managers.reward.base import RewardTermBase
from ohm.rl.utils.rotations import quat_error_magnitude

if TYPE_CHECKING:
    from ohm.rl.envs.wbt.wbt_manager import WholeBodyTrackingManager


def _get_motion_command_and_assert_type(env: WholeBodyTrackingManager) -> MotionCommand:
    motion_command = env.command_manager.get_state("motion_command")
    assert motion_command is not None, "motion_command not found in command manager"
    assert isinstance(motion_command, MotionCommand), f"Expected MotionCommand, got {type(motion_command)}"
    return motion_command


#########################################################################################################
## terms same to managers/reward/terms/locomotion.py
#########################################################################################################


def penalty_action_rate(env: WholeBodyTrackingManager) -> torch.Tensor:
    """Penalize changes in actions between steps.

    Args:
        env: The environment instance

    Returns:
        Reward tensor [num_envs]
    """
    actions = env.action_manager.action
    prev_actions = env.action_manager.prev_action
    return torch.sum(torch.square(prev_actions - actions), dim=1)


def limits_dof_pos(env: WholeBodyTrackingManager, soft_dof_pos_limit: float = 0.95) -> torch.Tensor:
    """Penalize joint positions too close to limits.

    Args:
        env: The environment instance
        soft_dof_pos_limit: Soft limit as fraction of hard limit

    Returns:
        Reward tensor [num_envs]
    """
    # Use soft limits as fraction of hard limits
    m = (env.simulator.hard_dof_pos_limits[:, 0] + env.simulator.hard_dof_pos_limits[:, 1]) / 2  # type: ignore[attr-defined]
    r = env.simulator.hard_dof_pos_limits[:, 1] - env.simulator.hard_dof_pos_limits[:, 0]  # type: ignore[attr-defined]
    lower_soft_limit = m - 0.5 * r * soft_dof_pos_limit
    upper_soft_limit = m + 0.5 * r * soft_dof_pos_limit

    out_of_limits = -(env.simulator.dof_pos - lower_soft_limit).clip(max=0.0)  # lower limit
    out_of_limits += (env.simulator.dof_pos - upper_soft_limit).clip(min=0.0)
    return torch.sum(out_of_limits, dim=1)


#########################################################################################################
## terms specific to Whole Body Tracking
#########################################################################################################

# ================================================================================================
# Robot Tracking Rewards
# ================================================================================================


def motion_global_ref_position_error_exp(env: WholeBodyTrackingManager, sigma: float) -> torch.Tensor:
    motion_command = _get_motion_command_and_assert_type(env)
    error = torch.sum(torch.square(motion_command.ref_pos_w - motion_command.robot_ref_pos_w), dim=-1)
    return torch.exp(-error / sigma**2)


def motion_global_ref_orientation_error_exp(env: WholeBodyTrackingManager, sigma: float) -> torch.Tensor:
    motion_command = _get_motion_command_and_assert_type(env)
    error = quat_error_magnitude(motion_command.ref_quat_w, motion_command.robot_ref_quat_w) ** 2
    return torch.exp(-error / sigma**2)


def motion_relative_body_position_error_exp(env: WholeBodyTrackingManager, sigma: float) -> torch.Tensor:
    motion_command = _get_motion_command_and_assert_type(env)
    error = torch.sum(torch.square(motion_command.body_pos_relative_w - motion_command.robot_body_pos_w), dim=-1)
    return torch.exp(-error.mean(-1) / sigma**2)


def motion_relative_body_orientation_error_exp(env: WholeBodyTrackingManager, sigma: float) -> torch.Tensor:
    motion_command = _get_motion_command_and_assert_type(env)
    error = quat_error_magnitude(motion_command.body_quat_relative_w, motion_command.robot_body_quat_w) ** 2
    return torch.exp(-error.mean(-1) / sigma**2)


def motion_global_body_lin_vel(env: WholeBodyTrackingManager, sigma: float) -> torch.Tensor:
    motion_command = _get_motion_command_and_assert_type(env)
    error = torch.sum(torch.square(motion_command.body_lin_vel_w - motion_command.robot_body_lin_vel_w), dim=-1)
    return torch.exp(-error.mean(-1) / sigma**2)


def motion_global_body_ang_vel(env: WholeBodyTrackingManager, sigma: float) -> torch.Tensor:
    motion_command = _get_motion_command_and_assert_type(env)
    error = torch.sum(torch.square(motion_command.body_ang_vel_w - motion_command.robot_body_ang_vel_w), dim=-1)
    return torch.exp(-error.mean(-1) / sigma**2)


# ================================================================================================
# Object Tracking Rewards
# ================================================================================================


def object_global_ref_position_error_exp(env: WholeBodyTrackingManager, sigma: float) -> torch.Tensor:
    motion_command = _get_motion_command_and_assert_type(env)
    error = torch.sum(torch.square(motion_command.object_pos_w - motion_command.simulator_object_pos_w), dim=-1)
    return torch.exp(-error / sigma**2)


def object_global_ref_orientation_error_exp(env: WholeBodyTrackingManager, sigma: float) -> torch.Tensor:
    motion_command = _get_motion_command_and_assert_type(env)
    error = quat_error_magnitude(motion_command.object_quat_w, motion_command.simulator_object_quat_w) ** 2
    return torch.exp(-error / sigma**2)


def _aligned_binary_contacts(
    env: WholeBodyTrackingManager,
    force_threshold: float | None = None,
    force_thresholds: dict[str, float] | None = None,
    part_names: list[str] | None = None,
    target_names: list[str] | None = None,
) -> tuple[torch.Tensor, torch.Tensor] | None:
    """Return aligned ``(desired, actual)`` binary contact tensors."""
    simulator = env.simulator
    if not getattr(simulator, "use_contact_match", False):
        return None

    motion_command = _get_motion_command_and_assert_type(env)
    target_contact = motion_command.contact
    motion_part_names = list(getattr(motion_command.motion, "contact_part_names", []))
    motion_target_names = list(getattr(motion_command.motion, "contact_target_names", []))
    motion_point_names = list(getattr(motion_command.motion, "contact_point_names", []))
    if target_contact.numel() == 0 or not motion_part_names or not motion_target_names:
        return None

    simulator_part_names = list(getattr(simulator, "contact_part_names", []))
    simulator_target_names = list(getattr(simulator, "contact_target_names", []))
    simulator_point_names = list(getattr(simulator, "contact_point_names", []))
    if motion_point_names != simulator_point_names:
        raise RuntimeError(
            "Contact annotation points do not match the simulator canonical points. "
            "Re-run scripts/retarget/run_process_contact.sh for this motion. "
            f"motion={motion_point_names}, simulator={simulator_point_names}"
        )
    selected_parts = part_names or [name for name in motion_part_names if name in simulator_part_names]
    selected_targets = target_names or [name for name in motion_target_names if name in simulator_target_names]
    if not selected_parts or not selected_targets:
        return None

    simulator_part_ids = torch.tensor(
        [simulator_part_names.index(name) for name in selected_parts],
        dtype=torch.long,
        device=env.device,
    )
    motion_part_ids = torch.tensor(
        [motion_part_names.index(name) for name in selected_parts],
        dtype=torch.long,
        device=env.device,
    )
    simulator_target_ids = torch.tensor(
        [simulator_target_names.index(name) for name in selected_targets],
        dtype=torch.long,
        device=env.device,
    )
    motion_target_ids = torch.tensor(
        [motion_target_names.index(name) for name in selected_targets],
        dtype=torch.long,
        device=env.device,
    )

    fallback_threshold = (
        simulator.simulator_config.contact_sensor_force_threshold
        if force_threshold is None else force_threshold
    )
    if force_thresholds is not None:
        configured_thresholds = force_thresholds
    elif force_threshold is not None:
        configured_thresholds = {}
    else:
        configured_thresholds = simulator.simulator_config.contact_sensor_force_thresholds
    threshold = torch.tensor(
        [configured_thresholds.get(name, fallback_threshold) for name in selected_targets],
        dtype=simulator.contact_part_force_magnitude.dtype,
        device=env.device,
    ).view(1, 1, -1)
    actual_contact = simulator.contact_part_force_magnitude.index_select(
        1, simulator_part_ids
    ).index_select(2, simulator_target_ids) > threshold
    desired_contact = target_contact.index_select(1, motion_part_ids).index_select(
        2, motion_target_ids
    )
    return desired_contact, actual_contact


def contact_mismatch(
    env: WholeBodyTrackingManager,
    force_threshold: float | None = None,
    force_thresholds: dict[str, float] | None = None,
    part_names: list[str] | None = None,
    target_names: list[str] | None = None,
) -> torch.Tensor:
    """Return the fraction of actual contacts that mismatch the desired labels."""
    contacts = _aligned_binary_contacts(
        env, force_threshold, force_thresholds, part_names, target_names
    )
    if contacts is None:
        return torch.zeros(env.num_envs, dtype=torch.float32, device=env.device)
    desired_contact, actual_contact = contacts
    return (actual_contact != desired_contact).float().mean(dim=(1, 2))


def contact_correctness(
    env: WholeBodyTrackingManager,
    force_threshold: float | None = None,
    force_thresholds: dict[str, float] | None = None,
    part_names: list[str] | None = None,
    target_names: list[str] | None = None,
) -> torch.Tensor:
    """Reward desired-positive contacts that are present in simulation.

    This implements ``sum(desired == actual)`` only where ``desired == 1``.
    The reward manager applies the configured term weight and environment dt.
    """
    contacts = _aligned_binary_contacts(
        env, force_threshold, force_thresholds, part_names, target_names
    )
    if contacts is None:
        return torch.zeros(env.num_envs, dtype=torch.float32, device=env.device)
    desired_contact, actual_contact = contacts
    return (desired_contact & actual_contact).float().sum(dim=(1, 2))


# ================================================================================================
# Undesired Contacts Rewards
# ================================================================================================


class UndesiredContacts(RewardTermBase):
    def __init__(self, cfg: RewardTermCfg, env: WholeBodyTrackingManager):
        super().__init__(cfg, env)
        self.env = env
        undesired_contacts_body_names = [
            body_name
            for body_name in self.env.simulator.body_names  # type: ignore[attr-defined]
            if re.match(cfg.params.get("undesired_contacts_body_names", ""), body_name)
        ]
        self.undesired_contacts_body_indexes = self._get_index_of_a_in_b(
            undesired_contacts_body_names,
            self.env.simulator.body_names,  # type: ignore[attr-defined]
            self.env.device,
        )
        self.threshold = cfg.params.get("threshold", 1.0)

    def __call__(self, env: WholeBodyTrackingManager, **kwargs) -> torch.Tensor:
        # (num_envs, history_length, num_bodies, 3)
        net_contact_forces = self.env.simulator.contact_forces_history
        is_contact = (
            torch.max(torch.norm(net_contact_forces[:, :, self.undesired_contacts_body_indexes], dim=-1), dim=1)[0]
            > self.threshold
        )
        return torch.sum(is_contact, dim=1)

    def reset(self, env_ids: torch.Tensor | None = None) -> None:
        pass

    #########################################################################################################
    ## Internal Helper functions
    #########################################################################################################
    def _get_index_of_a_in_b(self, a_names: List[str], b_names: List[str], device: str = "cpu") -> torch.Tensor:
        indexes = []
        for name in a_names:
            assert name in b_names, f"The specified name ({name}) doesn't exist: {b_names}"
            indexes.append(b_names.index(name))
        return torch.tensor(indexes, dtype=torch.long, device=device)
