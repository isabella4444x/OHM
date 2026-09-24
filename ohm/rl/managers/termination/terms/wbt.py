"""Whole Body Tracking-specific termination terms."""

from __future__ import annotations

from typing import Any, List

from ohm.rl.config_types.termination import TerminationTermCfg
from ohm.rl.envs.wbt.wbt_manager import WholeBodyTrackingManager
from ohm.rl.managers.command.terms.wbt import MotionCommand
from ohm.rl.managers.observation.terms.wbt import gravity_vector
from ohm.rl.managers.termination.base import TerminationTermBase
from ohm.rl.utils.rotations import (
    quat_error_magnitude,
    quat_rotate_inverse,
)
from ohm.rl.utils.safe_torch_import import torch


#########################################################################################################
## Termination terms
#########################################################################################################
def motion_ends(env, **_) -> torch.Tensor:
    """Terminate if the motion ends."""
    motion_command = env.command_manager.get_state("motion_command")
    # ``trajectory_end_steps`` is per environment.  It equals the single
    # sequence length in the legacy environment and the assigned source
    # sequence end in the multi-sequence environment.
    return motion_command.time_steps >= motion_command.trajectory_end_steps - 2


class BadTracking(TerminationTermBase):
    """Terminate if the tracking is bad.

    - bad ref pos
    - bad ref ori
    - bad motion body pos
    if has object:
        - bad object pos
        - bad object ori

    When bad tracking is detected, the motion_commmand.AdaptiveTimestepsSampler will be updated.
    """

    def __init__(self, cfg: TerminationTermCfg, env: WholeBodyTrackingManager):
        super().__init__(cfg, env)

        self.bad_ref_pos_threshold = cfg.params["bad_ref_pos_threshold"]
        self.bad_ref_ori_threshold = cfg.params["bad_ref_ori_threshold"]

        self.bad_motion_body_pos_body_names = cfg.params["bad_motion_body_pos_body_names"]

        # NOTE: body_names_to_track is shared with command_manager
        self.body_names_to_track = cfg.params["body_names_to_track"]
        self.bad_motion_body_pos_threshold = cfg.params["bad_motion_body_pos_threshold"]
        self.bad_motion_body_pos_body_indexes = self._get_index_of_a_in_b(
            self.bad_motion_body_pos_body_names, self.body_names_to_track, self.env.device
        )

        self.bad_object_pos_threshold = cfg.params["bad_object_pos_threshold"]
        self.bad_object_ori_threshold = cfg.params["bad_object_ori_threshold"]

    def __call__(self, env: Any, **kwargs) -> torch.Tensor:
        motion_command = self.env.command_manager.get_state("motion_command")
        assert motion_command.motion_cfg.body_names_to_track == self.body_names_to_track, (
            "body_names_to_track in motion_command and termination.params are not the same"
            f"motion_command.motion_cfg.body_names_to_track: {motion_command.motion_cfg.body_names_to_track}"
            f"termination.params['body_names_to_track']: {self.body_names_to_track}"
        )

        # return torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
        bad_ref_pos = self.bad_ref_pos(motion_command)
        bad_ref_ori = self.bad_ref_ori(motion_command)
        bad_motion_body_pos = self.bad_motion_body_pos(motion_command)
        bad_tracking = bad_ref_pos | bad_ref_ori | bad_motion_body_pos

        if motion_command.motion.has_object:
            bad_object_pos = self.bad_object_pos(motion_command)
            bad_object_ori = self.bad_object_ori(motion_command)
            bad_tracking |= bad_object_pos | bad_object_ori

        return bad_tracking

    def bad_ref_pos(self, motion_command: MotionCommand) -> torch.Tensor:
        """Terminate if the reference position is too far from the robot's position."""
        return torch.norm(motion_command.ref_pos_w - motion_command.robot_ref_pos_w, dim=1) > self.bad_ref_pos_threshold

    def bad_ref_ori(self, motion_command: MotionCommand) -> torch.Tensor:
        """Terminate if the reference orientation is too far from the robot's orientation."""
        motion_projected_gravity_b = quat_rotate_inverse(
            motion_command.ref_quat_w, gravity_vector(self.env), w_last=True
        )
        robot_projected_gravity_b = quat_rotate_inverse(
            motion_command.robot_ref_quat_w, gravity_vector(self.env), w_last=True
        )
        return (
            torch.abs(motion_projected_gravity_b[:, 2] - robot_projected_gravity_b[:, 2]) > self.bad_ref_ori_threshold
        )

    def bad_motion_body_pos(self, motion_command: MotionCommand) -> torch.Tensor:
        """Terminate if the motion body position is too far from the robot's body position."""
        body_idx = self.bad_motion_body_pos_body_indexes
        error = torch.norm(
            motion_command.body_pos_relative_w[:, body_idx] - motion_command.robot_body_pos_w[:, body_idx], dim=-1
        )
        return torch.any(error > self.bad_motion_body_pos_threshold, dim=-1)

    def bad_object_pos(self, motion_command: MotionCommand) -> torch.Tensor:
        """Terminate if the object position is too far from the simulator's object position."""
        return (
            torch.norm(motion_command.object_pos_w - motion_command.simulator_object_pos_w, dim=-1)
            > self.bad_object_pos_threshold
        )

    def bad_object_ori(self, motion_command: MotionCommand) -> torch.Tensor:
        """Terminate if the object orientation is too far from the simulator's object orientation."""
        return (
            quat_error_magnitude(motion_command.object_quat_w, motion_command.simulator_object_quat_w)
            > self.bad_object_ori_threshold
        )

    def reset(self, env_ids: torch.Tensor | None = None) -> None:
        """Reset internal state for specified environments."""

    #########################################################################################################
    ## Internal Helper functions
    #########################################################################################################
    def _get_index_of_a_in_b(self, a_names: List[str], b_names: List[str], device: str = "cpu") -> torch.Tensor:
        indexes = []
        for name in a_names:
            assert name in b_names, f"The specified name ({name}) doesn't exist: {b_names}"
            indexes.append(b_names.index(name))
        return torch.tensor(indexes, dtype=torch.long, device=device)


class BadTrackingZOnly(BadTracking):
    """BadTracking variant using z-axis-only position checks for parity with BM Wo-State-Estimation."""

    def bad_ref_pos(self, motion_command: MotionCommand) -> torch.Tensor:
        """Terminate if the reference z position is too far from the robot's z position."""
        z_err = torch.abs(motion_command.ref_pos_w[:, -1] - motion_command.robot_ref_pos_w[:, -1])
        return z_err > self.bad_ref_pos_threshold

    def bad_motion_body_pos(self, motion_command: MotionCommand) -> torch.Tensor:
        """Terminate if tracked bodies have too much z-axis position error."""
        body_idx = self.bad_motion_body_pos_body_indexes
        error = torch.abs(
            motion_command.body_pos_relative_w[:, body_idx, -1] - motion_command.robot_body_pos_w[:, body_idx, -1]
        )
        return torch.any(error > self.bad_motion_body_pos_threshold, dim=-1)


class DAggerBadTracking(BadTrackingZOnly):
    """DAgger tracking failures with a consecutive-step buffer; RL is unchanged."""

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.object_pos_error_mode = cfg.params["object_pos_error_mode"]
        self.consecutive_failure_steps = cfg.params["consecutive_failure_steps"]
        self.failure_count = torch.zeros(env.num_envs, dtype=torch.long, device=env.device)

    def bad_ref_ori(self, motion_command):
        gravity = gravity_vector(self.env)
        target = quat_rotate_inverse(motion_command.ref_quat_w, gravity, w_last=True)
        actual = quat_rotate_inverse(motion_command.robot_ref_quat_w, gravity, w_last=True)
        return torch.linalg.vector_norm(target - actual, dim=-1) > self.bad_ref_ori_threshold

    def bad_object_pos(self, motion_command):
        delta = motion_command.object_pos_w - motion_command.simulator_object_pos_w
        axes = {"xyz": [0, 1, 2], "z": [2], "xy": [0, 1]}[self.object_pos_error_mode]
        return torch.linalg.vector_norm(delta[..., axes], dim=-1) > self.bad_object_pos_threshold

    def __call__(self, env, **kwargs):
        failure = super().__call__(env, **kwargs)
        self.failure_count[:] = torch.where(failure, self.failure_count + 1, 0)
        return self.failure_count >= self.consecutive_failure_steps

    def reset(self, env_ids=None):
        super().reset(env_ids)
        if env_ids is None:
            self.failure_count.zero_()
        else:
            self.failure_count[env_ids] = 0


class BadTrackingGroundMotion(TerminationTermBase):
    """Reference-relative termination for lying, crawling, sitting and getting up.

    No absolute minimum height or upright requirement. Body offsets retain world
    axes (no rotation alignment), independently of trajectory augmentation mode.
    Each failure reason has its own consecutive-step counter.
    """

    reason_names = ('torso_z', 'torso_xy', 'gravity', 'body_xyz')

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        p = cfg.params
        self.thresholds = torch.tensor([
            p.get('ground_z_threshold', 0.25),
            p.get('ground_xy_threshold', 0.5),
            p.get('ground_gravity_threshold', 0.8),
            p.get('ground_body_threshold', 0.3),
        ], device=env.device)
        if not torch.isfinite(self.thresholds).all() or (self.thresholds <= 0).any():
            raise ValueError('Ground-motion thresholds must be finite and positive')
        self.steps = int(p.get('ground_failure_steps', 3))
        if self.steps < 1:
            raise ValueError('ground_failure_steps must be >= 1')
        self.body_names = p.get('ground_body_names', [
            'pelvis', 'left_knee_link', 'right_knee_link',
            'left_elbow_link', 'right_elbow_link',
            'left_wrist_yaw_link', 'right_wrist_yaw_link',
            'left_ankle_roll_link', 'right_ankle_roll_link',
        ])
        self.failure_counts = torch.zeros((env.num_envs, 4), dtype=torch.long, device=env.device)
        self.last_errors = torch.zeros_like(self.failure_counts, dtype=torch.float)
        self.last_failures = torch.zeros_like(self.failure_counts, dtype=torch.bool)

    def __call__(self, env, **kwargs):
        command = env.command_manager.get_state('motion_command')
        if command.motion.has_object:
            raise ValueError('BadTrackingGroundMotion is for robot-only tasks; use an object-aware mode')
        names = command.motion_cfg.body_names_to_track
        ids = [names.index(name) for name in self.body_names]
        delta = command.ref_pos_w - command.robot_ref_pos_w
        gravity = gravity_vector(env)
        ref_g = quat_rotate_inverse(command.ref_quat_w, gravity, w_last=True)
        actual_g = quat_rotate_inverse(command.robot_ref_quat_w, gravity, w_last=True)
        ref_offsets = command.body_pos_w[:, ids] - command.ref_pos_w[:, None]
        actual_offsets = command.robot_body_pos_w[:, ids] - command.robot_ref_pos_w[:, None]
        errors = torch.stack((
            delta[:, 2].abs(), torch.linalg.vector_norm(delta[:, :2], dim=-1),
            torch.linalg.vector_norm(ref_g - actual_g, dim=-1),
            torch.linalg.vector_norm(ref_offsets - actual_offsets, dim=-1).amax(dim=-1),
        ), dim=-1)
        invalid = ~torch.isfinite(errors).all(dim=-1)
        failure = errors > self.thresholds
        self.failure_counts[:] = torch.where(failure, self.failure_counts + 1, 0)
        self.last_errors.copy_(errors)
        self.last_failures.copy_(self.failure_counts >= self.steps)
        # Per-reason metrics integrate with the existing training logger.
        if hasattr(env, 'log_dict'):
            for i, name in enumerate(self.reason_names):
                env.log_dict[f'ground_tracking/{name}_error'] = errors[:, i].mean()
                env.log_dict[f'ground_tracking/{name}_failed_fraction'] = self.last_failures[:, i].float().mean()
        return self.last_failures.any(dim=-1) | invalid

    def reset(self, env_ids=None):
        ids = slice(None) if env_ids is None else env_ids
        self.failure_counts[ids] = 0
        self.last_errors[ids] = 0
        self.last_failures[ids] = False
