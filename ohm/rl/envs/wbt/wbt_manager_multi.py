"""Fixed, balanced multi-sequence whole-body tracking environment.

The existing :mod:`wbt_manager` remains the single/default environment.  Each
source motion owns a fixed, near-equal group of environments, then every
environment materializes and tracks its own padded, independently augmented
reference row for the entire run.
"""

from __future__ import annotations

import dataclasses
import math
from typing import Any

import torch
from loguru import logger

from ohm.rl.envs.wbt.wbt_manager import WholeBodyTrackingManager
from ohm.rl.managers.command.terms.wbt import MotionCommand
from ohm.rl.utils.rotations import (
    quat_apply_xyzw,
    quat_axis_angle_xyzw,
    quat_compose_xyzw,
    quat_error_magnitude_xyzw,
    quat_inverse_xyzw,
)


_MULTI_MOTION_COMMAND = "ohm.rl.envs.wbt.wbt_manager_multi:MultiMotionCommand"


def balanced_motion_assignment(
    num_envs: int,
    num_motions: int,
    device: str | torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return per-template counts and an env_id-modulo round-robin assignment."""
    if num_motions < 1:
        raise ValueError("Multi-sequence training requires at least one motion")
    if num_envs < num_motions:
        raise ValueError(
            "Multi-sequence training requires at least one environment per motion: "
            f"num_envs={num_envs}, num_motions={num_motions}"
        )

    env_ids = torch.arange(num_envs, dtype=torch.long, device=device)
    motion_ids = env_ids.remainder(num_motions)
    counts = torch.bincount(motion_ids, minlength=num_motions)
    if motion_ids.numel() != num_envs:
        raise RuntimeError("Balanced motion assignment did not cover every environment")
    return counts, motion_ids


def original_reference_counts(
    env_counts: torch.Tensor,
    fraction: float,
    *,
    randomize_trajectory: bool,
) -> torch.Tensor:
    """Compute the original-reference quota independently for every motion."""
    if not 0.0 <= fraction <= 1.0:
        raise ValueError("trajectory_original_reference_fraction must be in [0, 1]")
    if not randomize_trajectory:
        return env_counts.clone()
    return torch.tensor(
        [math.ceil(int(count) * fraction) for count in env_counts.tolist()],
        dtype=torch.long,
        device=env_counts.device,
    )


class MultiMotionCommand(MotionCommand):
    """Motion command with fixed env-to-motion ownership.

    Trajectory randomization is still sampled per environment.  Validation and
    invalid-candidate replacement are constrained to the environment's source
    motion, so one sequence can never silently turn into another.
    """

    def setup(self) -> None:
        requested_motion_files = list(self.motion_cfg.motion_files)
        if not requested_motion_files:
            raise ValueError(
                "WholeBodyTrackingManagerMulti requires motion_config.motion_files"
            )
        super().setup()
        if self.motion.num_motions != len(requested_motion_files):
            raise ValueError(
                "The loaded motion count changed after setup. Default-pose prepend/append "
                "is not supported by the fixed multi-sequence manager: "
                f"requested={len(requested_motion_files)}, loaded={self.motion.num_motions}"
            )

    def init_buffers(self) -> None:
        super().init_buffers()
        self.num_envs_per_motion, self.fixed_motion_ids = balanced_motion_assignment(
            self.num_envs,
            self.motion.num_motions,
            self.device,
        )
        self.motion_ids.copy_(self.fixed_motion_ids)
        if not hasattr(self, "_env_reference_joint_pos"):
            self._setup_env_reference_trajectories()
        elif self._env_reference_joint_pos.shape[0] != self.num_envs:
            raise RuntimeError("Environment count changed after multi-reference setup")
        if not hasattr(self, "original_references_per_motion"):
            self.original_references_per_motion = torch.zeros_like(self.num_envs_per_motion)
        if not getattr(self, "_logged_multi_motion_assignment", False):
            logger.info(
                "Initialized {} independent environment references from {} templates",
                self.num_envs,
                self.motion.num_motions,
            )
            self._logged_multi_motion_assignment = True

    def _setup_env_reference_trajectories(self) -> None:
        """Repeat and last-frame-pad one source sequence for every environment."""
        motion_start = self.motion.motion_start_idx[self.fixed_motion_ids]
        motion_end = self.motion.motion_end_idx[self.fixed_motion_ids]
        self.env_reference_lengths = motion_end - motion_start
        self.max_env_reference_length = int(self.env_reference_lengths.max().item())
        frame_ids = torch.arange(self.max_env_reference_length, device=self.device)
        self.env_reference_frame_mask = (
            frame_ids.unsqueeze(0) < self.env_reference_lengths.unsqueeze(1)
        )
        source_steps = motion_start[:, None] + frame_ids[None, :]
        self._env_reference_source_steps = torch.minimum(
            source_steps,
            (motion_end - 1)[:, None],
        )

        source_steps = self._env_reference_source_steps
        self._env_reference_joint_pos_orig = self.motion.joint_pos[source_steps].clone()
        self._env_reference_joint_vel_orig = self.motion.joint_vel[source_steps].clone()
        self._env_reference_body_pos_orig = self.motion.body_pos_w[
            :, self.tracked_body_indexes
        ][source_steps].clone()
        self._env_reference_body_quat_orig = self.motion.body_quat_w[
            :, self.tracked_body_indexes
        ][source_steps].clone()
        self._env_reference_body_lin_vel_orig = self.motion.body_lin_vel_w[
            :, self.tracked_body_indexes
        ][source_steps].clone()
        self._env_reference_body_ang_vel_orig = self.motion.body_ang_vel_w[
            :, self.tracked_body_indexes
        ][source_steps].clone()
        self._env_reference_contact_orig = self.motion.contact[source_steps].clone()

        self._env_reference_joint_pos = self._env_reference_joint_pos_orig.clone()
        self._env_reference_joint_vel = self._env_reference_joint_vel_orig.clone()
        self._env_reference_body_pos = self._env_reference_body_pos_orig.clone()
        self._env_reference_body_quat = self._env_reference_body_quat_orig.clone()
        self._env_reference_body_lin_vel = self._env_reference_body_lin_vel_orig.clone()
        self._env_reference_body_ang_vel = self._env_reference_body_ang_vel_orig.clone()
        self._env_reference_contact = self._env_reference_contact_orig.clone()

        if self.motion.has_object:
            self._env_reference_object_pos_orig = self.motion.object_pos_w[source_steps].clone()
            self._env_reference_object_quat_orig = self.motion.object_quat_w[source_steps].clone()
            self._env_reference_object_lin_vel_orig = self.motion.object_lin_vel_w[source_steps].clone()
            self._env_reference_object_pos = self._env_reference_object_pos_orig.clone()
            self._env_reference_object_quat = self._env_reference_object_quat_orig.clone()
            self._env_reference_object_lin_vel = self._env_reference_object_lin_vel_orig.clone()

        logger.info(
            "Materialized independent padded references: shape=[{}, {}, ...]",
            self.num_envs,
            self.max_env_reference_length,
        )

    @staticmethod
    def _expand_env_parameter(values: torch.Tensor, parameter: torch.Tensor) -> torch.Tensor:
        shape = (values.shape[0],) + (1,) * (values.ndim - 2) + (parameter.shape[-1],)
        return parameter.view(shape)

    def _transform_positions_for_envs(
        self,
        values: torch.Tensor,
        rotation: torch.Tensor,
        translation: torch.Tensor,
        center: torch.Tensor,
    ) -> torch.Tensor:
        rotation = self._expand_env_parameter(values, rotation).expand(*values.shape[:-1], 4)
        center = self._expand_env_parameter(values, center)
        translation = self._expand_env_parameter(values, translation)
        return quat_apply_xyzw(rotation, values - center) + center + translation

    def _transform_quaternions_for_envs(
        self,
        values: torch.Tensor,
        rotation: torch.Tensor,
    ) -> torch.Tensor:
        rotation = self._expand_env_parameter(values, rotation).expand(*values.shape[:-1], 4)
        return quat_compose_xyzw(rotation, values)

    def _rotate_vectors_for_envs(
        self,
        values: torch.Tensor,
        rotation: torch.Tensor,
    ) -> torch.Tensor:
        rotation = self._expand_env_parameter(values, rotation).expand(*values.shape[:-1], 4)
        return quat_apply_xyzw(rotation, values)

    def _materialize_env_reference_trajectories(self, env_ids: torch.Tensor) -> None:
        """Apply each environment's augmentation to its own padded reference row."""
        if env_ids.numel() == 0:
            return

        global_rotation = self.trajectory_global_rotation_quat[env_ids]
        global_translation = self.trajectory_global_translation[env_ids]
        global_center = self.trajectory_global_rotation_center[env_ids]
        interaction_rotation = self.trajectory_rotation_quat[env_ids]
        interaction_translation = self.trajectory_translation[env_ids]
        interaction_center = self._transform_positions_for_envs(
            self.trajectory_rotation_center[env_ids],
            global_rotation,
            global_translation,
            global_center,
        )
        root_rotation = self.trajectory_root_rotation_quat[env_ids]
        root_translation = self.trajectory_root_translation[env_ids]
        root_center = self._transform_positions_for_envs(
            self.trajectory_root_rotation_center[env_ids],
            global_rotation,
            global_translation,
            global_center,
        )
        ankle_rotation = self.trajectory_ankle_rotation_quat[env_ids]
        ankle_translation = self.trajectory_ankle_translation[env_ids]
        ankle_center = self._transform_positions_for_envs(
            self.trajectory_ankle_rotation_center[env_ids],
            global_rotation,
            global_translation,
            global_center,
        )

        body_pos_orig = self._env_reference_body_pos_orig[env_ids]
        body_pos = self._transform_positions_for_envs(
            body_pos_orig,
            global_rotation,
            global_translation,
            global_center,
        )
        wrists = self._trajectory_wrist_tracked_indices
        ankles = self._trajectory_ankle_tracked_indices
        root = self._trajectory_root_tracked_index
        body_pos[..., wrists, :] = self._transform_positions_for_envs(
            body_pos[..., wrists, :],
            interaction_rotation,
            interaction_translation,
            interaction_center,
        )
        body_pos[..., ankles, :] = self._transform_positions_for_envs(
            body_pos[..., ankles, :],
            ankle_rotation,
            ankle_translation,
            ankle_center,
        )
        body_pos[..., root, :] = self._transform_positions_for_envs(
            body_pos[..., root, :],
            root_rotation,
            root_translation,
            root_center,
        )

        body_quat_orig = self._env_reference_body_quat_orig[env_ids]
        body_quat = self._transform_quaternions_for_envs(body_quat_orig, global_rotation)
        body_quat[..., wrists, :] = self._transform_quaternions_for_envs(
            body_quat[..., wrists, :], interaction_rotation
        )
        body_quat[..., ankles, :] = self._transform_quaternions_for_envs(
            body_quat[..., ankles, :], ankle_rotation
        )
        body_quat[..., root, :] = self._transform_quaternions_for_envs(
            body_quat[..., root, :], root_rotation
        )

        body_lin_vel_orig = self._env_reference_body_lin_vel_orig[env_ids]
        body_lin_vel = self._rotate_vectors_for_envs(body_lin_vel_orig, global_rotation)
        body_lin_vel[..., wrists, :] = self._rotate_vectors_for_envs(
            body_lin_vel[..., wrists, :], interaction_rotation
        )
        body_lin_vel[..., ankles, :] = self._rotate_vectors_for_envs(
            body_lin_vel[..., ankles, :], ankle_rotation
        )
        body_lin_vel[..., root, :] = self._rotate_vectors_for_envs(
            body_lin_vel[..., root, :], root_rotation
        )

        body_ang_vel_orig = self._env_reference_body_ang_vel_orig[env_ids]
        body_ang_vel = self._rotate_vectors_for_envs(body_ang_vel_orig, global_rotation)
        body_ang_vel[..., wrists, :] = self._rotate_vectors_for_envs(
            body_ang_vel[..., wrists, :], interaction_rotation
        )
        body_ang_vel[..., ankles, :] = self._rotate_vectors_for_envs(
            body_ang_vel[..., ankles, :], ankle_rotation
        )
        body_ang_vel[..., root, :] = self._rotate_vectors_for_envs(
            body_ang_vel[..., root, :], root_rotation
        )

        self._env_reference_joint_pos[env_ids] = self._env_reference_joint_pos_orig[env_ids]
        self._env_reference_joint_vel[env_ids] = self._env_reference_joint_vel_orig[env_ids]
        self._env_reference_body_pos[env_ids] = body_pos
        self._env_reference_body_quat[env_ids] = body_quat
        self._env_reference_body_lin_vel[env_ids] = body_lin_vel
        self._env_reference_body_ang_vel[env_ids] = body_ang_vel
        self._env_reference_contact[env_ids] = self._env_reference_contact_orig[env_ids]

        if self.motion.has_object:
            object_pos = self._transform_positions_for_envs(
                self._env_reference_object_pos_orig[env_ids],
                global_rotation,
                global_translation,
                global_center,
            )
            object_pos = self._transform_positions_for_envs(
                object_pos,
                interaction_rotation,
                interaction_translation,
                interaction_center,
            )
            object_quat = self._transform_quaternions_for_envs(
                self._env_reference_object_quat_orig[env_ids], global_rotation
            )
            object_quat = self._transform_quaternions_for_envs(
                object_quat, interaction_rotation
            )
            object_lin_vel = self._rotate_vectors_for_envs(
                self._env_reference_object_lin_vel_orig[env_ids], global_rotation
            )
            object_lin_vel = self._rotate_vectors_for_envs(
                object_lin_vel, interaction_rotation
            )
            self._env_reference_object_pos[env_ids] = object_pos
            self._env_reference_object_quat[env_ids] = object_quat
            self._env_reference_object_lin_vel[env_ids] = object_lin_vel

    def _sample_trajectory_randomization(
        self,
        env_ids: torch.Tensor,
        *,
        force: bool = False,
    ) -> None:
        super()._sample_trajectory_randomization(env_ids, force=force)
        # After validation the working rows contain the final IK/FK solution.
        # A normal episode reset must only move the local step; it must not
        # overwrite those rows with the pre-validation source posture.
        if not self._trajectory_validation_completed:
            self._materialize_env_reference_trajectories(env_ids)

    def _set_identity_trajectory_randomization(self, env_ids: torch.Tensor) -> None:
        super()._set_identity_trajectory_randomization(env_ids)
        if hasattr(self, "_env_reference_body_pos_orig"):
            self._materialize_env_reference_trajectories(env_ids)

    def _assign_motion_ids(self, env_ids: torch.Tensor, *, validating: bool) -> None:
        del validating
        self.motion_ids[env_ids] = self.fixed_motion_ids[env_ids]

    def step(self) -> None:
        super().step()
        audit_step = getattr(self, "_multi_reference_audit_step", 0)
        if audit_step in (0, 7, 31):
            self.assert_reference_integrity()
        self._multi_reference_audit_step = audit_step + 1

    def _reserve_original_reference_trajectories(self) -> torch.Tensor:
        """Reserve the configured original fraction separately for each motion."""
        counts = original_reference_counts(
            self.num_envs_per_motion,
            float(self.motion_cfg.trajectory_original_reference_fraction),
            randomize_trajectory=self.motion_cfg.randomize_trajectory,
        )
        self.trajectory_original_reference_mask.zero_()
        selected_groups: list[torch.Tensor] = []
        for motion_id, count in enumerate(counts.tolist()):
            motion_env_ids = torch.where(self.fixed_motion_ids == motion_id)[0]
            if count:
                permutation = torch.randperm(motion_env_ids.numel(), device=self.device)
                selected_groups.append(motion_env_ids[permutation[:count]])

        if selected_groups:
            original_env_ids = torch.cat(selected_groups)
            self.trajectory_original_reference_mask[original_env_ids] = True
            self._set_identity_trajectory_randomization(original_env_ids)
            self._commit_original_reference(original_env_ids)
        else:
            original_env_ids = torch.empty(0, dtype=torch.long, device=self.device)

        self.original_references_per_motion.copy_(counts)
        logger.info(
            "Reserved {} original references across {} independent environments "
            "(fraction={:.4f})",
            int(counts.sum().item()),
            self.num_envs,
            float(self.motion_cfg.trajectory_original_reference_fraction),
        )
        return original_env_ids

    def _replace_invalid_trajectories(
        self,
        failed_env_ids: torch.Tensor,
        valid_env_ids: torch.Tensor,
    ) -> None:
        """Replace invalid candidates only from valid envs of the same motion."""
        failed_motion_ids = self.fixed_motion_ids[failed_env_ids]
        for motion_id in torch.unique(failed_motion_ids).tolist():
            failed_for_motion = failed_env_ids[failed_motion_ids == motion_id]
            valid_for_motion = valid_env_ids[
                self.fixed_motion_ids[valid_env_ids] == motion_id
            ]
            if valid_for_motion.numel() == 0:
                raise ValueError(
                    "Trajectory validation has no valid fallback for motion "
                    f"{motion_id}; keep a positive original-reference fraction or "
                    "reduce augmentation ranges"
                )
            super()._replace_invalid_trajectories(
                failed_for_motion,
                valid_for_motion,
            )
            # The superclass copies the selected candidate's augmentation
            # parameters and validated robot buffers. Rebuild the materialized
            # object/body source row from those copied parameters as well.
            self._materialize_env_reference_trajectories(failed_for_motion)

        if not torch.equal(self.motion_ids[failed_env_ids], self.fixed_motion_ids[failed_env_ids]):
            raise RuntimeError(
                "Same-motion validation replacement changed a fixed motion assignment"
            )

    def _pad_reference_tail(self, values: torch.Tensor) -> torch.Tensor:
        """Repeat each environment's last real frame through the padded tail."""
        env_ids = torch.arange(self.num_envs, device=self.device)
        last = values[env_ids, self.env_reference_lengths - 1]
        mask_shape = self.env_reference_frame_mask.shape + (1,) * (values.ndim - 2)
        return torch.where(
            self.env_reference_frame_mask.view(mask_shape),
            values,
            last.unsqueeze(1),
        )

    def _finite_difference_reference(self, values: torch.Tensor) -> torch.Tensor:
        frame_ids = torch.arange(self.max_env_reference_length, device=self.device)
        steps = frame_ids.unsqueeze(0).expand(self.num_envs, -1)
        prev_steps = torch.clamp(steps - 1, min=0)
        next_steps = torch.minimum(
            steps + 1,
            (self.env_reference_lengths - 1).unsqueeze(1),
        )
        env_ids = torch.arange(self.num_envs, device=self.device).unsqueeze(1)
        prev_values = values[env_ids, prev_steps]
        next_values = values[env_ids, next_steps]
        span = (next_steps - prev_steps).clamp_min(1).to(values.dtype)
        span_shape = span.shape + (1,) * (values.ndim - 2)
        return (next_values - prev_values) * float(self.motion.fps) / span.view(span_shape)

    def _finite_difference_quaternions(self, values: torch.Tensor) -> torch.Tensor:
        frame_ids = torch.arange(self.max_env_reference_length, device=self.device)
        steps = frame_ids.unsqueeze(0).expand(self.num_envs, -1)
        prev_steps = torch.clamp(steps - 1, min=0)
        next_steps = torch.minimum(
            steps + 1,
            (self.env_reference_lengths - 1).unsqueeze(1),
        )
        env_ids = torch.arange(self.num_envs, device=self.device).unsqueeze(1)
        prev_quat = values[env_ids, prev_steps]
        next_quat = values[env_ids, next_steps]
        delta = quat_compose_xyzw(next_quat, quat_inverse_xyzw(prev_quat))
        axis_angle = quat_axis_angle_xyzw(delta)
        span = (next_steps - prev_steps).clamp_min(1).to(values.dtype)
        span_shape = span.shape + (1,) * (values.ndim - 2)
        return axis_angle * float(self.motion.fps) / span.view(span_shape)

    @torch.no_grad()
    def validate_trajectories(self) -> None:
        super().validate_trajectories()
        if not self._has_validated_trajectory_reference:
            return

        # Publish the final IK/FK candidate into the same per-environment
        # padded reference tensors used by reset, observations, and rewards.
        self._env_reference_joint_pos.copy_(
            self._pad_reference_tail(self.trajectory_joint_pos)
        )
        self._env_reference_body_pos.copy_(
            self._pad_reference_tail(self.trajectory_body_pos)
        )
        self._env_reference_body_quat.copy_(
            self._pad_reference_tail(self.trajectory_body_quat)
        )
        self._env_reference_contact.copy_(
            self._pad_reference_tail(self.trajectory_contact)
        )
        self._env_reference_joint_vel.copy_(
            self._finite_difference_reference(self._env_reference_joint_pos)
        )
        self._env_reference_body_lin_vel.copy_(
            self._finite_difference_reference(self._env_reference_body_pos)
        )
        self._env_reference_body_ang_vel.copy_(
            self._finite_difference_quaternions(self._env_reference_body_quat)
        )
        original = self.trajectory_original_reference_mask
        if torch.any(original):
            self._env_reference_joint_vel[original] = self._env_reference_joint_vel_orig[
                original
            ]
            self._env_reference_body_lin_vel[original] = (
                self._env_reference_body_lin_vel_orig[original]
            )
            self._env_reference_body_ang_vel[original] = (
                self._env_reference_body_ang_vel_orig[original]
            )
        self._update_trajectory_visualization()

    def _env_reference_offsets(self) -> torch.Tensor:
        motion_start = self.motion.motion_start_idx[self.fixed_motion_ids]
        offsets = self.time_steps - motion_start
        return torch.minimum(
            torch.clamp(offsets, min=0),
            self.env_reference_lengths - 1,
        )

    def _gather_env_reference(self, values: torch.Tensor) -> torch.Tensor:
        env_ids = torch.arange(self.num_envs, device=self.device)
        return values[env_ids, self._env_reference_offsets()]

    @property
    def joint_pos(self) -> torch.Tensor:
        return self._gather_env_reference(self._env_reference_joint_pos)

    @property
    def joint_vel(self) -> torch.Tensor:
        return self._gather_env_reference(self._env_reference_joint_vel)

    @property
    def body_pos_w(self) -> torch.Tensor:
        return self._gather_env_reference(
            self._env_reference_body_pos
        ) + self._env.simulator.scene.env_origins[:, None, :]

    @property
    def body_quat_w(self) -> torch.Tensor:
        return self._gather_env_reference(self._env_reference_body_quat)

    @property
    def body_lin_vel_w(self) -> torch.Tensor:
        return self._gather_env_reference(self._env_reference_body_lin_vel)

    @property
    def body_ang_vel_w(self) -> torch.Tensor:
        return self._gather_env_reference(self._env_reference_body_ang_vel)

    @property
    def ref_pos_w(self) -> torch.Tensor:
        return self.body_pos_w[:, self._trajectory_ref_tracked_index]

    @property
    def ref_quat_w(self) -> torch.Tensor:
        return self.body_quat_w[:, self._trajectory_ref_tracked_index]

    @property
    def ref_lin_vel_w(self) -> torch.Tensor:
        return self.body_lin_vel_w[:, self._trajectory_ref_tracked_index]

    @property
    def ref_ang_vel_w(self) -> torch.Tensor:
        return self.body_ang_vel_w[:, self._trajectory_ref_tracked_index]

    @property
    def root_pos_w(self) -> torch.Tensor:
        return self.body_pos_w[:, self._trajectory_root_tracked_index]

    @property
    def root_quat_w(self) -> torch.Tensor:
        return self.body_quat_w[:, self._trajectory_root_tracked_index]

    @property
    def root_lin_vel_w(self) -> torch.Tensor:
        return self.body_lin_vel_w[:, self._trajectory_root_tracked_index]

    @property
    def root_ang_vel_w(self) -> torch.Tensor:
        return self.body_ang_vel_w[:, self._trajectory_root_tracked_index]

    @property
    def contact(self) -> torch.Tensor:
        return self._gather_env_reference(self._env_reference_contact)

    @property
    def object_pos_w(self) -> torch.Tensor:
        return self._gather_env_reference(
            self._env_reference_object_pos
        ) + self._env.simulator.scene.env_origins

    @property
    def object_quat_w(self) -> torch.Tensor:
        return self._gather_env_reference(self._env_reference_object_quat)

    @property
    def object_lin_vel_w(self) -> torch.Tensor:
        return self._gather_env_reference(self._env_reference_object_lin_vel)

    def _update_trajectory_visualization(self) -> None:
        if getattr(self, "_traj_visualizer", None) is None:
            return
        tracked_indices = torch.cat(
            (
                self._trajectory_wrist_tracked_indices,
                self._trajectory_ankle_tracked_indices,
            )
        )
        traj_pos_w = self._env_reference_body_pos[:, :, tracked_indices]
        traj_pos_w = traj_pos_w + self._env.simulator.scene.env_origins[:, None, None, :]
        traj_pos_w = traj_pos_w[self.env_reference_frame_mask]
        marker_indices = torch.tensor(
            [0, 0, 1, 1],
            dtype=torch.long,
            device=self.device,
        ).repeat(traj_pos_w.shape[0])
        self._traj_visualizer.visualize(
            traj_pos_w.reshape(-1, 3),
            marker_indices=marker_indices,
        )

    @staticmethod
    def _quaternion_targets_close(
        actual: torch.Tensor,
        expected: torch.Tensor,
        *,
        atol: float = 1.0e-5,
        rtol: float = 1.0e-5,
    ) -> bool:
        """Compare xyzw rotations with the same q/-q invariant as metrics."""
        angular_error = quat_error_magnitude_xyzw(actual, expected)
        return bool(torch.all(angular_error <= (atol + rtol)))

    def assert_reference_integrity(self) -> None:
        """Audit the complete env-to-reference path before training/evaluation."""
        env_ids = torch.arange(self.num_envs, dtype=torch.long, device=self.device)
        if not torch.equal(self.motion_ids, self.fixed_motion_ids):
            mismatched = env_ids[self.motion_ids != self.fixed_motion_ids]
            raise RuntimeError(
                "Multi-sequence motion ownership changed for envs "
                f"{mismatched[:16].tolist()}"
            )

        motion_start = self.motion.motion_start_idx[self.fixed_motion_ids]
        motion_end = self.motion.motion_end_idx[self.fixed_motion_ids]
        in_range = (self.time_steps >= motion_start) & (self.time_steps < motion_end)
        if not torch.all(in_range):
            invalid = env_ids[~in_range]
            raise RuntimeError(
                "Multi-sequence source frame escaped its assigned motion for envs "
                f"{invalid[:16].tolist()}"
            )

        if not torch.equal(self.trajectory_end_steps, motion_end):
            mismatched = env_ids[self.trajectory_end_steps != motion_end]
            raise RuntimeError(
                "Multi-sequence trajectory end does not match its source motion for envs "
                f"{mismatched[:16].tolist()}"
            )

        offsets = self.time_steps - motion_start
        if self._has_validated_trajectory_reference:
            self._assert_validated_candidate_complete(env_ids)
            expected_joint_pos = self.trajectory_joint_pos[env_ids, offsets]
            expected_body_pos = (
                self.trajectory_body_pos[env_ids, offsets]
                + self._env.simulator.scene.env_origins[:, None, :]
            )
            expected_body_quat = self.trajectory_body_quat[env_ids, offsets]
            expected_contact = self.trajectory_contact[env_ids, offsets]
        else:
            expected_joint_pos = self.motion.joint_pos[self.time_steps]
            expected_body_pos = self._transform_body_positions(
                self.motion.body_pos_w[self.time_steps][:, self.tracked_body_indexes]
            ) + self._env.simulator.scene.env_origins[:, None, :]
            expected_body_quat = self._transform_body_quaternions(
                self.motion.body_quat_w[self.time_steps][:, self.tracked_body_indexes]
            )
            expected_contact = self.motion.contact[self.time_steps]

        if not torch.allclose(self.joint_pos, expected_joint_pos):
            joint_error = torch.abs(self.joint_pos - expected_joint_pos)
            per_env_error = joint_error.amax(dim=1)
            mismatched = env_ids[per_env_error > 1.0e-5]
            raise RuntimeError(
                "Policy joint command is not gathered from the env-owned reference: "
                f"max_error={float(joint_error.max()):.6f} "
                f"envs={mismatched[:16].tolist()} "
                f"local_offsets={offsets[mismatched[:16]].tolist()}"
            )
        if not torch.allclose(self.body_pos_w, expected_body_pos):
            raise RuntimeError("Tracking/reward body target is not gathered from the env-owned reference")
        if not self._quaternion_targets_close(self.body_quat_w, expected_body_quat):
            raise RuntimeError("Tracking/reward orientation target is not env-owned")
        if not torch.equal(self.contact, expected_contact):
            raise RuntimeError("Contact reward target is not gathered from the env-owned reference")

        if self.motion.has_object:
            expected_object_pos = self._transform_trajectory_positions(
                self.motion.object_pos_w[self.time_steps]
            ) + self._env.simulator.scene.env_origins
            expected_object_quat = self._transform_trajectory_quaternions(
                self.motion.object_quat_w[self.time_steps]
            )
            if not torch.allclose(self.object_pos_w, expected_object_pos):
                raise RuntimeError("Object reward target is not gathered from the env-owned reference")
            if not self._quaternion_targets_close(self.object_quat_w, expected_object_quat):
                raise RuntimeError("Object orientation reward target is not env-owned")

        command = self.command
        num_dofs = self.joint_pos.shape[1]
        if not torch.allclose(command[:, :num_dofs], expected_joint_pos):
            raise RuntimeError("Actor motion command is not aligned with the env-owned reference")

        logger.info(
            "Independent reference integrity audit passed: validated={} envs={}",
            self._has_validated_trajectory_reference,
            self.num_envs,
        )


def _use_multi_motion_command(tyro_config: Any) -> Any:
    """Point every motion-command lifecycle stage at ``MultiMotionCommand``."""
    command_cfg = tyro_config.command
    if command_cfg is None:
        raise ValueError("WholeBodyTrackingManagerMulti requires a command configuration")

    updated_terms: dict[str, dict[str, Any]] = {}
    for stage in ("setup_terms", "reset_terms", "step_terms"):
        terms = getattr(command_cfg, stage)
        if "motion_command" not in terms:
            raise ValueError(f"Command configuration is missing {stage}.motion_command")
        updated_terms[stage] = {
            name: (
                dataclasses.replace(term_cfg, func=_MULTI_MOTION_COMMAND)
                if name == "motion_command"
                else term_cfg
            )
            for name, term_cfg in terms.items()
        }

    command_cfg = dataclasses.replace(command_cfg, **updated_terms)
    return dataclasses.replace(tyro_config, command=command_cfg)


class WholeBodyTrackingManagerMulti(WholeBodyTrackingManager):
    """Whole-body tracking manager for one policy trained on multiple motions."""

    def __init__(self, tyro_config: Any, *, device: str):
        super().__init__(_use_multi_motion_command(tyro_config), device=device)

    def reset_all(self):
        observations = super().reset_all()
        motion_command = self.command_manager.get_state("motion_command")
        if not isinstance(motion_command, MultiMotionCommand):
            raise TypeError(
                "WholeBodyTrackingManagerMulti did not receive MultiMotionCommand"
            )
        motion_command.assert_reference_integrity()
        return observations


__all__ = [
    "MultiMotionCommand",
    "WholeBodyTrackingManagerMulti",
    "balanced_motion_assignment",
    "original_reference_counts",
]
