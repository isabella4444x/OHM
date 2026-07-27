"""Build deployable OHM DP3 inputs during online DAgger rollouts."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np
import torch

from ohm.collect.play_collect_data_with_pc import (
    _build_observation_pointcloud,
    _motion_command,
)
from ohm.collect.process import _as_object_pose, _build_motion_condition, _build_proprio
from ohm.distill.dp3.pointcloud_utils import (
    TemplateLibrary,
    build_condition_pointcloud,
    build_robot_pointcloud,
    transform_poses_to_camera,
)


@dataclass(frozen=True)
class PointCloudContract:
    object_pointcloud_paths: tuple[str, ...]
    robot_pointcloud_path: str
    robot_pointcloud_mode: str = "hands"
    obs_object_points: int = 1024
    obs_robot_points: int = 1024
    obs_terrain_points: int = 0
    cond_object_points: int = 1024
    cond_terrain_points: int = 0
    object_condition_timestep_offset: int = 1

    def validate(self) -> None:
        for name in (
            "obs_object_points",
            "obs_robot_points",
            "obs_terrain_points",
            "cond_object_points",
            "cond_terrain_points",
            "object_condition_timestep_offset",
        ):
            if int(getattr(self, name)) < 0:
                raise ValueError(f"{name} must be non-negative")
        if not self.robot_pointcloud_path:
            raise ValueError("robot_pointcloud_path is required")


def _numpy(value: torch.Tensor) -> np.ndarray:
    return value.detach().cpu().numpy().copy()


def _env_origins(env: Any) -> torch.Tensor | None:
    scene = getattr(getattr(env, "simulator", None), "scene", None)
    origins = getattr(scene, "env_origins", None)
    return origins if isinstance(origins, torch.Tensor) else None


def _local_position(value: torch.Tensor, origins: torch.Tensor | None) -> torch.Tensor:
    if origins is None:
        return value
    origin = origins
    while origin.ndim < value.ndim:
        origin = origin.unsqueeze(1)
    return value - origin


def _camera_pose_env_local(env: Any, camera_pose: torch.Tensor) -> torch.Tensor:
    origins = _env_origins(env)
    if origins is None:
        return camera_pose
    result = camera_pose.clone()
    result[:, :3] -= origins
    return result


def _metadata(env: Any, motion: Any) -> dict[str, object]:
    simulator = env.simulator
    return {
        "body_names": list(
            getattr(simulator, "body_names", getattr(simulator, "_body_list", []))
        ),
        "tracked_body_names": list(motion.motion_cfg.body_names_to_track),
    }


def refresh_observations_after_manual_reset(env: Any, env_ids: torch.Tensor) -> dict[str, torch.Tensor]:
    """Reset selected envs without the bootstrap action used by ``reset_all``."""
    if env_ids.numel() > 0:
        env.reset_envs_idx(env_ids)
    refresh_env_ids = env._ensure_long_tensor(env._get_envs_to_refresh())
    if refresh_env_ids.numel() > 0:
        env._refresh_envs_after_reset(refresh_env_ids)
    env._compute_observations()
    env._post_compute_observations_callback()
    env._clip_observations()
    return env.obs_buf_dict


class PolicyStateBuilder:
    """State adapter shared by DAgger collection and the deployed DP3 contract."""

    def __init__(self, env: Any, student_cfg: Any, contract: PointCloudContract) -> None:
        contract.validate()
        self.env = env
        self.cfg = student_cfg
        self.contract = contract
        self.templates = TemplateLibrary()
        self.with_base = bool(getattr(student_cfg, "with_base", False))
        self.relative_pose_to_base = bool(
            getattr(student_cfg, "relative_pose_to_base", False)
        )
        if self.relative_pose_to_base and not self.with_base:
            raise ValueError("Student relative_pose_to_base=True requires with_base=True")
        expected_proprio_dim = 64 if self.with_base else 57
        actual_proprio_dim = int(student_cfg.policy.shape_meta.obs.proprio.shape[0])
        expected_motion_dim = 62 if self.with_base else 58
        actual_motion_dim = int(
            student_cfg.policy.shape_meta.cond.motion_condition.shape[0]
        )
        if actual_proprio_dim != expected_proprio_dim:
            raise ValueError(
                "Student proprio shape does not match base-pose contract: "
                f"configured={actual_proprio_dim}, expected={expected_proprio_dim}"
            )
        if actual_motion_dim != expected_motion_dim:
            raise ValueError(
                "Student motion_condition shape does not match base-pose contract: "
                f"configured={actual_motion_dim}, expected={expected_motion_dim}"
            )

        obs_pc_total = int(student_cfg.policy.shape_meta.obs.observation_pointcloud.shape[0])
        expected_obs_total = (
            contract.obs_object_points + contract.obs_robot_points + contract.obs_terrain_points
        )
        if obs_pc_total != expected_obs_total:
            raise ValueError(
                "Student observation point count does not match DAgger contract: "
                f"shape_meta={obs_pc_total}, configured={expected_obs_total}"
            )
        cond_pc_total = int(student_cfg.policy.shape_meta.cond.condition_pointcloud.shape[0])
        expected_cond_total = contract.cond_object_points + contract.cond_terrain_points
        if cond_pc_total != expected_cond_total:
            raise ValueError(
                "Student condition point count does not match DAgger contract: "
                f"shape_meta={cond_pc_total}, configured={expected_cond_total}"
            )
        if "synthetic_robot_pointcloud" not in student_cfg.policy.shape_meta.obs:
            raise NotImplementedError(
                "The initial OHM DAgger collector requires synthetic_robot_pointcloud. "
                "Support for a disabled source can be added after the first simulator smoke test."
            )

    @property
    def motion(self) -> Any:
        motion = _motion_command(self.env)
        if motion is None:
            raise RuntimeError("OHM DAgger requires the WBT motion_command state")
        return motion

    def motion_bounds(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        motion = self.motion
        starts = motion.motion.motion_start_idx[motion.motion_ids]
        ends = motion.motion.motion_end_idx[motion.motion_ids]
        return motion.time_steps.clone(), starts.clone(), ends.clone()

    def build(
        self,
        *,
        episode_start_steps: torch.Tensor | None = None,
        build_conditions: bool = True,
    ) -> tuple[
        dict[str, torch.Tensor],
        dict[str, torch.Tensor],
        dict[str, torch.Tensor] | None,
    ]:
        env = self.env
        device = env.device
        simulator = env.simulator
        motion = self.motion

        camera_obs = env.get_camera_observations()
        if not isinstance(camera_obs, dict):
            raise RuntimeError("DAgger environment did not provide camera observations")
        camera_pose = _camera_pose_env_local(env, camera_obs["camera_pose"])
        obs_pc = _build_observation_pointcloud(
            depth=camera_obs.get("depth"),
            intrinsics=camera_obs.get("intrinsics"),
            depth_valid=camera_obs.get("depth_valid", camera_obs.get("mask")),
            segmentation_labels=camera_obs.get("segmentation_labels"),
            num_points_to_sample=(
                self.contract.obs_object_points
                + self.contract.obs_robot_points
                + self.contract.obs_terrain_points
            ),
        )
        if obs_pc is None:
            raise RuntimeError("Failed to build observation_pointcloud from the ego camera")

        origins = _env_origins(env)
        channels = {
            "robot_body_pos_w": _numpy(_local_position(simulator._rigid_body_pos, origins)),
            "robot_body_quat_w": _numpy(simulator._rigid_body_rot),
            "robot_joint_pos": _numpy(simulator.dof_pos),
            "reference_body_pos_w": _numpy(_local_position(motion.body_pos_w, origins)),
            "reference_body_quat_w": _numpy(motion.body_quat_w),
        }
        camera_pose_np = _numpy(camera_pose)
        metadata = _metadata(env, motion)
        proprio, _ = _build_proprio(
            channels,
            metadata,
            camera_pose_np,
            with_base=self.with_base,
            relative_pose_to_base=self.relative_pose_to_base,
        )

        robot_pos_cam, robot_quat_cam = transform_poses_to_camera(
            channels["robot_body_pos_w"], channels["robot_body_quat_w"], camera_pose_np
        )
        robot_pc_count = int(
            self.cfg.policy.shape_meta.obs.synthetic_robot_pointcloud.shape[0]
        )
        robot_pc = build_robot_pointcloud(
            _as_object_pose(robot_pos_cam, robot_quat_cam),
            metadata["body_names"],
            self.contract.robot_pointcloud_path,
            self.templates,
            sample_count=robot_pc_count,
            mode=self.contract.robot_pointcloud_mode,
        )
        policy_obs = {
            "proprio": torch.as_tensor(proprio, device=device, dtype=torch.float32),
            "observation_pointcloud": obs_pc.to(device=device, dtype=torch.float32),
            "synthetic_robot_pointcloud": torch.as_tensor(
                robot_pc, device=device, dtype=torch.float32
            ),
        }
        if not build_conditions:
            return policy_obs, {}, None

        def condition_for_steps(step_values: torch.Tensor) -> tuple[np.ndarray, np.ndarray]:
            saved_steps = motion.time_steps.clone()
            try:
                motion.time_steps[:] = step_values
                step_channels = {
                    "reference_body_pos_w": _numpy(
                        _local_position(motion.body_pos_w, origins)
                    ),
                    "reference_body_quat_w": _numpy(motion.body_quat_w),
                }
                motion_condition, _ = _build_motion_condition(
                    step_channels,
                    metadata,
                    camera_pose_np,
                    with_base=self.with_base,
                    relative_pose_to_base=self.relative_pose_to_base,
                )

                object_steps = torch.minimum(
                    step_values + self.contract.object_condition_timestep_offset,
                    motion.motion.motion_end_idx[motion.motion_ids] - 1,
                )
                motion.time_steps[:] = object_steps
                ref_object_pos = getattr(motion, "object_pos_w", None)
                ref_object_quat = getattr(motion, "object_quat_w", None)
                if (
                    ref_object_pos is None
                    or ref_object_quat is None
                    or not self.contract.object_pointcloud_paths
                ):
                    object_pc = np.zeros(
                        (env.num_envs, self.contract.cond_object_points, 3),
                        dtype=np.float32,
                    )
                else:
                    object_pos = _numpy(_local_position(ref_object_pos, origins))
                    object_quat = _numpy(ref_object_quat)
                    if object_pos.ndim == 2:
                        object_pos = object_pos[:, None, :]
                    if object_quat.ndim == 2:
                        object_quat = object_quat[:, None, :]
                    object_pos_cam, object_quat_cam = transform_poses_to_camera(
                        object_pos, object_quat, camera_pose_np
                    )
                    object_pc = build_condition_pointcloud(
                        _as_object_pose(object_pos_cam, object_quat_cam),
                        list(self.contract.object_pointcloud_paths),
                        self.templates,
                        sample_count=self.contract.cond_object_points,
                    )
                terrain_pc = np.zeros(
                    (env.num_envs, self.contract.cond_terrain_points, 3),
                    dtype=np.float32,
                )
                return motion_condition, np.concatenate([object_pc, terrain_pc], axis=1)
            finally:
                motion.time_steps[:] = saved_steps

        current_steps = motion.time_steps.clone()
        motion_starts = motion.motion.motion_start_idx[motion.motion_ids]
        if episode_start_steps is not None:
            motion_starts = torch.maximum(
                motion_starts,
                episode_start_steps.to(device=device, dtype=current_steps.dtype),
            )
        motion_ends = motion.motion.motion_end_idx[motion.motion_ids] - 1
        condition_starts = current_steps - int(self.cfg.n_obs_steps) + 1

        def build_window(offsets: Sequence[int]) -> dict[str, torch.Tensor]:
            motion_values: list[np.ndarray] = []
            point_values: list[np.ndarray] = []
            for offset in offsets:
                steps = torch.maximum(condition_starts + int(offset), motion_starts)
                steps = torch.minimum(steps, motion_ends)
                motion_value, point_value = condition_for_steps(steps)
                motion_values.append(motion_value)
                point_values.append(point_value)
            return {
                "motion_condition": torch.as_tensor(
                    np.stack(motion_values, axis=1), device=device, dtype=torch.float32
                ),
                "condition_pointcloud": torch.as_tensor(
                    np.stack(point_values, axis=1), device=device, dtype=torch.float32
                ),
            }

        policy_cond = build_window(range(int(self.cfg.horizon)))
        future_offsets = tuple(
            int(value) for value in (getattr(self.cfg, "future_cond_offsets", []) or [])
        )
        future_cond = build_window(future_offsets) if future_offsets else None
        return policy_obs, policy_cond, future_cond
