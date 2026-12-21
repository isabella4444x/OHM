"""Build deployable OHM DP3 inputs during online DAgger rollouts."""

from __future__ import annotations
from ohm.collect.object_scale import simulator_object_scales

from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np
import torch

from ohm.collect.play_collect_data_with_pc import (
    _build_observation_pointcloud,
    _motion_command,
)
from ohm.collect.process import (
    _as_object_pose,
    _build_motion_condition,
    _build_proprio,
    _find_body_index,
)
from ohm.distill.dp3.pointcloud_utils import (
    TemplateLibrary,
    build_condition_pointcloud,
    build_robot_pointcloud,
    matrix_to_quat_xyzw,
    quat_xyzw_to_matrix,
    transform_camera_points_to_base,
    transform_poses_to_base,
    transform_poses_to_camera,
)
from ohm.distill.dp3.depth_utils import (
    DEFAULT_DEPTH_NORMALIZATION_MAX_M,
    preprocess_depth_tensor,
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


def _actual_object_pose_env_local(env: Any, origins: torch.Tensor | None) -> tuple[np.ndarray, np.ndarray]:
    """Read the simulated object pose for the current rollout state.

    This is deliberately separate from motion.object_pos_w. The latter is
    the ideal/reference object trajectory and is appropriate for evaluation,
    but it must not leak into an online DAgGER training transition. IsaacSim's
    actor-state API returns world positions with environment origins applied;
    remove that origin exactly once so the result shares the env-local frame
    used by robot_body_pos_w and the offline processor.
    """
    simulator = env.simulator
    env_ids = torch.arange(env.num_envs, device=env.device, dtype=torch.long)
    try:
        states = simulator.get_actor_states(["object"], env_ids)
    except Exception as error:  # pragma: no cover - simulator-specific failure
        raise RuntimeError(
            "DAgGER actual-object condition requires an actor named 'object' "
            "in the simulator"
        ) from error
    if not isinstance(states, torch.Tensor) or states.ndim != 2 or states.shape[0] != env.num_envs:
        raise RuntimeError(
            "Simulator object actor state must have shape [num_envs, >=7], "
            f"got {getattr(states, 'shape', None)}"
        )
    if states.shape[1] < 7:
        raise RuntimeError(
            f"Simulator object actor state has only {states.shape[1]} values; expected >=7"
        )
    object_pos = _local_position(states[:, :3], origins)
    object_quat = states[:, 3:7]
    return _numpy(object_pos), _numpy(object_quat)


def _camera_pose_env_local(env: Any, camera_pose: torch.Tensor) -> torch.Tensor:
    """Return the camera pose in the collected env-local frame.

    ``IsaacSimPointcloud.get_ego_camera_pose`` already subtracts
    ``scene.env_origins``.  Subtracting the origins here again makes every
    non-zero-grid environment use an invalid camera pose and was the source of
    a silent multi-env DAgGER data mismatch.
    """
    del env
    return camera_pose


def _build_online_depth_image(
    camera_obs: dict[str, Any],
    *,
    source: str,
    normalization_max_m: float,
    output_size: Sequence[int],
    crop: Sequence[int],
) -> torch.Tensor:
    """Build the exact compact depth tensor used during offline processing."""
    source = str(source).strip().lower()
    if source not in {"raw", "noised"}:
        raise ValueError("Depth source must be 'raw' or 'noised'")
    depth_key = "depth_noised" if source == "noised" else "depth"
    selected_depth = camera_obs.get(depth_key)
    if not isinstance(selected_depth, torch.Tensor):
        raise RuntimeError(
            f"Student use_depth=True requires camera observation {depth_key!r}"
        )
    return preprocess_depth_tensor(
        selected_depth,
        valid_mask=(
            camera_obs.get("depth_valid", camera_obs.get("mask"))
            if source == "noised"
            else None
        ),
        normalization_max_m=float(normalization_max_m),
        output_size=output_size,
        crop=crop,
    )


def _reference_camera_pose_from_rigid_mount(
    current_parent_pos: np.ndarray,
    current_parent_quat: np.ndarray,
    current_camera_pose: np.ndarray,
    reference_parent_pos: np.ndarray,
    reference_parent_quat: np.ndarray,
) -> np.ndarray:
    """Move the live rigid camera mount onto a reference body pose.

    All positions are env-local and all quaternions are XYZW.  This preserves
    the configured link-to-camera extrinsic while building past/future
    reference conditions for a moving ego camera.
    """
    current_parent_pos = np.asarray(current_parent_pos, dtype=np.float32)
    current_parent_quat = np.asarray(current_parent_quat, dtype=np.float32)
    current_camera_pose = np.asarray(current_camera_pose, dtype=np.float32)
    reference_parent_pos = np.asarray(reference_parent_pos, dtype=np.float32)
    reference_parent_quat = np.asarray(reference_parent_quat, dtype=np.float32)
    batch_size = current_camera_pose.shape[0]
    expected_shapes = {
        "current_parent_pos": (batch_size, 3),
        "current_parent_quat": (batch_size, 4),
        "current_camera_pose": (batch_size, 7),
        "reference_parent_pos": (batch_size, 3),
        "reference_parent_quat": (batch_size, 4),
    }
    actual_shapes = {
        "current_parent_pos": current_parent_pos.shape,
        "current_parent_quat": current_parent_quat.shape,
        "current_camera_pose": current_camera_pose.shape,
        "reference_parent_pos": reference_parent_pos.shape,
        "reference_parent_quat": reference_parent_quat.shape,
    }
    for name, expected in expected_shapes.items():
        if actual_shapes[name] != expected:
            raise ValueError(f"{name} must have shape {expected}, got {actual_shapes[name]}")

    current_parent_rot = quat_xyzw_to_matrix(current_parent_quat)
    current_camera_rot = quat_xyzw_to_matrix(current_camera_pose[:, 3:7])
    parent_rot_inv = np.swapaxes(current_parent_rot, -1, -2)
    parent_to_camera_pos = np.einsum(
        "bij,bj->bi", parent_rot_inv, current_camera_pose[:, :3] - current_parent_pos
    )
    parent_to_camera_rot = parent_rot_inv @ current_camera_rot

    reference_parent_rot = quat_xyzw_to_matrix(reference_parent_quat)
    reference_camera_pos = reference_parent_pos + np.einsum(
        "bij,bj->bi", reference_parent_rot, parent_to_camera_pos
    )
    reference_camera_rot = reference_parent_rot @ parent_to_camera_rot
    reference_camera_quat = matrix_to_quat_xyzw(reference_camera_rot)
    return np.concatenate([reference_camera_pos, reference_camera_quat], axis=-1).astype(np.float32)


def align_online_actual_object_condition(
    episode: dict[str, np.ndarray],
    *,
    timestep_offset: int,
) -> dict[str, np.ndarray]:
    """Pair post-state actual-object conditions with transition rows.

    The online collector records the model-ready state at t before stepping
    IsaacSim. Each recorded actual condition is expressed in the torso (or
    camera) frame belonging to that same state. Shifting that field therefore
    gives transition t the Vid2Dex hindsight contract: object(t+offset)
    expressed in frame(t+offset). The final offset rows have no valid
    post-state condition and are dropped, matching Vid2Dex terminated-tail
    handling.
    """
    offset = int(timestep_offset)
    if offset < 0:
        raise ValueError("timestep_offset must be non-negative")
    if offset == 0:
        return {key: np.asarray(value) for key, value in episode.items()}
    lengths = {int(np.asarray(value).shape[0]) for value in episode.values()}
    if len(lengths) != 1:
        raise ValueError(f"Online episode fields have inconsistent lengths: {sorted(lengths)}")
    length = lengths.pop()
    if length <= offset:
        return {key: np.asarray(value)[:0] for key, value in episode.items()}
    aligned: dict[str, np.ndarray] = {}
    for key, value in episode.items():
        array = np.asarray(value)
        # condition_pointcloud was built from the actual simulator object at
        # each collected state; shift it forward. All other fields, including
        # the executed action label, stay at t and drop their invalid tail.
        aligned[key] = array[offset:] if key == "condition_pointcloud" else array[:-offset]
    return aligned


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
        from ohm.distill.dp3.base_frame import validate_student_base_frame
        validate_student_base_frame(student_cfg)
        contract.validate()
        self.env = env
        self.object_scales = simulator_object_scales(env)
        self.cfg = student_cfg
        self.contract = contract
        self.templates = TemplateLibrary()
        self.with_base = bool(getattr(student_cfg, "with_base", False))
        self.relative_pose_to_base = bool(
            getattr(student_cfg, "relative_pose_to_base", False)
        )
        task_cfg = getattr(student_cfg, "task", None)
        self.use_joints_condition = bool(getattr(task_cfg, "use_joints_condition", False))
        configured_pc_frame = getattr(
            student_cfg, "pc_frame", getattr(task_cfg, "pc_frame", None)
        )
        if configured_pc_frame is None:
            raise ValueError(
                "Student checkpoint/config predates the explicit shared PC_FRAME "
                "contract. Reprocess and retrain before DAgGER/evaluation."
            )
        self.pc_frame = str(configured_pc_frame).strip().lower()
        if self.pc_frame not in {"cam", "base"}:
            raise ValueError("Student pc_frame must be 'cam' or 'base'")
        policy_cfg = getattr(student_cfg, "policy", None)
        self.use_depth = bool(getattr(policy_cfg, "use_depth", False))
        self.depth_source = str(
            getattr(task_cfg, "depth_source", getattr(student_cfg, "depth_source", "noised"))
        ).strip().lower()
        if self.depth_source not in {"raw", "noised"}:
            raise ValueError("Student depth_source must be 'raw' or 'noised'")
        self.depth_output_size = tuple(
            int(value)
            for value in getattr(
                task_cfg, "depth_output_size", getattr(student_cfg, "depth_output_size", (18, 32))
            )
        )
        self.depth_crop = tuple(
            int(value)
            for value in getattr(
                task_cfg, "depth_crop", getattr(student_cfg, "depth_crop", (2, 2, 2, 2))
            )
        )
        self.depth_normalization_max_m = float(
            getattr(
                task_cfg,
                "depth_normalization_max_m",
                getattr(
                    student_cfg,
                    "depth_normalization_max_m",
                    DEFAULT_DEPTH_NORMALIZATION_MAX_M,
                ),
            )
        )
        if self.depth_normalization_max_m <= 0:
            raise ValueError("Student depth_normalization_max_m must be positive")
        self.depth_coordinate_frame = str(
            getattr(
                task_cfg,
                "depth_coordinate_frame",
                getattr(
                    student_cfg,
                    "depth_coordinate_frame",
                    "ego_camera_projective_x_forward",
                ),
            )
        )
        if self.depth_coordinate_frame != "ego_camera_projective_x_forward":
            raise ValueError(
                "Student depth must use ego_camera_projective_x_forward"
            )
        self.include_vel = bool(
            getattr(student_cfg, "include_vel", getattr(task_cfg, "include_vel", False))
        )
        self.include_prev = bool(
            getattr(student_cfg, "include_prev", getattr(task_cfg, "include_prev", False))
        )
        if self.relative_pose_to_base and not self.with_base:
            raise ValueError("Student relative_pose_to_base=True requires with_base=True")
        configured_object_offset = getattr(
            student_cfg, "actual_condition_timestep_offset", None
        )
        configured_frame_offset = getattr(
            student_cfg, "object_condition_frame_timestep_offset", None
        )
        if configured_object_offset is None or configured_frame_offset is None:
            raise ValueError(
                "Student checkpoint/config predates the explicit object(t+1) @ "
                "frame(t+1) contract. Reprocess and retrain before DAgGER."
            )
        if int(configured_object_offset) != int(contract.object_condition_timestep_offset):
            raise ValueError(
                "Student/DAgGER object-condition timestep mismatch: "
                f"student={configured_object_offset}, "
                f"collector={contract.object_condition_timestep_offset}"
            )
        if int(configured_frame_offset) != int(contract.object_condition_timestep_offset):
            raise ValueError(
                "Student/DAgGER object-condition frame mismatch: "
                f"student frame(t+{configured_frame_offset}), collector "
                f"frame(t+{contract.object_condition_timestep_offset})"
            )
        expected_proprio_dim = (64 if self.with_base else 57) + (
            35 if self.include_vel else 0
        ) + (29 if self.include_prev else 0)
        actual_proprio_dim = int(student_cfg.policy.shape_meta.obs.proprio.shape[0])
        expected_motion_dim = 62 if self.with_base else 58
        if self.use_joints_condition:
            from ohm.distill.dp3.joints_condition import validate_joints_options
            validate_joints_options(self.with_base, self.include_vel, self.include_prev)
            expected_proprio_dim, expected_motion_dim = 100, 65
            if bool(getattr(student_cfg.policy, 'joints_relative_base', False)):
                expected_proprio_dim = 93
                expected_motion_dim = 38 if getattr(student_cfg.policy, 'joints_condition_mode', 'q_qvel') == 'q_only' else 67
            expected_motion_dim += 28 if getattr(student_cfg.policy, 'with_key_pose', False) else 0
        actual_motion_dim = int(
            student_cfg.policy.shape_meta.cond.motion_condition.shape[0]
        )
        if actual_proprio_dim != expected_proprio_dim:
            raise ValueError(
                "Student proprio shape does not match base-pose contract: "
                f"configured={actual_proprio_dim}, expected={expected_proprio_dim} "
                f"(include_vel={self.include_vel}, include_prev={self.include_prev})"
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
        use_actual_condition: bool = False,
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
        previous_action = getattr(getattr(env, "action_manager", None), "action", None)
        if not isinstance(previous_action, torch.Tensor):
            previous_action = torch.zeros(
                env.num_envs, int(simulator.dof_pos.shape[-1]), device=device
            )
        channels = {
            "robot_body_pos_w": _numpy(_local_position(simulator._rigid_body_pos, origins)),
            "robot_body_quat_w": _numpy(simulator._rigid_body_rot),
            "robot_joint_pos": _numpy(simulator.dof_pos),
            "robot_joint_vel": _numpy(simulator.dof_vel),
            "robot_root_state": _numpy(
                getattr(
                    simulator.robot_root_states,
                    "tensor_xyzw",
                    simulator.robot_root_states,
                )
            ),
            "previous_action": _numpy(previous_action),
            "reference_body_pos_w": _numpy(_local_position(motion.body_pos_w, origins)),
            "reference_body_quat_w": _numpy(motion.body_quat_w),
        }
        if self.include_vel:
            from ohm.distill.dp3.base_frame import simulator_torso_ang_vel_w
            channels["robot_torso_ang_vel_w"] = _numpy(simulator_torso_ang_vel_w(simulator))
        camera_pose_np = _numpy(camera_pose)
        import os
        if os.environ.get("OHM_AUDIT_PC") == "1":
            from pathlib import Path
            import sys
            idx = getattr(self, "_audit_index", 0)
            if idx in (0,20,60,100,150,200,300):
                dest = Path(sys.argv[sys.argv.index("--output-dir")+1])
                dest.mkdir(exist_ok=True, parents=True)
                np.savez_compressed(dest/f"frame_{idx}.npz",pc=_numpy(obs_pc),pose=camera_pose_np,body=channels["robot_body_pos_w"],ref=channels["reference_body_pos_w"])
            self._audit_index = idx+1
        metadata = _metadata(env, motion)
        body_names = [str(name) for name in metadata["body_names"]]
        actual_base_index = _find_body_index(body_names)
        actual_base_position = channels["robot_body_pos_w"][:, actual_base_index]
        actual_base_quaternion = channels["robot_body_quat_w"][:, actual_base_index]
        if self.pc_frame == "base":
            obs_pc = torch.as_tensor(
                transform_camera_points_to_base(
                    _numpy(obs_pc),
                    camera_pose_np,
                    actual_base_position,
                    actual_base_quaternion,
                ),
                device=device,
                dtype=torch.float32,
            )
        proprio, _ = _build_proprio(
            channels,
            metadata,
            camera_pose_np,
            with_base=self.with_base,
            relative_pose_to_base=self.relative_pose_to_base,
            include_vel=self.include_vel,
            include_prev=self.include_prev,
            use_joints_condition=self.use_joints_condition,
        )

        if self.pc_frame == "base":
            robot_pos_pc, robot_quat_pc = transform_poses_to_base(
                channels["robot_body_pos_w"],
                channels["robot_body_quat_w"],
                actual_base_position,
                actual_base_quaternion,
            )
        else:
            robot_pos_pc, robot_quat_pc = transform_poses_to_camera(
                channels["robot_body_pos_w"],
                channels["robot_body_quat_w"],
                camera_pose_np,
            )
        robot_pc_count = int(
            self.cfg.policy.shape_meta.obs.synthetic_robot_pointcloud.shape[0]
        )
        robot_pc = build_robot_pointcloud(
            _as_object_pose(robot_pos_pc, robot_quat_pc),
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
        if self.use_depth:
            policy_obs["depth_image"] = _build_online_depth_image(
                camera_obs,
                source=self.depth_source,
                normalization_max_m=self.depth_normalization_max_m,
                output_size=self.depth_output_size,
                crop=self.depth_crop,
            ).to(device=device, dtype=torch.float32)
        if not build_conditions:
            return policy_obs, {}, None

        # The offline processor and eval_distill express every reference
        # condition in the camera attached to the corresponding reference
        # robot pose.  Recover that fixed mount transform from the live sensor
        # instead of reusing the current camera pose for the whole window.
        camera_attachment_body_name = getattr(
            simulator, "_ego_pointcloud_body_name", None
        )
        if not isinstance(camera_attachment_body_name, str):
            raise RuntimeError("Ego camera attachment body is unavailable in the simulator")
        tracked_body_names = [str(name) for name in metadata["tracked_body_names"]]
        reference_base_index = _find_body_index(tracked_body_names)
        # ``d435_link`` is a camera-only fixed URDF link and therefore is not
        # part of old motion files' tracked-body ordering.  The live camera
        # pose still contains its exact URDF extrinsic, so infer that rigid
        # mount relative to its tracked parent and transplant it onto the
        # reference torso pose.  Keep the legacy attachment contract strict.
        camera_reference_body_name = camera_attachment_body_name
        if (
            camera_reference_body_name not in body_names
            or camera_reference_body_name not in tracked_body_names
        ):
            if (
                camera_attachment_body_name == "d435_link"
                and "torso_link" in body_names
                and "torso_link" in tracked_body_names
            ):
                camera_reference_body_name = "torso_link"
            else:
                raise RuntimeError(
                    f"Ego camera attachment body {camera_attachment_body_name!r} must be "
                    "present in both simulator and tracked reference body names"
                )
        current_camera_parent_index = body_names.index(camera_reference_body_name)
        reference_camera_parent_index = tracked_body_names.index(
            camera_reference_body_name
        )
        current_camera_parent_pos = channels["robot_body_pos_w"][:, current_camera_parent_index]
        current_camera_parent_quat = channels["robot_body_quat_w"][:, current_camera_parent_index]
        actual_object_pos, actual_object_quat = (None, None)
        if use_actual_condition and self.contract.object_pointcloud_paths:
            actual_object_pos, actual_object_quat = _actual_object_pose_env_local(env, origins)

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
                if self.use_joints_condition:
                    step_channels["reference_joint_pos"] = _numpy(motion.joint_pos)
                    step_channels["reference_joint_vel"] = _numpy(motion.joint_vel)
                reference_base_pos = step_channels["reference_body_pos_w"][:, reference_base_index]
                reference_base_quat = step_channels["reference_body_quat_w"][:, reference_base_index]
                step_camera_pose_np = _reference_camera_pose_from_rigid_mount(
                    current_camera_parent_pos,
                    current_camera_parent_quat,
                    camera_pose_np,
                    step_channels["reference_body_pos_w"][:, reference_camera_parent_index],
                    step_channels["reference_body_quat_w"][:, reference_camera_parent_index],
                )
                motion_condition, _ = _build_motion_condition(
                    step_channels,
                    metadata,
                    step_camera_pose_np,
                    with_base=self.with_base,
                    relative_pose_to_base=self.relative_pose_to_base,
                    use_joints_condition=self.use_joints_condition,
                    with_key_pose=bool(getattr(self.cfg.policy, "with_key_pose", False)),
                )

                if bool(getattr(self.cfg.policy, "mask_vis_cond", False)):
                    return motion_condition, np.zeros(
                        (env.num_envs, self.contract.cond_object_points + self.contract.cond_terrain_points, 3),
                        dtype=np.float32,
                    )
                if use_actual_condition:
                    # Diagnostic-only path. DAgGER policy inference uses the
                    # reference branch below; the collector obtains the
                    # hindsight actual PC separately and shifts it after the
                    # rollout.  Here the actual object and actual torso are
                    # deliberately from the same current simulator state.
                    if actual_object_pos is None or actual_object_quat is None:
                        raise RuntimeError("Actual object condition was requested but no simulator object is available")
                    object_pos = actual_object_pos[:, None, :]
                    object_quat = actual_object_quat[:, None, :]
                    object_base_pos = channels["robot_body_pos_w"][:, actual_base_index]
                    object_base_quat = channels["robot_body_quat_w"][:, actual_base_index]
                    if self.pc_frame == "base":
                        object_pos_condition, object_quat_condition = transform_poses_to_base(
                            object_pos,
                            object_quat,
                            object_base_pos,
                            object_base_quat,
                        )
                    else:
                        object_pos_condition, object_quat_condition = transform_poses_to_camera(
                            object_pos,
                            object_quat,
                            camera_pose_np,
                        )
                    object_pc = build_condition_pointcloud(
                        _as_object_pose(object_pos_condition, object_quat_condition),
                        list(self.contract.object_pointcloud_paths),
                        self.templates,
                        sample_count=self.contract.cond_object_points,
                        object_scales=self.object_scales,
                    )
                else:
                    # Rollout and evaluation use an ideal reference object.
                    # The object and its expressing torso/camera must both
                    # come from t+offset. Motion condition remains at t.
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
                        object_body_pos = _numpy(
                            _local_position(motion.body_pos_w, origins)
                        )
                        object_body_quat = _numpy(motion.body_quat_w)
                        object_base_pos = object_body_pos[:, reference_base_index]
                        object_base_quat = object_body_quat[:, reference_base_index]
                        if object_pos.ndim == 2:
                            object_pos = object_pos[:, None, :]
                        if object_quat.ndim == 2:
                            object_quat = object_quat[:, None, :]
                        if self.pc_frame == "base":
                            object_pos_condition, object_quat_condition = transform_poses_to_base(
                                object_pos,
                                object_quat,
                                object_base_pos,
                                object_base_quat,
                            )
                        else:
                            object_camera_pose_np = _reference_camera_pose_from_rigid_mount(
                                current_camera_parent_pos,
                                current_camera_parent_quat,
                                camera_pose_np,
                                object_body_pos[:, reference_camera_parent_index],
                                object_body_quat[:, reference_camera_parent_index],
                            )
                            object_pos_condition, object_quat_condition = transform_poses_to_camera(
                                object_pos,
                                object_quat,
                                object_camera_pose_np,
                            )
                        object_pc = build_condition_pointcloud(
                            _as_object_pose(object_pos_condition, object_quat_condition),
                            list(self.contract.object_pointcloud_paths),
                            self.templates,
                            sample_count=self.contract.cond_object_points,
                            object_scales=self.object_scales,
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

    def build_actual_motion_condition(self) -> torch.Tensor:
        """Current actual state, saved for hindsight only, never policy look-ahead."""
        from ohm.distill.dp3.joints_condition import build_joint_motion_condition
        env = self.env
        sim = env.simulator
        channels = {
            "robot_body_pos_w": _numpy(_local_position(sim._rigid_body_pos, _env_origins(env))),
            "robot_body_quat_w": _numpy(sim._rigid_body_rot),
            "robot_joint_pos": _numpy(sim.dof_pos),
            "robot_joint_vel": _numpy(sim.dof_vel),
        }
        values, _ = build_joint_motion_condition(channels, _metadata(env, self.motion), actual=True,
            with_key_pose=bool(getattr(self.cfg.policy, "with_key_pose", False)))
        return torch.as_tensor(values, device=env.device, dtype=torch.float32)

    def build_actual_object_condition_pointcloud(self) -> torch.Tensor:
        """Build current actual object PC in the current declared PC frame.

        The collector calls this once per pre-step state, stores it beside the
        transition, and later shifts the PC by ``object_condition_timestep_offset``.
        Consequently row t receives object(t+1) in torso/camera(t+1). The
        terminal tail with no valid post-state condition is dropped, matching
        Vid2Dex. Policy inference itself always uses reference conditions.
        """
        env = self.env
        if bool(getattr(self.cfg.policy, "mask_vis_cond", False)):
            return torch.zeros(
                (env.num_envs, self.contract.cond_object_points + self.contract.cond_terrain_points, 3),
                device=env.device, dtype=torch.float32,
            )
        simulator = env.simulator
        origins = _env_origins(env)
        body_names = [
            str(name)
            for name in getattr(
                simulator, "body_names", getattr(simulator, "_body_list", [])
            )
        ]
        base_index = _find_body_index(body_names)
        body_pos = _numpy(_local_position(simulator._rigid_body_pos, origins))
        body_quat = _numpy(simulator._rigid_body_rot)
        object_pos, object_quat = _actual_object_pose_env_local(env, origins)
        object_pos = object_pos[:, None, :]
        object_quat = object_quat[:, None, :]

        if self.pc_frame == "base":
            object_pos_condition, object_quat_condition = transform_poses_to_base(
                object_pos,
                object_quat,
                body_pos[:, base_index],
                body_quat[:, base_index],
            )
        else:
            camera_obs = env.get_camera_observations()
            if not isinstance(camera_obs, dict) or "camera_pose" not in camera_obs:
                raise RuntimeError("Actual object condition requires ego camera_pose")
            camera_pose = _numpy(
                _camera_pose_env_local(env, camera_obs["camera_pose"])
            )
            object_pos_condition, object_quat_condition = transform_poses_to_camera(
                object_pos,
                object_quat,
                camera_pose,
            )

        object_pc = build_condition_pointcloud(
            _as_object_pose(object_pos_condition, object_quat_condition),
            list(self.contract.object_pointcloud_paths),
            self.templates,
            sample_count=self.contract.cond_object_points,
            object_scales=self.object_scales,
        )
        terrain_pc = np.zeros(
            (env.num_envs, self.contract.cond_terrain_points, 3),
            dtype=np.float32,
        )
        return torch.as_tensor(
            np.concatenate([object_pc, terrain_pc], axis=1),
            device=env.device,
            dtype=torch.float32,
        )
