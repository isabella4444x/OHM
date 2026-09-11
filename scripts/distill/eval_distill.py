#!/usr/bin/env python3
"""Roll out an OHM humanoid DP3 distillation checkpoint with video support."""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
import tarfile
from dataclasses import fields, is_dataclass, replace
from pathlib import Path
from typing import Any

import dill
import hydra
import numpy as np
import torch
import tyro
from loguru import logger
from omegaconf import OmegaConf
from termcolor import cprint

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from ohm.collect.object_scale import simulator_object_scales
from ohm.distill.dagger.state import _build_online_depth_image
from ohm.collect.play_collect_data_with_pc import (
    _build_observation_pointcloud,
    _motion_command,
    _object_mesh_paths,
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
from ohm.rl.config_values.experiment import AnnotatedExperimentConfig
from ohm.rl.config_types.randomization import RandomizationManagerCfg
from ohm.rl.config_types.termination import TerminationManagerCfg
from ohm.rl.config_types.video import CartesianCameraConfig, FixedCameraConfig
from ohm.rl.managers.observation.terms.wbt import gravity_vector
from ohm.rl.managers.reward.terms.wbt import contact_mismatch as compute_contact_mismatch
from ohm.rl.utils.eval_utils import init_eval_logging
from ohm.rl.utils.rotations import quat_error_magnitude, quat_rotate_inverse
from ohm.rl.utils.sim_utils import close_simulation_app, setup_simulation_environment
from ohm.rl.utils.tyro_utils import TYRO_CONIFG


DEFAULT_ROBOT_PC_PATH = Path("assets/robots/g1/main_mesh_collision_halfspherehand.urdf")


OmegaConf.register_new_resolver("eval", eval, replace=True)


def _parse_bool(value: str | bool) -> bool:
    if isinstance(value, bool):
        return value
    normalized = value.strip().lower()
    if normalized in {"1", "true", "yes", "y", "on"}:
        return True
    if normalized in {"0", "false", "no", "n", "off"}:
        return False
    raise argparse.ArgumentTypeError(f"Expected a boolean value, got {value!r}")


def _set_all_seed(seed: int | None) -> None:
    if seed is None:
        return
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)


def _load_dp3_policy(checkpoint: Path, device: str, use_ema: bool = True):
    cprint(f"[INFO] Loading OHM DP3 checkpoint: {checkpoint}", "cyan")
    payload = torch.load(checkpoint.open("rb"), pickle_module=dill, map_location="cpu")
    cfg = payload.get("cfg", payload.get("config"))
    if cfg is None:
        raise KeyError("Checkpoint payload has neither 'cfg' nor 'config'.")
    if isinstance(cfg, dict):
        cfg = OmegaConf.create(cfg)
    OmegaConf.set_struct(cfg, False)

    from ohm.distill.dp3.base_frame import validate_student_base_frame
    validate_student_base_frame(cfg)

    policy = hydra.utils.instantiate(cfg.policy)
    state_dicts = payload.get("state_dicts", {})
    state_key = "ema_model" if use_ema and "ema_model" in state_dicts else "model"
    if state_key not in state_dicts:
        raise KeyError(f"Checkpoint does not contain state_dicts['{state_key}'].")
    policy.load_state_dict(state_dicts[state_key])
    policy.to(device)
    policy.eval()
    cprint(f"[INFO] Loaded {state_key} weights", "green")
    return policy, cfg


def _cfg_to_container(value: Any) -> Any:
    if OmegaConf.is_config(value):
        return OmegaConf.to_container(value, resolve=True)
    return value


def _student_dataset_paths(cfg: Any, run_dir: Path) -> list[Path]:
    paths: list[Path] = []
    for selector in ("task.dataset.shard_pattern", "dataset.shard_pattern"):
        value = OmegaConf.select(cfg, selector)
        if value is None:
            continue
        for item in _cfg_to_container(value):
            paths.append(Path(str(item)))

    hydra_cfg = run_dir / ".hydra" / "config.yaml"
    if hydra_cfg.is_file():
        try:
            hydra = OmegaConf.load(hydra_cfg)
            for item in _cfg_to_container(OmegaConf.select(hydra, "task.dataset.shard_pattern") or []):
                paths.append(Path(str(item)))
        except Exception:
            logger.warning(f"Failed to read Hydra config for student dataset metadata: {hydra_cfg}")

    expanded: list[Path] = []
    seen: set[str] = set()
    for path in paths:
        candidates = [path]
        text = str(path)
        marker = "/data/collect/processed/"
        if marker in text:
            suffix = text.split(marker, 1)[1]
            candidates.append(PROJECT_ROOT / "data" / "collect" / "processed" / suffix)
        for candidate in candidates:
            candidate = candidate.expanduser()
            key = str(candidate)
            if key not in seen:
                expanded.append(candidate)
                seen.add(key)
    return expanded


def _read_student_dataset_metadata(cfg: Any, run_dir: Path) -> tuple[dict[str, Any], Path | None]:
    for tar_path in _student_dataset_paths(cfg, run_dir):
        if not tar_path.is_file():
            continue
        with tarfile.open(tar_path) as archive:
            dataset_meta: dict[str, Any] = {}
            sample_meta: dict[str, Any] = {}
            try:
                handle = archive.extractfile("_dataset_metadata.json")
                if handle is not None:
                    dataset_meta = json.load(handle)
            except KeyError:
                pass
            for member in archive:
                if member.name.endswith("metadata.json") and member.name != "_dataset_metadata.json":
                    handle = archive.extractfile(member)
                    if handle is not None:
                        sample_meta = json.load(handle)
                    break
            return {**dataset_meta, **sample_meta}, tar_path
    return {}, None


def _resolve_delta_action_mode(
    cli_value: bool | None,
    cfg: Any,
    student_metadata: dict[str, Any],
) -> bool:
    """Resolve and cross-check the checkpoint, dataset, and CLI action contract."""
    declared: list[tuple[str, bool]] = []
    checkpoint_value = OmegaConf.select(cfg, "use_delta_action")
    # Checkpoints predating this field were all trained on absolute actions.
    declared.append(("checkpoint", False if checkpoint_value is None else bool(checkpoint_value)))
    if "use_delta_action" in student_metadata:
        declared.append(("processed dataset", bool(student_metadata["use_delta_action"])))
    if cli_value is not None:
        declared.append(("CLI", bool(cli_value)))

    if declared:
        expected = declared[0][1]
        mismatched = [(source, value) for source, value in declared[1:] if value != expected]
        if mismatched:
            values = ", ".join(f"{source}={value}" for source, value in declared)
            raise ValueError(
                "Delta-action contract mismatch. Reprocess/retrain or select the matching "
                f"controller instead of mixing representations: {values}"
            )
        return expected
    return False


def _resolve_base_pose_contract(
    cli_with_base: bool | None,
    cli_relative_pose_to_base: bool | None,
    cfg: Any,
    student_metadata: dict[str, Any],
) -> tuple[bool, bool]:
    def resolve(name: str, cli_value: bool | None) -> bool:
        declared: list[tuple[str, bool]] = []
        checkpoint_value = OmegaConf.select(cfg, name)
        declared.append(
            ("checkpoint", False if checkpoint_value is None else bool(checkpoint_value))
        )
        if name in student_metadata:
            declared.append(("processed dataset", bool(student_metadata[name])))
        if cli_value is not None:
            declared.append(("CLI", bool(cli_value)))
        expected = declared[0][1]
        if any(value != expected for _, value in declared[1:]):
            values = ", ".join(f"{source}={value}" for source, value in declared)
            raise ValueError(
                f"{name} contract mismatch. Reprocess/retrain with one representation: {values}"
            )
        return expected

    with_base = resolve("with_base", cli_with_base)
    relative_pose_to_base = resolve(
        "relative_pose_to_base", cli_relative_pose_to_base
    )
    if relative_pose_to_base and not with_base:
        raise ValueError("relative_pose_to_base=True requires with_base=True")
    return with_base, relative_pose_to_base


def _validate_action_controller(config: Any, use_delta_action: bool) -> None:
    terms = getattr(getattr(config, "action", None), "terms", {})
    funcs = [str(term.func) for term in terms.values()]
    has_delta_controller = any(func.endswith(":JointPositionDeltaActionTerm") for func in funcs)
    if has_delta_controller != use_delta_action:
        expected = (
            "action:g1-29dof-joint-pos-delta"
            if use_delta_action
            else "the default absolute JointPositionActionTerm"
        )
        raise ValueError(
            f"Student use_delta_action={use_delta_action}, but action terms are {funcs}. "
            f"Select {expected}."
        )


def _validate_runtime_delta_contract(env: Any, metadata: dict[str, Any]) -> None:
    action_manager = getattr(env, "action_manager", None)
    term = action_manager.get_term("joint_control") if hasattr(action_manager, "get_term") else None
    actual_scales = getattr(term, "action_scales", None)
    if not isinstance(actual_scales, torch.Tensor):
        raise RuntimeError("Delta controller did not expose per-DOF action_scales")
    expected_scales = torch.as_tensor(
        metadata.get("delta_action_scales"), device=actual_scales.device, dtype=actual_scales.dtype
    )
    if expected_scales.shape != actual_scales.shape or not torch.allclose(
        expected_scales, actual_scales, atol=1e-6, rtol=1e-6
    ):
        raise ValueError(
            "Training/eval delta action scales differ: "
            f"dataset={expected_scales.detach().cpu().tolist()}, "
            f"controller={actual_scales.detach().cpu().tolist()}."
        )

    actual_limits = env.dof_pos_limits
    expected_lower = torch.as_tensor(
        metadata.get("delta_target_lower_limits"),
        device=actual_limits.device,
        dtype=actual_limits.dtype,
    )
    expected_upper = torch.as_tensor(
        metadata.get("delta_target_upper_limits"),
        device=actual_limits.device,
        dtype=actual_limits.dtype,
    )
    if (
        expected_lower.shape != actual_limits[:, 0].shape
        or expected_upper.shape != actual_limits[:, 1].shape
        or not torch.allclose(expected_lower, actual_limits[:, 0], atol=1e-6, rtol=1e-6)
        or not torch.allclose(expected_upper, actual_limits[:, 1], atol=1e-6, rtol=1e-6)
    ):
        raise ValueError("Training/eval delta joint limits differ")


def _shape_first_dim(cfg: Any, selector: str) -> int | None:
    value = OmegaConf.select(cfg, selector)
    if value is None:
        return None
    shape = _cfg_to_container(value)
    if isinstance(shape, dict):
        shape = shape.get("shape")
    if isinstance(shape, (list, tuple)) and shape:
        return int(shape[0])
    return None


def _tensor_to_numpy(value: torch.Tensor) -> np.ndarray:
    return value.detach().cpu().numpy().copy()


def _env_origins(env: Any) -> torch.Tensor | None:
    scene = getattr(getattr(env, "simulator", None), "scene", None)
    origins = getattr(scene, "env_origins", None)
    return origins if isinstance(origins, torch.Tensor) else None


def _camera_pose_env_local(env: Any, camera_pose: torch.Tensor) -> torch.Tensor:
    """Return the camera pose in the same env-local frame as collected data.

    ``IsaacSimPointcloud.get_ego_camera_pose`` already subtracts
    ``scene.env_origins``. Subtracting it again here makes every non-zero-grid
    environment use an invalid camera pose.
    """
    del env
    return camera_pose


def _localized_position(value: torch.Tensor, origins: torch.Tensor | None) -> torch.Tensor:
    if origins is None:
        return value
    origin = origins
    while origin.ndim < value.ndim:
        origin = origin.unsqueeze(1)
    return value - origin


def _reference_camera_pose_from_rigid_mount(
    current_parent_pos: np.ndarray,
    current_parent_quat: np.ndarray,
    current_camera_pose: np.ndarray,
    reference_parent_pos: np.ndarray,
    reference_parent_quat: np.ndarray,
) -> np.ndarray:
    """Move the current rigid camera mount onto a reference parent-body pose.

    All positions are env-local and all quaternions are XYZW. Deriving the
    parent-to-camera transform from the live sensor pose preserves fixed-link
    offsets as well as any configured camera extrinsic randomization.
    """
    current_parent_pos = np.asarray(current_parent_pos, dtype=np.float32)
    current_parent_quat = np.asarray(current_parent_quat, dtype=np.float32)
    current_camera_pose = np.asarray(current_camera_pose, dtype=np.float32)
    reference_parent_pos = np.asarray(reference_parent_pos, dtype=np.float32)
    reference_parent_quat = np.asarray(reference_parent_quat, dtype=np.float32)
    batch_size = current_camera_pose.shape[0]
    expected_pose_shapes = {
        "current_parent_pos": (batch_size, 3),
        "current_parent_quat": (batch_size, 4),
        "current_camera_pose": (batch_size, 7),
        "reference_parent_pos": (batch_size, 3),
        "reference_parent_quat": (batch_size, 4),
    }
    actual_pose_shapes = {
        "current_parent_pos": current_parent_pos.shape,
        "current_parent_quat": current_parent_quat.shape,
        "current_camera_pose": current_camera_pose.shape,
        "reference_parent_pos": reference_parent_pos.shape,
        "reference_parent_quat": reference_parent_quat.shape,
    }
    for name, expected_shape in expected_pose_shapes.items():
        if actual_pose_shapes[name] != expected_shape:
            raise ValueError(
                f"{name} must have shape {expected_shape}, got {actual_pose_shapes[name]}"
            )

    current_parent_rot = quat_xyzw_to_matrix(current_parent_quat)
    current_camera_rot = quat_xyzw_to_matrix(current_camera_pose[:, 3:7])
    parent_rot_inv = np.swapaxes(current_parent_rot, -1, -2)
    parent_to_camera_pos = np.einsum(
        "bij,bj->bi",
        parent_rot_inv,
        current_camera_pose[:, :3] - current_parent_pos,
    )
    parent_to_camera_rot = parent_rot_inv @ current_camera_rot

    reference_parent_rot = quat_xyzw_to_matrix(reference_parent_quat)
    reference_camera_pos = reference_parent_pos + np.einsum(
        "bij,bj->bi", reference_parent_rot, parent_to_camera_pos
    )
    reference_camera_rot = reference_parent_rot @ parent_to_camera_rot
    reference_camera_quat = matrix_to_quat_xyzw(reference_camera_rot)
    return np.concatenate(
        [reference_camera_pos, reference_camera_quat], axis=-1
    ).astype(np.float32)


def _metadata(env: Any, motion: Any | None) -> dict[str, object]:
    sim = env.simulator
    metadata: dict[str, object] = {
        "body_names": list(getattr(sim, "body_names", getattr(sim, "_body_list", []))),
        "tracked_body_names": [],
    }
    if motion is not None:
        metadata["tracked_body_names"] = list(motion.motion_cfg.body_names_to_track)
    return metadata


def _is_randomization_name(name: str) -> bool:
    lowered = name.lower()
    return "randomize" in lowered or "randomization" in lowered


def _disable_randomization(value: Any, prefix: str = "config", seen: set[int] | None = None) -> list[str]:
    """Disable basic domain randomization without touching trajectory augmentation.

    ``--randomization-mode`` controls simulator/object/initial-state DR. Reference
    trajectory augmentation is an independent eval axis controlled by
    ``--randomize-trajectory`` and is applied after this traversal.
    """
    if seen is None:
        seen = set()
    obj_id = id(value)
    if obj_id in seen:
        return []
    seen.add(obj_id)

    changed: list[str] = []
    if is_dataclass(value):
        for field in fields(value):
            name = field.name
            try:
                child = getattr(value, name)
            except Exception:
                continue
            path = f"{prefix}.{name}"
            if (
                isinstance(child, bool)
                and _is_randomization_name(name)
                and name != "randomize_trajectory"
            ):
                if child:
                    changed.append(path)
                object.__setattr__(value, name, False)
                continue
            changed.extend(_disable_randomization(child, path, seen))
        return changed

    if isinstance(value, dict):
        for key, child in list(value.items()):
            path = f"{prefix}.{key}"
            if (
                isinstance(child, bool)
                and _is_randomization_name(str(key))
                and str(key) != "randomize_trajectory"
            ):
                if child:
                    changed.append(path)
                value[key] = False
                continue
            changed.extend(_disable_randomization(child, path, seen))
    elif isinstance(value, (list, tuple)):
        for index, child in enumerate(value):
            changed.extend(_disable_randomization(child, f"{prefix}[{index}]", seen))
    return changed


def _configure_trajectory_randomization(
    config: Any,
    *,
    randomize_trajectory: bool,
    validate_trajectory: bool,
) -> Any:
    """Set the independent trajectory eval mode on the WBT motion config."""
    command = getattr(config, "command", None)
    setup_terms = getattr(command, "setup_terms", None)
    motion_term = (
        setup_terms.get("motion_command")
        if isinstance(setup_terms, dict)
        else None
    )
    params = getattr(motion_term, "params", None)
    motion_cfg = params.get("motion_config") if isinstance(params, dict) else None
    if motion_cfg is None:
        raise RuntimeError(
            "Experiment config does not expose "
            "command.setup_terms['motion_command'].params['motion_config']."
        )
    object.__setattr__(motion_cfg, "randomize_trajectory", randomize_trajectory)
    object.__setattr__(motion_cfg, "validate_trajectory", validate_trajectory)
    return motion_cfg


def _build_policy_state(
    env: Any,
    cfg: Any,
    templates: TemplateLibrary,
    object_mesh_paths: list[str],
    robot_pointcloud_path: str,
    robot_pointcloud_mode: str,
    obs_object_points: int,
    obs_robot_points: int,
    obs_terrain_points: int,
    cond_object_points: int,
    cond_terrain_points: int,
    object_condition_timestep_offset: int,
    with_base: bool,
    relative_pose_to_base: bool,
    pc_frame: str,
    include_vel: bool,
    include_prev: bool,
    episode_start_steps: torch.Tensor | None = None,
    build_conditions: bool = True,
) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor], dict[str, torch.Tensor] | None]:
    if pc_frame not in {"cam", "base"}:
        raise ValueError(f"pc_frame must be 'cam' or 'base', got {pc_frame!r}")
    device = env.device
    sim = env.simulator
    motion = _motion_command(env)
    if motion is None:
        raise RuntimeError("DP3 rollout requires the WBT motion_command state.")

    camera_obs = env.get_camera_observations()
    if not isinstance(camera_obs, dict):
        raise RuntimeError("Point-cloud eval environment did not provide camera observations.")
    camera_pose = _camera_pose_env_local(env, camera_obs["camera_pose"])

    obs_pc = _build_observation_pointcloud(
        depth=camera_obs.get("depth"),
        intrinsics=camera_obs.get("intrinsics"),
        depth_valid=camera_obs.get("depth_valid", camera_obs.get("mask")),
        segmentation_labels=camera_obs.get("segmentation_labels"),
        num_points_to_sample=obs_object_points + obs_robot_points + obs_terrain_points,
    )
    if obs_pc is None:
        raise RuntimeError("Failed to build observation_pointcloud from ego camera.")

    origins = _env_origins(env)
    previous_action = getattr(getattr(env, "action_manager", None), "action", None)
    if not isinstance(previous_action, torch.Tensor):
        previous_action = torch.zeros(
            env.num_envs, int(sim.dof_pos.shape[-1]), device=device
        )
    channels = {
        "robot_body_pos_w": _tensor_to_numpy(_localized_position(sim._rigid_body_pos, origins)),
        "robot_body_quat_w": _tensor_to_numpy(sim._rigid_body_rot),
        "robot_joint_pos": _tensor_to_numpy(sim.dof_pos),
        "robot_joint_vel": _tensor_to_numpy(sim.dof_vel),
        "robot_root_state": _tensor_to_numpy(
            getattr(sim.robot_root_states, "tensor_xyzw", sim.robot_root_states)
        ),
        "previous_action": _tensor_to_numpy(previous_action),
        "reference_body_pos_w": _tensor_to_numpy(_localized_position(motion.body_pos_w, origins)),
        "reference_body_quat_w": _tensor_to_numpy(motion.body_quat_w),
    }
    camera_pose_np = _tensor_to_numpy(camera_pose)
    if include_vel:
        from ohm.distill.dp3.base_frame import simulator_torso_ang_vel_w
        channels["robot_torso_ang_vel_w"] = _tensor_to_numpy(simulator_torso_ang_vel_w(sim))
    metadata = _metadata(env, motion)
    body_names = [str(name) for name in metadata["body_names"]]
    actual_base_index = _find_body_index(body_names)
    actual_base_position = channels["robot_body_pos_w"][:, actual_base_index]
    actual_base_quaternion = channels["robot_body_quat_w"][:, actual_base_index]
    if pc_frame == "base":
        obs_pc = torch.as_tensor(
            transform_camera_points_to_base(
                _tensor_to_numpy(obs_pc),
                camera_pose_np,
                actual_base_position,
                actual_base_quaternion,
            ),
            device=device,
            dtype=torch.float32,
        )
    use_joints_condition = bool(getattr(getattr(cfg, "task", None), "use_joints_condition", False))
    proprio, _ = _build_proprio(
        channels,
        metadata,
        camera_pose_np,
        with_base=with_base,
        relative_pose_to_base=relative_pose_to_base,
        include_vel=include_vel,
        include_prev=include_prev,
        use_joints_condition=use_joints_condition,
    )

    if pc_frame == "base":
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
    robot_pc = build_robot_pointcloud(
        _as_object_pose(robot_pos_pc, robot_quat_pc),
        metadata["body_names"],
        robot_pointcloud_path,
        templates,
        sample_count=int(cfg.policy.shape_meta.obs.synthetic_robot_pointcloud.shape[0]),
        mode=robot_pointcloud_mode,
    )

    policy_obs = {
        "proprio": torch.as_tensor(proprio, device=device, dtype=torch.float32),
        "observation_pointcloud": obs_pc.to(device=device, dtype=torch.float32),
        "synthetic_robot_pointcloud": torch.as_tensor(robot_pc, device=device, dtype=torch.float32),
    }
    if bool(getattr(cfg.policy, "use_depth", False)):
        policy_obs["depth_image"] = _build_online_depth_image(
            camera_obs,
            source=str(cfg.task.get("depth_source", "noised")),
            normalization_max_m=float(cfg.task.get("depth_normalization_max_m", 2.0)),
            output_size=tuple(cfg.task.get("depth_output_size", (18, 32))),
            crop=tuple(cfg.task.get("depth_crop", (2, 2, 2, 2))),
        ).to(device=device, dtype=torch.float32)
    if not build_conditions:
        return policy_obs, {}, None

    camera_attachment_body_name = getattr(sim, "_ego_pointcloud_body_name", None)
    if not isinstance(camera_attachment_body_name, str):
        raise RuntimeError("Ego camera attachment body is unavailable in the simulator.")
    tracked_body_names = [str(name) for name in metadata["tracked_body_names"]]
    reference_base_index = _find_body_index(tracked_body_names)
    # ``d435_link`` is a camera-only fixed URDF link and is intentionally not
    # present in historical motion tracked-body arrays.  Infer the exact live
    # d435 mount relative to the common torso and apply it to the reference
    # torso pose.  Legacy camera attachments retain the strict name contract.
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
                f"Ego camera attachment body {camera_attachment_body_name!r} must be present in "
                "both simulator body_names and motion tracked_body_names."
            )
    current_camera_parent_index = body_names.index(camera_reference_body_name)
    reference_camera_parent_index = tracked_body_names.index(
        camera_reference_body_name
    )
    current_camera_parent_pos = channels["robot_body_pos_w"][:, current_camera_parent_index]
    current_camera_parent_quat = channels["robot_body_quat_w"][:, current_camera_parent_index]

    def build_condition_for_steps(step_values: torch.Tensor) -> tuple[np.ndarray, np.ndarray]:
        saved_steps = motion.time_steps.clone()
        try:
            motion.time_steps[:] = step_values
            step_channels = {
                "reference_body_pos_w": _tensor_to_numpy(_localized_position(motion.body_pos_w, origins)),
                "reference_body_quat_w": _tensor_to_numpy(motion.body_quat_w),
            }
            if use_joints_condition:
                step_channels["reference_joint_pos"] = _tensor_to_numpy(motion.joint_pos)
                step_channels["reference_joint_vel"] = _tensor_to_numpy(motion.joint_vel)
            reference_base_pos = step_channels["reference_body_pos_w"][:, reference_base_index]
            reference_base_quat = step_channels["reference_body_quat_w"][:, reference_base_index]
            # Training serializes every condition frame in the camera attached
            # to that frame's actual robot body. At eval, reproduce that contract
            # using the reference robot body at ``step_values`` instead of using
            # the live camera pose for every past/future slot.
            step_camera_pose_np = _reference_camera_pose_from_rigid_mount(
                current_camera_parent_pos,
                current_camera_parent_quat,
                camera_pose_np,
                step_channels["reference_body_pos_w"][:, reference_camera_parent_index],
                step_channels["reference_body_quat_w"][:, reference_camera_parent_index],
            )
            step_motion_condition, _ = _build_motion_condition(
                step_channels,
                metadata,
                step_camera_pose_np,
                with_base=with_base,
                relative_pose_to_base=relative_pose_to_base,
                use_joints_condition=use_joints_condition,
                with_key_pose=bool(getattr(cfg.policy, "with_key_pose", False)),
            )
            if bool(getattr(cfg.policy, "mask_vis_cond", False)):
                return step_motion_condition, np.zeros(
                    (env.num_envs, cond_object_points + cond_terrain_points, 3), dtype=np.float32
                )
            # Object conditions are rollout goals, so eval always reads them from
            # the motion/reference trajectory. The processed dataset may align an
            # expert actual pose from t + 1 with sample t; preserve that temporal
            # contract without changing the reference body condition at time t.
            object_steps = torch.minimum(
                step_values + object_condition_timestep_offset,
                motion.motion.motion_end_idx[motion.motion_ids] - 1,
            )
            motion.time_steps[:] = object_steps
            ref_obj_pos = getattr(motion, "object_pos_w", None)
            ref_obj_quat = getattr(motion, "object_quat_w", None)
            if ref_obj_pos is None or ref_obj_quat is None or not object_mesh_paths:
                step_object_pc = np.zeros((env.num_envs, 0, 3), dtype=np.float32)
            else:
                ref_obj_pos_np = _tensor_to_numpy(_localized_position(ref_obj_pos, origins))
                ref_obj_quat_np = _tensor_to_numpy(ref_obj_quat)
                object_body_pos = _tensor_to_numpy(
                    _localized_position(motion.body_pos_w, origins)
                )
                object_body_quat = _tensor_to_numpy(motion.body_quat_w)
                object_base_pos = object_body_pos[:, reference_base_index]
                object_base_quat = object_body_quat[:, reference_base_index]
                if ref_obj_pos_np.ndim == 2:
                    ref_obj_pos_np = ref_obj_pos_np[:, None, :]
                if ref_obj_quat_np.ndim == 2:
                    ref_obj_quat_np = ref_obj_quat_np[:, None, :]
                # Point-cloud coordinates are controlled only by PC_FRAME.
                # RELATIVE_POSE_TO_BASE controls the low-dimensional pose
                # features and must not silently move condition PCs into the
                # torso frame.  The object and expressing frame are both
                # sampled at object_steps, preserving t+k temporal alignment.
                if pc_frame == "base":
                    obj_pos_condition, obj_quat_condition = transform_poses_to_base(
                        ref_obj_pos_np,
                        ref_obj_quat_np,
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
                    obj_pos_condition, obj_quat_condition = transform_poses_to_camera(
                        ref_obj_pos_np,
                        ref_obj_quat_np,
                        object_camera_pose_np,
                    )
                step_object_pc = build_condition_pointcloud(
                    _as_object_pose(obj_pos_condition, obj_quat_condition),
                    object_mesh_paths,
                    templates,
                    sample_count=cond_object_points,
                    object_scales=simulator_object_scales(env),
                )
            step_terrain_pc = np.zeros((env.num_envs, cond_terrain_points, 3), dtype=np.float32)
            step_cond_pc = np.concatenate([step_object_pc, step_terrain_pc], axis=1).astype(np.float32)
            return step_motion_condition, step_cond_pc
        finally:
            motion.time_steps[:] = saved_steps

    current_steps = motion.time_steps.clone()
    horizon = int(cfg.horizon)
    motion_conditions = []
    condition_pcs = []
    motion_start_steps = motion.motion.motion_start_idx[motion.motion_ids]
    if episode_start_steps is not None:
        motion_start_steps = torch.maximum(
            motion_start_steps,
            episode_start_steps.to(device=device, dtype=current_steps.dtype),
        )
    motion_end_steps = motion.motion.motion_end_idx[motion.motion_ids] - 1
    # Match OHMDP3Dataset alignment. Observation samples are separated by
    # temporal_stride dense control steps, so at step t the history represents
    # [t-(n_obs_steps-1)*temporal_stride, ..., t].
    temporal_stride = int(getattr(cfg.policy, "temporal_stride", 1))
    observation_history_span = (int(cfg.n_obs_steps) - 1) * temporal_stride
    condition_start_steps = current_steps - observation_history_span
    for offset in range(horizon):
        window_step = torch.maximum(condition_start_steps + int(offset), motion_start_steps)
        window_step = torch.minimum(window_step, motion_end_steps)
        window_motion_condition, window_cond_pc = build_condition_for_steps(window_step)
        motion_conditions.append(window_motion_condition)
        condition_pcs.append(window_cond_pc)
    motion_condition = np.stack(motion_conditions, axis=1)
    cond_pc = np.stack(condition_pcs, axis=1)

    policy_cond = {
        "motion_condition": torch.as_tensor(motion_condition, device=device, dtype=torch.float32),
        "condition_pointcloud": torch.as_tensor(cond_pc, device=device, dtype=torch.float32),
    }

    future_offsets = list(getattr(cfg.policy, "future_cond_offsets", []) or [])
    future_cond = None
    if future_offsets:
        future_motion_conditions = []
        future_condition_pcs = []
        for offset in future_offsets:
            future_step = torch.maximum(condition_start_steps + int(offset), motion_start_steps)
            future_step = torch.minimum(future_step, motion_end_steps)
            future_motion_condition, future_condition_pc = build_condition_for_steps(future_step)
            future_motion_conditions.append(future_motion_condition)
            future_condition_pcs.append(future_condition_pc)

        future_cond = {
            "motion_condition": torch.as_tensor(
                np.stack(future_motion_conditions, axis=1),
                device=device,
                dtype=torch.float32,
            ),
            "condition_pointcloud": torch.as_tensor(
                np.stack(future_condition_pcs, axis=1),
                device=device,
                dtype=torch.float32,
            ),
        }

    return policy_obs, policy_cond, future_cond


def _parse_vec3(value: str) -> list[float]:
    return [float(item) for item in value.split(",")]


def _assert_pointcloud_env(env: Any) -> None:
    from ohm.rl.envs.wbt.wbt_pointcloud_manager import WholeBodyTrackingPointCloudManager

    env_class = f"{env.__class__.__module__}.{env.__class__.__name__}"
    sim = getattr(env, "simulator", None)
    sim_class = f"{sim.__class__.__module__}.{sim.__class__.__name__}" if sim is not None else "None"
    cprint(f"[INFO] Eval env manager: {env_class}", "cyan")
    cprint(f"[INFO] Eval simulator: {sim_class}", "cyan")
    if not isinstance(env, WholeBodyTrackingPointCloudManager):
        raise RuntimeError(
            "Expected point-cloud WBT eval env "
            "ohm.rl.envs.wbt.wbt_pointcloud_manager.WholeBodyTrackingPointCloudManager, "
            f"but got {env_class}."
        )


def _reset_eval_envs_without_advancing_motion(env: Any) -> dict[str, torch.Tensor]:
    """Reset to the motion-defined initial state without a bootstrap control step."""
    env_ids = torch.arange(env.num_envs, device=env.device, dtype=torch.long)
    env.reset_envs_idx(env_ids)
    refresh_env_ids = env._ensure_long_tensor(env._get_envs_to_refresh())
    if refresh_env_ids.numel() > 0:
        env._refresh_envs_after_reset(refresh_env_ids)
    env._compute_observations()
    env._post_compute_observations_callback()
    env._clip_observations()
    return env.obs_buf_dict


def _validate_motion_initialization(env: Any) -> None:
    motion = _motion_command(env)
    if motion is None:
        raise RuntimeError("DP3 rollout requires the WBT motion_command state.")
    start_steps = motion.motion.motion_start_idx[motion.motion_ids]
    end_steps = motion.motion.motion_end_idx[motion.motion_ids]
    valid = (motion.time_steps >= start_steps) & (motion.time_steps < end_steps)
    if not torch.all(valid):
        invalid_env_ids = torch.nonzero(~valid, as_tuple=False).flatten()
        raise RuntimeError(
            "Motion-file initialization sampled out-of-range timestep(s): "
            f"env_ids={invalid_env_ids.tolist()}, time_steps={motion.time_steps.tolist()}, "
            f"starts={start_steps.tolist()}, ends={end_steps.tolist()}"
        )
    start_at_zero_prob = float(motion.motion_cfg.start_at_timestep_zero_prob)
    if start_at_zero_prob >= 1.0 and not torch.equal(motion.time_steps, start_steps):
        raise RuntimeError(
            "Motion-file initialization did not start at the reference beginning despite "
            f"start_at_timestep_zero_prob={start_at_zero_prob}: "
            f"time_steps={motion.time_steps.tolist()}, expected={start_steps.tolist()}"
        )


def _install_isaaclab_51_plane_compat() -> None:
    """Keep the original scene usable with IsaacLab 5.1's changed grid USD."""
    import ohm.rl.utils.sim_utils as sim_utils

    original_launcher = sim_utils.setup_isaaclab_launcher
    if getattr(original_launcher, "_ohm_isaaclab_51_compat", False):
        return

    def launcher_with_compat(config: Any, device: str | None = None) -> Any | None:
        simulation_app = original_launcher(config, device)

        from isaaclab.sim.spawners.from_files import from_files

        original_bind = from_files.bind_physics_material
        if not getattr(original_bind, "_ohm_isaaclab_51_compat", False):

            def bind_physics_material_compat(
                prim_path: str | None,
                material_path: str,
                stage: Any | None = None,
            ) -> Any:
                if prim_path is None:
                    from isaaclab.sim.utils import get_current_stage
                    from pxr import Sdf, UsdGeom, UsdPhysics

                    stage = stage or get_current_stage()
                    ground_root = str(Sdf.Path(material_path).GetParentPath())
                    if not stage.GetPrimAtPath(ground_root).IsValid():
                        raise RuntimeError(
                            "IsaacLab 5.1 did not expose the default grid collision prim, "
                            f"and its ground root is invalid: {ground_root}"
                        )
                    collision_path = f"{ground_root}/OHMCollisionPlane"
                    collision_plane = UsdGeom.Plane.Define(stage, collision_path)
                    collision_plane.CreateAxisAttr(UsdGeom.Tokens.z)
                    collision_plane.CreatePurposeAttr(UsdGeom.Tokens.guide)
                    collision_plane.CreateVisibilityAttr(UsdGeom.Tokens.invisible)
                    collision_prim = collision_plane.GetPrim()
                    if not collision_prim.HasAPI(UsdPhysics.CollisionAPI):
                        UsdPhysics.CollisionAPI.Apply(collision_prim)
                    logger.warning(
                        "IsaacLab 5.1 did not expose the default grid plane collision prim; "
                        "created invisible compatibility collider {} for the configured physics material.",
                        collision_path,
                    )
                    original_bind(collision_path, material_path, stage)
                    binding = collision_prim.GetRelationship("material:binding:physics")
                    targets = [str(path) for path in binding.GetTargets()] if binding.IsValid() else []
                    if material_path not in targets:
                        raise RuntimeError(
                            f"Failed to bind physics material {material_path} to {collision_path}"
                        )
                    return None
                return original_bind(prim_path, material_path, stage)

            bind_physics_material_compat._ohm_isaaclab_51_compat = True
            from_files.bind_physics_material = bind_physics_material_compat

        from isaaclab.sensors.ray_caster.ray_caster import (
            RayCaster,
            convert_to_warp_mesh,
            make_plane,
        )

        original_initialize_meshes = RayCaster._initialize_warp_meshes
        if not getattr(original_initialize_meshes, "_ohm_isaaclab_51_compat", False):

            def initialize_warp_meshes_compat(sensor: Any) -> Any:
                if list(sensor.cfg.mesh_prim_paths) == ["/World/ground"]:
                    plane = make_plane(size=(2.0e6, 2.0e6), height=0.0, center_zero=True)
                    sensor.meshes["/World/ground"] = convert_to_warp_mesh(
                        plane.vertices,
                        plane.faces,
                        device=sensor.device,
                    )
                    return None
                return original_initialize_meshes(sensor)

            initialize_warp_meshes_compat._ohm_isaaclab_51_compat = True
            RayCaster._initialize_warp_meshes = initialize_warp_meshes_compat

        return simulation_app

    launcher_with_compat._ohm_isaaclab_51_compat = True
    sim_utils.setup_isaaclab_launcher = launcher_with_compat


def _restore_default_grid_visual() -> None:
    """Restore the native IsaacLab grid tint after its old hard-coded Kit path fails."""
    from isaaclab.sim.utils import get_current_stage
    from pxr import Gf, Usd

    stage = get_current_stage()
    ground_root = stage.GetPrimAtPath("/World/ground/terrain")
    if not ground_root.IsValid():
        logger.warning("Default ground grid root is missing: /World/ground/terrain")
        return

    color_inputs = (
        "inputs:diffuse_tint",
        "inputs:diffuse_color_constant",
        "inputs:diffuse_color",
        "inputs:base_color",
        "inputs:baseColor",
    )
    changed_paths: list[str] = []
    shader_paths: list[str] = []
    ground_prim_paths: list[str] = []
    for prim in Usd.PrimRange(ground_root):
        ground_prim_paths.append(f"{prim.GetPath()} [{prim.GetTypeName()}]")
        if prim.GetTypeName() == "Shader":
            shader_paths.append(str(prim.GetPath()))
        for input_name in color_inputs:
            color_attr = prim.GetAttribute(input_name)
            if color_attr.IsValid() and color_attr.Set(Gf.Vec3f(0.0, 0.0, 0.0)):
                changed_paths.append(f"{prim.GetPath()}.{input_name}")

    if not changed_paths:
        logger.warning(
            "Could not find a native ground shader color input under /World/ground/terrain; "
            "discovered shader prims: {}; ground prims: {}",
            shader_paths,
            ground_prim_paths,
        )
        return
    cprint("[INFO] Restored native dark grid visual using: " + ", ".join(changed_paths), "cyan")


def parse_args(argv: list[str] | None = None) -> tuple[argparse.Namespace, list[str]]:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True, help="OHM DP3 .ckpt path.")
    parser.add_argument("--num_envs", "--num-envs", type=int, default=1)
    parser.add_argument("--num_eval_steps", "--num-eval-steps", type=int, default=200)
    parser.add_argument(
        "--execution-action-steps",
        type=int,
        default=None,
        help=(
            "Override only the number of predicted actions executed before replanning. "
            "The checkpoint and trained policy remain unchanged."
        ),
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default=None)
    parser.add_argument("--headless", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--video", action="store_true", default=False)
    parser.add_argument("--video_length", "--video-length", type=int, default=150)
    parser.add_argument("--video_interval", "--video-interval", type=int, default=1)
    parser.add_argument("--video_width", "--video-width", type=int, default=1280)
    parser.add_argument("--video_height", "--video-height", type=int, default=720)
    parser.add_argument(
        "--video_camera_mode",
        "--video-camera-mode",
        choices=("cartesian", "fixed"),
        default="fixed",
        help="Use a robot-tracking cartesian camera by default. 'fixed' uses absolute world coordinates.",
    )
    parser.add_argument("--video_camera_offset", "--video-camera-offset", default="2.5,-2.5,1.4")
    parser.add_argument("--video_camera_target_offset", "--video-camera-target-offset", default="0.0,0.0,0.6")
    parser.add_argument("--video_camera_position", "--video-camera-position", default="2.5,-2.5,1.6")
    parser.add_argument("--video_camera_target", "--video-camera-target", default="0.0,0.0,0.8")
    parser.add_argument("--video_tracking_body", "--video-tracking-body", default="pelvis")
    parser.add_argument("--video_camera_smoothing", "--video-camera-smoothing", type=float, default=0.0)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--robot-pointcloud-path", type=Path, default=None)
    parser.add_argument(
        "--object-pointcloud-path",
        type=Path,
        action="append",
        default=[],
        help="Precomputed object .npy/.npz point cloud. Repeat for multiple objects.",
    )
    parser.add_argument("--robot-pointcloud-mode", choices=("hands", "foots", "both", "whole_body"), default=None)
    parser.add_argument("--obs-object-points", type=int, default=None)
    parser.add_argument("--obs-robot-points", type=int, default=None)
    parser.add_argument("--obs-terrain-points", type=int, default=None)
    parser.add_argument("--cond-object-points", type=int, default=None)
    parser.add_argument("--cond-terrain-points", type=int, default=None)
    parser.add_argument(
        "--randomization-mode",
        choices=("none", "object", "robot_init", "both"),
        default="none",
    )
    parser.add_argument(
        "--randomize-trajectory",
        action=argparse.BooleanOptionalAction,
        default=False,
        help=(
            "Use a separately sampled, validated augmented reference for each eval "
            "environment. When disabled (default), build conditions from the original "
            "reference motion."
        ),
    )
    parser.add_argument(
        "--validate-trajectory",
        action=argparse.BooleanOptionalAction,
        default=None,
        help=(
            "Validate augmented references before rollout. Defaults to the value of "
            "--randomize-trajectory; randomized eval requires validation."
        ),
    )
    parser.add_argument(
        "--no_terminate",
        "--no-terminate",
        action="store_true",
        help=(
            "Disable all termination and timeout terms. The rollout then runs until "
            "--num-eval-steps while the motion command advances through the reference clip."
        ),
    )
    parser.add_argument("--no-ema", action="store_true")
    parser.add_argument(
        "--use-delta-action",
        action=argparse.BooleanOptionalAction,
        default=None,
        help=(
            "Use the current-joint-position delta PD controller. The explicit value must "
            "match both checkpoint and processed-dataset metadata."
        ),
    )
    parser.add_argument(
        "--with-base",
        "--with_base",
        type=_parse_bool,
        nargs="?",
        const=True,
        default=None,
        help="Cross-check and use the checkpoint's torso-pose input contract.",
    )
    parser.add_argument(
        "--no-with-base",
        "--no_with_base",
        dest="with_base",
        action="store_false",
        default=None,
    )
    parser.add_argument(
        "--relative-pose-to-base",
        "--relative_pose_to_base",
        type=_parse_bool,
        nargs="?",
        const=True,
        default=None,
        help="Cross-check and use torso-full-relative wrist/ankle poses.",
    )
    parser.add_argument(
        "--no-relative-pose-to-base",
        "--no_relative_pose_to_base",
        dest="relative_pose_to_base",
        action="store_false",
        default=None,
    )
    parser.add_argument("--metrics-json", type=Path, default=None)
    parser.add_argument(
        "--distribution-dump-npz",
        type=Path,
        default=None,
        help=(
            "Optional NPZ path for DP3 distribution analysis. Stores online absolute-action "
            "predictions plus the reference motion/object conditions passed to the policy."
        ),
    )
    parser.add_argument(
        "--distribution-dump-max-samples",
        type=int,
        default=512,
        help="Maximum number of env-policy samples to retain in --distribution-dump-npz.",
    )
    parser.add_argument(
        "--temporal-trace-json",
        type=Path,
        default=None,
        help=(
            "Optional JSON trace of every eval step and policy prediction. Records the "
            "motion timesteps used by observation history, local/future conditions, and "
            "the action-prediction index actually executed."
        ),
    )
    parser.add_argument(
        "--temporal-trace-max-steps",
        type=int,
        default=64,
        help="Maximum number of per-step rows retained in --temporal-trace-json.",
    )
    parser.add_argument(
        "--benchmark-raw-npz",
        type=Path,
        default=None,
        help=(
            "Optional lossless per-step benchmark trace. Stores rewards, episode "
            "boundaries, motion routing, and tracking errors so benchmark metrics "
            "can be recomputed without launching the simulator again."
        ),
    )
    parser.add_argument(
        "--benchmark-contact-force-threshold",
        type=float,
        default=1.0,
        help=(
            "Force threshold in newtons used to binarize actual contacts in the "
            "benchmark raw contact-mismatch signal."
        ),
    )
    return parser.parse_known_args(argv)


def main() -> None:
    init_eval_logging()
    args, tyro_args = parse_args()
    if args.benchmark_contact_force_threshold <= 0:
        raise ValueError("--benchmark-contact-force-threshold must be positive.")
    if not tyro_args:
        raise SystemExit(
            "Missing OHM experiment config. Pass an experiment preset and explicit env overrides, "
            "for example: exp:g1-29dof-wbt-w-object logger:disabled "
            "simulator.config.viewer.camera:fixed-camera-config."
        )
    python_bin = Path(sys.executable).resolve().parent
    os.environ["PATH"] = f"{python_bin}{os.pathsep}{os.environ.get('PATH', '')}"
    _set_all_seed(args.seed)

    dp3_checkpoint = args.checkpoint.expanduser().resolve()
    if dp3_checkpoint.suffix != ".ckpt" or not dp3_checkpoint.is_file():
        raise FileNotFoundError(f"DP3 checkpoint must be an existing .ckpt file: {dp3_checkpoint}")
    policy, cfg = _load_dp3_policy(dp3_checkpoint, args.device or "cuda:0", use_ema=not args.no_ema)
    student_metadata, student_data_tar = _read_student_dataset_metadata(cfg, dp3_checkpoint.parent.parent)
    from ohm.distill.dp3.base_frame import validate_dataset_base_frame
    validate_dataset_base_frame(student_metadata)
    if student_data_tar is not None:
        cprint(
            f"[INFO] Student dataset schema metadata: {student_data_tar} "
            "(not used for simulator initialization)",
            "cyan",
        )
    else:
        cprint("[WARN] Student dataset metadata tar not found; using ckpt shape_meta plus explicit CLI args.", "yellow")

    use_delta_action = _resolve_delta_action_mode(args.use_delta_action, cfg, student_metadata)
    with_base, relative_pose_to_base = _resolve_base_pose_contract(
        args.with_base,
        args.relative_pose_to_base,
        cfg,
        student_metadata,
    )
    checkpoint_pc_frame = OmegaConf.select(cfg, "pc_frame")
    if checkpoint_pc_frame is None:
        checkpoint_pc_frame = OmegaConf.select(cfg, "task.pc_frame")
    if checkpoint_pc_frame not in {"cam", "base"}:
        raise ValueError(
            "Checkpoint predates the explicit shared PC_FRAME contract. "
            "Reprocess and retrain before evaluation."
        )
    dataset_pc_frame = student_metadata.get("pc_frame")
    if dataset_pc_frame != checkpoint_pc_frame:
        raise ValueError(
            "Checkpoint/data PC_FRAME mismatch: "
            f"checkpoint={checkpoint_pc_frame!r}, processed_dataset={dataset_pc_frame!r}."
        )
    expected_pointcloud_frame = (
        "torso" if checkpoint_pc_frame == "base" else "ego_camera"
    )
    condition_pointcloud_frame = student_metadata.get(
        "condition_pointcloud_coordinate_frame",
        "ego_camera",
    )
    if condition_pointcloud_frame != expected_pointcloud_frame:
        raise ValueError(
            "Processed condition-pointcloud frame does not match PC_FRAME: "
            f"pc_frame={checkpoint_pc_frame!r} expects {expected_pointcloud_frame!r}, "
            f"processed_dataset={condition_pointcloud_frame!r}."
        )
    checkpoint_motion_remaining_frame = OmegaConf.select(
        cfg,
        "motion_condition_remaining_coordinate_frame",
    )
    if checkpoint_motion_remaining_frame is None:
        checkpoint_motion_remaining_frame = "ego_camera"
    motion_remaining_frame = student_metadata.get(
        "motion_condition_remaining_coordinate_frame",
        "ego_camera",
    )
    if motion_remaining_frame != checkpoint_motion_remaining_frame:
        raise ValueError(
            "Checkpoint/data remaining motion-condition frame mismatch: "
            f"checkpoint={checkpoint_motion_remaining_frame!r}, "
            f"processed_dataset={motion_remaining_frame!r}."
        )
    use_joints_condition = bool(OmegaConf.select(cfg, "task.use_joints_condition", default=False))
    if use_joints_condition != bool(student_metadata.get("use_joints_condition", False)):
        raise ValueError("Checkpoint/dataset joint-condition layout mismatch")
    if relative_pose_to_base and not use_joints_condition and motion_remaining_frame != "torso":
        raise ValueError(
            "relative_pose_to_base=True requires all non-base motion-condition "
            "targets in torso, but the remaining tracked-body positions "
            f"use {motion_remaining_frame!r}. Reprocess and retrain."
        )
    task_cfg = getattr(cfg, "task", None)
    include_vel = bool(
        getattr(cfg, "include_vel", getattr(task_cfg, "include_vel", False))
    )
    include_prev = bool(
        getattr(cfg, "include_prev", getattr(task_cfg, "include_prev", False))
    )
    dataset_include_vel = bool(student_metadata.get("include_vel", False))
    dataset_include_prev = bool(student_metadata.get("include_prev", False))
    if (dataset_include_vel, dataset_include_prev) != (include_vel, include_prev):
        raise ValueError(
            "Processed dataset/student dynamics contract mismatch: "
            f"dataset include_vel/include_prev="
            f"{dataset_include_vel}/{dataset_include_prev}, checkpoint="
            f"{include_vel}/{include_prev}."
        )
    expected_proprio_dim = (64 if with_base else 57) + (
        35 if include_vel else 0
    ) + (29 if include_prev else 0)
    expected_motion_condition_dim = 62 if with_base else 58
    if use_joints_condition:
        from ohm.distill.dp3.joints_condition import validate_joints_options
        validate_joints_options(with_base, include_vel, include_prev)
        expected_proprio_dim, expected_motion_condition_dim = 100, 65
        if bool(getattr(cfg.policy, 'joints_relative_base', False)):
            expected_proprio_dim = 93
            expected_motion_condition_dim = 38 if getattr(cfg.policy, 'joints_condition_mode', 'q_qvel') == 'q_only' else 67
        expected_motion_condition_dim += 28 if getattr(cfg.policy, 'with_key_pose', False) else 0
    configured_proprio_dim = _shape_first_dim(cfg, "policy.shape_meta.obs.proprio")
    configured_motion_condition_dim = _shape_first_dim(
        cfg, "policy.shape_meta.cond.motion_condition"
    )
    if configured_proprio_dim != expected_proprio_dim:
        raise ValueError(
            "Checkpoint proprio shape does not match base-pose contract: "
            f"with_base={with_base}, include_vel={include_vel}, include_prev={include_prev}, "
            f"configured={configured_proprio_dim}, expected={expected_proprio_dim}"
        )
    if configured_motion_condition_dim != expected_motion_condition_dim:
        raise ValueError(
            "Checkpoint motion_condition shape does not match base-pose contract: "
            f"with_base={with_base}, configured={configured_motion_condition_dim}, "
            f"expected={expected_motion_condition_dim}"
        )
    expected_action_type = "joint_position_delta_action" if use_delta_action else "absolute_action"
    dataset_action_type = student_metadata.get("action_type")
    if dataset_action_type is not None and dataset_action_type != expected_action_type:
        raise ValueError(
            f"Processed dataset action_type={dataset_action_type!r}, expected {expected_action_type!r}"
        )
    if use_delta_action:
        delta_contract = (
            student_metadata.get("action_units"),
            student_metadata.get("delta_action_reference"),
            student_metadata.get("delta_action_scaling"),
            student_metadata.get("delta_target_joint_limit"),
        )
        expected_delta_contract = (
            "normalized_delta_action",
            "current_robot_joint_position",
            "expert_absolute_action_scales",
            "soft",
        )
        if delta_contract != expected_delta_contract:
            raise ValueError(
                "Delta checkpoint dataset uses an obsolete/incomplete action schema: "
                f"{delta_contract}; expected {expected_delta_contract}. Reprocess and retrain."
            )
    cprint(
        f"[INFO] Student action contract: {expected_action_type}; "
        f"controller={'clamp(current_q_plus_action_scales_times_delta)' if use_delta_action else 'default_q_plus_scaled_absolute_action'}",
        "cyan",
    )
    cprint(
        "[INFO] Student base-pose contract: "
        f"with_base={with_base}, relative_pose_to_base={relative_pose_to_base}, "
        f"proprio={expected_proprio_dim}D, motion_condition={expected_motion_condition_dim}D, "
        f"condition_pc_frame={condition_pointcloud_frame}, "
        f"motion_remaining_frame={motion_remaining_frame}",
        "cyan",
    )

    from ohm.distill.dp3.joints_condition import actual_condition_from_metadata
    uses_actual_condition = actual_condition_from_metadata(student_metadata)
    object_condition_timestep_offset = int(
        student_metadata.get(
            "actual_condition_timestep_offset",
            1 if uses_actual_condition else 0,
        )
    )
    if object_condition_timestep_offset < 0:
        raise ValueError(
            "actual_condition_timestep_offset must be non-negative, got "
            f"{object_condition_timestep_offset}"
        )
    if "object_condition_frame_timestep_offset" not in student_metadata:
        raise ValueError(
            "Processed student dataset does not declare "
            "object_condition_frame_timestep_offset. It predates the "
            "object(t+1) @ torso(t+1) contract; reprocess and retrain."
        )
    object_condition_frame_timestep_offset = int(
        student_metadata["object_condition_frame_timestep_offset"]
    )
    if object_condition_frame_timestep_offset != object_condition_timestep_offset:
        raise ValueError(
            "Object-condition temporal frame mismatch: the policy expects "
            f"object(t+{object_condition_timestep_offset}) but the processed dataset "
            f"declares frame(t+{object_condition_frame_timestep_offset}). "
            "Reprocess and retrain with object(t+1) relative to torso(t+1)."
        )
    checkpoint_object_offset = OmegaConf.select(
        cfg, "actual_condition_timestep_offset"
    )
    checkpoint_frame_offset = OmegaConf.select(
        cfg, "object_condition_frame_timestep_offset"
    )
    if checkpoint_object_offset is None or checkpoint_frame_offset is None:
        raise ValueError(
            "Student checkpoint predates the explicit object(t+1) @ torso(t+1) "
            "contract. Reprocess the offline data and retrain before evaluation."
        )
    if int(checkpoint_object_offset) != object_condition_timestep_offset:
        raise ValueError(
            "Checkpoint/data object-condition timestep mismatch: "
            f"checkpoint={checkpoint_object_offset}, data={object_condition_timestep_offset}."
        )
    if int(checkpoint_frame_offset) != object_condition_frame_timestep_offset:
        raise ValueError(
            "Checkpoint/data object-condition frame-timestep mismatch: "
            f"checkpoint={checkpoint_frame_offset}, data={object_condition_frame_timestep_offset}."
        )
    obs_total = _shape_first_dim(cfg, "policy.shape_meta.obs.observation_pointcloud")
    robot_total = _shape_first_dim(cfg, "policy.shape_meta.obs.synthetic_robot_pointcloud") or 0
    cond_total = _shape_first_dim(cfg, "policy.shape_meta.cond.condition_pointcloud")
    obs_robot_points = int(
        args.obs_robot_points
        if args.obs_robot_points is not None
        else student_metadata.get("num_robot_observation_points", robot_total)
    )
    obs_terrain_points = int(
        args.obs_terrain_points
        if args.obs_terrain_points is not None
        else student_metadata.get("num_terrain_observation_points", 0)
    )
    obs_object_points = int(
        args.obs_object_points
        if args.obs_object_points is not None
        else student_metadata.get(
            "num_object_observation_points",
            (obs_total or 0) - obs_robot_points - obs_terrain_points,
        )
    )
    cond_terrain_points = int(
        args.cond_terrain_points
        if args.cond_terrain_points is not None
        else student_metadata.get("num_terrain_condition_points", 0)
    )
    cond_object_points = int(
        args.cond_object_points
        if args.cond_object_points is not None
        else student_metadata.get(
            "num_object_condition_points",
            (cond_total or 0) - cond_terrain_points,
        )
    )
    if obs_total is not None and obs_object_points + obs_robot_points + obs_terrain_points != obs_total:
        raise ValueError(
            "Observation point counts do not match student shape_meta: "
            f"object={obs_object_points}, robot={obs_robot_points}, terrain={obs_terrain_points}, total={obs_total}"
        )
    if cond_total is not None and cond_object_points + cond_terrain_points != cond_total:
        raise ValueError(
            "Condition point counts do not match student shape_meta: "
            f"object={cond_object_points}, terrain={cond_terrain_points}, total={cond_total}"
        )
    robot_pointcloud_mode = args.robot_pointcloud_mode or str(student_metadata.get("robot_pointcloud_mode", "hands"))
    metadata_robot_path = student_metadata.get("robot_pointcloud_path")
    robot_pointcloud_path_arg = args.robot_pointcloud_path or (Path(str(metadata_robot_path)) if metadata_robot_path else None)
    if robot_pointcloud_path_arg is not None and robot_pointcloud_path_arg.expanduser().exists():
        robot_pointcloud_path = str(robot_pointcloud_path_arg.expanduser().resolve())
    else:
        robot_pointcloud_path = str(DEFAULT_ROBOT_PC_PATH.expanduser().resolve())
    cprint(
        "[INFO] Student-aligned DP3 inputs: "
        f"obs_pc={obs_object_points + obs_terrain_points + obs_robot_points} "
        "(merged valid ray hits, global FPS); "
        f"cond_pc=object:{cond_object_points}+terrain:{cond_terrain_points}; "
        f"synthetic_robot_pc={robot_total} mode={robot_pointcloud_mode}; "
        "object_condition_source=motion_reference; "
        f"object_condition_timestep_offset={object_condition_timestep_offset}; "
        f"robot_pointcloud_path={robot_pointcloud_path}",
        "cyan",
    )

    run_dir = args.output_dir or (dp3_checkpoint.parent.parent / "eval_rollout")
    run_dir.mkdir(parents=True, exist_ok=True)
    video_dir = run_dir / "videos"

    camera_prefix = '--simulator.config.scene.ego-pointcloud.extrinsics-randomization'
    camera_values = {
        f'{camera_prefix}.enabled': OmegaConf.select(
            cfg, 'camera.extrinsics_randomization.enabled', default=False
        ),
        f'{camera_prefix}.position-noise-range': OmegaConf.select(
            cfg,
            'camera.extrinsics_randomization.position_noise_range',
            default=[0.01, 0.05, 0.01],
        ),
        f'{camera_prefix}.rotation-noise-range': OmegaConf.select(
            cfg,
            'camera.extrinsics_randomization.rotation_noise_range',
            default=[0.05, 0.1, 0.05],
        ),
    }
    for option, value in camera_values.items():
        if option in tyro_args:
            continue
        rendered = (
            str(bool(value))
            if option.endswith('.enabled')
            else repr([float(item) for item in value])
        )
        tyro_args.extend([option, rendered])
    cprint(
        '[INFO] Camera extrinsics config: '
        f'enabled={camera_values[camera_prefix + ".enabled"]}, '
        f'position_range={camera_values[camera_prefix + ".position-noise-range"]}, '
        f'rotation_range={camera_values[camera_prefix + ".rotation-noise-range"]}',
        'cyan',
    )
    config = tyro.cli(AnnotatedExperimentConfig, args=tyro_args, config=TYRO_CONIFG)
    _validate_action_controller(config, use_delta_action)
    logger_cfg = config.logger
    if args.video:
        if args.video_camera_mode == "fixed":
            video_camera = FixedCameraConfig(
                position=_parse_vec3(args.video_camera_position),
                target=_parse_vec3(args.video_camera_target),
            )
            cprint(
                f"[INFO] Video camera: fixed position={video_camera.position}, target={video_camera.target}",
                "cyan",
            )
        else:
            video_camera = CartesianCameraConfig(
                offset=_parse_vec3(args.video_camera_offset),
                target_offset=_parse_vec3(args.video_camera_target_offset),
                smoothing=args.video_camera_smoothing,
                tracking_body_name=args.video_tracking_body,
            )
            cprint(
                "[INFO] Video camera: cartesian tracking "
                f"body={video_camera.tracking_body_name}, offset={video_camera.offset}, "
                f"target_offset={video_camera.target_offset}, smoothing={video_camera.smoothing}",
                "cyan",
            )
        logger_cfg = replace(
            logger_cfg,
            video=replace(
                logger_cfg.video,
                enabled=True,
                interval=args.video_interval,
                continuous=True,
                auto_start=False,
                video_length=args.video_length,
                width=args.video_width,
                height=args.video_height,
                upload_to_wandb=False,
                save_dir=str(video_dir),
                camera=video_camera,
            ),
        )

    config = replace(config, logger=logger_cfg)
    object.__setattr__(config, "use_pc", True)
    object.__setattr__(config.training, "num_envs", args.num_envs)
    object.__setattr__(config.training, "headless", args.headless)
    if args.seed is not None:
        object.__setattr__(config.training, "seed", args.seed)
    object.__setattr__(config.training, "export_onnx", False)
    disabled_randomization_fields: list[str] = []
    if args.randomization_mode == "none":
        object.__setattr__(config, "randomization", RandomizationManagerCfg())
        disabled_randomization_fields = _disable_randomization(config)
    validate_trajectory = (
        args.randomize_trajectory
        if args.validate_trajectory is None
        else args.validate_trajectory
    )
    if args.randomize_trajectory and not validate_trajectory:
        raise ValueError(
            "--randomize-trajectory requires --validate-trajectory so policy "
            "conditions are built from a legal, IK-consistent reference."
        )
    _configure_trajectory_randomization(
        config,
        randomize_trajectory=args.randomize_trajectory,
        validate_trajectory=validate_trajectory,
    )
    if args.no_terminate:
        object.__setattr__(config, "termination", TerminationManagerCfg())
    active_termination_terms = list(config.termination.terms)
    cprint(
        "[INFO] Env config source: explicit experiment preset/CLI args; overrides are "
        f"logger/video, use_pc=True, num_envs={args.num_envs}, headless={args.headless}, "
        f"seed={config.training.seed}, export_onnx=False, randomization_mode={args.randomization_mode}, "
        f"randomize_trajectory={args.randomize_trajectory}, "
        f"validate_trajectory={validate_trajectory}, no_terminate={args.no_terminate}",
        "cyan",
    )
    if disabled_randomization_fields:
        cprint(f"[INFO] Disabled randomization fields: {disabled_randomization_fields}", "cyan")
    cprint(
        "[INFO] Termination terms: " + (", ".join(active_termination_terms) if active_termination_terms else "disabled"),
        "yellow" if args.no_terminate else "cyan",
    )

    env = None
    simulation_app = None
    video_recorder = None
    try:
        _install_isaaclab_51_plane_compat()
        env, device, simulation_app = setup_simulation_environment(config, device=args.device, allow_pc=True)
        if use_delta_action:
            _validate_runtime_delta_contract(env, student_metadata)
        _restore_default_grid_visual()
        _assert_pointcloud_env(env)
        policy.to(device)
        env.reset_all()
        _reset_eval_envs_without_advancing_motion(env)
        _validate_motion_initialization(env)
        eval_motion = _motion_command(env)
        if eval_motion is None:
            raise RuntimeError("DP3 rollout requires the WBT motion_command state.")
        if bool(eval_motion.motion_cfg.randomize_trajectory) != bool(
            args.randomize_trajectory
        ):
            raise RuntimeError(
                "Runtime trajectory-randomization mode differs from the requested "
                f"eval mode: requested={args.randomize_trajectory}, "
                f"runtime={eval_motion.motion_cfg.randomize_trajectory}."
            )
        trajectory_transform_fields = (
            "trajectory_global_rotation_quat",
            "trajectory_global_translation",
            "trajectory_rotation_quat",
            "trajectory_translation",
            "trajectory_root_rotation_quat",
            "trajectory_root_translation",
            "trajectory_ankle_rotation_quat",
            "trajectory_ankle_translation",
        )
        transform_rows = torch.cat(
            [
                getattr(eval_motion, field).reshape(env.num_envs, -1)
                for field in trajectory_transform_fields
            ],
            dim=-1,
        )
        unique_trajectory_transforms = int(
            torch.unique(torch.round(transform_rows * 1.0e6), dim=0).shape[0]
        )
        if (
            args.randomize_trajectory
            and env.num_envs > 1
            and unique_trajectory_transforms <= 1
        ):
            raise RuntimeError(
                "Trajectory-randomized eval produced one shared transform across all "
                "environments; per-env augmented conditions would not be diverse."
            )
        condition_reference_source = (
            "validated_augmented_reference"
            if args.randomize_trajectory
            else "original_reference_motion"
        )
        cprint(
            "[INFO] Eval condition reference: "
            f"source={condition_reference_source}, "
            f"unique_trajectory_transforms={unique_trajectory_transforms}/{env.num_envs}, "
            f"validation_stats={getattr(eval_motion, 'trajectory_validation_stats', {})}",
            "cyan",
        )
        episode_start_steps = eval_motion.time_steps.clone()
        cprint(
            "[INFO] Initial state source: motion/reference; "
            f"time_steps={episode_start_steps.detach().cpu().tolist()}, "
            "start_at_timestep_zero_prob="
            f"{float(eval_motion.motion_cfg.start_at_timestep_zero_prob)}",
            "cyan",
        )

        templates = TemplateLibrary()
        if args.object_pointcloud_path:
            object_mesh_paths = [
                str(path.expanduser().resolve()) for path in args.object_pointcloud_path
            ]
            missing_object_pc = [path for path in object_mesh_paths if not Path(path).is_file()]
            if missing_object_pc:
                raise FileNotFoundError(
                    f"Object point-cloud files do not exist: {missing_object_pc}"
                )
            cprint(
                f"[INFO] Precomputed object point clouds: {object_mesh_paths}",
                "cyan",
            )
        else:
            object_mesh_paths = _object_mesh_paths(env)
            cprint(
                f"[WARN] No precomputed object point cloud passed; using mesh assets: {object_mesh_paths}",
                "yellow",
            )
        video_recorder = getattr(env.simulator, "video_recorder", None)
        if args.video and video_recorder is not None:
            video_recorder.start_recording(episode_id=0)

        n_obs_steps = int(cfg.n_obs_steps)
        n_prio_steps = int(cfg.get("n_prio_steps", n_obs_steps))
        horizon = int(cfg.horizon)
        checkpoint_n_action_steps = int(cfg.n_action_steps)
        n_action_steps = (
            checkpoint_n_action_steps
            if args.execution_action_steps is None
            else int(args.execution_action_steps)
        )
        temporal_stride = int(getattr(cfg.policy, "temporal_stride", 1))
        observation_history_span = (n_obs_steps - 1) * temporal_stride
        if n_action_steps < 1:
            raise ValueError("--execution-action-steps must be positive.")
        if observation_history_span + n_action_steps > horizon:
            raise ValueError(
                "Requested execution chunk exceeds the predicted action horizon: "
                f"start={observation_history_span}, steps={n_action_steps}, horizon={horizon}"
            )
        observation_history_length = observation_history_span + 1
        proprio_history_length = (n_prio_steps - 1) * temporal_stride + 1
        proprio_sample_indices = tuple(range(0, proprio_history_length, temporal_stride))
        observation_sample_indices = tuple(
            range(0, observation_history_length, temporal_stride)
        )
        if len(observation_sample_indices) != n_obs_steps:
            raise RuntimeError(
                "Invalid strided observation layout: "
                f"indices={observation_sample_indices}, n_obs_steps={n_obs_steps}"
            )
        action_dim = int(cfg.policy.shape_meta.action.shape[0])
        cprint(
            f"[INFO] Eval config: n_obs_steps={n_obs_steps}, horizon={horizon}, "
            f"checkpoint_n_action_steps={checkpoint_n_action_steps}, "
            f"execution_n_action_steps={n_action_steps}, temporal_stride={temporal_stride}, "
            f"action_start_index={observation_history_span}, action_dim={action_dim}",
            "cyan",
        )

        first_obs, first_cond, _ = _build_policy_state(
            env,
            cfg,
            templates,
            object_mesh_paths,
            robot_pointcloud_path,
            robot_pointcloud_mode,
            obs_object_points,
            obs_robot_points,
            obs_terrain_points,
            cond_object_points,
            cond_terrain_points,
            object_condition_timestep_offset,
            with_base,
            relative_pose_to_base,
            checkpoint_pc_frame,
            include_vel,
            include_prev,
            episode_start_steps=episode_start_steps,
            build_conditions=False,
        )
        proprio_buffer = first_obs["proprio"].unsqueeze(1).expand(
            -1, proprio_history_length, -1
        ).clone()
        obs_pc_buffer = first_obs["observation_pointcloud"].unsqueeze(1).expand(
            -1, observation_history_length, -1, -1
        ).clone()
        robot_pc_buffer = first_obs["synthetic_robot_pointcloud"].unsqueeze(1).expand(
            -1, observation_history_length, -1, -1
        ).clone()
        motion_step_buffer = eval_motion.time_steps.unsqueeze(1).expand(
            -1, observation_history_length
        ).clone()
        depth_buffer = (
            first_obs["depth_image"].unsqueeze(1).expand(
                -1, observation_history_length, *first_obs["depth_image"].shape[1:]
            ).clone() if "depth_image" in first_obs else None
        )

        ep_ret = torch.zeros(env.num_envs, device=device)
        ep_len = torch.zeros(env.num_envs, device=device)
        finished_ep_returns: list[float] = []
        finished_ep_lengths: list[float] = []
        motion_wrap_resets = 0
        done_resets = 0
        action_chunk = None
        action_chunk_idx = 0
        active_prediction_call_index = -1
        policy_predict_calls = 0
        temporal_trace_rows: list[dict[str, Any]] = []
        benchmark_extra_error_names = (
            "object_translation_error_m",
            "object_height_error_m",
            "object_xy_error_m",
            "object_rotation_error_rad",
            "reference_height_error_m",
            "reference_gravity_z_error",
            "reference_gravity_error",
            "key_body_height_error_max_m",
        )
        benchmark_stability_names = (
            "nan_condition",
            "robot_root_height_m",
            "robot_tilt_rad",
            "action_delta_rms",
            "contact_mismatch_fraction",
            "contact_mismatch_any",
        )
        benchmark_buffers: dict[str, list[np.ndarray]] = {
            name: []
            for name in (
                "reward",
                "done",
                "motion_wrapped",
                "motion_id",
                "source_motion_id",
                "motion_timestep",
                *benchmark_extra_error_names,
                *benchmark_stability_names,
            )
        }
        previous_benchmark_action: torch.Tensor | None = None
        previous_benchmark_action_valid = torch.zeros(
            env.num_envs, dtype=torch.bool, device=device
        )
        motion_contact = getattr(getattr(eval_motion, "motion", None), "contact", None)
        benchmark_contact_available = bool(
            getattr(env.simulator, "use_contact_match", False)
            and isinstance(motion_contact, torch.Tensor)
            and motion_contact.numel() > 0
            and getattr(eval_motion.motion, "contact_part_names", [])
            and getattr(eval_motion.motion, "contact_target_names", [])
        )
        distribution_rows = 0
        distribution_buffers: dict[str, list[np.ndarray]] = {
            "online_proprio": [],
            "online_observation_pointcloud": [],
            "online_synthetic_robot_pointcloud": [],
            "online_action": [],
            "online_action_pred_full": [],
            "reference_motion_condition": [],
            "reference_condition_pointcloud": [],
            "reference_future_motion_condition": [],
            "reference_future_condition_pointcloud": [],
            "motion_timestep": [],
        }

        for step_idx in range(args.num_eval_steps):
            if step_idx % 10 == 0:
                cprint(f"=== Step {step_idx}/{args.num_eval_steps} ===", "blue")

            current_motion_steps = eval_motion.time_steps.clone()
            benchmark_step_metrics: dict[str, torch.Tensor] = {}
            if args.benchmark_raw_npz is not None:
                if all(
                    hasattr(eval_motion, name)
                    for name in (
                        "object_pos_w",
                        "object_quat_w",
                        "simulator_object_pos_w",
                        "simulator_object_quat_w",
                    )
                ) and bool(getattr(getattr(eval_motion, "motion", None), "has_object", False)):
                    benchmark_step_metrics["object_translation_error_m"] = torch.norm(
                        eval_motion.object_pos_w - eval_motion.simulator_object_pos_w,
                        dim=-1,
                    ).reshape(env.num_envs, -1).mean(dim=1)
                    benchmark_step_metrics["object_height_error_m"] = torch.abs(
                        eval_motion.object_pos_w[..., 2] - eval_motion.simulator_object_pos_w[..., 2]
                    ).reshape(env.num_envs, -1).mean(dim=1)
                    benchmark_step_metrics["object_xy_error_m"] = torch.norm(
                        eval_motion.object_pos_w[..., :2] - eval_motion.simulator_object_pos_w[..., :2],
                        dim=-1,
                    ).reshape(env.num_envs, -1).mean(dim=1)
                    benchmark_step_metrics["object_rotation_error_rad"] = quat_error_magnitude(
                        eval_motion.object_quat_w,
                        eval_motion.simulator_object_quat_w,
                    ).reshape(env.num_envs, -1).mean(dim=1)
                if all(
                    hasattr(eval_motion, name)
                    for name in (
                        "ref_pos_w",
                        "robot_ref_pos_w",
                        "body_pos_relative_w",
                        "robot_body_pos_w",
                    )
                ):
                    benchmark_step_metrics["reference_height_error_m"] = torch.abs(
                        eval_motion.ref_pos_w[:, -1] - eval_motion.robot_ref_pos_w[:, -1]
                    )
                    motion_projected_gravity = quat_rotate_inverse(
                        eval_motion.ref_quat_w, gravity_vector(env), w_last=True
                    )
                    robot_projected_gravity = quat_rotate_inverse(
                        eval_motion.robot_ref_quat_w, gravity_vector(env), w_last=True
                    )
                    benchmark_step_metrics["reference_gravity_z_error"] = torch.abs(
                        motion_projected_gravity[:, 2] - robot_projected_gravity[:, 2]
                    )
                    benchmark_step_metrics["reference_gravity_error"] = torch.linalg.vector_norm(
                        motion_projected_gravity - robot_projected_gravity, dim=-1
                    )
                    tracked_names = list(eval_motion.motion_cfg.body_names_to_track)
                    key_names = (
                        "left_ankle_roll_link",
                        "right_ankle_roll_link",
                        "left_wrist_yaw_link",
                        "right_wrist_yaw_link",
                    )
                    key_indices = [
                        tracked_names.index(name) for name in key_names if name in tracked_names
                    ]
                    body_height_errors = torch.abs(
                        eval_motion.body_pos_relative_w[..., -1]
                        - eval_motion.robot_body_pos_w[..., -1]
                    )
                    if key_indices:
                        body_height_errors = body_height_errors[:, key_indices]
                    benchmark_step_metrics["key_body_height_error_max_m"] = (
                        body_height_errors.max(dim=1).values
                    )

                robot_root_pos = eval_motion.robot_root_pos_w
                robot_root_quat = eval_motion.robot_root_quat_w
                origins = _env_origins(env)
                root_height = robot_root_pos[:, 2]
                if origins is not None:
                    root_height = root_height - origins[:, 2]
                benchmark_step_metrics["robot_root_height_m"] = root_height
                robot_root_projected_gravity = quat_rotate_inverse(
                    robot_root_quat, gravity_vector(env), w_last=True
                )
                benchmark_step_metrics["robot_tilt_rad"] = torch.acos(
                    torch.clamp(-robot_root_projected_gravity[:, 2], -1.0, 1.0)
                )

                finite_tensors = [
                    robot_root_pos,
                    robot_root_quat,
                    eval_motion.robot_joint_pos,
                    eval_motion.robot_joint_vel,
                    eval_motion.robot_body_pos_w,
                    eval_motion.robot_body_quat_w,
                ]
                if bool(getattr(getattr(eval_motion, "motion", None), "has_object", False)):
                    object_states = env.simulator.all_root_states[
                        eval_motion.object_indices_in_simulator
                    ].reshape(env.num_envs, -1, 13)
                    finite_tensors.extend(
                        [
                            eval_motion.simulator_object_pos_w,
                            eval_motion.simulator_object_quat_w,
                            object_states,
                        ]
                    )
                finite_state = torch.ones(env.num_envs, dtype=torch.bool, device=device)
                for value in finite_tensors:
                    finite_state &= torch.isfinite(value).reshape(env.num_envs, -1).all(dim=1)
                benchmark_step_metrics["nan_condition"] = ~finite_state

                contact_fraction = compute_contact_mismatch(
                    env,
                    force_threshold=args.benchmark_contact_force_threshold,
                )
                benchmark_step_metrics["contact_mismatch_fraction"] = contact_fraction
                benchmark_step_metrics["contact_mismatch_any"] = contact_fraction > 0.0
            needs_policy = (
                action_chunk is None
                or action_chunk_idx >= int(action_chunk.shape[1])
            )
            current_obs, current_cond, current_future_cond = _build_policy_state(
                env,
                cfg,
                templates,
                object_mesh_paths,
                robot_pointcloud_path,
                robot_pointcloud_mode,
                obs_object_points,
                obs_robot_points,
                obs_terrain_points,
                cond_object_points,
                cond_terrain_points,
                object_condition_timestep_offset,
                with_base,
                relative_pose_to_base,
                checkpoint_pc_frame,
                include_vel,
                include_prev,
                episode_start_steps=episode_start_steps,
                build_conditions=needs_policy,
            )
            proprio_buffer = torch.cat(
                [proprio_buffer[:, 1:], current_obs["proprio"].unsqueeze(1)], dim=1
            )
            obs_pc_buffer = torch.cat(
                [obs_pc_buffer[:, 1:], current_obs["observation_pointcloud"].unsqueeze(1)],
                dim=1,
            )
            robot_pc_buffer = torch.cat(
                [robot_pc_buffer[:, 1:], current_obs["synthetic_robot_pointcloud"].unsqueeze(1)],
                dim=1,
            )
            motion_step_buffer = torch.cat(
                [motion_step_buffer[:, 1:], current_motion_steps.unsqueeze(1)],
                dim=1,
            )

            condition_steps_for_trace = None
            if depth_buffer is not None:
                depth_buffer = torch.cat([depth_buffer[:, 1:], current_obs["depth_image"].unsqueeze(1)], dim=1)
            condition_object_steps_for_trace = None
            future_steps_for_trace = None
            future_object_steps_for_trace = None

            if needs_policy:
                policy_obs = {
                    "proprio": proprio_buffer[:, proprio_sample_indices],
                    "observation_pointcloud": obs_pc_buffer[
                        :, observation_sample_indices
                    ],
                    "synthetic_robot_pointcloud": robot_pc_buffer[
                        :, observation_sample_indices
                    ],
                }
                if depth_buffer is not None:
                    policy_obs["depth_image"] = depth_buffer[:, observation_sample_indices]
                policy_cond = {
                    "motion_condition": current_cond["motion_condition"],
                    "condition_pointcloud": current_cond["condition_pointcloud"],
                }
                if current_future_cond is not None:
                    future_cond = current_future_cond
                else:
                    future_cond = None
                with torch.no_grad():
                    result = policy.predict_action(policy_obs, policy_cond, future_cond)
                active_prediction_call_index = policy_predict_calls
                policy_predict_calls += 1
                if args.execution_action_steps is None:
                    action_chunk = result["action"]
                else:
                    action_chunk = result["action_pred"][
                        :,
                        policy.prediction_start_index : policy.prediction_start_index + n_action_steps,
                    ]
                if int(action_chunk.shape[1]) != n_action_steps:
                    raise RuntimeError(
                        "Policy returned an unexpected action chunk length: "
                        f"{int(action_chunk.shape[1])} != configured {n_action_steps}"
                    )
                action_chunk_idx = 0

                motion_start_steps = eval_motion.motion.motion_start_idx[
                    eval_motion.motion_ids
                ]
                motion_start_steps = torch.maximum(
                    motion_start_steps,
                    episode_start_steps.to(
                        device=device,
                        dtype=current_motion_steps.dtype,
                    ),
                )
                motion_end_steps = (
                    eval_motion.motion.motion_end_idx[eval_motion.motion_ids] - 1
                )
                condition_start_steps = (
                    current_motion_steps - observation_history_span
                )
                condition_steps_for_trace = torch.stack(
                    [
                        torch.minimum(
                            torch.maximum(
                                condition_start_steps + offset,
                                motion_start_steps,
                            ),
                            motion_end_steps,
                        )
                        for offset in range(horizon)
                    ],
                    dim=1,
                )
                condition_object_steps_for_trace = torch.minimum(
                    condition_steps_for_trace + object_condition_timestep_offset,
                    motion_end_steps.unsqueeze(1),
                )
                future_offsets = [
                    int(value)
                    for value in (
                        getattr(cfg.policy, "future_cond_offsets", []) or []
                    )
                ]
                if future_offsets:
                    future_steps_for_trace = torch.stack(
                        [
                            torch.minimum(
                                torch.maximum(
                                    condition_start_steps + offset,
                                    motion_start_steps,
                                ),
                                motion_end_steps,
                            )
                            for offset in future_offsets
                        ],
                        dim=1,
                    )
                    future_object_steps_for_trace = torch.minimum(
                        future_steps_for_trace + object_condition_timestep_offset,
                        motion_end_steps.unsqueeze(1),
                    )

                if (
                    args.distribution_dump_npz is not None
                    and distribution_rows < args.distribution_dump_max_samples
                ):
                    keep = min(
                        int(env.num_envs),
                        args.distribution_dump_max_samples - distribution_rows,
                    )

                    def append_tensor(name: str, value: torch.Tensor) -> None:
                        distribution_buffers[name].append(
                            value[:keep].detach().to(device="cpu", dtype=torch.float32).numpy()
                        )

                    append_tensor("online_proprio", policy_obs["proprio"])
                    append_tensor(
                        "online_observation_pointcloud",
                        policy_obs["observation_pointcloud"],
                    )
                    append_tensor(
                        "online_synthetic_robot_pointcloud",
                        policy_obs["synthetic_robot_pointcloud"],
                    )
                    append_tensor("online_action", result["action"][:, 0])
                    append_tensor("online_action_pred_full", result["action_pred"])
                    append_tensor("reference_motion_condition", policy_cond["motion_condition"])
                    append_tensor(
                        "reference_condition_pointcloud",
                        policy_cond["condition_pointcloud"],
                    )
                    if future_cond is not None:
                        append_tensor(
                            "reference_future_motion_condition",
                            future_cond["motion_condition"],
                        )
                        append_tensor(
                            "reference_future_condition_pointcloud",
                            future_cond["condition_pointcloud"],
                        )
                    distribution_buffers["motion_timestep"].append(
                        eval_motion.time_steps[:keep].detach().cpu().numpy().copy()
                    )
                    distribution_rows += keep

            executed_chunk_slot = action_chunk_idx
            actions = action_chunk[:, executed_chunk_slot]
            action_chunk_idx += 1
            if actions.shape[-1] != env.dim_actions:
                raise RuntimeError(
                    f"DP3 action dim {actions.shape[-1]} does not match env.dim_actions {env.dim_actions}."
                )
            if args.benchmark_raw_npz is not None:
                action_flat = actions.reshape(env.num_envs, -1)
                finite_action = torch.isfinite(action_flat).all(dim=1)
                benchmark_step_metrics["nan_condition"] |= ~finite_action
                if previous_benchmark_action is None:
                    previous_benchmark_action = torch.zeros_like(action_flat)
                action_delta = action_flat - previous_benchmark_action
                action_delta_rms = torch.sqrt(torch.mean(torch.square(action_delta), dim=1))
                benchmark_step_metrics["action_delta_rms"] = torch.where(
                    previous_benchmark_action_valid,
                    action_delta_rms,
                    torch.full_like(action_delta_rms, float("nan")),
                )
                previous_benchmark_action.copy_(action_flat)
                previous_benchmark_action_valid.fill_(True)

            if (
                args.temporal_trace_json is not None
                and len(temporal_trace_rows) < args.temporal_trace_max_steps
            ):
                selected_motion_steps = motion_step_buffer[
                    :, observation_sample_indices
                ]
                trace_row: dict[str, Any] = {
                    "env_step_before_action": step_idx,
                    "predict_called": bool(needs_policy),
                    "prediction_call_index": active_prediction_call_index,
                    "motion_timestep": current_motion_steps.detach().cpu().tolist(),
                    "observation_timesteps": (
                        selected_motion_steps.detach().cpu().tolist()
                    ),
                    "executed_chunk_slot": executed_chunk_slot,
                    "executed_action_pred_index": (
                        policy.prediction_start_index + executed_chunk_slot
                    ),
                }
                if needs_policy:
                    trace_row.update(
                        {
                            "condition_timesteps": (
                                condition_steps_for_trace.detach().cpu().tolist()
                            ),
                            "condition_object_timesteps": (
                                condition_object_steps_for_trace.detach()
                                .cpu()
                                .tolist()
                            ),
                            "future_condition_timesteps": (
                                future_steps_for_trace.detach().cpu().tolist()
                                if future_steps_for_trace is not None
                                else []
                            ),
                            "future_condition_object_timesteps": (
                                future_object_steps_for_trace.detach()
                                .cpu()
                                .tolist()
                                if future_object_steps_for_trace is not None
                                else []
                            ),
                        }
                    )
                temporal_trace_rows.append(trace_row)

            pre_step_motion_steps = eval_motion.time_steps.clone()
            pre_step_motion_ids = eval_motion.motion_ids.clone()
            obs_dict, rewards, dones, extras = env.step({"actions": actions})
            del obs_dict
            ep_ret += rewards
            ep_len += 1

            done_reset = dones.bool()
            motion_wrapped = (
                (eval_motion.time_steps < pre_step_motion_steps)
                | (eval_motion.motion_ids != pre_step_motion_ids)
            )
            if args.benchmark_raw_npz is not None:
                source_motion_ids = getattr(eval_motion, "fixed_motion_ids", pre_step_motion_ids)
                if not isinstance(source_motion_ids, torch.Tensor):
                    source_motion_ids = pre_step_motion_ids

                def append_benchmark(name: str, value: torch.Tensor) -> None:
                    benchmark_buffers[name].append(value.detach().cpu().numpy().copy())

                append_benchmark("reward", rewards.reshape(-1).to(torch.float32))
                append_benchmark("done", dones.reshape(-1).bool())
                append_benchmark("motion_wrapped", motion_wrapped.reshape(-1).bool())
                append_benchmark("motion_id", pre_step_motion_ids.reshape(-1).to(torch.int64))
                append_benchmark("source_motion_id", source_motion_ids.reshape(-1).to(torch.int64))
                append_benchmark("motion_timestep", pre_step_motion_steps.reshape(-1).to(torch.int64))
                for metric_name in (
                    *benchmark_extra_error_names,
                    *benchmark_stability_names,
                ):
                    metric_value = benchmark_step_metrics.get(metric_name)
                    if metric_value is None:
                        metric_value = torch.full(
                            (env.num_envs,),
                            float("nan"),
                            device=device,
                            dtype=torch.float32,
                        )
                    if metric_name in {"nan_condition", "contact_mismatch_any"}:
                        append_benchmark(metric_name, metric_value.bool())
                    else:
                        append_benchmark(metric_name, metric_value.to(torch.float32))
            new_rollout = done_reset | motion_wrapped
            if args.benchmark_raw_npz is not None and torch.any(new_rollout):
                previous_benchmark_action_valid[new_rollout] = False
            motion_wrap_resets += int(torch.count_nonzero(motion_wrapped & ~done_reset).item())
            done_resets += int(torch.count_nonzero(done_reset).item())
            if torch.any(new_rollout):
                finished_ep_returns.extend(
                    ep_ret[new_rollout].detach().cpu().numpy().tolist()
                )
                finished_ep_lengths.extend(
                    ep_len[new_rollout].detach().cpu().numpy().tolist()
                )
                ep_ret[new_rollout] = 0.0
                ep_len[new_rollout] = 0.0
                action_chunk = None
                reset_env_ids = torch.nonzero(new_rollout, as_tuple=False).flatten()
                episode_start_steps[reset_env_ids] = eval_motion.time_steps[reset_env_ids]
                reasons: list[str] = []
                if torch.any(motion_wrapped):
                    reasons.append("motion_wrap")
                if torch.any(done_reset):
                    reasons.append("done")
                cprint(
                    "[INFO] Starting new student rollout: "
                    f"env_ids={reset_env_ids.detach().cpu().tolist()}, "
                    f"reason={'+'.join(reasons)}, "
                    f"motion_timestep={eval_motion.time_steps[reset_env_ids].detach().cpu().tolist()}; "
                    "clearing action chunk and observation histories.",
                    "cyan",
                )
                reset_obs, _, _ = _build_policy_state(
                    env,
                    cfg,
                    templates,
                    object_mesh_paths,
                    robot_pointcloud_path,
                    robot_pointcloud_mode,
                    obs_object_points,
                    obs_robot_points,
                    obs_terrain_points,
                    cond_object_points,
                    cond_terrain_points,
                    object_condition_timestep_offset,
                    with_base,
                    relative_pose_to_base,
                    checkpoint_pc_frame,
                    include_vel,
                    include_prev,
                    episode_start_steps=episode_start_steps,
                    build_conditions=False,
                )
                proprio_buffer[new_rollout] = reset_obs["proprio"][new_rollout].unsqueeze(1).expand(
                    -1, proprio_history_length, -1
                )
                if depth_buffer is not None:
                    reset_depth = reset_obs["depth_image"][new_rollout]
                    depth_buffer[new_rollout] = reset_depth.unsqueeze(1).expand(
                        -1, observation_history_length, *reset_depth.shape[1:]
                    )
                obs_pc_buffer[new_rollout] = reset_obs["observation_pointcloud"][new_rollout].unsqueeze(1).expand(
                    -1, observation_history_length, -1, -1
                )
                robot_pc_buffer[new_rollout] = reset_obs["synthetic_robot_pointcloud"][new_rollout].unsqueeze(1).expand(
                    -1, observation_history_length, -1, -1
                )
                motion_step_buffer[new_rollout] = eval_motion.time_steps[
                    new_rollout
                ].unsqueeze(1).expand(-1, observation_history_length)

        metrics = {
            "checkpoint": str(dp3_checkpoint),
            "num_envs": int(env.num_envs),
            "num_eval_steps": int(args.num_eval_steps),
            "policy_predict_calls": policy_predict_calls,
            "checkpoint_n_action_steps": checkpoint_n_action_steps,
            "execution_n_action_steps": n_action_steps,
            "n_obs_steps": n_obs_steps,
            "n_prio_steps": n_prio_steps,
            "horizon": horizon,
            "temporal_stride": temporal_stride,
            "action_start_index": observation_history_span,
            "finished_episodes": len(finished_ep_returns),
            "motion_wrap_resets": motion_wrap_resets,
            "done_resets": done_resets,
            "mean_reward": float(np.mean(finished_ep_returns)) if finished_ep_returns else 0.0,
            "mean_ep_length": float(np.mean(finished_ep_lengths)) if finished_ep_lengths else 0.0,
            "max_ep_length": float(np.max(finished_ep_lengths)) if finished_ep_lengths else 0.0,
            "min_ep_length": float(np.min(finished_ep_lengths)) if finished_ep_lengths else 0.0,
            "live_mean_reward": float(ep_ret.mean().item()),
            "live_mean_ep_length": float(ep_len.float().mean().item()),
            "video_dir": str(video_dir) if args.video else None,
            "student_data_tar": str(student_data_tar) if student_data_tar is not None else None,
            "use_delta_action": use_delta_action,
            "action_type": expected_action_type,
            "include_vel": include_vel,
            "include_prev": include_prev,
            "proprio_dim": configured_proprio_dim,
            "with_base": with_base,
            "relative_pose_to_base": relative_pose_to_base,
            "condition_pointcloud_frame": condition_pointcloud_frame,
            "motion_condition_remaining_frame": motion_remaining_frame,
            "object_condition_source": "motion_reference",
            "object_condition_timestep_offset": object_condition_timestep_offset,
            "obs_point_budget_components": {
                "object": obs_object_points,
                "terrain": obs_terrain_points,
                "robot": obs_robot_points,
            },
            "obs_point_sampling": "merged_valid_hits_fps",
            "cond_point_counts": {
                "object": cond_object_points,
                "terrain": cond_terrain_points,
            },
            "robot_pointcloud_mode": robot_pointcloud_mode,
            "randomization_mode": args.randomization_mode,
            "randomize_trajectory": bool(args.randomize_trajectory),
            "validate_trajectory": bool(validate_trajectory),
            "condition_reference_source": condition_reference_source,
            "unique_trajectory_transforms": unique_trajectory_transforms,
            "trajectory_validation_stats": dict(
                getattr(eval_motion, "trajectory_validation_stats", {})
            ),
            "termination_disabled": bool(args.no_terminate),
            "termination_terms": active_termination_terms,
        }
        cprint("==== OHM DP3 Rollout Evaluation Results ====", "magenta")
        cprint(json.dumps(metrics, indent=2), "magenta")
        metrics_path = args.metrics_json or (run_dir / "metrics.json")
        metrics_path.parent.mkdir(parents=True, exist_ok=True)
        metrics_path.write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
        if args.temporal_trace_json is not None:
            trace_path = args.temporal_trace_json.expanduser()
            trace_path.parent.mkdir(parents=True, exist_ok=True)
            trace_payload = {
                "format": "ohm.dp3_eval_temporal_trace.v1",
                "checkpoint": str(dp3_checkpoint),
                "num_envs": int(env.num_envs),
                "num_eval_steps": int(args.num_eval_steps),
                "policy_predict_calls": policy_predict_calls,
                "n_obs_steps": n_obs_steps,
                "n_prio_steps": n_prio_steps,
                "horizon": horizon,
                "checkpoint_n_action_steps": checkpoint_n_action_steps,
                "execution_n_action_steps": n_action_steps,
                "temporal_stride": temporal_stride,
                "observation_sample_indices": list(observation_sample_indices),
                "action_start_index": observation_history_span,
                "future_cond_offsets": [
                    int(value)
                    for value in (
                        getattr(cfg.policy, "future_cond_offsets", []) or []
                    )
                ],
                "object_condition_timestep_offset": (
                    object_condition_timestep_offset
                ),
                "trace_rows": temporal_trace_rows,
            }
            trace_path.write_text(
                json.dumps(trace_payload, indent=2) + "\n",
                encoding="utf-8",
            )
            metrics["temporal_trace_json"] = str(trace_path)
            metrics["temporal_trace_rows"] = len(temporal_trace_rows)
            metrics_path.write_text(
                json.dumps(metrics, indent=2) + "\n",
                encoding="utf-8",
            )
            cprint(
                f"[INFO] Temporal trace written to {trace_path}: "
                f"{policy_predict_calls} batched policy calls over "
                f"{args.num_eval_steps} env steps.",
                "green",
            )
        if args.benchmark_raw_npz is not None:
            raw_path = args.benchmark_raw_npz.expanduser()
            raw_path.parent.mkdir(parents=True, exist_ok=True)
            raw_arrays = {
                name: np.stack(rows, axis=0)
                for name, rows in benchmark_buffers.items()
                if rows
            }
            raw_metadata = {
                "format": "ohm.dp3_benchmark_raw.v2",
                "checkpoint": str(dp3_checkpoint),
                "num_envs": int(env.num_envs),
                "num_eval_steps": int(args.num_eval_steps),
                "seed": args.seed,
                "state_error_timing": "before_action",
                "reward_and_boundary_timing": "after_action",
                "rotation_error_unit": "radian",
                "termination_disabled": bool(args.no_terminate),
                "randomization_mode": args.randomization_mode,
                "randomize_trajectory": bool(args.randomize_trajectory),
                "validate_trajectory": bool(validate_trajectory),
                "contact_mismatch_available": benchmark_contact_available,
                "contact_force_threshold_n": args.benchmark_contact_force_threshold,
                "contact_reference_source": "final_per_env_motion_command",
                "stability_signal_frame": "env_local_for_height_world_for_velocity",
                "arrays": sorted(raw_arrays),
            }
            raw_arrays["metadata_json"] = np.asarray(json.dumps(raw_metadata))
            np.savez_compressed(raw_path, **raw_arrays)
            metrics["benchmark_raw_npz"] = str(raw_path)
            metrics["benchmark_raw_format"] = raw_metadata["format"]
            metrics["benchmark_contact_mismatch_available"] = raw_metadata[
                "contact_mismatch_available"
            ]
            metrics_path.write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
            cprint(
                f"[INFO] Benchmark raw trace written to {raw_path} "
                f"({args.num_eval_steps} steps x {env.num_envs} envs)",
                "green",
            )
        if args.distribution_dump_npz is not None:
            if distribution_rows == 0:
                raise RuntimeError(
                    "Distribution dump was requested, but no policy calls were captured."
                )
            dump_path = args.distribution_dump_npz.expanduser()
            dump_path.parent.mkdir(parents=True, exist_ok=True)
            dump_arrays = {
                name: np.concatenate(chunks, axis=0)
                for name, chunks in distribution_buffers.items()
                if chunks
            }
            dump_metadata = {
                "format": "ohm.dp3_online_distribution.v1",
                "checkpoint": str(dp3_checkpoint),
                "student_data_tar": (
                    str(student_data_tar) if student_data_tar is not None else None
                ),
                "action_type": expected_action_type,
                "condition_source": condition_reference_source,
                "randomize_trajectory": bool(args.randomize_trajectory),
                "validate_trajectory": bool(validate_trajectory),
                "unique_trajectory_transforms": unique_trajectory_transforms,
                "object_condition_timestep_offset": object_condition_timestep_offset,
                "future_cond_offsets": [
                    int(value) for value in (getattr(cfg.policy, "future_cond_offsets", []) or [])
                ],
                "num_captured_samples": distribution_rows,
                "num_envs": int(env.num_envs),
                "seed": args.seed,
            }
            dump_arrays["metadata_json"] = np.asarray(json.dumps(dump_metadata))
            np.savez_compressed(dump_path, **dump_arrays)
            metrics["distribution_dump_npz"] = str(dump_path)
            metrics["distribution_dump_samples"] = distribution_rows
            metrics_path.write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
            cprint(
                f"[INFO] Distribution samples written to {dump_path} "
                f"({distribution_rows} env-policy rows)",
                "green",
            )
    except BaseException as exc:
        import traceback

        cprint(
            f"[EVAL ERROR] {type(exc).__name__}: {exc!r}\n{traceback.format_exc()}",
            "red",
        )
        raise
    finally:
        if video_recorder is not None:
            video_recorder.cleanup()
        if simulation_app is not None:
            close_simulation_app(simulation_app)


if __name__ == "__main__":
    main()
