#!/usr/bin/env python3
"""Self-contained OHM DP3 benchmark with GPU workers and offline recompute.

The simulator and student policy run directly inside ``benchmark_worker``.
No shell script or external evaluator process is invoked.


0python benchmark/benchmark_dp3.py run \
  --manifest benchmark/benchmark_dagger_all_obj_V2_manifest.json \
  --output-dir results/benchmark/student/all_obj_V2_20261029 \
  --gpus 5,6 --num-workers 2 \
  --video --video-length 500 --video-interval 1
  
/root/.holosoma_deps/miniconda3/envs/hssim/bin/python \
  benchmark/benchmark_dp3.py recompute \
  --input benchmark/test_runs/manifest_full_20260831/benchmark_results.json \
  --output benchmark/test_runs/manifest_full_20260831/recomputed_default.json

"""

from __future__ import annotations

import argparse
import glob
import json
import multiprocessing
import os
import random
import sys
import tarfile
import termios
import time
import traceback
from dataclasses import asdict, dataclass, fields, is_dataclass, replace
from pathlib import Path
from queue import Empty
from typing import Any

import dill
import hydra
import numpy as np
import torch
import tyro
from loguru import logger
from omegaconf import OmegaConf
from termcolor import cprint

PROJECT_ROOT = Path(__file__).resolve().parents[1]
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
from ohm.rl.utils.rotations import (
    quat_apply_xyzw,
    quat_error_magnitude,
    quat_rotate_inverse,
)
from ohm.rl.utils.sim_utils import close_simulation_app, setup_simulation_environment
from ohm.rl.utils.tyro_utils import TYRO_CONIFG


DEFAULT_ROBOT_PC_PATH = Path("assets/robots/g1/main_mesh_collision_halfspherehand.urdf")


OmegaConf.register_new_resolver("eval", eval, replace=True)


@dataclass
class _TerminalSnapshot:
    fd: int
    attributes: list[Any]


def _capture_terminal_state(fd: int | None = None) -> _TerminalSnapshot | None:
    """Duplicate a TTY fd and remember its exact pre-benchmark attributes."""
    candidates: list[int] = []
    if fd is not None:
        candidates.append(fd)
    else:
        for stream in (sys.stdin, sys.stdout, sys.stderr):
            try:
                candidates.append(stream.fileno())
            except (AttributeError, OSError, ValueError):
                continue
    for candidate in candidates:
        try:
            if not os.isatty(candidate):
                continue
            duplicate = os.dup(candidate)
            try:
                return _TerminalSnapshot(duplicate, termios.tcgetattr(duplicate))
            except BaseException:
                os.close(duplicate)
        except (OSError, termios.error):
            continue
    return None


def _restore_terminal_state(snapshot: _TerminalSnapshot | None) -> None:
    """Restore a captured TTY without hiding the benchmark's real exit status."""
    if snapshot is None:
        return
    try:
        termios.tcsetattr(snapshot.fd, termios.TCSANOW, snapshot.attributes)
    except (OSError, termios.error) as error:
        print(f"[WARN] Failed to restore terminal state: {error}", file=sys.stderr)
    finally:
        try:
            os.close(snapshot.fd)
        except OSError:
            pass


def _parse_bool(value: str | bool) -> bool:
    if isinstance(value, bool):
        return value
    normalized = value.strip().lower()
    if normalized in {"1", "true", "yes", "y", "on"}:
        return True
    if normalized in {"0", "false", "no", "n", "off"}:
        return False
    raise argparse.ArgumentTypeError(f"Expected a boolean value, got {value!r}")


def _reference_robot_tilt_error_rad(
    reference_root_quat: torch.Tensor,
    robot_root_quat: torch.Tensor,
) -> torch.Tensor:
    """Return the angle between reference and robot root up axes.

    This is the swing/tilt part of root rotation error: a pure heading (yaw)
    difference leaves both up axes unchanged and therefore does not look like a
    fall.
    """
    root_up_b = torch.zeros_like(robot_root_quat[..., :3])
    root_up_b[..., 2] = 1.0
    reference_root_up_w = quat_apply_xyzw(reference_root_quat, root_up_b)
    robot_root_up_w = quat_apply_xyzw(robot_root_quat, root_up_b)
    return torch.acos(
        torch.clamp(
            torch.sum(reference_root_up_w * robot_root_up_w, dim=-1),
            -1.0,
            1.0,
        )
    )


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
            # Shared offline BC records multiple globbed shard families.
            matches = (
                [Path(match) for match in sorted(glob.glob(str(candidate)))]
                if glob.has_magic(str(candidate)) else [candidate]
            )
            for match in matches:
                key = str(match)
                if key not in seen:
                    expanded.append(match)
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


def _resolve_pc_frame_contract(
    cfg: Any,
    student_metadata: dict[str, Any],
) -> tuple[str, str]:
    """Resolve the shared point-cloud frame independently of pose features."""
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
            f"checkpoint={checkpoint_pc_frame!r}, "
            f"processed_dataset={dataset_pc_frame!r}."
        )

    expected_coordinate_frame = (
        "torso" if checkpoint_pc_frame == "base" else "ego_camera"
    )
    condition_coordinate_frame = student_metadata.get(
        "condition_pointcloud_coordinate_frame",
        "ego_camera",
    )
    if condition_coordinate_frame != expected_coordinate_frame:
        raise ValueError(
            "Processed condition-pointcloud frame does not match PC_FRAME: "
            f"pc_frame={checkpoint_pc_frame!r} expects "
            f"{expected_coordinate_frame!r}, processed_dataset="
            f"{condition_coordinate_frame!r}."
        )
    return str(checkpoint_pc_frame), str(condition_coordinate_frame)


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

    if hasattr(env, "_benchmark_pc_dir"):
        idx = getattr(env, "_benchmark_pc_index", 0)
        env._benchmark_pc_index = idx + 1
        if idx in (0, 30, 90, 150, 220, 300):
            audit = {k: _tensor_to_numpy(camera_obs[k][:2]) for k in
                     ("depth", "intrinsics", "segmentation_labels", "depth_valid")
                     if isinstance(camera_obs.get(k), torch.Tensor)}
            if bool(getattr(getattr(motion, "motion", None), "has_object", False)):
                obj = motion.simulator_object_pos_w.reshape(env.num_envs, -1, 3)[:, 0]
                audit["object_local"] = _tensor_to_numpy(_localized_position(obj, _env_origins(env))[:2])
                audit["object_xyzw"] = _tensor_to_numpy(motion.simulator_object_quat_w.reshape(env.num_envs, -1, 4)[:2, 0])
            np.savez_compressed(env._benchmark_pc_dir / f"pc_{idx:04d}.npz",
                                pc=_tensor_to_numpy(obs_pc[:2]), pose=_tensor_to_numpy(camera_pose[:2]), **audit)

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

    use_robot_pc = (
        bool(getattr(cfg.policy, "use_observation_pointcloud", True))
        and bool(getattr(cfg.policy, "use_synthetic_robot_pointcloud", True))
        and "synthetic_robot_pointcloud" in cfg.policy.shape_meta.obs
    )
    # Retain a zero-width history placeholder for legacy rollout plumbing;
    # DP3 drops this disabled source before normalization.
    robot_pc = np.zeros((env.num_envs, 0, 3), dtype=np.float32)
    if use_robot_pc:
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
    # present in historical tracked-body arrays. Recover its live mount from
    # the shared torso, matching collection, DAgger, and eval_distill.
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
                "present in both simulator body_names and motion tracked_body_names."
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
                # PC_FRAME alone selects point-cloud coordinates. The object
                # pose and the expressing torso/camera are both sampled at
                # object_steps, so every future slot is time-aligned.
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

        # Isaac Sim 4.5 can hang constructing the URDF importer GUI StringField
        # in headless benchmark workers. Native importer and Python commands
        # still load; omit only the interactive extension lifecycle.
        if config.training.headless:
            from omni.ext._impl import _internal
            original_startup = _internal.ExtensionModules._startup_ext
            if not getattr(original_startup, "_ohm_headless_urdf", False):
                def startup_without_urdf_gui(self, ext_class, module_name, path):
                    if (ext_class.__module__ == "isaacsim.asset.importer.urdf.scripts.extension"
                            and "IsaacSim-4.5" in str(path)):
                        logger.info("Headless benchmark: skipping URDF importer GUI only")
                        return
                    return original_startup(self, ext_class, module_name, path)
                startup_without_urdf_gui._ohm_headless_urdf = True
                _internal.ExtensionModules._startup_ext = startup_without_urdf_gui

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
    try:
        # Isaac Sim 4.5+ (including the superman hssim environment).
        from isaacsim.core.utils.stage import get_current_stage
    except ImportError:
        try:
            # Older standalone Isaac Sim packages.
            from omni.isaac.core.utils.stage import get_current_stage
        except ImportError:
            # IsaacLab releases that re-export the helper.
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


def _parse_eval_args(argv: list[str] | None = None) -> tuple[argparse.Namespace, list[str]]:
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
    parser.add_argument("--augmented-reference-npz", type=Path, default=None)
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


@torch.no_grad()
def _run_eval(argv: list[str]) -> dict[str, Any]:
    init_eval_logging()
    args, tyro_args = _parse_eval_args(argv)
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
    # Online DAgger checkpoints can have no offline dataset. Use their saved
    # schema only in that case; keep dataset/checkpoint mismatch checks otherwise.
    if student_data_tar is None:
        for key in (
            "include_vel", "include_prev",
            "base_frame_convention", "base_body_name",
            "pc_frame", "condition_pointcloud_coordinate_frame",
            "motion_condition_remaining_coordinate_frame", "with_base",
            "relative_pose_to_base", "use_delta_action", "use_joints_condition",
            "joints_relative_base", "joints_condition_mode",
            "condition_rotation_anchor", "actual_condition_timestep_offset",
            "object_condition_frame_timestep_offset",
        ):
            value = OmegaConf.select(cfg, key)
            if value is None:
                value = OmegaConf.select(cfg, "task." + key)
            if value is not None:
                student_metadata.setdefault(key, value)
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
    checkpoint_pc_frame, condition_pointcloud_frame = _resolve_pc_frame_contract(
        cfg,
        student_metadata,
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
    training_motion_condition_source = str(
        student_metadata.get("motion_condition_source", "unspecified")
    )
    eval_motion_condition_source = (
        "validated_reference_base_joint_pos_joint_vel"
        if use_joints_condition
        else "motion_reference_body_trajectory"
    )
    if use_joints_condition and training_motion_condition_source.startswith("actual_"):
        cprint(
            "[WARN] Joint-condition source shift: the processed training data uses "
            f"{training_motion_condition_source!r}, while causal closed-loop evaluation "
            f"uses {eval_motion_condition_source!r}. Future actual q/qdot is unavailable "
            "at deployment time; this benchmark therefore measures reference-conditioned "
            "deployment, not hindsight-input reconstruction.",
            "yellow",
        )
    if relative_pose_to_base and not use_joints_condition and motion_remaining_frame != "torso":
        raise ValueError(
            "relative_pose_to_base=True requires all non-base motion-condition "
            "targets in torso, but the remaining tracked-body positions "
            f"use {motion_remaining_frame!r}. Reprocess and retrain."
        )
    task_cfg = getattr(cfg, "task", None)
    checkpoint_use_d435_camera = OmegaConf.select(cfg, "camera.use_d435_camera")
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
        f"pc_frame={checkpoint_pc_frame}, "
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

    config = tyro.cli(AnnotatedExperimentConfig, args=tyro_args, config=TYRO_CONIFG)
    # Camera geometry and robot-mesh visibility are student input contracts.
    # The benchmark worker preset defaults to the legacy camera, so restore the
    # profile used by the checkpoint before constructing the point-cloud env.
    simulator_cfg = config.simulator.config
    scene_cfg = simulator_cfg.scene
    ego_cfg = scene_cfg.ego_pointcloud
    aligned_ego_cfg = replace(
        ego_cfg,
        use_d435_camera=(
            bool(checkpoint_use_d435_camera)
            if checkpoint_use_d435_camera is not None
            else bool(ego_cfg.use_d435_camera)
        ),
        include_robot_all=bool(
            student_metadata.get("include_robot_all", ego_cfg.include_robot_all)
        ),
        include_hands=bool(
            student_metadata.get("include_hands", ego_cfg.include_hands)
        ),
        include_foots=bool(
            student_metadata.get("include_foots", ego_cfg.include_foots)
        ),
    )
    config = replace(
        config,
        simulator=replace(
            config.simulator,
            config=replace(
                simulator_cfg,
                scene=replace(scene_cfg, ego_pointcloud=aligned_ego_cfg),
            ),
        ),
    )
    cprint(
        "[INFO] Student camera contract: "
        f"use_d435_camera={aligned_ego_cfg.use_d435_camera}, "
        f"include_robot_all={aligned_ego_cfg.include_robot_all}, "
        f"include_hands={aligned_ego_cfg.include_hands}, "
        f"include_foots={aligned_ego_cfg.include_foots}",
        "cyan",
    )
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
        # Opt-in geometry audit. Read only inputs already captured by the policy.
        if (run_dir / "AUDIT_PC").is_file() or os.getenv("OHM_BENCHMARK_AUDIT_PC") == "1":
            env._benchmark_pc_dir = run_dir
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
        if args.augmented_reference_npz is not None:
            if not args.randomize_trajectory or not eval_motion._has_validated_trajectory_reference:
                raise RuntimeError("Augmented reference export requires validated randomized trajectories.")
            frame_ids = torch.arange(
                eval_motion.trajectory_joint_pos.shape[1], device=eval_motion.device
            )
            starts = eval_motion.motion.motion_start_idx[eval_motion.motion_ids]
            ends = eval_motion.motion.motion_end_idx[eval_motion.motion_ids]
            source_steps = torch.minimum(starts[:, None] + frame_ids[None, :], (ends - 1)[:, None])
            object_pos = eval_motion._transform_trajectory_positions(
                eval_motion.motion.object_pos_w[source_steps]
            )
            object_quat = eval_motion._transform_trajectory_quaternions(
                eval_motion.motion.object_quat_w[source_steps]
            )
            export_path = args.augmented_reference_npz.expanduser()
            export_path.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(
                export_path,
                joint_pos=eval_motion.trajectory_joint_pos.detach().cpu().numpy(),
                tracked_body_pos=eval_motion.trajectory_body_pos.detach().cpu().numpy(),
                tracked_body_quat_xyzw=eval_motion.trajectory_body_quat.detach().cpu().numpy(),
                object_pos=object_pos.detach().cpu().numpy(),
                object_quat_xyzw=object_quat.detach().cpu().numpy(),
                contact=eval_motion.trajectory_contact.detach().cpu().numpy(),
                source_motion_id=eval_motion.motion_ids.detach().cpu().numpy(),
                original_reference_mask=eval_motion.trajectory_original_reference_mask.detach().cpu().numpy(),
                lengths=(ends - starts).detach().cpu().numpy(),
                tracked_body_names=np.asarray(eval_motion.motion_cfg.body_names_to_track),
                transform_rows=transform_rows.detach().cpu().numpy(),
            )
            cprint(f"[INFO] Exported validated augmented references to {export_path}", "green")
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
        future_cond_offsets = tuple(
            int(value) for value in (getattr(cfg.policy, "future_cond_offsets", []) or [])
        )
        checkpoint_temporal_contract = {
            "horizon": horizon,
            "n_obs_steps": n_obs_steps,
            "n_prio_steps": n_prio_steps,
            "n_action_steps": checkpoint_n_action_steps,
            "future_cond_offsets": future_cond_offsets,
        }
        instantiated_temporal_contract = {
            "horizon": int(policy.horizon),
            "n_obs_steps": int(policy.n_obs_steps),
            "n_prio_steps": int(policy.n_prio_steps),
            "n_action_steps": int(policy.n_action_steps),
            "future_cond_offsets": tuple(int(value) for value in policy.future_cond_offsets),
        }
        if instantiated_temporal_contract != checkpoint_temporal_contract:
            raise ValueError(
                "Instantiated DP3 temporal contract differs from checkpoint config: "
                f"policy={instantiated_temporal_contract}, "
                f"checkpoint={checkpoint_temporal_contract}"
            )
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
            "reference_robot_tilt_error_rad",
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
        first_rollout_finished = torch.zeros(env.num_envs, dtype=torch.bool, device=device)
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
                if bool(getattr(getattr(eval_motion, "motion", None), "has_object", False)) and all(
                    hasattr(eval_motion, name)
                    for name in (
                        "object_pos_w",
                        "object_quat_w",
                        "simulator_object_pos_w",
                        "simulator_object_quat_w",
                    )
                ):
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
                reference_root_quat = eval_motion.root_quat_w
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
                # Fall orientation is measured relative to the root orientation
                # actually used by this environment.  Comparing the two body-up
                # axes ignores a pure yaw error, which is tracking error rather
                # than a fall, while remaining valid for motions whose reference
                # legitimately bends or rolls far from upright.
                benchmark_step_metrics["reference_robot_tilt_error_rad"] = (
                    _reference_robot_tilt_error_rad(
                        reference_root_quat,
                        robot_root_quat,
                    )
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
                if bool(getattr(policy, "joints_relative_base", False)):
                    from ohm.distill.dp3.joints_condition import relative_joint_inputs
                    policy_obs, policy_cond, future_cond = relative_joint_inputs(
                        policy_obs, policy_cond, future_cond,
                        reference_anchor_index=0,
                        joints_condition_mode=policy.joints_condition_mode,
                        condition_rotation_anchor=policy.condition_rotation_anchor,
                        with_key_pose=policy.with_key_pose, n_obs_steps=policy.n_obs_steps,
                    )
                expected_input_shapes = {
                    "obs.proprio": (n_prio_steps, configured_proprio_dim),
                    "obs.observation_pointcloud": (n_obs_steps, obs_total, 3),
                    "cond.motion_condition": (horizon, configured_motion_condition_dim),
                    "cond.condition_pointcloud": (horizon, cond_total, 3),
                }
                actual_input_shapes = {
                    "obs.proprio": tuple(policy_obs["proprio"].shape[1:]),
                    "obs.observation_pointcloud": tuple(
                        policy_obs["observation_pointcloud"].shape[1:]
                    ),
                    "cond.motion_condition": tuple(
                        policy_cond["motion_condition"].shape[1:]
                    ),
                    "cond.condition_pointcloud": tuple(
                        policy_cond["condition_pointcloud"].shape[1:]
                    ),
                }
                if future_cond_offsets:
                    expected_input_shapes.update(
                        {
                            "future.motion_condition": (
                                len(future_cond_offsets),
                                configured_motion_condition_dim,
                            ),
                            "future.condition_pointcloud": (
                                len(future_cond_offsets),
                                cond_total,
                                3,
                            ),
                        }
                    )
                    if future_cond is None:
                        raise ValueError(
                            "Checkpoint requires future conditions, but eval built none"
                        )
                    actual_input_shapes.update(
                        {
                            "future.motion_condition": tuple(
                                future_cond["motion_condition"].shape[1:]
                            ),
                            "future.condition_pointcloud": tuple(
                                future_cond["condition_pointcloud"].shape[1:]
                            ),
                        }
                    )
                if actual_input_shapes != expected_input_shapes:
                    raise ValueError(
                        "Online DP3 input shapes differ from checkpoint contract: "
                        f"actual={actual_input_shapes}, expected={expected_input_shapes}"
                    )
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
                # A normal env termination resets ActionManager through
                # reset_envs_idx(), but MotionCommand handles clip wrap internally
                # without resetting it.  Clear both cases here so previous_action
                # at the first state of a new student rollout is zero and cannot
                # leak from the preceding motion into the freshly filled history.
                action_manager = getattr(env, "action_manager", None)
                if action_manager is not None:
                    action_manager.reset(reset_env_ids)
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

            first_rollout_finished |= new_rollout
            if bool(torch.all(first_rollout_finished)):
                cprint("[INFO] Every environment completed its first rollout; ending this case.", "green")
                break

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
            "future_cond_offsets": list(future_cond_offsets),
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
            "motion_condition_dim": configured_motion_condition_dim,
            "action_dim": action_dim,
            "with_base": with_base,
            "relative_pose_to_base": relative_pose_to_base,
            "pc_frame": checkpoint_pc_frame,
            "condition_pointcloud_frame": condition_pointcloud_frame,
            "motion_condition_remaining_frame": motion_remaining_frame,
            "use_joints_condition": use_joints_condition,
            "joints_condition_version": student_metadata.get("joints_condition_version"),
            "training_motion_condition_source": training_motion_condition_source,
            "eval_motion_condition_source": eval_motion_condition_source,
            "use_d435_camera": bool(aligned_ego_cfg.use_d435_camera),
            "include_robot_all": bool(aligned_ego_cfg.include_robot_all),
            "include_hands": bool(aligned_ego_cfg.include_hands),
            "include_foots": bool(aligned_ego_cfg.include_foots),
            "object_condition_source": "motion_reference",
            "mask_vis_cond": bool(getattr(cfg.policy, "mask_vis_cond", False)),
            "condition_pc_built": not bool(getattr(cfg.policy, "mask_vis_cond", False)),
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
                "pc_frame": checkpoint_pc_frame,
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
        return metrics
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


RESULTS_NAME = "benchmark_results.json"


@dataclass(frozen=True)
class Thresholds:
    nan_terminate: bool = True
    robot_root_height_min_m: float | None = None
    reference_robot_tilt_error_max_rad: float | None = None
    robot_tilt_max_rad: float | None = None
    object_pos_error_mode: str = "z"
    object_translation_m: float | None = 0.25
    object_rotation_rad: float | None = 1.5707963268
    reference_height_m: float | None = 0.30
    reference_gravity_z: float | None = None
    reference_gravity_error: float | None = 0.8
    key_body_height_m: float | None = None
    use_contact_mismatch_terminate: bool = False
    contact_mismatch_fraction: float = 0.0
    contact_mismatch_consecutive_steps: int = 3
    consecutive_failure_steps: int = 3
    min_failure_step: int = 3


@dataclass(frozen=True)
class Job:
    index: int
    method: str
    group: str
    case: str
    checkpoint: Path
    motion_files: tuple[Path, ...]
    contact_files: tuple[Path, ...]
    options: dict[str, Any]
    extra_args: tuple[str, ...]
    gpu: str
    output_dir: Path

    @property
    def key(self) -> str:
        return f"{self.method}/{self.group}/{self.case}"


def _load_json(path: str | Path) -> Any:
    with Path(path).open("r", encoding="utf-8") as handle:
        return json.load(handle)


def _write_json_atomic(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def _slug(value: str) -> str:
    result = "".join(char if char.isalnum() or char in "-_" else "_" for char in value.strip())
    result = result.strip("_")
    if not result:
        raise ValueError(f"Name has no filesystem-safe characters: {value!r}")
    return result


def _resolve_manifest_path(value: str | Path, manifest_dir: Path) -> Path:
    path = Path(value).expanduser()
    return (manifest_dir / path).resolve() if not path.is_absolute() else path.resolve()


def _project_path(value: str | Path) -> Path:
    path = Path(value).expanduser()
    return (PROJECT_ROOT / path).resolve() if not path.is_absolute() else path.resolve()


def _merged_options(*records: dict[str, Any]) -> dict[str, Any]:
    merged: dict[str, Any] = {}
    for record in records:
        values = record.get("env", {})
        if not isinstance(values, dict):
            raise TypeError("Each manifest env entry must be an object.")
        merged.update(values)
    return merged


def _iter_manifest_cases(manifest: dict[str, Any], max_motions: int | None = None):
    groups = manifest.get("groups", manifest.get("suites"))
    if not isinstance(groups, dict) or not groups:
        raise ValueError("Manifest must contain a non-empty groups object.")
    for group, records in groups.items():
        if isinstance(records, dict):
            records = [records]
        if not isinstance(records, list) or not records:
            raise ValueError(f"Manifest group {group!r} must be an object or non-empty list.")
        for record in records:
            if not isinstance(record, dict):
                raise TypeError(f"Entries in group {group!r} must be objects.")
            motions = record.get("motion_files")
            if max_motions is None or not isinstance(motions, list) or len(motions) <= max_motions:
                yield str(group), record
                continue
            contacts = record.get("contact_files")
            if contacts is not None and len(contacts) != len(motions):
                raise ValueError(f"Group {group!r} has mismatched motion/contact lists.")
            for start in range(0, len(motions), max_motions):
                part = dict(record)
                part["name"] = f"batch_{start // max_motions + 1:02d}"
                part["motion_files"] = motions[start:start + max_motions]
                if contacts is not None:
                    part["contact_files"] = contacts[start:start + max_motions]
                yield str(group), part


def build_jobs(args: argparse.Namespace) -> tuple[dict[str, Any], list[Job]]:
    manifest_path = Path(args.manifest).expanduser().resolve()
    manifest = _load_json(manifest_path)
    if not isinstance(manifest, dict):
        raise TypeError("Manifest root must be a JSON object.")
    defaults = manifest.get("defaults", {})
    methods = manifest.get("methods")
    if methods is None and manifest.get("checkpoint"):
        methods = {"student": {"checkpoint": manifest["checkpoint"]}}
    if not isinstance(defaults, dict) or not isinstance(methods, dict) or not methods:
        raise ValueError("Manifest requires a checkpoint (or methods) and object defaults.")
    selected = args.method or list(methods)
    unknown = sorted(set(selected) - set(methods))
    if unknown:
        raise KeyError(f"Unknown method(s) {unknown}; available={sorted(methods)}")
    if args.checkpoint is not None and len(selected) != 1:
        raise ValueError("--checkpoint can override exactly one selected method.")
    gpus = [item.strip() for item in args.gpus.split(",") if item.strip()]
    if not gpus:
        raise ValueError("--gpus must contain at least one GPU id.")
    jobs: list[Job] = []
    seen: set[str] = set()
    manifest_dir = manifest_path.parent
    output_root = Path(args.output_dir).expanduser().resolve()
    for method_name in selected:
        method = methods[method_name]
        if not isinstance(method, dict):
            raise TypeError(f"Method {method_name!r} must be an object.")
        checkpoint_value = args.checkpoint or method.get("checkpoint")
        max_motions = int(args.num_envs or defaults.get("env", {}).get("num_envs", 1))
        if max_motions < 1:
            raise ValueError("num_envs must be positive.")
        for group, case_record in _iter_manifest_cases(manifest, max_motions=max_motions):
            # Expert suites may bind a different trained policy to each terrain case.
            case_checkpoint = args.checkpoint or case_record.get("checkpoint") or checkpoint_value
            if not case_checkpoint:
                raise ValueError(f"Method {method_name!r}, case {group!r} has no checkpoint.")
            checkpoint = _resolve_manifest_path(case_checkpoint, manifest_dir)
            motion_values = case_record.get("motion_files")
            if not isinstance(motion_values, list) or not motion_values:
                raise ValueError(f"Case {group!r} requires non-empty motion_files.")
            motions = tuple(_resolve_manifest_path(value, manifest_dir) for value in motion_values)
            contact_values = case_record.get("contact_files")
            if contact_values is None:
                contacts = tuple(
                    Path(str(path).replace("/converted_res/", "/contact_res/"))
                    for path in motions
                )
            else:
                if not isinstance(contact_values, list):
                    raise TypeError(f"Case {group!r}.contact_files must be a list.")
                contacts = tuple(_resolve_manifest_path(value, manifest_dir) for value in contact_values)
            case_name = str(case_record.get("name") or motions[0].stem)
            key = f"{method_name}/{group}/{case_name}"
            if key in seen:
                raise ValueError(f"Duplicate benchmark key: {key}")
            seen.add(key)
            options = _merged_options(defaults, method, case_record)
            if args.num_envs is not None:
                options["num_envs"] = args.num_envs
            if args.num_eval_steps is not None:
                options["num_eval_steps"] = args.num_eval_steps
            if getattr(args, "video", None) is not None:
                options["video_enabled"] = args.video
            if getattr(args, "video_length", None) is not None:
                options["video_length"] = args.video_length
            if getattr(args, "video_interval", None) is not None:
                options["video_interval"] = args.video_interval
            if int(options.get("video_length", options.get("num_eval_steps", 200))) <= 0:
                raise ValueError(f"{key}: video_length must be positive.")
            if int(options.get("video_interval", 1)) <= 0:
                raise ValueError(f"{key}: video_interval must be positive.")
            extra_args = tuple(
                str(value)
                for value in (
                    list(defaults.get("extra_args", []))
                    + list(method.get("extra_args", []))
                    + list(case_record.get("extra_args", []))
                )
            )
            index = len(jobs)
            if manifest.get("checkpoint"):
                group_output_dir = output_root / _slug(group)
                group_record = manifest["groups"][group]
                if not isinstance(group_record, dict) or len(group_record["motion_files"]) > max_motions:
                    group_output_dir = group_output_dir / _slug(case_name)
            else:
                group_output_dir = output_root / _slug(str(method_name)) / _slug(group) / _slug(case_name)
            jobs.append(
                Job(
                    index=index,
                    method=str(method_name),
                    group=group,
                    case=case_name,
                    checkpoint=checkpoint,
                    motion_files=motions,
                    contact_files=contacts,
                    options=options,
                    extra_args=extra_args,
                    gpu=gpus[index % len(gpus)],
                    output_dir=group_output_dir,
                )
            )
    return manifest, jobs


def validate_job(job: Job) -> None:
    required = [job.checkpoint, *job.motion_files]
    contact_enabled = bool(job.options.get("contact_enabled", True))
    if contact_enabled:
        if len(job.contact_files) != len(job.motion_files):
            raise ValueError(f"{job.key}: motion/contact file counts differ.")
        required.extend(job.contact_files)
    for name in ("object_urdf_file", "object_pointcloud_path", "robot_pointcloud_path"):
        value = job.options.get(name)
        if value is None and name.endswith("pointcloud_path") and not job.options.get("requires_pointcloud", True):
            continue
        if value is None:
            raise KeyError(f"{job.key}: defaults.env.{name} is required.")
        required.append(_project_path(value))
    missing = [str(path) for path in required if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"{job.key}: missing required files: {missing}")
    if int(job.options.get("num_envs", 1)) < len(job.motion_files):
        raise ValueError(
            f"{job.key}: num_envs must be >= number of motion files "
            f"({len(job.motion_files)})."
        )


def _bool_arg(flag: str, value: bool) -> str:
    return flag if value else f"--no-{flag.removeprefix('--')}"


def _list_literal(paths: tuple[Path, ...]) -> str:
    return repr([str(path) for path in paths])


def _build_worker_eval_argv(job: Job) -> tuple[list[str], Path, Path]:
    options = job.options
    num_envs = int(options.get("num_envs", 1))
    num_eval_steps = int(options.get("num_eval_steps", 200))
    seed = int(options.get("seed", 42))
    headless = bool(options.get("headless", True))
    video = bool(options.get("video_enabled", False))
    randomization_mode = str(options.get("randomization_mode", "none")).lower()
    if randomization_mode not in {"none", "object", "robot_init", "both"}:
        raise ValueError(f"{job.key}: invalid randomization_mode={randomization_mode!r}")
    randomize_trajectory = bool(options.get("randomize_trajectory", False))
    validate_trajectory = bool(options.get("validate_trajectory", randomize_trajectory))
    if randomize_trajectory and not validate_trajectory:
        raise ValueError(f"{job.key}: randomized trajectory evaluation requires validation.")
    object_random = randomization_mode in {"object", "both"}
    robot_random = randomization_mode in {"robot_init", "both"}
    contact_enabled = bool(options.get("contact_enabled", True))
    raw_path = job.output_dir / "raw_trace.npz"
    metrics_path = job.output_dir / "eval_metrics.json"
    args = [
        "--checkpoint", str(job.checkpoint),
        "--num-envs", str(num_envs),
        "--num-eval-steps", str(num_eval_steps),
        "--no-terminate",
        "--seed", str(seed),
        "--device", "cuda:0",
        _bool_arg("--headless", headless),
        "--randomization-mode", randomization_mode,
        _bool_arg("--randomize-trajectory", randomize_trajectory),
        _bool_arg("--validate-trajectory", validate_trajectory),
        "--output-dir", str(job.output_dir),
        "--metrics-json", str(metrics_path),
        "--benchmark-raw-npz", str(raw_path),
        *(["--augmented-reference-npz", str(job.output_dir / "augmented_references.npz")] if options.get("export_augmented_reference", False) else []),
        "--benchmark-contact-force-threshold", str(options.get("benchmark_contact_force_threshold", 1.0)),
    ]
    for key in ("object_pointcloud_path", "robot_pointcloud_path"):
        if options.get(key) is not None:
            args.extend(["--" + key.replace("_", "-"), str(_project_path(options[key]))])
    if video:
        args.extend([
            "--video",
            "--video-length", str(options.get("video_length", num_eval_steps)),
            "--video-interval", str(options.get("video_interval", 1)),
        ])
    if "use_delta_action" in options:
        args.append(_bool_arg("--use-delta-action", bool(options["use_delta_action"])))
    if "with_base" in options:
        args.extend(["--with-base", str(bool(options["with_base"]))])
    if "relative_pose_to_base" in options:
        args.extend(["--relative-pose-to-base", str(bool(options["relative_pose_to_base"]))])

    randomization_preset = (
        "randomization:g1-29dof-wbt-simple-w-object"
        if object_random else "randomization:g1-29dof-wbt-minimal"
    )
    args.extend([
        "exp:g1-29dof-wbt-w-object",
        *([str(options["observation_preset"])] if options.get("observation_preset") else []),
        *([str(options["reward_preset"])] if options.get("reward_preset") else []),
        "logger:disabled",
        "simulator.config.viewer.camera:fixed-camera-config",
        randomization_preset,
        "--env-class", str(options.get("env_class", "ohm.rl.envs.wbt.wbt_manager_multi.WholeBodyTrackingManagerMulti")),
        "--robot.object.object-urdf-path", str(_project_path(options["object_urdf_file"])),
        "--training.num-envs", str(num_envs),
        "--training.headless", str(headless),
        "--training.seed", str(seed),
        "--training.export-onnx", "False",
        "--simulator.config.scene.env-spacing", str(options.get("isaac_env_spacing", 2.5)),
        "--simulator.config.viewer.enable-tracking", str(options.get("viewer_enable_tracking", True)),
        "--simulator.config.scene.ego-pointcloud.include-terrain", str(options.get("include_terrain", False)),
        "--simulator.config.scene.ego-pointcloud.include-hands", "True",
        "--simulator.config.scene.ego-pointcloud.include-foots", "False",
        "--simulator.config.randomize-object-scale", str(object_random),
        "--command.setup-terms.motion-command.params.motion-config.motion-files", _list_literal(job.motion_files),
        "--command.setup-terms.motion-command.params.motion-config.randomize-trajectory", str(randomize_trajectory),
        "--command.setup-terms.motion-command.params.motion-config.validate-trajectory", str(validate_trajectory),
        "--command.setup-terms.motion-command.params.motion-config.use-vis-traj", str(options.get("use_vis_traj", True)),
        "--command.setup-terms.motion-command.params.motion-config.start-at-timestep-zero-prob", str(options.get("start_at_timestep_zero_prob", 1.0)),
        "--command.setup-terms.motion-command.params.motion-config.trajectory-original-reference-fraction", str(options.get("trajectory_original_reference_fraction", 0.05)),
        "--command.setup-terms.motion-command.params.motion-config.noise-to-initial-pose.overall-noise-scale", str(options.get("overall_noise_scale", 0.0)),
        "--command.setup-terms.motion-command.params.motion-config.noise-to-initial-pose.randomize-robot-initial-pose", str(robot_random),
        "--simulator.config.use-contact-match", str(contact_enabled),
    ])
    if contact_enabled:
        args.extend([
            "--command.setup-terms.motion-command.params.motion-config.contact-files",
            _list_literal(job.contact_files),
        ])
    if object_random:
        args.extend([
            "--simulator.config.scene.replicate-physics", "False",
            "--randomization.setup-terms.scale-object-rigid-body-mass-startup.params.object-mass-scale-range", str(options.get("object_mass_scale_range", "[0.9,1.1]")),
            "--randomization.setup-terms.scale-object-rigid-body-friction-startup.params.object-friction-scale-range", str(options.get("object_friction_scale_range", "[0.8,1.2]")),
            "--simulator.config.object-scale-range.x", str(options.get("object_scale_range", "[0.9,1.1]")),
            "--simulator.config.object-scale-range.y", str(options.get("object_scale_range", "[0.9,1.1]")),
            "--simulator.config.object-scale-range.z", str(options.get("object_scale_range", "[0.9,1.1]")),
        ])
    args.extend(job.extra_args)
    return args, metrics_path, raw_path


def _first_failure(mask: Any, consecutive: int, minimum_step: int) -> int | None:
    run = 0
    for index, failed in enumerate(np.asarray(mask, dtype=bool).tolist()):
        run = run + 1 if failed else 0
        if index >= minimum_step and run >= consecutive:
            return index
    return None


def _nanmean(values: Any) -> float | None:
    finite = np.asarray(
        [value for value in values if value is not None], dtype=np.float64
    )
    finite = finite[np.isfinite(finite)]
    return float(finite.mean()) if finite.size else None


def summarize_raw(path: Path, thresholds: Thresholds, include_partial: bool = False) -> dict[str, Any]:
    with np.load(path, allow_pickle=False) as raw:
        metadata = json.loads(str(raw["metadata_json"].item()))
        if metadata.get("format") != "ohm.dp3_benchmark_raw.v2":
            raise ValueError(f"Unsupported raw format: {metadata.get('format')!r}")
        arrays = {name: raw[name] for name in raw.files if name != "metadata_json"}
    required = {"reward", "done", "motion_wrapped", "source_motion_id", "motion_timestep"}
    missing = sorted(required - arrays.keys())
    if missing:
        raise KeyError(f"{path}: missing arrays {missing}")
    shape = arrays["reward"].shape
    maximum_fields = (
        (
            "reference_robot_tilt_error_rad",
            thresholds.reference_robot_tilt_error_max_rad,
        ),
        ("robot_tilt_rad", thresholds.robot_tilt_max_rad),
        ({"xyz": "object_translation_error_m",
          "z": "object_height_error_m",
          "xy": "object_xy_error_m"}[thresholds.object_pos_error_mode],
         thresholds.object_translation_m),
        ("object_rotation_error_rad", thresholds.object_rotation_rad),
        ("reference_height_error_m", thresholds.reference_height_m),
        ("reference_gravity_z_error", thresholds.reference_gravity_z),
        ("reference_gravity_error", thresholds.reference_gravity_error),
        ("key_body_height_error_max_m", thresholds.key_body_height_m),
    )
    minimum_fields = (("robot_root_height_m", thresholds.robot_root_height_min_m),)
    needed = [name for name, limit in (*maximum_fields, *minimum_fields) if limit is not None and name not in arrays]
    if thresholds.nan_terminate and "nan_condition" not in arrays:
        needed.append("nan_condition")
    if thresholds.use_contact_mismatch_terminate:
        if not metadata.get("contact_mismatch_available", False):
            raise ValueError(f"{path}: contact mismatch was not recorded.")
        if "contact_mismatch_fraction" not in arrays:
            needed.append("contact_mismatch_fraction")
    if needed:
        raise KeyError(f"{path}: enabled thresholds require arrays {needed}")
    non_metrics = {"reward", "done", "motion_wrapped", "motion_id", "source_motion_id", "motion_timestep", "nan_condition", "contact_mismatch_any"}
    report_names = [name for name, value in arrays.items() if name not in non_metrics and value.shape == shape and np.issubdtype(value.dtype, np.number)]
    episodes: list[dict[str, Any]] = []
    steps, envs = shape
    for env_index in range(envs):
        boundaries = np.flatnonzero(arrays["done"][:, env_index] | arrays["motion_wrapped"][:, env_index])
        start = 0
        segments: list[tuple[int, int, bool]] = []
        for end in boundaries:
            segments.append((start, int(end) + 1, True))
            start = int(end) + 1
        if include_partial and start < steps:
            segments.append((start, steps, False))
        for segment_start, segment_end, completed in segments:
            length = segment_end - segment_start
            if length <= 0:
                continue
            components: dict[str, np.ndarray] = {}
            for name, limit in maximum_fields:
                if limit is not None:
                    values = arrays[name][segment_start:segment_end, env_index]
                    components[name] = np.isfinite(values) & (values > limit)
            for name, limit in minimum_fields:
                if limit is not None:
                    values = arrays[name][segment_start:segment_end, env_index]
                    components[name] = np.isfinite(values) & (values < limit)
            combined = np.zeros(length, dtype=bool)
            for component in components.values():
                combined |= component
            candidates: list[tuple[int, str]] = []
            failure_step = _first_failure(combined, thresholds.consecutive_failure_steps, thresholds.min_failure_step)
            if failure_step is not None:
                names = [name for name, component in components.items() if component[failure_step]]
                candidates.append((failure_step, "+".join(names) or "task_or_stability"))
            if thresholds.nan_terminate:
                nan_step = _first_failure(arrays["nan_condition"][segment_start:segment_end, env_index], 1, 0)
                if nan_step is not None:
                    candidates.append((nan_step, "nan_condition"))
            if thresholds.use_contact_mismatch_terminate:
                values = arrays["contact_mismatch_fraction"][segment_start:segment_end, env_index]
                contact_step = _first_failure(
                    np.isfinite(values) & (values > thresholds.contact_mismatch_fraction),
                    thresholds.contact_mismatch_consecutive_steps,
                    thresholds.min_failure_step,
                )
                if contact_step is not None:
                    candidates.append((contact_step, "contact_mismatch"))
            first_step, reason = min(candidates, key=lambda item: item[0]) if candidates else (None, None)
            pre_termination_length = length if first_step is None else first_step
            means = {
                f"mean_{name}_before_termination": _nanmean(
                    arrays[name][
                        segment_start:segment_start + pre_termination_length,
                        env_index,
                    ]
                )
                for name in report_names
            }
            episodes.append({
                "env_index": env_index,
                "source_motion_id": int(arrays["source_motion_id"][segment_start, env_index]),
                "start_timestep": int(arrays["motion_timestep"][segment_start, env_index]),
                "rollout_length": length,
                "completed": completed,
                "first_termination_step": first_step,
                "termination_reason": reason,
                "pre_termination_length": pre_termination_length,
                "pre_termination_ratio": float(pre_termination_length / length),
                "success": bool(completed and first_step is None),
                "reward_sum": float(arrays["reward"][segment_start:segment_end, env_index].sum()),
                **means,
            })
    completed = [episode for episode in episodes if episode["completed"]]
    metric_keys = sorted({key for episode in completed for key in episode if key.startswith("mean_")})
    reason_counts: dict[str, int] = {}
    for episode in completed:
        reason = episode["termination_reason"]
        if reason:
            reason_counts[reason] = reason_counts.get(reason, 0) + 1
    summary: dict[str, Any] = {
        "completed_episodes": len(completed),
        "partial_episodes": len(episodes) - len(completed),
        "successes": sum(episode["success"] for episode in completed),
        "success_rate": float(sum(episode["success"] for episode in completed) / len(completed)) if completed else None,
        "mean_pre_termination_length": _nanmean(
            [episode["pre_termination_length"] for episode in completed]
        ),
        "mean_pre_termination_ratio": _nanmean(
            [episode["pre_termination_ratio"] for episode in completed]
        ),
        "mean_rollout_length": _nanmean([episode["rollout_length"] for episode in completed]),
        "mean_episode_reward": _nanmean([episode["reward_sum"] for episode in completed]),
        "termination_reason_counts": reason_counts,
    }
    for key in metric_keys:
        summary[key] = _nanmean([episode[key] for episode in completed])
    by_source: dict[str, Any] = {}
    for source_id in sorted({episode["source_motion_id"] for episode in completed}):
        selected = [episode for episode in completed if episode["source_motion_id"] == source_id]
        by_source[str(source_id)] = {
            "episodes": len(selected),
            "success_rate": float(sum(episode["success"] for episode in selected) / len(selected)),
            "mean_pre_termination_length": _nanmean(
                [episode["pre_termination_length"] for episode in selected]
            ),
            "mean_pre_termination_ratio": _nanmean(
                [episode["pre_termination_ratio"] for episode in selected]
            ),
        }
    return {
        "raw_path": str(path),
        "raw_metadata": metadata,
        "summary": summary,
        "by_source": by_source,
        "episodes": episodes,
    }


def _benchmark_metrics(raw_summary: dict[str, Any]) -> dict[str, Any]:
    return _benchmark_metrics_from_episodes(raw_summary["episodes"])


def _benchmark_metrics_from_episodes(episodes: list[dict[str, Any]]) -> dict[str, Any]:
    completed = [episode for episode in episodes if episode["completed"]]
    reasons: dict[str, int] = {}
    for episode in completed:
        reason = episode.get("termination_reason")
        if reason:
            reasons[str(reason)] = reasons.get(str(reason), 0) + 1
    return {
        "benchmark/num_episodes": len(completed),
        "benchmark/mean_pre_termination_length": _nanmean(
            [episode.get("pre_termination_length") for episode in completed]
        ),
        "benchmark/mean_pre_termination_ratio": _nanmean(
            [episode.get("pre_termination_ratio") for episode in completed]
        ),
        "benchmark/mean_object_translation_error_before_termination": _nanmean(
            [
                episode.get("mean_object_translation_error_m_before_termination")
                for episode in completed
            ]
        ),
        "benchmark/mean_object_rotation_error_before_termination_rad": _nanmean(
            [
                episode.get("mean_object_rotation_error_rad_before_termination")
                for episode in completed
            ]
        ),
        "benchmark/terminated_episode_count": int(
            sum(episode["first_termination_step"] is not None for episode in completed)
        ),
        "benchmark/termination_reason_counts": reasons,
    }


def _eval_metrics(metrics: dict[str, Any]) -> dict[str, Any]:
    return {
        "eval/mean_reward": float(metrics.get("mean_reward", 0.0)),
        "eval/mean_ep_length": float(metrics.get("mean_ep_length", 0.0)),
        "eval/num_episodes": int(metrics.get("finished_episodes", 0)),
    }


def _eval_metrics_from_episodes(episodes: list[dict[str, Any]]) -> dict[str, Any]:
    completed = [episode for episode in episodes if episode["completed"]]
    return {
        "eval/mean_reward": _nanmean(
            [episode.get("reward_sum") for episode in completed]
        ),
        "eval/mean_ep_length": _nanmean(
            [episode.get("rollout_length") for episode in completed]
        ),
        "eval/num_episodes": len(completed),
    }


def _aggregate_results(records: list[dict[str, Any]]) -> dict[str, Any]:
    successful = [record for record in records if record.get("status") == "success"]
    total_eval_episodes = sum(
        int(record["eval_metrics"].get("eval/num_episodes", 0)) for record in successful
    )
    total_benchmark_episodes = sum(
        int(record["benchmark_metrics"].get("benchmark/num_episodes", 0))
        for record in successful
    )

    def weighted_mean(section: str, name: str, weight_name: str) -> float | None:
        pairs = [
            (record[section].get(name), int(record[section].get(weight_name, 0)))
            for record in successful
            if record[section].get(name) is not None
            and int(record[section].get(weight_name, 0)) > 0
        ]
        weight = sum(count for _, count in pairs)
        return (
            float(sum(float(value) * count for value, count in pairs) / weight)
            if weight else None
        )

    reasons: dict[str, int] = {}
    for record in successful:
        for reason, count in record["benchmark_metrics"].get(
            "benchmark/termination_reason_counts", {}
        ).items():
            reasons[reason] = reasons.get(reason, 0) + int(count)
    return {
        "successful_sequences": len(successful),
        "failed_sequences": len(records) - len(successful),
        "total_eval_episodes": total_eval_episodes,
        "total_benchmark_episodes": total_benchmark_episodes,
        "mean_reward": weighted_mean(
            "eval_metrics", "eval/mean_reward", "eval/num_episodes"
        ),
        "mean_ep_length": weighted_mean(
            "eval_metrics", "eval/mean_ep_length", "eval/num_episodes"
        ),
        "mean_pre_termination_length": weighted_mean(
            "benchmark_metrics",
            "benchmark/mean_pre_termination_length",
            "benchmark/num_episodes",
        ),
        "mean_pre_termination_ratio": weighted_mean(
            "benchmark_metrics",
            "benchmark/mean_pre_termination_ratio",
            "benchmark/num_episodes",
        ),
        "mean_object_translation_error_before_termination": weighted_mean(
            "benchmark_metrics",
            "benchmark/mean_object_translation_error_before_termination",
            "benchmark/num_episodes",
        ),
        "mean_object_rotation_error_before_termination_rad": weighted_mean(
            "benchmark_metrics",
            "benchmark/mean_object_rotation_error_before_termination_rad",
            "benchmark/num_episodes",
        ),
        "terminated_episode_count": sum(
            int(
                record["benchmark_metrics"].get(
                    "benchmark/terminated_episode_count", 0
                )
            )
            for record in successful
        ),
        "termination_reason_counts": reasons,
    }


def _compact_result(record: dict[str, Any]) -> dict[str, Any]:
    result = {
        "status": record.get("status"),
        "method": record.get("method"),
        "group": record.get("group"),
        "case": record.get("case"),
    }
    for name in (
        "source_motion_id", "motion_file", "motion_files", "checkpoint", "gpu",
        "metrics_json", "raw_trace_npz", "video_dir",
        "eval_metrics", "benchmark_metrics", "error",
    ):
        if record.get(name) is not None:
            result[name] = record[name]
    return result


def _sequence_result_key(
    case_record: dict[str, Any], motion_file: str | None, source_motion_id: int,
) -> str:
    motion_name = Path(motion_file).stem if motion_file else str(case_record.get("case") or source_motion_id)
    return "/".join(
        (
            str(case_record.get("method")),
            str(case_record.get("group")),
            _slug(motion_name),
        )
    )


def _sequence_records_from_cases(
    case_records: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Split worker/case records into one independent record per motion."""
    sequence_records: list[dict[str, Any]] = []
    used_keys: set[str] = set()
    for case_record in case_records:
        motion_files = [str(path) for path in case_record.get("motion_files", [])]
        raw_summary = case_record.get("raw_summary") or {}
        episodes = list(raw_summary.get("episodes", []))
        source_ids = sorted({int(episode["source_motion_id"]) for episode in episodes})
        planned_sources = list(range(len(motion_files))) if motion_files else source_ids
        for source_id in source_ids:
            if source_id not in planned_sources:
                planned_sources.append(source_id)
        if not planned_sources:
            planned_sources = [0]

        for source_id in planned_sources:
            motion_file = motion_files[source_id] if 0 <= source_id < len(motion_files) else None
            selected = [
                episode for episode in episodes
                if int(episode["source_motion_id"]) == source_id
            ]
            key = _sequence_result_key(case_record, motion_file, source_id)
            if key in used_keys:
                key = f"{key}__{_slug(str(case_record.get('case')))}_{source_id}"
            used_keys.add(key)
            record = {
                "status": case_record.get("status"),
                "key": key,
                "method": case_record.get("method"),
                "group": case_record.get("group"),
                "case": case_record.get("case"),
                "source_motion_id": source_id,
                "motion_file": motion_file,
            }
            for name in (
                "checkpoint", "gpu", "metrics_json", "raw_trace_npz", "video_dir", "error",
            ):
                if case_record.get(name) is not None:
                    record[name] = case_record[name]
            if case_record.get("status") == "success":
                record["eval_metrics"] = _eval_metrics_from_episodes(selected)
                record["benchmark_metrics"] = _benchmark_metrics_from_episodes(selected)
            sequence_records.append(record)
    return sequence_records


def _result_from_job_outputs(
    job: Job,
    thresholds: Thresholds,
    include_partial: bool,
) -> dict[str, Any]:
    _, metrics_path, raw_path = _build_worker_eval_argv(job)
    if not metrics_path.is_file() or not raw_path.is_file():
        raise FileNotFoundError(
            f"{job.key}: worker exited without complete outputs: "
            f"metrics={metrics_path.is_file()}, raw={raw_path.is_file()}"
        )
    metrics = _load_json(metrics_path)
    raw_summary = summarize_raw(raw_path, thresholds, include_partial)
    return {
        "status": "success",
        "key": job.key,
        "index": job.index,
        "method": job.method,
        "group": job.group,
        "case": job.case,
        "gpu": job.gpu,
        "checkpoint": str(job.checkpoint),
        "motion_files": [str(path) for path in job.motion_files],
        "output_dir": str(job.output_dir),
        "metrics_json": str(metrics_path),
        "raw_trace_npz": str(raw_path),
        "video_dir": metrics.get("video_dir"),
        "eval_metrics": _eval_metrics(metrics),
        "benchmark_metrics": _benchmark_metrics(raw_summary),
        "raw_summary": raw_summary,
    }


def benchmark_worker(job: Job, thresholds: Thresholds, include_partial: bool, result_queue: multiprocessing.Queue) -> None:
    os.environ["CUDA_VISIBLE_DEVICES"] = job.gpu
    # OHM uses LOCAL_RANK only to namespace its generated URDF->USD cache when
    # WORLD_SIZE=1. A distinct value prevents concurrent Isaac workers from
    # writing the same converted_rank0/*.tmp.usd files.
    os.environ["LOCAL_RANK"] = str(job.index)
    os.environ["WORLD_SIZE"] = "1"
    os.environ["HEADLESS"] = "1" if bool(job.options.get("headless", True)) else "0"
    dataset_name = job.options.get("dataset_name")
    if dataset_name:
        os.environ["OHM_DP3_DATA"] = str(PROJECT_ROOT / "data" / "collect" / "processed" / str(dataset_name) / "data.tar")
    job.output_dir.mkdir(parents=True, exist_ok=True)
    try:
        argv, _, _ = _build_worker_eval_argv(job)
        _run_eval(argv)
        # Some Isaac Sim versions terminate the worker from app.close(). If
        # control returns normally, send the result immediately; otherwise the
        # parent reconstructs the same record from these durable files.
        result_queue.put(
            (job.key, _result_from_job_outputs(job, thresholds, include_partial))
        )
    except BaseException as error:
        traceback.print_exc()
        result_queue.put((job.key, {
            "status": "failed",
            "key": job.key,
            "index": job.index,
            "method": job.method,
            "group": job.group,
            "case": job.case,
            "motion_files": [str(path) for path in job.motion_files],
            "gpu": job.gpu,
            "error": f"{type(error).__name__}: {error}",
            "traceback": traceback.format_exc(),
        }))


def _shutdown_worker_processes(
    processes: dict[str, multiprocessing.Process],
    *,
    terminate_timeout_s: float = 5.0,
) -> None:
    """Reap all workers and stop any that outlive the parent run loop."""
    lingering = {
        key: process for key, process in processes.items() if process.is_alive()
    }
    if lingering:
        print(
            "[cleanup] stopping lingering benchmark workers: "
            + ", ".join(
                f"{key}(pid={process.pid})" for key, process in lingering.items()
            ),
            file=sys.stderr,
        )
        for process in lingering.values():
            process.terminate()
    for process in processes.values():
        process.join(timeout=terminate_timeout_s)
    stubborn = [process for process in processes.values() if process.is_alive()]
    for process in stubborn:
        process.kill()
    for process in stubborn:
        process.join(timeout=terminate_timeout_s)


def _thresholds_from_args(args: argparse.Namespace) -> Thresholds:
    return Thresholds(
        nan_terminate=args.nan_terminate,
        robot_root_height_min_m=args.robot_root_height_min_m,
        reference_robot_tilt_error_max_rad=args.reference_robot_tilt_error_max_rad,
        robot_tilt_max_rad=args.robot_tilt_max_rad,
        object_translation_m=args.object_translation_m,
        object_pos_error_mode=args.object_pos_error_mode,
        object_rotation_rad=args.object_rotation_rad,
        reference_height_m=args.reference_height_m,
        reference_gravity_z=args.reference_gravity_z,
        reference_gravity_error=args.reference_gravity_error,
        key_body_height_m=args.key_body_height_m,
        use_contact_mismatch_terminate=args.use_contact_mismatch_terminate,
        contact_mismatch_fraction=args.contact_mismatch_fraction,
        contact_mismatch_consecutive_steps=args.contact_mismatch_consecutive_steps,
        consecutive_failure_steps=args.consecutive_failure_steps,
        min_failure_step=args.min_failure_step,
    )


def _validate_output_root(output_root: Path, allow_existing: bool) -> None:
    if output_root.is_file():
        raise FileExistsError(f"--output-dir is a file: {output_root}")
    if output_root.is_dir() and any(output_root.iterdir()) and not allow_existing:
        raise FileExistsError(
            f"Refusing to reuse non-empty --output-dir: {output_root}. "
            "Choose a new directory, or pass --overwrite-output-dir to allow "
            "individual benchmark files to be replaced. The directory is never cleared."
        )


def command_run(args: argparse.Namespace) -> int:
    multiprocessing.set_start_method("spawn", force=True)
    manifest, jobs = build_jobs(args)
    for job in jobs:
        validate_job(job)
    thresholds = _thresholds_from_args(args)
    output_root = Path(args.output_dir).expanduser().resolve()
    _validate_output_root(output_root, args.overwrite_output_dir)
    output_path = output_root / RESULTS_NAME
    if args.dry_run:
        payload = {
            "format": "ohm.dp3_benchmark.v3",
            "mode": "dry_run",
            "manifest": str(Path(args.manifest).expanduser().resolve()),
            "thresholds": asdict(thresholds),
            "jobs": [
                {
                    "status": "dry_run", "key": job.key, "gpu": job.gpu,
                    "checkpoint": str(job.checkpoint), "motion_files": [str(path) for path in job.motion_files],
                    "contact_files": [str(path) for path in job.contact_files], "output_dir": str(job.output_dir),
                }
                for job in jobs
            ],
        }
        _write_json_atomic(output_path, payload)
        print(json.dumps(payload, indent=2))
        return 0
    worker_limit = args.num_workers or len([item for item in args.gpus.split(",") if item.strip()])
    if worker_limit < 1:
        raise ValueError("--num-workers must be positive.")
    result_queue: multiprocessing.Queue = multiprocessing.Queue()
    pending = list(jobs)
    active: dict[str, multiprocessing.Process] = {}
    job_by_key = {job.key: job for job in jobs}
    results: list[dict[str, Any]] = []
    completed: set[str] = set()
    if args.reuse_completed:
        for job in list(pending):
            try:
                _, metrics_path, _ = _build_worker_eval_argv(job)
                metrics = _load_json(metrics_path)
                if Path(str(metrics.get("checkpoint", ""))).resolve() != job.checkpoint.resolve():
                    continue
                record = _result_from_job_outputs(job, thresholds, args.include_partial)
            except (OSError, KeyError, ValueError, TypeError):
                continue
            results.append(record)
            completed.add(job.key)
            pending.remove(job)
            print(f"[reuse] {job.key}")
    try:
        while len(completed) < len(jobs):
            while len(active) < worker_limit and pending:
                busy_gpus = {job_by_key[key].gpu for key in active}
                next_index = next(
                    (i for i, candidate in enumerate(pending) if candidate.gpu not in busy_gpus),
                    None,
                )
                if next_index is None:
                    break
                job = pending.pop(next_index)
                process = multiprocessing.Process(
                    target=benchmark_worker,
                    args=(job, thresholds, args.include_partial, result_queue),
                    name=f"benchmark-{job.index}",
                )
                # Spawn imports this module before entering benchmark_worker.
                # Bind CUDA before those imports can initialize a CUDA context.
                previous_cuda_devices = os.environ.get("CUDA_VISIBLE_DEVICES")
                os.environ["CUDA_VISIBLE_DEVICES"] = str(job.gpu)
                try:
                    process.start()
                finally:
                    if previous_cuda_devices is None:
                        os.environ.pop("CUDA_VISIBLE_DEVICES", None)
                    else:
                        os.environ["CUDA_VISIBLE_DEVICES"] = previous_cuda_devices
                active[job.key] = process
                print(f"[start] {job.key} physical_gpu={job.gpu} pid={process.pid}")
            try:
                key, result = result_queue.get(timeout=1.0)
                if key not in completed:
                    completed.add(key)
                    results.append(result)
                    print(f"[{result['status']}] {key}")
                process = active.get(key)
                if process is not None:
                    process.join(timeout=5.0)
                    if not process.is_alive():
                        active.pop(key)
            except Empty:
                pass
            for key, process in list(active.items()):
                if key in completed:
                    if not process.is_alive():
                        process.join()
                        active.pop(key)
                    continue
                if process.is_alive():
                    continue
                process.join()
                job = job_by_key[key]
                completed.add(key)
                active.pop(key)
                if process.exitcode == 0:
                    try:
                        recovered = _result_from_job_outputs(
                            job, thresholds, args.include_partial
                        )
                        results.append(recovered)
                        print(f"[success] {key} (recovered from worker outputs)")
                        continue
                    except BaseException as error:
                        recovery_error = f"; output recovery failed: {type(error).__name__}: {error}"
                else:
                    recovery_error = ""
                results.append({
                    "status": "failed", "key": key, "index": job.index,
                    "method": job.method, "group": job.group, "case": job.case,
                    "motion_files": [str(path) for path in job.motion_files],
                    "gpu": job.gpu,
                    "error": (
                        f"Worker exited with code {process.exitcode} without a result"
                        f"{recovery_error}."
                    ),
                })
            time.sleep(0.1)
    finally:
        _shutdown_worker_processes(active)
        result_queue.close()
        result_queue.join_thread()
    results.sort(key=lambda record: int(record["index"]))
    successful_cases = [record for record in results if record["status"] == "success"]
    sequence_records = _sequence_records_from_cases(results)
    group_summaries = {
        name: _aggregate_results(
            [record for record in sequence_records if record.get("group") == name]
        )
        for name in sorted({record["group"] for record in sequence_records})
    }
    method_summaries = {
        name: _aggregate_results(
            [record for record in sequence_records if record.get("method") == name]
        )
        for name in sorted({record["method"] for record in sequence_records})
    }
    payload = {
        "format": "ohm.dp3_benchmark.v5",
        "mode": "run",
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "manifest": str(Path(args.manifest).expanduser().resolve()),
        "manifest_data": manifest,
        "threshold_config": asdict(thresholds),
        "summary": _aggregate_results(sequence_records),
        "group_summaries": group_summaries,
        "method_summaries": method_summaries,
        "results": {
            record["key"]: _compact_result(record) for record in sequence_records
        },
        "case_results": {
            record["key"]: _compact_result(record) for record in results
        },
    }
    _write_json_atomic(output_path, payload)
    if manifest.get("checkpoint"):
        for group, group_metrics in group_summaries.items():
            group_records = {
                record["key"]: _compact_result(record)
                for record in sequence_records if record.get("group") == group
            }
            _write_json_atomic(
                output_root / _slug(group) / RESULTS_NAME,
                {"summary": group_metrics, "results": group_records},
            )
    print(f"Results: {output_path}")
    return 1 if len(successful_cases) != len(results) else 0


def _recover_motion_files(
    data: dict[str, Any], source_record: dict[str, Any], input_path: Path,
) -> list[str]:
    existing = source_record.get("motion_files")
    if isinstance(existing, list) and existing:
        return [str(Path(path).expanduser().resolve()) for path in existing]
    manifest = data.get("manifest_data")
    if not isinstance(manifest, dict):
        return []
    manifest_path_value = data.get("manifest")
    manifest_dir = (
        Path(manifest_path_value).expanduser().resolve().parent
        if manifest_path_value else input_path.parent
    )
    for group, case_record in _iter_manifest_cases(manifest):
        values = case_record.get("motion_files")
        if not isinstance(values, list) or not values:
            continue
        case_name = str(case_record.get("name") or Path(values[0]).stem)
        if group == str(source_record.get("group")) and case_name == str(source_record.get("case")):
            return [
                str(_resolve_manifest_path(value, manifest_dir)) for value in values
            ]
    return []


def command_recompute(args: argparse.Namespace) -> int:
    input_path = Path(args.input).expanduser().resolve()
    data = _load_json(input_path)
    if not isinstance(data, dict):
        raise ValueError("Input must be benchmark_results.json produced by run.")
    if isinstance(data.get("case_results"), dict):
        source_records = [
            {"key": key, **value} for key, value in data["case_results"].items()
        ]
    elif isinstance(data.get("jobs"), list):
        source_records = list(data["jobs"])
    elif isinstance(data.get("results"), dict):
        source_records = [
            {"key": key, **value} for key, value in data["results"].items()
        ]
    else:
        raise ValueError("Input must contain either 'results' or legacy 'jobs'.")
    thresholds = _thresholds_from_args(args)
    records: list[dict[str, Any]] = []
    errors: list[dict[str, Any]] = []
    for job in source_records:
        if job.get("status") != "success":
            failed_record = dict(job)
            failed_record["motion_files"] = _recover_motion_files(
                data, job, input_path
            )
            errors.append(failed_record)
            continue
        try:
            raw_summary = summarize_raw(
                Path(job["raw_trace_npz"]), thresholds, args.include_partial
            )
            eval_metrics = dict(job.get("eval_metrics", {}))
            if "eval/num_episodes" not in eval_metrics:
                eval_metrics = _eval_metrics(eval_metrics)
            records.append({
                "status": "success",
                "key": job["key"],
                "method": job["method"],
                "group": job["group"],
                "case": job["case"],
                "motion_files": _recover_motion_files(data, job, input_path),
                "checkpoint": job.get("checkpoint"),
                "gpu": job.get("gpu"),
                "metrics_json": job.get("metrics_json"),
                "raw_trace_npz": job["raw_trace_npz"],
                "video_dir": job.get("video_dir"),
                "eval_metrics": eval_metrics,
                "benchmark_metrics": _benchmark_metrics(raw_summary),
                "raw_summary": raw_summary,
            })
        except BaseException as error:
            errors.append({
                "status": "failed",
                "key": str(job.get("key")),
                "method": job.get("method"),
                "group": job.get("group"),
                "case": job.get("case"),
                "motion_files": _recover_motion_files(data, job, input_path),
                "error": f"{type(error).__name__}: {error}",
            })
    case_records = [*records, *errors]
    sequence_records = _sequence_records_from_cases(case_records)
    group_summaries = {
        name: _aggregate_results(
            [record for record in sequence_records if record.get("group") == name]
        )
        for name in sorted(
            {record["group"] for record in sequence_records if record.get("group") is not None}
        )
    }
    method_summaries = {
        name: _aggregate_results(
            [record for record in sequence_records if record.get("method") == name]
        )
        for name in sorted(
            {record["method"] for record in sequence_records if record.get("method") is not None}
        )
    }
    payload = {
        "format": "ohm.dp3_benchmark_recomputed.v5",
        "mode": "recompute",
        "source_results": str(input_path),
        "recomputed_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "threshold_config": asdict(thresholds),
        "summary": _aggregate_results(sequence_records),
        "group_summaries": group_summaries,
        "method_summaries": method_summaries,
        "results": {
            record["key"]: _compact_result(record) for record in sequence_records
        },
        "case_results": {
            record["key"]: _compact_result(record) for record in case_records
        },
    }
    output = Path(args.output).expanduser().resolve() if args.output else input_path.with_name(f"{input_path.stem}_recomputed.json")
    _write_json_atomic(output, payload)
    print(f"Recomputed results: {output}")
    return 1 if any(record.get("status") != "success" for record in errors) else 0


def _optional_float(value: str) -> float | None:
    if value.strip().lower() in {"none", "off", "disabled"}:
        return None
    parsed = float(value)
    if parsed < 0:
        raise argparse.ArgumentTypeError("Threshold must be non-negative or 'none'.")
    return parsed


def _add_threshold_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--nan-terminate", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--robot-root-height-min-m", type=_optional_float, default=None)
    parser.add_argument(
        "--reference-robot-tilt-error-max-rad",
        type=_optional_float,
        default=None,
        help=(
            "Maximum angle between the current robot-root up axis and the "
            "per-environment reference-root up axis; disabled by default. "
            "Pure yaw error is ignored."
        ),
    )
    parser.add_argument(
        "--robot-tilt-max-rad",
        type=_optional_float,
        default=None,
        help="Optional absolute world-upright tilt threshold; disabled by default.",
    )
    parser.add_argument("--object-pos-error-mode", choices=("xyz", "z", "xy"),
                        default="z", help="Object position pre-termination metric.")
    parser.add_argument("--object-translation-m", type=_optional_float, default=0.25,
                        help="Object position error threshold in meters for the selected mode; 'none' disables it.")
    parser.add_argument("--object-rotation-rad", type=_optional_float, default=1.5707963268)
    parser.add_argument("--reference-height-m", type=_optional_float, default=0.30,
                        help="Maximum absolute actual-vs-reference base height error in meters; default 0.30.")
    parser.add_argument("--reference-gravity-z", type=_optional_float, default=None)
    parser.add_argument("--reference-gravity-error", type=_optional_float, default=0.8,
                        help="Maximum norm of reference-vs-actual projected gravity difference.")
    parser.add_argument("--key-body-height-m", type=_optional_float, default=None)
    parser.add_argument(
        "--use_contact_mismatch_terminate", "--use-contact-mismatch-terminate",
        type=_parse_bool, nargs="?", const=True, default=False,
    )
    parser.add_argument("--contact-mismatch-fraction", type=float, default=0.0)
    parser.add_argument("--contact-mismatch-consecutive-steps", type=int, default=3)
    parser.add_argument("--consecutive-failure-steps", type=int, default=3)
    parser.add_argument("--min-failure-step", type=int, default=3)
    parser.add_argument("--include-partial", action="store_true")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    run_parser = subparsers.add_parser("run", help="Run simulator directly in benchmark workers.")
    run_parser.add_argument("--manifest", required=True)
    run_parser.add_argument("--output-dir", "--output_dir", required=True)
    run_parser.add_argument("--method", action="append")
    run_parser.add_argument("--checkpoint")
    run_parser.add_argument("--gpus", default="0")
    run_parser.add_argument("--num-workers", "--num_workers", type=int, default=None)
    run_parser.add_argument("--num-envs", "--num_envs", type=int, default=None)
    run_parser.add_argument("--num-eval-steps", "--num_eval_steps", type=int, default=None)
    run_parser.add_argument(
        "--overwrite-output-dir",
        action="store_true",
        help=(
            "Allow reuse of a non-empty output directory. Existing directories "
            "are never cleared; only benchmark files at exact target paths may be replaced."
        ),
    )
    run_parser.add_argument(
        "--video",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Record a benchmark video for each worker/case.",
    )
    run_parser.add_argument(
        "--video-length", "--video_length", type=int, default=None,
        help="Recorded length in simulator steps; defaults to num_eval_steps.",
    )
    run_parser.add_argument(
        "--video-interval", "--video_interval", type=int, default=None,
        help="Recorder interval; defaults to 1.",
    )
    run_parser.add_argument("--dry-run", action="store_true")
    run_parser.add_argument("--reuse-completed", action="store_true",
                            help="Reuse complete worker outputs from the same checkpoint.")
    _add_threshold_args(run_parser)
    run_parser.set_defaults(func=command_run)
    recompute_parser = subparsers.add_parser("recompute", help="Recompute from saved raw NPZ traces.")
    recompute_parser.add_argument("--input", required=True)
    recompute_parser.add_argument("--output")
    _add_threshold_args(recompute_parser)
    recompute_parser.set_defaults(func=command_recompute)
    return parser


def main() -> int:
    terminal_snapshot = _capture_terminal_state()
    try:
        args = build_parser().parse_args()
        try:
            return int(args.func(args))
        except (KeyboardInterrupt, SystemExit):
            raise
        except BaseException as error:
            print(f"ERROR: {type(error).__name__}: {error}", file=sys.stderr)
            if os.environ.get("OHM_BENCHMARK_DEBUG") == "1":
                traceback.print_exc()
            return 2
    finally:
        _restore_terminal_state(terminal_snapshot)


if __name__ == "__main__":
    raise SystemExit(main())
