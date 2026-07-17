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

from ohm.collect.play_collect_data_with_pc import (
    _build_observation_pointcloud,
    _motion_command,
    _object_mesh_paths,
)
from ohm.collect.process import (
    _as_object_pose,
    _build_motion_condition,
    _build_proprio,
)
from ohm.distill.dp3.pointcloud_utils import (
    TemplateLibrary,
    build_condition_pointcloud,
    build_robot_pointcloud,
    transform_poses_to_camera,
)
from ohm.rl.config_values.experiment import AnnotatedExperimentConfig
from ohm.rl.config_types.video import CartesianCameraConfig, FixedCameraConfig
from ohm.rl.config_types.randomization import RandomizationManagerCfg
from ohm.rl.utils.eval_utils import init_eval_logging
from ohm.rl.utils.sim_utils import close_simulation_app, setup_simulation_environment
from ohm.rl.utils.tyro_utils import TYRO_CONIFG
from scripts.distill.replay_distill_data import (
    _align_initial_state_from_processed,
    load_processed_trajectory,
)


DEFAULT_RUN_DIR = Path(
    "/root/OHM/logs/dp3/2026.07.10/19.30.47_train_ohm_dp3_ohm_processed"
)
DEFAULT_ROBOT_PC_PATH = Path("assets/robots/g1/main_mesh_collision_halfspherehand.urdf")


OmegaConf.register_new_resolver("eval", eval, replace=True)


def _set_all_seed(seed: int | None) -> None:
    if seed is None:
        return
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)


def _select_checkpoint(run_dir: Path, preference: str) -> Path:
    checkpoint_dir = run_dir / "checkpoints"
    if not checkpoint_dir.is_dir():
        raise FileNotFoundError(f"Checkpoint directory does not exist: {checkpoint_dir}")

    latest = checkpoint_dir / "latest.ckpt"
    if preference == "latest" and latest.is_file():
        return latest

    ckpts = sorted(
        checkpoint_dir.glob("*.ckpt"),
        key=lambda path: (path.stat().st_mtime, path.name),
        reverse=True,
    )
    if not ckpts:
        raise FileNotFoundError(f"No .ckpt files found under: {checkpoint_dir}")
    if preference in {"latest", "newest"}:
        return ckpts[0]
    if preference == "best":
        topk_ckpts = [path for path in ckpts if path.name != "latest.ckpt"]
        return topk_ckpts[0] if topk_ckpts else ckpts[0]

    named = checkpoint_dir / preference
    if named.is_file():
        return named
    if not preference.endswith(".ckpt"):
        named = checkpoint_dir / f"{preference}.ckpt"
        if named.is_file():
            return named
    raise FileNotFoundError(
        f"Cannot resolve checkpoint preference '{preference}' under {checkpoint_dir}"
    )


def _load_dp3_policy(checkpoint: Path, device: str, use_ema: bool = True):
    cprint(f"[INFO] Loading OHM DP3 checkpoint: {checkpoint}", "cyan")
    payload = torch.load(checkpoint.open("rb"), pickle_module=dill, map_location="cpu")
    cfg = payload.get("cfg", payload.get("config"))
    if cfg is None:
        raise KeyError("Checkpoint payload has neither 'cfg' nor 'config'.")
    if isinstance(cfg, dict):
        cfg = OmegaConf.create(cfg)
    OmegaConf.set_struct(cfg, False)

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
    origins = _env_origins(env)
    if origins is None:
        return camera_pose
    localized = camera_pose.clone()
    localized[:, :3] -= origins
    return localized


def _localized_position(value: torch.Tensor, origins: torch.Tensor | None) -> torch.Tensor:
    if origins is None:
        return value
    origin = origins
    while origin.ndim < value.ndim:
        origin = origin.unsqueeze(1)
    return value - origin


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
    """Force eval-time randomization switches off while preserving non-random config."""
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
            if isinstance(child, bool) and _is_randomization_name(name):
                if child:
                    changed.append(path)
                object.__setattr__(value, name, False)
                continue
            changed.extend(_disable_randomization(child, path, seen))
        return changed

    if isinstance(value, dict):
        for key, child in list(value.items()):
            path = f"{prefix}.{key}"
            if isinstance(child, bool) and _is_randomization_name(str(key)):
                if child:
                    changed.append(path)
                value[key] = False
                continue
            changed.extend(_disable_randomization(child, path, seen))
    elif isinstance(value, (list, tuple)):
        for index, child in enumerate(value):
            changed.extend(_disable_randomization(child, f"{prefix}[{index}]", seen))
    return changed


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
    episode_start_steps: torch.Tensor | None = None,
    build_conditions: bool = True,
) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor], dict[str, torch.Tensor] | None]:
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
        num_object_points=obs_object_points,
        num_robot_points=obs_robot_points,
        num_terrain_points=obs_terrain_points,
    )
    if obs_pc is None:
        raise RuntimeError("Failed to build observation_pointcloud from ego camera.")

    origins = _env_origins(env)
    channels = {
        "robot_body_pos_w": _tensor_to_numpy(_localized_position(sim._rigid_body_pos, origins)),
        "robot_body_quat_w": _tensor_to_numpy(sim._rigid_body_rot),
        "robot_joint_pos": _tensor_to_numpy(sim.dof_pos),
        "reference_body_pos_w": _tensor_to_numpy(_localized_position(motion.body_pos_w, origins)),
        "reference_body_quat_w": _tensor_to_numpy(motion.body_quat_w),
    }
    camera_pose_np = _tensor_to_numpy(camera_pose)
    metadata = _metadata(env, motion)
    proprio, _ = _build_proprio(channels, metadata, camera_pose_np)

    robot_pos_cam, robot_quat_cam = transform_poses_to_camera(
        channels["robot_body_pos_w"],
        channels["robot_body_quat_w"],
        camera_pose_np,
    )
    robot_pc = build_robot_pointcloud(
        _as_object_pose(robot_pos_cam, robot_quat_cam),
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
    if not build_conditions:
        return policy_obs, {}, None

    def build_condition_for_steps(step_values: torch.Tensor) -> tuple[np.ndarray, np.ndarray]:
        saved_steps = motion.time_steps.clone()
        try:
            motion.time_steps[:] = step_values
            step_channels = {
                "reference_body_pos_w": _tensor_to_numpy(_localized_position(motion.body_pos_w, origins)),
                "reference_body_quat_w": _tensor_to_numpy(motion.body_quat_w),
            }
            step_motion_condition, _ = _build_motion_condition(
                step_channels,
                metadata,
                camera_pose_np,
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
                if ref_obj_pos_np.ndim == 2:
                    ref_obj_pos_np = ref_obj_pos_np[:, None, :]
                if ref_obj_quat_np.ndim == 2:
                    ref_obj_quat_np = ref_obj_quat_np[:, None, :]
                obj_pos_cam, obj_quat_cam = transform_poses_to_camera(
                    ref_obj_pos_np,
                    ref_obj_quat_np,
                    camera_pose_np,
                )
                step_object_pc = build_condition_pointcloud(
                    _as_object_pose(obj_pos_cam, obj_quat_cam),
                    object_mesh_paths,
                    templates,
                    sample_count=cond_object_points,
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
    # Match OHMDP3Dataset/SequenceSampler alignment. The observation history at
    # step t represents [t - n_obs_steps + 1, ..., t], so condition frame zero
    # must use that same sequence start rather than t itself.
    condition_start_steps = current_steps - int(cfg.n_obs_steps) + 1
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


def _assert_motion_starts_at_reference_start(env: Any) -> None:
    motion = _motion_command(env)
    if motion is None:
        raise RuntimeError("DP3 rollout requires the WBT motion_command state.")
    expected = motion.motion.motion_start_idx[motion.motion_ids]
    if not torch.equal(motion.time_steps, expected):
        raise RuntimeError(
            "Motion-file initialization did not start at the reference beginning: "
            f"time_steps={motion.time_steps.tolist()}, expected={expected.tolist()}"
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
    parser.add_argument("--run-dir", type=Path, default=DEFAULT_RUN_DIR)
    parser.add_argument("--checkpoint", type=Path, default=None, help="Explicit OHM DP3 .ckpt path.")
    parser.add_argument("--ckpt", default="latest", help="latest, newest, best, or filename in run-dir/checkpoints.")
    parser.add_argument("--num_envs", "--num-envs", type=int, default=1)
    parser.add_argument("--num_eval_steps", "--num-eval-steps", type=int, default=200)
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
        "--align-init-from-processed",
        action=argparse.BooleanOptionalAction,
        default=False,
        help=(
            "Replay/debug option: initialize simulator state from a processed trajectory. "
            "Normal DP3 eval initializes from the motion file."
        ),
    )
    parser.add_argument("--init-data", type=Path, default=None)
    parser.add_argument("--init-traj-idx", type=int, default=0)
    parser.add_argument("--init-frame-idx", type=int, default=0)
    parser.add_argument(
        "--require-exact-init-state",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Reject legacy processed data that lacks actual simulator state channels.",
    )
    parser.add_argument("--no-ema", action="store_true")
    parser.add_argument("--metrics-json", type=Path, default=None)
    return parser.parse_known_args(argv)


def main() -> None:
    init_eval_logging()
    args, tyro_args = parse_args()
    if not tyro_args:
        raise SystemExit(
            "Missing OHM experiment config. Pass an experiment preset and explicit env overrides, "
            "for example: exp:g1-29dof-wbt-w-object logger:disabled "
            "simulator.config.viewer.camera:fixed-camera-config."
        )
    python_bin = Path(sys.executable).resolve().parent
    os.environ["PATH"] = f"{python_bin}{os.pathsep}{os.environ.get('PATH', '')}"
    _set_all_seed(args.seed)

    dp3_checkpoint = (
        args.checkpoint.expanduser()
        if args.checkpoint is not None
        else _select_checkpoint(args.run_dir.expanduser(), args.ckpt)
    ).resolve()
    policy, cfg = _load_dp3_policy(dp3_checkpoint, args.device or "cuda:0", use_ema=not args.no_ema)
    student_metadata, student_data_tar = _read_student_dataset_metadata(cfg, dp3_checkpoint.parent.parent)
    if student_data_tar is not None:
        cprint(
            f"[INFO] Student dataset schema metadata: {student_data_tar} "
            "(not used for simulator initialization)",
            "cyan",
        )
    else:
        cprint("[WARN] Student dataset metadata tar not found; using ckpt shape_meta plus explicit CLI args.", "yellow")

    init_sample = None
    if args.align_init_from_processed:
        init_data_path = args.init_data or student_data_tar
        if init_data_path is None:
            raise FileNotFoundError(
                "Processed init data could not be inferred from the DP3 checkpoint. Pass --init-data."
            )
        init_key, init_arrays, init_metadata, init_dataset_metadata = load_processed_trajectory(
            init_data_path,
            args.init_traj_idx,
        )
        exact_fields = (
            "robot_root_state",
            "robot_joint_pos",
            "robot_joint_vel",
            "object_root_state",
            "motion_timestep",
        )
        missing_exact_fields = [name for name in exact_fields if name not in init_arrays]
        if missing_exact_fields and args.require_exact_init_state:
            raise KeyError(
                f"Processed init trajectory {init_key} is missing {missing_exact_fields}. "
                "Recollect and reprocess with the current pipeline."
            )
        if missing_exact_fields:
            cprint(
                f"[WARN] Legacy init trajectory is missing exact-state fields: {missing_exact_fields}",
                "yellow",
            )
        init_sample = (init_key, init_arrays, init_metadata, init_dataset_metadata)
        cprint(
            f"[INFO] Processed init source: {init_data_path}::{init_key} frame={args.init_frame_idx}",
            "cyan",
        )

    object_condition_timestep_offset = int(student_metadata.get("actual_condition_timestep_offset", 0))
    if object_condition_timestep_offset < 0:
        raise ValueError(
            "actual_condition_timestep_offset must be non-negative, got "
            f"{object_condition_timestep_offset}"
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
        f"obs_pc=object:{obs_object_points}+terrain:{obs_terrain_points}+robot:{obs_robot_points}; "
        f"cond_pc=object:{cond_object_points}+terrain:{cond_terrain_points}; "
        f"synthetic_robot_pc={robot_total} mode={robot_pointcloud_mode}; "
        "object_condition_source=motion_reference; "
        f"object_condition_timestep_offset={object_condition_timestep_offset}; "
        f"robot_pointcloud_path={robot_pointcloud_path}",
        "cyan",
    )

    run_dir = args.output_dir or (dp3_checkpoint.parent.parent / "eval_rollout")
    video_dir = run_dir / "videos"

    config = tyro.cli(AnnotatedExperimentConfig, args=tyro_args, config=TYRO_CONIFG)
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
    object.__setattr__(config, "randomization", RandomizationManagerCfg())
    disabled_randomization_fields = _disable_randomization(config)
    cprint(
        "[INFO] Env config source: explicit experiment preset/CLI args; overrides are "
        f"logger/video, use_pc=True, num_envs={args.num_envs}, headless={args.headless}, "
        f"seed={config.training.seed}, export_onnx=False, randomization=empty manager, all randomize* bools=False",
        "cyan",
    )
    if disabled_randomization_fields:
        cprint(f"[INFO] Disabled randomization fields: {disabled_randomization_fields}", "cyan")

    env = None
    simulation_app = None
    video_recorder = None
    try:
        _install_isaaclab_51_plane_compat()
        env, device, simulation_app = setup_simulation_environment(config, device=args.device, allow_pc=True)
        _restore_default_grid_visual()
        _assert_pointcloud_env(env)
        policy.to(device)
        env.reset_all()
        obs = _reset_eval_envs_without_advancing_motion(env)
        del obs
        init_alignment_info = None
        if init_sample is not None:
            init_key, init_arrays, init_metadata, init_dataset_metadata = init_sample
            init_alignment_info = _align_initial_state_from_processed(
                env,
                init_arrays,
                init_metadata,
                init_dataset_metadata,
                frame_idx=args.init_frame_idx,
            )
            cprint(f"[INFO] Initial state alignment ({init_key}): {init_alignment_info}", "cyan")
            if args.require_exact_init_state:
                expected_sources = {
                    "robot_root_source": "robot_root_state",
                    "object_source": "object_root_state",
                }
                source_errors = {
                    name: init_alignment_info.get(name)
                    for name, expected in expected_sources.items()
                    if init_alignment_info.get(name) != expected
                }
                alignment_errors = {
                    name: float(init_alignment_info.get(name, float("inf")))
                    for name in (
                        "robot_root_pose_error",
                        "robot_joint_pos_error",
                        "object_root_pose_error",
                    )
                    if float(init_alignment_info.get(name, float("inf"))) > 1.0e-5
                }
                if source_errors or alignment_errors:
                    raise RuntimeError(
                        "Exact processed-state initialization failed: "
                        f"sources={source_errors}, errors={alignment_errors}"
                    )
        else:
            _assert_motion_starts_at_reference_start(env)
            cprint(
                "[INFO] Initial state source: motion/reference timestep 0 "
                "(processed samples are not used for simulator state)",
                "cyan",
            )
        eval_motion = _motion_command(env)
        if eval_motion is None:
            raise RuntimeError("DP3 rollout requires the WBT motion_command state.")
        episode_start_steps = eval_motion.time_steps.clone()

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
        horizon = int(cfg.horizon)
        n_action_steps = int(cfg.n_action_steps)
        action_dim = int(cfg.policy.shape_meta.action.shape[0])
        cprint(
            f"[INFO] Eval config: n_obs_steps={n_obs_steps}, horizon={horizon}, "
            f"n_action_steps={n_action_steps}, action_dim={action_dim}",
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
            episode_start_steps=episode_start_steps,
            build_conditions=False,
        )
        proprio_buffer = first_obs["proprio"].unsqueeze(1).expand(-1, n_obs_steps, -1).clone()
        obs_pc_buffer = first_obs["observation_pointcloud"].unsqueeze(1).expand(-1, n_obs_steps, -1, -1).clone()
        robot_pc_buffer = first_obs["synthetic_robot_pointcloud"].unsqueeze(1).expand(-1, n_obs_steps, -1, -1).clone()

        ep_ret = torch.zeros(env.num_envs, device=device)
        ep_len = torch.zeros(env.num_envs, device=device)
        finished_ep_returns: list[float] = []
        finished_ep_lengths: list[float] = []
        action_chunk = None
        action_chunk_idx = 0

        for step_idx in range(args.num_eval_steps):
            if step_idx % 10 == 0:
                cprint(f"=== Step {step_idx}/{args.num_eval_steps} ===", "blue")

            needs_policy = action_chunk is None or action_chunk_idx >= n_action_steps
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
                episode_start_steps=episode_start_steps,
                build_conditions=needs_policy,
            )
            proprio_buffer = torch.cat([proprio_buffer[:, 1:], current_obs["proprio"].unsqueeze(1)], dim=1)
            obs_pc_buffer = torch.cat(
                [obs_pc_buffer[:, 1:], current_obs["observation_pointcloud"].unsqueeze(1)],
                dim=1,
            )
            robot_pc_buffer = torch.cat(
                [robot_pc_buffer[:, 1:], current_obs["synthetic_robot_pointcloud"].unsqueeze(1)],
                dim=1,
            )

            if needs_policy:
                policy_obs = {
                    "proprio": proprio_buffer,
                    "observation_pointcloud": obs_pc_buffer,
                    "synthetic_robot_pointcloud": robot_pc_buffer,
                }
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
                action_chunk = result["action"]
                action_chunk_idx = 0

            actions = action_chunk[:, action_chunk_idx]
            action_chunk_idx += 1
            if actions.shape[-1] != env.dim_actions:
                raise RuntimeError(
                    f"DP3 action dim {actions.shape[-1]} does not match env.dim_actions {env.dim_actions}."
                )

            obs_dict, rewards, dones, extras = env.step({"actions": actions})
            del obs_dict
            ep_ret += rewards
            ep_len += 1

            finished = dones.bool()
            if torch.any(finished):
                finished_ep_returns.extend(ep_ret[finished].detach().cpu().numpy().tolist())
                finished_ep_lengths.extend(ep_len[finished].detach().cpu().numpy().tolist())
                ep_ret[finished] = 0.0
                ep_len[finished] = 0.0
                action_chunk = None
                if init_sample is not None:
                    _, init_arrays, init_metadata, init_dataset_metadata = init_sample
                    finished_env_ids = torch.nonzero(finished, as_tuple=False).flatten()
                    _align_initial_state_from_processed(
                        env,
                        init_arrays,
                        init_metadata,
                        init_dataset_metadata,
                        frame_idx=args.init_frame_idx,
                        env_ids=finished_env_ids,
                    )
                else:
                    finished_env_ids = torch.nonzero(finished, as_tuple=False).flatten()
                episode_start_steps[finished_env_ids] = eval_motion.time_steps[finished_env_ids]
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
                    episode_start_steps=episode_start_steps,
                    build_conditions=False,
                )
                proprio_buffer[finished] = reset_obs["proprio"][finished].unsqueeze(1).expand(-1, n_obs_steps, -1)
                obs_pc_buffer[finished] = reset_obs["observation_pointcloud"][finished].unsqueeze(1).expand(
                    -1, n_obs_steps, -1, -1
                )
                robot_pc_buffer[finished] = reset_obs["synthetic_robot_pointcloud"][finished].unsqueeze(1).expand(
                    -1, n_obs_steps, -1, -1
                )

        metrics = {
            "checkpoint": str(dp3_checkpoint),
            "num_envs": int(env.num_envs),
            "num_eval_steps": int(args.num_eval_steps),
            "finished_episodes": len(finished_ep_returns),
            "mean_reward": float(np.mean(finished_ep_returns)) if finished_ep_returns else 0.0,
            "mean_ep_length": float(np.mean(finished_ep_lengths)) if finished_ep_lengths else 0.0,
            "video_dir": str(video_dir) if args.video else None,
            "student_data_tar": str(student_data_tar) if student_data_tar is not None else None,
            "init_data_tar": (
                str(args.init_data or student_data_tar)
                if args.align_init_from_processed
                else None
            ),
            "init_trajectory_index": args.init_traj_idx if args.align_init_from_processed else None,
            "init_frame_index": args.init_frame_idx if args.align_init_from_processed else None,
            "initial_state_alignment": init_alignment_info,
            "object_condition_source": "motion_reference",
            "object_condition_timestep_offset": object_condition_timestep_offset,
            "obs_point_counts": {
                "object": obs_object_points,
                "terrain": obs_terrain_points,
                "robot": obs_robot_points,
            },
            "cond_point_counts": {
                "object": cond_object_points,
                "terrain": cond_terrain_points,
            },
            "robot_pointcloud_mode": robot_pointcloud_mode,
        }
        cprint("==== OHM DP3 Rollout Evaluation Results ====", "magenta")
        cprint(json.dumps(metrics, indent=2), "magenta")
        metrics_path = args.metrics_json or (run_dir / "metrics.json")
        metrics_path.parent.mkdir(parents=True, exist_ok=True)
        metrics_path.write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    finally:
        if video_recorder is not None:
            video_recorder.cleanup()
        if simulation_app is not None:
            close_simulation_app(simulation_app)


if __name__ == "__main__":
    main()
