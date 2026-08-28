#!/usr/bin/env python3
"""Replay OHM processed distillation actions in an OHM simulation env.

The env is configured the same way as training scripts: pass an experiment
subcommand plus tyro overrides after this script's replay options.

Example:
  python scripts/distill/replay_distill_data.py \
    --data data/collect/processed/woodchair_002_w_hands/data.tar \
    --traj-idx 0 --num-steps 200 --video \
    exp:g1-29dof-wbt-w-object \
    logger:disabled \
    simulator.config.viewer.camera:fixed-camera-config \
    --robot.object.object_urdf_path assets/objects/woodchair/woodchair.urdf \
    --command.setup-terms.motion-command.params.motion-config.motion-file \
      data/retargeting/converted_res/object_interaction/sub3_woodchair_002_mj_w_obj.npz \
    --training.num-envs 1 --training.headless True
"""

from __future__ import annotations

import argparse
import io
import json
import sys
import tarfile
from dataclasses import fields, is_dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np
import torch
import tyro
from termcolor import cprint

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from ohm.rl.config_types.video import CartesianCameraConfig, FixedCameraConfig
from ohm.rl.config_values.experiment import AnnotatedExperimentConfig
from ohm.rl.config_types.termination import TerminationManagerCfg
from ohm.rl.utils.eval_utils import init_eval_logging
from ohm.rl.utils.sim_utils import close_simulation_app, setup_simulation_environment
from ohm.rl.utils.tyro_utils import TYRO_CONIFG
from ohm.distill.dp3.pointcloud_utils import (
    TemplateLibrary,
    build_condition_pointcloud,
    heading_rotation_from_quat_xyzw,
    quat_xyzw_to_matrix,
)


def _load_npy_bytes(data: bytes) -> np.ndarray:
    return np.load(io.BytesIO(data), allow_pickle=False)


def _load_json_bytes(data: bytes) -> dict[str, Any]:
    return json.loads(data.decode("utf-8"))


def _member_key_and_suffix(name: str) -> tuple[str, str] | None:
    if "/" in name:
        key, suffix = name.split("/", 1)
        return key, suffix
    if "." in name and not name.startswith("_"):
        key, suffix = name.split(".", 1)
        return key, suffix
    return None


def load_processed_trajectory(
    data_path: str | Path,
    traj_idx: int,
) -> tuple[str, dict[str, np.ndarray], dict[str, Any], dict[str, Any]]:
    path = Path(data_path).expanduser()
    if path.is_dir():
        path = path / "data.tar"
    if not path.is_file():
        raise FileNotFoundError(f"Processed data tar not found: {path}")

    dataset_metadata: dict[str, Any] = {}
    with tarfile.open(path, "r:*") as archive:
        grouped: dict[str, dict[str, tarfile.TarInfo]] = {}
        for member in archive.getmembers():
            if not member.isfile():
                continue
            if member.name == "_dataset_metadata.json":
                handle = archive.extractfile(member)
                if handle is not None:
                    dataset_metadata = json.loads(handle.read().decode("utf-8"))
                continue
            parsed = _member_key_and_suffix(member.name)
            if parsed is None:
                continue
            key, suffix = parsed
            grouped.setdefault(key, {})[suffix] = member

        keys = sorted(key for key in grouped if key.startswith("trajectory_"))
        if not keys:
            raise FileNotFoundError(f"No trajectory samples found in {path}")
        if traj_idx < 0 or traj_idx >= len(keys):
            raise IndexError(f"traj_idx={traj_idx} out of range; dataset has {len(keys)} trajectories")

        key = keys[traj_idx]
        arrays: dict[str, np.ndarray] = {}
        metadata: dict[str, Any] = {}
        for suffix, member in grouped[key].items():
            handle = archive.extractfile(member)
            if handle is None:
                continue
            data = handle.read()
            if suffix == "metadata.json":
                metadata = _load_json_bytes(data)
            elif suffix.endswith(".npy"):
                arrays[suffix.removesuffix(".npy")] = _load_npy_bytes(data)
    return key, arrays, metadata, dataset_metadata


def _require_replay_arrays(arrays: dict[str, np.ndarray]) -> np.ndarray:
    if "actions" not in arrays:
        raise KeyError("Processed sample is missing actions.npy")
    actions = np.asarray(arrays["actions"], dtype=np.float32)
    if actions.ndim != 2:
        actions = actions.reshape(actions.shape[0], -1)
    if not np.isfinite(actions).all():
        raise ValueError("actions.npy contains non-finite values")
    return actions


def _body_index(names: list[str], requested: str = "pelvis") -> int:
    exact = [i for i, name in enumerate(names) if name.lower() == requested]
    if exact:
        return exact[0]
    matches = [i for i, name in enumerate(names) if requested in name.lower()]
    if not matches:
        raise KeyError(f"Could not find {requested!r} in body names {names}")
    return matches[0]


def _prepare_condition_pointcloud_comparison(
    arrays: dict[str, np.ndarray],
    sample_metadata: dict[str, Any],
    dataset_metadata: dict[str, Any],
) -> tuple[np.ndarray, np.ndarray, dict[str, float]]:
    """Return actual hindsight and expected reference PCs in env-local space.

    Row ``t`` is the transition/action row.  The actual branch is the stored
    object(t+1) expressed in actual pelvis(t+1); the reference branch is the
    expected object(t+1) expressed in reference pelvis(t+1).  Both are mapped
    back to the same env-local frame only for visualization.
    """
    actual_condition_applied = sample_metadata.get(
        "actual_object_condition_applied",
        dataset_metadata.get(
            "actual_object_condition_applied",
            sample_metadata.get(
                "actual_condition_applied",
                dataset_metadata.get(
                    "actual_condition_applied",
                    sample_metadata.get(
                        "use_actual_object_condition",
                        dataset_metadata.get("use_actual_object_condition", False),
                    ),
                ),
            ),
        ),
    )
    if actual_condition_applied is None:
        actual_condition_applied = sample_metadata.get(
            "use_actual_object_condition",
            dataset_metadata.get("use_actual_object_condition", False),
        )
    if not bool(actual_condition_applied):
        raise ValueError(
            "Condition-PC comparison requires processed data built with "
            "use_actual_object_condition=True."
        )
    actual_pc = arrays.get("condition_object_pointcloud")
    actual_base_pose = arrays.get("actual_condition_base_pose")
    # Backward compatibility for processed archives that stored every body at
    # t+offset before the compact base-pose channel was introduced.
    next_base_pos = arrays.get("next_robot_body_pos_w")
    next_base_quat = arrays.get("next_robot_body_quat_w")
    reference_obj_pos = arrays.get("next_reference_object_pos_w")
    reference_obj_quat = arrays.get("next_reference_object_quat_w")
    reference_body_pos = arrays.get("next_reference_body_pos_w")
    reference_body_quat = arrays.get("next_reference_body_quat_w")
    has_actual_base = actual_base_pose is not None or (
        next_base_pos is not None and next_base_quat is not None
    )
    if actual_pc is None or not has_actual_base or any(
        value is None
        for value in (
            reference_obj_pos,
            reference_obj_quat,
            reference_body_pos,
            reference_body_quat,
        )
    ):
        raise KeyError(
            "Condition-PC comparison requires condition_object_pointcloud plus "
            "the actual condition base pose and next reference object/pelvis poses. "
            "Reprocess with the current processor."
        )
    actual_pc = np.asarray(actual_pc, dtype=np.float32)
    if actual_base_pose is not None:
        actual_base_pose = np.asarray(actual_base_pose, dtype=np.float32)
        actual_base_pos = actual_base_pose[:, :3]
        actual_base_quat = actual_base_pose[:, 3:7]
    else:
        next_base_pos = np.asarray(next_base_pos, dtype=np.float32)
        next_base_quat = np.asarray(next_base_quat, dtype=np.float32)
        body_names = [
            str(v)
            for v in sample_metadata.get(
                "body_names", dataset_metadata.get("body_names", [])
            )
        ]
        actual_base = _body_index(body_names)
        actual_base_pos = next_base_pos[:, actual_base]
        actual_base_quat = next_base_quat[:, actual_base]
    reference_obj_pos = np.asarray(reference_obj_pos, dtype=np.float32)
    reference_obj_quat = np.asarray(reference_obj_quat, dtype=np.float32)
    reference_body_pos = np.asarray(reference_body_pos, dtype=np.float32)
    reference_body_quat = np.asarray(reference_body_quat, dtype=np.float32)
    length = min(
        actual_pc.shape[0], actual_base_pos.shape[0], actual_base_quat.shape[0],
        reference_obj_pos.shape[0], reference_obj_quat.shape[0],
        reference_body_pos.shape[0], reference_body_quat.shape[0],
    )
    actual_pc = actual_pc[:length]
    tracked_names = [str(v) for v in sample_metadata.get("tracked_body_names", dataset_metadata.get("tracked_body_names", []))]
    reference_base = _body_index(tracked_names)
    actual_pc = actual_pc[:, :int(sample_metadata.get("num_object_condition_points", dataset_metadata.get("num_object_condition_points", actual_pc.shape[1])))]
    actual_heading = heading_rotation_from_quat_xyzw(actual_base_quat[:length])
    actual_world = (
        np.einsum("tij,tnj->tni", actual_heading, actual_pc)
        + actual_base_pos[:length, None, :]
    )

    ref_object_pos = reference_obj_pos.reshape(length, -1, 3)[:, :1]
    ref_object_quat = reference_obj_quat.reshape(length, -1, 4)[:, :1]
    ref_base_pos = reference_body_pos[:, reference_base]
    ref_base_quat = reference_body_quat[:, reference_base]
    ref_heading = heading_rotation_from_quat_xyzw(ref_base_quat)
    object_mesh_paths = tuple(
        sample_metadata.get("object_mesh_paths", dataset_metadata.get("object_mesh_paths", []))
    )
    if not object_mesh_paths:
        raise KeyError("Condition-PC comparison needs object_mesh_paths in processed metadata")
    ref_local_pos = np.einsum("tij,tnj->tni", np.swapaxes(ref_heading, -1, -2), ref_object_pos - ref_base_pos[:, None, :])
    ref_local_quat = np.einsum(
        "tij,tnjk->tnik", np.swapaxes(ref_heading, -1, -2), quat_xyzw_to_matrix(ref_object_quat)
    )
    from ohm.distill.dp3.pointcloud_utils import matrix_to_quat_xyzw
    ref_local_quat = matrix_to_quat_xyzw(ref_local_quat)
    reference_local_pc = build_condition_pointcloud(
        np.concatenate([ref_local_pos, ref_local_quat], axis=-1),
        object_mesh_paths,
        TemplateLibrary(),
        sample_count=actual_pc.shape[1],
    )
    expected_world = np.einsum("tij,tnj->tni", ref_heading, reference_local_pc) + ref_base_pos[:, None, :]
    centroid_error = np.linalg.norm(actual_world.mean(axis=1) - expected_world.mean(axis=1), axis=-1)
    point_error = np.linalg.norm(actual_world - expected_world, axis=-1)
    metrics = {
        "mean_centroid_error_m": float(centroid_error.mean()),
        "max_centroid_error_m": float(centroid_error.max()),
        "mean_corresponding_point_error_m": float(point_error.mean()),
        "p95_corresponding_point_error_m": float(np.percentile(point_error, 95)),
    }
    return actual_world, expected_world, metrics


def _resolve_delta_action_mode(
    cli_value: bool | None,
    sample_metadata: dict[str, Any],
    dataset_metadata: dict[str, Any],
) -> tuple[bool, str]:
    """Cross-check the CLI and processed-data action representation."""
    declared: list[tuple[str, bool]] = []
    if "use_delta_action" in dataset_metadata:
        declared.append(("dataset metadata", bool(dataset_metadata["use_delta_action"])))
    if "use_delta_action" in sample_metadata:
        declared.append(("sample metadata", bool(sample_metadata["use_delta_action"])))
    if cli_value is not None:
        declared.append(("CLI", bool(cli_value)))

    use_delta_action = declared[0][1] if declared else False
    if any(value != use_delta_action for _, value in declared[1:]):
        values = ", ".join(f"{source}={value}" for source, value in declared)
        raise ValueError(f"Delta-action contract mismatch: {values}")

    metadata = {**dataset_metadata, **sample_metadata}
    action_type = str(
        metadata.get(
            "action_type",
            "joint_position_delta_action" if use_delta_action else "absolute_action",
        )
    )
    expected_type = "joint_position_delta_action" if use_delta_action else "absolute_action"
    if action_type != expected_type:
        raise ValueError(
            f"Processed use_delta_action={use_delta_action}, but action_type={action_type!r}; "
            f"expected {expected_type!r}."
        )
    if use_delta_action:
        units = metadata.get("action_units")
        reference = metadata.get("delta_action_reference")
        scaling = metadata.get("delta_action_scaling")
        target_limit = metadata.get("delta_target_joint_limit")
        if (
            units != "normalized_delta_action"
            or reference != "current_robot_joint_position"
            or scaling != "expert_absolute_action_scales"
            or target_limit != "soft"
        ):
            raise ValueError(
                "Delta replay requires normalized, action-scaled deltas and a soft-limit "
                "target contract; got "
                f"units={units!r}, reference={reference!r}, scaling={scaling!r}, "
                f"target_limit={target_limit!r}."
            )
    return use_delta_action, action_type


def _resolve_trajectory_randomization_mode(
    sample_metadata: dict[str, Any],
    dataset_metadata: dict[str, Any],
) -> bool:
    declared: list[tuple[str, bool]] = []
    if "randomize_trajectory" in dataset_metadata:
        declared.append(("dataset metadata", bool(dataset_metadata["randomize_trajectory"])))
    if "randomize_trajectory" in sample_metadata:
        declared.append(("sample metadata", bool(sample_metadata["randomize_trajectory"])))
    randomize_trajectory = declared[0][1] if declared else False
    if any(value != randomize_trajectory for _, value in declared[1:]):
        values = ", ".join(f"{source}={value}" for source, value in declared)
        raise ValueError(f"Trajectory-randomization contract mismatch: {values}")
    if randomize_trajectory:
        metadata = {**dataset_metadata, **sample_metadata}
        if not bool(metadata.get("validate_trajectory", False)):
            raise ValueError(
                "Processed randomize_trajectory=True data is not declared validated"
            )
    return randomize_trajectory


def _set_replay_trajectory_mode(config: Any, randomize_trajectory: bool) -> None:
    """Configure the inherited WBT/PC manager before simulator construction."""
    term = config.command.setup_terms["motion_command"]
    motion_cfg = term.params["motion_config"]
    object.__setattr__(motion_cfg, "randomize_trajectory", randomize_trajectory)
    # Replay restores the recorded validated buffers below. Re-running IK here
    # would sample and validate a different augmentation.
    object.__setattr__(motion_cfg, "validate_trajectory", False)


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
            f"Processed use_delta_action={use_delta_action}, but action terms are {funcs}. "
            f"Select {expected}."
        )


def _validate_base_pose_contract(
    arrays: dict[str, np.ndarray],
    sample_metadata: dict[str, Any],
    dataset_metadata: dict[str, Any],
) -> tuple[bool, bool]:
    """Validate the processed-data layout without using it to drive replay state."""
    declarations: list[tuple[str, bool]] = []
    for source, metadata in (
        ("dataset metadata", dataset_metadata),
        ("sample metadata", sample_metadata),
    ):
        if "with_base" in metadata:
            declarations.append((source, bool(metadata["with_base"])))
    if declarations and any(value != declarations[0][1] for _, value in declarations[1:]):
        values = ", ".join(f"{source}={value}" for source, value in declarations)
        raise ValueError(f"with_base metadata mismatch: {values}")

    observed_dims = {
        name: int(np.asarray(arrays[name]).shape[-1])
        for name in ("proprio", "proprioception", "motion_condition")
        if name in arrays and np.asarray(arrays[name]).ndim >= 1
    }
    inferred_with_base = any(
        observed_dims.get(name) == dim
        for name, dim in (("proprio", 64), ("proprioception", 64), ("motion_condition", 62))
    )
    with_base = declarations[0][1] if declarations else inferred_with_base

    metadata = {**dataset_metadata, **sample_metadata}
    relative_pose_to_base = bool(metadata.get("relative_pose_to_base", False))
    include_vel = bool(metadata.get("include_vel", False))
    include_prev = bool(metadata.get("include_prev", False))
    if relative_pose_to_base and not with_base:
        raise ValueError("relative_pose_to_base=True requires with_base=True")

    expected_proprio_dim = (64 if with_base else 57) + (
        35 if include_vel else 0
    ) + (29 if include_prev else 0)
    expected_dims = {
        "proprio": expected_proprio_dim,
        "proprioception": expected_proprio_dim,
        "motion_condition": 62 if with_base else 58,
    }
    mismatches = {
        name: (observed_dim, expected_dims[name])
        for name, observed_dim in observed_dims.items()
        if observed_dim != expected_dims[name]
    }
    if mismatches:
        details = ", ".join(
            f"{name}: observed {observed}, expected {expected}"
            for name, (observed, expected) in mismatches.items()
        )
        raise ValueError(
            f"Processed base-pose layout is inconsistent with with_base={with_base}: {details}"
        )
    return with_base, relative_pose_to_base


def _validate_runtime_delta_contract(
    env: Any,
    sample_metadata: dict[str, Any],
    dataset_metadata: dict[str, Any],
) -> None:
    metadata = {**dataset_metadata, **sample_metadata}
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
            "Processed delta action scales do not match the replay controller: "
            f"processed={expected_scales.detach().cpu().tolist()}, "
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
        raise ValueError("Processed delta target limits do not match the replay environment")


def _parse_vec3(text: str) -> list[float]:
    values = [float(item.strip()) for item in text.split(",")]
    if len(values) != 3:
        raise ValueError(f"Expected comma-separated xyz triple, got: {text!r}")
    return values


def _is_randomization_name(name: str) -> bool:
    lowered = name.lower()
    return "randomize" in lowered or "randomization" in lowered


def _disable_randomization(value: Any, prefix: str = "config", seen: set[int] | None = None) -> list[str]:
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


def _configure_logger(args: argparse.Namespace, config: Any) -> Any:
    logger_cfg = config.logger
    if not args.video:
        return config

    video_dir = Path(args.video_dir or Path(args.data).expanduser().resolve().parent / "replay_videos")
    video_dir.mkdir(parents=True, exist_ok=True)
    if args.video_camera_mode == "fixed":
        camera = FixedCameraConfig(
            position=_parse_vec3(args.video_camera_position),
            target=_parse_vec3(args.video_camera_target),
        )
    else:
        camera = CartesianCameraConfig(
            offset=_parse_vec3(args.video_camera_offset),
            target_offset=_parse_vec3(args.video_camera_target_offset),
            tracking_body_name=args.video_tracking_body,
            smoothing=args.video_camera_smoothing,
        )
    logger_cfg = replace(
        logger_cfg,
        video=replace(
            logger_cfg.video,
            enabled=True,
            interval=1,
            continuous=True,
            auto_start=False,
            video_length=args.video_length,
            width=args.video_width,
            height=args.video_height,
            upload_to_wandb=False,
            save_dir=str(video_dir),
            camera=camera,
        ),
    )
    cprint(f"[INFO] Replay videos will be saved to {video_dir}", "cyan")
    return replace(config, logger=logger_cfg)


def parse_replay_args(argv: list[str]) -> tuple[argparse.Namespace, list[str]]:
    parser = argparse.ArgumentParser(
        description=(
            "Replay OHM processed distillation actions. Script options must appear before "
            "the OHM experiment subcommand and tyro overrides."
        )
    )
    parser.add_argument("--data", required=True, help="Processed data.tar or directory containing data.tar")
    parser.add_argument("--traj-idx", "--traj_idx", type=int, default=0)
    parser.add_argument("--num-steps", "--num_steps", type=int, default=None)
    parser.add_argument("--device", default=None)
    parser.add_argument("--use-pc", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument(
        "--use-delta-action",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Validate processed action mode and require the matching OHM controller.",
    )
    parser.add_argument("--replay-mode", choices=("state", "action"), default="action")
    parser.add_argument(
        "--state-reanchor-interval",
        "--state_reanchor_interval",
        type=int,
        default=0,
        help=(
            "For action replay, restore the recorded robot/object state every N frames "
            "before applying that frame's action. 1 validates every recorded controller "
            "transition; 0 preserves fully open-loop action replay."
        ),
    )
    parser.add_argument(
        "--delta-replay-mode",
        choices=("recorded-target", "recorded-delta"),
        default="recorded-target",
        help=(
            "For delta data, either reconstruct each recorded safe joint target and "
            "re-anchor the delta to the live joints (recommended), or send the recorded "
            "delta open-loop for debugging."
        ),
    )
    parser.add_argument("--disable-randomization", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--disable-termination", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--log-interval", type=int, default=10)
    parser.add_argument("--metrics-json", default=None)
    parser.add_argument("--video", action="store_true", default=False)
    parser.add_argument("--video-dir", default=None)
    parser.add_argument(
        "--video-length",
        type=int,
        default=None,
        help="Recorded video length; defaults to the actual number of replayed trajectory frames.",
    )
    parser.add_argument("--video-width", type=int, default=1280)
    parser.add_argument("--video-height", type=int, default=720)
    parser.add_argument("--video-camera-mode", choices=("fixed", "tracking"), default="fixed")
    parser.add_argument("--video-camera-position", default="2.5,-2.5,1.6")
    parser.add_argument("--video-camera-target", default="0.0,0.0,0.8")
    parser.add_argument("--video-camera-offset", default="2.0,2.0,1.0")
    parser.add_argument("--video-camera-target-offset", default="0.0,0.0,0.3")
    parser.add_argument("--video-tracking-body", default="auto")
    parser.add_argument("--video-camera-smoothing", type=float, default=0.95)
    parser.add_argument(
        "--visualize-condition-pc",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Overlay actual hindsight object PC (red) and expected reference PC (cyan).",
    )
    parser.add_argument("--condition-pc-point-radius", type=float, default=0.006)
    return parser.parse_known_args(argv)


def _as_frame_torch(
    arrays: dict[str, np.ndarray],
    name: str,
    device: torch.device | str,
    frame_idx: int = 0,
) -> torch.Tensor | None:
    value = arrays.get(name)
    if value is None or len(value) == 0:
        return None
    index = min(max(frame_idx, 0), len(value) - 1)
    return torch.as_tensor(value[index], device=device, dtype=torch.float32)


def _as_first_torch(arrays: dict[str, np.ndarray], name: str, device: torch.device | str) -> torch.Tensor | None:
    return _as_frame_torch(arrays, name, device, 0)


def _estimate_root_velocity_from_body_arrays(
    arrays: dict[str, np.ndarray],
    sample_metadata: dict[str, Any],
    dataset_metadata: dict[str, Any],
    device: torch.device | str,
    frame_idx: int = 0,
) -> tuple[torch.Tensor, torch.Tensor] | None:
    body_pos = arrays.get("reference_root_pos_w", arrays.get("robot_body_pos_w"))
    body_quat = arrays.get("reference_root_quat_w", arrays.get("robot_body_quat_w"))
    if body_pos is None or body_quat is None or len(body_pos) < 2:
        return None
    frame_idx = min(max(frame_idx, 0), len(body_pos) - 2)
    dt = float(sample_metadata.get("dt", dataset_metadata.get("dt", 0.02)) or 0.02)
    if dt <= 0:
        dt = 0.02
    p0 = torch.as_tensor(body_pos[frame_idx] if body_pos.ndim == 2 else body_pos[frame_idx, 0], device=device, dtype=torch.float32)
    p1 = torch.as_tensor(body_pos[frame_idx + 1] if body_pos.ndim == 2 else body_pos[frame_idx + 1, 0], device=device, dtype=torch.float32)
    q0 = torch.as_tensor(body_quat[frame_idx] if body_quat.ndim == 2 else body_quat[frame_idx, 0], device=device, dtype=torch.float32)
    q1 = torch.as_tensor(body_quat[frame_idx + 1] if body_quat.ndim == 2 else body_quat[frame_idx + 1, 0], device=device, dtype=torch.float32)
    lin_vel = (p1 - p0) / dt

    # Quaternion convention is xyzw. Approximate world angular velocity from q1 * inv(q0).
    q0_inv = torch.stack([-q0[0], -q0[1], -q0[2], q0[3]])
    x1, y1, z1, w1 = q1
    x2, y2, z2, w2 = q0_inv
    dq = torch.stack([
        w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
        w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
    ])
    dq = dq / torch.clamp(torch.linalg.norm(dq), min=1e-8)
    if dq[3] < 0:
        dq = -dq
    sin_half = torch.clamp(torch.linalg.norm(dq[:3]), min=1e-8)
    angle = 2.0 * torch.atan2(sin_half, torch.clamp(dq[3], min=-1.0, max=1.0))
    axis = dq[:3] / sin_half
    ang_vel = axis * angle / dt
    return lin_vel, ang_vel


def _set_motion_timestep_from_processed(
    env: Any,
    arrays: dict[str, np.ndarray],
    frame_idx: int = 0,
    env_ids: torch.Tensor | None = None,
) -> int | None:
    motion_command = getattr(getattr(env, "command_manager", None), "get_state", lambda _name: None)("motion_command")
    if motion_command is None:
        return None
    if env_ids is None:
        env_ids = torch.arange(env.num_envs, device=env.device, dtype=torch.long)

    replay_start = getattr(motion_command, "_processed_replay_start_step", None)
    replay_end = getattr(motion_command, "_processed_replay_end_step", None)
    replay_host = getattr(motion_command, "_processed_replay_host_index", None)
    if replay_start is not None and replay_end is not None and replay_host is not None:
        local_step = min(max(int(frame_idx), 0), int(replay_end) - int(replay_start) - 1)
        timestep = int(replay_start) + local_step
        motion_command.motion_ids[env_ids] = int(replay_host)
    elif "motion_timestep" in arrays:
        motion_steps = np.asarray(arrays["motion_timestep"]).reshape(-1)
        timestep = int(motion_steps[min(max(frame_idx, 0), len(motion_steps) - 1)])
    else:
        # Legacy processed tars did not preserve raw motion_timestep. Do not infer it
        # from root position: repeated/nearby poses can map to the wrong end of the clip.
        timestep = 0

    motion_start = getattr(motion_command.motion, "motion_start_idx", None)
    motion_end = getattr(motion_command.motion, "motion_end_idx", None)
    if replay_start is None and motion_start is not None and motion_end is not None:
        motion_ids = ((motion_start <= timestep) & (timestep < motion_end)).nonzero(as_tuple=False).flatten()
        motion_id = int(motion_ids[0].item()) if motion_ids.numel() else 0
        motion_command.motion_ids[env_ids] = motion_id
        end = int(motion_end[motion_id].item())
        timestep = min(timestep, end - 2)
    motion_command.time_steps[env_ids] = timestep
    if hasattr(motion_command, "step"):
        # Recompute relative reference targets for the aligned command timestep without advancing.
        # MotionCommand.step() advances, so leave recomputation to the next env step.
        pass
    return timestep


def _install_processed_augmented_reference(
    env: Any,
    arrays: dict[str, np.ndarray],
    sample_metadata: dict[str, Any],
    dataset_metadata: dict[str, Any],
    randomize_trajectory: bool,
) -> dict[str, Any]:
    """Restore the exact validated MotionCommand buffers saved at collection."""
    if not randomize_trajectory:
        return {"installed": False, "reference": "runtime_reference"}

    motion_command = getattr(
        getattr(env, "command_manager", None), "get_state", lambda _name: None
    )("motion_command")
    if motion_command is None:
        raise RuntimeError("Replay environment has no motion_command")
    required = (
        "reference_joint_pos",
        "reference_body_pos_w",
        "reference_body_quat_w",
        "reference_object_pos_w",
        "reference_object_quat_w",
        "contact",
        "trajectory_global_rotation_quat",
        "trajectory_global_translation",
        "trajectory_global_rotation_center",
        "trajectory_rotation_quat",
        "trajectory_translation",
        "trajectory_rotation_center",
        "trajectory_root_rotation_quat",
        "trajectory_root_translation",
        "trajectory_root_rotation_center",
        "trajectory_ankle_rotation_quat",
        "trajectory_ankle_translation",
        "trajectory_ankle_rotation_center",
    )
    missing = [name for name in required if name not in arrays]
    if missing:
        raise KeyError(
            f"Processed augmented replay is missing recorded reference arrays {missing}"
        )

    device = env.device
    num_envs = int(env.num_envs)
    joint = torch.as_tensor(
        arrays["reference_joint_pos"], device=device, dtype=motion_command.motion.joint_pos.dtype
    )
    body_pos = torch.as_tensor(
        arrays["reference_body_pos_w"], device=device, dtype=motion_command.motion.body_pos_w.dtype
    )
    body_quat = torch.as_tensor(
        arrays["reference_body_quat_w"], device=device, dtype=motion_command.motion.body_quat_w.dtype
    )
    contact = torch.as_tensor(arrays["contact"], device=device, dtype=torch.bool)
    actual_condition_offset = int(
        sample_metadata.get(
            "actual_condition_timestep_offset",
            dataset_metadata.get("actual_condition_timestep_offset", 1),
        )
    )
    if actual_condition_offset < 0:
        raise ValueError("actual_condition_timestep_offset must be non-negative")
    has_next_reference = all(
        name in arrays
        for name in (
            "next_reference_joint_pos",
            "next_reference_body_pos_w",
            "next_reference_body_quat_w",
            "next_contact",
        )
    ) and actual_condition_offset > 0
    motion_starts = motion_command.motion.motion_start_idx
    motion_ends = motion_command.motion.motion_end_idx
    motion_capacities = motion_ends - motion_starts
    max_motion_frames = int(motion_capacities.max().item())

    if "motion_timestep" in arrays:
        time_steps = torch.as_tensor(
            np.asarray(arrays["motion_timestep"]).reshape(-1),
            device=device,
            dtype=torch.long,
        )
        candidates = (
            (motion_starts <= time_steps[0]) & (time_steps[0] < motion_ends)
        ).nonzero(as_tuple=False).flatten()
        host_index = int(candidates[0].item()) if candidates.numel() else 0
        replay_start = int(motion_starts[host_index].item())
        source_end = int(motion_ends[host_index].item())
        offsets = time_steps - replay_start
        if torch.any(offsets < 0) or torch.any(offsets >= source_end - replay_start):
            raise ValueError("Recorded source timesteps fall outside the replay buffer")
        if len(offsets) > 1 and not torch.all(offsets[1:] == offsets[:-1] + 1):
            raise ValueError("Processed augmented replay expects contiguous timesteps")
        replay_end = source_end
    else:
        required_frames = int(joint.shape[0]) + (actual_condition_offset if has_next_reference else 0)
        if required_frames > max_motion_frames:
            raise ValueError(
                f"Trajectory needs {required_frames} replay frames, but the largest "
                f"runtime reference buffer has {max_motion_frames}"
            )
        host_index = int(torch.argmax(motion_capacities).item())
        replay_start = int(motion_starts[host_index].item())
        offsets = torch.arange(joint.shape[0], device=device, dtype=torch.long)
        time_steps = offsets + replay_start
        replay_end = replay_start + required_frames

    motion_command.trajectory_joint_pos = torch.zeros(
        num_envs, max_motion_frames, joint.shape[-1], device=device, dtype=joint.dtype
    )
    motion_command.trajectory_body_pos = torch.zeros(
        num_envs, max_motion_frames, *body_pos.shape[1:], device=device, dtype=body_pos.dtype
    )
    motion_command.trajectory_body_quat = torch.zeros(
        num_envs, max_motion_frames, *body_quat.shape[1:], device=device, dtype=body_quat.dtype
    )
    motion_command.trajectory_body_quat[..., 3] = 1.0
    motion_command.trajectory_contact = torch.zeros(
        num_envs, max_motion_frames, *contact.shape[1:], device=device, dtype=torch.bool
    )
    motion_command.trajectory_reference_filled = torch.zeros(
        num_envs, max_motion_frames, device=device, dtype=torch.bool
    )
    for env_id in range(num_envs):
        motion_command.trajectory_joint_pos[env_id, offsets] = joint
        motion_command.trajectory_body_pos[env_id, offsets] = body_pos
        motion_command.trajectory_body_quat[env_id, offsets] = body_quat
        motion_command.trajectory_contact[env_id, offsets] = contact
        motion_command.trajectory_reference_filled[env_id, offsets] = True
    # use_actual_object_condition shortens the processed sample by the
    # configured offset. Preserve/install that next reference so the final
    # controller transition still computes its post-step reward and observation
    # against valid data.
    next_offsets = offsets + actual_condition_offset
    if has_next_reference and torch.all(next_offsets < max_motion_frames):
        next_joint = torch.as_tensor(
            arrays["next_reference_joint_pos"], device=device, dtype=joint.dtype
        )
        next_body_pos = torch.as_tensor(
            arrays["next_reference_body_pos_w"], device=device, dtype=body_pos.dtype
        )
        next_body_quat = torch.as_tensor(
            arrays["next_reference_body_quat_w"], device=device, dtype=body_quat.dtype
        )
        next_contact = torch.as_tensor(arrays["next_contact"], device=device, dtype=torch.bool)
        for env_id in range(num_envs):
            motion_command.trajectory_joint_pos[env_id, next_offsets] = next_joint
            motion_command.trajectory_body_pos[env_id, next_offsets] = next_body_pos
            motion_command.trajectory_body_quat[env_id, next_offsets] = next_body_quat
            motion_command.trajectory_contact[env_id, next_offsets] = next_contact
            motion_command.trajectory_reference_filled[env_id, next_offsets] = True

    object_pos = torch.as_tensor(
        arrays["reference_object_pos_w"], device=device, dtype=body_pos.dtype
    ).reshape(len(offsets), -1, 3)[:, 0]
    object_quat = torch.as_tensor(
        arrays["reference_object_quat_w"], device=device, dtype=body_quat.dtype
    ).reshape(len(offsets), -1, 4)[:, 0]
    object_pos_buffer = torch.zeros(
        num_envs, max_motion_frames, 3, device=device, dtype=object_pos.dtype
    )
    object_quat_buffer = torch.zeros(
        num_envs, max_motion_frames, 4, device=device, dtype=object_quat.dtype
    )
    object_quat_buffer[..., 3] = 1.0
    for env_id in range(num_envs):
        object_pos_buffer[env_id, offsets] = object_pos
        object_quat_buffer[env_id, offsets] = object_quat
    if (
        has_next_reference
        and "next_reference_object_pos_w" in arrays
        and "next_reference_object_quat_w" in arrays
        and torch.all(next_offsets < max_motion_frames)
    ):
        next_object_pos = torch.as_tensor(
            arrays["next_reference_object_pos_w"], device=device, dtype=object_pos.dtype
        ).reshape(len(offsets), -1, 3)[:, 0]
        next_object_quat = torch.as_tensor(
            arrays["next_reference_object_quat_w"], device=device, dtype=object_quat.dtype
        ).reshape(len(offsets), -1, 4)[:, 0]
        for env_id in range(num_envs):
            object_pos_buffer[env_id, next_offsets] = next_object_pos
            object_quat_buffer[env_id, next_offsets] = next_object_quat
    object_lin_vel_buffer = torch.zeros_like(object_pos_buffer)
    if replay_end - replay_start > 1:
        first = replay_start - int(motion_starts[host_index].item())
        last = first + (replay_end - replay_start)
        values = object_pos_buffer[:, first:last]
        fps_value = motion_command.motion.fps
        fps = (
            float(fps_value.reshape(-1)[0].item())
            if isinstance(fps_value, torch.Tensor)
            else float(np.asarray(fps_value).reshape(-1)[0])
        )
        object_lin_vel_buffer[:, first + 1:last] = (
            values[:, 1:] - values[:, :-1]
        ) * fps
        object_lin_vel_buffer[:, first] = object_lin_vel_buffer[:, first + 1]
    motion_command._processed_replay_object_pos = object_pos_buffer
    motion_command._processed_replay_object_quat = object_quat_buffer
    motion_command._processed_replay_object_lin_vel = object_lin_vel_buffer

    transform_fields = [name for name in required if name.startswith("trajectory_")]
    for name in transform_fields:
        value = torch.as_tensor(
            arrays[name][0],
            device=device,
            dtype=getattr(motion_command, name).dtype,
        )
        getattr(motion_command, name)[:] = value
    motion_command.motion_ids[:] = host_index
    motion_command.trajectory_end_steps[:] = replay_end
    motion_command.trajectory_randomization_initialized[:] = True
    if hasattr(motion_command, "trajectory_original_reference_mask"):
        motion_command.trajectory_original_reference_mask.zero_()
    motion_command._processed_replay_start_step = replay_start
    motion_command._processed_replay_end_step = replay_end
    motion_command._processed_replay_host_index = host_index
    motion_command._trajectory_validation_completed = True
    motion_command.trajectory_validation_stats = dict(
        sample_metadata.get(
            "trajectory_validation_stats",
            dataset_metadata.get("trajectory_validation_stats", {}),
        )
    )
    return {
        "installed": True,
        "reference": "stored_trajectory",
        "identity": "traj_id",
        "trajectory_frames": int(len(time_steps)),
        "replay_frames_with_terminal_reference": int(replay_end - replay_start),
    }


def _is_env_local_frame(metadata: dict[str, Any], dataset_metadata: dict[str, Any]) -> bool:
    frame = str(metadata.get("position_frame", dataset_metadata.get("position_frame", ""))).lower()
    return frame in {"env_local", "env-local", "local"}


def _expand_env_local_positions(
    positions: torch.Tensor,
    sim: Any,
    env_ids: torch.Tensor,
    is_env_local: bool,
) -> torch.Tensor:
    if positions.ndim == 1:
        positions = positions.view(1, -1).expand(len(env_ids), -1).clone()
    else:
        positions = positions.clone()
    if is_env_local:
        positions[:, :3] += sim.scene.env_origins[env_ids]
    return positions


def _align_initial_state_from_processed(
    env: Any,
    arrays: dict[str, np.ndarray],
    sample_metadata: dict[str, Any],
    dataset_metadata: dict[str, Any],
    frame_idx: int = 0,
    env_ids: torch.Tensor | None = None,
) -> dict[str, Any]:
    sim = env.simulator
    device = env.device
    if env_ids is None:
        env_ids = torch.arange(env.num_envs, device=device, dtype=torch.long)
    else:
        env_ids = env_ids.to(device=device, dtype=torch.long).flatten()
    if env_ids.numel() == 0:
        return {"aligned": False, "frame_idx": int(frame_idx), "env_ids": []}
    target_count = int(env_ids.numel())
    is_env_local = _is_env_local_frame(sample_metadata, dataset_metadata)
    info: dict[str, Any] = {
        "aligned": False,
        "frame_idx": int(frame_idx),
        "env_ids": env_ids.detach().cpu().tolist(),
        "position_frame": "env_local" if is_env_local else "world",
    }

    root_state = _as_frame_torch(arrays, "robot_root_state", device, frame_idx)
    if root_state is None:
        body_pos = _as_frame_torch(arrays, "reference_root_pos_w", device, frame_idx)
        body_quat = _as_frame_torch(arrays, "reference_root_quat_w", device, frame_idx)
        if body_pos is None or body_quat is None:
            body_pos = _as_frame_torch(arrays, "robot_body_pos_w", device, frame_idx)
            body_quat = _as_frame_torch(arrays, "robot_body_quat_w", device, frame_idx)
        if body_pos is not None and body_quat is not None:
            root_state = torch.zeros(13, device=device, dtype=torch.float32)
            root_state[:3] = body_pos.reshape(-1)[:3]
            root_state[3:7] = body_quat.reshape(-1)[:4]
            estimated_vel = _estimate_root_velocity_from_body_arrays(arrays, sample_metadata, dataset_metadata, device, frame_idx)
            if estimated_vel is not None:
                root_state[7:10], root_state[10:13] = estimated_vel
                info["robot_root_velocity_source"] = "finite_difference_reference_root" if "reference_root_pos_w" in arrays else "finite_difference_robot_body[0]"
    if root_state is not None:
        robot_roots = root_state.reshape(-1)[:13].view(1, 13).expand(target_count, -1).clone()
        if is_env_local:
            robot_roots[:, :3] += sim.scene.env_origins[env_ids]
        sim.robot_root_states[env_ids, :13] = robot_roots
        sim.set_actor_root_state_tensor_robots(env_ids)
        info["robot_root_source"] = "robot_root_state" if "robot_root_state" in arrays else ("reference_root_pos_w/reference_root_quat_w" if "reference_root_pos_w" in arrays and "reference_root_quat_w" in arrays else "robot_body_pos_w[0]/quat_w[0]")

    joint_pos = _as_frame_torch(arrays, "robot_joint_pos", device, frame_idx)
    if joint_pos is not None:
        joint_vel = _as_frame_torch(arrays, "robot_joint_vel", device, frame_idx)
        if joint_vel is None:
            joint_vel = torch.zeros_like(joint_pos)
        sim.dof_pos[env_ids] = joint_pos.view(1, -1).expand(target_count, -1)
        sim.dof_vel[env_ids] = joint_vel.view(1, -1).expand(target_count, -1)
        sim.set_dof_state_tensor_robots(env_ids)
        info["robot_joint_source"] = "robot_joint_pos" + ("+robot_joint_vel" if "robot_joint_vel" in arrays else "+zero_vel")

    object_root_state = _as_frame_torch(arrays, "object_root_state", device, frame_idx)
    object_pose = _as_frame_torch(arrays, "object_pose", device, frame_idx)
    if object_root_state is not None and object_root_state.numel() >= 13:
        object_state = object_root_state.reshape(-1)[:13].view(1, 13).expand(target_count, -1).clone()
        object_pose = object_state[0, :7]
        info["object_source"] = "object_root_state"
    elif object_pose is not None and object_pose.numel() >= 7:
        object_pose = object_pose.reshape(-1, 7)[0]
        object_state = torch.zeros((target_count, 13), device=device, dtype=torch.float32)
        object_state[:, :7] = object_pose.view(1, 7).expand(target_count, -1)
        if "reference_simulator_object_lin_vel_w" in arrays:
            obj_vel = _as_frame_torch(
                arrays, "reference_simulator_object_lin_vel_w", device, frame_idx
            ).reshape(-1)[:3]
            object_state[:, 7:10] = obj_vel.view(1, 3).expand(target_count, -1)
        info["object_source"] = "object_pose"
    else:
        object_state = None

    if object_state is not None:
        object_poses = object_state[:, :7]
        if is_env_local:
            object_poses[:, :3] += sim.scene.env_origins[env_ids]
        info["object_pose_targets"] = object_poses[:, :3].detach().cpu().tolist()
        try:
            sim.set_actor_states(["object"], env_ids, object_state)
        except Exception as exc:
            info["object_error"] = str(exc)

    timestep = _set_motion_timestep_from_processed(env, arrays, frame_idx, env_ids)
    if timestep is not None:
        if getattr(
            env.command_manager.get_state("motion_command"),
            "_processed_replay_start_step",
            None,
        ) is not None:
            info["traj_timestep"] = int(frame_idx)
        else:
            info["motion_timestep"] = timestep
            info["motion_timestep_source"] = (
                "motion_timestep" if "motion_timestep" in arrays else "legacy_default_zero"
            )

    try:
        sim.scene.write_data_to_sim()
    except Exception:
        pass
    try:
        sim.sim.forward()
    except Exception:
        pass
    try:
        sim.refresh_sim_tensors()
    except Exception:
        pass
    try:
        env._pre_compute_observations_callback()
    except Exception:
        pass

    if root_state is not None:
        first_env_id = int(env_ids[0].item())
        expected_root = root_state.reshape(-1)[:7].clone()
        if is_env_local:
            expected_root[:3] += sim.scene.env_origins[first_env_id]
        root_err = torch.linalg.norm(sim.robot_root_states[first_env_id, :7] - expected_root).item()
        info["robot_root_pose_error"] = float(root_err)
    if joint_pos is not None:
        first_env_id = int(env_ids[0].item())
        joint_err = torch.linalg.norm(sim.dof_pos[first_env_id] - joint_pos).item()
        info["robot_joint_pos_error"] = float(joint_err)
    if object_state is not None:
        expected_object = object_state[0, :7].clone()
        info["object_pose_env0_target"] = [float(x) for x in expected_object[:3].detach().cpu()]
        try:
            actual_object = sim.get_actor_states(["object"], env_ids)
            object_err = torch.linalg.norm(actual_object[0, :7] - expected_object).item()
            info["object_root_pose_error"] = float(object_err)
        except Exception:
            pass
    if target_count > 1:
        info["env_origins"] = sim.scene.env_origins[env_ids].detach().cpu().tolist()
    info["aligned"] = any(key.endswith("source") for key in info)
    return info


def replay(args: argparse.Namespace, tyro_args: list[str]) -> dict[str, Any]:
    key, arrays, sample_metadata, dataset_metadata = load_processed_trajectory(args.data, args.traj_idx)
    traj_id = int(sample_metadata.get("traj_id", args.traj_idx))
    if traj_id != args.traj_idx:
        raise ValueError(
            f"Selected trajectory index {args.traj_idx} contains traj_id={traj_id}"
        )
    actions_np = _require_replay_arrays(arrays)
    use_delta_action, action_type = _resolve_delta_action_mode(
        args.use_delta_action, sample_metadata, dataset_metadata
    )
    randomize_trajectory = _resolve_trajectory_randomization_mode(
        sample_metadata, dataset_metadata
    )
    with_base, relative_pose_to_base = _validate_base_pose_contract(
        arrays, sample_metadata, dataset_metadata
    )
    if args.state_reanchor_interval < 0:
        raise ValueError(
            f"state_reanchor_interval must be non-negative, got {args.state_reanchor_interval}"
        )

    cprint(f"[INFO] Loaded traj_id={traj_id} from {args.data}", "green")
    cprint(
        f"[INFO] action_field={sample_metadata.get('action_field')} "
        f"action_type={action_type} shape={list(actions_np.shape)}",
        "cyan",
    )
    cprint(
        f"[INFO] processed layout: with_base={with_base}, "
        f"relative_pose_to_base={relative_pose_to_base}",
        "cyan",
    )
    cprint(
        f"[INFO] processed trajectory randomization: {randomize_trajectory}",
        "cyan",
    )
    replay_step_count = min(actions_np.shape[0], args.num_steps or actions_np.shape[0])
    if replay_step_count < 1:
        raise ValueError(f"Replay must contain at least one step, got {replay_step_count}")
    if args.video_length is None:
        args.video_length = replay_step_count
    elif args.video_length < 1:
        raise ValueError(f"video_length must be positive, got {args.video_length}")

    config = tyro.cli(AnnotatedExperimentConfig, args=tyro_args, config=TYRO_CONIFG)
    _validate_action_controller(config, use_delta_action)
    if args.disable_randomization:
        changed = _disable_randomization(config)
        cprint(f"[INFO] Disabled randomization flags: {len(changed)}", "yellow")
    _set_replay_trajectory_mode(config, randomize_trajectory)
    if args.visualize_condition_pc:
        motion_cfg = config.command.setup_terms["motion_command"].params["motion_config"]
        object.__setattr__(motion_cfg, "use_vis_condition_pc", True)
        object.__setattr__(motion_cfg, "vis_condition_pc_point_radius", args.condition_pc_point_radius)
    if args.disable_termination:
        object.__setattr__(config, "termination", TerminationManagerCfg(terms={}))
        cprint("[INFO] Disabled termination for replay", "yellow")
    if args.use_pc:
        object.__setattr__(config, "use_pc", True)
    config = _configure_logger(args, config)

    env = None
    simulation_app = None
    video_recorder = None
    try:
        env, device, simulation_app = setup_simulation_environment(config, device=args.device, allow_pc=args.use_pc)
        if use_delta_action:
            _validate_runtime_delta_contract(env, sample_metadata, dataset_metadata)
        if actions_np.shape[1] != env.dim_actions:
            raise ValueError(
                f"Processed action dim {actions_np.shape[1]} does not match env.dim_actions {env.dim_actions}."
            )

        env.reset_all()
        trajectory_reference_info = _install_processed_augmented_reference(
            env,
            arrays,
            sample_metadata,
            dataset_metadata,
            randomize_trajectory,
        )
        cprint(
            f"[INFO] Trajectory reference: {trajectory_reference_info}",
            "cyan",
        )
        condition_pc_actual = condition_pc_expected = condition_pc_metrics = None
        if args.visualize_condition_pc:
            if not args.use_pc:
                raise ValueError("--visualize-condition-pc requires --use-pc")
            condition_pc_actual, condition_pc_expected, condition_pc_metrics = (
                _prepare_condition_pointcloud_comparison(
                    arrays, sample_metadata, dataset_metadata
                )
            )
            install = getattr(env, "install_condition_pointcloud_comparison", None)
            if not callable(install):
                raise RuntimeError(
                    "Condition-PC visualization is available only with "
                    "WholeBodyTrackingPointCloudManager"
                )
            install(condition_pc_actual, condition_pc_expected, env_id=0)
            cprint(f"[INFO] Condition-PC comparison metrics: {condition_pc_metrics}", "cyan")
        alignment_info = _align_initial_state_from_processed(env, arrays, sample_metadata, dataset_metadata)
        cprint(f"[INFO] Initial state alignment: {alignment_info}", "cyan")
        video_recorder = getattr(env.simulator, "video_recorder", None)
        if args.video and video_recorder is not None:
            video_recorder.start_recording(episode_id=args.traj_idx)

        num_envs = int(env.num_envs)
        num_steps = replay_step_count
        if args.replay_mode == "state":
            last_alignment = alignment_info
            cprint(f"[INFO] State-replaying {num_steps} frames with num_envs={num_envs}", "cyan")
            for step_idx in range(num_steps):
                if args.log_interval > 0 and step_idx % args.log_interval == 0:
                    cprint(f"=== Frame {step_idx}/{num_steps} ===", "blue")
                last_alignment = _align_initial_state_from_processed(
                    env, arrays, sample_metadata, dataset_metadata, step_idx
                )
                if condition_pc_actual is not None:
                    env.update_condition_pointcloud_comparison(step_idx, env_id=0)
                try:
                    env.simulator.sim.render()
                except Exception:
                    pass
                if video_recorder is not None and getattr(video_recorder, "is_recording", False):
                    video_recorder._capture_frame_impl()
                    video_recorder._stop_at_video_length()
                if simulation_app is not None and not simulation_app.is_running():
                    cprint("[WARNING] Simulation app stopped", "yellow")
                    break
            metrics = {
                "data": str(args.data),
                "traj_id": traj_id,
                "replay_mode": args.replay_mode,
                "use_delta_action": use_delta_action,
                "action_type": action_type,
                "randomize_trajectory": randomize_trajectory,
                "trajectory_reference": trajectory_reference_info,
                "with_base": with_base,
                "relative_pose_to_base": relative_pose_to_base,
                "state_reanchor_interval": 0,
                "state_reanchor_count": int(num_steps),
                "steps_replayed": int(step_idx + 1 if num_steps else 0),
                "action_dim": int(actions_np.shape[1]),
                "num_envs": num_envs,
                "finished_episodes": 0,
                "first_done_step": None,
                "mean_finished_reward": 0.0,
                "mean_finished_length": 0.0,
                "live_mean_reward": 0.0,
                "live_mean_length": float(num_steps),
                "alignment": last_alignment,
            }
            if condition_pc_metrics is not None:
                metrics["condition_pc_comparison"] = condition_pc_metrics
            if args.metrics_json:
                metrics_path = Path(args.metrics_json)
                metrics_path.parent.mkdir(parents=True, exist_ok=True)
                metrics_path.write_text(json.dumps(metrics, indent=2))
                cprint(f"[INFO] Metrics written to {metrics_path}", "green")
            return metrics

        actions_torch = torch.as_tensor(actions_np[:num_steps], device=device, dtype=torch.float32)
        recorded_joint_pos_np = arrays.get("robot_joint_pos")
        recorded_joint_pos = (
            torch.as_tensor(recorded_joint_pos_np, device=device, dtype=torch.float32)
            if recorded_joint_pos_np is not None and len(recorded_joint_pos_np) >= num_steps
            else None
        )
        recorded_joint_targets: torch.Tensor | None = None
        delta_action_scales: torch.Tensor | None = None
        joint_control_term = None
        if use_delta_action:
            if recorded_joint_pos_np is None or len(recorded_joint_pos_np) < num_steps:
                raise KeyError(
                    "Delta action replay requires robot_joint_pos for every replayed frame"
                )
            action_manager = getattr(env, "action_manager", None)
            joint_control_term = (
                action_manager.get_term("joint_control")
                if hasattr(action_manager, "get_term")
                else None
            )
            delta_action_scales = getattr(joint_control_term, "action_scales", None)
            if not isinstance(delta_action_scales, torch.Tensor):
                raise RuntimeError("Delta replay could not read controller action_scales")
            recorded_joint_pos = torch.as_tensor(
                recorded_joint_pos_np, device=device, dtype=torch.float32
            )
            recorded_joint_targets = torch.maximum(
                torch.minimum(
                    recorded_joint_pos[:num_steps]
                    + actions_torch * delta_action_scales.unsqueeze(0),
                    env.dof_pos_limits[:, 1],
                ),
                env.dof_pos_limits[:, 0],
            )
            cprint(
                "[INFO] Delta replay mode: "
                f"{args.delta_replay_mode}; "
                + (
                    "each live delta is recomputed to reproduce the recorded safe PD target"
                    if args.delta_replay_mode == "recorded-target"
                    else "recorded deltas are sent open-loop and may accumulate after state drift"
                ),
                "cyan" if args.delta_replay_mode == "recorded-target" else "yellow",
            )
        ep_ret = torch.zeros(num_envs, device=device)
        ep_len = torch.zeros(num_envs, device=device)
        finished_returns: list[float] = []
        finished_lengths: list[float] = []
        first_done_step: int | None = None
        stopped_on_done = False
        target_squared_error_sum = 0.0
        target_error_count = 0
        max_target_limit_violation = 0.0
        joint_squared_error_sum = 0.0
        joint_error_count = 0
        delta_correction_squared_sum = 0.0
        delta_correction_count = 0
        state_reanchor_count = 0
        last_state_reanchor = alignment_info

        if args.state_reanchor_interval:
            cprint(
                f"[INFO] Replaying {num_steps} controller transitions with recorded-state "
                f"re-anchor interval={args.state_reanchor_interval}",
                "cyan",
            )
        else:
            cprint(
                f"[WARNING] Replaying {num_steps} recorded actions fully open-loop with "
                f"num_envs={num_envs}; contact/dynamics drift can accumulate.",
                "yellow",
            )
        for step_idx in range(num_steps):
            if args.log_interval > 0 and step_idx % args.log_interval == 0:
                cprint(f"=== Step {step_idx}/{num_steps} ===", "blue")
            if (
                args.state_reanchor_interval > 0
                and step_idx > 0
                and step_idx % args.state_reanchor_interval == 0
            ):
                last_state_reanchor = _align_initial_state_from_processed(
                    env,
                    arrays,
                    sample_metadata,
                    dataset_metadata,
                    frame_idx=step_idx,
                )
                state_reanchor_count += 1
            recorded_action = actions_torch[step_idx].unsqueeze(0).expand(num_envs, -1)
            action = recorded_action
            expected_target = None
            if use_delta_action and recorded_joint_targets is not None:
                expected_target = recorded_joint_targets[step_idx].unsqueeze(0).expand(num_envs, -1)
                if args.delta_replay_mode == "recorded-target":
                    assert delta_action_scales is not None
                    action = (expected_target - env.simulator.dof_pos) / delta_action_scales
                    correction = action - recorded_action
                    delta_correction_squared_sum += float(torch.sum(correction.square()).item())
                    delta_correction_count += int(correction.numel())
            recording_for_condition_overlay = bool(
                condition_pc_actual is not None
                and video_recorder is not None
                and getattr(video_recorder, "is_recording", False)
            )
            if recording_for_condition_overlay:
                # IsaacSim normally captures inside env.step.  Hold that frame
                # so the overlay is updated for the post-step t+1 state before
                # exactly one frame is appended below.
                video_recorder._is_recording = False
            try:
                _, rewards, dones, _ = env.step({"actions": action})
            finally:
                if recording_for_condition_overlay:
                    video_recorder._is_recording = True
            if condition_pc_actual is not None:
                env.update_condition_pointcloud_comparison(step_idx + 1, env_id=0)
                if video_recorder is not None and getattr(video_recorder, "is_recording", False):
                    try:
                        env.simulator.sim.render()
                    except Exception:
                        pass
                    video_recorder._capture_frame_impl()
                    video_recorder._stop_at_video_length()
            if expected_target is not None and joint_control_term is not None:
                actual_target = getattr(joint_control_term, "joint_position_targets", None)
                if isinstance(actual_target, torch.Tensor):
                    target_error = actual_target - expected_target
                    target_squared_error_sum += float(torch.sum(target_error.square()).item())
                    target_error_count += int(target_error.numel())
                    lower_violation = torch.clamp(env.dof_pos_limits[:, 0] - actual_target, min=0.0)
                    upper_violation = torch.clamp(actual_target - env.dof_pos_limits[:, 1], min=0.0)
                    max_target_limit_violation = max(
                        max_target_limit_violation,
                        float(torch.maximum(lower_violation, upper_violation).max().item()),
                    )
            if recorded_joint_pos is not None:
                next_q_idx = min(step_idx + 1, len(recorded_joint_pos) - 1)
                expected_next_q = recorded_joint_pos[next_q_idx].unsqueeze(0).expand(num_envs, -1)
                joint_error = env.simulator.dof_pos - expected_next_q
                joint_squared_error_sum += float(torch.sum(joint_error.square()).item())
                joint_error_count += int(joint_error.numel())
            ep_ret += rewards
            ep_len += 1
            finished = dones.bool()
            if torch.any(finished):
                if first_done_step is None:
                    first_done_step = step_idx
                finished_returns.extend(ep_ret[finished].detach().cpu().numpy().tolist())
                finished_lengths.extend(ep_len[finished].detach().cpu().numpy().tolist())
                ep_ret[finished] = 0.0
                ep_len[finished] = 0.0
                if not args.disable_termination:
                    stopped_on_done = True
                    cprint(
                        f"[INFO] Normal termination reached at step {step_idx}; ending replay episode.",
                        "yellow",
                    )
                    break
            if simulation_app is not None and not simulation_app.is_running():
                cprint("[WARNING] Simulation app stopped", "yellow")
                break

        metrics = {
            "data": str(args.data),
            "traj_id": traj_id,
            "replay_mode": args.replay_mode,
            "use_delta_action": use_delta_action,
            "action_type": action_type,
            "randomize_trajectory": randomize_trajectory,
            "trajectory_reference": trajectory_reference_info,
            "with_base": with_base,
            "relative_pose_to_base": relative_pose_to_base,
            "state_reanchor_interval": int(args.state_reanchor_interval),
            "state_reanchor_count": state_reanchor_count,
            "delta_replay_mode": args.delta_replay_mode if use_delta_action else None,
            "trajectory_frames": int(actions_np.shape[0]),
            "requested_replay_frames": int(replay_step_count),
            "steps_replayed": int(step_idx + 1 if num_steps else 0),
            "action_dim": int(actions_np.shape[1]),
            "num_envs": num_envs,
            "finished_episodes": len(finished_returns),
            "first_done_step": first_done_step,
            "termination_disabled": bool(args.disable_termination),
            "stopped_on_done": stopped_on_done,
            "mean_finished_reward": float(np.mean(finished_returns)) if finished_returns else 0.0,
            "mean_finished_length": float(np.mean(finished_lengths)) if finished_lengths else 0.0,
            "live_mean_reward": float(ep_ret.mean().item()),
            "live_mean_length": float(ep_len.mean().item()),
            "controller_target_rmse_rad": (
                float(np.sqrt(target_squared_error_sum / target_error_count))
                if target_error_count
                else None
            ),
            "max_controller_target_limit_violation_rad": max_target_limit_violation,
            "live_joint_tracking_rmse_rad": (
                float(np.sqrt(joint_squared_error_sum / joint_error_count))
                if joint_error_count
                else None
            ),
            "delta_reanchor_correction_rmse": (
                float(np.sqrt(delta_correction_squared_sum / delta_correction_count))
                if delta_correction_count
                else None
            ),
            "alignment": alignment_info,
            "last_state_reanchor": last_state_reanchor,
        }
        if condition_pc_metrics is not None:
            metrics["condition_pc_comparison"] = condition_pc_metrics
        if args.metrics_json:
            metrics_path = Path(args.metrics_json)
            metrics_path.parent.mkdir(parents=True, exist_ok=True)
            metrics_path.write_text(json.dumps(metrics, indent=2))
            cprint(f"[INFO] Metrics written to {metrics_path}", "green")
        return metrics
    finally:
        if video_recorder is not None:
            video_recorder.cleanup()
        if env is not None:
            try:
                env.close()
            except Exception:
                pass
        if simulation_app is not None:
            close_simulation_app(simulation_app)


def main() -> None:
    init_eval_logging()
    args, tyro_args = parse_replay_args(sys.argv[1:])
    if not tyro_args:
        raise SystemExit(
            "Missing OHM experiment config. Example: exp:g1-29dof-wbt-w-object logger:disabled "
            "simulator.config.viewer.camera:fixed-camera-config --training.num-envs 1 --training.headless True"
        )
    metrics = replay(args, tyro_args)
    cprint("==== Replay Results ====", "magenta")
    cprint(json.dumps(metrics, indent=2), "magenta")
    if args.metrics_json:
        metrics_path = Path(args.metrics_json)
        metrics_path.parent.mkdir(parents=True, exist_ok=True)
        metrics_path.write_text(json.dumps(metrics, indent=2))
        cprint(f"[INFO] Metrics written to {metrics_path}", "green")


if __name__ == "__main__":
    main()
