#!/usr/bin/env python3
"""Compare OHM DP3 expert, student-action, and train/eval condition distributions.

This extends Vid2Dex's label-only action distribution script in two important ways:

1. Run the OHM DP3 checkpoint on held-out, teacher-forced dataset windows and
   compare the executed action prediction with the time-aligned expert label.
2. Compare processed training conditions (actual rollout camera/object state)
   with reference conditions captured from an online eval rollout.

The online samples are produced by ``scripts/distill/eval_distill.py`` with
``--distribution-dump-npz``.
"""

from __future__ import annotations

import argparse
import copy
import io
import json
from pathlib import Path
import random
import sys
import tarfile
from typing import Any

import dill
import hydra
import numpy as np
from omegaconf import OmegaConf
import torch
from torch.utils.data import DataLoader


PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from ohm.distill.dp3.common.pytorch_util import dict_apply
from ohm.distill.dp3.dataset.base_dataset import BaseDataset
from ohm.distill.dp3.pointcloud_utils import (
    matrix_to_quat_xyzw,
    quat_xyzw_to_matrix,
)
from ohm.collect.process import _build_motion_condition


PERCENTILES = (1.0, 5.0, 25.0, 50.0, 75.0, 95.0, 99.0)
OmegaConf.register_new_resolver("eval", eval, replace=True)


def _load_npy(source: Any) -> np.ndarray:
    return np.load(io.BytesIO(source.read()), allow_pickle=False)


def _jsonable(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    return value


def _row_sample(rows: np.ndarray, max_rows: int, rng: np.random.Generator) -> np.ndarray:
    rows = np.asarray(rows)
    if rows.shape[0] <= max_rows:
        return rows.copy()
    return rows[rng.choice(rows.shape[0], size=max_rows, replace=False)].copy()


def _merge_reservoir(
    current: np.ndarray | None,
    new_rows: np.ndarray,
    max_rows: int,
    rng: np.random.Generator,
) -> np.ndarray:
    new_rows = np.asarray(new_rows)
    if new_rows.size == 0:
        return new_rows.copy() if current is None else current
    if current is None or current.size == 0:
        return _row_sample(new_rows, max_rows, rng)
    merged = np.concatenate([current, new_rows], axis=0)
    return _row_sample(merged, max_rows, rng)


def _summary(rows: np.ndarray) -> dict[str, Any]:
    rows = np.asarray(rows, dtype=np.float64)
    if rows.ndim == 1:
        rows = rows[:, None]
    if rows.size == 0:
        return {}
    return {
        "count": int(rows.shape[0]),
        "dim": int(rows.shape[1]),
        "mean": rows.mean(axis=0),
        "std": rows.std(axis=0),
        "min": rows.min(axis=0),
        "max": rows.max(axis=0),
        "near_zero_ratio_abs_lt_1e-3": np.mean(np.abs(rows) < 1e-3, axis=0),
        "percentiles": {
            f"p{int(percentile):02d}": np.percentile(rows, percentile, axis=0)
            for percentile in PERCENTILES
        },
    }


def _distribution_shift(reference: np.ndarray, candidate: np.ndarray) -> dict[str, Any]:
    reference = np.asarray(reference, dtype=np.float64)
    candidate = np.asarray(candidate, dtype=np.float64)
    if reference.ndim == 1:
        reference = reference[:, None]
    if candidate.ndim == 1:
        candidate = candidate[:, None]
    if reference.shape[1] != candidate.shape[1]:
        raise ValueError(
            f"Distribution dimensions differ: reference={reference.shape}, candidate={candidate.shape}"
        )
    ref_mean = reference.mean(axis=0)
    ref_std = reference.std(axis=0)
    cand_mean = candidate.mean(axis=0)
    cand_std = candidate.std(axis=0)
    safe_std = np.maximum(ref_std, 1e-6)
    mean_shift_z = (cand_mean - ref_mean) / safe_std
    std_ratio = cand_std / safe_std
    p01 = np.percentile(reference, 1.0, axis=0)
    p99 = np.percentile(reference, 99.0, axis=0)
    outside = np.mean((candidate < p01) | (candidate > p99), axis=0)
    quantile_delta = np.stack(
        [
            (np.percentile(candidate, p, axis=0) - np.percentile(reference, p, axis=0))
            / safe_std
            for p in PERCENTILES
        ],
        axis=0,
    )
    return {
        "reference_count": int(reference.shape[0]),
        "candidate_count": int(candidate.shape[0]),
        "mean_shift": cand_mean - ref_mean,
        "mean_shift_z": mean_shift_z,
        "mean_abs_z": float(np.mean(np.abs(mean_shift_z))),
        "max_abs_z": float(np.max(np.abs(mean_shift_z))),
        "std_ratio": std_ratio,
        "median_std_ratio": float(np.median(std_ratio)),
        "outside_reference_p01_p99_ratio": outside,
        "mean_outside_reference_p01_p99_ratio": float(outside.mean()),
        "quantile_shift_z_rms": float(np.sqrt(np.mean(np.square(quantile_delta)))),
    }


def _paired_error(reference: np.ndarray, prediction: np.ndarray) -> dict[str, Any]:
    reference = np.asarray(reference, dtype=np.float64)
    prediction = np.asarray(prediction, dtype=np.float64)
    if reference.shape != prediction.shape:
        raise ValueError(f"Paired arrays differ: {reference.shape} vs {prediction.shape}")
    error = prediction - reference
    ref_centered = reference - reference.mean(axis=0, keepdims=True)
    pred_centered = prediction - prediction.mean(axis=0, keepdims=True)
    denom = np.sqrt(
        np.sum(np.square(ref_centered), axis=0)
        * np.sum(np.square(pred_centered), axis=0)
    )
    correlation = np.divide(
        np.sum(ref_centered * pred_centered, axis=0),
        denom,
        out=np.zeros(reference.shape[1], dtype=np.float64),
        where=denom > 1e-12,
    )
    return {
        "rmse": np.sqrt(np.mean(np.square(error), axis=0)),
        "mae": np.mean(np.abs(error), axis=0),
        "bias": error.mean(axis=0),
        "correlation": correlation,
        "global_rmse": float(np.sqrt(np.mean(np.square(error)))),
        "global_mae": float(np.mean(np.abs(error))),
        "mean_correlation": float(np.mean(correlation)),
    }


def _pointcloud_features(pointclouds: np.ndarray) -> np.ndarray:
    """Permutation-invariant features for [B, N, 3] point clouds."""
    pointclouds = np.asarray(pointclouds, dtype=np.float32).reshape(-1, pointclouds.shape[-2], 3)
    centroid = pointclouds.mean(axis=1)
    spread = pointclouds.std(axis=1)
    minimum = pointclouds.min(axis=1)
    maximum = pointclouds.max(axis=1)
    radii = np.linalg.norm(pointclouds - centroid[:, None, :], axis=-1)
    return np.concatenate(
        [
            centroid,
            spread,
            minimum,
            maximum,
            radii.mean(axis=1, keepdims=True),
            radii.std(axis=1, keepdims=True),
            np.percentile(radii, 95, axis=1)[:, None],
            radii.max(axis=1, keepdims=True),
        ],
        axis=1,
    ).astype(np.float32)


def _reference_camera_pose_from_rigid_mount(
    current_parent_pos: np.ndarray,
    current_parent_quat: np.ndarray,
    current_camera_pose: np.ndarray,
    reference_parent_pos: np.ndarray,
    reference_parent_quat: np.ndarray,
) -> np.ndarray:
    """Move the collected rigid camera mount from actual to reference torso pose."""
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
    return np.concatenate(
        [reference_camera_pos, matrix_to_quat_xyzw(reference_camera_rot)], axis=-1
    ).astype(np.float32)


def _retarget_object_pointcloud_camera_frame(
    actual_points_camera: np.ndarray,
    actual_camera_pose: np.ndarray,
    actual_object_pos: np.ndarray,
    actual_object_quat: np.ndarray,
    reference_camera_pose: np.ndarray,
    reference_object_pos: np.ndarray,
    reference_object_quat: np.ndarray,
) -> np.ndarray:
    """Preserve sampled object-local points while replacing actual poses by reference poses."""
    actual_camera_rot = quat_xyzw_to_matrix(actual_camera_pose[:, 3:7])
    points_world = actual_camera_pose[:, None, :3] + np.einsum(
        "bij,bnj->bni", actual_camera_rot, actual_points_camera
    )
    actual_object_rot_inv = np.swapaxes(
        quat_xyzw_to_matrix(actual_object_quat), -1, -2
    )
    points_object = np.einsum(
        "bij,bnj->bni",
        actual_object_rot_inv,
        points_world - actual_object_pos[:, None, :],
    )
    reference_object_rot = quat_xyzw_to_matrix(reference_object_quat)
    reference_points_world = reference_object_pos[:, None, :] + np.einsum(
        "bij,bnj->bni", reference_object_rot, points_object
    )
    reference_camera_rot_inv = np.swapaxes(
        quat_xyzw_to_matrix(reference_camera_pose[:, 3:7]), -1, -2
    )
    return np.einsum(
        "bij,bnj->bni",
        reference_camera_rot_inv,
        reference_points_world - reference_camera_pose[:, None, :3],
    ).astype(np.float32)


def _read_processed_tar(
    path: Path,
    max_point_rows: int,
    seed: int,
) -> tuple[dict[str, np.ndarray], dict[str, Any], dict[str, Any]]:
    rng = np.random.default_rng(seed)
    actions: list[np.ndarray] = []
    masks: list[np.ndarray] = []
    motion: list[np.ndarray] = []
    motion_timestep: list[np.ndarray] = []
    pc_features: list[np.ndarray] = []
    pc_rows: np.ndarray | None = None
    matched_training_motion: list[np.ndarray] = []
    matched_reference_motion: list[np.ndarray] = []
    matched_training_pc_features: list[np.ndarray] = []
    matched_reference_pc_features: list[np.ndarray] = []
    matched_training_pc_rows: np.ndarray | None = None
    matched_reference_pc_rows: np.ndarray | None = None
    matched_motion_timestep: list[np.ndarray] = []
    dataset_metadata: dict[str, Any] = {}
    first_metadata: dict[str, Any] = {}
    with tarfile.open(path, "r:*") as archive:
        members = {member.name: member for member in archive if member.isfile()}
        if "_dataset_metadata.json" in members:
            source = archive.extractfile(members["_dataset_metadata.json"])
            if source is not None:
                dataset_metadata = json.load(source)
        keys = sorted(
            name[: -len(".actions.npy")]
            for name in members
            if name.startswith("trajectory_") and name.endswith(".actions.npy")
        )
        for key in keys:
            loaded: dict[str, np.ndarray] = {}
            for field in (
                "actions",
                "action_loss_mask",
                "motion_condition",
                "condition_pointcloud",
                "camera_pose",
                "robot_body_pos_w",
                "robot_body_quat_w",
                "reference_body_pos_w",
                "reference_body_quat_w",
                "reference_simulator_object_pos_w",
                "reference_simulator_object_quat_w",
                "reference_object_pos_w",
                "reference_object_quat_w",
                "motion_timestep",
            ):
                member = members.get(f"{key}.{field}.npy")
                if member is None:
                    if field == "action_loss_mask":
                        continue
                    raise KeyError(f"{path}:{key} is missing {field}.npy")
                source = archive.extractfile(member)
                if source is None:
                    raise IOError(f"Could not read {member.name}")
                loaded[field] = _load_npy(source).astype(np.float32)
            metadata_member = members.get(f"{key}.metadata.json")
            episode_metadata: dict[str, Any] = {}
            if metadata_member is not None:
                source = archive.extractfile(metadata_member)
                if source is not None:
                    episode_metadata = json.load(source)
                    if not first_metadata:
                        first_metadata = episode_metadata
            actions.append(loaded["actions"])
            masks.append(
                loaded.get("action_loss_mask", np.ones_like(loaded["actions"], dtype=np.float32))
            )
            motion.append(loaded["motion_condition"])
            motion_timestep.append(loaded["motion_timestep"].reshape(-1).astype(np.int64))
            pointcloud = loaded["condition_pointcloud"]
            pc_features.append(_pointcloud_features(pointcloud))
            sampled = pointcloud.reshape(-1, 3)
            if sampled.shape[0] > max_point_rows:
                sampled = sampled[
                    rng.choice(sampled.shape[0], size=max_point_rows, replace=False)
                ]
            pc_rows = _merge_reservoir(pc_rows, sampled, max_point_rows, rng)

            # Matched actual/reference comparison. Processed training condition[t]
            # uses the actual simulator object at t+1 in the actual camera at t.
            # Rebuild eval's reference object at t+1 in the reference camera at t,
            # using exactly the same sampled object-local points. The final frame
            # is omitted because processing intentionally truncated the source t+1.
            length = loaded["actions"].shape[0]
            if length < 2:
                continue
            terrain_points = int(episode_metadata.get("num_terrain_condition_points", 0))
            if terrain_points != 0:
                raise NotImplementedError(
                    "Matched actual/reference point-cloud reconstruction currently requires "
                    "num_terrain_condition_points=0"
                )
            body_names = [str(name) for name in episode_metadata.get("body_names", [])]
            tracked_names = [
                str(name) for name in episode_metadata.get("tracked_body_names", [])
            ]
            camera_parent = "torso_link"
            try:
                actual_parent_index = body_names.index(camera_parent)
                reference_parent_index = tracked_names.index(camera_parent)
            except ValueError as error:
                raise ValueError(
                    f"{key} metadata must contain {camera_parent!r} in body_names and "
                    "tracked_body_names"
                ) from error
            actual_camera = loaded["camera_pose"][:-1]
            reference_camera = _reference_camera_pose_from_rigid_mount(
                loaded["robot_body_pos_w"][:-1, actual_parent_index],
                loaded["robot_body_quat_w"][:-1, actual_parent_index],
                actual_camera,
                loaded["reference_body_pos_w"][:-1, reference_parent_index],
                loaded["reference_body_quat_w"][:-1, reference_parent_index],
            )
            reference_motion, _ = _build_motion_condition(
                {
                    "reference_body_pos_w": loaded["reference_body_pos_w"][:-1],
                    "reference_body_quat_w": loaded["reference_body_quat_w"][:-1],
                },
                episode_metadata,
                reference_camera,
                with_base=bool(episode_metadata.get("with_base", False)),
                relative_pose_to_base=bool(
                    episode_metadata.get("relative_pose_to_base", False)
                ),
            )
            training_motion = loaded["motion_condition"][:-1]
            training_points = loaded["condition_pointcloud"][:-1]
            reference_points = _retarget_object_pointcloud_camera_frame(
                training_points,
                actual_camera,
                loaded["reference_simulator_object_pos_w"][1:].reshape(length - 1, -1, 3)[:, 0],
                loaded["reference_simulator_object_quat_w"][1:].reshape(length - 1, -1, 4)[:, 0],
                reference_camera,
                loaded["reference_object_pos_w"][1:].reshape(length - 1, -1, 3)[:, 0],
                loaded["reference_object_quat_w"][1:].reshape(length - 1, -1, 4)[:, 0],
            )
            matched_training_motion.append(training_motion)
            matched_reference_motion.append(reference_motion)
            matched_training_pc_features.append(_pointcloud_features(training_points))
            matched_reference_pc_features.append(_pointcloud_features(reference_points))
            matched_motion_timestep.append(
                loaded["motion_timestep"][:-1].reshape(-1).astype(np.int64)
            )
            matched_training_pc_rows = _merge_reservoir(
                matched_training_pc_rows,
                training_points.reshape(-1, 3),
                max_point_rows,
                rng,
            )
            matched_reference_pc_rows = _merge_reservoir(
                matched_reference_pc_rows,
                reference_points.reshape(-1, 3),
                max_point_rows,
                rng,
            )
    return (
        {
            "expert_action": np.concatenate(actions, axis=0),
            "action_loss_mask": np.concatenate(masks, axis=0),
            "training_motion_condition": np.concatenate(motion, axis=0),
            "motion_timestep": np.concatenate(motion_timestep, axis=0),
            "training_condition_pc_features": np.concatenate(pc_features, axis=0),
            "training_condition_pc_points": (
                np.empty((0, 3), dtype=np.float32) if pc_rows is None else pc_rows
            ),
            "matched_training_motion_condition": np.concatenate(
                matched_training_motion, axis=0
            ),
            "matched_reference_motion_condition": np.concatenate(
                matched_reference_motion, axis=0
            ),
            "matched_training_condition_pc_features": np.concatenate(
                matched_training_pc_features, axis=0
            ),
            "matched_reference_condition_pc_features": np.concatenate(
                matched_reference_pc_features, axis=0
            ),
            "matched_training_condition_pc_points": matched_training_pc_rows,
            "matched_reference_condition_pc_points": matched_reference_pc_rows,
            "matched_motion_timestep": np.concatenate(matched_motion_timestep, axis=0),
        },
        dataset_metadata,
        first_metadata,
    )


def _load_policy(checkpoint: Path, device: str, use_ema: bool) -> tuple[Any, Any, str]:
    payload = torch.load(checkpoint.open("rb"), pickle_module=dill, map_location="cpu")
    cfg = payload.get("cfg", payload.get("config"))
    if cfg is None:
        raise KeyError("Checkpoint has neither cfg nor config")
    if isinstance(cfg, dict):
        cfg = OmegaConf.create(cfg)
    OmegaConf.set_struct(cfg, False)
    policy = hydra.utils.instantiate(cfg.policy)
    state_dicts = payload.get("state_dicts", {})
    state_key = "ema_model" if use_ema and "ema_model" in state_dicts else "model"
    policy.load_state_dict(state_dicts[state_key])
    policy.to(device)
    policy.eval()
    return policy, cfg, state_key


def _build_dataset(cfg: Any, data_path: Path, cache_dir: Path) -> BaseDataset:
    dataset_cfg = copy.deepcopy(cfg.task.dataset)
    OmegaConf.set_struct(dataset_cfg, False)
    dataset_cfg.shard_pattern = [str(data_path)]
    dataset_cfg.cache_dir = str(cache_dir)
    dataset_cfg.val_ratio = 0.1
    dataset_cfg.expected_use_delta_action = False
    dataset = hydra.utils.instantiate(dataset_cfg)
    if not isinstance(dataset, BaseDataset):
        raise TypeError(f"Expected BaseDataset, got {type(dataset)}")
    return dataset


def _offline_student_samples(
    policy: Any,
    cfg: Any,
    data_path: Path,
    cache_dir: Path,
    device: str,
    max_samples: int,
    batch_size: int,
) -> dict[str, np.ndarray]:
    dataset = _build_dataset(cfg, data_path, cache_dir).get_validation_dataset()
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=0)
    output: dict[str, list[np.ndarray]] = {
        "offline_label_action": [],
        "offline_pred_action": [],
        "offline_pred_action_full": [],
        "training_window_motion_condition": [],
        "training_window_condition_pointcloud": [],
        "training_future_motion_condition": [],
        "training_future_condition_pointcloud": [],
    }
    count = 0
    temporal_stride = int(getattr(cfg.policy, "temporal_stride", 1))
    action_index = (int(cfg.n_obs_steps) - 1) * temporal_stride
    with torch.inference_mode():
        for batch in loader:
            remaining = max_samples - count
            if remaining <= 0:
                break
            batch = dict_apply(batch, lambda value: value.to(device, non_blocking=True))
            result = policy.predict_action(batch["obs"], batch["cond"], batch.get("future_cond"))
            keep = min(remaining, int(result["action"].shape[0]))

            def append(name: str, tensor: torch.Tensor) -> None:
                output[name].append(
                    tensor[:keep].detach().to(device="cpu", dtype=torch.float32).numpy()
                )

            append("offline_label_action", batch["action"][:, action_index])
            append("offline_pred_action", result["action"][:, 0])
            append("offline_pred_action_full", result["action_pred"])
            append("training_window_motion_condition", batch["cond"]["motion_condition"])
            append(
                "training_window_condition_pointcloud",
                batch["cond"]["condition_pointcloud"],
            )
            if "future_cond" in batch:
                append(
                    "training_future_motion_condition",
                    batch["future_cond"]["motion_condition"],
                )
                append(
                    "training_future_condition_pointcloud",
                    batch["future_cond"]["condition_pointcloud"],
                )
            count += keep
    return {
        name: np.concatenate(chunks, axis=0)
        for name, chunks in output.items()
        if chunks
    }


def _load_eval_dump(path: Path) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    with np.load(path, allow_pickle=False) as data:
        arrays = {name: np.asarray(data[name]) for name in data.files if name != "metadata_json"}
        metadata = json.loads(str(data["metadata_json"].item()))
    return arrays, metadata


def _lookup_timestep_mean(
    source_steps: np.ndarray,
    source_values: np.ndarray,
    query_steps: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Look up the empirical mean source value for every requested motion timestep."""
    source_steps = np.asarray(source_steps).reshape(-1).astype(np.int64)
    source_values = np.asarray(source_values)
    query_steps = np.asarray(query_steps).reshape(-1).astype(np.int64)
    if source_values.shape[0] != source_steps.shape[0]:
        raise ValueError(
            f"Source timestep/value lengths differ: {source_steps.shape} vs {source_values.shape}"
        )
    output = np.full((query_steps.shape[0], *source_values.shape[1:]), np.nan, dtype=np.float32)
    valid = np.zeros(query_steps.shape[0], dtype=bool)
    for step in np.unique(query_steps):
        source_mask = source_steps == step
        query_mask = query_steps == step
        if np.any(source_mask):
            output[query_mask] = source_values[source_mask].mean(axis=0)
            valid[query_mask] = True
    return output, valid


def _absolute_action_scales(dof_names: list[str]) -> np.ndarray:
    from ohm.rl.config_values.robot import g1_29dof_w_object

    control = g1_29dof_w_object.control
    if not control.action_scales_by_effort_limit_over_p_gain:
        return np.full(len(dof_names), float(control.action_scale), dtype=np.float32)
    scales = []
    for name, effort in zip(dof_names, g1_29dof_w_object.dof_effort_limit_list, strict=True):
        stiffness = [
            float(value) for pattern, value in control.stiffness.items() if pattern in name
        ]
        if len(stiffness) != 1:
            raise ValueError(f"Could not uniquely resolve stiffness for {name!r}: {stiffness}")
        scales.append(float(control.action_scale) * float(effort) / stiffness[0])
    return np.asarray(scales, dtype=np.float32)


def _prepare_condition_arrays(
    raw: dict[str, np.ndarray],
    offline: dict[str, np.ndarray],
    online: dict[str, np.ndarray],
    max_point_rows: int,
    seed: int,
) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    result = {
        "training_motion": raw["training_motion_condition"],
        "training_pc_features": raw["training_condition_pc_features"],
        "training_pc_points": raw["training_condition_pc_points"],
        "matched_training_motion": raw["matched_training_motion_condition"],
        "matched_reference_motion": raw["matched_reference_motion_condition"],
        "matched_training_pc_features": raw["matched_training_condition_pc_features"],
        "matched_reference_pc_features": raw["matched_reference_condition_pc_features"],
        "matched_training_pc_points": raw["matched_training_condition_pc_points"],
        "matched_reference_pc_points": raw["matched_reference_condition_pc_points"],
    }
    if "reference_motion_condition" in online:
        result["eval_reference_motion"] = online["reference_motion_condition"].reshape(
            -1, online["reference_motion_condition"].shape[-1]
        )
    if "reference_condition_pointcloud" in online:
        pc = online["reference_condition_pointcloud"].reshape(
            -1, online["reference_condition_pointcloud"].shape[-2], 3
        )
        result["eval_reference_pc_features"] = _pointcloud_features(pc)
        result["eval_reference_pc_points"] = _row_sample(
            pc.reshape(-1, 3), max_point_rows, rng
        )
    if "training_future_motion_condition" in offline:
        result["training_future_motion"] = offline["training_future_motion_condition"].reshape(
            -1, offline["training_future_motion_condition"].shape[-1]
        )
    if "reference_future_motion_condition" in online:
        result["eval_reference_future_motion"] = online[
            "reference_future_motion_condition"
        ].reshape(-1, online["reference_future_motion_condition"].shape[-1])
    if "training_future_condition_pointcloud" in offline:
        pc = offline["training_future_condition_pointcloud"].reshape(
            -1, offline["training_future_condition_pointcloud"].shape[-2], 3
        )
        result["training_future_pc_features"] = _pointcloud_features(pc)
        result["training_future_pc_points"] = _row_sample(
            pc.reshape(-1, 3), max_point_rows, rng
        )
    if "reference_future_condition_pointcloud" in online:
        pc = online["reference_future_condition_pointcloud"].reshape(
            -1, online["reference_future_condition_pointcloud"].shape[-2], 3
        )
        result["eval_reference_future_pc_features"] = _pointcloud_features(pc)
        result["eval_reference_future_pc_points"] = _row_sample(
            pc.reshape(-1, 3), max_point_rows, rng
        )
    return result


def _plot_actions(
    path: Path,
    names: list[str],
    expert: np.ndarray,
    offline_pred: np.ndarray,
    online_pred: np.ndarray | None,
) -> None:
    import matplotlib.pyplot as plt

    cols = 5
    rows = int(np.ceil(expert.shape[1] / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(4.2 * cols, 2.8 * rows), squeeze=False)
    for dim in range(expert.shape[1]):
        ax = axes.flat[dim]
        combined = [expert[:, dim], offline_pred[:, dim]]
        if online_pred is not None:
            combined.append(online_pred[:, dim])
        lo = min(float(np.percentile(values, 0.5)) for values in combined)
        hi = max(float(np.percentile(values, 99.5)) for values in combined)
        bins = np.linspace(lo, hi, 70) if hi > lo else 40
        ax.hist(expert[:, dim], bins=bins, density=True, alpha=0.4, label="expert")
        ax.hist(offline_pred[:, dim], bins=bins, density=True, alpha=0.4, label="offline pred")
        if online_pred is not None:
            ax.hist(online_pred[:, dim], bins=bins, density=True, alpha=0.4, label="online pred")
        ax.set_title(f"{dim:02d} {names[dim] if dim < len(names) else ''}", fontsize=8)
        ax.grid(alpha=0.2)
        if dim == 0:
            ax.legend(fontsize=7)
    for dim in range(expert.shape[1], rows * cols):
        axes.flat[dim].axis("off")
    fig.suptitle("Absolute normalized action distributions", fontsize=14)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def _plot_conditions(path: Path, arrays: dict[str, np.ndarray]) -> None:
    import matplotlib.pyplot as plt

    train_motion = arrays["matched_training_motion"]
    eval_motion = arrays["matched_reference_motion"]
    train_points = arrays["matched_training_pc_points"]
    eval_points = arrays["matched_reference_pc_points"]
    train_features = arrays["matched_training_pc_features"]
    eval_features = arrays["matched_reference_pc_features"]
    fig, axes = plt.subplots(3, 3, figsize=(16, 12))
    dims = np.arange(train_motion.shape[1])
    axes[0, 0].plot(dims, train_motion.mean(axis=0), label="training actual")
    axes[0, 0].plot(dims, eval_motion.mean(axis=0), label="matched reference")
    axes[0, 0].set_title("motion condition mean")
    axes[0, 0].legend()
    axes[0, 1].plot(dims, train_motion.std(axis=0), label="training actual")
    axes[0, 1].plot(dims, eval_motion.std(axis=0), label="matched reference")
    axes[0, 1].set_title("motion condition std")
    mean_shift_z = (
        eval_motion.mean(axis=0) - train_motion.mean(axis=0)
    ) / np.maximum(train_motion.std(axis=0), 1e-6)
    axes[0, 2].bar(dims, mean_shift_z)
    axes[0, 2].axhline(0, color="black", linewidth=0.5)
    axes[0, 2].set_title("motion mean shift (training std units)")
    coord_names = ("x", "y", "z")
    for coord in range(3):
        ax = axes[1, coord]
        combined = np.concatenate([train_points[:, coord], eval_points[:, coord]])
        lo, hi = np.percentile(combined, [0.5, 99.5])
        bins = np.linspace(lo, hi, 80)
        ax.hist(train_points[:, coord], bins=bins, density=True, alpha=0.5, label="training actual")
        ax.hist(eval_points[:, coord], bins=bins, density=True, alpha=0.5, label="matched reference")
        ax.set_title(f"condition point {coord_names[coord]}")
        ax.legend(fontsize=8)
    for coord in range(3):
        ax = axes[2, coord]
        combined = np.concatenate([train_features[:, coord], eval_features[:, coord]])
        lo, hi = np.percentile(combined, [0.5, 99.5])
        bins = np.linspace(lo, hi, 70)
        ax.hist(train_features[:, coord], bins=bins, density=True, alpha=0.5, label="training actual")
        ax.hist(eval_features[:, coord], bins=bins, density=True, alpha=0.5, label="matched reference")
        ax.set_title(f"cloud centroid {coord_names[coord]}")
    for ax in axes.flat:
        ax.grid(alpha=0.2)
    fig.suptitle("Paired same-timestep training actual vs reconstructed reference condition", fontsize=14)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--eval-dump", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--max-offline-samples", type=int, default=512)
    parser.add_argument("--max-point-rows", type=int, default=300000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no-ema", action="store_true")
    parser.add_argument("--cache-dir", type=Path, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    for path in (args.checkpoint, args.data, args.eval_dump):
        if not path.is_file():
            raise FileNotFoundError(path)
    if args.max_offline_samples < 1 or args.max_point_rows < 1:
        raise ValueError("Sampling limits must be positive")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    print(f"[1/4] Reading expert/training distributions from {args.data}", flush=True)
    raw, dataset_metadata, sample_metadata = _read_processed_tar(
        args.data, args.max_point_rows, args.seed
    )
    action_type = sample_metadata.get(
        "action_type", dataset_metadata.get("action_type", "absolute_action")
    )
    if bool(sample_metadata.get("use_delta_action", dataset_metadata.get("use_delta_action", False))):
        raise ValueError("This analysis intentionally requires the original absolute-action dataset")
    if action_type != "absolute_action":
        raise ValueError(f"Expected absolute_action, got {action_type!r}")

    print(f"[2/4] Loading checkpoint and sampling held-out windows: {args.checkpoint}", flush=True)
    policy, cfg, state_key = _load_policy(args.checkpoint, args.device, not args.no_ema)
    checkpoint_delta = bool(OmegaConf.select(cfg, "use_delta_action") or False)
    if checkpoint_delta:
        raise ValueError("This analysis intentionally requires an original absolute-action checkpoint")
    cache_dir = args.cache_dir or (args.data.parent / ".ohm_dp3_analysis_cache")
    offline = _offline_student_samples(
        policy,
        cfg,
        args.data,
        cache_dir,
        args.device,
        args.max_offline_samples,
        args.batch_size,
    )
    del policy
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    print(f"[3/4] Reading online eval reference conditions: {args.eval_dump}", flush=True)
    online, eval_metadata = _load_eval_dump(args.eval_dump)
    if eval_metadata.get("action_type") != "absolute_action":
        raise ValueError(
            f"Eval dump action_type={eval_metadata.get('action_type')!r}; expected absolute_action"
        )
    conditions = _prepare_condition_arrays(
        raw, offline, online, args.max_point_rows, args.seed
    )

    expert_action = raw["expert_action"]
    label_action = offline["offline_label_action"]
    offline_action = offline["offline_pred_action"]
    online_action = online.get("online_action")
    dof_names = [str(name) for name in sample_metadata.get("dof_names", [])]
    action_scales = _absolute_action_scales(dof_names)
    paired = _paired_error(label_action, offline_action)
    target_error = (offline_action - label_action) * action_scales[None, :]
    paired["pd_target_rmse_rad"] = np.sqrt(np.mean(np.square(target_error), axis=0))
    paired["global_pd_target_rmse_rad"] = float(np.sqrt(np.mean(np.square(target_error))))

    online_steps = np.asarray(online["motion_timestep"]).reshape(-1).astype(np.int64)
    time_matched_expert_action, action_step_valid = _lookup_timestep_mean(
        raw["motion_timestep"], raw["expert_action"], online_steps
    )
    if not np.all(action_step_valid):
        missing = sorted(set(int(value) for value in online_steps[~action_step_valid]))
        raise ValueError(f"Processed data has no expert action for online motion steps {missing}")
    online_time_matched_action_error = _paired_error(
        time_matched_expert_action, online_action
    )
    online_time_matched_target_error = (
        online_action - time_matched_expert_action
    ) * action_scales[None, :]
    online_time_matched_action_error["pd_target_rmse_rad"] = np.sqrt(
        np.mean(np.square(online_time_matched_target_error), axis=0)
    )
    online_time_matched_action_error["global_pd_target_rmse_rad"] = float(
        np.sqrt(np.mean(np.square(online_time_matched_target_error)))
    )

    n_obs_steps = int(cfg.n_obs_steps)
    horizon = int(cfg.horizon)
    temporal_stride = int(getattr(cfg.policy, "temporal_stride", 1))
    condition_start_steps = online_steps - (n_obs_steps - 1) * temporal_stride
    horizon_steps = condition_start_steps[:, None] + np.arange(horizon)[None, :]
    min_step = int(raw["matched_motion_timestep"].min())
    max_step = int(raw["matched_motion_timestep"].max())
    horizon_steps = np.clip(horizon_steps, min_step, max_step)
    stored_reference_motion, motion_step_valid = _lookup_timestep_mean(
        raw["matched_motion_timestep"],
        raw["matched_reference_motion_condition"],
        horizon_steps.reshape(-1),
    )
    online_reference_motion = online["reference_motion_condition"].reshape(
        -1, online["reference_motion_condition"].shape[-1]
    )
    online_vs_stored_reference_motion = _paired_error(
        stored_reference_motion[motion_step_valid],
        online_reference_motion[motion_step_valid],
    )
    online_reference_pc = online["reference_condition_pointcloud"].reshape(
        -1, online["reference_condition_pointcloud"].shape[-2], 3
    )
    online_reference_pc_features = _pointcloud_features(online_reference_pc)
    stored_reference_pc_features, pc_step_valid = _lookup_timestep_mean(
        raw["matched_motion_timestep"],
        raw["matched_reference_condition_pc_features"],
        horizon_steps.reshape(-1),
    )
    online_vs_stored_reference_pc_features = _paired_error(
        stored_reference_pc_features[pc_step_valid],
        online_reference_pc_features[pc_step_valid],
    )
    future_offsets = np.asarray(
        [int(value) for value in (getattr(cfg.policy, "future_cond_offsets", []) or [])],
        dtype=np.int64,
    )
    online_vs_stored_reference_future_motion: dict[str, Any] | None = None
    online_vs_stored_reference_future_pc_features: dict[str, Any] | None = None
    future_motion_step_valid = np.empty((0,), dtype=bool)
    future_pc_step_valid = np.empty((0,), dtype=bool)
    if future_offsets.size:
        future_steps = condition_start_steps[:, None] + future_offsets[None, :]
        future_steps = np.clip(future_steps, min_step, max_step)
        stored_future_motion, future_motion_step_valid = _lookup_timestep_mean(
            raw["matched_motion_timestep"],
            raw["matched_reference_motion_condition"],
            future_steps.reshape(-1),
        )
        online_future_motion = online["reference_future_motion_condition"].reshape(
            -1, online["reference_future_motion_condition"].shape[-1]
        )
        online_vs_stored_reference_future_motion = _paired_error(
            stored_future_motion[future_motion_step_valid],
            online_future_motion[future_motion_step_valid],
        )
        online_future_pc = online["reference_future_condition_pointcloud"].reshape(
            -1, online["reference_future_condition_pointcloud"].shape[-2], 3
        )
        online_future_pc_features = _pointcloud_features(online_future_pc)
        stored_future_pc_features, future_pc_step_valid = _lookup_timestep_mean(
            raw["matched_motion_timestep"],
            raw["matched_reference_condition_pc_features"],
            future_steps.reshape(-1),
        )
        online_vs_stored_reference_future_pc_features = _paired_error(
            stored_future_pc_features[future_pc_step_valid],
            online_future_pc_features[future_pc_step_valid],
        )

    result: dict[str, Any] = {
        "format": "ohm.dp3_distribution_analysis.v1",
        "inputs": {
            "checkpoint": args.checkpoint,
            "checkpoint_state": state_key,
            "data": args.data,
            "eval_dump": args.eval_dump,
            "dataset_action_type": action_type,
            "training_condition_semantics": {
                "motion_condition": sample_metadata.get("motion_condition_source"),
                "coordinate_frame": sample_metadata.get("coordinate_frame"),
                "actual_object_condition_applied": sample_metadata.get(
                    "actual_object_condition_applied"
                ),
                "actual_condition_timestep_offset": sample_metadata.get(
                    "actual_condition_timestep_offset"
                ),
            },
            "eval_condition_semantics": eval_metadata,
        },
        "action": {
            "dof_names": dof_names,
            "action_scales_rad": action_scales,
            "expert_raw": _summary(expert_action),
            "offline_label": _summary(label_action),
            "offline_prediction": _summary(offline_action),
            "offline_prediction_vs_paired_label": paired,
            "offline_prediction_vs_expert_distribution": _distribution_shift(
                expert_action, offline_action
            ),
            "online_prediction": _summary(online_action) if online_action is not None else None,
            "online_prediction_vs_expert_distribution": (
                _distribution_shift(expert_action, online_action)
                if online_action is not None
                else None
            ),
            "online_prediction_vs_time_matched_expert_mean": (
                online_time_matched_action_error
            ),
            "time_matched_expert_mean": _summary(time_matched_expert_action),
        },
        "condition": {
            "pointcloud_feature_names": [
                "centroid_x", "centroid_y", "centroid_z",
                "std_x", "std_y", "std_z",
                "min_x", "min_y", "min_z",
                "max_x", "max_y", "max_z",
                "radius_mean", "radius_std", "radius_p95", "radius_max",
            ],
            "matched_same_timestep": {
                "method": (
                    "For each processed frame t, compare the stored training condition "
                    "(actual object at t+1 in actual camera t) with the reference object at "
                    "t+1 and reference motion at t, reconstructed in the reference camera "
                    "at t from the recorded rigid camera mount."
                ),
                "training_actual_motion": _summary(
                    conditions["matched_training_motion"]
                ),
                "reference_motion": _summary(conditions["matched_reference_motion"]),
                "reference_motion_vs_training_actual_distribution": _distribution_shift(
                    conditions["matched_training_motion"],
                    conditions["matched_reference_motion"],
                ),
                "reference_motion_vs_training_actual_paired": _paired_error(
                    conditions["matched_training_motion"],
                    conditions["matched_reference_motion"],
                ),
                "training_actual_pointcloud_features": _summary(
                    conditions["matched_training_pc_features"]
                ),
                "reference_pointcloud_features": _summary(
                    conditions["matched_reference_pc_features"]
                ),
                "reference_pointcloud_features_vs_training_actual_distribution": _distribution_shift(
                    conditions["matched_training_pc_features"],
                    conditions["matched_reference_pc_features"],
                ),
                "reference_pointcloud_features_vs_training_actual_paired": _paired_error(
                    conditions["matched_training_pc_features"],
                    conditions["matched_reference_pc_features"],
                ),
                "training_actual_point_coordinates": _summary(
                    conditions["matched_training_pc_points"]
                ),
                "reference_point_coordinates": _summary(
                    conditions["matched_reference_pc_points"]
                ),
                "reference_point_coordinates_vs_training_actual_distribution": _distribution_shift(
                    conditions["matched_training_pc_points"],
                    conditions["matched_reference_pc_points"],
                ),
            },
            "online_eval_input_vs_full_training_distribution": {
                "warning": (
                    "This comparison is not phase-matched: it compares the first online eval "
                    "steps with the full training dataset. Use it to inspect the actual policy "
                    "input distribution, not to isolate the actual/reference source change."
                ),
                "training_motion": _summary(conditions["training_motion"]),
                "eval_reference_motion": _summary(conditions["eval_reference_motion"]),
                "eval_reference_motion_vs_training": _distribution_shift(
                    conditions["training_motion"], conditions["eval_reference_motion"]
                ),
                "training_pointcloud_features": _summary(
                    conditions["training_pc_features"]
                ),
                "eval_reference_pointcloud_features": _summary(
                    conditions["eval_reference_pc_features"]
                ),
                "eval_reference_pointcloud_features_vs_training": _distribution_shift(
                    conditions["training_pc_features"],
                    conditions["eval_reference_pc_features"],
                ),
                "training_point_coordinates": _summary(conditions["training_pc_points"]),
                "eval_reference_point_coordinates": _summary(
                    conditions["eval_reference_pc_points"]
                ),
                "eval_reference_point_coordinates_vs_training": _distribution_shift(
                    conditions["training_pc_points"],
                    conditions["eval_reference_pc_points"],
                ),
            },
            "online_eval_vs_stored_reference_same_timestep": {
                "method": (
                    "Align every online condition horizon slot by motion_timestep with the "
                    "reference condition reconstructed solely from collect/processed arrays."
                ),
                "motion_valid_rows": int(motion_step_valid.sum()),
                "motion_total_rows": int(motion_step_valid.size),
                "motion_paired_error": online_vs_stored_reference_motion,
                "pointcloud_feature_valid_rows": int(pc_step_valid.sum()),
                "pointcloud_feature_total_rows": int(pc_step_valid.size),
                "pointcloud_feature_paired_error": online_vs_stored_reference_pc_features,
                "future_offsets": future_offsets,
                "future_motion_valid_rows": int(future_motion_step_valid.sum()),
                "future_motion_total_rows": int(future_motion_step_valid.size),
                "future_motion_paired_error": online_vs_stored_reference_future_motion,
                "future_pointcloud_feature_valid_rows": int(future_pc_step_valid.sum()),
                "future_pointcloud_feature_total_rows": int(future_pc_step_valid.size),
                "future_pointcloud_feature_paired_error": (
                    online_vs_stored_reference_future_pc_features
                ),
            },
        },
    }
    if "training_future_motion" in conditions and "eval_reference_future_motion" in conditions:
        result["condition"]["future_motion"] = {
            "training": _summary(conditions["training_future_motion"]),
            "eval_reference": _summary(conditions["eval_reference_future_motion"]),
            "eval_reference_vs_training": _distribution_shift(
                conditions["training_future_motion"],
                conditions["eval_reference_future_motion"],
            ),
        }
    if (
        "training_future_pc_features" in conditions
        and "eval_reference_future_pc_features" in conditions
    ):
        result["condition"]["future_pointcloud_features"] = {
            "training": _summary(conditions["training_future_pc_features"]),
            "eval_reference": _summary(conditions["eval_reference_future_pc_features"]),
            "eval_reference_vs_training": _distribution_shift(
                conditions["training_future_pc_features"],
                conditions["eval_reference_future_pc_features"],
            ),
        }

    print("[4/4] Writing JSON and plots", flush=True)
    json_path = args.output_dir / "distribution_analysis.json"
    json_path.write_text(json.dumps(_jsonable(result), indent=2) + "\n", encoding="utf-8")
    _plot_actions(
        args.output_dir / "action_distribution.png",
        dof_names,
        expert_action,
        offline_action,
        online_action,
    )
    _plot_conditions(args.output_dir / "condition_distribution.png", conditions)
    summary = {
        "offline_action_global_rmse": paired["global_rmse"],
        "offline_pd_target_global_rmse_rad": paired["global_pd_target_rmse_rad"],
        "offline_action_mean_correlation": paired["mean_correlation"],
        "offline_action_distribution_mean_abs_z": result["action"][
            "offline_prediction_vs_expert_distribution"
        ]["mean_abs_z"],
        "online_action_distribution_mean_abs_z": (
            result["action"]["online_prediction_vs_expert_distribution"]["mean_abs_z"]
            if online_action is not None
            else None
        ),
        "online_action_vs_time_matched_expert_global_rmse": (
            online_time_matched_action_error["global_rmse"]
        ),
        "online_pd_target_vs_time_matched_expert_global_rmse_rad": (
            online_time_matched_action_error["global_pd_target_rmse_rad"]
        ),
        "matched_motion_condition_global_rmse": result["condition"][
            "matched_same_timestep"
        ]["reference_motion_vs_training_actual_paired"]["global_rmse"],
        "matched_motion_condition_mean_abs_z": result["condition"][
            "matched_same_timestep"
        ]["reference_motion_vs_training_actual_distribution"]["mean_abs_z"],
        "matched_motion_condition_max_abs_z": result["condition"][
            "matched_same_timestep"
        ]["reference_motion_vs_training_actual_distribution"]["max_abs_z"],
        "matched_condition_pc_feature_global_rmse": result["condition"][
            "matched_same_timestep"
        ]["reference_pointcloud_features_vs_training_actual_paired"]["global_rmse"],
        "matched_condition_pc_centroid_mean_abs_z": float(
            np.mean(
                np.abs(
                    result["condition"]["matched_same_timestep"][
                        "reference_pointcloud_features_vs_training_actual_distribution"
                    ]["mean_shift_z"][:3]
                )
            )
        ),
        "matched_condition_pc_feature_mean_abs_z": result["condition"][
            "matched_same_timestep"
        ]["reference_pointcloud_features_vs_training_actual_distribution"]["mean_abs_z"],
        "online_motion_vs_full_training_mean_abs_z": result["condition"][
            "online_eval_input_vs_full_training_distribution"
        ]["eval_reference_motion_vs_training"]["mean_abs_z"],
        "online_condition_pc_vs_full_training_feature_mean_abs_z": result["condition"][
            "online_eval_input_vs_full_training_distribution"
        ]["eval_reference_pointcloud_features_vs_training"]["mean_abs_z"],
        "online_motion_vs_stored_reference_same_timestep_global_rmse": result[
            "condition"
        ]["online_eval_vs_stored_reference_same_timestep"]["motion_paired_error"][
            "global_rmse"
        ],
        "online_condition_pc_vs_stored_reference_same_timestep_feature_global_rmse": result[
            "condition"
        ]["online_eval_vs_stored_reference_same_timestep"][
            "pointcloud_feature_paired_error"
        ]["global_rmse"],
        "online_future_motion_vs_stored_reference_same_timestep_global_rmse": (
            result["condition"]["online_eval_vs_stored_reference_same_timestep"][
                "future_motion_paired_error"
            ]["global_rmse"]
            if online_vs_stored_reference_future_motion is not None
            else None
        ),
        "online_future_condition_pc_vs_stored_reference_same_timestep_feature_global_rmse": (
            result["condition"]["online_eval_vs_stored_reference_same_timestep"][
                "future_pointcloud_feature_paired_error"
            ]["global_rmse"]
            if online_vs_stored_reference_future_pc_features is not None
            else None
        ),
    }
    summary_path = args.output_dir / "summary.json"
    summary_path.write_text(json.dumps(_jsonable(summary), indent=2) + "\n", encoding="utf-8")
    print(json.dumps(_jsonable(summary), indent=2))
    print(f"[Saved] {json_path}")
    print(f"[Saved] {summary_path}")


if __name__ == "__main__":
    main()
