from __future__ import annotations

import copy
import glob
import hashlib
import io
import json
from pathlib import Path
import tarfile
from typing import Sequence

from filelock import FileLock
import numpy as np
from omegaconf import ListConfig
import torch

from ohm.distill.dp3.common.pytorch_util import dict_apply
from ohm.distill.dp3.dataset.base_dataset import BaseDataset
from ohm.distill.dp3.model.common.normalizer import LinearNormalizer, SingleFieldLinearNormalizer


REQUIRED_FIELDS = (
    "proprio",
    "motion_condition",
    "actions",
    "observation_pointcloud",
    "condition_pointcloud",
)
OPTIONAL_FIELDS = ("action_loss_mask", "synthetic_robot_pointcloud", "depth_image")
CACHE_VERSION = 6


def _resolve_shards(patterns: str | Sequence[str] | ListConfig) -> list[Path]:
    values = [patterns] if isinstance(patterns, str) else list(patterns)
    paths: list[Path] = []
    for pattern in values:
        paths.extend(Path(path) for path in glob.glob(str(Path(str(pattern)).expanduser())))
    paths = sorted(set(path.resolve() for path in paths))
    if not paths:
        raise FileNotFoundError(f"No OHM processed data tar matched {values}")
    return paths


class OHMDP3Dataset(BaseDataset):
    """Windowed DP3 dataset backed by mmap arrays extracted from OHM processed tars."""

    def __init__(
        self,
        shard_pattern: str | Sequence[str] | ListConfig,
        horizon: int,
        pad_before: int,
        pad_after: int,
        future_cond_offsets: Sequence[int] | None = None,
        n_obs_steps: int = 2,
        n_prio_steps: int | None = None,
        n_action_steps: int = 1,
        temporal_stride: int = 1,
        cover_valid_action_chunks: bool = False,
        seed: int = 42,
        val_ratio: float = 0.1,
        max_episodes: int | None = None,
        action_clip: Sequence[float] | None = None,
        cache_dir: str | None = None,
        use_synthetic_robot_pointcloud: bool = True,
        use_observation_pointcloud: bool = True,
        use_depth: bool = False,
        expected_use_delta_action: bool | None = None,
        expected_use_depth: bool | None = None,
        expected_depth_source: str | None = None,
        expected_depth_shape: Sequence[int] | None = None,
        expected_depth_crop: Sequence[int] | None = None,
        expected_depth_normalization_max_m: float | None = None,
        expected_depth_coordinate_frame: str | None = None,
        expected_with_base: bool | None = None,
        expected_relative_pose_to_base: bool | None = None,
        expected_pc_frame: str | None = None,
        expected_include_vel: bool | None = None,
        expected_include_prev: bool | None = None,
        expected_actual_condition_timestep_offset: int | None = None,
        expected_object_condition_frame_timestep_offset: int | None = None,
        expected_use_joints_condition: bool = False,
        expected_use_actual_condition: bool | None = None,
        joints_relative_base: bool = False,
        joints_condition_mode: str = "q_qvel",
        condition_rotation_anchor: str = "actual",
    ) -> None:
        self.joints_relative_base = bool(joints_relative_base)
        self.joints_condition_mode = joints_condition_mode
        self.condition_rotation_anchor = condition_rotation_anchor
        if self.joints_relative_base and not expected_use_joints_condition:
            raise ValueError("joints_relative_base requires joint conditions")
        self.horizon = int(horizon)
        self.pad_before = int(pad_before)
        self.pad_after = int(pad_after)
        self.n_obs_steps = int(n_obs_steps)
        self.n_prio_steps = self.n_obs_steps if n_prio_steps is None else int(n_prio_steps)
        self.n_action_steps = int(n_action_steps)
        self.temporal_stride = int(temporal_stride)
        self.action_start_index = (self.n_obs_steps - 1) * self.temporal_stride
        self.cover_valid_action_chunks = bool(cover_valid_action_chunks)
        self.future_cond_offsets = tuple(sorted({int(v) for v in (future_cond_offsets or [])}))
        self.sample_horizon = (
            self.horizon
            if self.cover_valid_action_chunks
            else max(self.horizon, max(self.future_cond_offsets, default=-1) + 1)
        )
        if (
            self.horizon < 1
            or self.n_obs_steps < 1
            or self.n_prio_steps < 1
            or self.n_action_steps < 1
            or self.temporal_stride < 1
        ):
            raise ValueError(
                "horizon, n_obs_steps, n_prio_steps, n_action_steps and temporal_stride must be positive"
            )
        if any(v < 0 for v in self.future_cond_offsets):
            raise ValueError("future_cond_offsets must be non-negative")
        if self.action_start_index + self.n_action_steps > self.horizon:
            raise ValueError(
                "Dense action horizon is too short for the strided observation history and "
                "execution chunk: "
                f"action_start_index={self.action_start_index}, "
                f"n_action_steps={self.n_action_steps}, horizon={self.horizon}"
            )
        if self.cover_valid_action_chunks:
            expected_pad_before = self.action_start_index
            expected_pad_after = (
                self.horizon - self.action_start_index - self.n_action_steps
            )
            if self.pad_before != expected_pad_before or self.pad_after != expected_pad_after:
                raise ValueError(
                    "cover_valid_action_chunks=True requires padding that enumerates every "
                    "fully executable action chunk: "
                    f"pad_before={expected_pad_before}, pad_after={expected_pad_after}, "
                    f"got {self.pad_before}, {self.pad_after}"
                )
        self._action_clip = tuple(float(v) for v in action_clip) if action_clip is not None else None
        self.use_synthetic_robot_pointcloud = bool(use_synthetic_robot_pointcloud)
        self.use_observation_pointcloud = bool(use_observation_pointcloud)
        self.use_depth = bool(use_depth)
        self.use_joints_condition = bool(expected_use_joints_condition)
        self.use_actual_condition = expected_use_actual_condition
        if self.use_synthetic_robot_pointcloud and not self.use_observation_pointcloud:
            raise ValueError(
                "Synthetic robot PC cannot be enabled when observation PC is disabled"
            )
        self.use_delta_action = (
            None if expected_use_delta_action is None else bool(expected_use_delta_action)
        )
        self.with_base = None if expected_with_base is None else bool(expected_with_base)
        self.relative_pose_to_base = (
            None
            if expected_relative_pose_to_base is None
            else bool(expected_relative_pose_to_base)
        )
        self.pc_frame = (
            None if expected_pc_frame is None else str(expected_pc_frame).strip().lower()
        )
        if self.pc_frame not in {None, "cam", "base"}:
            raise ValueError("expected_pc_frame must be 'cam', 'base', or None")
        self.include_vel = (
            None if expected_include_vel is None else bool(expected_include_vel)
        )
        self.include_prev = (
            None if expected_include_prev is None else bool(expected_include_prev)
        )
        if self.relative_pose_to_base and not self.with_base:
            raise ValueError("expected_relative_pose_to_base=True requires expected_with_base=True")
        if self.use_joints_condition:
            from ohm.distill.dp3.joints_condition import validate_joints_options
            validate_joints_options(self.with_base, self.include_vel, self.include_prev)

        shards = _resolve_shards(shard_pattern)
        self._validate_dataset_contract(
            shards,
            self.use_delta_action,
            True if self.use_depth else None,
            expected_depth_source,
            expected_depth_shape,
            expected_depth_crop,
            expected_depth_normalization_max_m,
            expected_depth_coordinate_frame,
            self.with_base,
            self.relative_pose_to_base,
            self.pc_frame,
            self.include_vel,
            self.include_prev,
            expected_actual_condition_timestep_offset,
            expected_object_condition_frame_timestep_offset,
            self.use_joints_condition,
            expected_use_actual_condition,
        )
        cache_base = Path(cache_dir).expanduser() if cache_dir else shards[0].parent / ".ohm_dp3_cache"
        signature = json.dumps(
            [(str(path), path.stat().st_size, path.stat().st_mtime_ns) for path in shards],
            separators=(",", ":"),
        )
        cache_key = hashlib.sha256(f"{CACHE_VERSION}:{signature}".encode()).hexdigest()[:16]
        self.cache_path = cache_base / cache_key
        self._prepare_cache(shards, self.cache_path)

        manifest = json.loads((self.cache_path / "manifest.json").read_text())
        records = manifest["episodes"][:max_episodes]
        self.episodes = [
            {field: np.load(self.cache_path / record[field], mmap_mode="r") for field in record if field != "key"}
            for record in records
        ]
        self.episode_keys = [record["key"] for record in records]
        if not self.episodes:
            raise RuntimeError("No episodes found in processed OHM data")
        self.contract = self._validate_contract()
        expected_proprio_shape = (
            (64 if self.with_base else 57)
            + (35 if self.include_vel else 0)
            + (29 if self.include_prev else 0),
        )
        expected_motion_shape = (62 if self.with_base else 58,)
        if self.use_joints_condition:
            expected_proprio_shape, expected_motion_shape = (100,), (65,)
        if self.with_base is not None and self.contract["proprio"] != expected_proprio_shape:
            raise ValueError(
                "Processed proprio shape does not match base-pose contract: "
                f"with_base={self.with_base}, actual={self.contract['proprio']}, "
                f"expected={expected_proprio_shape}"
            )
        if (
            self.with_base is not None
            and self.contract["motion_condition"] != expected_motion_shape
        ):
            raise ValueError(
                "Processed motion_condition shape does not match base-pose contract: "
                f"with_base={self.with_base}, actual={self.contract['motion_condition']}, "
                f"expected={expected_motion_shape}"
            )
        if self.use_synthetic_robot_pointcloud and "synthetic_robot_pointcloud" not in self.contract:
            raise KeyError("Dataset config enables synthetic robot PC, but the processed tar has none")
        if self.use_depth and "depth_image" not in self.contract:
            raise KeyError("Dataset config enables depth, but the processed tar has no depth_image")

        rng = np.random.default_rng(seed)
        episode_ids = np.arange(len(self.episodes))
        rng.shuffle(episode_ids)
        n_val = int(round(len(episode_ids) * float(val_ratio)))
        if val_ratio > 0 and len(episode_ids) > 1:
            n_val = min(max(n_val, 1), len(episode_ids) - 1)
        else:
            n_val = 0
        self._val_episode_ids = set(int(v) for v in episode_ids[:n_val])
        self._train_episode_ids = set(int(v) for v in episode_ids[n_val:])
        self._is_validation = False
        self.index = self._build_index(self._train_episode_ids)

    @staticmethod
    def _validate_dataset_contract(
        shards: list[Path],
        expected_use_delta_action: bool | None,
        expected_use_depth: bool | None,
        expected_depth_source: str | None,
        expected_depth_shape: Sequence[int] | None,
        expected_depth_crop: Sequence[int] | None,
        expected_depth_normalization_max_m: float | None,
        expected_depth_coordinate_frame: str | None,
        expected_with_base: bool | None,
        expected_relative_pose_to_base: bool | None,
        expected_pc_frame: str | None,
        expected_include_vel: bool | None,
        expected_include_prev: bool | None,
        expected_actual_condition_timestep_offset: int | None,
        expected_object_condition_frame_timestep_offset: int | None,
        expected_use_joints_condition: bool = False,
        expected_use_actual_condition: bool | None = None,
    ) -> None:
        if (
            expected_use_delta_action is None
            and expected_use_depth is None
            and expected_depth_source is None
            and expected_depth_shape is None
            and expected_depth_crop is None
            and expected_depth_normalization_max_m is None
            and expected_depth_coordinate_frame is None
            and expected_with_base is None
            and expected_relative_pose_to_base is None
            and expected_pc_frame is None
            and expected_include_vel is None
            and expected_include_prev is None
            and expected_actual_condition_timestep_offset is None
            and expected_object_condition_frame_timestep_offset is None
            and not expected_use_joints_condition
            and expected_use_actual_condition is None
        ):
            return
        for shard in shards:
            with tarfile.open(shard, "r:*") as archive:
                try:
                    member = archive.getmember("_dataset_metadata.json")
                except KeyError as error:
                    raise KeyError(
                        f"{shard} has no _dataset_metadata.json; cannot validate dataset contract"
                    ) from error
                source = archive.extractfile(member)
                if source is None:
                    raise IOError(f"Could not read action metadata from {shard}")
                metadata = json.load(source)
            if expected_use_delta_action is not None:
                expected_type = (
                    "joint_position_delta_action"
                    if expected_use_delta_action
                    else "absolute_action"
                )
                actual_delta = bool(metadata.get("use_delta_action", False))
                actual_type = metadata.get(
                    "action_type",
                    "joint_position_delta_action" if actual_delta else "absolute_action",
                )
                if actual_delta != expected_use_delta_action or actual_type != expected_type:
                    raise ValueError(
                        "Training action contract mismatch: "
                        f"config use_delta_action={expected_use_delta_action}, but {shard} declares "
                        f"use_delta_action={actual_delta}, action_type={actual_type!r}."
                    )
            if expected_use_depth is not None:
                actual_use_depth = bool(metadata.get("use_depth", False))
                if actual_use_depth != expected_use_depth:
                    raise ValueError(
                        "Training depth contract mismatch: "
                        f"config use_depth={expected_use_depth}, but {shard} declares "
                        f"use_depth={actual_use_depth}. Reprocess the data with matching "
                        "--use-depth/--no-use-depth."
                    )
                if expected_use_depth:
                    actual_depth_source = metadata.get("depth_source")
                    actual_depth_shape = metadata.get("depth_shape")
                    actual_depth_crop = metadata.get("depth_crop")
                    actual_depth_normalization_max_m = metadata.get(
                        "depth_normalization_max_m"
                    )
                    actual_depth_coordinate_frame = metadata.get(
                        "depth_coordinate_frame"
                    )
                    if (
                        expected_depth_source is not None
                        and actual_depth_source != str(expected_depth_source)
                    ):
                        raise ValueError(
                            "Training depth-source mismatch: "
                            f"config={expected_depth_source!r}, data={actual_depth_source!r}."
                        )
                    if (
                        expected_depth_shape is not None
                        and list(actual_depth_shape or [])
                        != [int(value) for value in expected_depth_shape]
                    ):
                        raise ValueError(
                            "Training depth-shape mismatch: "
                            f"config={list(expected_depth_shape)}, data={actual_depth_shape}."
                        )
                    if (
                        expected_depth_crop is not None
                        and list(actual_depth_crop or [])
                        != [int(value) for value in expected_depth_crop]
                    ):
                        raise ValueError(
                            "Training depth-crop mismatch: "
                            f"config={list(expected_depth_crop)}, data={actual_depth_crop}."
                        )
                    if expected_depth_normalization_max_m is not None:
                        if (
                            actual_depth_normalization_max_m is None
                            or not np.isclose(
                                float(actual_depth_normalization_max_m),
                                float(expected_depth_normalization_max_m),
                            )
                        ):
                            raise ValueError(
                                "Training depth-normalization mismatch: "
                                f"config={expected_depth_normalization_max_m}, "
                                f"data={actual_depth_normalization_max_m}."
                            )
                    if (
                        expected_depth_coordinate_frame is not None
                        and actual_depth_coordinate_frame
                        != str(expected_depth_coordinate_frame)
                    ):
                        raise ValueError(
                            "Training depth-frame mismatch: "
                            f"config={expected_depth_coordinate_frame!r}, "
                            f"data={actual_depth_coordinate_frame!r}."
                        )
            if expected_use_delta_action:
                delta_contract = (
                    metadata.get("action_units"),
                    metadata.get("delta_action_reference"),
                    metadata.get("delta_action_scaling"),
                    metadata.get("delta_target_joint_limit"),
                )
                expected_delta_contract = (
                    "normalized_delta_action",
                    "current_robot_joint_position",
                    "expert_absolute_action_scales",
                    "soft",
                )
                if delta_contract != expected_delta_contract:
                    raise ValueError(
                        "Training delta-action schema is obsolete or incomplete: "
                        f"{shard} declares {delta_contract}, expected "
                        f"{expected_delta_contract}. Reprocess the raw rollouts."
                    )
            actual_with_base = bool(metadata.get("with_base", False))
            from ohm.distill.dp3.joints_condition import JOINTS_CONDITION_VERSION
            actual_joints = bool(metadata.get("use_joints_condition", False))
            if actual_joints != expected_use_joints_condition:
                raise ValueError(f"Joint-condition layout mismatch in {shard}: "
                                 f"dataset={actual_joints}, config={expected_use_joints_condition}")
            if actual_joints and (
                metadata.get("joints_condition_version") != JOINTS_CONDITION_VERSION
                or metadata.get("motion_condition_timestep_offset") != 0
            ):
                raise ValueError(f"Invalid joint-condition version/time alignment in {shard}")
            if expected_use_actual_condition is not None and bool(metadata.get("use_actual_condition", False)) != expected_use_actual_condition:
                raise ValueError(f"Actual/reference joint-condition source mismatch in {shard}")
            actual_relative = bool(metadata.get("relative_pose_to_base", False))
            actual_pc_frame = metadata.get("pc_frame")
            actual_include_vel = bool(metadata.get("include_vel", False))
            actual_include_prev = bool(metadata.get("include_prev", False))
            if actual_with_base or actual_relative or actual_include_vel or actual_pc_frame == "base":
                if metadata.get("base_frame_convention") != "torso_full_v1" or metadata.get("base_body_name") != "torso_link":
                    raise ValueError(
                        f"{shard} uses an old/unspecified base frame. Expected torso_full_v1 "
                        "(torso_link, full rotation). Reprocess; include_vel additionally "
                        "requires collected robot_torso_ang_vel_w. Do not relabel old data."
                    )
            actual_condition_pc_frame = metadata.get(
                "condition_pointcloud_coordinate_frame",
                "ego_camera",
            )
            actual_motion_remaining_frame = metadata.get(
                "motion_condition_remaining_coordinate_frame",
                "ego_camera",
            )
            actual_condition_offset = int(
                metadata.get("actual_condition_timestep_offset", 0)
            )
            actual_condition_frame_offset = int(
                metadata.get("object_condition_frame_timestep_offset", 0)
            )
            if expected_pc_frame is not None:
                if actual_pc_frame is None:
                    raise ValueError(
                        f"{shard} predates the explicit shared PC_FRAME contract. "
                        "Reprocess the raw data."
                    )
                actual_pc_frame = str(actual_pc_frame).strip().lower()
                if actual_pc_frame != expected_pc_frame:
                    raise ValueError(
                        "Training point-cloud frame mismatch: "
                        f"config pc_frame={expected_pc_frame!r}, but {shard} declares "
                        f"pc_frame={actual_pc_frame!r}. Reprocess the data."
                    )
                expected_coordinate_frame = (
                    "torso" if expected_pc_frame == "base" else "ego_camera"
                )
                if actual_condition_pc_frame != expected_coordinate_frame:
                    raise ValueError(
                        "Training condition-pointcloud frame mismatch: "
                        f"dataset declares {actual_condition_pc_frame!r}, expected "
                        f"{expected_coordinate_frame!r} for pc_frame={expected_pc_frame!r}."
                    )
                frame_map = metadata.get("pointcloud_coordinate_frames", {})
                for field in (
                    "observation_pointcloud",
                    "condition_pointcloud",
                    "condition_object_pointcloud",
                    "condition_terrain_pointcloud",
                    "synthetic_robot_pointcloud",
                ):
                    actual_frame = (
                        frame_map.get(field)
                        if isinstance(frame_map, dict)
                        else None
                    )
                    if actual_frame != expected_coordinate_frame:
                        raise ValueError(
                            "Training point-cloud fields do not share PC_FRAME: "
                            f"{field}={actual_frame!r}, expected "
                            f"{expected_coordinate_frame!r} in {shard}. Reprocess the data."
                        )
            if (
                expected_actual_condition_timestep_offset is not None
                and actual_condition_offset
                != int(expected_actual_condition_timestep_offset)
            ):
                raise ValueError(
                    "Training object-condition timestep mismatch: "
                    f"config expects t+{expected_actual_condition_timestep_offset}, "
                    f"but {shard} declares t+{actual_condition_offset}. Reprocess the data."
                )
            if (
                expected_object_condition_frame_timestep_offset is not None
                and actual_condition_frame_offset
                != int(expected_object_condition_frame_timestep_offset)
            ):
                raise ValueError(
                    "Training object-condition frame mismatch: "
                    f"config expects frame(t+{expected_object_condition_frame_timestep_offset}), "
                    f"but {shard} declares frame(t+{actual_condition_frame_offset}). "
                    "Reprocess the data."
                )
            if (
                expected_with_base is not None
                and actual_with_base != expected_with_base
            ):
                raise ValueError(
                    "Training base-pose contract mismatch: "
                    f"config with_base={expected_with_base}, but {shard} declares "
                    f"with_base={actual_with_base}."
                )
            if (
                expected_relative_pose_to_base is not None
                and actual_relative != expected_relative_pose_to_base
            ):
                raise ValueError(
                    "Training relative-pose contract mismatch: "
                    f"config relative_pose_to_base={expected_relative_pose_to_base}, "
                    f"but {shard} declares relative_pose_to_base={actual_relative}."
                )
            if expected_include_vel is not None and actual_include_vel != expected_include_vel:
                raise ValueError(
                    "Training proprio dynamics mismatch: "
                    f"config include_vel={expected_include_vel}, but {shard} declares "
                    f"include_vel={actual_include_vel}. Reprocess the data."
                )
            if expected_include_prev is not None and actual_include_prev != expected_include_prev:
                raise ValueError(
                    "Training previous-action mismatch: "
                    f"config include_prev={expected_include_prev}, but {shard} declares "
                    f"include_prev={actual_include_prev}. Reprocess the data."
                )
            if expected_relative_pose_to_base and not actual_joints:
                if actual_motion_remaining_frame != "torso":
                    raise ValueError(
                        "Training motion-condition frame mismatch: "
                        "relative_pose_to_base=True requires remaining tracked-body "
                        "positions in torso, but "
                        f"{shard} declares {actual_motion_remaining_frame!r}. "
                        "Reprocess the data."
                    )

    @staticmethod
    def _prepare_cache(shards: list[Path], cache_path: Path) -> None:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        with FileLock(str(cache_path) + ".lock", timeout=1800):
            manifest_path = cache_path / "manifest.json"
            if manifest_path.is_file():
                return
            cache_path.mkdir(parents=True, exist_ok=True)
            records: list[dict[str, str]] = []
            for shard_idx, shard in enumerate(shards):
                with tarfile.open(shard, "r:*") as archive:
                    members: dict[str, dict[str, tarfile.TarInfo]] = {}
                    for member in archive.getmembers():
                        if not member.isfile() or "." not in member.name:
                            continue
                        key, suffix = member.name.split(".", 1)
                        if key.startswith("trajectory_"):
                            members.setdefault(key, {})[suffix] = member
                    for key in sorted(members):
                        available = members[key]
                        missing = [field for field in REQUIRED_FIELDS if f"{field}.npy" not in available]
                        if missing:
                            raise KeyError(f"{shard}:{key} is missing fields {missing}")
                        record: dict[str, str] = {"key": f"{shard_idx}:{key}"}
                        for field in (*REQUIRED_FIELDS, *OPTIONAL_FIELDS):
                            member = available.get(f"{field}.npy")
                            if member is None:
                                continue
                            relative = f"shard_{shard_idx:04d}_{key}.{field}.npy"
                            source = archive.extractfile(member)
                            if source is None:
                                raise IOError(f"Could not read {member.name} from {shard}")
                            with source, (cache_path / relative).open("wb") as target:
                                while chunk := source.read(8 * 1024 * 1024):
                                    target.write(chunk)
                            record[field] = relative
                        records.append(record)
            tmp = cache_path / "manifest.json.tmp"
            tmp.write_text(json.dumps({"version": CACHE_VERSION, "episodes": records}, indent=2))
            tmp.replace(manifest_path)

    def _validate_contract(self) -> dict[str, tuple[int, ...]]:
        expected = {
            field: tuple(array.shape[1:])
            for field, array in self.episodes[0].items()
        }
        for key, episode in zip(self.episode_keys, self.episodes, strict=True):
            lengths = {array.shape[0] for array in episode.values()}
            if len(lengths) != 1:
                raise ValueError(f"{key} has inconsistent temporal lengths: {lengths}")
            shapes = {field: tuple(array.shape[1:]) for field, array in episode.items()}
            for field, shape in expected.items():
                if field not in shapes or shapes[field] != shape:
                    raise ValueError(f"{key} field {field} has shape {shapes.get(field)}, expected {shape}")
        return expected

    def _build_index(self, episode_ids: set[int]) -> list[tuple[int, int]]:
        index: list[tuple[int, int]] = []
        for episode_id in sorted(episode_ids):
            length = self.episodes[episode_id]["actions"].shape[0]
            min_start = -self.pad_before
            max_start = length - self.sample_horizon + self.pad_after
            if max_start < min_start:
                max_start = min_start
            index.extend((episode_id, start) for start in range(min_start, max_start + 1))
        return index

    def __len__(self) -> int:
        return len(self.index)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        episode_id, start = self.index[idx]
        episode = self.episodes[episode_id]
        length = episode["actions"].shape[0]
        raw_seq_idx = start + np.arange(self.horizon)
        seq_idx = np.clip(raw_seq_idx, 0, length - 1)
        raw_obs_idx = start + np.arange(self.n_obs_steps) * self.temporal_stride
        obs_idx = np.clip(raw_obs_idx, 0, length - 1)
        # Both histories end at the same current step. Extra cheap history
        # extends backwards without shifting the action/condition window.
        prio_idx = np.clip(
            start + self.action_start_index
            + (np.arange(self.n_prio_steps) - self.n_prio_steps + 1) * self.temporal_stride,
            0, length - 1,
        )
        if self.cover_valid_action_chunks:
            action_loss_mask = (
                np.asarray(episode["action_loss_mask"][seq_idx], dtype=np.float32)
                if "action_loss_mask" in episode
                else np.ones((self.horizon, *episode["actions"].shape[1:]), dtype=np.float32)
            )
            temporal_valid = ((raw_seq_idx >= 0) & (raw_seq_idx < length)).astype(
                np.float32
            )
            action_loss_mask = action_loss_mask * temporal_valid.reshape(
                self.horizon, *([1] * (action_loss_mask.ndim - 1))
            )
        data: dict = {
            "obs": {
                "proprio": np.asarray(episode["proprio"][prio_idx], dtype=np.float32),
            },
            "cond": {
                "motion_condition": np.asarray(episode["motion_condition"][seq_idx], dtype=np.float32),
                "condition_pointcloud": np.asarray(
                    episode["condition_pointcloud"][seq_idx], dtype=np.float32
                ),
            },
            "action": self._clip(np.asarray(episode["actions"][seq_idx], dtype=np.float32)),
        }
        if self.use_observation_pointcloud:
            data["obs"]["observation_pointcloud"] = np.asarray(
                episode["observation_pointcloud"][obs_idx], dtype=np.float32
            )
        if self.use_synthetic_robot_pointcloud:
            data["obs"]["synthetic_robot_pointcloud"] = np.asarray(
                episode["synthetic_robot_pointcloud"][obs_idx], dtype=np.float32
            )
        if self.use_depth:
            data["obs"]["depth_image"] = np.asarray(
                episode["depth_image"][obs_idx], dtype=np.float32
            )
        if self.future_cond_offsets:
            future_idx = np.clip(start + np.asarray(self.future_cond_offsets), 0, length - 1)
            data["future_cond"] = {
                "motion_condition": np.asarray(episode["motion_condition"][future_idx], dtype=np.float32),
                "condition_pointcloud": np.asarray(
                    episode["condition_pointcloud"][future_idx], dtype=np.float32
                ),
            }
        if self.cover_valid_action_chunks:
            data["action_loss_mask"] = action_loss_mask
        elif "action_loss_mask" in episode:
            data["action_loss_mask"] = np.asarray(
                episode["action_loss_mask"][seq_idx], dtype=np.float32
            )
        if self.joints_relative_base:
            from ohm.distill.dp3.joints_condition import relative_joint_inputs
            obs, cond, future = relative_joint_inputs(
                data['obs'], data['cond'], data.get('future_cond'),
                reference_anchor_index=0,
                joints_condition_mode=self.joints_condition_mode,
                condition_rotation_anchor=self.condition_rotation_anchor,
            )
            data['obs'], data['cond'] = obs, cond
            if future is not None:
                data['future_cond'] = future
        return dict_apply(data, torch.from_numpy)

    def _clip(self, action: np.ndarray) -> np.ndarray:
        if self._action_clip is None:
            return action
        return np.clip(action, self._action_clip[0], self._action_clip[1]).astype(np.float32)

    def get_validation_dataset(self) -> "OHMDP3Dataset":
        result = copy.copy(self)
        result._is_validation = True
        result.index = result._build_index(result._val_episode_ids)
        return result

    def get_normalizer(self, **kwargs) -> LinearNormalizer:
        data = {
            "action": np.concatenate([self._clip(np.asarray(ep["actions"])) for ep in self.episodes]),
            "proprio": np.concatenate([np.asarray(ep["proprio"]) for ep in self.episodes]),
            "motion_condition": np.concatenate([np.asarray(ep["motion_condition"]) for ep in self.episodes]),
        }
        normalizer = LinearNormalizer()
        if self.joints_relative_base:
            if data['proprio'].shape[-1] == 100:
                data['proprio'] = data['proprio'][..., 7:]
            # Relative position (metres) and tan/normal axes remain in physical
            # units; fit limits only for q/qdot, not absolute source base poses.
            joints = data['motion_condition'][..., 7:]
            if self.joints_condition_mode == "q_only":
                joints = joints[..., :29]
            data['motion_condition'] = np.concatenate((np.zeros((len(joints), 9), dtype=np.float32), joints), axis=-1)
        normalizer.fit(data=data, last_n_dims=1, mode="limits", **kwargs)
        if self.joints_relative_base:
            with torch.no_grad():
                params = normalizer['motion_condition'].params_dict
                params['scale'][:9] = 1
                params['offset'][:9] = 0
        if self.use_observation_pointcloud:
            normalizer["observation_pointcloud"] = SingleFieldLinearNormalizer.create_identity()
        if self.use_synthetic_robot_pointcloud:
            normalizer["synthetic_robot_pointcloud"] = SingleFieldLinearNormalizer.create_identity()
        if self.use_depth:
            normalizer["depth_image"] = SingleFieldLinearNormalizer.create_identity()
        normalizer["condition_pointcloud"] = SingleFieldLinearNormalizer.create_identity()
        return normalizer

    def get_all_actions(self) -> torch.Tensor:
        return torch.from_numpy(np.concatenate([self._clip(np.asarray(ep["actions"])) for ep in self.episodes]))
