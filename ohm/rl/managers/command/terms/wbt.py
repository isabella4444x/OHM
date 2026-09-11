from __future__ import annotations

import math
import os
import re
from pathlib import Path
from typing import Any, List

import numpy as np
import torch
from loguru import logger

from ohm.rl.config_types.command import MotionConfig, NoiseToInitialPoseConfig
from ohm.rl.envs.wbt.wbt_manager import WholeBodyTrackingManager
from ohm.rl.managers.command.base import CommandTermBase
from ohm.rl.utils.file_cache import cached_open
from ohm.rl.utils.path import resolve_data_file_path
from ohm.rl.utils.rotations import (
    get_euler_xyz,
    quat_apply_xyzw,
    quat_axis_angle_xyzw,
    quat_compose_xyzw,
    quat_error_magnitude_xyzw,
    quat_from_euler_xyz,
    quat_inverse_xyzw,
    slerp,
    yaw_quat,
)
from ohm.rl.utils.simulator_config import SimulatorType


#########################################################################################################
## MotionLoader and AdaptiveTimestepsSampler
#########################################################################################################
class MotionLoader:
    def __init__(
        self,
        motion_file: str,
        robot_body_names: list[str],
        robot_joint_names: list[str],
        contact_file: str | None = None,
        device: str = "cpu",
    ):
        # Resolve the motion file path using importlib.resources
        motion_file = resolve_data_file_path(motion_file)

        logger.info(f"Loading motion file: {motion_file}")
        body_names_in_motion_data, joint_names_in_motion_data = self._load_data_from_motion_npz(motion_file, device)
        self.time_step_total = self._joint_pos.shape[0]
        contact_path = resolve_data_file_path(contact_file) if contact_file else motion_file
        self._load_contact_npz(contact_path, device, required=contact_file is not None)
        body_indexes = self._get_index_of_a_in_b(robot_body_names, body_names_in_motion_data, device)
        joint_indexes = self._get_index_of_a_in_b(robot_joint_names, joint_names_in_motion_data, device)

        self._joint_indexes = joint_indexes
        self._body_indexes = body_indexes

    def _get_index_of_a_in_b(self, a_names: List[str], b_names: List[str], device: str = "cpu") -> torch.Tensor:
        indexes = []
        for name in a_names:
            assert name in b_names, f"The specified name ({name}) doesn't exist: {b_names}"
            indexes.append(b_names.index(name))
        return torch.tensor(indexes, dtype=torch.long, device=device)

    # Expected ohm.rl NPZ keys
    _REQUIRED_KEYS = {
        "fps",
        "joint_pos",
        "joint_vel",
        "body_pos_w",
        "body_quat_w",
        "body_lin_vel_w",
        "body_ang_vel_w",
        "body_names",
        "joint_names",
    }

    def _load_data_from_motion_npz(self, motion_file: str, device: str) -> tuple[list[str], list[str]]:
        with cached_open(motion_file, "rb") as f, np.load(f) as data:
            # Sanity check: warn if not in expected ohm.rl format
            keys = set(data.files)
            missing = self._REQUIRED_KEYS - keys
            if missing:
                logger.warning(
                    f"Motion NPZ '{motion_file}' is missing expected ohm.rl keys: {missing}. "
                    f"All motion data should be in ohm.rl format (with body_names, joint_names, "
                    f"and root DOFs in joint_pos). Convert from TML/BeyondMimic first."
                )
                raise ValueError(
                    f"Unsupported motion format in '{motion_file}': missing keys {missing}. "
                    f"Please convert to ohm.rl format."
                )

            self.fps = data["fps"]

            body_names = data["body_names"].tolist()
            joint_names = data["joint_names"].tolist()

            joint_pos_raw = data["joint_pos"]
            joint_vel_raw = data["joint_vel"]
            body_pos_w_raw = data["body_pos_w"]
            body_quat_w_raw = data["body_quat_w"]
            body_lin_vel_w_raw = data["body_lin_vel_w"]
            body_ang_vel_w_raw = data["body_ang_vel_w"]

            # OHM format: joint_pos includes root DOFs [xyz, wxyz] as first 7 values
            # joint_vel includes root velocity [vel_xyz, vel_wxyz] as first 6 values
            num_joint_cols = joint_pos_raw.shape[1]
            num_vel_cols = joint_vel_raw.shape[1]
            num_bodies = body_pos_w_raw.shape[1]

            if num_joint_cols != len(joint_names) + 7:
                logger.warning(
                    f"Unexpected joint_pos columns: got {num_joint_cols}, expected {len(joint_names) + 7} "
                    f"(= {len(joint_names)} joints + 7 root DOFs). File: {motion_file}"
                )
            if num_vel_cols != len(joint_names) + 6:
                logger.warning(
                    f"Unexpected joint_vel columns: got {num_vel_cols}, expected {len(joint_names) + 6} "
                    f"(= {len(joint_names)} joints + 6 root DOFs). File: {motion_file}"
                )
            if num_bodies != len(body_names):
                logger.warning(
                    f"Body count mismatch: body_pos_w has {num_bodies} bodies but body_names has "
                    f"{len(body_names)}. File: {motion_file}"
                )

            # Strip root DOFs
            self._joint_pos = torch.tensor(joint_pos_raw[:, 7:], dtype=torch.float32, device=device)
            self._joint_vel = torch.tensor(joint_vel_raw[:, 6:], dtype=torch.float32, device=device)

            assert len(joint_names) == self._joint_pos.shape[1], (
                f"Joint names ({len(joint_names)}) != joint_pos columns ({self._joint_pos.shape[1]}) in {motion_file}"
            )
            assert len(body_names) == body_pos_w_raw.shape[1], (
                f"Body names ({len(body_names)}) != body_pos_w bodies ({body_pos_w_raw.shape[1]}) in {motion_file}"
            )

            self._body_pos_w = torch.tensor(body_pos_w_raw, dtype=torch.float32, device=device)

            # NOTE: wxyz after loading from npz
            body_quat_w_wxyz = torch.tensor(body_quat_w_raw, dtype=torch.float32, device=device)  # This is wxyz
            self._body_quat_w = body_quat_w_wxyz[:, :, [1, 2, 3, 0]]  # Change to xyzw

            self._body_lin_vel_w = torch.tensor(body_lin_vel_w_raw, dtype=torch.float32, device=device)
            self._body_ang_vel_w = torch.tensor(body_ang_vel_w_raw, dtype=torch.float32, device=device)

            # add object pos and quat
            self.has_object = "object_pos_w" in data
            if self.has_object:
                self._object_pos_w = torch.tensor(data["object_pos_w"], dtype=torch.float32, device=device)
                # NOTE: wxyz after loading from npz
                object_quat_w = torch.tensor(data["object_quat_w"], dtype=torch.float32, device=device)
                self._object_quat_w = object_quat_w[:, [1, 2, 3, 0]]  # Change to xyzw
                self._object_lin_vel_w = torch.tensor(data["object_lin_vel_w"], dtype=torch.float32, device=device)
            else:
                self._object_pos_w = torch.zeros(0, 3, device=device)
                self._object_quat_w = torch.zeros(0, 4, device=device)
                self._object_lin_vel_w = torch.zeros(0, 3, device=device)

        return body_names, joint_names

    def _load_contact_npz(self, contact_file: str, device: str, *, required: bool) -> None:
        with cached_open(contact_file, "rb") as f, np.load(f) as data:
            self.has_contact = "contact" in data
            if not self.has_contact:
                if required:
                    raise ValueError(f"Contact NPZ has no 'contact' array: {contact_file}")
                self._contact = torch.zeros(self.time_step_total, 0, 0, dtype=torch.bool, device=device)
                self.contact_part_names = []
                self.contact_target_names = []
                self.contact_point_names = []
                return

            contact = np.asarray(data["contact"], dtype=np.bool_)
            if contact.ndim != 3 or contact.shape[0] != self.time_step_total:
                raise ValueError(
                    f"contact must have shape [T, part, target] with T={self.time_step_total}, "
                    f"got {contact.shape} in {contact_file}"
                )
            self._contact = torch.tensor(contact, dtype=torch.bool, device=device)
            self.contact_part_names = data["contact_part_names"].tolist()
            self.contact_target_names = data["contact_target_names"].tolist()
            self.contact_point_names = (
                data["contact_keypoint_names"].tolist()
                if "contact_keypoint_names" in data
                else []
            )

    @property
    def joint_pos(self) -> torch.Tensor:
        return self._joint_pos[:, self._joint_indexes]

    @property
    def joint_vel(self) -> torch.Tensor:
        return self._joint_vel[:, self._joint_indexes]

    @property
    def body_pos_w(self) -> torch.Tensor:
        return self._body_pos_w[:, self._body_indexes]

    @property
    def body_quat_w(self) -> torch.Tensor:
        return self._body_quat_w[:, self._body_indexes]

    @property
    def body_lin_vel_w(self) -> torch.Tensor:
        return self._body_lin_vel_w[:, self._body_indexes]

    @property
    def body_ang_vel_w(self) -> torch.Tensor:
        return self._body_ang_vel_w[:, self._body_indexes]

    @property
    def object_pos_w(self) -> torch.Tensor:
        return self._object_pos_w[:]

    @property
    def object_quat_w(self) -> torch.Tensor:
        return self._object_quat_w[:]

    @property
    def object_lin_vel_w(self) -> torch.Tensor:
        return self._object_lin_vel_w[:]

    @property
    def contact(self) -> torch.Tensor:
        return self._contact[:]

    @property
    def num_motions(self) -> int:
        return 1

    @property
    def motion_start_idx(self) -> torch.Tensor:
        return torch.tensor([0], dtype=torch.long, device=self._joint_pos.device)

    @property
    def motion_end_idx(self) -> torch.Tensor:
        return torch.tensor([self.time_step_total], dtype=torch.long, device=self._joint_pos.device)

    def extend_with_segments(self, segments: dict[str, torch.Tensor], prepend: bool) -> MotionLoader:
        """Merge interpolated segments with motion data, mutating this MotionLoader."""
        concat_targets = [
            ("joint_pos", "_joint_pos"),
            ("joint_vel", "_joint_vel"),
            ("body_pos", "_body_pos_w"),
            ("body_quat", "_body_quat_w"),
            ("body_lin_vel", "_body_lin_vel_w"),
            ("body_ang_vel", "_body_ang_vel_w"),
        ]
        if self.has_object:
            concat_targets.extend(
                [
                    ("object_pos", "_object_pos_w"),
                    ("object_quat", "_object_quat_w"),
                    ("object_lin_vel", "_object_lin_vel_w"),
                ]
            )

        for seg_key, attr_name in concat_targets:
            existing = getattr(self, attr_name)
            tensors = (segments[seg_key], existing) if prepend else (existing, segments[seg_key])
            setattr(self, attr_name, torch.cat(tensors, dim=0))

        segment_frames = next(iter(segments.values())).shape[0]
        contact_padding = torch.zeros(
            segment_frames, *self._contact.shape[1:], dtype=torch.bool, device=self._contact.device
        )
        contact_tensors = (
            (contact_padding, self._contact) if prepend else (self._contact, contact_padding)
        )
        self._contact = torch.cat(contact_tensors, dim=0)

        self.time_step_total = self._joint_pos.shape[0]
        return self


class MultiMotionLoader:
    """Loads and concatenates multiple NPZ motion files at runtime.

    Tracks per-motion boundaries so environments can sample within individual clips.
    Files may come from a directory (legacy behavior) or from an explicit ordered
    list. Compatible with the same interface as MotionLoader.
    """

    def __init__(
        self,
        motion_dir: str,
        robot_body_names: list[str],
        robot_joint_names: list[str],
        device: str = "cpu",
        *,
        motion_files: list[str] | None = None,
        contact_files: list[str] | None = None,
    ):
        explicit_file_list = bool(motion_files)
        requested_motion_files: list[str]
        requested_contact_files: list[str | None]
        if explicit_file_list:
            requested_motion_files = [str(path).strip() for path in motion_files or []]
            if any(not path for path in requested_motion_files):
                raise ValueError("motion_files cannot contain empty paths")
            if contact_files:
                if len(contact_files) != len(requested_motion_files):
                    raise ValueError(
                        "contact_files must have the same length as motion_files: "
                        f"{len(contact_files)} != {len(requested_motion_files)}"
                    )
                requested_contact_files = [str(path).strip() for path in contact_files]
                if any(not path for path in requested_contact_files):
                    raise ValueError("contact_files cannot contain empty paths")
            else:
                requested_contact_files = [None] * len(requested_motion_files)
        else:
            if contact_files:
                raise ValueError("contact_files requires an explicit motion_files list")
            # Support comma-separated directories for combining multiple datasets.
            dirs = [d.strip() for d in motion_dir.split(",") if d.strip()]
            requested_motion_files = []
            for directory in dirs:
                expanded = os.path.expanduser(directory)
                files = sorted(str(path) for path in Path(expanded).glob("*.npz"))
                logger.info(f"MultiMotionLoader: found {len(files)} .npz files in {expanded}")
                requested_motion_files.extend(files)
            requested_contact_files = [None] * len(requested_motion_files)

        if not requested_motion_files:
            source = "motion_files" if explicit_file_list else motion_dir
            raise ValueError(f"No motion files found in {source}")
        logger.info(
            "MultiMotionLoader: loading {} motion files from {}",
            len(requested_motion_files),
            "explicit list" if explicit_file_list else "directories",
        )

        loaders = []
        loaded_motion_files = []
        skipped = 0
        for motion_file, contact_file in zip(requested_motion_files, requested_contact_files):
            try:
                loader = MotionLoader(
                    motion_file,
                    robot_body_names,
                    robot_joint_names,
                    contact_file=contact_file,
                    device=device,
                )
                loaders.append(loader)
                loaded_motion_files.append(motion_file)
            except (KeyError, AssertionError, ValueError) as e:  # noqa: PERF203
                if explicit_file_list:
                    raise ValueError(
                        f"Failed to load requested motion file '{motion_file}': {e}"
                    ) from e
                # Skip files with incompatible format (e.g., missing body_names, wrong body count)
                skipped += 1
                if skipped <= 3:
                    logger.warning(f"MultiMotionLoader: skipping {motion_file}: {e}")
        if skipped > 3:
            logger.warning(f"MultiMotionLoader: skipped {skipped} files total due to format issues")
        assert len(loaders) > 0, f"No compatible motion files found (skipped {skipped})"

        # Track per-motion boundaries
        lengths = [loader.time_step_total for loader in loaders]
        cumulative = torch.tensor(lengths, dtype=torch.long, device=device).cumsum(dim=0)
        self._motion_start_idx = torch.cat(
            [torch.tensor([0], dtype=torch.long, device=device), cumulative[:-1]]
        )
        self._motion_end_idx = cumulative
        self._num_motions = len(loaders)

        if explicit_file_list and any(
            not np.isclose(loader.fps, loaders[0].fps) for loader in loaders[1:]
        ):
            raise ValueError(
                "All explicitly listed motions must use the same FPS: "
                f"{[loader.fps for loader in loaders]}"
            )

        # Concatenate data after every loader has reindexed it to simulator order.
        # This keeps explicit lists correct even when NPZ name ordering differs.
        self._joint_pos = torch.cat([loader.joint_pos for loader in loaders], dim=0)
        self._joint_vel = torch.cat([loader.joint_vel for loader in loaders], dim=0)
        self._body_pos_w = torch.cat([loader.body_pos_w for loader in loaders], dim=0)
        self._body_quat_w = torch.cat([loader.body_quat_w for loader in loaders], dim=0)
        self._body_lin_vel_w = torch.cat([loader.body_lin_vel_w for loader in loaders], dim=0)
        self._body_ang_vel_w = torch.cat([loader.body_ang_vel_w for loader in loaders], dim=0)

        self._joint_indexes = torch.arange(len(robot_joint_names), dtype=torch.long, device=device)
        self._body_indexes = torch.arange(len(robot_body_names), dtype=torch.long, device=device)
        self.fps = loaders[0].fps
        self.time_step_total = self._joint_pos.shape[0]
        self.motion_files = tuple(loaded_motion_files)

        # Object support: only if ALL motions have objects
        if explicit_file_list and any(
            loader.has_object != loaders[0].has_object for loader in loaders[1:]
        ):
            raise ValueError(
                "All explicitly listed motions must agree on whether an object is present"
            )
        self.has_object = all(ld.has_object for ld in loaders)
        if self.has_object:
            self._object_pos_w = torch.cat([ld._object_pos_w for ld in loaders], dim=0)
            self._object_quat_w = torch.cat([ld._object_quat_w for ld in loaders], dim=0)
            self._object_lin_vel_w = torch.cat([ld._object_lin_vel_w for ld in loaders], dim=0)
        else:
            self._object_pos_w = torch.zeros(0, 3, device=device)
            self._object_quat_w = torch.zeros(0, 4, device=device)
            self._object_lin_vel_w = torch.zeros(0, 3, device=device)

        compatible_contacts = all(
            ld.has_contact
            and ld.contact_part_names == loaders[0].contact_part_names
            and ld.contact_target_names == loaders[0].contact_target_names
            and ld.contact_point_names == loaders[0].contact_point_names
            for ld in loaders
        )
        if explicit_file_list and contact_files and not compatible_contacts:
            raise ValueError(
                "Explicit contact files must use identical part/target/keypoint metadata"
            )
        self.has_contact = compatible_contacts
        if compatible_contacts:
            self._contact = torch.cat([ld._contact for ld in loaders], dim=0)
            self.contact_part_names = loaders[0].contact_part_names
            self.contact_target_names = loaders[0].contact_target_names
            self.contact_point_names = loaders[0].contact_point_names
        else:
            self._contact = torch.zeros(self.time_step_total, 0, 0, dtype=torch.bool, device=device)
            self.contact_part_names = []
            self.contact_target_names = []
            self.contact_point_names = []

        logger.info(
            f"MultiMotionLoader: {self._num_motions} motions, "
            f"{self.time_step_total} total frames"
        )

    @property
    def num_motions(self) -> int:
        return self._num_motions

    @property
    def motion_start_idx(self) -> torch.Tensor:
        return self._motion_start_idx

    @property
    def motion_end_idx(self) -> torch.Tensor:
        return self._motion_end_idx

    @property
    def joint_pos(self) -> torch.Tensor:
        return self._joint_pos[:, self._joint_indexes]

    @property
    def joint_vel(self) -> torch.Tensor:
        return self._joint_vel[:, self._joint_indexes]

    @property
    def body_pos_w(self) -> torch.Tensor:
        return self._body_pos_w[:, self._body_indexes]

    @property
    def body_quat_w(self) -> torch.Tensor:
        return self._body_quat_w[:, self._body_indexes]

    @property
    def body_lin_vel_w(self) -> torch.Tensor:
        return self._body_lin_vel_w[:, self._body_indexes]

    @property
    def body_ang_vel_w(self) -> torch.Tensor:
        return self._body_ang_vel_w[:, self._body_indexes]

    @property
    def object_pos_w(self) -> torch.Tensor:
        return self._object_pos_w[:]

    @property
    def object_quat_w(self) -> torch.Tensor:
        return self._object_quat_w[:]

    @property
    def object_lin_vel_w(self) -> torch.Tensor:
        return self._object_lin_vel_w[:]

    @property
    def contact(self) -> torch.Tensor:
        return self._contact[:]

    def extend_with_segments(self, segments: dict[str, torch.Tensor], prepend: bool) -> MultiMotionLoader:
        """Merge interpolated segments with motion data, mutating this MultiMotionLoader."""
        concat_targets = [
            ("joint_pos", "_joint_pos"),
            ("joint_vel", "_joint_vel"),
            ("body_pos", "_body_pos_w"),
            ("body_quat", "_body_quat_w"),
            ("body_lin_vel", "_body_lin_vel_w"),
            ("body_ang_vel", "_body_ang_vel_w"),
        ]
        if self.has_object:
            concat_targets.extend(
                [
                    ("object_pos", "_object_pos_w"),
                    ("object_quat", "_object_quat_w"),
                    ("object_lin_vel", "_object_lin_vel_w"),
                ]
            )

        added_frames = 0
        for seg_key, attr_name in concat_targets:
            existing = getattr(self, attr_name)
            tensors = (segments[seg_key], existing) if prepend else (existing, segments[seg_key])
            setattr(self, attr_name, torch.cat(tensors, dim=0))
            if added_frames == 0:
                added_frames = segments[seg_key].shape[0]

        contact_padding = torch.zeros(
            added_frames, *self._contact.shape[1:], dtype=torch.bool, device=self._contact.device
        )
        contact_tensors = (
            (contact_padding, self._contact) if prepend else (self._contact, contact_padding)
        )
        self._contact = torch.cat(contact_tensors, dim=0)

        # Update boundaries — shift all motion boundaries if prepending
        if prepend:
            self._motion_start_idx = self._motion_start_idx + added_frames
            self._motion_end_idx = self._motion_end_idx + added_frames
            dev = self._motion_start_idx.device
            self._motion_start_idx = torch.cat(
                [torch.tensor([0], dtype=torch.long, device=dev), self._motion_start_idx]
            )
            self._motion_end_idx = torch.cat(
                [torch.tensor([added_frames], dtype=torch.long, device=dev), self._motion_end_idx]
            )
        else:
            old_total = self.time_step_total
            dev = self._motion_start_idx.device
            self._motion_start_idx = torch.cat(
                [self._motion_start_idx, torch.tensor([old_total], dtype=torch.long, device=dev)]
            )
            self._motion_end_idx = torch.cat(
                [self._motion_end_idx, torch.tensor([old_total + added_frames], dtype=torch.long, device=dev)]
            )

        self.time_step_total = self._joint_pos.shape[0]
        self._num_motions = len(self._motion_start_idx)
        return self


class AdaptiveTimestepsSampler:
    """Prioritizes training on motion segments where the robot fails most often."""

    def __init__(
        self,
        motion_time_step_total: int,
        device: str,
        env_fps: int,
        adaptive_kernel_size: int = 1,
        adaptive_lambda: float = 0.8,
        adaptive_uniform_ratio: float = 0.1,
        adaptive_alpha: float = 0.001,
    ):
        self.device = device
        # length of the motion in rl environment time steps
        self.motion_time_step_total = motion_time_step_total
        # fps of the rl environment
        self.env_fps = env_fps

        self.adaptive_kernel_size = adaptive_kernel_size
        self.adaptive_lambda = adaptive_lambda
        self.adaptive_uniform_ratio = adaptive_uniform_ratio
        self.adaptive_alpha = adaptive_alpha

        # Match BeyondMimic binning: ~1 second bins at env FPS, with +1 tail bin.
        self.num_bins = int(self.motion_time_step_total // max(self.env_fps, 1)) + 1

        # Match BeyondMimic non-causal kernel.
        self.kernel = torch.tensor(
            [self.adaptive_lambda**i for i in range(self.adaptive_kernel_size)],
            device=self.device,
        )
        self.kernel = self.kernel / self.kernel.sum()

        # key data: failure counts
        self.init_buffers()
        # metrics
        self.metrics: dict[str, torch.Tensor] = {}

    def init_buffers(self):
        self.current_bin_failed_count = torch.zeros(self.num_bins, dtype=torch.float, device=self.device)
        self.bin_failed_count = torch.zeros(self.num_bins, dtype=torch.float, device=self.device)

    def update_current_bin_failed_count(self, failed_at_time_step: torch.Tensor):
        """Update the current bin failed count with terminated time steps."""
        failed_bin = torch.clamp(
            (failed_at_time_step * self.num_bins) // max(self.motion_time_step_total, 1),
            0,
            self.num_bins - 1,
        ).long()
        assert failed_bin.min() >= 0 and failed_bin.max() < self.num_bins, "Failed bin is out of range"
        self.current_bin_failed_count[:] = torch.bincount(failed_bin, minlength=self.num_bins)

    def update_bin_failed_count(self):
        """At every rl environment step, update the failed count with the current bin failed count."""
        self.bin_failed_count = (self.adaptive_alpha * self.current_bin_failed_count) + (
            1 - self.adaptive_alpha
        ) * self.bin_failed_count
        self.current_bin_failed_count.zero_()

    @property
    def sampling_probabilities(self) -> torch.Tensor:
        sampling_probabilities = self.bin_failed_count + self.adaptive_uniform_ratio / float(self.num_bins)
        sampling_probabilities = torch.nn.functional.pad(
            sampling_probabilities.unsqueeze(0).unsqueeze(0),
            (0, self.adaptive_kernel_size - 1),  # Non-causal kernel
            mode="replicate",
        )
        sampling_probabilities = torch.nn.functional.conv1d(sampling_probabilities, self.kernel.view(1, 1, -1)).view(-1)
        return sampling_probabilities / sampling_probabilities.sum()

    def sample(self, num_samples: int) -> torch.Tensor:
        sampled_bins = torch.multinomial(self.sampling_probabilities, num_samples, replacement=True)
        # inside of each bin, randomly sample a time step, ignoring the borders
        return (sampled_bins + torch.rand(num_samples, device=self.device)) / self.num_bins

    def get_stats(self):
        # Metrics
        prob = self.sampling_probabilities
        H = -(prob * (prob + 1e-12).log()).sum()
        H_norm = H / np.log(self.num_bins)
        pmax, imax = prob.max(dim=0)
        self.metrics["sampling_entropy"] = H_norm
        self.metrics["sampling_top1_prob"] = pmax
        self.metrics["sampling_top1_bin"] = imax.float() / self.num_bins


#########################################################################################################
## Helper functions
#########################################################################################################
FAKE_BODY_NAME_ALIASES: dict[str, str] = {
    # Fake foot contact bodies are authored in the URDF purely for height computation.
    # They do not exist in the motion-capture dataset, so we alias them back to the
    # closest real body when indexing into motion data. These are not actually used in training.
    "left_foot_contact_point": "left_ankle_roll_link",
    "right_foot_contact_point": "right_ankle_roll_link",
}


def get_filtered_body_names(body_list: List[str], pattern: str) -> List[str]:
    return [body_name for body_name in body_list if re.match(pattern, body_name)]


class MotionCommand(CommandTermBase):
    def __init__(self, cfg: Any, env: WholeBodyTrackingManager):
        super().__init__(cfg, env)

        self._env = env
        # self.motion_cfg: MotionConfig = cfg.params["motion_config"]
        # TODO(jchen):temporary fix for motion_config being a dict after tyro.cli
        if isinstance(cfg.params["motion_config"], MotionConfig):
            self.motion_cfg = cfg.params["motion_config"]
        else:
            self.motion_cfg = MotionConfig(**cfg.params["motion_config"])
        self.init_pose_cfg: NoiseToInitialPoseConfig = self.motion_cfg.noise_to_initial_pose

    def setup(self) -> None:
        self.num_envs = self._env.num_envs
        self.device = self._env.device

        robot_body_names = self._env.simulator._body_list  # type: ignore[attr-defined]
        robot_body_names_alias = [FAKE_BODY_NAME_ALIASES.get(bn, bn) for bn in robot_body_names]

        robot_joint_names = self._env.simulator.dof_names  # type: ignore[attr-defined]

        # 1. load motion data
        if not (
            self.motion_cfg.motion_file
            or self.motion_cfg.motion_dir
            or self.motion_cfg.motion_files
        ):
            raise ValueError(
                "One of motion_file, motion_dir, or motion_files must be set in MotionConfig"
            )
        self.motion: MotionLoader | MultiMotionLoader
        if self.motion_cfg.motion_files:
            if self.motion_cfg.contact_file and not self.motion_cfg.contact_files:
                raise ValueError(
                    "contact_file is ambiguous with motion_files; provide an aligned contact_files list"
                )
            self.motion = MultiMotionLoader(
                "",
                robot_body_names_alias,
                robot_joint_names,
                device=self.device,
                motion_files=self.motion_cfg.motion_files,
                contact_files=self.motion_cfg.contact_files or None,
            )
        elif self.motion_cfg.motion_dir:
            if self.motion_cfg.contact_file:
                raise ValueError("contact_file is only supported with a single motion_file")
            if self.motion_cfg.contact_files:
                raise ValueError("contact_files is only supported with motion_files")
            self.motion = MultiMotionLoader(
                self.motion_cfg.motion_dir,
                robot_body_names_alias,
                robot_joint_names,
                device=self.device,
            )
        else:
            if self.motion_cfg.contact_files:
                raise ValueError("contact_files is only supported with motion_files")
            self.motion = MotionLoader(
                self.motion_cfg.motion_file,
                robot_body_names_alias,
                robot_joint_names,
                contact_file=self.motion_cfg.contact_file or None,
                device=self.device,
            )

        # Store body and joint indexes for interpolation
        self._body_indexes_in_motion = self.motion._body_indexes
        self._joint_indexes_in_motion = self.motion._joint_indexes

        # Maybe prepend interpolated transition from default pose
        self._maybe_add_default_pose_transition(prepend=True)

        # Maybe append interpolated transition back to default pose
        self._maybe_add_default_pose_transition(prepend=False)

        # 2. get the indexes of the root link and the tracked links
        self.ref_body_index = robot_body_names.index(self.motion_cfg.body_name_ref[0])  # int
        self.tracked_body_indexes = self._get_index_of_a_in_b(
            self.motion_cfg.body_names_to_track, robot_body_names, self.device
        )
        self._trajectory_wrist_names = ("left_wrist_yaw_link", "right_wrist_yaw_link")
        self._trajectory_ankle_names = ("left_ankle_roll_link", "right_ankle_roll_link")
        trajectory_features_enabled = (
            self.motion_cfg.randomize_trajectory or self.motion_cfg.validate_trajectory
        )
        required_augmentation_bodies = (*self._trajectory_wrist_names, *self._trajectory_ankle_names)
        missing_augmentation_bodies = [
            name for name in required_augmentation_bodies if name not in self.motion_cfg.body_names_to_track
        ]
        if missing_augmentation_bodies and trajectory_features_enabled:
            raise ValueError(
                "Trajectory augmentation bodies must be tracked: "
                f"{missing_augmentation_bodies}"
            )
        if missing_augmentation_bodies:
            self._trajectory_wrist_tracked_indices = torch.empty(
                0, dtype=torch.long, device=self.device
            )
            self._trajectory_ankle_tracked_indices = torch.empty(
                0, dtype=torch.long, device=self.device
            )
        else:
            self._trajectory_wrist_tracked_indices = torch.tensor(
                [self.motion_cfg.body_names_to_track.index(name) for name in self._trajectory_wrist_names],
                dtype=torch.long,
                device=self.device,
            )
            self._trajectory_ankle_tracked_indices = torch.tensor(
                [self.motion_cfg.body_names_to_track.index(name) for name in self._trajectory_ankle_names],
                dtype=torch.long,
                device=self.device,
            )
        root_tracked_indices = torch.where(self.tracked_body_indexes == 0)[0]
        if root_tracked_indices.numel() != 1 and trajectory_features_enabled:
            raise ValueError(
                "Trajectory root augmentation requires the articulation root body to appear "
                "exactly once in body_names_to_track"
            )
        self._trajectory_root_tracked_index = (
            int(root_tracked_indices.item()) if root_tracked_indices.numel() == 1 else 0
        )
        ref_body_name = self.motion_cfg.body_name_ref[0]
        if ref_body_name not in self.motion_cfg.body_names_to_track and trajectory_features_enabled:
            raise ValueError(
                "Trajectory augmentation requires body_name_ref to be present in "
                f"body_names_to_track: {ref_body_name}"
            )
        self._trajectory_ref_tracked_index = (
            self.motion_cfg.body_names_to_track.index(ref_body_name)
            if ref_body_name in self.motion_cfg.body_names_to_track
            else 0
        )
        if trajectory_features_enabled:
            (
                self._trajectory_global_rotation_centers,
                self._trajectory_interaction_rotation_centers,
                self._trajectory_root_rotation_centers,
                self._trajectory_ankle_rotation_centers,
            ) = self._compute_trajectory_rotation_centers()
        else:
            zero_centers = torch.zeros(
                self.motion.num_motions,
                3,
                dtype=self.motion.body_pos_w.dtype,
                device=self.device,
            )
            self._trajectory_global_rotation_centers = zero_centers
            self._trajectory_interaction_rotation_centers = zero_centers.clone()
            self._trajectory_root_rotation_centers = zero_centers.clone()
            self._trajectory_ankle_rotation_centers = zero_centers.clone()

        # 3. get the name of the object, or indices of the object
        if self.motion.has_object:
            # cache the object_index_in_simulator
            self.object_name = "object"  # hardcoded object name
            self.object_indices_in_simulator = self._env.simulator.get_actor_indices(self.object_name, env_ids=None)

            assert self._env.simulator.get_simulator_type() == SimulatorType.ISAACSIM, (
                "Object is only supported in IsaacSim"
            )

        # 4. get the adaptive timesteps sampler
        if self.motion_cfg.use_adaptive_timesteps_sampler:
            self.adaptive_timesteps_sampler = AdaptiveTimestepsSampler(
                self.motion.time_step_total, self.device, int(1 / (self._env.dt))
            )

        # 5. metrics
        self.metrics: dict[str, torch.Tensor] = {}

        self.init_buffers()

        if self.motion_cfg.use_vis_traj:
            self._visualize_trajectories()

    def reset(self, env_ids: torch.Tensor | None) -> None:
        """called per reset_idx, reset timesteps and robot/object poses."""
        env_ids = self._ensure_index_tensor(env_ids)
        if env_ids.numel() == 0:
            return
        validating = getattr(self, "_trajectory_validation_in_progress", False)

        # 0. Sample the time steps. Evaluation resets are deterministic and
        # must not consume the training trajectory sampler.
        evaluating = bool(getattr(self._env, "is_evaluating", False))
        if validating or evaluating:
            phase = torch.zeros(env_ids.numel(), device=self.device)
        elif self.motion_cfg.use_adaptive_timesteps_sampler:
            # Match BeyondMimic behavior: update failed bins from environments
            # that terminated before this reset, then sample new phases.
            episode_failed = self._env.termination_manager.terminated[env_ids]
            if torch.any(episode_failed):
                failed_at_time_step = self.time_steps[env_ids][episode_failed]
                self.adaptive_timesteps_sampler.update_current_bin_failed_count(failed_at_time_step)
            phase = self.adaptive_timesteps_sampler.sample(env_ids.numel())
        else:
            phase = torch.rand(env_ids.numel(), device=self.device)

        if evaluating or validating:
            phase = torch.zeros_like(phase)

        # Assign each environment to a source motion. The default implementation
        # samples on reset; the multi-sequence manager overrides this with a
        # balanced fixed assignment.
        self._assign_motion_ids(env_ids, validating=validating)
        start_idx = self.motion.motion_start_idx[self.motion_ids[env_ids]]
        source_end_idx = self.motion.motion_end_idx[self.motion_ids[env_ids]]
        if not getattr(self, "_trajectory_validation_completed", False):
            self.trajectory_end_steps[env_ids] = source_end_idx
        end_idx = torch.where(
            self.trajectory_end_steps[env_ids] > start_idx + 1,
            self.trajectory_end_steps[env_ids],
            source_end_idx,
        )
        motion_len = end_idx - start_idx

        self.time_steps[env_ids] = start_idx + (phase * (motion_len - 1).float()).long()

        # Handle start_at_timestep_zero_prob (reset to start of assigned motion)
        prob = self.motion_cfg.start_at_timestep_zero_prob
        if prob >= 1.0:
            self.time_steps[env_ids] = start_idx
        elif prob > 0.0:
            subset = self.time_steps[env_ids]
            rand_vals = torch.rand_like(subset, dtype=torch.float32)
            subset = torch.where(rand_vals < prob, start_idx, subset)
            self.time_steps[env_ids] = subset

        # If the motion is at the last timestep, set it to the second last timestep;
        # Otherwise, update_tasks_callback will advance the timestep to the next timestep -> out of bounds error.
        already_last_timestep_mask = self.time_steps[env_ids] >= end_idx - 1
        self.time_steps[env_ids] = torch.where(already_last_timestep_mask, end_idx - 2, self.time_steps[env_ids])

        # Evaluation controls trajectory augmentation independently from the
        # rest of eval mode.  A normal eval uses the exact source reference,
        # while an explicitly randomized eval samples the same per-environment
        # hierarchy as collection and may validate it below.  Do not conflate
        # ``is_evaluating`` (deterministic phase/runtime randomizers) with the
        # motion config's explicit trajectory-randomization request.
        if evaluating and not self.motion_cfg.randomize_trajectory:
            self._set_identity_trajectory_randomization(env_ids)
        else:
            self._sample_trajectory_randomization(env_ids)

        # 1. Get the root/body poses from the motion data
        root_pos = self.root_pos_w[env_ids].clone()
        root_rot = self.root_quat_w[env_ids].clone()
        root_lin_vel = self.root_lin_vel_w[env_ids].clone()
        root_ang_vel = self.root_ang_vel_w[env_ids].clone()

        dof_pos = self.joint_pos[env_ids].clone()
        dof_vel = self.joint_vel[env_ids].clone()

        # 2. Adding noise
        # 2.1 prepare the noise scale
        # Initial-state noise is intentionally retained during student eval;
        # it is independent from both trajectory augmentation and simulator
        # runtime randomizers, and can be disabled explicitly by setting the
        # configured overall noise scale to zero.
        initial_noise_scale = 0.0 if validating else self.init_pose_cfg.overall_noise_scale
        dof_pos_noise = self.init_pose_cfg.dof_pos * initial_noise_scale  # float
        root_pos_noise = (
            torch.tensor(
                self.init_pose_cfg.root_pos,
                device=self.device,
            )
            * initial_noise_scale
        )  # (3,)
        root_rot_noise_rpy = (
            torch.tensor(
                self.init_pose_cfg.root_rot,
                device=self.device,
            )
            * initial_noise_scale
        )  # (3,)
        root_vel_noise = (
            torch.tensor(
                self.init_pose_cfg.root_lin_vel,
                device=self.device,
            )
            * initial_noise_scale
        )  # (3,)
        root_ang_vel_noise_rpy = (
            torch.tensor(
                self.init_pose_cfg.root_ang_vel,
                device=self.device,
            )
            * initial_noise_scale
        )  # (3,)

        # 2.2 Adding noise to dof_pos, root_pos, root_vel, root_ang_vel, root_rot
        # 1.2.1 dof_pos
        target_dof_pos = (
            dof_pos + (torch.rand(dof_pos.shape, device=self.device) - 0.5) * 2 * dof_pos_noise
        )  # (num_envs, num_dofs)
        soft_joint_pos_limits = self._env.simulator.dof_pos_limits  # type: ignore[attr-defined]  # (num_dofs, 2)
        target_dof_pos = torch.clip(target_dof_pos, soft_joint_pos_limits[:, 0], soft_joint_pos_limits[:, 1])

        # 1.2.2 dof_vel no noise
        target_dof_vel = dof_vel

        # 1.2.3 root_pos
        target_root_pos = root_pos + (
            torch.rand(root_pos.shape, device=self.device) - 0.5
        ) * 2 * root_pos_noise.unsqueeze(0)  # (num_envs, 3)

        # 1.2.4 root_rot
        rand_sample_rpy = (torch.rand((len(env_ids), 3), device=self.device) - 0.5) * 2 * root_rot_noise_rpy
        orientations_delta = quat_from_euler_xyz(
            rand_sample_rpy[:, 0], rand_sample_rpy[:, 1], rand_sample_rpy[:, 2]
        )  # (num_envs, 4), xyzw
        target_root_rot = quat_compose_xyzw(orientations_delta, root_rot)  # (num_envs, 4), xyzw

        # 1.2.5 root_lin_vel
        target_root_lin_vel = root_lin_vel + (
            torch.rand(root_lin_vel.shape, device=self.device) - 0.5
        ) * 2 * root_vel_noise.unsqueeze(0)  # (num_envs, 3)

        # 1.2.6 root_ang_vel
        target_root_ang_vel = root_ang_vel + (
            torch.rand(root_ang_vel.shape, device=self.device) - 0.5
        ) * 2 * root_ang_vel_noise_rpy.unsqueeze(0)  # (num_envs, 3)

        if self.init_pose_cfg.randomize_robot_initial_pose and not validating:
            # Keep joints and velocities exactly on the reference. Only root XYZ
            # and yaw receive clipped Gaussian augmentation.
            target_dof_pos = dof_pos
            target_root_lin_vel = root_lin_vel
            target_root_ang_vel = root_ang_vel

            position_std = torch.tensor(
                self.init_pose_cfg.robot_position_noise,
                dtype=root_pos.dtype,
                device=self.device,
            )
            position_limit = torch.tensor(
                self.init_pose_cfg.robot_position_noise_limit,
                dtype=root_pos.dtype,
                device=self.device,
            )
            position_delta = torch.randn_like(root_pos) * position_std
            for axis in range(3):
                if position_limit[axis] >= 0:
                    position_delta[:, axis].clamp_(
                        -position_limit[axis], position_limit[axis]
                    )
            target_root_pos = root_pos + position_delta

            yaw_delta = torch.randn(len(env_ids), device=self.device) * float(
                self.init_pose_cfg.robot_rotation_noise
            )
            yaw_limit = float(self.init_pose_cfg.robot_rotation_noise_limit)
            if yaw_limit >= 0:
                yaw_delta.clamp_(-yaw_limit, yaw_limit)
            zero = torch.zeros_like(yaw_delta)
            orientations_delta = quat_from_euler_xyz(zero, zero, yaw_delta)
            target_root_rot = quat_compose_xyzw(orientations_delta, root_rot)
            if not getattr(self, "_logged_robot_initial_pose_randomization", False):
                logger.info(
                    "Robot initial-pose augmentation: position_delta_min={} "
                    "position_delta_max={} yaw_min={:.4f} yaw_max={:.4f}",
                    position_delta.amin(dim=0).tolist(),
                    position_delta.amax(dim=0).tolist(),
                    float(yaw_delta.min()),
                    float(yaw_delta.max()),
                )
                self._logged_robot_initial_pose_randomization = True

        # 3. Set the robot states in simulator
        self._env.simulator.dof_pos[env_ids] = target_dof_pos
        self._env.simulator.dof_vel[env_ids] = target_dof_vel

        self._env.simulator.robot_root_states[env_ids, :3] = target_root_pos
        self._env.simulator.robot_root_states[env_ids, 3:7] = target_root_rot
        self._env.simulator.robot_root_states[env_ids, 7:10] = target_root_lin_vel
        self._env.simulator.robot_root_states[env_ids, 10:13] = target_root_ang_vel

        # 4. Set the object states in simulator
        if self.motion.has_object:
            obj_pos = self.object_pos_w[env_ids]
            obj_ori = self.object_quat_w[env_ids]
            obj_lin_vel = self.object_lin_vel_w[env_ids]

            # 4.2 add noise to the object states
            obj_pos_noise = torch.tensor(
                [self.init_pose_cfg.object_pos],
                device=self.device,
            )
            obj_pos_noise = obj_pos_noise * initial_noise_scale  # (3,)
            target_obj_pos = obj_pos + (torch.rand(obj_pos.shape, device=self.device) - 0.5) * 2 * obj_pos_noise

            obj_rot_noise_rpy = torch.tensor(
                self.init_pose_cfg.object_rot,
                device=self.device,
            )
            obj_rot_noise_rpy = obj_rot_noise_rpy * initial_noise_scale  # (3,)
            if torch.any(obj_rot_noise_rpy != 0):
                rand_obj_rpy = (torch.rand((len(env_ids), 3), device=self.device) - 0.5) * 2 * obj_rot_noise_rpy
                obj_orientations_delta = quat_from_euler_xyz(
                    rand_obj_rpy[:, 0], rand_obj_rpy[:, 1], rand_obj_rpy[:, 2]
                )  # (num_envs, 4), xyzw
                target_obj_ori = quat_compose_xyzw(obj_orientations_delta, obj_ori)  # (num_envs, 4), xyzw
            else:
                # Preserve the pre-object-rotation-noise RNG sequence for old checkpoints.
                target_obj_ori = obj_ori

            object_states = torch.cat(
                [target_obj_pos, target_obj_ori, obj_lin_vel, torch.zeros_like(obj_lin_vel)], dim=-1
            )  # (num_envs, 13)
            # 4.3 set the object states in simulator
            self._env.simulator.set_actor_states([self.object_name], env_ids, object_states)

    def _assign_motion_ids(self, env_ids: torch.Tensor, *, validating: bool) -> None:
        """Assign source motions during reset.

        This preserves the historical single-manager behavior. Specialized
        managers may override it without duplicating the full reset routine.
        """
        if not validating and not getattr(self, "_trajectory_validation_completed", False):
            self.motion_ids[env_ids] = torch.randint(
                0,
                self.motion.num_motions,
                (env_ids.numel(),),
                device=self.device,
            )

    def step(self) -> None:
        """called in _update_tasks_callback of the environment. (after compute_reward, before compute_observations)"""
        # 0. update time steps, all motion joint/body poses are updated automatically with the time steps.
        advance_mask = torch.ones_like(self.time_steps, dtype=torch.bool)

        # Handle freeze_at_timestep_zero_prob: for envs at their motion's start, randomly decide whether to advance
        freeze_prob = (
            0.0
            if getattr(self._env, "is_evaluating", False)
            else self.motion_cfg.freeze_at_timestep_zero_prob
        )
        if freeze_prob > 0.0:
            zero_mask = self.time_steps == self.motion.motion_start_idx[self.motion_ids]
            if zero_mask.any():
                rand_vals = torch.rand(self.num_envs, device=self.device)
                freeze_mask = (rand_vals < freeze_prob) & zero_mask
                advance_mask = advance_mask & ~freeze_mask

        self.time_steps += advance_mask.long()

        # BeyondMimic-style behavior: when the clip ends, resample motion and
        # reset robot/object state without terminating the whole episode.
        source_end = self.motion.motion_end_idx[self.motion_ids]
        per_motion_end = torch.where(
            self.trajectory_end_steps > self.motion.motion_start_idx[self.motion_ids] + 1,
            self.trajectory_end_steps,
            source_end,
        )
        ended_env_ids = torch.where(self.time_steps >= per_motion_end)[0]
        if self._env.full_fill:
            # Do not start another motion while the collector drains this round.
            self.time_steps.copy_(torch.minimum(self.time_steps, per_motion_end - 1))
            ended_env_ids = ended_env_ids[:0]
        if ended_env_ids.numel() > 0:
            self.reset(ended_env_ids)
            # Flush the mutated root/dof state into the simulator so that
            # rigid-body positions are up-to-date for downstream consumers
            # (termination checks, observations, rewards).
            sim = self._env.simulator
            sim.set_actor_root_state_tensor_robots(ended_env_ids, sim.robot_root_states)
            sim.set_dof_state_tensor_robots(ended_env_ids, sim.dof_state)  # type: ignore[attr-defined]
            sim.refresh_sim_tensors()

        # 1. update body_pos_relative_w and body_quat_relative_w
        # definition of body_pos/quat_relative_w:
        # If I take this motion data and adapt it to where my robot currently is
        # (accounting for position(x, y) offset and yaw difference of a reference body),
        # what should each body part's target pose be?

        # Grouped augmentation deliberately deforms only root, wrists, and ankles.
        # Those targets are already expressed in world coordinates and must not
        # receive the legacy reference-body re-anchoring a second time.
        if self.motion_cfg.randomize_trajectory:
            self.body_pos_relative_w = self.body_pos_w
            self.body_quat_relative_w = self.body_quat_w
            if self.motion_cfg.use_adaptive_timesteps_sampler:
                self.adaptive_timesteps_sampler.update_bin_failed_count()
            return

        ## 1.0 get the reference body poses

        # Issue (This is a isaacgym only issue.):
        # ------------------------------------------------------------
        # In isaacgym, immediately after reset (self._env.episode_length_buf == 0), calling
        # simulator.set_actor_root_state_tensor and simulator.set_dof_state_tensor will reset
        # the robot_root_pos_w and robot_root_quat_w successfully.
        # However, the robot_body_pos_w and robot_body_quat_w are not updated successfully,
        # (since kinematic forward has not been applied yet).
        # Therefore, using robot_ref_pos_w and robot_ref_quat_w as reference body poses is not resetted correctly.

        # Solution:
        # ------------------------------------------------------------
        # if episode_length_buf == 0, use robot_root_pos_w and robot_root_quat_w as reference body.
        # else, use configured reference body as reference body.
        use_root = (self._env.episode_length_buf == 0).unsqueeze(1).float()

        ref_pos_w = self.root_pos_w * use_root + self.ref_pos_w * (1 - use_root)
        ref_quat_w = self.root_quat_w * use_root + self.ref_quat_w * (1 - use_root)
        robot_ref_pos_w = self.robot_root_pos_w * use_root + self.robot_ref_pos_w * (1 - use_root)
        robot_ref_quat_w = self.robot_root_quat_w * use_root + self.robot_ref_quat_w * (1 - use_root)

        ## 1.1 repeat to match the number of body parts
        ref_pos_w_repeat = ref_pos_w[:, None, :].repeat(1, len(self.motion_cfg.body_names_to_track), 1)  # type: ignore[arg-type]
        ref_quat_w_repeat = ref_quat_w[:, None, :].repeat(1, len(self.motion_cfg.body_names_to_track), 1)  # type: ignore[arg-type]
        robot_ref_pos_w_repeat = robot_ref_pos_w[:, None, :].repeat(1, len(self.motion_cfg.body_names_to_track), 1)  # type: ignore[arg-type]
        robot_ref_quat_w_repeat = robot_ref_quat_w[:, None, :].repeat(1, len(self.motion_cfg.body_names_to_track), 1)  # type: ignore[arg-type]

        ## 1.2 compute the relative body poses
        delta_quat_w = yaw_quat(
            quat_compose_xyzw(robot_ref_quat_w_repeat, quat_inverse_xyzw(ref_quat_w_repeat)), w_last=True
        )
        ### 1.2.1 body_quat_relative_w
        self.body_quat_relative_w = quat_compose_xyzw(delta_quat_w, self.body_quat_w)
        ### 1.2.2 body_pos_relative_w
        delta_pos_w_height = ref_pos_w_repeat - robot_ref_pos_w_repeat
        delta_pos_w_height[..., :2] = 0.0  # adjusting for height differences
        self.body_pos_relative_w = (
            robot_ref_pos_w_repeat
            + delta_pos_w_height
            + quat_apply_xyzw(delta_quat_w, self.body_pos_w - ref_pos_w_repeat)
        )

        ### 1.3 update the adaptive timesteps sampler
        if self.motion_cfg.use_adaptive_timesteps_sampler:
            self.adaptive_timesteps_sampler.update_bin_failed_count()

    @property
    def command(self) -> torch.Tensor:
        """Joint-level policy condition for the final validated reference.

        Trajectory augmentation changes the wrist/ankle targets relative to the
        root.  The corresponding IK joint solution must therefore be used here,
        rather than the unaugmented motion-file joints.
        """
        return torch.cat([self.joint_pos, self.joint_vel], dim=1)

    #########################################################################################
    ## Robot from motion data
    #########################################################################################
    @property
    def _has_validated_trajectory_reference(self) -> bool:
        return bool(
            getattr(self, "_trajectory_validation_completed", False)
            and getattr(self, "trajectory_reference_filled", None) is not None
        )

    def _trajectory_frame_offsets(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Return current per-environment local frame offsets and clip lengths."""
        motion_start = self.motion.motion_start_idx[self.motion_ids]
        motion_end = self.motion.motion_end_idx[self.motion_ids]
        lengths = motion_end - motion_start
        offsets = self.time_steps - motion_start
        offsets = torch.maximum(offsets, torch.zeros_like(offsets))
        offsets = torch.minimum(offsets, lengths - 1)
        return offsets, lengths

    def _gather_validated_reference(
        self,
        values: torch.Tensor,
        offsets: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if offsets is None:
            offsets, _ = self._trajectory_frame_offsets()
        env_ids = torch.arange(self.num_envs, device=self.device)
        return values[env_ids, offsets]

    def _validated_linear_velocity(self, values: torch.Tensor) -> torch.Tensor:
        """Finite-difference a cached validated trajectory at the current frame."""
        offsets, lengths = self._trajectory_frame_offsets()
        prev_offsets = torch.clamp(offsets - 1, min=0)
        next_offsets = torch.minimum(offsets + 1, lengths - 1)
        prev_values = self._gather_validated_reference(values, prev_offsets)
        next_values = self._gather_validated_reference(values, next_offsets)
        span = (next_offsets - prev_offsets).clamp_min(1).to(values.dtype)
        span_shape = (self.num_envs,) + (1,) * (values.ndim - 2)
        return (next_values - prev_values) * float(self.motion.fps) / span.view(span_shape)

    def _validated_angular_velocity(self, quaternions: torch.Tensor) -> torch.Tensor:
        """Finite-difference cached world-frame quaternions."""
        offsets, lengths = self._trajectory_frame_offsets()
        prev_offsets = torch.clamp(offsets - 1, min=0)
        next_offsets = torch.minimum(offsets + 1, lengths - 1)
        prev_quat = self._gather_validated_reference(quaternions, prev_offsets)
        next_quat = self._gather_validated_reference(quaternions, next_offsets)
        delta_quat = quat_compose_xyzw(next_quat, quat_inverse_xyzw(prev_quat))
        axis_angle = quat_axis_angle_xyzw(delta_quat)
        span = (next_offsets - prev_offsets).clamp_min(1).to(quaternions.dtype)
        span_shape = (self.num_envs,) + (1,) * (quaternions.ndim - 2)
        return axis_angle * float(self.motion.fps) / span.view(span_shape)

    @property
    def joint_pos(self) -> torch.Tensor:
        if self._has_validated_trajectory_reference:
            return self._gather_validated_reference(self.trajectory_joint_pos)
        return self.motion.joint_pos[self.time_steps]

    @property
    def joint_vel(self) -> torch.Tensor:
        if self._has_validated_trajectory_reference:
            velocity = self._validated_linear_velocity(self.trajectory_joint_pos)
            original = self.trajectory_original_reference_mask
            if torch.any(original):
                velocity[original] = self.motion.joint_vel[self.time_steps[original]]
            return velocity
        return self.motion.joint_vel[self.time_steps]

    @property
    def body_pos_w(self) -> torch.Tensor:
        if self._has_validated_trajectory_reference:
            return self._gather_validated_reference(
                self.trajectory_body_pos
            ) + self._env.simulator.scene.env_origins[:, None, :]
        return self._transform_body_positions(
            self.motion.body_pos_w[self.time_steps][:, self.tracked_body_indexes]
        ) + self._env.simulator.scene.env_origins[:, None, :]

    @property
    def body_quat_w(self) -> torch.Tensor:
        if self._has_validated_trajectory_reference:
            return self._gather_validated_reference(self.trajectory_body_quat)
        return self._transform_body_quaternions(
            self.motion.body_quat_w[self.time_steps][:, self.tracked_body_indexes]
        )

    @property
    def body_lin_vel_w(self) -> torch.Tensor:
        if self._has_validated_trajectory_reference:
            velocity = self._validated_linear_velocity(self.trajectory_body_pos)
            original = self.trajectory_original_reference_mask
            if torch.any(original):
                velocity[original] = self.motion.body_lin_vel_w[
                    self.time_steps[original]
                ][:, self.tracked_body_indexes]
            return velocity
        return self._transform_body_vectors(
            self.motion.body_lin_vel_w[self.time_steps][:, self.tracked_body_indexes]
        )

    @property
    def body_ang_vel_w(self) -> torch.Tensor:
        if self._has_validated_trajectory_reference:
            velocity = self._validated_angular_velocity(self.trajectory_body_quat)
            original = self.trajectory_original_reference_mask
            if torch.any(original):
                velocity[original] = self.motion.body_ang_vel_w[
                    self.time_steps[original]
                ][:, self.tracked_body_indexes]
            return velocity
        return self._transform_body_vectors(
            self.motion.body_ang_vel_w[self.time_steps][:, self.tracked_body_indexes]
        )

    @property
    def ref_pos_w(self) -> torch.Tensor:
        if self._has_validated_trajectory_reference:
            return self.body_pos_w[:, self._trajectory_ref_tracked_index]
        return self._transform_global_positions(
            self.motion.body_pos_w[self.time_steps, self.ref_body_index]
        ) + self._env.simulator.scene.env_origins

    @property
    def ref_quat_w(self) -> torch.Tensor:
        if self._has_validated_trajectory_reference:
            return self.body_quat_w[:, self._trajectory_ref_tracked_index]
        return self._transform_global_quaternions(
            self.motion.body_quat_w[self.time_steps, self.ref_body_index]
        )

    @property
    def ref_lin_vel_w(self) -> torch.Tensor:
        if self._has_validated_trajectory_reference:
            return self.body_lin_vel_w[:, self._trajectory_ref_tracked_index]
        return self._rotate_global_vectors(
            self.motion.body_lin_vel_w[self.time_steps, self.ref_body_index]
        )

    @property
    def ref_ang_vel_w(self) -> torch.Tensor:
        if self._has_validated_trajectory_reference:
            return self.body_ang_vel_w[:, self._trajectory_ref_tracked_index]
        return self._rotate_global_vectors(
            self.motion.body_ang_vel_w[self.time_steps, self.ref_body_index]
        )

    @property
    def root_pos_w(self) -> torch.Tensor:
        if self._has_validated_trajectory_reference:
            return self.body_pos_w[:, self._trajectory_root_tracked_index]
        return self._transform_root_positions(
            self.motion.body_pos_w[self.time_steps, 0]
        ) + self._env.simulator.scene.env_origins

    @property
    def root_quat_w(self) -> torch.Tensor:
        if self._has_validated_trajectory_reference:
            return self.body_quat_w[:, self._trajectory_root_tracked_index]
        return self._transform_root_quaternions(self.motion.body_quat_w[self.time_steps, 0])

    @property
    def root_lin_vel_w(self) -> torch.Tensor:
        if self._has_validated_trajectory_reference:
            return self.body_lin_vel_w[:, self._trajectory_root_tracked_index]
        return self._rotate_root_vectors(self.motion.body_lin_vel_w[self.time_steps, 0])

    @property
    def root_ang_vel_w(self) -> torch.Tensor:
        if self._has_validated_trajectory_reference:
            return self.body_ang_vel_w[:, self._trajectory_root_tracked_index]
        return self._rotate_root_vectors(self.motion.body_ang_vel_w[self.time_steps, 0])

    @property
    def contact(self) -> torch.Tensor:
        """Contact labels committed with the final validated candidate.

        The planar transforms preserve the temporal contact topology: object and
        wrists share ``T_interaction``, while ankle augmentation preserves
        height.  We still cache/copy labels with the candidate so that a failed
        environment replaced from another valid environment cannot retain
        labels from its previous source motion.
        """
        if self._has_validated_trajectory_reference:
            return self._gather_validated_reference(self.trajectory_contact)
        return self.motion.contact[self.time_steps]

    #########################################################################################
    ## Robot from simulator
    #########################################################################################
    @property
    def robot_joint_pos(self) -> torch.Tensor:
        return self._env.simulator.dof_pos  # (num_envs, num_dofs)

    @property
    def robot_joint_vel(self) -> torch.Tensor:
        return self._env.simulator.dof_vel

    @property
    def robot_body_pos_w(self) -> torch.Tensor:
        return self._env.simulator._rigid_body_pos[:, self.tracked_body_indexes, :]

    @property
    def robot_body_quat_w(self) -> torch.Tensor:
        return self._env.simulator._rigid_body_rot[:, self.tracked_body_indexes, :]  # xyzw

    @property
    def robot_body_lin_vel_w(self) -> torch.Tensor:
        return self._env.simulator._rigid_body_vel[:, self.tracked_body_indexes, :]

    @property
    def robot_body_ang_vel_w(self) -> torch.Tensor:
        return self._env.simulator._rigid_body_ang_vel[:, self.tracked_body_indexes, :]

    @property
    def robot_root_pos_w(self) -> torch.Tensor:
        return self._env.simulator.robot_root_states[:, :3]  # type: ignore[attr-defined]

    @property
    def robot_root_quat_w(self) -> torch.Tensor:
        return self._env.simulator.robot_root_states[:, 3:7]  # type: ignore[attr-defined]

    @property
    def robot_root_lin_vel_w(self) -> torch.Tensor:
        return self._env.simulator.robot_root_states[:, 7:10]  # type: ignore[attr-defined]

    @property
    def robot_root_ang_vel_w(self) -> torch.Tensor:
        return self._env.simulator.robot_root_states[:, 10:13]  # type: ignore[attr-defined]

    @property
    def robot_ref_pos_w(self) -> torch.Tensor:
        return self._env.simulator._rigid_body_pos[:, self.ref_body_index, :]

    @property
    def robot_ref_quat_w(self) -> torch.Tensor:
        return self._env.simulator._rigid_body_rot[:, self.ref_body_index, :]  # xyzw

    @property
    def robot_ref_lin_vel_w(self) -> torch.Tensor:
        return self._env.simulator._rigid_body_vel[:, self.ref_body_index, :]

    @property
    def robot_ref_ang_vel_w(self) -> torch.Tensor:
        return self._env.simulator._rigid_body_ang_vel[:, self.ref_body_index, :]

    #########################################################################################
    ## Object from motion data
    #########################################################################################
    def _gather_processed_replay_object(self, values: torch.Tensor) -> torch.Tensor:
        start = int(getattr(self, "_processed_replay_start_step", 0))
        offsets = torch.clamp(self.time_steps - start, min=0, max=values.shape[1] - 1)
        env_ids = torch.arange(self.num_envs, device=self.device)
        return values[env_ids, offsets]

    @property
    def object_pos_w(self) -> torch.Tensor:
        replay_values = getattr(self, "_processed_replay_object_pos", None)
        if isinstance(replay_values, torch.Tensor):
            return self._gather_processed_replay_object(
                replay_values
            ) + self._env.simulator.scene.env_origins
        # Applies env origins, but ideally we should rely on the simulator
        return self._transform_trajectory_positions(
            self.motion.object_pos_w[self.time_steps]
        ) + self._env.simulator.scene.env_origins

    @property
    def object_quat_w(self) -> torch.Tensor:
        replay_values = getattr(self, "_processed_replay_object_quat", None)
        if isinstance(replay_values, torch.Tensor):
            return self._gather_processed_replay_object(replay_values)
        return self._transform_trajectory_quaternions(self.motion.object_quat_w[self.time_steps])

    @property
    def object_lin_vel_w(self) -> torch.Tensor:
        replay_values = getattr(self, "_processed_replay_object_lin_vel", None)
        if isinstance(replay_values, torch.Tensor):
            return self._gather_processed_replay_object(replay_values)
        return self._rotate_trajectory_vectors(self.motion.object_lin_vel_w[self.time_steps])

    #########################################################################################
    ## Object from simulator
    #########################################################################################
    @property
    def simulator_object_pos_w(self) -> torch.Tensor:
        return self._env.simulator.all_root_states[self.object_indices_in_simulator][:, :3]

    @property
    def simulator_object_quat_w(self) -> torch.Tensor:
        return self._env.simulator.all_root_states[self.object_indices_in_simulator][:, 3:7]

    @property
    def simulator_object_lin_vel_w(self) -> torch.Tensor:
        return self._env.simulator.all_root_states[self.object_indices_in_simulator][:, 7:10]

    #########################################################################################
    ## Methods that does not fit into setup/step/reset pattern
    #########################################################################################

    def init_buffers(self):
        self.time_steps = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        self.motion_ids = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        if not hasattr(self, "trajectory_rotation_quat"):
            # Layer 1: a small shared transform for the whole person/object scene.
            self.trajectory_global_rotation_quat = torch.zeros(self.num_envs, 4, device=self.device)
            self.trajectory_global_rotation_quat[:, 3] = 1.0
            self.trajectory_global_translation = torch.zeros(self.num_envs, 3, device=self.device)
            self.trajectory_global_rotation_center = torch.zeros(self.num_envs, 3, device=self.device)

            # Layer 2: a Vid2Dex-style interaction transform shared by object and wrists.
            self.trajectory_rotation_quat = torch.zeros(self.num_envs, 4, device=self.device)
            self.trajectory_rotation_quat[:, 3] = 1.0
            self.trajectory_translation = torch.zeros(self.num_envs, 3, device=self.device)
            self.trajectory_rotation_center = torch.zeros(self.num_envs, 3, device=self.device)

            # Retain root/ankle deformation as optional micro-residuals.
            self.trajectory_root_rotation_quat = torch.zeros(self.num_envs, 4, device=self.device)
            self.trajectory_root_rotation_quat[:, 3] = 1.0
            self.trajectory_root_translation = torch.zeros(self.num_envs, 3, device=self.device)
            self.trajectory_root_rotation_center = torch.zeros(self.num_envs, 3, device=self.device)

            self.trajectory_ankle_rotation_quat = torch.zeros(self.num_envs, 4, device=self.device)
            self.trajectory_ankle_rotation_quat[:, 3] = 1.0
            self.trajectory_ankle_translation = torch.zeros(self.num_envs, 3, device=self.device)
            self.trajectory_ankle_rotation_center = torch.zeros(self.num_envs, 3, device=self.device)

            self.trajectory_randomization_initialized = torch.zeros(
                self.num_envs, dtype=torch.bool, device=self.device
            )
            self.trajectory_original_reference_mask = torch.zeros(
                self.num_envs, dtype=torch.bool, device=self.device
            )
            self.trajectory_end_steps = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
            self._trajectory_validation_completed = False
            self._trajectory_validation_in_progress = False
            self.trajectory_validation_stats: dict[str, int | float] = {}

            self.trajectory_reference_filled: torch.Tensor | None = None
            if self.motion_cfg.validate_trajectory:
                # Validation produces the canonical per-environment reference
                # used by rewards, reset state, metrics, contact supervision,
                # and the actor motion command. Store local-frame FK poses so
                # candidates remain copyable across different env origins.
                max_motion_frames = int(
                    (
                        self.motion.motion_end_idx
                        - self.motion.motion_start_idx
                    ).max()
                )
                num_tracked_bodies = len(self.motion_cfg.body_names_to_track)
                num_dofs = self._env.simulator.num_dof
                contact_shape = tuple(self.motion.contact.shape[1:])
                self.trajectory_joint_pos = torch.zeros(
                    self.num_envs,
                    max_motion_frames,
                    num_dofs,
                    dtype=self.motion.joint_pos.dtype,
                    device=self.device,
                )
                self.trajectory_body_pos = torch.zeros(
                    self.num_envs,
                    max_motion_frames,
                    num_tracked_bodies,
                    3,
                    dtype=self.motion.body_pos_w.dtype,
                    device=self.device,
                )
                self.trajectory_body_quat = torch.zeros(
                    self.num_envs,
                    max_motion_frames,
                    num_tracked_bodies,
                    4,
                    dtype=self.motion.body_quat_w.dtype,
                    device=self.device,
                )
                self.trajectory_body_quat[..., 3] = 1.0
                self.trajectory_contact = torch.zeros(
                    self.num_envs,
                    max_motion_frames,
                    *contact_shape,
                    dtype=torch.bool,
                    device=self.device,
                )
                self.trajectory_reference_filled = torch.zeros(
                    self.num_envs,
                    max_motion_frames,
                    dtype=torch.bool,
                    device=self.device,
                )
        self.body_pos_relative_w = torch.zeros(
            self.num_envs, len(self.motion_cfg.body_names_to_track), 3, device=self.device
        )  # type: ignore[arg-type]
        self.body_quat_relative_w = torch.zeros(
            self.num_envs, len(self.motion_cfg.body_names_to_track), 4, device=self.device
        )  # type: ignore[arg-type]
        # OHM uses xyzw throughout the WBT command path; identity is q_w=1.
        self.body_quat_relative_w[:, :, 3] = 1.0

        if self.motion_cfg.use_adaptive_timesteps_sampler:
            self.adaptive_timesteps_sampler.init_buffers()

    @torch.no_grad()
    def prepare_new_trajectory_batch(self) -> None:
        """Invalidate the current per-environment trajectory batch before a full reset.

        A normal environment reset deliberately preserves a validated augmentation so
        an episode cannot silently change its reference trajectory. Offline collection,
        however, runs in synchronized rounds and needs a fresh independently sampled
        and validated batch after every round.
        """
        if getattr(self, "_trajectory_validation_in_progress", False):
            raise RuntimeError(
                "Cannot prepare a new trajectory batch while validation is in progress"
            )
        self.trajectory_randomization_initialized.zero_()
        self.trajectory_original_reference_mask.zero_()
        self.trajectory_end_steps.zero_()
        self._trajectory_validation_completed = False
        self.trajectory_validation_stats = {}
        if self.trajectory_reference_filled is not None:
            self.trajectory_reference_filled.zero_()
        logger.info(
            "Invalidated the current trajectory batch; the next full environment reset "
            "will resample{} and {}validate all {} environments",
            " augmentations" if self.motion_cfg.randomize_trajectory else "",
            "" if self.motion_cfg.validate_trajectory else "not ",
            self.num_envs,
        )

    def _compute_trajectory_rotation_centers(
        self,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute fixed global/interaction/root/ankle planar centers per source motion."""
        global_centers = []
        interaction_centers = []
        root_centers = []
        ankle_centers = []
        for start, end in zip(self.motion.motion_start_idx.tolist(), self.motion.motion_end_idx.tolist()):
            wrist_body_indices = self.tracked_body_indexes[self._trajectory_wrist_tracked_indices]
            ankle_body_indices = self.tracked_body_indexes[self._trajectory_ankle_tracked_indices]
            wrist_pos = self.motion.body_pos_w[start:end][:, wrist_body_indices].reshape(-1, 3)
            position_sets = [wrist_pos]
            if self.motion.has_object:
                position_sets.append(self.motion.object_pos_w[start:end].reshape(-1, 3))
            interaction_pos = torch.cat(position_sets, dim=0)
            root_pos = self.motion.body_pos_w[start:end, 0]
            ankle_pos = self.motion.body_pos_w[start:end][:, ankle_body_indices].reshape(-1, 3)

            def planar_center(points: torch.Tensor) -> torch.Tensor:
                center = torch.zeros(3, dtype=points.dtype, device=self.device)
                center[:2] = points[:, :2].mean(dim=0)
                return center

            interaction_centers.append(planar_center(interaction_pos))
            root_center = planar_center(root_pos)
            global_centers.append(root_center)
            root_centers.append(root_center)
            ankle_centers.append(planar_center(ankle_pos))
        return (
            torch.stack(global_centers),
            torch.stack(interaction_centers),
            torch.stack(root_centers),
            torch.stack(ankle_centers),
        )

    def _sample_trajectory_randomization(self, env_ids: torch.Tensor, *, force: bool = False) -> None:
        """Sample global + interaction transforms and tiny root/ankle residuals."""
        motion_ids = self.motion_ids[env_ids]
        self.trajectory_global_rotation_center[env_ids] = self._trajectory_global_rotation_centers[
            motion_ids
        ]
        self.trajectory_rotation_center[env_ids] = self._trajectory_interaction_rotation_centers[motion_ids]
        self.trajectory_root_rotation_center[env_ids] = self._trajectory_root_rotation_centers[motion_ids]
        self.trajectory_ankle_rotation_center[env_ids] = self._trajectory_ankle_rotation_centers[motion_ids]
        sample_env_ids = env_ids if force else env_ids[~self.trajectory_randomization_initialized[env_ids]]
        if sample_env_ids.numel() == 0:
            return
        if self.trajectory_reference_filled is not None:
            self.trajectory_reference_filled[sample_env_ids] = False

        transform_specs = (
            (
                "global",
                self.trajectory_global_rotation_quat,
                self.trajectory_global_translation,
                float(self.motion_cfg.trajectory_global_rotation_range),
                self.motion_cfg.trajectory_global_translation_range,
            ),
            (
                "interaction",
                self.trajectory_rotation_quat,
                self.trajectory_translation,
                float(self.motion_cfg.trajectory_rotation_range),
                self.motion_cfg.trajectory_translation_range,
            ),
            (
                "root",
                self.trajectory_root_rotation_quat,
                self.trajectory_root_translation,
                float(self.motion_cfg.trajectory_root_rotation_range),
                self.motion_cfg.trajectory_root_translation_range,
            ),
            (
                "ankle",
                self.trajectory_ankle_rotation_quat,
                self.trajectory_ankle_translation,
                float(self.motion_cfg.trajectory_ankle_rotation_range),
                self.motion_cfg.trajectory_ankle_translation_range,
            ),
        )
        self._set_identity_trajectory_randomization(sample_env_ids)
        if not self.motion_cfg.randomize_trajectory:
            self._update_trajectory_visualization_if_ready()
            return

        count = sample_env_ids.numel()
        sampled_summaries: list[str] = []
        for name, rotation_quat, translation, rotation_range, translation_range_cfg in transform_specs:
            translation_range = torch.as_tensor(
                translation_range_cfg,
                dtype=self.motion.body_pos_w.dtype,
                device=self.device,
            )
            if rotation_range < 0.0:
                raise ValueError(f"trajectory_{name}_rotation_range must be non-negative")
            if translation_range.shape != (3,) or torch.any(translation_range < 0.0):
                raise ValueError(
                    f"trajectory_{name}_translation_range must contain three non-negative values"
                )
            yaw = (torch.rand(count, device=self.device) * 2.0 - 1.0) * rotation_range
            sampled_translation = (
                torch.rand(count, 3, device=self.device) * 2.0 - 1.0
            ) * translation_range
            zero = torch.zeros_like(yaw)
            rotation_quat[sample_env_ids] = quat_from_euler_xyz(zero, zero, yaw)
            translation[sample_env_ids] = sampled_translation
            sampled_summaries.append(
                f"{name}: yaw=[{float(yaw.min()):.4f},{float(yaw.max()):.4f}] "
                f"translation_min={sampled_translation.amin(dim=0).tolist()} "
                f"translation_max={sampled_translation.amax(dim=0).tolist()}"
            )
        self.trajectory_randomization_initialized[sample_env_ids] = True

        if not getattr(self, "_logged_trajectory_randomization", False):
            logger.info("Grouped trajectory augmentation: {}", " | ".join(sampled_summaries))
            self._logged_trajectory_randomization = True
        self._update_trajectory_visualization_if_ready()

    def _set_identity_trajectory_randomization(self, env_ids: torch.Tensor) -> None:
        """Set complete trajectory transforms to identity for selected environments."""
        if env_ids.numel() == 0:
            return
        for rotation_quat, translation in (
            (self.trajectory_global_rotation_quat, self.trajectory_global_translation),
            (self.trajectory_rotation_quat, self.trajectory_translation),
            (self.trajectory_root_rotation_quat, self.trajectory_root_translation),
            (self.trajectory_ankle_rotation_quat, self.trajectory_ankle_translation),
        ):
            rotation_quat[env_ids] = 0.0
            rotation_quat[env_ids, 3] = 1.0
            translation[env_ids] = 0.0
        self.trajectory_randomization_initialized[env_ids] = True

    def _reserve_original_reference_trajectories(self) -> torch.Tensor:
        """Reserve and commit exact source motions that never enter augmentation or IK."""
        fraction = float(self.motion_cfg.trajectory_original_reference_fraction)
        if not 0.0 <= fraction <= 1.0:
            raise ValueError("trajectory_original_reference_fraction must be in [0, 1]")
        count = (
            self.num_envs
            if not self.motion_cfg.randomize_trajectory
            else min(self.num_envs, int(math.ceil(self.num_envs * fraction)))
        )
        self.trajectory_original_reference_mask.zero_()
        if count == 0:
            return torch.empty(0, dtype=torch.long, device=self.device)
        env_ids = torch.randperm(self.num_envs, device=self.device)[:count]
        self.trajectory_original_reference_mask[env_ids] = True
        self._set_identity_trajectory_randomization(env_ids)
        self._commit_original_reference(env_ids)
        return env_ids

    def _commit_original_reference(self, env_ids: torch.Tensor) -> None:
        """Cache exact source joint/body/contact rows without IK projection."""
        if env_ids.numel() == 0:
            return
        if self.trajectory_reference_filled is None:
            raise RuntimeError("Trajectory validation reference buffers were not initialized")
        frame_ids = torch.arange(
            self.trajectory_reference_filled.shape[1],
            device=self.device,
        )
        motion_start = self.motion.motion_start_idx[self.motion_ids[env_ids]]
        motion_end = self.motion.motion_end_idx[self.motion_ids[env_ids]]
        lengths = motion_end - motion_start
        source_steps = motion_start[:, None] + frame_ids[None, :]
        source_steps = torch.minimum(source_steps, (motion_end - 1)[:, None])

        self.trajectory_joint_pos[env_ids] = self.motion.joint_pos[source_steps]
        self.trajectory_body_pos[env_ids] = self.motion.body_pos_w[source_steps][
            :, :, self.tracked_body_indexes
        ]
        self.trajectory_body_quat[env_ids] = self.motion.body_quat_w[source_steps][
            :, :, self.tracked_body_indexes
        ]
        self.trajectory_contact[env_ids] = self.motion.contact[source_steps]
        self.trajectory_reference_filled[env_ids] = (
            frame_ids[None, :] < lengths[:, None]
        )
        self.trajectory_end_steps[env_ids] = motion_end

    def _expand_trajectory_quat(
        self,
        values: torch.Tensor,
        rotation_quat: torch.Tensor,
    ) -> torch.Tensor:
        shape = (self.num_envs,) + (1,) * (values.ndim - 2) + (4,)
        return rotation_quat.view(shape).expand(*values.shape[:-1], 4)

    def _expand_trajectory_vector(self, values: torch.Tensor, vector: torch.Tensor) -> torch.Tensor:
        shape = (self.num_envs,) + (1,) * (values.ndim - 2) + (3,)
        return vector.view(shape)

    def _transform_positions(
        self,
        positions: torch.Tensor,
        rotation_quat: torch.Tensor,
        translation: torch.Tensor,
        rotation_center: torch.Tensor,
    ) -> torch.Tensor:
        center = self._expand_trajectory_vector(positions, rotation_center)
        translation_expanded = self._expand_trajectory_vector(positions, translation)
        rotation = self._expand_trajectory_quat(positions, rotation_quat)
        return (
            quat_apply_xyzw(rotation, positions - center)
            + center
            + translation_expanded
        )

    def _transform_quaternions(
        self,
        quaternions: torch.Tensor,
        rotation_quat: torch.Tensor,
    ) -> torch.Tensor:
        return quat_compose_xyzw(
            self._expand_trajectory_quat(quaternions, rotation_quat),
            quaternions,
        )

    def _rotate_vectors(
        self,
        vectors: torch.Tensor,
        rotation_quat: torch.Tensor,
    ) -> torch.Tensor:
        return quat_apply_xyzw(
            self._expand_trajectory_quat(vectors, rotation_quat),
            vectors,
        )

    def _transform_trajectory_positions(self, positions: torch.Tensor) -> torch.Tensor:
        """Apply T_global followed by the object/wrist T_interaction."""
        global_positions = self._transform_global_positions(positions)
        global_center = self._transform_global_positions(self.trajectory_rotation_center)
        return self._transform_positions(
            global_positions,
            self.trajectory_rotation_quat,
            self.trajectory_translation,
            global_center,
        )

    def _transform_trajectory_quaternions(self, quaternions: torch.Tensor) -> torch.Tensor:
        """Apply T_global followed by the object/wrist T_interaction."""
        return self._transform_quaternions(
            self._transform_global_quaternions(quaternions),
            self.trajectory_rotation_quat,
        )

    def _rotate_trajectory_vectors(self, vectors: torch.Tensor) -> torch.Tensor:
        """Apply T_global followed by the object/wrist interaction rotation."""
        return self._rotate_vectors(
            self._rotate_global_vectors(vectors),
            self.trajectory_rotation_quat,
        )

    def _transform_global_positions(self, positions: torch.Tensor) -> torch.Tensor:
        return self._transform_positions(
            positions,
            self.trajectory_global_rotation_quat,
            self.trajectory_global_translation,
            self.trajectory_global_rotation_center,
        )

    def _transform_global_quaternions(self, quaternions: torch.Tensor) -> torch.Tensor:
        return self._transform_quaternions(quaternions, self.trajectory_global_rotation_quat)

    def _rotate_global_vectors(self, vectors: torch.Tensor) -> torch.Tensor:
        return self._rotate_vectors(vectors, self.trajectory_global_rotation_quat)

    def _transform_root_positions(self, positions: torch.Tensor) -> torch.Tensor:
        global_positions = self._transform_global_positions(positions)
        global_center = self._transform_global_positions(self.trajectory_root_rotation_center)
        return self._transform_positions(
            global_positions,
            self.trajectory_root_rotation_quat,
            self.trajectory_root_translation,
            global_center,
        )

    def _transform_root_quaternions(self, quaternions: torch.Tensor) -> torch.Tensor:
        return self._transform_quaternions(
            self._transform_global_quaternions(quaternions),
            self.trajectory_root_rotation_quat,
        )

    def _rotate_root_vectors(self, vectors: torch.Tensor) -> torch.Tensor:
        return self._rotate_vectors(
            self._rotate_global_vectors(vectors),
            self.trajectory_root_rotation_quat,
        )

    def _transform_ankle_positions(self, positions: torch.Tensor) -> torch.Tensor:
        global_positions = self._transform_global_positions(positions)
        global_center = self._transform_global_positions(self.trajectory_ankle_rotation_center)
        return self._transform_positions(
            global_positions,
            self.trajectory_ankle_rotation_quat,
            self.trajectory_ankle_translation,
            global_center,
        )

    def _transform_ankle_quaternions(self, quaternions: torch.Tensor) -> torch.Tensor:
        return self._transform_quaternions(
            self._transform_global_quaternions(quaternions),
            self.trajectory_ankle_rotation_quat,
        )

    def _rotate_ankle_vectors(self, vectors: torch.Tensor) -> torch.Tensor:
        return self._rotate_vectors(
            self._rotate_global_vectors(vectors),
            self.trajectory_ankle_rotation_quat,
        )

    def _transform_body_positions(self, positions: torch.Tensor) -> torch.Tensor:
        if not self.motion_cfg.randomize_trajectory:
            return positions
        out = self._transform_global_positions(positions)
        wrists = self._trajectory_wrist_tracked_indices
        ankles = self._trajectory_ankle_tracked_indices
        root = self._trajectory_root_tracked_index
        out[:, wrists] = self._transform_trajectory_positions(positions[:, wrists])
        out[:, ankles] = self._transform_ankle_positions(positions[:, ankles])
        out[:, root] = self._transform_root_positions(positions[:, root])
        return out

    def _transform_body_quaternions(self, quaternions: torch.Tensor) -> torch.Tensor:
        if not self.motion_cfg.randomize_trajectory:
            return quaternions
        out = self._transform_global_quaternions(quaternions)
        wrists = self._trajectory_wrist_tracked_indices
        ankles = self._trajectory_ankle_tracked_indices
        root = self._trajectory_root_tracked_index
        out[:, wrists] = self._transform_trajectory_quaternions(quaternions[:, wrists])
        out[:, ankles] = self._transform_ankle_quaternions(quaternions[:, ankles])
        out[:, root] = self._transform_root_quaternions(quaternions[:, root])
        return out

    def _transform_body_vectors(self, vectors: torch.Tensor) -> torch.Tensor:
        if not self.motion_cfg.randomize_trajectory:
            return vectors
        out = self._rotate_global_vectors(vectors)
        wrists = self._trajectory_wrist_tracked_indices
        ankles = self._trajectory_ankle_tracked_indices
        root = self._trajectory_root_tracked_index
        out[:, wrists] = self._rotate_trajectory_vectors(vectors[:, wrists])
        out[:, ankles] = self._rotate_ankle_vectors(vectors[:, ankles])
        out[:, root] = self._rotate_root_vectors(vectors[:, root])
        return out

    @property
    def should_validate_trajectories(self) -> bool:
        return (
            self.motion_cfg.validate_trajectory
            and not self._trajectory_validation_completed
        )

    @torch.no_grad()
    def validate_trajectories(self) -> None:
        """Validate complete grouped trajectories with batched kinematic IK.

        Unlike the old joint-PD rollout, this checks whether the hierarchically
        augmented root, wrist, and ankle targets are kinematically reachable.
        A trajectory either keeps its complete source length or is rejected;
        validation never shortens a sequence.
        """
        if not self.should_validate_trajectories:
            return
        threshold = float(self.motion_cfg.trajectory_validation_threshold)
        projection_threshold = float(
            self.motion_cfg.trajectory_validation_projection_threshold
        )
        max_attempts = int(self.motion_cfg.trajectory_max_validation_attempts)
        ik_iterations = int(self.motion_cfg.trajectory_validation_ik_iterations)
        ik_damping = float(self.motion_cfg.trajectory_validation_ik_damping)
        orientation_threshold = float(
            self.motion_cfg.trajectory_validation_orientation_threshold
        )
        projection_orientation_threshold = float(
            self.motion_cfg.trajectory_validation_projection_orientation_threshold
        )
        orientation_weight = float(
            self.motion_cfg.trajectory_validation_orientation_weight
        )
        posture_gain = float(self.motion_cfg.trajectory_validation_posture_gain)
        if threshold <= 0.0:
            raise ValueError("trajectory_validation_threshold must be positive")
        if not 0.0 < projection_threshold <= threshold:
            raise ValueError(
                "trajectory_validation_projection_threshold must be positive and "
                "no greater than trajectory_validation_threshold"
            )
        if max_attempts < 1:
            raise ValueError("trajectory_max_validation_attempts must be at least 1")
        if ik_iterations < 1:
            raise ValueError("trajectory_validation_ik_iterations must be at least 1")
        if ik_damping <= 0.0:
            raise ValueError("trajectory_validation_ik_damping must be positive")
        if orientation_threshold <= 0.0:
            raise ValueError(
                "trajectory_validation_orientation_threshold must be positive"
            )
        if not 0.0 < projection_orientation_threshold <= orientation_threshold:
            raise ValueError(
                "trajectory_validation_projection_orientation_threshold must be "
                "positive and no greater than trajectory_validation_orientation_threshold"
            )
        if orientation_weight < 0.0:
            raise ValueError(
                "trajectory_validation_orientation_weight must be non-negative"
            )
        if not 0.0 <= posture_gain <= 1.0:
            raise ValueError(
                "trajectory_validation_posture_gain must be in [0, 1]"
            )

        logger.info(
            "Starting full-length trajectory validation: envs={} threshold={:.3f}m "
            "projection_threshold={:.3f}m orientation_threshold={:.3f}rad "
            "projection_orientation_threshold={:.3f}rad attempts={} ik_iterations={} "
            "ik_damping={:.4f} orientation_weight={:.3f} posture_gain={:.3f}",
            self.num_envs,
            threshold,
            projection_threshold,
            orientation_threshold,
            projection_orientation_threshold,
            max_attempts,
            ik_iterations,
            ik_damping,
            orientation_weight,
            posture_gain,
        )
        self._trajectory_validation_in_progress = True
        all_env_ids = torch.arange(self.num_envs, device=self.device, dtype=torch.long)
        original_env_ids = self._reserve_original_reference_trajectories()
        pending_env_ids = all_env_ids[~self.trajectory_original_reference_mask]
        valid_env_ids = original_env_ids.clone()
        attempt_counts: list[tuple[int, int]] = []
        total_rejected_candidates = 0
        repaired_frames = 0
        evaluated_frames = 0
        try:
            for attempt in range(max_attempts):
                if pending_env_ids.numel() == 0:
                    break
                if attempt > 0:
                    self._sample_trajectory_randomization(pending_env_ids, force=True)

                (
                    failed_mask,
                    max_errors,
                    failed_steps,
                    attempt_repaired_frames,
                    attempt_evaluated_frames,
                ) = self._run_trajectory_validation_episode(
                    pending_env_ids,
                    threshold=threshold,
                    projection_threshold=projection_threshold,
                    ik_iterations=ik_iterations,
                    ik_damping=ik_damping,
                    orientation_threshold=orientation_threshold,
                    projection_orientation_threshold=projection_orientation_threshold,
                    orientation_weight=orientation_weight,
                    posture_gain=posture_gain,
                )
                repaired_frames += attempt_repaired_frames
                evaluated_frames += attempt_evaluated_frames
                passed_env_ids = pending_env_ids[~failed_mask]
                failed_env_ids = pending_env_ids[failed_mask]
                self._assert_validated_candidate_complete(passed_env_ids)
                valid_env_ids = torch.cat((valid_env_ids, passed_env_ids))
                self.trajectory_end_steps[passed_env_ids] = self.motion.motion_end_idx[
                    self.motion_ids[passed_env_ids]
                ]

                attempt_counts.append((int(passed_env_ids.numel()), int(failed_env_ids.numel())))
                total_rejected_candidates += int(failed_env_ids.numel())
                failed_step_values = failed_steps[failed_mask]
                failed_step_summary = (
                    f"[{int(failed_step_values.min())},{int(failed_step_values.max())}]"
                    if failed_step_values.numel() > 0
                    else "none"
                )
                logger.info(
                    "Trajectory validation attempt {}/{}: valid={} invalid={} "
                    "max_endpoint_error={:.4f}m failed_steps={}",
                    attempt + 1,
                    max_attempts,
                    int(passed_env_ids.numel()),
                    int(failed_env_ids.numel()),
                    float(max_errors.max()),
                    failed_step_summary,
                )
                pending_env_ids = failed_env_ids

            replaced_count = int(pending_env_ids.numel())
            if replaced_count > 0:
                if valid_env_ids.numel() == 0:
                    raise ValueError(
                        "Trajectory validation found no valid augmented trajectories; "
                        "increase trajectory_validation_threshold or reduce augmentation ranges"
                    )
                self._replace_invalid_trajectories(pending_env_ids, valid_env_ids)
                logger.warning(
                    "Replaced {} invalid trajectory augmentations from the valid pool",
                    replaced_count,
                )

            self._assert_validated_candidate_complete(all_env_ids)
            (
                max_joint_delta,
                mean_joint_delta,
                max_joint_speed,
                mean_joint_speed,
                contact_mismatches,
            ) = (
                self._validated_reference_diagnostics()
            )
            self._trajectory_validation_completed = True
            initial_augmented_valid, initial_invalid = (
                attempt_counts[0] if attempt_counts else (0, 0)
            )
            initial_valid = int(original_env_ids.numel()) + initial_augmented_valid
            full_lengths = (
                self.motion.motion_end_idx[self.motion_ids]
                - self.motion.motion_start_idx[self.motion_ids]
            )
            self.trajectory_validation_stats = {
                "initial_valid": initial_valid,
                "initial_invalid": initial_invalid,
                "reserved_original": int(original_env_ids.numel()),
                "final_original": int(
                    self.trajectory_original_reference_mask.sum().item()
                ),
                "original_reference_fraction_requested": float(
                    self.motion_cfg.trajectory_original_reference_fraction
                ),
                "recovered_by_resampling": int(valid_env_ids.numel()) - initial_valid,
                "total_rejected_candidates": total_rejected_candidates,
                "valid_before_replacement": int(valid_env_ids.numel()),
                "invalid_before_replacement": replaced_count,
                "replaced": replaced_count,
                "truncated": 0,
                "final_valid": self.num_envs,
                "min_frames": int(full_lengths.min()),
                "max_frames": int(full_lengths.max()),
                "max_joint_delta": max_joint_delta,
                "mean_joint_delta": mean_joint_delta,
                "max_joint_speed": max_joint_speed,
                "mean_joint_speed": mean_joint_speed,
                "contact_label_mismatches": contact_mismatches,
                "repaired_frames": repaired_frames,
                "evaluated_augmented_frames": evaluated_frames,
                "repair_frame_fraction": (
                    float(repaired_frames) / float(evaluated_frames)
                    if evaluated_frames > 0
                    else 0.0
                ),
            }
            logger.info(
                "Trajectory validation complete: initial_valid={} initial_invalid={} "
                "reserved_original={} final_original={} "
                "recovered_by_resampling={} replaced={} truncated=0 final_valid={}/{} "
                "full_length_frames=[{},{}] joint_delta_mean={:.4f}rad "
                "joint_delta_max={:.4f}rad joint_speed_mean={:.4f}rad/s "
                "joint_speed_max={:.4f}rad/s contact_label_mismatches={} "
                "repair_frames={}/{} ({:.2%}) attempts={}",
                self.trajectory_validation_stats["initial_valid"],
                self.trajectory_validation_stats["initial_invalid"],
                self.trajectory_validation_stats["reserved_original"],
                self.trajectory_validation_stats["final_original"],
                self.trajectory_validation_stats["recovered_by_resampling"],
                self.trajectory_validation_stats["replaced"],
                self.trajectory_validation_stats["final_valid"],
                self.num_envs,
                self.trajectory_validation_stats["min_frames"],
                self.trajectory_validation_stats["max_frames"],
                self.trajectory_validation_stats["mean_joint_delta"],
                self.trajectory_validation_stats["max_joint_delta"],
                self.trajectory_validation_stats["mean_joint_speed"],
                self.trajectory_validation_stats["max_joint_speed"],
                self.trajectory_validation_stats["contact_label_mismatches"],
                self.trajectory_validation_stats["repaired_frames"],
                self.trajectory_validation_stats["evaluated_augmented_frames"],
                self.trajectory_validation_stats["repair_frame_fraction"],
                attempt_counts,
            )
            self._update_trajectory_visualization()
        finally:
            self._trajectory_validation_in_progress = False

    def _run_trajectory_validation_episode(
        self,
        env_ids: torch.Tensor,
        *,
        threshold: float,
        projection_threshold: float,
        ik_iterations: int,
        ik_damping: float,
        orientation_threshold: float,
        projection_orientation_threshold: float,
        orientation_weight: float,
        posture_gain: float,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, int, int]:
        """Solve and validate all frames, caching the final coherent reference."""
        if self.trajectory_reference_filled is None:
            raise RuntimeError("Trajectory validation reference buffers were not initialized")
        validation_body_names = (*self._trajectory_wrist_names, *self._trajectory_ankle_names)
        validation_body_indices = torch.tensor(
            [self.motion_cfg.body_names_to_track.index(name) for name in validation_body_names],
            dtype=torch.long,
            device=self.device,
        )
        robot_body_names = self._env.simulator._body_list  # type: ignore[attr-defined]
        articulation_body_indices = torch.tensor(
            [robot_body_names.index(name) for name in validation_body_names],
            dtype=torch.long,
            device=self.device,
        )
        physx_body_ids = torch.as_tensor(
            self._env.simulator.body_ids,
            dtype=torch.long,
            device=self.device,
        )[articulation_body_indices]
        robot = self._env.simulator._robot
        jacobian_body_indices = (
            physx_body_ids - 1 if robot.is_fixed_base else physx_body_ids
        )
        if torch.any(jacobian_body_indices < 0):
            raise ValueError("Trajectory validation cannot use the articulation root as an IK endpoint")

        failed = torch.zeros(env_ids.numel(), dtype=torch.bool, device=self.device)
        max_errors = torch.zeros(env_ids.numel(), device=self.device)
        failed_steps = torch.full(
            (env_ids.numel(),),
            -1,
            dtype=torch.long,
            device=self.device,
        )
        motion_start_steps = self.motion.motion_start_idx[self.motion_ids[env_ids]]
        source_end_steps = self.motion.motion_end_idx[self.motion_ids[env_ids]]
        max_steps = int((source_end_steps - motion_start_steps).max())
        simulator = self._env.simulator
        joint_lower = simulator.dof_pos_limits[:, 0]
        joint_upper = simulator.dof_pos_limits[:, 1]
        repaired_frames = 0
        evaluated_frames = 0

        for frame_offset in range(max_steps):
            active = ~failed & (motion_start_steps + frame_offset < source_end_steps)
            if not torch.any(active):
                break
            active_env_ids = env_ids[active]
            active_local_indices = torch.where(active)[0]
            self.time_steps[active_env_ids] = motion_start_steps[active] + frame_offset

            evaluated_frames += int(active_env_ids.numel())
            # Start from the retargeted source posture at every frame. Small
            # augmentation residuals remain on that smooth source trajectory;
            # only frames outside the projection tolerance enter IK repair.
            reference_joint_pos = self.motion.joint_pos[self.time_steps[active_env_ids]]
            simulator.dof_pos[active_env_ids] = reference_joint_pos
            simulator.dof_vel[active_env_ids] = 0.0
            simulator.robot_root_states[active_env_ids, :3] = self.root_pos_w[active_env_ids]
            simulator.robot_root_states[active_env_ids, 3:7] = self.root_quat_w[active_env_ids]
            simulator.robot_root_states[active_env_ids, 7:13] = 0.0
            simulator.set_actor_root_state_tensor_robots(
                active_env_ids,
                simulator.robot_root_states,
            )
            simulator.set_dof_state_tensor_robots(
                active_env_ids,
                simulator.dof_state,  # type: ignore[attr-defined]
            )
            simulator.sim.forward()
            simulator.refresh_sim_tensors()

            target_pos = self.body_pos_w[active_env_ids][:, validation_body_indices]
            target_quat = self.body_quat_w[active_env_ids][:, validation_body_indices]
            initial_actual_pos = self.robot_body_pos_w[active_env_ids][
                :, validation_body_indices
            ]
            initial_actual_quat = self.robot_body_quat_w[active_env_ids][
                :, validation_body_indices
            ]
            initial_position_error = torch.linalg.vector_norm(
                target_pos - initial_actual_pos, dim=-1
            )
            initial_orientation_error = torch.linalg.vector_norm(
                quat_axis_angle_xyzw(
                    quat_compose_xyzw(target_quat, quat_inverse_xyzw(initial_actual_quat))
                ),
                dim=-1,
            )
            repair_mask = torch.any(
                (initial_position_error > projection_threshold)
                | (
                    initial_orientation_error
                    > projection_orientation_threshold
                ),
                dim=-1,
            )
            repaired_frames += int(repair_mask.sum().item())
            ik_tolerance = projection_threshold
            orientation_tolerance = projection_orientation_threshold
            for _ in range(ik_iterations):
                actual_pos = self.robot_body_pos_w[active_env_ids][:, validation_body_indices]
                actual_quat = self.robot_body_quat_w[active_env_ids][
                    :, validation_body_indices
                ]
                position_error = target_pos - actual_pos
                orientation_error = quat_axis_angle_xyzw(
                    quat_compose_xyzw(target_quat, quat_inverse_xyzw(actual_quat))
                )
                converged = torch.all(
                    (
                        torch.linalg.vector_norm(position_error, dim=-1)
                        <= ik_tolerance
                    )
                    & (
                        torch.linalg.vector_norm(orientation_error, dim=-1)
                        <= orientation_tolerance
                    ),
                    dim=-1,
                )
                solve_mask = repair_mask & ~converged
                if not torch.any(solve_mask):
                    break
                error = torch.cat(
                    (
                        position_error,
                        orientation_weight * orientation_error,
                    ),
                    dim=-1,
                ).reshape(active_env_ids.numel(), -1)

                jacobians = robot.root_physx_view.get_jacobians()[
                    active_env_ids[:, None],
                    jacobian_body_indices[None, :],
                    :6,
                    :,
                ]
                jacobian_width = jacobians.shape[-1]
                dof_ids = torch.as_tensor(
                    simulator.dof_ids,
                    dtype=torch.long,
                    device=self.device,
                )
                if jacobian_width == simulator.num_dof:
                    joint_columns = dof_ids
                elif jacobian_width == simulator.num_dof + 6:
                    joint_columns = dof_ids + 6
                else:
                    raise RuntimeError(
                        "Unexpected PhysX Jacobian width for trajectory validation: "
                        f"{jacobian_width}, expected {simulator.num_dof} or {simulator.num_dof + 6}"
                    )
                position_jacobian = jacobians[..., :3, joint_columns]
                orientation_jacobian = (
                    orientation_weight * jacobians[..., 3:6, joint_columns]
                )
                jacobian = torch.cat(
                    (position_jacobian, orientation_jacobian),
                    dim=-2,
                ).reshape(
                    active_env_ids.numel(),
                    -1,
                    simulator.num_dof,
                )
                jj_t = jacobian @ jacobian.transpose(1, 2)
                identity = torch.eye(
                    jj_t.shape[-1],
                    dtype=jj_t.dtype,
                    device=self.device,
                ).unsqueeze(0)
                # Bias the under-determined IK solution toward the retargeted
                # source posture while preserving the endpoint task.  This
                # keeps elbows/knees and the resulting joint command smooth.
                posture_delta = posture_gain * (
                    reference_joint_pos - simulator.dof_pos[active_env_ids]
                )
                task_residual = error - (
                    jacobian @ posture_delta.unsqueeze(-1)
                ).squeeze(-1)
                delta_joint = posture_delta + (
                    jacobian.transpose(1, 2) @ torch.linalg.solve(
                    jj_t + (ik_damping**2) * identity,
                    task_residual.unsqueeze(-1),
                )
                ).squeeze(-1)
                delta_joint = delta_joint.clamp_(-0.15, 0.15)
                delta_joint[~solve_mask] = 0.0
                next_joint_pos = simulator.dof_pos[active_env_ids] + delta_joint
                next_joint_pos = torch.maximum(
                    torch.minimum(next_joint_pos, joint_upper),
                    joint_lower,
                )
                simulator.dof_pos[active_env_ids] = next_joint_pos
                simulator.dof_vel[active_env_ids] = 0.0
                simulator.set_dof_state_tensor_robots(
                    active_env_ids,
                    simulator.dof_state,  # type: ignore[attr-defined]
                )
                simulator.sim.forward()
                simulator.refresh_sim_tensors()

            actual_pos = self.robot_body_pos_w[active_env_ids][:, validation_body_indices]
            endpoint_error = torch.linalg.vector_norm(target_pos - actual_pos, dim=-1)
            frame_error = endpoint_error.amax(dim=-1)
            actual_quat = self.robot_body_quat_w[active_env_ids][
                :, validation_body_indices
            ]
            endpoint_orientation_error = torch.linalg.vector_norm(
                quat_axis_angle_xyzw(
                    quat_compose_xyzw(target_quat, quat_inverse_xyzw(actual_quat))
                ),
                dim=-1,
            )
            frame_orientation_error = endpoint_orientation_error.amax(dim=-1)
            finite = torch.isfinite(frame_error)
            finite_error = torch.where(
                finite,
                frame_error,
                torch.full_like(frame_error, float("inf")),
            )
            max_errors[active_local_indices] = torch.maximum(
                max_errors[active_local_indices],
                finite_error,
            )
            frame_failed = (
                (~finite)
                | (~torch.isfinite(frame_orientation_error))
                | (frame_error > threshold)
                | (frame_orientation_error > orientation_threshold)
            )
            if torch.any(frame_failed):
                failed_local_indices = active_local_indices[frame_failed]
                failed[failed_local_indices] = True
                failed_steps[failed_local_indices] = self.time_steps[
                    active_env_ids[frame_failed]
                ]

            # Commit the joint solution, its complete FK body state, and the
            # source contact labels into the same candidate slot.  These rows
            # become visible to training only after the complete candidate
            # passes validation.
            solved_joint_pos = simulator.dof_pos[active_env_ids].clone()
            self.trajectory_joint_pos[active_env_ids, frame_offset] = solved_joint_pos
            self.trajectory_body_pos[active_env_ids, frame_offset] = (
                self.robot_body_pos_w[active_env_ids]
                - simulator.scene.env_origins[active_env_ids, None, :]
            )
            self.trajectory_body_quat[active_env_ids, frame_offset] = (
                self.robot_body_quat_w[active_env_ids]
            )
            self.trajectory_contact[active_env_ids, frame_offset] = self.motion.contact[
                self.time_steps[active_env_ids]
            ]
            self.trajectory_reference_filled[active_env_ids, frame_offset] = True

        return failed, max_errors, failed_steps, repaired_frames, evaluated_frames

    def _assert_validated_candidate_complete(self, env_ids: torch.Tensor) -> None:
        """Require every source frame to have a committed candidate payload."""
        if env_ids.numel() == 0:
            return
        if self.trajectory_reference_filled is None:
            raise RuntimeError("Trajectory validation reference buffers were not initialized")
        lengths = (
            self.motion.motion_end_idx[self.motion_ids[env_ids]]
            - self.motion.motion_start_idx[self.motion_ids[env_ids]]
        )
        frame_ids = torch.arange(
            self.trajectory_reference_filled.shape[1],
            device=self.device,
        )
        required = frame_ids.unsqueeze(0) < lengths.unsqueeze(1)
        complete = torch.all(
            self.trajectory_reference_filled[env_ids] | ~required,
            dim=1,
        )
        if not torch.all(complete):
            incomplete_env_ids = env_ids[~complete]
            raise RuntimeError(
                "Validated trajectory has incomplete joint/body/contact payloads "
                f"for envs {incomplete_env_ids[:16].tolist()}"
            )

    def _validated_reference_diagnostics(
        self,
    ) -> tuple[float, float, float, float, int]:
        """Compare committed joints/contacts with each candidate's source motion."""
        if self.trajectory_reference_filled is None:
            raise RuntimeError("Trajectory validation reference buffers were not initialized")
        frame_ids = torch.arange(
            self.trajectory_reference_filled.shape[1],
            device=self.device,
        )
        motion_start = self.motion.motion_start_idx[self.motion_ids]
        motion_end = self.motion.motion_end_idx[self.motion_ids]
        lengths = motion_end - motion_start
        source_steps = motion_start[:, None] + frame_ids[None, :]
        source_steps = torch.minimum(source_steps, (motion_end - 1)[:, None])
        frame_mask = frame_ids[None, :] < lengths[:, None]

        source_joint_pos = self.motion.joint_pos[source_steps]
        abs_joint_delta = torch.abs(self.trajectory_joint_pos - source_joint_pos)
        masked_joint_delta = abs_joint_delta[frame_mask]
        max_joint_delta = float(masked_joint_delta.max())
        mean_joint_delta = float(masked_joint_delta.mean())

        joint_speed = (
            self.trajectory_joint_pos[:, 1:]
            - self.trajectory_joint_pos[:, :-1]
        ) * float(self.motion.fps)
        transition_ids = torch.arange(
            joint_speed.shape[1],
            device=self.device,
        )
        transition_mask = transition_ids[None, :] < (lengths - 1)[:, None]
        masked_joint_speed = torch.abs(joint_speed[transition_mask])
        max_joint_speed = float(masked_joint_speed.max())
        mean_joint_speed = float(masked_joint_speed.mean())

        source_contact = self.motion.contact[source_steps]
        contact_difference = self.trajectory_contact != source_contact
        contact_mask = frame_mask.view(
            self.num_envs,
            self.trajectory_reference_filled.shape[1],
            *([1] * (contact_difference.ndim - 2)),
        )
        contact_mismatches = int(torch.sum(contact_difference & contact_mask))
        return (
            max_joint_delta,
            mean_joint_delta,
            max_joint_speed,
            mean_joint_speed,
            contact_mismatches,
        )

    def _replace_invalid_trajectories(
        self,
        failed_env_ids: torch.Tensor,
        valid_env_ids: torch.Tensor,
    ) -> None:
        """Copy complete source-motion/augmentation assignments from valid environments."""
        source_indices = torch.randint(
            0,
            valid_env_ids.numel(),
            (failed_env_ids.numel(),),
            device=self.device,
        )
        source_env_ids = valid_env_ids[source_indices]
        self.motion_ids[failed_env_ids] = self.motion_ids[source_env_ids]
        self.trajectory_global_rotation_quat[failed_env_ids] = (
            self.trajectory_global_rotation_quat[source_env_ids]
        )
        self.trajectory_global_translation[failed_env_ids] = self.trajectory_global_translation[
            source_env_ids
        ]
        self.trajectory_global_rotation_center[failed_env_ids] = (
            self.trajectory_global_rotation_center[source_env_ids]
        )
        self.trajectory_rotation_quat[failed_env_ids] = self.trajectory_rotation_quat[source_env_ids]
        self.trajectory_translation[failed_env_ids] = self.trajectory_translation[source_env_ids]
        self.trajectory_rotation_center[failed_env_ids] = self.trajectory_rotation_center[source_env_ids]
        self.trajectory_root_rotation_quat[failed_env_ids] = self.trajectory_root_rotation_quat[
            source_env_ids
        ]
        self.trajectory_root_translation[failed_env_ids] = self.trajectory_root_translation[
            source_env_ids
        ]
        self.trajectory_root_rotation_center[failed_env_ids] = self.trajectory_root_rotation_center[
            source_env_ids
        ]
        self.trajectory_ankle_rotation_quat[failed_env_ids] = self.trajectory_ankle_rotation_quat[
            source_env_ids
        ]
        self.trajectory_ankle_translation[failed_env_ids] = self.trajectory_ankle_translation[
            source_env_ids
        ]
        self.trajectory_ankle_rotation_center[failed_env_ids] = self.trajectory_ankle_rotation_center[
            source_env_ids
        ]
        self.trajectory_original_reference_mask[failed_env_ids] = (
            self.trajectory_original_reference_mask[source_env_ids]
        )
        self.trajectory_end_steps[failed_env_ids] = self.trajectory_end_steps[source_env_ids]
        self.trajectory_joint_pos[failed_env_ids] = self.trajectory_joint_pos[source_env_ids]
        self.trajectory_body_pos[failed_env_ids] = self.trajectory_body_pos[source_env_ids]
        self.trajectory_body_quat[failed_env_ids] = self.trajectory_body_quat[source_env_ids]
        self.trajectory_contact[failed_env_ids] = self.trajectory_contact[source_env_ids]
        if self.trajectory_reference_filled is None:
            raise RuntimeError("Trajectory validation reference buffers were not initialized")
        self.trajectory_reference_filled[failed_env_ids] = self.trajectory_reference_filled[
            source_env_ids
        ]
        self.trajectory_randomization_initialized[failed_env_ids] = True

    def _update_trajectory_visualization_if_ready(self) -> None:
        if (
            self.motion_cfg.use_vis_traj
            and torch.all(self.trajectory_randomization_initialized)
            and getattr(self, "_traj_visualizer", None) is not None
        ):
            self._update_trajectory_visualization()

    def update_metrics(self):
        """Update the metrics. After action, before step() is called."""
        self.metrics["motion/error_ref_pos"] = torch.norm(self.ref_pos_w - self.robot_ref_pos_w, dim=-1)
        self.metrics["motion/error_ref_rot"] = quat_error_magnitude_xyzw(
            self.ref_quat_w, self.robot_ref_quat_w
        )
        self.metrics["motion/error_ref_lin_vel"] = torch.norm(self.ref_lin_vel_w - self.robot_ref_lin_vel_w, dim=-1)
        self.metrics["motion/error_ref_ang_vel"] = torch.norm(self.ref_ang_vel_w - self.robot_ref_ang_vel_w, dim=-1)

        self.metrics["motion/error_body_pos"] = torch.norm(
            self.body_pos_relative_w - self.robot_body_pos_w, dim=-1
        ).mean(dim=-1)

        self.metrics["motion/error_body_rot"] = quat_error_magnitude_xyzw(
            self.body_quat_relative_w, self.robot_body_quat_w
        ).mean(dim=-1)

        self.metrics["motion/error_body_lin_vel"] = torch.norm(
            self.body_lin_vel_w - self.robot_body_lin_vel_w, dim=-1
        ).mean(dim=-1)
        self.metrics["motion/error_body_ang_vel"] = torch.norm(
            self.body_ang_vel_w - self.robot_body_ang_vel_w, dim=-1
        ).mean(dim=-1)

        self.metrics["motion/error_joint_pos"] = torch.norm(self.joint_pos - self.robot_joint_pos, dim=-1)
        self.metrics["motion/error_joint_vel"] = torch.norm(self.joint_vel - self.robot_joint_vel, dim=-1)

        if self.motion_cfg.use_adaptive_timesteps_sampler:
            self.adaptive_timesteps_sampler.get_stats()
            self.metrics["motion/adaptive_timesteps_sampler_entropy"] = self.adaptive_timesteps_sampler.metrics[
                "sampling_entropy"
            ]
            self.metrics["motion/adaptive_timesteps_sampler_top1_prob"] = self.adaptive_timesteps_sampler.metrics[
                "sampling_top1_prob"
            ]
            self.metrics["motion/adaptive_timesteps_sampler_top1_bin"] = self.adaptive_timesteps_sampler.metrics[
                "sampling_top1_bin"
            ]

    #########################################################################################
    ## Internal helpers
    #########################################################################################
    def _maybe_add_default_pose_transition(self, *, prepend: bool) -> None:
        """Shared path for optionally inserting default-pose interpolation before/after the clip."""
        enabled = self.motion_cfg.enable_default_pose_prepend if prepend else self.motion_cfg.enable_default_pose_append
        if not enabled:
            return

        duration = (
            self.motion_cfg.default_pose_prepend_duration_s
            if prepend
            else self.motion_cfg.default_pose_append_duration_s
        )
        if duration <= 0.0:
            return

        num_steps = round(duration / self._env.dt)
        if num_steps <= 1:
            logger.warning(
                "Default pose {} duration {}s is too short for dt {}; skipping augmentation.",
                "prepend" if prepend else "append",
                duration,
                self._env.dt,
            )
            return

        default_state = self._build_default_pose_state(use_motion_end=not prepend)

        action = "prepend" if prepend else "append"
        log_str = f"{action} {num_steps} interpolated frames ({duration}s) from default pose to motion"
        try:
            self._add_transition_to_motion(default_state, num_steps, prepend=prepend)
            logger.info(log_str)
        except Exception as exc:
            logger.error(f"Failed to {action} default pose transition: {exc}")
            raise RuntimeError(
                f"Critical error during motion interpolation setup: {exc}\n"
                "This indicates a mismatch in tensor dimensions during interpolation. "
                "Please check that the motion file and robot configuration are compatible."
            ) from exc

    def _build_default_pose_state(self, use_motion_end: bool = False) -> dict[str, torch.Tensor]:
        """Build the state dict representing the robot's default standing pose.

        By default, anchor root pos/yaw to the motion start; when use_motion_end is True, anchor to motion end.
        """
        init_state = self._env.robot_config.init_state
        joint_pos = self._env.default_dof_pos_base.squeeze(0).to(self.device)
        joint_vel = torch.zeros_like(joint_pos)

        init_root_quat = torch.tensor(init_state.rot, dtype=torch.float32, device=self.device).unsqueeze(0)
        init_roll, init_pitch, _ = get_euler_xyz(init_root_quat, w_last=True)

        motion_idx = -1 if use_motion_end else 0

        # Assume the pelvis is the first in robot_body_names
        motion_root_pos = self.motion.body_pos_w[motion_idx, 0].to(self.device)
        motion_root_quat = self.motion.body_quat_w[motion_idx, 0].to(self.device).unsqueeze(0)
        _, _, motion_yaw = get_euler_xyz(motion_root_quat, w_last=True)

        # Keep z from init config but adopt the clip's x,y at the chosen anchor frame.
        default_root_pos = torch.tensor(
            [motion_root_pos[0], motion_root_pos[1], init_state.pos[2]],
            dtype=torch.float32,
            device=self.device,
        ).unsqueeze(0)
        # Keep roll/pitch from init config but adopt the clip's yaw at the chosen anchor frame.
        default_root_quat = quat_from_euler_xyz(
            init_roll.squeeze(0),
            init_pitch.squeeze(0),
            motion_yaw.squeeze(0),
        )
        default_root_lin_vel = torch.tensor(init_state.lin_vel, dtype=torch.float32, device=self.device)
        default_root_ang_vel = torch.tensor(init_state.ang_vel, dtype=torch.float32, device=self.device)

        body_states = self._capture_body_states(
            joint_pos,
            joint_vel,
            default_root_pos,
            default_root_quat,
            default_root_lin_vel,
            default_root_ang_vel,
        )

        default_body_pos = self._map_robot_bodies_to_motion_order(body_states["pos"])
        default_body_quat = self._map_robot_bodies_to_motion_order(body_states["quat"])
        default_body_lin_vel = self._map_robot_bodies_to_motion_order(body_states["lin_vel"])
        default_body_ang_vel = self._map_robot_bodies_to_motion_order(body_states["ang_vel"])

        if self.motion.has_object:
            object_pos = self.motion._object_pos_w[motion_idx].to(self.device)
            object_quat = self.motion._object_quat_w[motion_idx].to(self.device)
            object_lin_vel = self.motion._object_lin_vel_w[motion_idx].to(self.device)
        else:
            object_pos = torch.zeros(0, 3, device=self.device, dtype=torch.float32)
            object_quat = torch.zeros(0, 4, device=self.device, dtype=torch.float32)
            object_lin_vel = torch.zeros(0, 3, device=self.device, dtype=torch.float32)

        return {
            "joint_pos": joint_pos.clone(),
            "joint_vel": joint_vel,
            "root_pos": default_root_pos,
            "root_quat": default_root_quat,
            "root_lin_vel": default_root_lin_vel,
            "root_ang_vel": default_root_ang_vel,
            "body_pos": default_body_pos,
            "body_quat": default_body_quat,
            "body_lin_vel": default_body_lin_vel,
            "body_ang_vel": default_body_ang_vel,
            "object_pos": object_pos,
            "object_quat": object_quat,
            "object_lin_vel": object_lin_vel,
        }

    def _add_transition_to_motion(self, default_state: dict[str, torch.Tensor], num_steps: int, prepend: bool) -> None:
        """Add interpolated frames either before or after the motion data."""
        assert self._body_indexes_in_motion is not None
        assert self._joint_indexes_in_motion is not None

        if num_steps <= 0:
            return

        device = self.device
        dtype = self.motion._joint_pos.dtype

        default_motion_state = self._default_motion_state(default_state, dtype=dtype, device=device)
        motion_state = self._motion_state(0 if prepend else -1, dtype=dtype, device=device)

        start_state = default_motion_state if prepend else motion_state
        target_state = motion_state if prepend else default_motion_state
        drop_first, drop_last = (False, True) if prepend else (True, False)

        self._build_and_apply_transition(
            start_state=start_state,
            target_state=target_state,
            num_steps=num_steps,
            prepend=prepend,
            drop_first=drop_first,
            drop_last=drop_last,
            dtype=dtype,
            device=device,
        )

    def _slerp_quat_sequence(self, start: torch.Tensor, end: torch.Tensor, alphas: torch.Tensor) -> torch.Tensor:
        """Spherically interpolate quaternions across multiple time steps."""
        if alphas.numel() == 0:
            return start.new_zeros((0,) + start.shape)

        num_steps = alphas.shape[0]
        start_expand = start.unsqueeze(0).expand(num_steps, -1, -1)
        end_expand = end.unsqueeze(0).expand(num_steps, -1, -1)
        alpha_flat = alphas.repeat_interleave(start.shape[0]).unsqueeze(-1)
        blended = slerp(
            start_expand.reshape(-1, 4),
            end_expand.reshape(-1, 4),
            alpha_flat,
        )
        return blended.view(num_steps, start.shape[0], 4)

    def _capture_body_states(
        self,
        joint_pos: torch.Tensor,
        joint_vel: torch.Tensor,
        root_pos: torch.Tensor,
        root_quat: torch.Tensor,
        root_lin_vel: torch.Tensor,
        root_ang_vel: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        """Capture body states by temporarily setting the robot state in the simulator."""
        simulator = self._env.simulator
        assert simulator.get_simulator_type() == SimulatorType.ISAACSIM, (
            "Default-pose interpolation only supports IsaacSim; IsaacGym write_state_updates does not run FK."
        )
        env_id = 0
        env_origin = simulator.scene.env_origins[env_id].to(self.device)

        root_backup = simulator.robot_root_states[env_id].clone()
        dof_pos_backup = simulator.dof_pos[env_id].clone()
        dof_vel_backup = simulator.dof_vel[env_id].clone()

        try:
            simulator.robot_root_states[env_id, :3] = root_pos + env_origin
            simulator.robot_root_states[env_id, 3:7] = root_quat
            simulator.robot_root_states[env_id, 7:10] = root_lin_vel
            simulator.robot_root_states[env_id, 10:13] = root_ang_vel
            simulator.dof_pos[env_id] = joint_pos
            simulator.dof_vel[env_id] = joint_vel

            simulator.set_actor_root_state_tensor_robots()
            simulator.set_dof_state_tensor_robots()
            simulator.write_state_updates()
            simulator.refresh_sim_tensors()

            body_pos = (simulator._rigid_body_pos[env_id] - env_origin).clone()
            body_quat = simulator._rigid_body_rot[env_id].clone()
            body_lin_vel = simulator._rigid_body_vel[env_id].clone()
            body_ang_vel = simulator._rigid_body_ang_vel[env_id].clone()
        finally:
            simulator.robot_root_states[env_id] = root_backup
            simulator.dof_pos[env_id] = dof_pos_backup
            simulator.dof_vel[env_id] = dof_vel_backup
            simulator.set_actor_root_state_tensor_robots()
            simulator.set_dof_state_tensor_robots()
            simulator.write_state_updates()
            simulator.refresh_sim_tensors()

        return {
            "pos": body_pos,
            "quat": body_quat,
            "lin_vel": body_lin_vel,
            "ang_vel": body_ang_vel,
        }

    def _map_robot_bodies_to_motion_order(self, robot_tensor: torch.Tensor) -> torch.Tensor:
        """Map robot body tensor to motion data order using body indexes."""
        assert self._body_indexes_in_motion is not None
        num_motion_bodies = self.motion._body_pos_w.shape[1]
        motion_shape = (num_motion_bodies,) + robot_tensor.shape[1:]
        motion_tensor = torch.zeros(motion_shape, device=robot_tensor.device, dtype=robot_tensor.dtype)
        motion_tensor[self._body_indexes_in_motion] = robot_tensor
        return motion_tensor

    def _map_robot_joints_to_motion_order(
        self, robot_tensor: torch.Tensor, num_motion_joints: int | None = None
    ) -> torch.Tensor:
        """Map robot joint tensor to motion data order using joint indexes."""
        assert self._joint_indexes_in_motion is not None
        if num_motion_joints is None:
            num_motion_joints = self.motion._joint_pos.shape[1]
        motion_shape = robot_tensor.shape[:-1] + (num_motion_joints,)
        motion_tensor = torch.zeros(motion_shape, device=robot_tensor.device, dtype=robot_tensor.dtype)
        motion_tensor[..., self._joint_indexes_in_motion] = robot_tensor
        return motion_tensor

    def _motion_state(self, idx: int, dtype: torch.dtype, device: torch.device) -> dict[str, torch.Tensor]:
        """Slice motion tensors at a given index into a state dict."""
        state = {
            "joint_pos": self.motion._joint_pos[idx].to(device=device, dtype=dtype),
            "joint_vel": self.motion._joint_vel[idx].to(device=device, dtype=dtype),
            "body_pos": self.motion._body_pos_w[idx].to(device=device, dtype=dtype),
            "body_quat": self.motion._body_quat_w[idx].to(device=device, dtype=dtype),
            "body_lin_vel": self.motion._body_lin_vel_w[idx].to(device=device, dtype=dtype),
            "body_ang_vel": self.motion._body_ang_vel_w[idx].to(device=device, dtype=dtype),
        }
        if self.motion.has_object:
            state["object_pos"] = self.motion._object_pos_w[idx].to(device=device, dtype=dtype)
            state["object_quat"] = self.motion._object_quat_w[idx].to(device=device, dtype=dtype)
            state["object_lin_vel"] = self.motion._object_lin_vel_w[idx].to(device=device, dtype=dtype)
        return state

    def _default_motion_state(
        self, default_state: dict[str, torch.Tensor], dtype: torch.dtype, device: torch.device
    ) -> dict[str, torch.Tensor]:
        """Map default robot-state tensors into motion order for interpolation."""
        state = {
            "joint_pos": self._map_robot_joints_to_motion_order(
                default_state["joint_pos"].to(device=device, dtype=dtype),
                num_motion_joints=self.motion._joint_pos.shape[1],
            ),
            "joint_vel": self._map_robot_joints_to_motion_order(
                default_state["joint_vel"].to(device=device, dtype=dtype),
                num_motion_joints=self.motion._joint_vel.shape[1],
            ),
            "body_pos": default_state["body_pos"].to(device=device, dtype=dtype),
            "body_quat": default_state["body_quat"].to(device=device, dtype=dtype),
            "body_lin_vel": default_state["body_lin_vel"].to(device=device, dtype=dtype),
            "body_ang_vel": default_state["body_ang_vel"].to(device=device, dtype=dtype),
        }
        if self.motion.has_object:
            state["object_pos"] = default_state["object_pos"].to(device=device, dtype=dtype)
            state["object_quat"] = default_state["object_quat"].to(device=device, dtype=dtype)
            state["object_lin_vel"] = default_state["object_lin_vel"].to(device=device, dtype=dtype)
        return state

    def _build_transition_segments(
        self,
        start: dict[str, torch.Tensor],
        target: dict[str, torch.Tensor],
        alphas: torch.Tensor,
        alphas_joint: torch.Tensor,
        alphas_body: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        """Linearly/spherically interpolate between start and target states."""

        def _lerp(a: torch.Tensor, b: torch.Tensor, view: torch.Tensor) -> torch.Tensor:
            return a.unsqueeze(0) + view * (b - a).unsqueeze(0)

        segments = {
            "joint_pos": _lerp(start["joint_pos"], target["joint_pos"], alphas_joint),
            "joint_vel": _lerp(start["joint_vel"], target["joint_vel"], alphas_joint),
            "body_pos": _lerp(start["body_pos"], target["body_pos"], alphas_body),
            "body_lin_vel": _lerp(start["body_lin_vel"], target["body_lin_vel"], alphas_body),
            "body_ang_vel": _lerp(start["body_ang_vel"], target["body_ang_vel"], alphas_body),
            "body_quat": self._slerp_quat_sequence(start["body_quat"], target["body_quat"], alphas),
        }

        if self.motion.has_object:
            segments["object_pos"] = _lerp(start["object_pos"], target["object_pos"], alphas_joint)
            segments["object_lin_vel"] = _lerp(start["object_lin_vel"], target["object_lin_vel"], alphas_joint)
            segments["object_quat"] = self._slerp_quat_sequence(
                start["object_quat"].unsqueeze(0), target["object_quat"].unsqueeze(0), alphas
            ).squeeze(1)

        return segments

    def _apply_transition_segments(self, segments: dict[str, torch.Tensor], prepend: bool) -> None:
        """Splice interpolated segments into motion data, either prepending or appending."""
        self.motion = self.motion.extend_with_segments(segments, prepend=prepend)

    def _build_and_apply_transition(
        self,
        start_state: dict[str, torch.Tensor],
        target_state: dict[str, torch.Tensor],
        num_steps: int,
        prepend: bool,
        drop_first: bool,
        drop_last: bool,
        dtype: torch.dtype,
        device: torch.device,
    ) -> None:
        """Shared interpolation path for prepend/append transitions."""
        if num_steps <= 0:
            return

        alphas = torch.linspace(0.0, 1.0, steps=num_steps + 1, device=device, dtype=dtype)
        if drop_first:
            alphas = alphas[1:]
        if drop_last:
            alphas = alphas[:-1]
        if alphas.numel() == 0:
            return

        alphas_joint = alphas.view(num_steps, 1)
        alphas_body = alphas.view(num_steps, 1, 1)

        segments = self._build_transition_segments(start_state, target_state, alphas, alphas_joint, alphas_body)
        self._apply_transition_segments(segments, prepend=prepend)

    def _visualize_trajectories(self):
        if getattr(self, "_traj_visualizer", None) is not None:
            return

        import isaaclab.sim as sim_utils
        from isaaclab.markers import VisualizationMarkers
        from isaaclab.markers import VisualizationMarkersCfg

        trajectory_bodies = (
            "left_wrist_yaw_link",
            "right_wrist_yaw_link",
            "left_ankle_roll_link",
            "right_ankle_roll_link",
        )
        robot_body_names = self._env.simulator._body_list  # type: ignore[attr-defined]
        missing_bodies = [name for name in trajectory_bodies if name not in robot_body_names]
        if missing_bodies:
            logger.warning("Skipping trajectory visualization; missing robot bodies: {}", missing_bodies)
            self._traj_visualizer = None
            return

        traj_marker_cfg = VisualizationMarkersCfg(
            prim_path="/Visuals/ReferenceTrajectories",
            markers={
                "hand": sim_utils.SphereCfg(
                    radius=0.008,
                    visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(1.0, 1.0, 0.0)),
                ),
                "ankle": sim_utils.SphereCfg(
                    radius=0.008,
                    visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.0, 1.0, 0.0)),
                ),
            },
        )
        self._traj_visualizer = VisualizationMarkers(traj_marker_cfg)
        self._trajectory_visualization_body_indices = torch.tensor(
            [robot_body_names.index(name) for name in trajectory_bodies],
            dtype=torch.long,
            device=self.device,
        )
        self._update_trajectory_visualization()

    def _update_trajectory_visualization(self) -> None:
        if getattr(self, "_traj_visualizer", None) is None:
            return
        if self._has_validated_trajectory_reference:
            tracked_indices = torch.cat(
                (
                    self._trajectory_wrist_tracked_indices,
                    self._trajectory_ankle_tracked_indices,
                )
            )
            traj_pos_w = self.trajectory_body_pos[:, :, tracked_indices]
            traj_pos_w = (
                traj_pos_w
                + self._env.simulator.scene.env_origins[:, None, None, :]
            )
            lengths = (
                self.motion.motion_end_idx[self.motion_ids]
                - self.motion.motion_start_idx[self.motion_ids]
            )
            frame_ids = torch.arange(
                traj_pos_w.shape[1],
                device=self.device,
            )
            frame_mask = frame_ids.unsqueeze(0) < lengths.unsqueeze(1)
            traj_pos_w = traj_pos_w[frame_mask]
            marker_indices = torch.tensor(
                [0, 0, 1, 1],
                dtype=torch.long,
                device=self.device,
            ).repeat(traj_pos_w.shape[0])
            self._traj_visualizer.visualize(
                traj_pos_w.reshape(-1, 3),
                marker_indices=marker_indices,
            )
            return
        source_traj_pos = self.motion.body_pos_w[:, self._trajectory_visualization_body_indices]
        traj_pos_w = source_traj_pos.unsqueeze(0).expand(self.num_envs, -1, -1, -1)
        traj_pos_w = traj_pos_w.clone()
        traj_pos_w[:, :, :2] = self._transform_trajectory_positions(traj_pos_w[:, :, :2])
        traj_pos_w[:, :, 2:] = self._transform_ankle_positions(traj_pos_w[:, :, 2:])
        traj_pos_w = traj_pos_w + self._env.simulator.scene.env_origins[:, None, None, :]
        positions = [traj_pos_w.reshape(-1, 3)]
        marker_indices = [
            torch.tensor([0, 0, 1, 1], device=self.device).repeat(
                self.num_envs * self.motion.time_step_total
            )
        ]

        self._traj_visualizer.visualize(
            torch.cat(positions, dim=0),
            marker_indices=torch.cat(marker_indices, dim=0),
        )

    def _ensure_index_tensor(self, env_ids: torch.Tensor | None) -> torch.Tensor:
        if env_ids is None:
            return torch.arange(self.num_envs, device=self.device, dtype=torch.long)
        if isinstance(env_ids, torch.Tensor):
            return env_ids.to(device=self.device, dtype=torch.long)
        return torch.as_tensor(env_ids, device=self.device, dtype=torch.long)

    def _get_index_of_a_in_b(self, a_names: List[str], b_names: List[str], device: str = "cpu") -> torch.Tensor:
        indexes = []
        for name in a_names:
            assert name in b_names, f"The specified name ({name}) doesn't exist: {b_names}"
            indexes.append(b_names.index(name))
        return torch.tensor(indexes, dtype=torch.long, device=device)
