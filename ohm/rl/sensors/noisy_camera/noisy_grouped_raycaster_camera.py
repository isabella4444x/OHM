from __future__ import annotations

import torch
from collections.abc import Sequence
from typing import TYPE_CHECKING, ClassVar, Literal

import isaacsim.core.utils.stage as stage_utils
import omni.physics.tensors.impl.api as physx
from isaacsim.core.prims import XFormPrim

import isaaclab.utils.math as math_utils
from isaaclab.sensors.camera import CameraData

from ..grouped_ray_caster import GroupedRayCasterCamera
from .noisy_camera import NoisyCameraMixin

if TYPE_CHECKING:
    from .noisy_grouped_raycaster_camera_cfg import NoisyGroupedRayCasterCameraCfg


class NoisyGroupedRayCasterCamera(NoisyCameraMixin, GroupedRayCasterCamera):
    cfg: NoisyGroupedRayCasterCameraCfg

    def _initialize_rays_impl(self):
        super()._initialize_rays_impl()
        self._nominal_offset_pos = self._offset_pos.clone()
        self._nominal_offset_quat = self._offset_quat.clone()
        self.randomize_extrinsics(self._ALL_INDICES)

    def _initialize_impl(self):
        super()._initialize_impl()  # type: ignore
        self.build_noise_pipeline()
        self.build_history_buffers()

    """
    Operations
    """

    def reset(self, env_ids: Sequence[int] | None = None):
        """Reset the sensor and noise pipeline."""
        self.randomize_extrinsics(env_ids)
        super().reset(env_ids)
        self.reset_noise_pipeline(env_ids)
        self.reset_history_buffers(env_ids)

    def randomize_extrinsics(self, env_ids: Sequence[int] | torch.Tensor | None = None) -> None:
        """Resample non-accumulating camera-local mount offsets for selected envs."""
        if not hasattr(self, '_nominal_offset_pos'):
            return
        if env_ids is None:
            ids = self._ALL_INDICES
        else:
            ids = torch.as_tensor(env_ids, device=self.device, dtype=torch.long).flatten()
        if ids.numel() == 0:
            return

        nominal_pos = self._nominal_offset_pos[ids]
        nominal_quat = self._nominal_offset_quat[ids]
        if not self.cfg.extrinsics_randomization_enabled:
            self._offset_pos[ids] = nominal_pos
            self._offset_quat[ids] = nominal_quat
            return

        pos_range = torch.as_tensor(
            self.cfg.extrinsics_position_noise_range,
            device=self.device,
            dtype=nominal_pos.dtype,
        )
        rot_range = torch.as_tensor(
            self.cfg.extrinsics_rotation_noise_range,
            device=self.device,
            dtype=nominal_pos.dtype,
        )
        if pos_range.shape != (3,) or rot_range.shape != (3,):
            raise ValueError(
                'Camera extrinsic position/rotation ranges must each contain exactly 3 values'
            )
        if torch.any(pos_range < 0) or torch.any(rot_range < 0):
            raise ValueError('Camera extrinsic randomization ranges must be non-negative')

        position_delta_camera = (
            2.0 * torch.rand((ids.numel(), 3), device=self.device) - 1.0
        ) * pos_range
        rpy_delta = (
            2.0 * torch.rand((ids.numel(), 3), device=self.device) - 1.0
        ) * rot_range
        rotation_delta = math_utils.quat_from_euler_xyz(
            rpy_delta[:, 0], rpy_delta[:, 1], rpy_delta[:, 2]
        )

        # Match GR00T semantics: both perturbations live in the nominal camera
        # frame, and every reset is computed from the nominal pose (no drift).
        self._offset_pos[ids] = nominal_pos + math_utils.quat_apply(
            nominal_quat, position_delta_camera
        )
        self._offset_quat[ids] = math_utils.quat_mul(nominal_quat, rotation_delta)

    """
    Implementation
    """

    def _update_buffers_impl(self, env_ids: Sequence[int]):
        """Fills the buffers of the sensor data."""

        super()._update_buffers_impl(env_ids)
        self.apply_noise_pipeline_to_all_data_types(env_ids)
        self.update_history_buffers(env_ids)
