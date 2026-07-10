from __future__ import annotations

import torch


def augment_rotation(quat: torch.Tensor, jitter_std: float) -> torch.Tensor:
    """Apply a small random axis-angle rotation to wxyz quaternions."""
    if jitter_std <= 0.0:
        return quat
    original_shape = quat.shape
    flat_quat = quat.reshape(-1, 4)
    angles = torch.randn(flat_quat.shape[0], device=quat.device, dtype=quat.dtype) * jitter_std
    axes = torch.randn(flat_quat.shape[0], 3, device=quat.device, dtype=quat.dtype)
    axes = axes / axes.norm(dim=-1, keepdim=True).clamp_min(1e-8)
    half_angles = angles * 0.5
    noise = torch.cat((torch.cos(half_angles)[:, None], torch.sin(half_angles)[:, None] * axes), dim=-1)
    w1, xyz1 = noise[:, :1], noise[:, 1:]
    w2, xyz2 = flat_quat[:, :1], flat_quat[:, 1:]
    result = torch.cat((w1 * w2 - (xyz1 * xyz2).sum(-1, keepdim=True),
                        w1 * xyz2 + w2 * xyz1 + torch.cross(xyz1, xyz2, dim=-1)), dim=-1)
    return (result / result.norm(dim=-1, keepdim=True).clamp_min(1e-8)).reshape(original_shape)
