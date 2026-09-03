"""Shared depth preprocessing for offline data and online student inputs."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import torch
import torch.nn.functional as F


DEFAULT_DEPTH_SIZE = (18, 32)
DEFAULT_DEPTH_CROP = (2, 2, 2, 2)
DEFAULT_DEPTH_NORMALIZATION_MAX_M = 2.0


def preprocess_depth_tensor(
    depth: torch.Tensor,
    *,
    valid_mask: torch.Tensor | None = None,
    normalization_max_m: float = DEFAULT_DEPTH_NORMALIZATION_MAX_M,
    output_size: Sequence[int] = DEFAULT_DEPTH_SIZE,
    crop: Sequence[int] = DEFAULT_DEPTH_CROP,
) -> torch.Tensor:
    """Clip, normalize, crop and resize metric depth to [B, 1, H, W].

    This follows InstinctLab's perceptive-shadowing order: normalize metric
    depth to [0, 1], crop (up, down, left, right), then bilinear resize.
    Invalid ray misses are represented as maximum range. If valid_mask is
    supplied, zero-valued stochastic dropout on otherwise valid rays remains
    zero instead of being mistaken for a ray miss.
    """
    if normalization_max_m <= 0:
        raise ValueError("normalization_max_m must be positive")
    if depth.ndim == 4 and depth.shape[-1] == 1:
        depth = depth.squeeze(-1)
    elif depth.ndim == 4 and depth.shape[1] == 1:
        depth = depth.squeeze(1)
    if depth.ndim == 2:
        depth = depth.unsqueeze(0)
    if depth.ndim != 3:
        raise ValueError(f"depth must be [B,H,W], [B,H,W,1], or [B,1,H,W], got {tuple(depth.shape)}")

    depth = depth.float()
    if valid_mask is not None:
        if valid_mask.ndim == 4 and valid_mask.shape[-1] == 1:
            valid_mask = valid_mask.squeeze(-1)
        elif valid_mask.ndim == 4 and valid_mask.shape[1] == 1:
            valid_mask = valid_mask.squeeze(1)
        if valid_mask.shape != depth.shape:
            raise ValueError(
                f"valid_mask shape {tuple(valid_mask.shape)} does not match depth {tuple(depth.shape)}"
            )
        valid = valid_mask.bool() & torch.isfinite(depth)
    else:
        valid = torch.isfinite(depth) & (depth > 0.0)

    far = torch.full_like(depth, float(normalization_max_m))
    depth = torch.where(valid, depth, far).clamp(0.0, float(normalization_max_m))
    depth = depth / float(normalization_max_m)

    if len(crop) != 4:
        raise ValueError("crop must contain (up, down, left, right)")
    up, down, left, right = (int(value) for value in crop)
    height, width = depth.shape[-2:]
    if min(up, down, left, right) < 0 or up + down >= height or left + right >= width:
        raise ValueError(f"Invalid crop={tuple(crop)} for depth shape {(height, width)}")
    depth = depth[:, up : height - down, left : width - right].unsqueeze(1)

    if len(output_size) != 2 or min(int(value) for value in output_size) <= 0:
        raise ValueError("output_size must contain two positive integers")
    return F.interpolate(
        depth,
        size=(int(output_size[0]), int(output_size[1])),
        mode="bilinear",
        align_corners=False,
    )


def preprocess_depth_numpy(
    depth: np.ndarray,
    *,
    valid_mask: np.ndarray | None = None,
    normalization_max_m: float = DEFAULT_DEPTH_NORMALIZATION_MAX_M,
    output_size: Sequence[int] = DEFAULT_DEPTH_SIZE,
    crop: Sequence[int] = DEFAULT_DEPTH_CROP,
) -> np.ndarray:
    """NumPy wrapper returning float32 [T, 1, H, W]."""
    tensor = preprocess_depth_tensor(
        torch.from_numpy(np.asarray(depth)),
        valid_mask=(
            None
            if valid_mask is None
            else torch.from_numpy(np.asarray(valid_mask))
        ),
        normalization_max_m=normalization_max_m,
        output_size=output_size,
        crop=crop,
    )
    return tensor.cpu().numpy().astype(np.float32, copy=False)
