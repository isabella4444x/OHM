"""Point cloud encoder utilities.

Sampling strategies, neighborhood queries, and other shared functions.
"""

import torch
import torch.nn as nn
from typing import Tuple, Optional

try:
    from pointnet2_ops import pointnet2_utils
    HAS_POINTNET2_OPS = True
except ImportError:
    pointnet2_utils = None
    HAS_POINTNET2_OPS = False


def square_distance(src: torch.Tensor, dst: torch.Tensor) -> torch.Tensor:
    """Calculate squared Euclidean distance between each pair of points.
    
    Args:
        src: Source points [B, N, C]
        dst: Target points [B, M, C]
    
    Returns:
        Squared distances [B, N, M]
    """
    B, N, _ = src.shape
    _, M, _ = dst.shape
    dist = -2 * torch.matmul(src, dst.permute(0, 2, 1))
    dist += torch.sum(src ** 2, -1).view(B, N, 1)
    dist += torch.sum(dst ** 2, -1).view(B, 1, M)
    return dist


def index_points(points: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
    """Index points by given indices.
    
    Args:
        points: Input points [B, N, C]
        idx: Sample indices [B, S] or [B, S, K]
    
    Returns:
        Indexed points [B, S, C] or [B, S, K, C]
    """
    device = points.device
    B = points.shape[0]
    view_shape = list(idx.shape)
    view_shape[1:] = [1] * (len(view_shape) - 1)
    repeat_shape = list(idx.shape)
    repeat_shape[0] = 1
    batch_indices = torch.arange(B, dtype=torch.long, device=device).view(view_shape).repeat(repeat_shape)
    new_points = points[batch_indices, idx, :]
    return new_points


def knn_query(nsample: int, xyz: torch.Tensor, new_xyz: torch.Tensor) -> torch.Tensor:
    """K-Nearest Neighbors query.
    
    Args:
        nsample: Number of neighbors to find
        xyz: All points [B, N, C]
        new_xyz: Query points [B, S, C]
    
    Returns:
        Neighbor indices [B, S, nsample]
    """
    if xyz.shape[1] == 0:
        raise ValueError("Cannot query neighbors from an empty point cloud")
    sqrdists = square_distance(new_xyz, xyz)
    _, group_idx = torch.topk(
        sqrdists, min(int(nsample), xyz.shape[1]), dim=-1, largest=False, sorted=False
    )
    return group_idx


def downsample_points(
    xyz: torch.Tensor, 
    npoint: int, 
    method: str = "fps"
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Downsample point cloud using specified method.
    
    Args:
        xyz: Input points [B, N, 3]
        npoint: Number of points to sample
        method: Sampling method - "fps" (farthest point sampling) or "random"
    
    Returns:
        sampled_xyz: Sampled points [B, npoint, 3]
        idx: Sample indices [B, npoint]
    """
    B, N, C = xyz.shape
    device = xyz.device
    
    if npoint >= N:
        # No need to downsample
        idx = torch.arange(N, device=device).unsqueeze(0).expand(B, -1)
        return xyz, idx
    
    if method == "fps":
        if HAS_POINTNET2_OPS:
            if not xyz.is_cuda:
                raise RuntimeError(
                    "pointnet2_ops FPS is CUDA-only; move the encoder/input to CUDA "
                    "or use sampling_method='random' for a CPU smoke test."
                )
            fps_idx = pointnet2_utils.furthest_point_sample(xyz.contiguous(), npoint)
            sampled_xyz = pointnet2_utils.gather_operation(
                xyz.transpose(1, 2).contiguous(), fps_idx
            ).transpose(1, 2).contiguous()
            return sampled_xyz, fps_idx
        from pytorch3d.ops import sample_farthest_points
        sampled_xyz, idx = sample_farthest_points(xyz, K=npoint)
        return sampled_xyz, idx
    elif method == "random":
        # Random sampling - same indices for all batches for efficiency
        idx = torch.randperm(N, device=device)[:npoint]
        idx = idx.unsqueeze(0).expand(B, -1)
        sampled_xyz = index_points(xyz, idx)
        return sampled_xyz, idx
    else:
        raise ValueError(f"Unknown sampling method: {method}")


def sample_and_group(
    npoint: int,
    nsample: int,
    xyz: torch.Tensor,
    points: Optional[torch.Tensor],
    sampling_method: str = "fps"
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Sample points and group neighbors.
    
    Args:
        npoint: Number of centroids to sample
        nsample: Number of neighbors per centroid
        xyz: Input point positions [B, N, 3]
        points: Input point features [B, N, D] or None
        sampling_method: "fps" or "random"
    
    Returns:
        new_xyz: Sampled centroid positions [B, npoint, 3]
        new_points: Grouped features [B, npoint, nsample, 3+D]
    """
    B, N, C = xyz.shape
    
    # Downsample to get centroids
    new_xyz, _ = downsample_points(xyz, npoint, method=sampling_method)
    
    # Query neighbors using KNN
    idx = knn_query(nsample, xyz, new_xyz)  # [B, npoint, nsample]
    grouped_xyz = index_points(xyz, idx)  # [B, npoint, nsample, 3]
    
    # Normalize coordinates relative to centroid
    grouped_xyz_norm = grouped_xyz - new_xyz.unsqueeze(2)  # [B, npoint, nsample, 3]
    
    if points is not None:
        grouped_points = index_points(points, idx)  # [B, npoint, nsample, D]
        new_points = torch.cat([grouped_xyz_norm, grouped_points], dim=-1)
    else:
        new_points = grouped_xyz_norm
    
    return new_xyz, new_points


def sample_and_group_all(
    xyz: torch.Tensor,
    points: Optional[torch.Tensor]
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Group all points into a single group (for global aggregation).
    
    Args:
        xyz: Input point positions [B, N, 3]
        points: Input point features [B, N, D] or None
    
    Returns:
        new_xyz: Zero centroid [B, 1, 3]
        new_points: All points grouped [B, 1, N, 3+D]
    """
    B, N, C = xyz.shape
    device = xyz.device
    
    new_xyz = torch.zeros(B, 1, C, device=device, dtype=xyz.dtype)
    grouped_xyz = xyz.unsqueeze(1)  # [B, 1, N, 3]
    
    if points is not None:
        new_points = torch.cat([grouped_xyz, points.unsqueeze(1)], dim=-1)
    else:
        new_points = grouped_xyz
    
    return new_xyz, new_points
