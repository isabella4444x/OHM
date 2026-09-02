"""PointNet++ SSG encoder using CUDA-accelerated pointnet2_ops.

This variant mirrors the official Pointnet2_PyTorch SSG set abstraction stack
and produces a global embedding. It requires the pointnet2_ops extension to be
built from `ref/Pointnet2_PyTorch/pointnet2_ops_lib`.
"""

import logging
from typing import Tuple

import torch
import torch.nn as nn

from pointnet2_ops.pointnet2_modules import PointnetSAModule

logger = logging.getLogger(__name__)


class PointNet2SSGCudaEncoder(nn.Module):
    """Hierarchical PointNet++ encoder (SSG) backed by CUDA ops."""

    def __init__(
        self,
        in_channels: int = 3,
        out_channels: int = 256,
        use_bn: bool = True,
        use_xyz: bool = True,
        npoints: Tuple[int, ...] = (512, 128, None),
        radii: Tuple[float, ...] = (0.2, 0.4, None),
        nsamples: Tuple[int, ...] = (64, 64, None),
        sa_mlps: Tuple[Tuple[int, ...], ...] = (
            (64, 64, 128),
            (128, 128, 256),
            (256, 512, 1024),
        ),
        **kwargs,
    ):
        super().__init__()

        assert len(npoints) == len(radii) == len(nsamples) == len(sa_mlps), (
            "npoints, radii, nsamples, sa_mlps must have the same length"
        )

        logger.info(
            "[PointNet2SSGCudaEncoder] in_channels=%s out_channels=%s npoints=%s radii=%s nsamples=%s",
            in_channels,
            out_channels,
            npoints,
            radii,
            nsamples,
        )

        extra_feat_dim = in_channels - 3  # features excluding xyz
        last_channel = extra_feat_dim

        self.sa_layers = nn.ModuleList()
        for np, radius, ns, mlp in zip(npoints, radii, nsamples, sa_mlps):
            mlp_spec = [last_channel] + list(mlp)
            self.sa_layers.append(
                PointnetSAModule(
                    npoint=np,
                    radius=radius,
                    nsample=ns,
                    mlp=mlp_spec,
                    bn=use_bn,
                    use_xyz=use_xyz,
                )
            )
            last_channel = mlp[-1]

        self.proj = nn.Linear(last_channel, out_channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: [B, N, C] where first 3 dims are xyz and the rest are features/masks.
        Returns:
            [B, out_channels] global feature.
        """
        xyz = x[:, :, :3].contiguous()  # [B, N, 3]
        feats = x[:, :, 3:].transpose(1, 2).contiguous() if x.shape[-1] > 3 else None

        for sa in self.sa_layers:
            xyz, feats = sa(xyz, feats)  # feats: [B, D, npoint]

        global_feat = feats.squeeze(-1) if feats.dim() == 3 and feats.shape[-1] == 1 else feats.mean(dim=-1)
        return self.proj(global_feat)
