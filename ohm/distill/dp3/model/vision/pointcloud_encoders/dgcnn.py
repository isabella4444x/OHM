"""DGCNN point cloud encoder with dynamic graph.

Based on https://github.com/WangYueFt/dgcnn (DGCNN_cls). Uses (neighbor - center, center)
graph features, dynamic k-NN at each layer, and original-style global pooling + MLP.
"""

import logging
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

logger = logging.getLogger(__name__)


def knn(x: torch.Tensor, k: int) -> torch.Tensor:
    """K-nearest neighbors on point cloud features.

    Args:
        x: (B, num_dims, N)
        k: number of neighbors

    Returns:
        idx: (B, N, k) indices of k-NN per point
    """
    inner = -2 * torch.matmul(x.transpose(2, 1), x)
    xx = torch.sum(x ** 2, dim=1, keepdim=True)
    pairwise_distance = -xx - inner - xx.transpose(2, 1).contiguous()
    idx = pairwise_distance.topk(k=k, dim=-1)[1]
    return idx


def get_graph_feature(
    x: torch.Tensor,
    k: int,
    idx: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Edge feature: (neighbor - center, center) per point.

    Args:
        x: (B, num_dims, N)
        k: number of neighbors
        idx: optional (B, N, k) precomputed indices; if None, knn(x, k) is used

    Returns:
        (B, 2*num_dims, N, k)
    """
    batch_size, num_dims, num_points = x.size()
    x = x.view(batch_size, -1, num_points)
    if idx is None:
        idx = knn(x, k=k)
    device = x.device
    idx_base = torch.arange(0, batch_size, device=device).view(-1, 1, 1) * num_points
    idx = idx + idx_base
    idx = idx.view(-1)

    x = x.transpose(2, 1).contiguous()
    feature = x.view(batch_size * num_points, -1)[idx, :]
    feature = feature.view(batch_size, num_points, k, num_dims)
    x = x.view(batch_size, num_points, 1, num_dims).repeat(1, 1, k, 1)
    feature = torch.cat((feature - x, x), dim=3).permute(0, 3, 1, 2).contiguous()
    return feature


class DGCNNPointCloudEncoder(nn.Module):
    """DGCNN encoder: dynamic graph, (neighbor-center, center) features, global pool + MLP.

    Input [B, N, C]: first 3 dims are xyz (used for k-NN in layer 1); extra channels
    are concatenated to the first-layer graph feature (6 + feat_dim -> conv1).
    Output [B, out_channels].
    """

    def __init__(
        self,
        in_channels: int = 3,
        out_channels: int = 256,
        k: int = 20,
        emb_dims: int = 512,
        dropout: float = 0.5,
        dynamic: bool = True,
        **kwargs,
    ):
        super().__init__()
        feat_dim = max(0, in_channels - 3)
        self.k = k
        self.feat_dim = feat_dim
        self.dynamic = dynamic
        first_conv_in = 6 + feat_dim

        self.bn1 = nn.BatchNorm2d(64)
        self.bn2 = nn.BatchNorm2d(64)
        self.bn3 = nn.BatchNorm2d(128)
        self.bn4 = nn.BatchNorm2d(256)
        self.bn5 = nn.BatchNorm1d(emb_dims)
        self.bn6 = nn.BatchNorm1d(512)
        self.bn7 = nn.BatchNorm1d(256)

        self.conv1 = nn.Sequential(
            nn.Conv2d(first_conv_in, 64, kernel_size=1, bias=False),
            self.bn1,
            nn.LeakyReLU(negative_slope=0.2),
        )
        self.conv2 = nn.Sequential(
            nn.Conv2d(64 * 2, 64, kernel_size=1, bias=False),
            self.bn2,
            nn.LeakyReLU(negative_slope=0.2),
        )
        self.conv3 = nn.Sequential(
            nn.Conv2d(64 * 2, 128, kernel_size=1, bias=False),
            self.bn3,
            nn.LeakyReLU(negative_slope=0.2),
        )
        self.conv4 = nn.Sequential(
            nn.Conv2d(128 * 2, 256, kernel_size=1, bias=False),
            self.bn4,
            nn.LeakyReLU(negative_slope=0.2),
        )
        self.conv5 = nn.Sequential(
            nn.Conv1d(512, emb_dims, kernel_size=1, bias=False),
            self.bn5,
            nn.LeakyReLU(negative_slope=0.2),
        )
        self.linear1 = nn.Linear(emb_dims * 2, 512, bias=False)
        self.dp1 = nn.Dropout(p=dropout)
        self.linear2 = nn.Linear(512, 256)
        self.dp2 = nn.Dropout(p=dropout)
        self.linear3 = nn.Linear(256, out_channels)

        logger.info(
            f"[DGCNNPointCloudEncoder] in_channels: {in_channels}, out_channels: {out_channels}, "
            f"k: {k}, emb_dims: {emb_dims}, feat_dim: {feat_dim}, dynamic: {dynamic}"
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass.

        Args:
            x: Input point cloud [B, N, C], C >= 3, first 3 dims are xyz.

        Returns:
            Global feature [B, out_channels].
        """
        B, N, C = x.shape
        xyz = x[:, :, :3].permute(0, 2, 1)
        extra = x[:, :, 3:] if self.feat_dim > 0 else None

        idx = None
        if not self.dynamic:
            idx = knn(xyz, k=self.k)

        x = get_graph_feature(xyz, k=self.k, idx=idx)
        if extra is not None:
            extra = extra.permute(0, 2, 1).unsqueeze(-1).repeat(1, 1, 1, self.k)
            x = torch.cat([x, extra], dim=1)

        x = self.conv1(x)
        x1 = x.max(dim=-1, keepdim=False)[0]

        x = get_graph_feature(x1, k=self.k, idx=idx)
        x = self.conv2(x)
        x2 = x.max(dim=-1, keepdim=False)[0]

        x = get_graph_feature(x2, k=self.k, idx=idx)
        x = self.conv3(x)
        x3 = x.max(dim=-1, keepdim=False)[0]

        x = get_graph_feature(x3, k=self.k, idx=idx)
        x = self.conv4(x)
        x4 = x.max(dim=-1, keepdim=False)[0]

        x = torch.cat((x1, x2, x3, x4), dim=1)
        x = self.conv5(x)

        x_max = F.adaptive_max_pool1d(x, 1).view(B, -1)
        x_avg = F.adaptive_avg_pool1d(x, 1).view(B, -1)
        x = torch.cat((x_max, x_avg), dim=1)

        x = F.leaky_relu(self.bn6(self.linear1(x)), negative_slope=0.2)
        x = self.dp1(x)
        x = F.leaky_relu(self.bn7(self.linear2(x)), negative_slope=0.2)
        x = self.dp2(x)
        x = self.linear3(x)
        return x
