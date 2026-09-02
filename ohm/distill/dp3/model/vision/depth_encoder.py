"""Small depth-image encoder matching InstinctLab's perceptive policy recipe."""

from __future__ import annotations

from collections.abc import Sequence

import torch
import torch.nn as nn


class DepthImageEncoder(nn.Module):
    """Two-layer Conv2D encoder with a compact MLP projection."""

    def __init__(
        self,
        in_channels: int = 1,
        image_shape: Sequence[int] = (18, 32),
        channels: Sequence[int] = (32, 32),
        kernel_sizes: Sequence[int] = (3, 3),
        strides: Sequence[int] = (1, 1),
        paddings: Sequence[int] = (1, 1),
        hidden_sizes: Sequence[int] = (32,),
        out_channels: int = 32,
        use_maxpool: bool = False,
    ) -> None:
        super().__init__()
        if not (len(channels) == len(kernel_sizes) == len(strides) == len(paddings)):
            raise ValueError("channels, kernel_sizes, strides, and paddings must have equal lengths")
        if len(image_shape) != 2:
            raise ValueError("image_shape must be (height, width)")

        layers: list[nn.Module] = []
        last_channels = int(in_channels)
        for channel, kernel, stride, padding in zip(
            channels, kernel_sizes, strides, paddings, strict=True
        ):
            layers.extend(
                [
                    nn.Conv2d(
                        last_channels,
                        int(channel),
                        kernel_size=int(kernel),
                        stride=int(stride),
                        padding=int(padding),
                    ),
                    nn.ReLU(),
                ]
            )
            if use_maxpool:
                layers.append(nn.MaxPool2d(kernel_size=2, stride=2))
            last_channels = int(channel)
        self.conv = nn.Sequential(*layers)

        with torch.no_grad():
            dummy = torch.zeros(1, int(in_channels), int(image_shape[0]), int(image_shape[1]))
            flattened_size = int(self.conv(dummy).numel())
        mlp: list[nn.Module] = []
        last_size = flattened_size
        for hidden_size in hidden_sizes:
            mlp.extend([nn.Linear(last_size, int(hidden_size)), nn.ReLU()])
            last_size = int(hidden_size)
        mlp.append(nn.Linear(last_size, int(out_channels)))
        self.projection = nn.Sequential(*mlp)
        self.out_channels = int(out_channels)

    def forward(self, depth_image: torch.Tensor) -> torch.Tensor:
        if depth_image.ndim == 3:
            depth_image = depth_image.unsqueeze(1)
        if depth_image.ndim != 4:
            raise ValueError(
                f"depth_image must be [B,C,H,W] or [B,H,W], got {tuple(depth_image.shape)}"
            )
        return self.projection(self.conv(depth_image).flatten(start_dim=1))
