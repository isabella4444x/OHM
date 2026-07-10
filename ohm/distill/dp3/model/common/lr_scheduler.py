from __future__ import annotations

import math

from torch.optim import Optimizer
from torch.optim.lr_scheduler import LambdaLR


def get_scheduler(
    name: str,
    optimizer: Optimizer,
    num_warmup_steps: int = 0,
    num_training_steps: int | None = None,
    **kwargs,
) -> LambdaLR:
    """Dependency-free warmup scheduler compatible with the DP3 workspace."""
    del kwargs
    schedule = str(name).lower()
    total = max(int(num_training_steps or 1), 1)
    warmup = max(int(num_warmup_steps or 0), 0)

    def lr_lambda(step: int) -> float:
        if warmup > 0 and step < warmup:
            return float(step + 1) / float(warmup)
        progress = min(max((step - warmup) / max(total - warmup, 1), 0.0), 1.0)
        if schedule in {"constant", "constant_with_warmup"}:
            return 1.0
        if schedule == "linear":
            return 1.0 - progress
        if schedule == "cosine":
            return 0.5 * (1.0 + math.cos(math.pi * progress))
        raise ValueError(f"Unsupported lr_scheduler={name!r}; use constant, linear, or cosine")

    return LambdaLR(optimizer, lr_lambda)
