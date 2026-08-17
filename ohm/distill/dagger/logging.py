"""Optional TensorBoard/WandB logging for the OHM DAgGER loop."""

from __future__ import annotations

from pathlib import Path
from typing import Any


class DAggerLogger:
    """Log scalar training summaries locally and/or to WandB.

    TensorBoard is intentionally lazy and local by default. WandB is imported
    and initialized only when explicitly requested through ``backend``.
    """

    VALID_BACKENDS = {"none", "tensorboard", "wandb", "both"}

    def __init__(
        self,
        *,
        backend: str,
        output_dir: str | Path,
        config: dict[str, Any],
        wandb_project: str,
        wandb_name: str | None = None,
        wandb_entity: str | None = None,
        wandb_group: str | None = None,
        wandb_mode: str = "online",
    ) -> None:
        backend = str(backend).lower()
        if backend not in self.VALID_BACKENDS:
            raise ValueError(
                f"logging backend must be one of {sorted(self.VALID_BACKENDS)}, got {backend!r}"
            )
        self.backend = backend
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.writer = None
        self.wandb = None
        self.wandb_run = None

        if backend in {"tensorboard", "both"}:
            try:
                from torch.utils.tensorboard import SummaryWriter
            except Exception as exc:  # pragma: no cover - dependency-specific
                raise RuntimeError(
                    "TensorBoard logging requested but torch.utils.tensorboard is unavailable"
                ) from exc
            self.writer = SummaryWriter(log_dir=str(self.output_dir / "tensorboard"))

        if backend in {"wandb", "both"}:
            try:
                import wandb
            except Exception as exc:  # pragma: no cover - dependency-specific
                raise RuntimeError("WandB logging requested but wandb is unavailable") from exc
            self.wandb = wandb
            kwargs: dict[str, Any] = {
                "project": wandb_project,
                "name": wandb_name,
                "config": config,
                "dir": str(self.output_dir / ".wandb"),
                "mode": wandb_mode,
            }
            if wandb_entity:
                kwargs["entity"] = wandb_entity
            if wandb_group:
                kwargs["group"] = wandb_group
            self.wandb_run = wandb.init(**kwargs)

    @staticmethod
    def _scalars(metrics: dict[str, Any]) -> dict[str, float]:
        result: dict[str, float] = {}
        for key, value in metrics.items():
            if isinstance(value, bool):
                result[key] = float(value)
            elif isinstance(value, (int, float)):
                result[key] = float(value)
        return result

    def log(self, metrics: dict[str, Any], *, step: int) -> None:
        scalars = self._scalars(metrics)
        if self.writer is not None:
            for key, value in scalars.items():
                self.writer.add_scalar(f"dagger/{key}", value, global_step=int(step))
            self.writer.flush()
        if self.wandb_run is not None:
            self.wandb.log({f"dagger/{key}": value for key, value in scalars.items()}, step=int(step))

    def log_video(self, path: str | Path, *, step: int, key: str = "rollout_video") -> None:
        if self.wandb_run is not None:
            self.wandb.log(
                {f"dagger/{key}": self.wandb.Video(str(path), format="mp4")},
                step=int(step),
            )

    def close(self) -> None:
        if self.writer is not None:
            self.writer.flush()
            self.writer.close()
        if self.wandb_run is not None:
            self.wandb.finish()

