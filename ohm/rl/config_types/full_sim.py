from __future__ import annotations

from pydantic.dataclasses import dataclass

from ohm.rl.config_types.experiment import TrainingConfig
from ohm.rl.config_types.logger import LoggerConfig
from ohm.rl.config_types.robot import RobotConfig
from ohm.rl.config_types.simulator import SimulatorInitConfig


@dataclass(frozen=True)
class FullSimConfig:
    """Collection of configs needed for constructing simulator classes."""

    simulator: SimulatorInitConfig
    robot: RobotConfig
    training: TrainingConfig
    logger: LoggerConfig
    """Logger configuration for video recording and output directories."""

    experiment_dir: str | None = None
    """Experiment directory path (computed from logger config in base_task)."""
