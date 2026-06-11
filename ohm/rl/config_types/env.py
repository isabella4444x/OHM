from __future__ import annotations

from pydantic.dataclasses import dataclass

from ohm.rl.config_types.action import ActionManagerCfg
from ohm.rl.config_types.command import CommandManagerCfg
from ohm.rl.config_types.curriculum import CurriculumManagerCfg
from ohm.rl.config_types.experiment import ExperimentConfig, TrainingConfig
from ohm.rl.config_types.logger import LoggerConfig
from ohm.rl.config_types.observation import ObservationManagerCfg
from ohm.rl.config_types.randomization import RandomizationManagerCfg
from ohm.rl.config_types.reward import RewardManagerCfg
from ohm.rl.config_types.robot import RobotConfig
from ohm.rl.config_types.simulator import SimulatorConfig
from ohm.rl.config_types.termination import TerminationManagerCfg
from ohm.rl.config_types.terrain import TerrainManagerCfg


@dataclass(frozen=True)
class EnvConfig:
    """Collection of configs needed for constructing env classes."""

    env_class: str

    simulator: SimulatorConfig
    terrain: TerrainManagerCfg
    observation: ObservationManagerCfg | None
    action: ActionManagerCfg | None
    reward: RewardManagerCfg | None
    termination: TerminationManagerCfg | None
    randomization: RandomizationManagerCfg | None
    command: CommandManagerCfg | None
    curriculum: CurriculumManagerCfg | None
    robot: RobotConfig
    training: TrainingConfig
    logger: LoggerConfig


def get_tyro_env_config(tyro_config: ExperimentConfig) -> EnvConfig:
    """Convert ExperimentConfig to EnvConfig for environment construction.

    Parameters
    ----------
    tyro_config : ExperimentConfig
        The experiment configuration containing all settings.

    Returns
    -------
    EnvConfig
        Environment configuration with extracted fields.
    """
    return EnvConfig(
        env_class=tyro_config.env_class,
        training=tyro_config.training,
        simulator=tyro_config.simulator,
        terrain=tyro_config.terrain,
        observation=tyro_config.observation,
        action=tyro_config.action,
        reward=tyro_config.reward,
        termination=tyro_config.termination,
        randomization=tyro_config.randomization,
        command=tyro_config.command,
        curriculum=tyro_config.curriculum,
        robot=tyro_config.robot,
        logger=tyro_config.logger,
    )
