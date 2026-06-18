"""Module for configuring the simulator type globally."""

from __future__ import annotations

from enum import Enum

from loguru import logger

import ohm.rl.config_types.simulator


class SimulatorType(Enum):
    """Enum retained for compatibility, but runtime is IsaacSim-only."""

    ISAACSIM = "isaacsim"
    ISAACGYM = "isaacgym"
    MUJOCO = "mujoco"

    def __str__(self) -> str:
        """Return the string value of the enum."""
        return self.value


class SimulatorConfig:
    """Singleton class to manage simulator configuration (IsaacSim-only)."""

    _instance: SimulatorConfig | None = None
    _simulator_type: SimulatorType = SimulatorType.ISAACSIM

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    @classmethod
    def set_simulator_type(cls, config: ohm.rl.config_types.simulator.SimulatorConfig) -> None:
        """Set simulator type from config, forced to IsaacSim.

        The project runtime has been simplified to IsaacSim-only mode.
        """
        target = config._target_.lower()
        if "isaacsim" not in target:
            logger.warning(
                "Non-IsaacSim simulator target '{}' requested; forcing IsaacSim-only mode.",
                config._target_,
            )
        cls._simulator_type = SimulatorType.ISAACSIM

    @classmethod
    def set_simulator_type_enum(cls, simulator_type: SimulatorType) -> None:
        """Set simulator type directly.

        Args:
            simulator_type: The SimulatorType enum value to set
        """
        if simulator_type != SimulatorType.ISAACSIM:
            logger.warning("SimulatorType '{}' requested; forcing IsaacSim-only mode.", simulator_type)
        cls._simulator_type = SimulatorType.ISAACSIM

    @classmethod
    def _set_simulator_type_str(cls, simulator_type: str) -> None:
        """Compatibility shim for legacy string-based callers."""
        if simulator_type != "isaacsim":
            logger.warning("Simulator type '{}' requested; forcing IsaacSim-only mode.", simulator_type)
        cls._simulator_type = SimulatorType.ISAACSIM

    @classmethod
    def get_simulator_type(cls) -> SimulatorType:
        """Get the currently configured simulator type."""
        return cls._simulator_type


# Create singleton instance
simulator_config = SimulatorConfig()


# Expose key functions at module level for backwards compatibility
def set_simulator_type(config: ohm.rl.config_types.simulator.SimulatorConfig) -> None:
    """Set the simulator type from config."""
    simulator_config.set_simulator_type(config)


def set_simulator_type_enum(simulator_type: SimulatorType) -> None:
    """Set the simulator type directly using the SimulatorType enum.

    Args:
        simulator_type: The SimulatorType enum value to set
    """
    simulator_config.set_simulator_type_enum(simulator_type)


def get_simulator_type() -> SimulatorType:
    """Get the currently configured simulator type."""
    return simulator_config.get_simulator_type()
