"""
Configuration values for run_sim.py - sim2sim-optimized simulator defaults.

These configurations extend the base simulator configs with sim2sim-specific settings:
- Bridge enabled by default
- Virtual gantry enabled
- High FPS for real-time robot control
- DOF force sensors enabled (for IsaacGym)
"""

import dataclasses

import ohm.rl.config_values.simulator
from ohm.rl.config_types.simulator import BridgeConfig, VirtualGantryCfg

# IsaacSim with sim2sim optimizations
isaacsim = dataclasses.replace(
    ohm.rl.config_values.simulator.isaacsim,
    config=dataclasses.replace(
        ohm.rl.config_values.simulator.isaacsim.config,
        bridge=BridgeConfig(enabled=True),
        virtual_gantry=VirtualGantryCfg(enabled=True),
        sim=dataclasses.replace(
            ohm.rl.config_values.simulator.isaacsim.config.sim,
            fps=200,
        ),
    ),
)



DEFAULTS = {

    "isaacsim": isaacsim,

}
