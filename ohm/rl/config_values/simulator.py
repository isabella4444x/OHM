from ohm.rl.config_types.simulator import (
    PhysxConfig,
    SceneConfig,
    SimEngineConfig,
    SimulatorConfig,
    SimulatorInitConfig,
)

isaacsim = SimulatorConfig(
    _target_="ohm.rl_tmp.simulator.isaacsim.isaacsim.IsaacSim",
    _recursive_=False,
    config=SimulatorInitConfig(
        name="isaacsim",
        scene=SceneConfig(
            replicate_physics=True,
        ),
        sim=SimEngineConfig(
            fps=200,
            control_decimation=4,
            substeps=1,
            physx=PhysxConfig(
                solver_type=1,
                num_position_iterations=8,
                num_velocity_iterations=4,
                bounce_threshold_velocity=0.5,
            ),
            render_mode="human",
            render_interval=4,
        ),
        contact_sensor_history_length=3,
    ),
)

DEFAULTS = {
    "isaacsim": isaacsim,
}
