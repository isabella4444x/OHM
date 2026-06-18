from dataclasses import replace

from ohm.rl.config_types.experiment import ExperimentConfig, NightlyConfig, TrainingConfig
from ohm.rl.config_values import (
    action,
    algo,
    command,
    observation,
    randomization,
    reward,
    robot,
    simulator,
    termination,
    terrain,
)

t1_29dof = ExperimentConfig(
    env_class="ohm.rl_tmp.envs.locomotion.locomotion_manager.LeggedRobotLocomotionManager",
    training=TrainingConfig(project="hv-t1-manager", name="t1_29dof_manager"),
    algo=replace(algo.ppo, config=replace(algo.ppo.config, num_learning_iterations=25000, use_symmetry=True)),
    simulator=simulator.isaacgym,
    robot=robot.t1_29dof_waist_wrist,
    terrain=terrain.terrain_locomotion_mix,
    observation=observation.t1_29dof_loco_single_wolinvel,
    action=action.t1_29dof_joint_pos,
    termination=termination.t1_29dof_termination,
    randomization=randomization.t1_29dof_randomization,
    command=command.t1_29dof_command,
    reward=reward.t1_29dof_loco,
    nightly=NightlyConfig(
        iterations=10000,
        metrics={"Episode/rew_tracking_ang_vel": [0.8, "inf"], "Episode/rew_tracking_lin_vel": [0.75, "inf"]},
    ),
)


__all__ = ["t1_29dof"]
