"""Smoke-test OHM RL environments without loading a policy checkpoint.

Examples:
    python -m ohm.rl.test_env experiment:exp:g1-29dof-wbt --steps 3
    python -m ohm.rl.test_env experiment:exp:g1-29dof-wbt-w-object --use-pc True --steps 3 --camera-width 64 --camera-height 48
"""

from __future__ import annotations

from dataclasses import replace
from typing import Any

import tyro
from loguru import logger
from pydantic.dataclasses import dataclass

from ohm.rl.config_types.experiment import ExperimentConfig
from ohm.rl.config_values.experiment import AnnotatedExperimentConfig
from ohm.rl.utils.sim_utils import close_simulation_app, setup_simulation_environment
from ohm.rl.utils.tyro_utils import TYRO_CONIFG


@dataclass(frozen=True)
class TestEnvConfig:
    experiment: AnnotatedExperimentConfig
    steps: int = 3
    use_pc: bool | None = None
    camera_width: int | None = 64
    camera_height: int | None = 48


def _apply_smoke_overrides(config: ExperimentConfig, args: TestEnvConfig) -> ExperimentConfig:
    use_pc = config.use_pc if args.use_pc is None else args.use_pc
    config = replace(
        config,
        use_pc=use_pc,
        training=replace(config.training, num_envs=min(config.training.num_envs, 1), headless=True),
    )
    if use_pc and (args.camera_width is not None or args.camera_height is not None):
        ego_cfg = config.simulator.config.scene.ego_pointcloud
        config = replace(
            config,
            simulator=replace(
                config.simulator,
                config=replace(
                    config.simulator.config,
                    scene=replace(
                        config.simulator.config.scene,
                        ego_pointcloud=replace(
                            ego_cfg,
                            camera_width=args.camera_width or ego_cfg.camera_width,
                            camera_height=args.camera_height or ego_cfg.camera_height,
                        ),
                    ),
                ),
            ),
        )
    return config


def _summarize_obs(obs: Any) -> str:
    if not isinstance(obs, dict):
        return type(obs).__name__
    parts = []
    for name, value in obs.items():
        shape = tuple(value.shape) if hasattr(value, "shape") else type(value).__name__
        parts.append(f"{name}={shape}")
    return ", ".join(parts)


def main() -> None:
    args = tyro.cli(TestEnvConfig, config=TYRO_CONIFG)
    config = _apply_smoke_overrides(args.experiment, args)
    simulation_app = None
    try:
        env, device, simulation_app = setup_simulation_environment(config, allow_pc=True)
        logger.info(
            "Created env={} use_pc={} num_envs={} device={}",
            type(env).__name__,
            config.use_pc,
            env.num_envs,
            device,
        )
        obs = env.reset_all()
        logger.info("reset obs: {}", _summarize_obs(obs))

        import torch

        actions = torch.zeros(env.num_envs, env.dim_actions, device=device)
        actor_state = {"actions": actions}
        for step in range(args.steps):
            obs, rewards, dones, extras = env.step(actor_state)
            logger.info(
                "step={} reward_mean={:.4f} done_count={} obs=[{}]",
                step,
                float(rewards.mean().detach().cpu()),
                int(dones.sum().detach().cpu()),
                _summarize_obs(obs),
            )

        logger.info(
            "contact match sensors: enabled={} parts={} targets={} force_shape={} bool_shape={} "
            "max_force={:.3f} target_max_forces={} active_count={}",
            config.simulator.config.use_contact_match,
            getattr(env.simulator, "contact_part_names", []),
            getattr(env.simulator, "contact_target_names", []),
            tuple(getattr(env.simulator, "contact_part_force_magnitude").shape),
            tuple(getattr(env.simulator, "contact_part").shape),
            float(getattr(env.simulator, "contact_part_force_magnitude").max().detach().cpu()),
            getattr(env.simulator, "contact_part_force_magnitude")
            .amax(dim=(0, 1))
            .detach()
            .cpu()
            .tolist(),
            int(getattr(env.simulator, "contact_part").sum().detach().cpu()),
        )
        logger.info(
            "contact link regions: sensor_count={} mapping={}",
            len(getattr(env.simulator, "contact_link_names", [])),
            getattr(env.simulator, "contact_part_body_names", {}),
        )
        logger.info(
            "canonical contact points: count={} names={} bool_shape={}",
            len(getattr(env.simulator, "contact_point_names", [])),
            getattr(env.simulator, "contact_point_names", []),
            tuple(getattr(env.simulator, "contact_point").shape),
        )

        from ohm.rl.managers.reward.terms.wbt import contact_correctness, contact_mismatch

        mismatch = contact_mismatch(env)
        logger.info(
            "contact mismatch: mean={:.4f} values={}",
            float(mismatch.mean().detach().cpu()),
            mismatch.detach().cpu().tolist(),
        )
        correctness = contact_correctness(env)
        logger.info(
            "contact correctness: mean={:.4f} values={}",
            float(correctness.mean().detach().cpu()),
            correctness.detach().cpu().tolist(),
        )

        camera_obs_getter = getattr(env, "get_camera_observations", None)
        if callable(camera_obs_getter):
            camera_obs = camera_obs_getter()
            if isinstance(camera_obs, dict):
                logger.info("camera obs: {}", _summarize_obs(camera_obs))
            else:
                logger.info("camera obs unavailable: {}", type(camera_obs).__name__)
    finally:
        close_simulation_app(simulation_app)


if __name__ == "__main__":
    main()
