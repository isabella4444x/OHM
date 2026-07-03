"""Play a trained ohm expert and collect offline rollout data."""

from __future__ import annotations

import tyro
from loguru import logger
from dataclasses import replace
from pathlib import Path
from pydantic.dataclasses import dataclass
import torch

import ohm.rl.config_values.logger as logger_values
from ohm.rl.agents.base_algo.base_algo import BaseAlgo
from ohm.rl.config_types.eval_callback import EvalCallbacksConfig as ohmEvalCallbacksConfig
from ohm.rl.config_types.experiment import ExperimentConfig
from ohm.rl.utils.eval_utils import (
    CheckpointConfig,
    init_eval_logging,
    load_checkpoint,
    load_saved_experiment_config,
)
from ohm.rl.utils.helpers import get_class
from ohm.rl.utils.sim_utils import close_simulation_app, setup_simulation_environment
from ohm.rl.utils.tyro_utils import TYRO_CONIFG


@dataclass(frozen=True)
class CollectionConfig:
    """Settings for the dedicated offline rollout collection entry point."""

    enabled: bool = True
    output_dir: str = "data/collect/raw"
    min_episode_steps: int = 16
    max_episodes: int | None = None
    total_steps: int | None = None
    max_sim_steps: int | None = None
    save_partial_episodes: bool = True


@dataclass(frozen=True)
class CollectionCallbackConfig:
    _target_: str = "ohm.collect.callback.DistillCollectionCallback"
    config: CollectionConfig = CollectionConfig()


@dataclass(frozen=True)
class CollectEvalCallbacksConfig(ohmEvalCallbacksConfig):
    """ohm callbacks plus the always-enabled OHM collection callback."""

    collect: CollectionCallbackConfig = CollectionCallbackConfig()


def main() -> None:
    init_eval_logging()
    checkpoint_cfg, remaining_args = tyro.cli(
        CheckpointConfig,
        return_unknown_args=True,
        add_help=False,
    )
    callbacks_cfg, remaining_args = tyro.cli(
        CollectEvalCallbacksConfig,
        return_unknown_args=True,
        add_help=False,
        args=remaining_args,
    )
    saved_cfg, saved_wandb_path = load_saved_experiment_config(checkpoint_cfg)
    config = tyro.cli(
        ExperimentConfig,
        default=saved_cfg,
        args=remaining_args,
        description="Override the saved ohm training config while collecting OHM data.",
        config=TYRO_CONIFG,
    )
    config = replace(config, logger=logger_values.disabled)
    env, device, simulation_app = setup_simulation_environment(config)
    try:
        callback_configs = callbacks_cfg.collect_active_callbacks()
        object.__setattr__(config.algo.config, "eval_callbacks", callback_configs)

        algo_class = get_class(config.algo._target_)
        algo: BaseAlgo = algo_class(
            device=device,
            env=env,
            config=config.algo.config,
            log_dir=None,
            multi_gpu_cfg=None,
        )
        algo.setup()
        algo.attach_checkpoint_metadata(saved_cfg, saved_wandb_path)
        assert checkpoint_cfg.checkpoint is not None
        algo.load(
            str(
                load_checkpoint(
                    checkpoint_cfg.checkpoint,
                    str(Path(callbacks_cfg.collect.config.output_dir)),
                )
            )
        )

        algo._create_eval_callbacks()
        algo._eval_mode()
        actor_state = algo._create_actor_state()
        algo.eval_policy = algo.get_inference_policy()
        obs = env.reset_all()
        actor_state.update(
            {
                "obs": obs,
                "actions": torch.zeros(env.num_envs, algo.num_act, device=device),
            }
        )
        for callback in algo.eval_callbacks:
            callback.on_pre_evaluate_policy()

        step = 0
        while not actor_state.get("stop", False):
            actor_state["step"] = step
            actor_state = algo._pre_eval_env_step(actor_state)
            actor_state = algo.env_step(actor_state)
            actor_state = algo._post_eval_env_step(actor_state)
            step += 1

        for callback in algo.eval_callbacks:
            callback.on_post_evaluate_policy()
        logger.info("Collection stopped after {} simulator steps", step)
    finally:
        if simulation_app:
            close_simulation_app(simulation_app)


if __name__ == "__main__":
    main()
