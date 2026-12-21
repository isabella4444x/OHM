#!/usr/bin/env python3
"""Run synchronous online DAgger for an OHM DP3 student."""

from __future__ import annotations

import argparse
import ast
from collections.abc import Callable
from dataclasses import replace
import json
import math
import os
import pickle
import random
import shutil
import subprocess
from pathlib import Path
import sys
import tempfile
import time

import torch
import tyro


PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import ohm.rl.config_values.logger as logger_values
from ohm.collect.play_collect_data_with_pc import _object_mesh_paths
from ohm.distill.dagger import DAggerConfig, DAggerReplayBuffer
from ohm.distill.dagger.logging import DAggerLogger
from ohm.distill.dagger.policy import compose_student_config, load_student, make_optimizer
from ohm.distill.dagger.state import PointCloudContract, PolicyStateBuilder
from ohm.distill.dagger.trainer import DAggerTrainer
from ohm.rl.agents.base_algo.base_algo import BaseAlgo
from ohm.rl.config_types.experiment import ExperimentConfig
from ohm.rl.config_types.logger import DisabledLoggerConfig
from ohm.rl.config_types.video import CartesianCameraConfig, FixedCameraConfig, VideoConfig
from ohm.rl.utils.eval_utils import (
    CheckpointConfig,
    init_eval_logging,
    load_checkpoint,
    load_saved_experiment_config,
)
from ohm.rl.utils.helpers import get_class
from ohm.rl.utils.sim_utils import close_simulation_app, setup_simulation_environment
from ohm.rl.utils.tyro_utils import TYRO_CONIFG


DEFAULT_ROBOT_PC_PATH = Path(
    "assets/robots/g1/pointclouds/main_mesh_collision_halfspherehand_links_pc.npz"
)


def parse_args(argv: list[str] | None = None) -> tuple[argparse.Namespace, list[str]]:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--expert-groups", type=Path, default=None,
                        help="JSON manifest of expert/motion/object groups.")
    parser.add_argument("--expert-schedule", choices=("all", "round_robin", "round_robin_2", "alternating_half", "balanced_tasks"), default="all",
                        help="all: every group; round_robin: one group/epoch; round_robin_2: two groups/epoch; alternating_half: alternate halves of groups. Budgets are PER GROUP.")
    parser.add_argument("--expert-checkpoint", type=str, default=None)
    parser.add_argument("--student-checkpoint", type=Path, default=None)
    parser.add_argument("--resume-epoch-from", type=int, default=0,
                        help="Number of completed epochs; resume at this zero-based schedule epoch.")
    parser.add_argument("--resume-optimizer", action=argparse.BooleanOptionalAction,
                        default=True, help="Restore optimizer moments when resuming.")
    parser.add_argument("--student-config-name", default="train_ohm_dp3")
    parser.add_argument(
        "--student-override",
        action="append",
        default=[],
        help="Hydra override used only when --student-checkpoint is omitted.",
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", default=None)
    parser.add_argument("--num-envs", type=int, default=8)
    parser.add_argument(
        "--headless", action=argparse.BooleanOptionalAction, default=True
    )
    parser.add_argument("--seed", type=int, default=42)

    parser.add_argument("--num-epochs", type=int, default=20)
    parser.add_argument("--steps-per-epoch", type=int, default=5_000)
    parser.add_argument(
        "--collect-steps-before-training",
        type=int,
        default=None,
        help=(
            "One-time bootstrap online transition budget collected before "
            "epoch 0. Later epochs use --steps-per-epoch."
        ),
    )
    parser.add_argument("--max-sim-steps-per-epoch", type=int, default=None)
    parser.add_argument("--single-episode-per-env", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--num-workers", type=int, default=1,
                        help="Fresh IsaacSim collection processes per epoch.")
    parser.add_argument("--worker-device", action="append", default=[],
                        help="Device per collection worker; may be repeated.")
    parser.add_argument("--recreate-simulator-each-collection",
                        action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument(
        "--shuffle-seqs",
        action=argparse.BooleanOptionalAction,
        default=False,
        help=(
            "Shuffle the paired motion/contact file order once per collection "
            "round before env_id %% num_sequences assignment. Every worker in "
            "the same round receives the same deterministic permutation."
        ),
    )
    parser.add_argument("--collection-trajectory-validation",
                        action=argparse.BooleanOptionalAction, default=False,
                        help="Match Vid2Dex collection: augmentation without validation/replacement.")
    parser.add_argument(
        "--use-actual-condition",
        action=argparse.BooleanOptionalAction,
        default=False,
        help=(
            "Stage-2 hindsight mode: pair saved post-step actual object "
            "conditions with the action actually executed at the preceding "
            "step. Disabled by default for Stage-1 standard DAgger. "
            "Rollout and evaluation inference always use reference conditions."
        ),
    )
    parser.add_argument("--collection-only", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--collection-output", type=Path, default=None, help=argparse.SUPPRESS)
    parser.add_argument("--collection-epoch", type=int, default=0, help=argparse.SUPPRESS)
    parser.add_argument("--eval-output", type=Path, default=None, help=argparse.SUPPRESS)
    parser.add_argument("--eval-epoch", type=int, default=0, help=argparse.SUPPRESS)
    parser.add_argument(
        "--rollout-mode",
        choices=("pure_student", "teacher_mix", "half_half"),
        default="pure_student",
        help=(
            "pure_student: student executes every step and the expert only "
            "provides labels; teacher_mix: choose expert/student per env and "
            "step using the scheduled probability; half_half: a fixed leading "
            "fraction of envs execute expert and the remaining envs execute student, "
            "with both partitions handled by the selected data mode."
        ),
    )
    parser.add_argument(
        "--keep-ratio",
        type=float,
        default=0.5,
        help=(
            "Leading fixed expert-env fraction in every worker. In half_half, "
            "all remaining envs are student; in teacher_mix, remaining envs "
            "use the scheduled per-step mixture."
        ),
    )
    parser.add_argument("--expert-prob-start", type=float, default=1.0)
    parser.add_argument("--expert-prob-end", type=float, default=0.1)
    parser.add_argument("--expert-prob-decay", type=float, default=0.9)
    parser.add_argument(
        "--require-expert-labels",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Disable only for a debugging self-label baseline; standard DAgger requires this.",
    )
    parser.add_argument(
        "--use-student-prefix-expert-takeover",
        action=argparse.BooleanOptionalAction,
        default=False,
    )
    parser.add_argument("--takeover-max-prefix-steps", type=int, default=None)
    parser.add_argument("--takeover-expert-margin-steps", type=int, default=20)
    parser.add_argument("--buffer-capacity", type=int, default=200_000)
    parser.add_argument("--bc-prefill-steps", type=int, default=10_000)
    parser.add_argument("--min-buffer-size-before-training", type=int, default=1_000)
    parser.add_argument("--min-episode-len-to-save", type=int, default=None)
    parser.add_argument("--object-pos-error-mode", choices=("xyz", "z", "xy"), default=None)
    parser.add_argument("--consecutive-failure-steps", type=int, default=None)
    parser.add_argument("--object-translation-m", type=float, default=None)
    parser.add_argument("--object-rotation-rad", type=float, default=None)
    parser.add_argument("--reference-gravity-error", type=float, default=None)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument(
        "--train-passes-per-collection",
        type=int,
        default=1,
        help=(
            "For data_mode=fresh, number of shuffled no-replacement passes "
            "over the current collection before it is discarded."
        ),
    )
    parser.add_argument(
        "--data-mode",
        choices=("fresh", "buffer_sample"),
        default="buffer_sample",
        help=(
            "fresh: train only on the current collection without replacement "
            "and then discard it; buffer_sample: retain a bounded cumulative "
            "episode buffer and sample windows with replacement. Independent "
            "of rollout_mode."
        ),
    )
    parser.add_argument("--update-batches-ratio", type=float, default=1.0)
    parser.add_argument("--buffer-new-first", action="store_true")
    parser.add_argument("--buffer-retention-ratio", type=float, default=1.0)
    parser.add_argument("--student-lr", type=float, default=8.0e-5)
    parser.add_argument("--checkpoint-every-epochs", type=int, default=1)
    parser.add_argument(
        "--logging-backend",
        choices=("none", "tensorboard", "wandb", "both"),
        default="tensorboard",
        help="Scalar logging backend; TensorBoard is local and WandB is optional.",
    )
    parser.add_argument("--wandb-project", default="ohm-dagger")
    parser.add_argument("--wandb-name", default=None)
    parser.add_argument("--wandb-entity", default=None)
    parser.add_argument("--wandb-group", default=None)
    parser.add_argument(
        "--wandb-mode", choices=("online", "offline", "disabled"), default="online"
    )
    parser.add_argument(
        "--video-interval-epochs",
        type=int,
        default=0,
        help="Record one rollout every N epochs; 0 disables training-time video.",
    )
    parser.add_argument("--video-steps", type=int, default=500)
    parser.add_argument("--video-width", type=int, default=1280)
    parser.add_argument("--video-height", type=int, default=720)
    parser.add_argument(
        "--video-camera-mode", choices=("cartesian", "fixed"), default="fixed"
    )
    parser.add_argument(
        "--eval-interval-epochs",
        type=int,
        default=5,
        help="Run independent pure-student closed-loop eval every N epochs; 0 disables.",
    )
    parser.add_argument("--eval-num-episodes", type=int, default=64)
    parser.add_argument(
        "--eval-video-interval-epochs",
        type=int,
        default=5,
        help="Record an eval video every N eval epochs; 0 disables eval video.",
    )

    parser.add_argument(
        "--object-pointcloud-path", type=Path, action="append", default=[]
    )
    parser.add_argument(
        "--robot-pointcloud-path", type=Path, default=DEFAULT_ROBOT_PC_PATH
    )
    parser.add_argument(
        "--robot-pointcloud-mode",
        choices=("hands", "foots", "both", "whole_body"),
        default="hands",
    )
    parser.add_argument("--obs-object-points", type=int, default=1024)
    parser.add_argument("--obs-robot-points", type=int, default=1024)
    parser.add_argument("--obs-terrain-points", type=int, default=0)
    parser.add_argument("--cond-object-points", type=int, default=1024)
    parser.add_argument("--cond-terrain-points", type=int, default=0)
    parser.add_argument("--object-condition-timestep-offset", type=int, default=1)
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate arguments and print the plan without loading models or Isaac Sim.",
    )
    parser.add_argument(
        "--eval-only",
        action="store_true",
        help=(
            "Run only the independent pure-student closed-loop evaluator; "
            "do not collect transitions, query the expert, or update the student."
        ),
    )
    return parser.parse_known_args(argv)


def _resolve_collection_defaults(args, student_cfg):
    defaults = {
        "min_episode_len_to_save": 3,
        "object_pos_error_mode": "z",
        "consecutive_failure_steps": 3,
        "object_translation_m": 0.25,
        "object_rotation_rad": 1.5707963267948966,
        "reference_gravity_error": 0.8,
    }
    collection_cfg = student_cfg.get("dagger", {})
    for key, default in defaults.items():
        if getattr(args, key) is None:
            setattr(args, key, collection_cfg.get(key, default))


def build_dagger_config(args: argparse.Namespace) -> DAggerConfig:
    cfg = DAggerConfig(
        num_epochs=args.num_epochs,
        steps_per_epoch=args.steps_per_epoch,
        collect_steps_before_training=args.collect_steps_before_training,
        max_sim_steps_per_epoch=args.max_sim_steps_per_epoch,
        single_episode_per_env=args.single_episode_per_env,
        num_workers=args.num_workers,
        worker_devices=tuple(args.worker_device),
        recreate_simulator_each_collection=args.recreate_simulator_each_collection,
        shuffle_seqs=args.shuffle_seqs,
        collection_trajectory_validation=args.collection_trajectory_validation,
        use_actual_condition=args.use_actual_condition,
        rollout_mode=args.rollout_mode,
        expert_prob_start=args.expert_prob_start,
        expert_prob_end=args.expert_prob_end,
        expert_prob_decay=args.expert_prob_decay,
        keep_ratio=args.keep_ratio,
        require_expert_labels=args.require_expert_labels,
        use_student_prefix_expert_takeover=args.use_student_prefix_expert_takeover,
        takeover_max_prefix_steps=args.takeover_max_prefix_steps,
        takeover_expert_margin_steps=args.takeover_expert_margin_steps,
        buffer_capacity=args.buffer_capacity,
        bc_prefill_steps=args.bc_prefill_steps,
        min_buffer_size_before_training=args.min_buffer_size_before_training,
        min_episode_len_to_save=args.min_episode_len_to_save,
        batch_size=args.batch_size,
        train_passes_per_collection=args.train_passes_per_collection,
        data_mode=args.data_mode,
        update_batches_ratio=args.update_batches_ratio,
        buffer_new_first=args.buffer_new_first,
        buffer_retention_ratio=args.buffer_retention_ratio,
        student_lr=args.student_lr,
        checkpoint_every_epochs=args.checkpoint_every_epochs,
        seed=args.seed,
        logging_backend=args.logging_backend,
        wandb_project=args.wandb_project,
        wandb_name=args.wandb_name,
        wandb_entity=args.wandb_entity,
        wandb_group=args.wandb_group,
        wandb_mode=args.wandb_mode,
        video_interval_epochs=args.video_interval_epochs,
        video_steps=args.video_steps,
        video_width=args.video_width,
        video_height=args.video_height,
        video_camera_mode=args.video_camera_mode,
        eval_interval_epochs=args.eval_interval_epochs,
        eval_num_episodes=args.eval_num_episodes,
        eval_video_interval_epochs=args.eval_video_interval_epochs,
    )
    cfg.validate()
    return cfg


def build_pointcloud_contract(args: argparse.Namespace) -> PointCloudContract:
    contract = PointCloudContract(
        object_pointcloud_paths=tuple(
            str(path.expanduser().resolve()) for path in args.object_pointcloud_path
        ),
        robot_pointcloud_path=str(args.robot_pointcloud_path.expanduser().resolve()),
        robot_pointcloud_mode=args.robot_pointcloud_mode,
        obs_object_points=args.obs_object_points,
        obs_robot_points=args.obs_robot_points,
        obs_terrain_points=args.obs_terrain_points,
        cond_object_points=args.cond_object_points,
        cond_terrain_points=args.cond_terrain_points,
        object_condition_timestep_offset=args.object_condition_timestep_offset,
    )
    contract.validate()
    return contract


def _merge_student_camera_overrides(
    expert_overrides: list[str], student_cfg,
) -> list[str]:
    """Apply DP3 camera settings unless explicit simulator CLI args override them."""
    from omegaconf import OmegaConf

    camera_prefix = '--simulator.config.scene.ego-pointcloud'
    prefix = f'{camera_prefix}.extrinsics-randomization'
    values = {
        f'{camera_prefix}.use-d435-camera': OmegaConf.select(
            student_cfg, 'camera.use_d435_camera', default=False
        ),
        f'{prefix}.enabled': OmegaConf.select(
            student_cfg, 'camera.extrinsics_randomization.enabled', default=False
        ),
        f'{prefix}.position-noise-range': OmegaConf.select(
            student_cfg,
            'camera.extrinsics_randomization.position_noise_range',
            default=[0.01, 0.05, 0.01],
        ),
        f'{prefix}.rotation-noise-range': OmegaConf.select(
            student_cfg,
            'camera.extrinsics_randomization.rotation_noise_range',
            default=[0.05, 0.1, 0.05],
        ),
    }
    merged = list(expert_overrides)
    for option, value in values.items():
        if option in merged:
            continue
        rendered = (
            str(bool(value))
            if option.endswith('.enabled') or option.endswith('.use-d435-camera')
            else repr([float(item) for item in value])
        )
        merged.extend([option, rendered])
    return merged


def validate_paths(args: argparse.Namespace, contract: PointCloudContract) -> None:
    if args.require_expert_labels and not args.expert_checkpoint:
        raise ValueError("--require-expert-labels needs --expert-checkpoint")
    if args.eval_only and not args.expert_checkpoint:
        raise ValueError("--eval-only needs --expert-checkpoint for the environment config")
    if args.eval_only and args.student_checkpoint is None:
        raise ValueError("--eval-only needs an explicit --student-checkpoint")
    if args.student_checkpoint is not None and not args.student_checkpoint.is_file():
        raise FileNotFoundError(args.student_checkpoint)
    if args.expert_checkpoint and not args.expert_checkpoint.startswith("wandb://"):
        if not Path(args.expert_checkpoint).expanduser().is_file():
            raise FileNotFoundError(args.expert_checkpoint)
    required = [Path(contract.robot_pointcloud_path)]
    required.extend(Path(path) for path in contract.object_pointcloud_paths)
    missing = [str(path) for path in required if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"Missing point-cloud assets: {missing}")


def _resume_best_rank(run_dir: Path) -> tuple[float, float, float] | None:
    path = run_dir / "dagger_log.jsonl"
    if not path.is_file():
        return None
    for line in reversed(path.read_text(encoding="utf-8").splitlines()):
        try:
            row = json.loads(line)
            if row.get("best_checkpoint/metric") != "eval_success_rate,completion_ratio,mean_return":
                continue
            rank = tuple(float(row[f"best_checkpoint/{name}"])
                         for name in ("success_rate", "completion_ratio", "mean_return"))
            if all(math.isfinite(value) for value in rank):
                return rank
        except (KeyError, TypeError, ValueError, json.JSONDecodeError):
            continue
    return None


def build_simulation_logger(args: argparse.Namespace, dagger_cfg: DAggerConfig):
    """Enable capture for optional training and independent eval videos."""
    if (
        int(dagger_cfg.video_interval_epochs) <= 0
        and int(dagger_cfg.eval_video_interval_epochs) <= 0
    ):
        return logger_values.disabled
    camera = (
        # Keep DAgGER's internal eval clips identical to run_eval_distill.sh.
        # The dataclass default is [5, 5, 3] -> [0, 0, 1], which is too far for
        # the large-box interaction clips.
        FixedCameraConfig(
            position=[2.5, -2.5, 1.6],
            target=[0.0, 0.0, 0.8],
        )
        if dagger_cfg.video_camera_mode == "fixed"
        else CartesianCameraConfig(
            offset=[2.5, -2.5, 1.4],
            target_offset=[0.0, 0.0, 0.6],
            smoothing=0.0,
            tracking_body_name="pelvis",
        )
    )
    video = VideoConfig(
        enabled=True,
        interval=1,
        continuous=True,
        auto_start=False,
        video_length=int(dagger_cfg.video_steps),
        width=int(dagger_cfg.video_width),
        height=int(dagger_cfg.video_height),
        save_dir=str(args.output_dir / "videos"),
        output_format=os.environ.get("OHM_VIDEO_OUTPUT_FORMAT", "h264"),
        upload_to_wandb=False,
        camera=camera,
        # Collection video is produced only by worker 0. Inside that worker,
        # record the first env outside the fixed leading expert partition. In
        # half_half this is a pure-student env; in teacher_mix it is a scheduled
        # mixed env. Eval uses pure_student and therefore records env 0.
        record_env_id=(
            min(
                int(int(args.num_envs) * float(dagger_cfg.keep_ratio)),
                int(args.num_envs) - 1,
            )
            if dagger_cfg.rollout_mode in {"half_half", "teacher_mix"}
            else 0
        ),
    )
    return DisabledLoggerConfig(video=video)


def _collection_worker_command(
    *,
    args: argparse.Namespace, worker_dir: Path, worker_envs: int,
    worker_steps: int, worker_seed: int, worker_device: str | None,
    worker_collection_epoch: int,
    worker_record_video: bool, worker_video_steps: int,
    latest_checkpoint_path: Path, expert_overrides: list[str],
) -> list[str]:
    command = [
        sys.executable, str(Path(__file__).resolve()),
        "--expert-checkpoint", str(args.expert_checkpoint),
        "--student-config-name", str(args.student_config_name),
        # Read the one formal checkpoint already maintained by the parent.
        # No worker snapshot/copy is created.
        "--student-checkpoint", str(latest_checkpoint_path),
        "--output-dir", str(worker_dir),
        "--num-envs", str(worker_envs), "--num-epochs", "1",
        "--steps-per-epoch", str(worker_steps),
        "--buffer-capacity", str(args.buffer_capacity),
        "--min-episode-len-to-save", str(args.min_episode_len_to_save),
        "--object-pos-error-mode", args.object_pos_error_mode,
        "--consecutive-failure-steps", str(args.consecutive_failure_steps),
        "--object-translation-m", str(args.object_translation_m),
        "--object-rotation-rad", str(args.object_rotation_rad),
        "--reference-gravity-error", str(args.reference_gravity_error),
        "--bc-prefill-steps", "0", "--min-buffer-size-before-training", "0",
        "--logging-backend", "none", "--eval-interval-epochs", "0",
        "--eval-video-interval-epochs", "0",
        "--video-interval-epochs", "1" if worker_record_video else "0",
        "--video-steps", str(worker_video_steps),
        "--video-width", str(args.video_width),
        "--video-height", str(args.video_height),
        "--video-camera-mode", str(args.video_camera_mode),
        "--rollout-mode", str(args.rollout_mode),
        "--data-mode", str(args.data_mode),
        # Preserve the complete schedule in every worker config. The explicit
        # global collection epoch selects this worker's scheduled probability.
        "--expert-prob-start", str(args.expert_prob_start),
        "--expert-prob-end", str(args.expert_prob_end),
        "--expert-prob-decay", str(args.expert_prob_decay),
        "--keep-ratio", str(args.keep_ratio),
        "--collection-epoch", str(worker_collection_epoch),
        "--seed", str(worker_seed),
        "--collection-only",
        "--collection-output", str(worker_dir / "worker_payload.tmp"),
    ]
    for override in args.student_override:
        command.extend(["--student-override", str(override)])
    command.append("--headless" if args.headless else "--no-headless")
    command.append(
        "--require-expert-labels"
        if args.require_expert_labels
        else "--no-require-expert-labels"
    )
    command.append(
        "--use-student-prefix-expert-takeover"
        if args.use_student_prefix_expert_takeover
        else "--no-use-student-prefix-expert-takeover"
    )
    command.append(
        "--collection-trajectory-validation"
        if args.collection_trajectory_validation
        else "--no-collection-trajectory-validation"
    )
    command.append("--shuffle-seqs" if args.shuffle_seqs else "--no-shuffle-seqs")
    command.append("--single-episode-per-env" if args.single_episode_per_env else "--no-single-episode-per-env")
    command.append(
        "--use-actual-condition"
        if args.use_actual_condition
        else "--no-use-actual-condition"
    )
    if args.max_sim_steps_per_epoch is not None:
        command.extend(
            # A simulator step advances the complete vector in this worker.
            # Parallel worker sim-step caps are not an additive transition
            # budget, so every worker receives the same explicit ceiling.
            ["--max-sim-steps-per-epoch", str(args.max_sim_steps_per_epoch)]
        )
    if args.takeover_max_prefix_steps is not None:
        command.extend(
            ["--takeover-max-prefix-steps", str(args.takeover_max_prefix_steps)]
        )
    command.extend(
        ["--takeover-expert-margin-steps", str(args.takeover_expert_margin_steps)]
    )
    if worker_device:
        command.extend(["--device", worker_device])
    for path in args.object_pointcloud_path:
        command.extend(["--object-pointcloud-path", str(path)])
    command.extend(["--robot-pointcloud-path", str(args.robot_pointcloud_path)])
    command.extend(["--robot-pointcloud-mode", str(args.robot_pointcloud_mode)])
    command.extend(["--obs-object-points", str(args.obs_object_points)])
    command.extend(["--obs-robot-points", str(args.obs_robot_points)])
    command.extend(["--obs-terrain-points", str(args.obs_terrain_points)])
    command.extend(["--cond-object-points", str(args.cond_object_points)])
    command.extend(["--cond-terrain-points", str(args.cond_terrain_points)])
    command.extend(["--object-condition-timestep-offset", str(args.object_condition_timestep_offset)])
    command.extend(expert_overrides)
    command.extend([
        "--command.setup-terms.motion-command.params.motion-config.validate-trajectory",
        str(bool(args.collection_trajectory_validation)),
    ])
    return command


_MOTION_FILES_OPTION = (
    "--command.setup-terms.motion-command.params.motion-config.motion-files"
)
_CONTACT_FILES_OPTION = (
    "--command.setup-terms.motion-command.params.motion-config.contact-files"
)


def _parse_last_sequence_list_override(
    overrides: list[str], option: str
) -> tuple[int | None, list[str] | None]:
    """Return the effective (last) literal list supplied for a Tyro option."""

    indices = [index for index, value in enumerate(overrides) if value == option]
    if not indices:
        return None, None
    index = indices[-1]
    if index + 1 >= len(overrides):
        raise ValueError(f"{option} is missing its list value")
    try:
        parsed = ast.literal_eval(overrides[index + 1])
    except (SyntaxError, ValueError) as exc:
        raise ValueError(f"{option} must be a Python list literal") from exc
    if not isinstance(parsed, (list, tuple)) or not all(
        isinstance(item, str) for item in parsed
    ):
        raise ValueError(f"{option} must contain only file-path strings")
    return index + 1, list(parsed)


def _sequence_overrides_for_collection(
    expert_overrides: list[str], *, enabled: bool, seed: int, epoch: int
) -> tuple[list[str], list[int]]:
    """Apply one deterministic paired sequence permutation for a collection.

    The parent computes this exactly once and passes the resulting overrides to
    every collection worker, so worker-local seeds cannot produce inconsistent
    motion/contact routing. ``epoch=-1`` denotes the optional bootstrap round.
    """

    result = list(expert_overrides)
    motion_value_index, motions = _parse_last_sequence_list_override(
        result, _MOTION_FILES_OPTION
    )
    if motions is None:
        if enabled:
            raise ValueError(
                "--shuffle-seqs requires an explicit motion-files override"
            )
        return result, []
    contact_value_index, contacts = _parse_last_sequence_list_override(
        result, _CONTACT_FILES_OPTION
    )
    if contacts is not None and len(contacts) != len(motions):
        raise ValueError(
            "motion-files and contact-files must have equal lengths before "
            "paired sequence shuffling"
        )

    permutation = list(range(len(motions)))
    if enabled and len(permutation) > 1:
        # Round token 0 is reserved for bootstrap (-1); epoch 0 starts at 1.
        round_token = int(epoch) + 1
        random.Random(int(seed) + 1_000_003 * round_token).shuffle(permutation)
        result[motion_value_index] = repr([motions[index] for index in permutation])
        if contacts is not None:
            result[contact_value_index] = repr(
                [contacts[index] for index in permutation]
            )
    return result, permutation


def _isaac_worker_device(device: str | None) -> tuple[str | None, bool]:
    """Map a parent-visible CUDA index to its physical index for Isaac Sim.

    Kit's Vulkan active_gpu uses physical indices, while PyTorch under
    CUDA_VISIBLE_DEVICES uses logical indices. Give isolated workers the
    physical index and an unrestricted CUDA view so both select one GPU.
    """
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    if not visible or device is None or not device.startswith("cuda:"):
        return device, False
    physical_ids = [item.strip() for item in visible.split(",")]
    if not all(item.isdecimal() for item in physical_ids):
        return device, False
    logical_id = int(device.split(":", 1)[1])
    if logical_id >= len(physical_ids):
        raise ValueError(f"{device} is outside CUDA_VISIBLE_DEVICES={visible}")
    return f"cuda:{int(physical_ids[logical_id])}", True


def make_isolated_collection_round(
    *,
    trainer: DAggerTrainer, args: argparse.Namespace,
    dagger_cfg: DAggerConfig, expert_overrides: list[str],
) -> Callable[[int, DAggerReplayBuffer], dict[str, object]]:
    """Collect a fresh batch in isolated IsaacSim subprocesses."""

    def collect(epoch: int, replay: DAggerReplayBuffer) -> dict[str, object]:
        is_bootstrap = epoch < 0
        target = int(
            dagger_cfg.collect_steps_before_training
            if is_bootstrap
            else dagger_cfg.steps_per_epoch
        )
        worker_count = int(dagger_cfg.num_workers)
        latest_checkpoint = Path(getattr(args, "checkpoint_dir", Path(args.output_dir) / "checkpoints")) / "latest.ckpt"
        if not latest_checkpoint.is_file():
            raise FileNotFoundError(
                f"Collection workers require {latest_checkpoint}"
            )
        temp_context = tempfile.TemporaryDirectory(
            # Worker exchange is short-lived IPC. Prefer RAM-backed tmpfs so
            # hundreds of MB are never written into the run directory or the
            # persistent root filesystem.
            dir="/dev/shm" if Path("/dev/shm").is_dir() else None,
            prefix=(
                "ohm_dagger_bootstrap_"
                if is_bootstrap
                else f"ohm_dagger_epoch_{epoch:04d}_"
            )
        )
        root = Path(temp_context.name)
        # Vid2Dex semantics: num_envs is the vector size of every worker,
        # not a global total split across workers.
        env_counts = [int(args.num_envs)] * worker_count
        step_counts = [target // worker_count] * worker_count
        for index in range(target % worker_count):
            step_counts[index] += 1
        # Every worker contains the same deterministic leading expert
        # partition and trailing student/mixed partition. Record worker 0.
        controller_assignments = ["env_split"] * worker_count
        video_worker_id = 0
        round_expert_overrides, sequence_permutation = (
            _sequence_overrides_for_collection(
                expert_overrides,
                enabled=bool(dagger_cfg.shuffle_seqs),
                seed=int(dagger_cfg.seed),
                epoch=int(epoch),
            )
        )
        devices = list(dagger_cfg.worker_devices)
        processes = []
        for worker_id, (worker_envs, worker_steps) in enumerate(zip(env_counts, step_counts, strict=True)):
            worker_dir = root / f"worker_{worker_id:02d}"
            worker_dir.mkdir(parents=True, exist_ok=True)
            device = devices[worker_id] if devices else args.device
            isaac_device, clear_cuda_visibility = _isaac_worker_device(device)
            command = _collection_worker_command(
                args=args, worker_dir=worker_dir, worker_envs=max(1, worker_envs),
                worker_steps=worker_steps,
                worker_seed=(
                    int(dagger_cfg.seed)
                    + (max(epoch, 0) + (10_000 if is_bootstrap else 0)) * 1009
                    + worker_id
                ),
                worker_device=isaac_device,
                worker_collection_epoch=max(epoch, 0),
                worker_record_video=(
                    not is_bootstrap
                    and int(dagger_cfg.video_interval_epochs) > 0
                    and (epoch + 1) % int(dagger_cfg.video_interval_epochs) == 0
                    and worker_id == video_worker_id
                ),
                worker_video_steps=int(dagger_cfg.video_steps),
                latest_checkpoint_path=latest_checkpoint,
                expert_overrides=round_expert_overrides,
            )
            log_handle = (worker_dir / "worker.log").open("wb")
            worker_env = os.environ.copy()
            if clear_cuda_visibility:
                worker_env.pop("CUDA_VISIBLE_DEVICES", None)
            # IsaacLab's URDF converter writes USD assets under a rank-specific
            # directory. Isolate workers to prevent temporary USD write races.
            worker_env["LOCAL_RANK"] = str(getattr(args, "collection_slot", worker_id))
            worker_env["RANK"] = worker_env["LOCAL_RANK"]
            # Collection workers are independent simulators, not a torchrun job.
            # Keep LOCAL_RANK only for isolated URDF conversion directories.
            worker_env["WORLD_SIZE"] = "1"
            worker_env["OHM_DAGGER_SINGLE_GPU_RENDER"] = "1"
            process = subprocess.Popen(
                command,
                cwd=str(PROJECT_ROOT),
                env=worker_env,
                stdout=log_handle,
                stderr=subprocess.STDOUT,
            )
            processes.append((worker_id, process, log_handle))
        # Kit startup can fail transiently when a stale, system-wide carb
        # shared-memory name collides with a reused PID. The group collector
        # retries this worker with a new PID, as it does for GPU startup errors.
        gpu_startup_markers = (
            "[gpu.foundation.plugin] No device could be created",
            "[omni.gpu_foundation_factory.plugin] Failed to create any GPU devices",
            "Failed to create shared memory named carb-RStringInternals-",
        )
        worker_timeout_seconds = int(os.environ.get("OHM_DAGGER_COLLECTION_WORKER_TIMEOUT_SECONDS", "1800"))
        if worker_timeout_seconds <= 0:
            raise ValueError("OHM_DAGGER_COLLECTION_WORKER_TIMEOUT_SECONDS must be positive")
        deadline = time.monotonic() + worker_timeout_seconds
        failure: tuple[str, int] | None = None
        while True:
            running = False
            for worker_id, process, _ in processes:
                log_path = root / f"worker_{worker_id:02d}" / "worker.log"
                log_tail = log_path.read_text(errors="replace")[-12000:] if log_path.is_file() else ""
                if any(marker in log_tail for marker in gpu_startup_markers):
                    failure = ("gpu_startup", worker_id)
                    break
                status = process.poll()
                if status is None:
                    running = True
                elif status != 0:
                    failure = ("exit", worker_id)
                    break
            if failure is not None or not running:
                break
            if time.monotonic() >= deadline:
                worker_id = next(worker_id for worker_id, process, _ in processes if process.poll() is None)
                failure = ("timeout", worker_id)
                break
            time.sleep(2)
        if failure is not None:
            reason, worker_id = failure
            for _, process, _ in processes:
                if process.poll() is None:
                    process.kill()
            for _, process, log_handle in processes:
                process.wait()
                log_handle.close()
            failure_dir = Path(args.output_dir) / "collection_failures" / root.name
            shutil.copytree(root, failure_dir, dirs_exist_ok=True)
            temp_context.cleanup()
            if reason == "gpu_startup":
                raise RuntimeError(
                    f"Transient Isaac GPU startup failure in worker {worker_id}; logs: {failure_dir}"
                )
            if reason == "timeout":
                raise RuntimeError(
                    f"Collection worker {worker_id} exceeded {worker_timeout_seconds}s; logs: {failure_dir}"
                )
            log_path = failure_dir / f"worker_{worker_id:02d}" / "worker.log"
            log_tail = log_path.read_text(errors="replace")[-8000:] if log_path.is_file() else ""
            raise RuntimeError(
                f"Collection worker {worker_id} exited with code "
                f"{processes[worker_id][1].returncode}; logs: {failure_dir}\n{log_tail}"
            )
        for _, process, log_handle in processes:
            process.wait()
            log_handle.close()

        merged = {
            "collected_steps": 0, "saved_episodes": 0, "discarded_episodes": 0,
            "discarded_steps": 0,
            "collection_rounds_completed": 0,
            "collection_worker_rounds_completed": [],
            "collection_round_summaries": [],
            "collection_sim_steps": 0,
            "collection_worker_sim_steps": [],
            "expert_probability": dagger_cfg.expert_probability(max(epoch, 0)),
            "keep_ratio": float(dagger_cfg.keep_ratio),
            "teacher_mix_clean_reference_envs": 0,
            "teacher_mix_mixed_envs": 0,
            "expert_execution_fraction": 0.0, "collection_num_workers": worker_count,
            "collection_simulator_recreated": 1.0,
            "collection_phase": "bootstrap" if is_bootstrap else "epoch",
            "collection_target_steps": target,
            "collection_worker_target_steps": step_counts,
            "collection_worker_num_envs": env_counts,
            "collection_worker_devices": [
                devices[worker_id] if devices else args.device
                for worker_id in range(worker_count)
            ],
            "collection_worker_controller_assignments": controller_assignments,
            "shuffle_seqs": bool(dagger_cfg.shuffle_seqs),
            "sequence_permutation": sequence_permutation,
            "collection_trajectory_validation": float(dagger_cfg.collection_trajectory_validation),
            "training_action_target": (
                "executed_action"
                if dagger_cfg.use_actual_condition
                else "expert_action"
            ),
            "training_condition_source": (
                "reference_anchor_plus_actual_hindsight_condition"
                if (
                    dagger_cfg.use_actual_condition
                    and dagger_cfg.rollout_mode == "teacher_mix"
                    and dagger_cfg.keep_ratio > 0.0
                )
                else "actual_hindsight_condition"
                if dagger_cfg.use_actual_condition
                else "reference_motion_condition"
            ),
            "expert_rollout_envs": 0,
            "student_rollout_envs": 0,
            "collection_expert_rollout_steps": 0,
            "collection_student_rollout_steps": 0,
            "collection_mixed_rollout_steps": 0,
            "collection_expert_rollout_episodes": 0,
            "collection_student_rollout_episodes": 0,
            "collection_mixed_rollout_episodes": 0,
            "replay_source": (
            "fresh_current_collection_only"
                if dagger_cfg.data_mode == "fresh"
                else "cumulative_buffer"
            ),
            "executed_actions": 0,
            "video_path": None,
        }
        weighted_expert_fraction = 0.0
        for worker_id in range(worker_count):
            payload_path = root / f"worker_{worker_id:02d}" / "worker_payload.tmp"
            if not payload_path.is_file():
                worker_log = root / f"worker_{worker_id:02d}" / "worker.log"
                log_tail = (
                    worker_log.read_text(errors="replace")[-12000:]
                    if worker_log.is_file()
                    else "<worker log missing>"
                )
                failure_dir = Path(args.output_dir) / "collection_failures" / root.name
                shutil.copytree(root, failure_dir, dirs_exist_ok=True)
                temp_context.cleanup()
                raise RuntimeError(
                    f"collection worker {worker_id} exited successfully but did "
                    f"not write {payload_path.name}; logs: {failure_dir}\n{log_tail}"
                )
            with payload_path.open("rb") as handle:
                payload = pickle.load(handle)
            if os.getenv("OHM_AUDIT_PC") == "1":
                import numpy as np
                records = payload["episode_records"]
                ep = max(records, key=lambda e:len(e[0]["expert_action"]))[0]
                np.savez_compressed(args.output_dir / "audit.npz", **ep)
                for sample in payload_path.parent.glob("frame_*.npz"):
                    shutil.copyfile(sample,args.output_dir / sample.name)
                shutil.copyfile(payload_path.parent / "worker.log",args.output_dir / "audit.log")
            # Worker payloads are IPC only. Release their disk blocks as soon
            # as the parent has deserialized them; the surrounding temporary
            # directory also guarantees cleanup on failure/process exit.
            payload_path.unlink(missing_ok=True)
            worker_collection = payload.get("collection", {})
            merged["collection_worker_rounds_completed"].append(
                int(worker_collection.get("collection_rounds_completed", 0))
            )
            merged["collection_worker_sim_steps"].append(
                int(worker_collection.get("collection_sim_steps", 0))
            )
            merged["collection_round_summaries"].append(
                {
                    "worker_id": worker_id,
                    "rounds": worker_collection.get(
                        "collection_round_summaries", []
                    ),
                }
            )
            for key in (
                "collected_steps", "saved_episodes", "discarded_episodes",
                "discarded_steps",
                "expert_rollout_envs", "student_rollout_envs", "executed_actions",
                "collection_expert_rollout_steps",
                "collection_student_rollout_steps",
                "collection_mixed_rollout_steps",
                "collection_expert_rollout_episodes",
                "collection_student_rollout_episodes",
                "collection_mixed_rollout_episodes",
                "teacher_mix_clean_reference_envs",
                "teacher_mix_mixed_envs",
            ):
                merged[key] += int(worker_collection.get(key, 0))
            executed = int(worker_collection.get("executed_actions", 0))
            weighted_expert_fraction += (
                float(worker_collection.get("expert_execution_fraction", 0.0))
                * executed
            )
            records = payload.get("episode_records")
            if records is None:
                # Backward compatibility for collection payloads written
                # before rollout-controller metadata was introduced.
                records = [
                    (episode, "online", "mixed")
                    for episode in payload.get("episodes", [])
                ]
            for episode, provenance, rollout_controller in records:
                replay.add_episode(
                    episode,
                    provenance=provenance,
                    rollout_controller=rollout_controller,
                )
            if not merged["video_path"]:
                worker_video = worker_collection.get("video_path")
                if isinstance(worker_video, str) and worker_video:
                    source_video = Path(worker_video)
                    if not source_video.is_absolute():
                        source_video = PROJECT_ROOT / source_video
                    video_dir = Path(args.output_dir) / "videos"
                    video_dir.mkdir(parents=True, exist_ok=True)
                    destination = video_dir / (
                        f"collection_epoch_{epoch:04d}_{source_video.name}"
                    )
                    shutil.move(str(source_video), str(destination))
                    merged["video_path"] = str(destination)
        merged["collection_rounds_completed"] = max(
            merged["collection_worker_rounds_completed"], default=0
        )
        merged["collection_sim_steps"] = sum(
            merged["collection_worker_sim_steps"]
        )
        merged["expert_execution_fraction"] = weighted_expert_fraction / max(
            int(merged["executed_actions"]), 1
        )
        if dagger_cfg.rollout_mode == "teacher_mix":
            scheduled_probability = float(
                dagger_cfg.expert_probability(max(epoch, 0))
            )
            keep_ratio = float(dagger_cfg.keep_ratio)
            merged["teacher_mix_expected_expert_execution_fraction"] = (
                keep_ratio + (1.0 - keep_ratio) * scheduled_probability
            )
        if dagger_cfg.rollout_mode == "half_half":
            partition_envs = int(merged["expert_rollout_envs"]) + int(
                merged["student_rollout_envs"]
            )
            merged["expert_probability"] = int(
                merged["expert_rollout_envs"]
            ) / max(partition_envs, 1)
        merged["trajectory_validation_stats"] = {"initial_valid": 0, "initial_invalid": 0, "replaced": 0, "final_valid": 0}
        temp_context.cleanup()
        return merged

    return collect


def _evaluation_worker_command(
    *,
    args: argparse.Namespace,
    worker_dir: Path,
    latest_checkpoint_path: Path,
    eval_epoch: int,
    worker_device: str | None,
    expert_overrides: list[str],
) -> list[str]:
    """Build a clean, pure-student, reference-condition eval command."""
    command = [
        sys.executable,
        str(Path(__file__).resolve()),
        "--expert-checkpoint",
        str(args.expert_checkpoint),
        "--student-config-name",
        str(args.student_config_name),
        "--student-checkpoint",
        str(latest_checkpoint_path),
        "--output-dir",
        str(worker_dir),
        "--num-envs",
        str(args.num_envs),
        "--num-epochs",
        "1",
        "--steps-per-epoch",
        "1",
        "--buffer-capacity",
        str(max(int(args.buffer_capacity), 1)),
        "--bc-prefill-steps",
        "0",
        "--min-buffer-size-before-training",
        "0",
        "--logging-backend",
        "none",
        "--rollout-mode",
        "pure_student",
        "--no-shuffle-seqs",
        "--data-mode",
        "buffer_sample",
        "--no-require-expert-labels",
        "--no-use-actual-condition",
        "--eval-only",
        "--eval-output",
        str(worker_dir / "eval_result.json"),
        "--eval-epoch",
        str(eval_epoch),
        "--eval-interval-epochs",
        "1",
        "--eval-num-episodes",
        str(args.eval_num_episodes),
        "--object-pos-error-mode", args.object_pos_error_mode,
        "--consecutive-failure-steps", str(args.consecutive_failure_steps),
        "--object-translation-m", str(args.object_translation_m),
        "--object-rotation-rad", str(args.object_rotation_rad),
        "--reference-gravity-error", str(args.reference_gravity_error),
        "--eval-video-interval-epochs",
        str(args.eval_video_interval_epochs),
        "--video-interval-epochs",
        "0",
        "--video-steps",
        str(args.video_steps),
        "--video-width",
        str(args.video_width),
        "--video-height",
        str(args.video_height),
        "--video-camera-mode",
        str(args.video_camera_mode),
        "--seed",
        str(args.seed),
    ]
    for override in args.student_override:
        command.extend(["--student-override", str(override)])
    command.append("--headless" if args.headless else "--no-headless")
    if worker_device:
        command.extend(["--device", worker_device])
    for path in args.object_pointcloud_path:
        command.extend(["--object-pointcloud-path", str(path)])
    command.extend(["--robot-pointcloud-path", str(args.robot_pointcloud_path)])
    command.extend(["--robot-pointcloud-mode", str(args.robot_pointcloud_mode)])
    command.extend(["--obs-object-points", str(args.obs_object_points)])
    command.extend(["--obs-robot-points", str(args.obs_robot_points)])
    command.extend(["--obs-terrain-points", str(args.obs_terrain_points)])
    command.extend(["--cond-object-points", str(args.cond_object_points)])
    command.extend(["--cond-terrain-points", str(args.cond_terrain_points)])
    command.extend(
        [
            "--object-condition-timestep-offset",
            str(args.object_condition_timestep_offset),
        ]
    )
    # The parent expert overrides describe the collection environment and may
    # already contain trajectory/noise/randomization options. Tyro rejects an
    # option supplied twice, even when a later value is meant to override it.
    # Remove every option owned by the clean-eval preset before appending its
    # single authoritative value below.
    clean_eval_options = {
        "--command.setup-terms.motion-command.params.motion-config.randomize-trajectory",
        "--command.setup-terms.motion-command.params.motion-config.validate-trajectory",
        "--command.setup-terms.motion-command.params.motion-config.noise-to-initial-pose.overall-noise-scale",
        "--command.setup-terms.motion-command.params.motion-config.noise-to-initial-pose.randomize-robot-initial-pose",
        "--command.setup-terms.motion-command.params.motion-config.start-at-timestep-zero-prob",
        "--simulator.config.randomize-object-scale",
    }
    filtered_overrides: list[str] = []
    skip_value = False
    for token in expert_overrides:
        if skip_value:
            skip_value = False
            continue
        option = token.split("=", 1)[0]
        if option in clean_eval_options:
            # Launcher-generated options use a following value; support the
            # self-contained --option=value form as well.
            skip_value = "=" not in token
            continue
        filtered_overrides.append(token)
    command.extend(filtered_overrides)
    # Do not inherit collection or RL-training randomization. This mirrors the
    # clean standalone distill eval while keeping normal termination enabled so
    # mean episode length and success/completion remain meaningful.
    command.extend(
        [
            "randomization:g1-29dof-wbt-minimal",
            "--command.setup-terms.motion-command.params.motion-config.randomize-trajectory",
            "False",
            "--command.setup-terms.motion-command.params.motion-config.validate-trajectory",
            "False",
            "--command.setup-terms.motion-command.params.motion-config.noise-to-initial-pose.overall-noise-scale",
            "0.0",
            "--command.setup-terms.motion-command.params.motion-config.noise-to-initial-pose.randomize-robot-initial-pose",
            "False",
            "--command.setup-terms.motion-command.params.motion-config.start-at-timestep-zero-prob",
            "1.0",
            "--simulator.config.randomize-object-scale",
            "False",
        ]
    )
    return command


def make_isolated_evaluation_round(
    *,
    args: argparse.Namespace,
    dagger_cfg: DAggerConfig,
    expert_overrides: list[str],
) -> Callable[[int], dict[str, object]]:
    """Run clean student evaluation without creating a simulator in parent."""

    def evaluate(epoch: int) -> dict[str, object]:
        latest_checkpoint = Path(getattr(args, "checkpoint_dir", Path(args.output_dir) / "checkpoints")) / "latest.ckpt"
        if not latest_checkpoint.is_file():
            raise FileNotFoundError(
                f"Evaluation worker requires {latest_checkpoint}"
            )
        temp_context = tempfile.TemporaryDirectory(
            dir="/dev/shm" if Path("/dev/shm").is_dir() else None,
            prefix=f"ohm_dagger_eval_epoch_{epoch:04d}_",
        )
        root = Path(temp_context.name)
        devices = list(dagger_cfg.worker_devices)
        # Workers no longer have dedicated expert/student roles. Keep eval on
        # worker/device 0; the eval policy itself is explicitly pure_student.
        eval_device = devices[0] if devices else args.device
        isaac_device, clear_cuda_visibility = _isaac_worker_device(eval_device)
        command = _evaluation_worker_command(
            args=args,
            worker_dir=root,
            latest_checkpoint_path=latest_checkpoint,
            eval_epoch=epoch,
            worker_device=isaac_device,
            expert_overrides=expert_overrides,
        )
        log_path = root / "eval_worker.log"
        eval_env = {**os.environ, "OHM_DAGGER_SINGLE_GPU_RENDER": "1"}
        if clear_cuda_visibility:
            eval_env.pop("CUDA_VISIBLE_DEVICES", None)
        with log_path.open("wb") as log_handle:
            process = subprocess.run(
                command,
                cwd=str(PROJECT_ROOT),
                env=eval_env,
                stdout=log_handle,
                stderr=subprocess.STDOUT,
                check=False,
            )
        if process.returncode != 0:
            log_tail = log_path.read_text(errors="replace")[-12000:]
            failure_log = (
                Path(args.output_dir)
                / f"eval_worker_epoch_{epoch + 1:04d}_failed.log"
            )
            shutil.copy2(log_path, failure_log)
            temp_context.cleanup()
            raise RuntimeError(
                f"Isolated student eval failed with code {process.returncode}\n"
                f"Full worker log: {failure_log}\n"
                f"{log_tail}"
            )
        result_path = root / "eval_result.json"
        if not result_path.is_file():
            log_tail = log_path.read_text(errors="replace")[-12000:]
            temp_context.cleanup()
            raise RuntimeError(
                "Evaluation worker exited without eval_result.json\n"
                f"{log_tail}"
            )
        result: dict[str, object] = json.loads(result_path.read_text())
        source_video_value = result.get("eval/video_path")
        if isinstance(source_video_value, str) and source_video_value:
            source_video = Path(source_video_value)
            if source_video.is_file():
                video_dir = Path(args.output_dir) / "eval_videos"
                video_dir.mkdir(parents=True, exist_ok=True)
                destination = video_dir / (
                    f"eval_epoch_{epoch + 1:04d}_{source_video.name}"
                )
                shutil.move(str(source_video), str(destination))
                result["eval/video_path"] = str(destination)
        result.update(
            {
                "eval/policy": "pure_student",
                "eval/condition_source": "reference_motion",
                "eval/randomize_trajectory": 0.0,
                "eval/validate_trajectory": 0.0,
                "eval/overall_noise_scale": 0.0,
                "eval/startup_randomization": 0.0,
            }
        )
        eval_log_path = Path(args.output_dir) / "eval_metrics.jsonl"
        with eval_log_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(result) + "\n")
        temp_context.cleanup()
        return result

    return evaluate

def main() -> None:
    init_eval_logging()
    args, expert_overrides = parse_args()
    groups = None
    if args.expert_groups is not None:
        from ohm.distill.dagger.multi_expert import load_groups
        if args.collection_only or args.eval_only:
            raise ValueError("--expert-groups is a training-parent option; workers use one expert")
        if args.expert_checkpoint or args.object_pointcloud_path:
            raise ValueError("Put expert checkpoints and object pointclouds in --expert-groups")
        if args.bc_prefill_steps != 0:
            raise ValueError("Multi-expert training currently requires --bc-prefill-steps 0")
        groups = load_groups(args.expert_groups, project_root=PROJECT_ROOT, num_envs=args.num_envs)
        args.expert_checkpoint = groups[0]["expert_checkpoint"]
        if args.steps_per_epoch < args.num_workers:
            raise ValueError("Per-group steps-per-epoch must be >= num-workers")
        if args.collect_steps_before_training is not None and args.collect_steps_before_training < args.num_workers:
            raise ValueError("Per-group bootstrap steps must be >= num-workers")
    requested_student_cfg = compose_student_config(
        args.student_config_name, args.student_override
    )
    _resolve_collection_defaults(args, requested_student_cfg)
    expert_overrides = _merge_student_camera_overrides(
        expert_overrides, requested_student_cfg
    )
    dagger_cfg = build_dagger_config(args)
    if args.resume_epoch_from < 0 or args.resume_epoch_from >= dagger_cfg.num_epochs:
        raise ValueError("resume_epoch_from must be >= 0 and less than num_epochs")
    if args.resume_epoch_from > 0 and args.student_checkpoint is None:
        raise ValueError("resume_epoch_from requires --student-checkpoint")
    pc_contract = build_pointcloud_contract(args)
    validate_paths(args, pc_contract)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    plan = {
        "expert_groups": groups,
        "expert_schedule": args.expert_schedule if groups else None,
        "steps_per_epoch_scope": "per_group" if groups else "global",
        "expert_checkpoint": args.expert_checkpoint,
        "student_checkpoint": (
            str(args.student_checkpoint.resolve()) if args.student_checkpoint else None
        ),
        "output_dir": str(args.output_dir.resolve()),
        "resume_epoch_from": int(args.resume_epoch_from),
        "resume_optimizer": bool(args.resume_optimizer),
        # Vid2Dex semantics: this is num_envs per collection worker.
        "num_envs_per_worker": args.num_envs,
        "training_device": args.device,
        "eval_only": bool(args.eval_only),
        "collection_only": bool(args.collection_only),
        "main_process_simulator": bool(args.eval_only or args.collection_only),
        "collection_worker_controller_assignments": [
            "env_split"
        ] * int(dagger_cfg.num_workers),
        "dagger": dagger_cfg.to_dict(),
        "pointcloud": pc_contract.__dict__,
        "expert_config_overrides": expert_overrides,
    }
    plan_name = (
        f"launch_plan_resume_epoch_{args.resume_epoch_from:04d}.json"
        if args.resume_epoch_from > 0 else "launch_plan.json"
    )
    (args.output_dir / plan_name).write_text(
        json.dumps(plan, indent=2), encoding="utf-8"
    )
    print(json.dumps(plan, indent=2))
    if args.dry_run:
        print("[DAgger] dry-run complete; models and simulator were not loaded.")
        return

    if not args.expert_checkpoint and expert_overrides:
        raise ValueError("Expert environment overrides require an expert checkpoint config")

    # Worker/eval mode owns IsaacSim and the RL expert. The regular training
    # process takes the simulator-free path below.
    if args.collection_only or args.eval_only:
        checkpoint_cfg = CheckpointConfig(checkpoint=args.expert_checkpoint)
        saved_cfg, saved_wandb_path = load_saved_experiment_config(checkpoint_cfg)
        config = tyro.cli(
            ExperimentConfig,
            default=saved_cfg,
            args=expert_overrides,
            description="Override the saved OHM expert/environment config for DAgger.",
            config=TYRO_CONIFG,
        )
        # Sitting experts use BadTrackingGroundMotion in their play environment.
        # Keep that saved termination rule for both collection and evaluation.
        if "wbt_manager_sitting" not in str(saved_cfg.env_class) and "/sitting_experts/" not in str(args.expert_checkpoint):
            tracking = config.termination.terms["bad_tracking"]
            tracking = replace(
                tracking,
                func="ohm.rl.managers.termination.terms.wbt:DAggerBadTracking",
                params={**tracking.params,
                        "bad_object_ori_threshold": args.object_rotation_rad,
                        "bad_object_pos_threshold": args.object_translation_m,
                        "bad_ref_ori_threshold": args.reference_gravity_error,
                        "object_pos_error_mode": args.object_pos_error_mode,
                        "consecutive_failure_steps": args.consecutive_failure_steps},
            )
            config = replace(config, termination=replace(
                config.termination, terms={**config.termination.terms, "bad_tracking": tracking}
            ))
        config = replace(config, logger=build_simulation_logger(args, dagger_cfg))
        object.__setattr__(config, "use_pc", True)
        object.__setattr__(config.training, "num_envs", args.num_envs)
        object.__setattr__(config.training, "headless", args.headless)
        object.__setattr__(config.training, "seed", args.seed)
        object.__setattr__(config.training, "export_onnx", False)
        os.environ["HEADLESS"] = "1" if args.headless else "0"

        env = None
        simulation_app = None
        try:
            env, device, simulation_app = setup_simulation_environment(
                config, device=args.device, allow_pc=True
            )
            # A saved simulator timeout (often 10 s) must not truncate a longer
            # reference. Collection/eval already stop at motion end or tracking failure.
            motion_command = env.command_manager.get_state("motion_command")
            reference_lengths = (motion_command.motion.motion_end_idx
                                 - motion_command.motion.motion_start_idx)
            reference_horizon = int(reference_lengths.max().item()) + 1
            old_horizon = int(env.max_episode_length)
            env.max_episode_length = max(old_horizon, reference_horizon)
            env.max_episode_length_s = float(env.max_episode_length * env.dt)
            print(f"[DAgger] timeout horizon: {old_horizon} -> {env.max_episode_length} steps; "
                  f"longest reference={reference_horizon - 1}", flush=True)
            expert_policy = None
            expert_actor_obs_keys: list[str] = []
            if args.collection_only:
                algo_class = get_class(config.algo._target_)
                expert = algo_class(
                    device=device, env=env, config=config.algo.config,
                    log_dir=None, multi_gpu_cfg=None,
                )
                expert.setup()
                expert.attach_checkpoint_metadata(saved_cfg, saved_wandb_path)
                expert.load(str(load_checkpoint(args.expert_checkpoint, str(args.output_dir))))
                expert._eval_mode()
                expert_policy = expert.get_inference_policy()
                expert_actor_obs_keys = list(getattr(expert, "actor_obs_keys", []))

            student, student_cfg, _ = load_student(
                checkpoint=args.student_checkpoint,
                device=device,
                config_name=args.student_config_name,
                config_overrides=args.student_override,
            )
            optimizer = make_optimizer(student, student_cfg, dagger_cfg.student_lr)
            object_paths = pc_contract.object_pointcloud_paths or tuple(_object_mesh_paths(env))
            runtime_contract = replace(
                pc_contract, object_pointcloud_paths=tuple(str(path) for path in object_paths)
            )
            state_builder = PolicyStateBuilder(env, student_cfg, runtime_contract)
            replay = DAggerReplayBuffer(dagger_cfg.buffer_capacity, dagger_cfg.seed)
            worker_cfg = (
                dagger_cfg
                if args.collection_only
                else replace(dagger_cfg, require_expert_labels=False)
            )
            trainer = DAggerTrainer(
                env=env,
                expert_policy=expert_policy,
                expert_actor_obs_keys=expert_actor_obs_keys,
                student_model=student,
                student_cfg=student_cfg,
                optimizer=optimizer,
                replay=replay,
                state_builder=state_builder,
                cfg=worker_cfg,
                output_dir=args.output_dir,
                logger=None,
            )
            if args.collection_only:
                if args.collection_output is None:
                    raise ValueError("--collection-only requires --collection-output")
                print(
                    "[DAgger worker] starting collection: "
                    f"assignment=env_split, keep_ratio={dagger_cfg.keep_ratio}, "
                    f"envs={args.num_envs}, target_steps={dagger_cfg.steps_per_epoch}",
                    flush=True,
                )
                try:
                    collection = trainer.collect_epoch(epoch=int(args.collection_epoch))
                except BaseException as exc:
                    print(
                        "[DAgger worker] collection aborted: "
                        f"{type(exc).__name__}: {exc!r}",
                        flush=True,
                    )
                    raise
                payload = {
                    "episode_records": list(trainer.replay.episode_records),
                    "collection": collection,
                }
                args.collection_output.parent.mkdir(parents=True, exist_ok=True)
                with args.collection_output.open("wb") as handle:
                    pickle.dump(payload, handle, protocol=pickle.HIGHEST_PROTOCOL)
                    handle.flush()
                    os.fsync(handle.fileno())
                print(
                    "[DAgger worker] wrote payload: "
                    f"{args.collection_output} ({args.collection_output.stat().st_size} bytes)",
                    flush=True,
                )
            else:
                evaluation = trainer.evaluate_student(epoch=int(args.eval_epoch))
                if args.eval_output is not None:
                    args.eval_output.parent.mkdir(parents=True, exist_ok=True)
                    args.eval_output.write_text(
                        json.dumps(evaluation), encoding="utf-8"
                    )
                else:
                    dagger_logger = DAggerLogger(
                        backend=dagger_cfg.logging_backend,
                        output_dir=args.output_dir,
                        config=plan,
                        wandb_project=dagger_cfg.wandb_project,
                        wandb_name=dagger_cfg.wandb_name or args.output_dir.name,
                        wandb_entity=dagger_cfg.wandb_entity,
                        wandb_group=dagger_cfg.wandb_group,
                        wandb_mode=dagger_cfg.wandb_mode,
                    )
                    dagger_logger.log(evaluation, step=0)
                    eval_video_path = evaluation.get("eval/video_path")
                    if isinstance(eval_video_path, str):
                        dagger_logger.log_video(
                            eval_video_path, step=0, key="eval_video"
                        )
                    dagger_logger.close()
        except BaseException:
            # IsaacSim shutdown can exit the process before Python prints the
            # original exception. Flush it before closing the simulator.
            import traceback
            traceback.print_exc()
            sys.stderr.flush()
            raise
        finally:
            if env is not None:
                close_simulation_app(simulation_app)
        return

    if not dagger_cfg.recreate_simulator_each_collection:
        raise ValueError(
            "Simulator-free DAgGER training requires "
            "recreate_simulator_each_collection=true"
        )

    # Main training process: student + optimizer + replay only. It never loads
    # the expert config/model and never creates IsaacSim.
    training_device = args.device or (
        dagger_cfg.worker_devices[0]
        if dagger_cfg.worker_devices
        else ("cuda:0" if torch.cuda.is_available() else "cpu")
    )
    student, student_cfg, checkpoint_payload = load_student(
        checkpoint=args.student_checkpoint,
        device=training_device,
        config_name=args.student_config_name,
        config_overrides=args.student_override,
    )
    resume_states = None
    if args.resume_epoch_from > 0:
        if checkpoint_payload is None:
            raise ValueError("Resume requested without a checkpoint payload")
        resume_states = checkpoint_payload.get("state_dicts", {})
        if "model" not in resume_states:
            raise KeyError("Resume checkpoint has no raw student model state")
        student.load_state_dict(resume_states["model"])
        # LinearNormalizer rebuilds its entries on CPU while loading state.
        student.to(training_device)
        saved_epoch = int(checkpoint_payload.get("epoch", -1))
        if saved_epoch + 1 != args.resume_epoch_from:
            print(
                f"[DAgger] resume schedule starts at {args.resume_epoch_from}, "
                f"but checkpoint was saved after epoch {saved_epoch + 1}; "
                "using the explicit schedule epoch.", flush=True,
            )
    optimizer = make_optimizer(student, student_cfg, dagger_cfg.student_lr)
    if args.resume_epoch_from > 0 and args.resume_optimizer:
        if "optimizer" not in resume_states:
            raise KeyError("Resume checkpoint has no optimizer state; use --no-resume-optimizer")
        optimizer.load_state_dict(resume_states["optimizer"])
        for group in optimizer.param_groups:
            group["lr"] = float(dagger_cfg.student_lr)
    if groups:
        from ohm.distill.dagger.multi_expert import GroupedReplayBuffer
        replay = GroupedReplayBuffer(dagger_cfg.buffer_capacity, dagger_cfg.seed,
                                     [group["name"] for group in groups])
    else:
        replay = DAggerReplayBuffer(dagger_cfg.buffer_capacity, dagger_cfg.seed)
    dagger_logger = DAggerLogger(
        backend=dagger_cfg.logging_backend,
        output_dir=args.output_dir,
        config=plan,
        wandb_project=dagger_cfg.wandb_project,
        wandb_name=dagger_cfg.wandb_name or args.output_dir.name,
        wandb_entity=dagger_cfg.wandb_entity,
        wandb_group=dagger_cfg.wandb_group,
        wandb_mode=dagger_cfg.wandb_mode,
    )
    resume_source_dir = args.student_checkpoint.resolve().parent.parent if args.student_checkpoint else None
    same_run_dir = (resume_source_dir is not None and resume_source_dir == args.output_dir.resolve())
    prior_best_rank = _resume_best_rank(resume_source_dir) if args.resume_epoch_from > 0 and same_run_dir else None
    trainer = DAggerTrainer(
        env=None,
        expert_policy=None,
        expert_actor_obs_keys=[],
        student_model=student,
        student_cfg=student_cfg,
        optimizer=optimizer,
        replay=replay,
        state_builder=None,
        cfg=dagger_cfg,
        output_dir=args.output_dir,
        logger=dagger_logger,
        collection_round=None,
        resume_epoch_from=args.resume_epoch_from,
        initial_best_eval_rank=prior_best_rank,
    )
    if args.resume_epoch_from > 0:
        trainer.global_step = int(checkpoint_payload.get("global_step", 0))
        if trainer.ema_model is not None:
            if "ema_model" not in resume_states:
                raise KeyError("Resume checkpoint has no EMA model state")
            trainer.ema_model.load_state_dict(resume_states["ema_model"])
            trainer.ema_model.to(training_device)
            trainer.ema.optimization_step = trainer.global_step
            trainer.ema.decay = trainer.ema.get_decay(trainer.global_step)
        print(
            f"[DAgger] restored raw model, EMA, "
            f"{'optimizer' if args.resume_optimizer else 'fresh optimizer'}, "
            f"global_step={trainer.global_step}; replay starts empty; "
            f"best_rank={'previous run' if prior_best_rank else 'new run'}",
            flush=True,
        )
    if args.resume_epoch_from > 0:
        latest_path = args.output_dir.resolve() / "checkpoints" / "latest.ckpt"
        source_path = args.student_checkpoint.resolve()
        if same_run_dir and latest_path.is_file():
            backup = latest_path.with_name(
                f"latest_before_resume_epoch_{args.resume_epoch_from:04d}.ckpt"
            )
            if not backup.exists():
                try:
                    os.link(latest_path, backup)
                except OSError:
                    shutil.copy2(latest_path, backup)
                print(f"[DAgger] preserved pre-resume latest: {backup}", flush=True)
        elif latest_path.exists():
            raise FileExistsError(
                f"New output directory already has {latest_path}; choose an empty OUTPUT_DIR"
            )
        if source_path != latest_path:
            # Collection workers always load output_dir/checkpoints/latest.ckpt.
            # Seed that path with the selected best/other checkpoint before
            # the first resumed collection, without touching the source file.
            trainer._save(epoch=args.resume_epoch_from - 1, name="latest.ckpt")
            print(f"[DAgger] seeded collection checkpoint: {latest_path}", flush=True)
    del checkpoint_payload, resume_states
    trainer.collection_round = make_isolated_collection_round(
        trainer=trainer,
        args=args,
        dagger_cfg=dagger_cfg,
        expert_overrides=expert_overrides,
    )
    if int(dagger_cfg.eval_interval_epochs) > 0:
        trainer.evaluation_round = make_isolated_evaluation_round(
            args=args,
            dagger_cfg=dagger_cfg,
            expert_overrides=expert_overrides,
        )
    if groups:
        from ohm.distill.dagger.multi_expert import make_rounds
        trainer.collection_round, trainer.evaluation_round = make_rounds(
            api=sys.modules[__name__], trainer=trainer, args=args,
            dagger_cfg=dagger_cfg, expert_overrides=expert_overrides, groups=groups,
        )
    trainer.train()


if __name__ == "__main__":
    main()
