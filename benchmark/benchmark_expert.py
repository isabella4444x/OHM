"""RL expert benchmark with the DP3 benchmark's jobs, thresholds and output schema.

Run: python benchmark/benchmark_expert.py run --manifest benchmark/benchmark_expert_manifest.json --output-dir results/benchmark/expert --gpus 0 --num-workers 1
Recompute: python benchmark/benchmark_expert.py recompute --input results/benchmark/expert/benchmark_results.json

Climbing:
python benchmark/benchmark_expert.py run \
  --manifest benchmark/benchmark_expert_climbing_manifest.json \
  --output-dir results/benchmark/expert/climbing_experts_1009 \
  --gpus 4,5 --num-workers 2 \
  --object-translation-m none \
  --object-rotation-rad none \
  --video --video-length 1200
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from dataclasses import replace
from collections import defaultdict

import numpy as np
import torch
import tyro

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from benchmark import benchmark_dp3 as common
from ohm.rl.config_types.experiment import ExperimentConfig
from ohm.rl.config_types.command import MotionConfig
from ohm.rl.config_types.termination import TerminationManagerCfg
from ohm.rl.config_types.randomization import RandomizationManagerCfg
from ohm.rl.config_types.video import FixedCameraConfig, CartesianCameraConfig
from ohm.rl.utils.eval_utils import CheckpointConfig, load_saved_experiment_config, load_checkpoint
from ohm.rl.utils.helpers import get_class
from ohm.rl.utils.tyro_utils import TYRO_CONIFG
from ohm.rl.managers.observation.terms.wbt import gravity_vector
from ohm.rl.managers.reward.terms.wbt import contact_mismatch as compute_contact_mismatch
from ohm.rl.utils.rotations import quat_error_magnitude, quat_rotate_inverse

_env_origins = common._env_origins
_reference_robot_tilt_error_rad = common._reference_robot_tilt_error_rad


def _state_metrics(env, eval_motion, args, device):
    """Same pre-action measurements as benchmark_dp3; thresholds are shared."""
    benchmark_step_metrics = {}
    if all(
        hasattr(eval_motion, name)
        for name in (
            "object_pos_w",
            "object_quat_w",
            "simulator_object_pos_w",
            "simulator_object_quat_w",
        )
    ) and bool(getattr(getattr(eval_motion, "motion", None), "has_object", False)):
        benchmark_step_metrics["object_translation_error_m"] = torch.norm(
            eval_motion.object_pos_w - eval_motion.simulator_object_pos_w,
            dim=-1,
        ).reshape(env.num_envs, -1).mean(dim=1)
        benchmark_step_metrics["object_height_error_m"] = torch.abs(
            eval_motion.object_pos_w[..., 2] - eval_motion.simulator_object_pos_w[..., 2]
        ).reshape(env.num_envs, -1).mean(dim=1)
        benchmark_step_metrics["object_xy_error_m"] = torch.norm(
            eval_motion.object_pos_w[..., :2] - eval_motion.simulator_object_pos_w[..., :2],
            dim=-1,
        ).reshape(env.num_envs, -1).mean(dim=1)
        benchmark_step_metrics["object_rotation_error_rad"] = quat_error_magnitude(
            eval_motion.object_quat_w,
            eval_motion.simulator_object_quat_w,
        ).reshape(env.num_envs, -1).mean(dim=1)
    if all(
        hasattr(eval_motion, name)
        for name in (
            "ref_pos_w",
            "robot_ref_pos_w",
            "body_pos_relative_w",
            "robot_body_pos_w",
        )
    ):
        benchmark_step_metrics["reference_height_error_m"] = torch.abs(
            eval_motion.ref_pos_w[:, -1] - eval_motion.robot_ref_pos_w[:, -1]
        )
        motion_projected_gravity = quat_rotate_inverse(
            eval_motion.ref_quat_w, gravity_vector(env), w_last=True
        )
        robot_projected_gravity = quat_rotate_inverse(
            eval_motion.robot_ref_quat_w, gravity_vector(env), w_last=True
        )
        benchmark_step_metrics["reference_gravity_z_error"] = torch.abs(
            motion_projected_gravity[:, 2] - robot_projected_gravity[:, 2]
        )
        benchmark_step_metrics["reference_gravity_error"] = torch.linalg.vector_norm(
            motion_projected_gravity - robot_projected_gravity, dim=-1
        )
        tracked_names = list(eval_motion.motion_cfg.body_names_to_track)
        key_names = (
            "left_ankle_roll_link",
            "right_ankle_roll_link",
            "left_wrist_yaw_link",
            "right_wrist_yaw_link",
        )
        key_indices = [
            tracked_names.index(name) for name in key_names if name in tracked_names
        ]
        body_height_errors = torch.abs(
            eval_motion.body_pos_relative_w[..., -1]
            - eval_motion.robot_body_pos_w[..., -1]
        )
        if key_indices:
            body_height_errors = body_height_errors[:, key_indices]
        benchmark_step_metrics["key_body_height_error_max_m"] = (
            body_height_errors.max(dim=1).values
        )

    robot_root_pos = eval_motion.robot_root_pos_w
    robot_root_quat = eval_motion.robot_root_quat_w
    reference_root_quat = eval_motion.root_quat_w
    origins = _env_origins(env)
    root_height = robot_root_pos[:, 2]
    if origins is not None:
        root_height = root_height - origins[:, 2]
    benchmark_step_metrics["robot_root_height_m"] = root_height
    robot_root_projected_gravity = quat_rotate_inverse(
        robot_root_quat, gravity_vector(env), w_last=True
    )
    benchmark_step_metrics["robot_tilt_rad"] = torch.acos(
        torch.clamp(-robot_root_projected_gravity[:, 2], -1.0, 1.0)
    )
    # Fall orientation is measured relative to the root orientation
    # actually used by this environment.  Comparing the two body-up
    # axes ignores a pure yaw error, which is tracking error rather
    # than a fall, while remaining valid for motions whose reference
    # legitimately bends or rolls far from upright.
    benchmark_step_metrics["reference_robot_tilt_error_rad"] = (
        _reference_robot_tilt_error_rad(
            reference_root_quat,
            robot_root_quat,
        )
    )

    finite_tensors = [
        robot_root_pos,
        robot_root_quat,
        eval_motion.robot_joint_pos,
        eval_motion.robot_joint_vel,
        eval_motion.robot_body_pos_w,
        eval_motion.robot_body_quat_w,
    ]
    if bool(getattr(getattr(eval_motion, "motion", None), "has_object", False)):
        object_states = env.simulator.all_root_states[
            eval_motion.object_indices_in_simulator
        ].reshape(env.num_envs, -1, 13)
        finite_tensors.extend(
            [
                eval_motion.simulator_object_pos_w,
                eval_motion.simulator_object_quat_w,
                object_states,
            ]
        )
    finite_state = torch.ones(env.num_envs, dtype=torch.bool, device=device)
    for value in finite_tensors:
        finite_state &= torch.isfinite(value).reshape(env.num_envs, -1).all(dim=1)
    benchmark_step_metrics["nan_condition"] = ~finite_state

    contact_fraction = compute_contact_mismatch(
        env,
        force_threshold=args.benchmark_contact_force_threshold,
    )
    benchmark_step_metrics["contact_mismatch_fraction"] = contact_fraction
    benchmark_step_metrics["contact_mismatch_any"] = contact_fraction > 0.0

    return benchmark_step_metrics


def _expert_config(args, tyro_args):
    saved, wandb_path = load_saved_experiment_config(CheckpointConfig(checkpoint=str(args.checkpoint)))
    # The common worker supplies an experiment preset for DP3. Here the RL
    # checkpoint is the default: preserve its actor observations and controller.
    overrides = [arg for arg in tyro_args if not arg.startswith("exp:")]
    config = tyro.cli(ExperimentConfig, default=saved, args=overrides, config=TYRO_CONIFG)
    motion_params = config.command.setup_terms["motion_command"].params
    if isinstance(motion_params["motion_config"], dict):
        motion_params["motion_config"] = MotionConfig(**motion_params["motion_config"])
    video_dir = args.output_dir / "videos"
    if args.video and config.robot.object.is_terrain:
        camera = CartesianCameraConfig(offset=[-2.0, 2.0, 1.0],
            target_offset=[0.0, 0.0, 0.3], smoothing=0.95, tracking_body_name="auto")
    elif args.video_camera_mode == "fixed":
        camera = FixedCameraConfig(position=common._parse_vec3(args.video_camera_position),
                                   target=common._parse_vec3(args.video_camera_target))
    else:
        camera = CartesianCameraConfig(offset=common._parse_vec3(args.video_camera_offset),
            target_offset=common._parse_vec3(args.video_camera_target_offset),
            smoothing=args.video_camera_smoothing, tracking_body_name=args.video_tracking_body)
    config = replace(config, logger=replace(config.logger, video=replace(config.logger.video,
        enabled=args.video, continuous=True, auto_start=False, interval=args.video_interval,
        video_length=args.video_length, width=args.video_width, height=args.video_height,
        save_dir=str(video_dir), upload_to_wandb=False,
        show_command_overlay=False, camera=camera)))
    if args.randomization_mode == "none":
        # The student DP3 benchmark uses a replicated scene for fixed assets.
        # The expert checkpoint may have disabled replication during training
        # for object randomization; restore the fixed-asset eval setting here.
        scene = replace(config.simulator.config.scene, replicate_physics=True)
        simulator = replace(config.simulator.config, scene=scene)
        config = replace(config, simulator=replace(config.simulator, config=simulator))
    if args.video:
        # Keep the fixed paper camera independent of the interactive viewer
        # tracker and hide reference-trajectory debug lines from the footage.
        viewer = replace(config.simulator.config.viewer, enable_tracking=False)
        simulator = replace(config.simulator.config, viewer=viewer)
        config = replace(config, simulator=replace(config.simulator, config=simulator))
        motion_cfg = config.command.setup_terms["motion_command"].params["motion_config"]
        config.command.setup_terms["motion_command"].params["motion_config"] = replace(
            motion_cfg, use_vis_traj=False)
    object.__setattr__(config, "use_pc", False)
    for key, value in dict(num_envs=args.num_envs, headless=args.headless,
                           seed=args.seed, export_onnx=False).items():
        object.__setattr__(config.training, key, value)
    if args.randomization_mode == "none":
        object.__setattr__(config, "randomization", RandomizationManagerCfg())
        common._disable_randomization(config)
    common._configure_trajectory_randomization(config,
        randomize_trajectory=args.randomize_trajectory,
        validate_trajectory=args.validate_trajectory)
    if args.no_terminate:
        object.__setattr__(config, "termination", TerminationManagerCfg())
    return config, saved, wandb_path


def run_expert_eval(argv):
    args, remaining = common._parse_eval_args(argv)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    common._set_all_seed(args.seed)
    config, saved, wandb_path = _expert_config(args, remaining)
    env = app = recorder = None
    try:
        common._install_isaaclab_51_plane_compat()
        env, device, app = common.setup_simulation_environment(config, device=args.device, allow_pc=False)
        common._restore_default_grid_visual()
        algo = get_class(config.algo._target_)(device=device, env=env,
            config=config.algo.config, log_dir=None, multi_gpu_cfg=None)
        algo.setup()
        algo.attach_checkpoint_metadata(saved, wandb_path)
        algo.load(str(load_checkpoint(str(args.checkpoint), str(args.output_dir))))
        algo._eval_mode()
        actor = algo.get_inference_policy()
        actor_keys = list(algo.actor_obs_keys)
        env.reset_all()
        obs = common._reset_eval_envs_without_advancing_motion(env)
        common._validate_motion_initialization(env)
        motion = common._motion_command(env)
        if motion is None:
            raise RuntimeError("RL expert benchmark requires the WBT motion command")
        recorder = getattr(env.simulator, "video_recorder", None)
        if args.video and recorder is None:
            raise RuntimeError("Video was requested but the simulator has no recorder")
        if args.video:
            recorder.start_recording(episode_id=0)
        buffers = defaultdict(list)
        ep_ret = torch.zeros(env.num_envs, device=device)
        ep_len = torch.zeros(env.num_envs, device=device)
        returns, lengths = [], []
        previous = None
        previous_valid = torch.zeros(env.num_envs, device=device, dtype=torch.bool)
        first_rollout_finished = torch.zeros(env.num_envs, device=device, dtype=torch.bool)
        wraps = resets = 0
        contact = getattr(motion.motion, "contact", None)
        contact_available = bool(getattr(env.simulator, "use_contact_match", False)
            and isinstance(contact, torch.Tensor) and contact.numel() > 0
            and getattr(motion.motion, "contact_part_names", [])
            and getattr(motion.motion, "contact_target_names", []))
        for step in range(args.num_eval_steps):
            signals = _state_metrics(env, motion, args, device)
            with torch.inference_mode():
                actions = actor({"actor_obs": torch.cat([obs[key] for key in actor_keys], dim=1)}).detach()
            signals["nan_condition"] |= ~torch.isfinite(actions).all(dim=-1)
            delta = torch.zeros_like(actions) if previous is None else actions - previous
            signals["action_delta_rms"] = torch.where(previous_valid,
                delta.square().mean(dim=-1).sqrt(),
                torch.full((env.num_envs,), float("nan"), device=device))
            previous = actions.clone()
            previous_valid.fill_(True)
            before_steps, before_ids = motion.time_steps.clone(), motion.motion_ids.clone()
            source_ids = getattr(motion, "fixed_motion_ids", before_ids).clone()
            obs, reward, done, _ = env.step({"actions": actions})
            wrapped = (motion.time_steps < before_steps) | (motion.motion_ids != before_ids)
            signals.update(reward=reward.reshape(-1), done=done.reshape(-1).bool(),
                motion_wrapped=wrapped.reshape(-1), motion_id=before_ids,
                source_motion_id=source_ids, motion_timestep=before_steps)
            for name, value in signals.items():
                buffers[name].append(value.detach().cpu().numpy().copy())
            ep_ret += reward
            ep_len += 1
            boundary = done.bool() | wrapped
            wraps += int((wrapped & ~done.bool()).sum())
            resets += int(done.bool().sum())
            if boundary.any():
                returns.extend(ep_ret[boundary].cpu().tolist())
                lengths.extend(ep_len[boundary].cpu().tolist())
                ep_ret[boundary] = 0
                ep_len[boundary] = 0
                previous_valid[boundary] = False
                ids = boundary.nonzero(as_tuple=False).flatten()
                env.action_manager.reset(ids)
                env.observation_manager.reset(ids)
                # Rebuild previous-action/history fields after a motion wrap;
                # do not advance every other environment's observation history.
                env.obs_buf_dict = env.observation_manager.compute(modify_history=False)
                env._post_compute_observations_callback()
                env._clip_observations()
                obs = env.obs_buf_dict
            first_rollout_finished |= boundary
            if step % 25 == 0:
                print(f"[expert] {step}/{args.num_eval_steps}", flush=True)
            if bool(torch.all(first_rollout_finished)):
                print("[expert] All environments completed their first rollout.", flush=True)
                break
        if not bool(torch.all(first_rollout_finished)):
            raise RuntimeError(
                f"Only {int(first_rollout_finished.sum())}/{env.num_envs} environments "
                f"finished their first rollout in {args.num_eval_steps} steps"
            )
        arrays = {name: np.stack(rows) for name, rows in buffers.items()}
        raw_meta = dict(format="ohm.dp3_benchmark_raw.v2", policy_type="rl_expert",
            checkpoint=str(args.checkpoint), num_envs=env.num_envs,
            num_eval_steps=args.num_eval_steps, seed=args.seed,
            actual_eval_steps=len(buffers["reward"]),
            state_error_timing="before_action", reward_and_boundary_timing="after_action",
            rotation_error_unit="radian", termination_disabled=args.no_terminate,
            randomization_mode=args.randomization_mode, randomize_trajectory=args.randomize_trajectory,
            validate_trajectory=args.validate_trajectory, contact_mismatch_available=contact_available,
            contact_force_threshold_n=args.benchmark_contact_force_threshold,
            contact_reference_source="final_per_env_motion_command", arrays=sorted(arrays))
        arrays["metadata_json"] = np.asarray(json.dumps(raw_meta))
        np.savez_compressed(args.benchmark_raw_npz, **arrays)
        metrics = dict(checkpoint=str(args.checkpoint), policy_type="rl_expert",
            actor_obs_keys=actor_keys, actor_obs_shapes={key:list(obs[key].shape[1:]) for key in actor_keys},
            action_dim=env.dim_actions, policy_predict_calls=len(buffers["reward"]),
            execution_n_action_steps=1, num_envs=env.num_envs, num_eval_steps=args.num_eval_steps,
            actual_eval_steps=len(buffers["reward"]),
            finished_episodes=len(returns), motion_wrap_resets=wraps, done_resets=resets,
            mean_reward=float(np.mean(returns)) if returns else 0.,
            mean_ep_length=float(np.mean(lengths)) if lengths else 0.,
            max_ep_length=float(max(lengths)) if lengths else 0.,
            min_ep_length=float(min(lengths)) if lengths else 0.,
            live_mean_reward=float(ep_ret.mean()), live_mean_ep_length=float(ep_len.mean()),
            termination_disabled=args.no_terminate, termination_terms=list(config.termination.terms),
            randomization_mode=args.randomization_mode, randomize_trajectory=args.randomize_trajectory,
            validate_trajectory=args.validate_trajectory, video_dir=str(args.output_dir/"videos") if args.video else None,
            benchmark_raw_npz=str(args.benchmark_raw_npz), benchmark_raw_format=raw_meta["format"],
            benchmark_contact_mismatch_available=contact_available)
        common._write_json_atomic(args.metrics_json, metrics)
        print(json.dumps(metrics, indent=2), flush=True)
        return metrics
    except BaseException:
        import traceback
        traceback.print_exc()
        sys.stderr.flush()
        raise
    finally:
        if recorder is not None:
            recorder.cleanup()
        if app is not None:
            common.close_simulation_app(app)


# Reuse the scheduler/recovery/result aggregation without invoking the DP3
# evaluator. Install the adapter inside each spawned worker as well.
_shared_worker = common.benchmark_worker
_shared_build_jobs = common.build_jobs


def expert_build_jobs(args):
    """Bind each manifest task to its Omniretarget RL checkpoint."""
    manifest, jobs = _shared_build_jobs(args)
    expert_groups_path = getattr(args, "expert_groups", None)
    checkpoint_by_group = None
    if expert_groups_path is not None:
        if args.checkpoint is not None:
            raise ValueError("Use either --expert-groups or --checkpoint, not both")
        groups_data = common._load_json(expert_groups_path)
        groups = groups_data.get("groups")
        if not isinstance(groups, list):
            raise ValueError("Expert groups file requires a groups list")
        checkpoint_by_group = {}
        for group in groups:
            name = str(group["name"])
            if name in checkpoint_by_group:
                raise ValueError(f"Duplicate expert group {name!r}")
            checkpoint_by_group[name] = common._project_path(group["expert_checkpoint"])
    resolved = []
    for job in jobs:
        checkpoint = (
            checkpoint_by_group[job.group]
            if checkpoint_by_group is not None else job.checkpoint
        )
        if checkpoint.suffix != ".pt":
            raise ValueError(
                f"{job.group}: expected an RL expert .pt checkpoint, got {checkpoint}. "
                "Pass --expert-groups for student Seen/Unseen manifests."
            )
        if not checkpoint.is_file():
            raise FileNotFoundError(f"{job.group}: expert checkpoint missing: {checkpoint}")
        resolved.append(replace(job, method="rl_expert", checkpoint=checkpoint))
    return manifest, resolved


def expert_worker(job, thresholds, include_partial, result_queue):
    common._run_eval = run_expert_eval
    _shared_worker(job, thresholds, include_partial, result_queue)


def main():
    common.benchmark_worker = expert_worker
    common.build_jobs = expert_build_jobs
    parser = common.build_parser()
    parser.description = __doc__
    run_parser = parser._subparsers._group_actions[0].choices["run"]
    run_parser.add_argument(
        "--expert-groups", type=Path, default=None,
        help="Task-to-checkpoint mapping from scripts/dagger/expert_groups*.json",
    )
    args = parser.parse_args()
    snapshot = common._capture_terminal_state()
    try:
        return int(args.func(args))
    finally:
        common._restore_terminal_state(snapshot)


if __name__ == "__main__":
    raise SystemExit(main())
