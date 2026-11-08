#!/usr/bin/env python3
"""Evaluate frozen default SONIC G1 ONNX policy in OHM object scenes.

The robot and object are initialized from each reference clip once. During the
rollout SONIC predicts robot PD joint targets; neither root nor object is replayed.
Uses the DP3 benchmark's raw-trace schema and offline termination statistics.

Run in the existing hssim Isaac Sim environment with onnxruntime installed. Set
SONIC_MODEL_DIR to the release folder containing model_encoder.onnx and
model_decoder.onnx, or use the default GR00T-WholeBodyControl checkout.

Example (on superman)::

    conda activate hssim
    python benchmark/benchmark_sonic.py run \
      --manifest benchmark/benchmark_manifest_all_obj_SEEN.json \
      --output-dir results/benchmark/sonic_baseline/seen --gpus 6
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import sys
import time
import traceback
from dataclasses import asdict, replace
from pathlib import Path
from queue import Empty
from typing import Any

import numpy as np
import torch
import tyro

import benchmark_dp3 as dp3


from sonic_adapter import SonicG1, MODEL
_POLICY = None

def _retarget_action(env: Any, motion: Any) -> torch.Tensor:
    global _POLICY
    if _POLICY is None:
        _POLICY = SonicG1(env, motion)
    return _POLICY.act(env, motion)


def _run_case(job: dp3.Job) -> dict[str, Any]:
    options = job.options
    num_envs = int(options.get("num_envs", 1))
    max_steps = int(options.get("num_eval_steps", 2000))
    seed = int(options.get("seed", 42))
    contact_enabled = bool(options.get("contact_enabled", True))
    video_enabled = bool(options.get("video_enabled", False))
    video_dir = job.output_dir / "videos"
    job.output_dir.mkdir(parents=True, exist_ok=True)
    dp3.init_eval_logging()
    dp3._set_all_seed(seed)
    tyro_args = [
        "exp:g1-29dof-wbt-w-object", "logger:disabled",
        "simulator.config.viewer.camera:fixed-camera-config",
        "randomization:g1-29dof-wbt-minimal",
        "--env-class", "ohm.rl.envs.wbt.wbt_manager_multi.WholeBodyTrackingManagerMulti",
        "--robot.object.object-urdf-path", str(dp3._project_path(options["object_urdf_file"])),
        "--training.num-envs", str(num_envs),
        "--training.headless", str(bool(options.get("headless", True))),
        "--training.seed", str(seed),
        "--training.export-onnx", "False",
        "--simulator.config.scene.env-spacing", str(options.get("isaac_env_spacing", 2.5)),
        "--simulator.config.viewer.enable-tracking", "False",
        "--simulator.config.scene.ego-pointcloud.include-terrain", "False",
        "--simulator.config.scene.ego-pointcloud.include-hands", "False",
        "--simulator.config.scene.ego-pointcloud.include-foots", "False",
        "--simulator.config.randomize-object-scale", "False",
        "--command.setup-terms.motion-command.params.motion-config.motion-files",
        dp3._list_literal(job.motion_files),
        "--command.setup-terms.motion-command.params.motion-config.randomize-trajectory", "False",
        "--command.setup-terms.motion-command.params.motion-config.validate-trajectory", "False",
        "--command.setup-terms.motion-command.params.motion-config.use-vis-traj", "False",
        "--command.setup-terms.motion-command.params.motion-config.start-at-timestep-zero-prob", "1.0",
        "--command.setup-terms.motion-command.params.motion-config.noise-to-initial-pose.overall-noise-scale", "0.0",
        "--command.setup-terms.motion-command.params.motion-config.noise-to-initial-pose.randomize-robot-initial-pose", "False",
        "--simulator.config.use-contact-match", str(contact_enabled),
    ]
    if contact_enabled:
        tyro_args += ["--command.setup-terms.motion-command.params.motion-config.contact-files",
                      dp3._list_literal(job.contact_files)]
    # Manifest extra_args describe the student vision input budget. They do not
    # apply to SONIC's proprioceptive and reference-motion inputs.
    student_only = {"--obs-object-points", "--obs-robot-points", "--obs-terrain-points",
                    "--cond-object-points", "--cond-terrain-points"}
    extra = list(job.extra_args)
    i = 0
    while i < len(extra):
        if extra[i] in student_only:
            i += 2
        else:
            tyro_args.append(extra[i])
            i += 1
    config = tyro.cli(dp3.AnnotatedExperimentConfig, args=tyro_args, config=dp3.TYRO_CONIFG)
    if config.robot.object.is_terrain:
        from ohm.rl.config_values.wbt.g1.reward import g1_29dof_wbt_reward
        from ohm.rl.config_values.wbt.g1.observation import g1_29dof_wbt_observation
        config = replace(config, reward=g1_29dof_wbt_reward, observation=g1_29dof_wbt_observation)
    if video_enabled:
        video_camera = dp3.CartesianCameraConfig(offset=[-2.0, 2.0, 1.0], target_offset=[0.0, 0.0, 0.3], smoothing=0.95)
        video_cfg = replace(
            config.logger.video,
            enabled=True,
            interval=int(options.get("video_interval", 1)),
            continuous=True,
            auto_start=False,
            video_length=int(options.get("video_length", max_steps)),
            width=int(options.get("video_width", 640)),
            height=int(options.get("video_height", 360)),
            upload_to_wandb=False,
            show_command_overlay=False,
            save_dir=str(video_dir),
            camera=video_camera,
        )
        config = replace(config, logger=replace(config.logger, video=video_cfg))
    # Match the PD gains in SONIC's released G1 deployment.
    stiffness = dict(config.robot.control.stiffness)
    damping = dict(config.robot.control.damping)
    stiffness.update({"hip_pitch": 99.098427777, "ankle_pitch": 14.250623098,
                      "ankle_roll": 14.250623098, "waist_roll": 14.250623098,
                      "waist_pitch": 14.250623098})
    damping.update({"hip_pitch": 6.308801854, "ankle_pitch": 0.907222843,
                    "ankle_roll": 0.907222843, "waist_roll": 0.907222843,
                    "waist_pitch": 0.907222843})
    config = replace(config, robot=replace(config.robot, control=replace(
        config.robot.control, stiffness=stiffness, damping=damping)))
    object.__setattr__(config, "use_pc", False)
    object.__setattr__(config.training, "num_envs", num_envs)
    object.__setattr__(config.training, "headless", bool(options.get("headless", True)))
    object.__setattr__(config, "randomization", dp3.RandomizationManagerCfg())
    dp3._disable_randomization(config)
    dp3._configure_trajectory_randomization(config, randomize_trajectory=False,
                                            validate_trajectory=False)
    object.__setattr__(config, "termination", dp3.TerminationManagerCfg())
    env = simulation_app = video_recorder = None
    try:
        dp3._install_isaaclab_51_plane_compat()
        env, device, simulation_app = dp3.setup_simulation_environment(
            config, device="cuda:0", allow_pc=False)
        env.reset_all()
        dp3._reset_eval_envs_without_advancing_motion(env)
        dp3._validate_motion_initialization(env)
        motion = dp3._motion_command(env)
        if motion is None:
            raise RuntimeError("Missing WBT motion command")
        if bool(getattr(motion.motion_cfg, "randomize_trajectory", False)):
            raise RuntimeError("SONIC baseline requires original, fixed reference clips")
        if int(env.dim_actions) != int(env.num_dof):
            raise RuntimeError("SONIC baseline needs one action per robot DOF")
        video_recorder = getattr(env.simulator, "video_recorder", None)
        if video_enabled:
            if video_recorder is None:
                raise RuntimeError("Video was requested but the simulator has no recorder")
            video_recorder.start_recording(episode_id=0)
        names = ("reward", "done", "motion_wrapped", "motion_id", "source_motion_id",
                 "motion_timestep", "object_translation_error_m", "object_height_error_m",
                 "object_xy_error_m", "object_rotation_error_rad", "reference_robot_tilt_error_rad",
                 "reference_height_error_m", "reference_gravity_z_error", "reference_gravity_error",
                 "key_body_height_error_max_m", "nan_condition", "robot_root_height_m",
                 "robot_tilt_rad", "action_delta_rms", "contact_mismatch_fraction",
                 "contact_mismatch_any")
        buffers: dict[str, list[np.ndarray]] = {name: [] for name in names}
        finished = torch.zeros(env.num_envs, dtype=torch.bool, device=device)
        previous_action: torch.Tensor | None = None
        valid_previous = torch.zeros_like(finished)
        contact_data = getattr(motion.motion, "contact", None)
        contact_available = bool(getattr(env.simulator, "use_contact_match", False)
                                 and isinstance(contact_data, torch.Tensor)
                                 and contact_data.numel() > 0
                                 and getattr(motion.motion, "contact_part_names", [])
                                 and getattr(motion.motion, "contact_target_names", []))

        def append(name: str, value: torch.Tensor) -> None:
            buffers[name].append(value.detach().cpu().numpy().copy())

        for step in range(max_steps):
            if step % 100 == 0:
                print(f"[{job.key}] step {step}/{max_steps}", flush=True)
            pre_steps = motion.time_steps.clone()
            pre_ids = motion.motion_ids.clone()
            errors: dict[str, torch.Tensor] = {}
            if bool(getattr(motion.motion, "has_object", False)):
                ref_pos, sim_pos = motion.object_pos_w, motion.simulator_object_pos_w
                errors["object_translation_error_m"] = torch.norm(ref_pos - sim_pos, dim=-1).reshape(env.num_envs, -1).mean(1)
                errors["object_height_error_m"] = torch.abs(ref_pos[..., 2] - sim_pos[..., 2]).reshape(env.num_envs, -1).mean(1)
                errors["object_xy_error_m"] = torch.norm(ref_pos[..., :2] - sim_pos[..., :2], dim=-1).reshape(env.num_envs, -1).mean(1)
                errors["object_rotation_error_rad"] = dp3.quat_error_magnitude(
                    motion.object_quat_w, motion.simulator_object_quat_w).reshape(env.num_envs, -1).mean(1)
            errors["reference_height_error_m"] = torch.abs(motion.ref_pos_w[:, -1] - motion.robot_ref_pos_w[:, -1])
            gravity = dp3.gravity_vector(env)
            ref_g = dp3.quat_rotate_inverse(motion.ref_quat_w, gravity, w_last=True)
            robot_g = dp3.quat_rotate_inverse(motion.robot_ref_quat_w, gravity, w_last=True)
            errors["reference_gravity_z_error"] = torch.abs(ref_g[:, 2] - robot_g[:, 2])
            errors["reference_gravity_error"] = torch.linalg.vector_norm(ref_g - robot_g, dim=-1)
            tracked = list(motion.motion_cfg.body_names_to_track)
            key_indices = [tracked.index(name) for name in (
                "left_ankle_roll_link", "right_ankle_roll_link", "left_wrist_yaw_link",
                "right_wrist_yaw_link") if name in tracked]
            height_err = torch.abs(motion.body_pos_relative_w[..., -1] - motion.robot_body_pos_w[..., -1])
            if key_indices:
                height_err = height_err[:, key_indices]
            errors["key_body_height_error_max_m"] = height_err.max(dim=1).values
            origins = dp3._env_origins(env)
            root_pos, root_quat = motion.robot_root_pos_w, motion.robot_root_quat_w
            errors["robot_root_height_m"] = root_pos[:, 2] - (origins[:, 2] if origins is not None else 0)
            root_g = dp3.quat_rotate_inverse(root_quat, gravity, w_last=True)
            errors["robot_tilt_rad"] = torch.acos(torch.clamp(-root_g[:, 2], -1., 1.))
            errors["reference_robot_tilt_error_rad"] = dp3._reference_robot_tilt_error_rad(motion.root_quat_w, root_quat)
            finite = torch.ones(env.num_envs, dtype=torch.bool, device=device)
            state_tensors = [root_pos, root_quat, motion.robot_joint_pos, motion.robot_joint_vel,
                             motion.robot_body_pos_w, motion.robot_body_quat_w]
            if bool(getattr(motion.motion, "has_object", False)):
                state_tensors += [motion.simulator_object_pos_w, motion.simulator_object_quat_w,
                                  env.simulator.all_root_states[motion.object_indices_in_simulator].reshape(env.num_envs, -1, 13)]
            for value in state_tensors:
                finite &= torch.isfinite(value).reshape(env.num_envs, -1).all(1)
            errors["nan_condition"] = ~finite
            contact_fraction = dp3.compute_contact_mismatch(
                env, force_threshold=float(options.get("benchmark_contact_force_threshold", 1.0)))
            errors["contact_mismatch_fraction"] = contact_fraction
            errors["contact_mismatch_any"] = contact_fraction > 0
            action = _retarget_action(env, motion)
            action_flat = action.reshape(env.num_envs, -1)
            errors["nan_condition"] |= ~torch.isfinite(action_flat).all(1)
            if previous_action is None:
                previous_action = torch.zeros_like(action_flat)
            delta = torch.sqrt(torch.mean((action_flat - previous_action).square(), dim=1))
            errors["action_delta_rms"] = torch.where(valid_previous, delta, torch.full_like(delta, float("nan")))
            previous_action.copy_(action_flat)
            valid_previous.fill_(True)
            _, reward, done, _ = env.step({"actions": action})
            wrapped = (motion.time_steps < pre_steps) | (motion.motion_ids != pre_ids)
            append("reward", reward.reshape(-1).float())
            append("done", done.reshape(-1).bool())
            append("motion_wrapped", wrapped.reshape(-1).bool())
            append("motion_id", pre_ids.reshape(-1).long())
            source_ids = getattr(motion, "fixed_motion_ids", pre_ids)
            append("source_motion_id", source_ids.reshape(-1).long() if isinstance(source_ids, torch.Tensor) else pre_ids.reshape(-1).long())
            append("motion_timestep", pre_steps.reshape(-1).long())
            for name in names[6:]:
                value = errors.get(name)
                if value is None:
                    value = torch.full((env.num_envs,), float("nan"), device=device)
                append(name, value.bool() if name in {"nan_condition", "contact_mismatch_any"} else value.float())
            new_rollout = done.bool() | wrapped
            if torch.any(new_rollout):
                valid_previous[new_rollout] = False
                action_manager = getattr(env, "action_manager", None)
                if action_manager is not None:
                    action_manager.reset(torch.nonzero(new_rollout, as_tuple=False).flatten())
            finished |= new_rollout
            if bool(torch.all(finished)):
                break
        if not bool(torch.all(finished)):
            raise RuntimeError(f"Only {int(finished.sum())}/{env.num_envs} environments finished; "
                               f"raise num_eval_steps above {max_steps}")
        raw_path = job.output_dir / "raw_trace.npz"
        raw_arrays = {name: np.stack(rows) for name, rows in buffers.items() if rows}
        metadata = {"format": "ohm.dp3_benchmark_raw.v2", "controller": "sonic_default_g1_onnx",
                    "num_envs": env.num_envs, "num_eval_steps": max_steps, "seed": seed,
                    "state_error_timing": "before_action", "reward_and_boundary_timing": "after_action",
                    "rotation_error_unit": "radian", "termination_disabled": True,
                    "randomization_mode": "none", "randomize_trajectory": False,
                    "validate_trajectory": False,
                    "contact_mismatch_available": contact_available,
                    "contact_force_threshold_n": float(options.get("benchmark_contact_force_threshold", 1.0)),
                    "contact_reference_source": "original_motion_command",
                    "pd_gains": "sonic_release_g1",
                    "arrays": sorted(raw_arrays)}
        raw_arrays["metadata_json"] = np.asarray(json.dumps(metadata))
        np.savez_compressed(raw_path, **raw_arrays)
        metrics = {"controller": "sonic_default_g1_onnx", "finished_episodes": int(env.num_envs),
                   "num_envs": int(env.num_envs), "num_eval_steps": max_steps,
                   "actual_eval_steps": len(buffers["reward"]), "seed": seed,
                   "mean_reward": None, "mean_ep_length": None,
                   "motion_wrap_resets": int(np.stack(buffers["motion_wrapped"]).sum()),
                   "done_resets": int(np.stack(buffers["done"]).sum()),
                   "object_root_replay": False, "robot_root_replay": False,
                   "action_source": "sonic_onnx_action",
                   "video_dir": str(video_dir) if video_enabled else None}
        dp3._write_json_atomic(job.output_dir / "eval_metrics.json", metrics)
        return metrics
    except BaseException:
        traceback.print_exc()
        raise
    finally:
        if video_recorder is not None:
            video_recorder.cleanup()
        if env is not None:
            try:
                env.close()
            except Exception:
                pass
        if simulation_app is not None:
            dp3.close_simulation_app(simulation_app)


def _case_result(job: dp3.Job, thresholds: dp3.Thresholds) -> dict[str, Any]:
    raw_path = job.output_dir / "raw_trace.npz"
    metrics_path = job.output_dir / "eval_metrics.json"
    raw = dp3.summarize_raw(raw_path, thresholds)
    episodes = raw["episodes"]
    return {"status": "success", "key": job.key, "index": job.index,
            "method": "sonic_zero_shot_g1", "group": job.group, "case": job.case,
            "gpu": job.gpu, "motion_files": [str(path) for path in job.motion_files],
            "output_dir": str(job.output_dir), "metrics_json": str(metrics_path),
            "raw_trace_npz": str(raw_path),
            "video_dir": dp3._load_json(metrics_path).get("video_dir"),
            "eval_metrics": dp3._eval_metrics_from_episodes(episodes),
            "benchmark_metrics": dp3._benchmark_metrics_from_episodes(episodes),
            "raw_summary": raw}


def _worker(job: dp3.Job, thresholds: dp3.Thresholds, queue: mp.Queue) -> None:
    global _POLICY
    _POLICY = None
    os.environ["CUDA_VISIBLE_DEVICES"] = job.gpu
    os.environ["LOCAL_RANK"] = str(job.index + 100)
    os.environ["WORLD_SIZE"] = "1"
    os.environ["HEADLESS"] = "1" if job.options.get("headless", True) else "0"
    job.output_dir.mkdir(parents=True, exist_ok=True)
    try:
        _run_case(job)
        queue.put((job.key, _case_result(job, thresholds)))
    except BaseException as exc:
        traceback.print_exc()
        queue.put((job.key, {"status": "failed", "key": job.key, "index": job.index,
                             "method": "sonic_zero_shot_g1", "group": job.group,
                             "case": job.case, "motion_files": [str(path) for path in job.motion_files],
                             "gpu": job.gpu, "error": f"{type(exc).__name__}: {exc}"}))


def _build_jobs(args: argparse.Namespace) -> tuple[dict[str, Any], list[dp3.Job]]:
    # The manifest checkpoint belongs to the OHM student; SONIC uses its own fixed ONNX weights.
    manifest, jobs = dp3.build_jobs(args)
    result = []
    group_counts: dict[str, int] = {}
    for job in jobs:
        group_counts[job.group] = group_counts.get(job.group, 0) + 1
    video_cases = {int(x) for x in getattr(args, "video_case_indices", "").split(",") if x.strip()}
    for job in jobs:
        options = dict(job.options)
        if video_cases:
            options["video_enabled"] = bool(args.video and job.index in video_cases)
        if options.get("randomization_mode", "none") != "none" or options.get("randomize_trajectory", False):
            raise ValueError("SONIC baseline requires fixed reference motions and no randomization")
        case_dir = Path(args.output_dir).expanduser().resolve() / dp3._slug(job.group)
        if group_counts[job.group] > 1:
            case_dir /= dp3._slug(job.case)
        result.append(replace(job, method="sonic_zero_shot_g1", options=options,
                              output_dir=case_dir))
    for job in result:
        required = [*job.motion_files, dp3._project_path(job.options["object_urdf_file"])]
        if job.options.get("contact_enabled", True):
            required += list(job.contact_files)
        missing = [str(path) for path in required if not path.is_file()]
        if missing:
            raise FileNotFoundError(f"{job.key}: missing files {missing}")
        if int(job.options["num_envs"]) < len(job.motion_files):
            raise ValueError(f"{job.key}: num_envs must cover all motion files")
    if not (MODEL / "model_encoder.onnx").is_file() or not (MODEL / "model_decoder.onnx").is_file():
        raise FileNotFoundError("SONIC ONNX weights missing")
    return manifest, result


def command_run(args: argparse.Namespace) -> int:
    mp.set_start_method("spawn", force=True)
    manifest, jobs = _build_jobs(args)
    thresholds = dp3._thresholds_from_args(args)
    root = Path(args.output_dir).expanduser().resolve()
    dp3._validate_output_root(root, args.overwrite_output_dir)
    if args.dry_run:
        payload = {"format": "ohm.sonic_baseline.v1", "mode": "dry_run",
                   "manifest": str(Path(args.manifest).resolve()),
                   "jobs": [{"key": job.key, "gpu": job.gpu,
                             "motion_files": [str(p) for p in job.motion_files]} for job in jobs]}
        dp3._write_json_atomic(root / dp3.RESULTS_NAME, payload)
        print(json.dumps(payload, indent=2))
        return 0
    limit = args.num_workers or len([x for x in args.gpus.split(",") if x.strip()])
    if limit < 1:
        raise ValueError("--num-workers must be positive")
    queue: mp.Queue = mp.Queue()
    active: dict[str, mp.Process] = {}
    results: list[dict[str, Any]] = []
    completed: set[str] = set()
    pending = iter(jobs)
    by_key = {job.key: job for job in jobs}
    try:
        while len(completed) < len(jobs):
            while len(active) < limit:
                try:
                    job = next(pending)
                except StopIteration:
                    break
                old_cuda = os.environ.get("CUDA_VISIBLE_DEVICES")
                os.environ["CUDA_VISIBLE_DEVICES"] = job.gpu
                proc = mp.Process(target=_worker, args=(job, thresholds, queue), name=f"sonic-{job.index}")
                try:
                    proc.start()
                finally:
                    if old_cuda is None:
                        os.environ.pop("CUDA_VISIBLE_DEVICES", None)
                    else:
                        os.environ["CUDA_VISIBLE_DEVICES"] = old_cuda
                active[job.key] = proc
                print(f"[start] {job.key} gpu={job.gpu} pid={proc.pid}", flush=True)
            try:
                key, record = queue.get(timeout=1)
                if key not in completed:
                    completed.add(key)
                    results.append(record)
                    print(f"[{record['status']}] {key}", flush=True)
                proc = active.get(key)
                if proc is not None:
                    proc.join(timeout=5)
                    if not proc.is_alive():
                        active.pop(key)
            except Empty:
                pass
            for key, proc in list(active.items()):
                if key in completed or proc.is_alive():
                    if key in completed and not proc.is_alive():
                        proc.join()
                        active.pop(key)
                    continue
                proc.join()
                job = by_key[key]
                try:
                    record = _case_result(job, thresholds)
                except BaseException as exc:
                    record = {"status": "failed", "key": key, "index": job.index,
                              "method": "sonic_zero_shot_g1", "group": job.group, "case": job.case,
                              "motion_files": [str(p) for p in job.motion_files],
                              "error": f"Worker exit {proc.exitcode}: {type(exc).__name__}: {exc}"}
                completed.add(key)
                results.append(record)
                active.pop(key)
                print(f"[{record['status']}] {key}", flush=True)
    finally:
        dp3._shutdown_worker_processes(active)
        queue.close()
        queue.join_thread()
    results.sort(key=lambda record: record["index"])
    sequences = dp3._sequence_records_from_cases(results)
    groups = {name: dp3._aggregate_results([r for r in sequences if r["group"] == name])
              for name in sorted({r["group"] for r in sequences})}
    payload = {"format": "ohm.sonic_baseline.v1", "mode": "run",
               "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
               "manifest": str(Path(args.manifest).resolve()), "manifest_data": manifest,
               "controller": "sonic_default_g1_onnx", "threshold_config": asdict(thresholds),
               "summary": dp3._aggregate_results(sequences), "group_summaries": groups,
               "results": {r["key"]: dp3._compact_result(r) for r in sequences},
               "case_results": {r["key"]: dp3._compact_result(r) for r in results}}
    dp3._write_json_atomic(root / dp3.RESULTS_NAME, payload)
    for group, summary in groups.items():
        subset = {r["key"]: dp3._compact_result(r) for r in sequences if r["group"] == group}
        dp3._write_json_atomic(root / dp3._slug(group) / dp3.RESULTS_NAME,
                               {"summary": summary, "results": subset})
    print(f"Results: {root / dp3.RESULTS_NAME}", flush=True)
    return 1 if any(r["status"] != "success" for r in results) else 0


def main() -> int:
    parser = dp3.build_parser()
    parser.description = __doc__
    run_parser = parser._subparsers._group_actions[0].choices["run"]
    run_parser.add_argument("--video-case-indices", default="",
                            help="Comma-separated zero-based case indices to record when --video is set.")
    run_parser.set_defaults(func=command_run)
    args = parser.parse_args()
    try:
        return int(args.func(args))
    except BaseException as exc:
        print(f"ERROR: {type(exc).__name__}: {exc}", file=sys.stderr)
        if os.environ.get("OHM_BENCHMARK_DEBUG") == "1":
            traceback.print_exc()
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
