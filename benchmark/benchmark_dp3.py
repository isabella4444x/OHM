#!/usr/bin/env python3
"""OHM DP3 benchmark runner with GPU workers and offline metric recomputation.

``run`` launches the existing distillation evaluator once per method/case and
records compact per-step NPZ traces. ``recompute`` reads only those traces, so
thresholds and aggregate metrics can change without starting Isaac Sim.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import shlex
import subprocess
import sys
import threading
import time
import traceback
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterable


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_EVAL_SCRIPT = PROJECT_ROOT / "scripts" / "distill" / "run_eval_distill_multi.sh"
RESULTS_NAME = "benchmark_results.json"

ENV_NAME_MAP = {
    "num_envs": "NUM_ENVS",
    "num_eval_steps": "NUM_EVAL_STEPS",
    "headless": "HEADLESS",
    "seed": "SEED",
    "video_enabled": "VIDEO_ENABLED",
    "randomization_mode": "RANDOMIZATION_MODE",
    "randomize_trajectory": "RANDOMIZE_TRAJECTORY",
    "validate_trajectory": "VALIDATE_TRAJECTORY",
    "object_urdf_file": "OBJECT_URDF_FILE",
    "object_pointcloud_path": "OBJECT_POINTCLOUD_PATH",
    "robot_pointcloud_path": "ROBOT_POINTCLOUD_PATH",
    "contact_enabled": "CONTACT_ENABLED",
    "benchmark_contact_force_threshold": "BENCHMARK_CONTACT_FORCE_THRESHOLD",
    "dataset_name": "DATASET_NAME",
    "use_delta_action": "USE_DELTA_ACTION",
    "with_base": "WITH_BASE",
    "relative_pose_to_base": "RELATIVE_POSE_TO_BASE",
}


@dataclass(frozen=True)
class Thresholds:
    # Default task/interaction profile: numerical safety, robot stability, and
    # task-object state. Full-body reference tracking stays available below as
    # an opt-in diagnostic/ablation rather than defining benchmark success.
    nan_terminate: bool = True
    robot_root_height_min_m: float | None = 0.30
    robot_tilt_max_rad: float | None = 1.0471975512
    object_translation_m: float | None = 0.25
    object_rotation_rad: float | None = 1.5707963268
    reference_height_m: float | None = None
    reference_gravity_z: float | None = None
    key_body_height_m: float | None = None
    use_contact_mismatch_terminate: bool = False
    contact_mismatch_fraction: float = 0.0
    contact_mismatch_consecutive_steps: int = 3
    consecutive_failure_steps: int = 3
    min_failure_step: int = 3


@dataclass(frozen=True)
class Job:
    index: int
    method: str
    group: str
    case: str
    checkpoint: Path
    motion_files: tuple[Path, ...]
    contact_files: tuple[Path, ...]
    env: dict[str, str]
    extra_args: tuple[str, ...]
    gpu: str
    output_dir: Path

    @property
    def key(self) -> str:
        return f"{self.method}/{self.group}/{self.case}"


def _load_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def _write_json_atomic(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def _slug(value: str) -> str:
    result = "".join(char if char.isalnum() or char in "-_" else "_" for char in value.strip())
    result = result.strip("_")
    if not result:
        raise ValueError(f"Name has no filesystem-safe characters: {value!r}")
    return result


def _resolve_path(value: str | Path, base: Path) -> Path:
    path = Path(value).expanduser()
    return (base / path).resolve() if not path.is_absolute() else path.resolve()


def _env_value(value: Any) -> str:
    if isinstance(value, bool):
        return "True" if value else "False"
    if isinstance(value, list):
        return ",".join(str(item) for item in value)
    return str(value)


def _normalize_env(values: dict[str, Any] | None) -> dict[str, str]:
    result: dict[str, str] = {}
    for name, value in (values or {}).items():
        env_name = ENV_NAME_MAP.get(str(name), str(name).upper())
        result[env_name] = _env_value(value)
    return result


def _iter_cases(manifest: dict[str, Any]) -> Iterable[tuple[str, dict[str, Any]]]:
    groups = manifest.get("groups", manifest.get("suites"))
    if not isinstance(groups, dict) or not groups:
        raise ValueError("Manifest must contain a non-empty 'groups' object.")
    for group, records in groups.items():
        if not isinstance(records, list) or not records:
            raise ValueError(f"Manifest group {group!r} must be a non-empty list.")
        for record in records:
            if not isinstance(record, dict):
                raise TypeError(f"Entries in group {group!r} must be objects.")
            yield str(group), record


def _select_methods(
    manifest: dict[str, Any], selected: list[str] | None, checkpoint: str | None
) -> list[tuple[str, dict[str, Any]]]:
    configured = manifest.get("methods", {})
    if configured and not isinstance(configured, dict):
        raise TypeError("manifest.methods must be an object.")
    if selected:
        missing = [name for name in selected if name not in configured]
        if missing:
            raise KeyError(f"Unknown method(s): {missing}; available={sorted(configured)}")
        methods = [(name, dict(configured[name])) for name in selected]
    elif configured:
        methods = [(str(name), dict(config)) for name, config in configured.items()]
    else:
        methods = [("student", {})]
    if checkpoint is not None:
        if len(methods) != 1:
            raise ValueError("--checkpoint can override exactly one selected method.")
        methods[0][1]["checkpoint"] = checkpoint
    for name, config in methods:
        if not config.get("checkpoint"):
            raise ValueError(f"Method {name!r} has no checkpoint; set it in the manifest or --checkpoint.")
    return methods


def build_jobs(args: argparse.Namespace) -> tuple[dict[str, Any], list[Job]]:
    manifest_path = Path(args.manifest).expanduser().resolve()
    manifest = _load_json(manifest_path)
    if not isinstance(manifest, dict):
        raise TypeError("Manifest root must be a JSON object.")
    base = manifest_path.parent
    defaults = manifest.get("defaults", {})
    if not isinstance(defaults, dict):
        raise TypeError("manifest.defaults must be an object.")
    methods = _select_methods(manifest, args.method, args.checkpoint)
    gpus = [token.strip() for token in args.gpus.split(",") if token.strip()]
    if not gpus:
        raise ValueError("--gpus must contain at least one GPU id.")
    output_root = Path(args.output_dir).expanduser().resolve()
    jobs: list[Job] = []
    seen_keys: set[str] = set()
    for method_name, method_config in methods:
        checkpoint_path = _resolve_path(method_config["checkpoint"], base)
        for group_name, record in _iter_cases(manifest):
            case_name = str(record.get("name") or Path(str(record.get("motion_files", ["case"])[0])).stem)
            key = f"{method_name}/{group_name}/{case_name}"
            if key in seen_keys:
                raise ValueError(f"Duplicate benchmark job key: {key}")
            seen_keys.add(key)
            motion_values = record.get("motion_files")
            if not isinstance(motion_values, list) or not motion_values:
                raise ValueError(f"Case {group_name}/{case_name} requires a non-empty motion_files list.")
            contact_values = record.get("contact_files", [])
            if not isinstance(contact_values, list):
                raise TypeError(f"Case {group_name}/{case_name}.contact_files must be a list.")
            merged_env = _normalize_env(defaults.get("env"))
            merged_env.update(_normalize_env(method_config.get("env")))
            merged_env.update(_normalize_env(record.get("env")))
            if args.num_envs is not None:
                merged_env["NUM_ENVS"] = str(args.num_envs)
            if args.num_eval_steps is not None:
                merged_env["NUM_EVAL_STEPS"] = str(args.num_eval_steps)
            extra_args = tuple(
                str(value)
                for value in (
                    list(defaults.get("extra_args", []))
                    + list(method_config.get("extra_args", []))
                    + list(record.get("extra_args", []))
                )
            )
            index = len(jobs)
            jobs.append(
                Job(
                    index=index,
                    method=str(method_name),
                    group=str(group_name),
                    case=case_name,
                    checkpoint=checkpoint_path,
                    motion_files=tuple(_resolve_path(value, base) for value in motion_values),
                    contact_files=tuple(_resolve_path(value, base) for value in contact_values),
                    env=merged_env,
                    extra_args=extra_args,
                    gpu=gpus[index % len(gpus)],
                    output_dir=(output_root / _slug(str(method_name)) / _slug(str(group_name)) / _slug(case_name)),
                )
            )
    return manifest, jobs


def validate_job(job: Job, eval_script: Path) -> None:
    missing = [path for path in (job.checkpoint, *job.motion_files, *job.contact_files) if not path.is_file()]
    for env_name in ("OBJECT_URDF_FILE", "OBJECT_POINTCLOUD_PATH", "ROBOT_POINTCLOUD_PATH"):
        if env_name not in job.env:
            continue
        env_path = Path(job.env[env_name]).expanduser()
        if not env_path.is_absolute():
            env_path = PROJECT_ROOT / env_path
        if not env_path.is_file():
            missing.append(env_path)
    if not eval_script.is_file():
        missing.append(eval_script)
    if missing:
        raise FileNotFoundError(f"{job.key}: missing required file(s): {', '.join(map(str, missing))}")
    num_envs = int(job.env.get("NUM_ENVS", "32"))
    if num_envs < len(job.motion_files):
        raise ValueError(
            f"{job.key}: NUM_ENVS={num_envs} must be >= number of motion files={len(job.motion_files)}"
        )


def _job_paths(job: Job) -> dict[str, Path]:
    return {
        "metrics": job.output_dir / "metrics.json",
        "raw": job.output_dir / "raw_trace.npz",
        "log": job.output_dir / "eval.log",
        "sim_output": job.output_dir / "sim_output",
    }


def _job_record(job: Job, status: str, **extra: Any) -> dict[str, Any]:
    paths = _job_paths(job)
    record = {
        "key": job.key,
        "status": status,
        "method": job.method,
        "group": job.group,
        "case": job.case,
        "checkpoint": str(job.checkpoint),
        "motion_files": [str(path) for path in job.motion_files],
        "contact_files": [str(path) for path in job.contact_files],
        "gpu": job.gpu,
        "output_dir": str(job.output_dir),
        "metrics_json": str(paths["metrics"]),
        "raw_trace_npz": str(paths["raw"]),
        "log": str(paths["log"]),
    }
    record.update(extra)
    return record


def run_job(job: Job, eval_script: Path, dry_run: bool, resume: bool) -> dict[str, Any]:
    paths = _job_paths(job)
    if resume and paths["raw"].is_file() and paths["metrics"].is_file():
        return _job_record(job, "success", resumed=True)
    job.output_dir.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env.update(job.env)
    env.update(
        {
            "CHECKPOINT": str(job.checkpoint),
            "MOTION_FILES": ",".join(map(str, job.motion_files)),
            "CONTACT_FILES": ",".join(map(str, job.contact_files)),
            "CUDA_VISIBLE_DEVICES": job.gpu,
            "DEVICE": "cuda:0",
            "OUTPUT_DIR": str(paths["sim_output"]),
            "METRICS_JSON": str(paths["metrics"]),
            "BENCHMARK_RAW_NPZ": str(paths["raw"]),
            "VIDEO_ENABLED": env.get("VIDEO_ENABLED", "False"),
            "HEADLESS": env.get("HEADLESS", "True"),
        }
    )
    command = ["bash", str(eval_script), *job.extra_args]
    command_display = shlex.join(command)
    if dry_run:
        return _job_record(
            job,
            "dry_run",
            command=command_display,
            selected_env={name: env[name] for name in sorted(set(job.env) | {
                "CHECKPOINT", "MOTION_FILES", "CONTACT_FILES", "CUDA_VISIBLE_DEVICES",
                "DEVICE", "OUTPUT_DIR", "METRICS_JSON", "BENCHMARK_RAW_NPZ",
            })},
        )
    started = time.time()
    with paths["log"].open("w", encoding="utf-8") as log_handle:
        completed = subprocess.run(
            command,
            cwd=PROJECT_ROOT,
            env=env,
            stdout=log_handle,
            stderr=subprocess.STDOUT,
            text=True,
            check=False,
        )
    elapsed = time.time() - started
    if completed.returncode != 0:
        return _job_record(job, "failed", returncode=completed.returncode, elapsed_seconds=elapsed)
    if not paths["raw"].is_file() or not paths["metrics"].is_file():
        return _job_record(
            job,
            "failed",
            returncode=completed.returncode,
            elapsed_seconds=elapsed,
            error="Evaluator exited successfully but did not create metrics/raw trace files.",
        )
    return _job_record(job, "success", returncode=0, elapsed_seconds=elapsed)


def command_run(args: argparse.Namespace) -> int:
    manifest, jobs = build_jobs(args)
    eval_script = Path(args.eval_script).expanduser().resolve()
    for job in jobs:
        validate_job(job, eval_script)
    worker_count = args.num_workers if args.num_workers is not None else len({job.gpu for job in jobs})
    if worker_count < 1:
        raise ValueError("--num-workers must be positive.")
    output_path = Path(args.output_dir).expanduser().resolve() / RESULTS_NAME
    payload: dict[str, Any] = {
        "format": "ohm.dp3_benchmark_results.v1",
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "manifest": str(Path(args.manifest).expanduser().resolve()),
        "manifest_snapshot": manifest,
        "eval_script": str(eval_script),
        "dry_run": bool(args.dry_run),
        "num_workers": worker_count,
        "gpus": args.gpus,
        "jobs": [],
    }
    _write_json_atomic(output_path, payload)
    print(f"Prepared {len(jobs)} jobs; workers={worker_count}; GPUs={args.gpus}")
    gpu_locks = {job.gpu: threading.Lock() for job in jobs}

    def run_with_gpu_lock(job: Job) -> dict[str, Any]:
        # A fast case must not make the executor overlap two simulator processes
        # on the same physical GPU while a slower case is still running.
        with gpu_locks[job.gpu]:
            return run_job(job, eval_script, args.dry_run, args.resume)

    with concurrent.futures.ThreadPoolExecutor(max_workers=worker_count) as executor:
        futures = {
            executor.submit(run_with_gpu_lock, job): job
            for job in jobs
        }
        for future in concurrent.futures.as_completed(futures):
            job = futures[future]
            try:
                record = future.result()
            except BaseException as error:
                record = _job_record(job, "failed", error=f"{type(error).__name__}: {error}")
            payload["jobs"].append(record)
            payload["jobs"].sort(key=lambda item: item["key"])
            _write_json_atomic(output_path, payload)
            print(f"[{record['status']}] {job.key} (GPU {job.gpu})")
    failed = sum(record["status"] == "failed" for record in payload["jobs"])
    payload["completed_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
    payload["status_counts"] = {
        status: sum(record["status"] == status for record in payload["jobs"])
        for status in ("success", "failed", "dry_run")
    }
    _write_json_atomic(output_path, payload)
    print(f"Results index: {output_path}")
    return 1 if failed else 0


def _optional_float(value: str) -> float | None:
    if value.strip().lower() in {"none", "off", "disabled"}:
        return None
    parsed = float(value)
    if parsed < 0:
        raise argparse.ArgumentTypeError("Thresholds must be non-negative or 'none'.")
    return parsed


def _parse_bool(value: str | bool) -> bool:
    if isinstance(value, bool):
        return value
    normalized = value.strip().lower()
    if normalized in {"true", "1", "yes", "on"}:
        return True
    if normalized in {"false", "0", "no", "off"}:
        return False
    raise argparse.ArgumentTypeError("Expected True or False.")


def _first_failure(mask: Any, consecutive: int, minimum_step: int) -> int | None:
    run = 0
    for index, failed in enumerate(mask.tolist()):
        run = run + 1 if failed else 0
        if index >= minimum_step and run >= consecutive:
            # Offline termination fires only once the configured run length has
            # actually been observed, matching an online consecutive counter.
            return index
    return None


def _nanmean(values: Any) -> float | None:
    import numpy as np

    finite = np.asarray(values, dtype=np.float64)
    finite = finite[np.isfinite(finite)]
    return float(finite.mean()) if finite.size else None


def summarize_raw(path: Path, thresholds: Thresholds, include_partial: bool) -> dict[str, Any]:
    import numpy as np

    with np.load(path, allow_pickle=False) as raw:
        metadata = json.loads(str(raw["metadata_json"].item()))
        if metadata.get("format") != "ohm.dp3_benchmark_raw.v2":
            raise ValueError(f"Unsupported raw format in {path}: {metadata.get('format')!r}")
        arrays = {name: raw[name] for name in raw.files if name != "metadata_json"}
    required = {"reward", "done", "motion_wrapped", "source_motion_id", "motion_timestep"}
    missing = sorted(required - arrays.keys())
    if missing:
        raise KeyError(f"{path}: missing arrays {missing}")
    shape = arrays["reward"].shape
    if len(shape) != 2 or any(arrays[name].shape != shape for name in required):
        raise ValueError(f"{path}: benchmark arrays must share [steps, envs] shape, got {shape}")

    maximum_threshold_fields = (
        ("robot_tilt_rad", thresholds.robot_tilt_max_rad),
        ("object_translation_error_m", thresholds.object_translation_m),
        ("object_rotation_error_rad", thresholds.object_rotation_rad),
        ("reference_height_error_m", thresholds.reference_height_m),
        ("reference_gravity_z_error", thresholds.reference_gravity_z),
        ("key_body_height_error_max_m", thresholds.key_body_height_m),
    )
    minimum_threshold_fields = (
        ("robot_root_height_m", thresholds.robot_root_height_min_m),
    )
    enabled_threshold_fields = (
        *maximum_threshold_fields,
        *minimum_threshold_fields,
    )
    missing_threshold_arrays = [
        name for name, limit in enabled_threshold_fields if limit is not None and name not in arrays
    ]
    if thresholds.nan_terminate and "nan_condition" not in arrays:
        missing_threshold_arrays.append("nan_condition")
    if thresholds.use_contact_mismatch_terminate:
        if "contact_mismatch_fraction" not in arrays:
            missing_threshold_arrays.append("contact_mismatch_fraction")
        if not bool(metadata.get("contact_mismatch_available", False)):
            raise ValueError(
                f"{path}: contact mismatch termination was requested, but the raw trace "
                "was recorded without contact matching enabled."
            )
    if missing_threshold_arrays:
        raise KeyError(
            f"{path}: enabled thresholds require missing arrays {missing_threshold_arrays}. "
            "Re-run with the current evaluator or disable those thresholds with 'none'."
        )
    episodes: list[dict[str, Any]] = []
    steps, envs = shape
    non_metric_arrays = {
        "reward",
        "done",
        "motion_wrapped",
        "motion_id",
        "source_motion_id",
        "motion_timestep",
        "nan_condition",
        "contact_mismatch_any",
    }
    report_signal_names = [
        name
        for name, value in arrays.items()
        if name not in non_metric_arrays
        and value.shape == shape
        and np.issubdtype(value.dtype, np.number)
    ]
    for env_index in range(envs):
        start = 0
        boundaries = np.flatnonzero(arrays["done"][:, env_index] | arrays["motion_wrapped"][:, env_index])
        segments = [(start if idx == 0 else int(boundaries[idx - 1]) + 1, int(end) + 1, True)
                    for idx, end in enumerate(boundaries)]
        final_start = int(boundaries[-1]) + 1 if boundaries.size else 0
        if include_partial and final_start < steps:
            segments.append((final_start, steps, False))
        for segment_start, segment_end, completed in segments:
            length = segment_end - segment_start
            if length <= 0:
                continue
            failure_components: dict[str, Any] = {}
            for name, limit in maximum_threshold_fields:
                if limit is not None:
                    values = arrays[name][segment_start:segment_end, env_index]
                    failure_components[name] = np.isfinite(values) & (values > limit)
            for name, limit in minimum_threshold_fields:
                if limit is not None:
                    values = arrays[name][segment_start:segment_end, env_index]
                    failure_components[name] = np.isfinite(values) & (values < limit)
            task_or_stability_failure = np.zeros(length, dtype=bool)
            for component in failure_components.values():
                task_or_stability_failure |= component
            failure_candidates: list[tuple[int, str]] = []
            task_failure_step = _first_failure(
                task_or_stability_failure,
                thresholds.consecutive_failure_steps,
                thresholds.min_failure_step,
            )
            if task_failure_step is not None:
                active_names = [
                    name
                    for name, component in failure_components.items()
                    if bool(component[task_failure_step])
                ]
                failure_candidates.append(
                    (task_failure_step, "+".join(active_names) or "task_or_stability")
                )
            if thresholds.nan_terminate:
                nan_step = _first_failure(
                    np.asarray(
                        arrays["nan_condition"][segment_start:segment_end, env_index],
                        dtype=bool,
                    ),
                    1,
                    0,
                )
                if nan_step is not None:
                    failure_candidates.append((nan_step, "nan_condition"))
            if thresholds.use_contact_mismatch_terminate:
                contact_values = arrays["contact_mismatch_fraction"][
                    segment_start:segment_end, env_index
                ]
                contact_failure = np.isfinite(contact_values) & (
                    contact_values > thresholds.contact_mismatch_fraction
                )
                contact_step = _first_failure(
                    contact_failure,
                    thresholds.contact_mismatch_consecutive_steps,
                    thresholds.min_failure_step,
                )
                if contact_step is not None:
                    failure_candidates.append((contact_step, "contact_mismatch"))
            failure_step, termination_reason = (
                min(failure_candidates, key=lambda item: item[0])
                if failure_candidates
                else (None, None)
            )
            valid_length = length if failure_step is None else failure_step
            metric_means = {
                f"mean_{name}_before_failure": _nanmean(
                    arrays[name][segment_start:segment_start + valid_length, env_index]
                )
                for name in report_signal_names
            }
            episodes.append(
                {
                    "env_index": env_index,
                    "source_motion_id": int(arrays["source_motion_id"][segment_start, env_index]),
                    "start_timestep": int(arrays["motion_timestep"][segment_start, env_index]),
                    "length": length,
                    "completed": completed,
                    "failure_step": failure_step,
                    "termination_reason": termination_reason,
                    "valid_length": valid_length,
                    "completion_ratio": float(valid_length / length),
                    "success": bool(completed and failure_step is None),
                    "reward_sum": float(arrays["reward"][segment_start:segment_end, env_index].sum()),
                    **metric_means,
                }
            )
    completed_episodes = [episode for episode in episodes if episode["completed"]]
    metric_keys = sorted({key for episode in episodes for key in episode if key.startswith("mean_")})
    termination_reason_counts: dict[str, int] = {}
    for episode in completed_episodes:
        reason = episode.get("termination_reason")
        if reason is not None:
            termination_reason_counts[str(reason)] = termination_reason_counts.get(str(reason), 0) + 1
    summary = {
        "completed_episodes": len(completed_episodes),
        "partial_episodes": len(episodes) - len(completed_episodes),
        "successes": sum(episode["success"] for episode in completed_episodes),
        "success_rate": (
            float(sum(episode["success"] for episode in completed_episodes) / len(completed_episodes))
            if completed_episodes else None
        ),
        "mean_completion_ratio": _nanmean([episode["completion_ratio"] for episode in completed_episodes]),
        "mean_episode_length": _nanmean([episode["length"] for episode in completed_episodes]),
        "mean_episode_reward": _nanmean([episode["reward_sum"] for episode in completed_episodes]),
        "termination_reason_counts": termination_reason_counts,
    }
    for key in metric_keys:
        summary[key] = _nanmean([episode[key] for episode in completed_episodes])
    by_source: dict[str, Any] = {}
    for source_id in sorted({episode["source_motion_id"] for episode in completed_episodes}):
        selected = [episode for episode in completed_episodes if episode["source_motion_id"] == source_id]
        by_source[str(source_id)] = {
            "episodes": len(selected),
            "success_rate": float(sum(episode["success"] for episode in selected) / len(selected)),
            "mean_completion_ratio": _nanmean([episode["completion_ratio"] for episode in selected]),
        }
    return {"raw_path": str(path), "raw_metadata": metadata, "summary": summary, "by_source": by_source, "episodes": episodes}


def _aggregate_job_summaries(records: list[dict[str, Any]]) -> dict[str, Any]:
    episode_count = sum(record["summary"]["completed_episodes"] for record in records)
    success_count = sum(record["summary"]["successes"] for record in records)
    if not episode_count:
        return {"completed_episodes": 0, "successes": 0, "success_rate": None}
    result: dict[str, Any] = {
        "completed_episodes": episode_count,
        "successes": success_count,
        "success_rate": float(success_count / episode_count),
    }
    reason_counts: dict[str, int] = {}
    for record in records:
        for reason, count in record["summary"].get("termination_reason_counts", {}).items():
            reason_counts[reason] = reason_counts.get(reason, 0) + int(count)
    result["termination_reason_counts"] = reason_counts
    weighted_names = sorted(
        {name for record in records for name in record["summary"] if name.startswith("mean_")}
    )
    for name in weighted_names:
        pairs = [
            (record["summary"].get(name), record["summary"]["completed_episodes"])
            for record in records
            if record["summary"].get(name) is not None and record["summary"]["completed_episodes"] > 0
        ]
        total_weight = sum(weight for _, weight in pairs)
        result[name] = (
            float(sum(float(value) * weight for value, weight in pairs) / total_weight)
            if total_weight else None
        )
    return result


def command_recompute(args: argparse.Namespace) -> int:
    input_path = Path(args.input).expanduser().resolve()
    data = _load_json(input_path)
    if not isinstance(data, dict) or not isinstance(data.get("jobs"), list):
        raise ValueError("Recompute input must be a benchmark_results.json produced by run.")
    thresholds = Thresholds(
        nan_terminate=args.nan_terminate,
        robot_root_height_min_m=args.robot_root_height_min_m,
        robot_tilt_max_rad=args.robot_tilt_max_rad,
        object_translation_m=args.object_translation_m,
        object_rotation_rad=args.object_rotation_rad,
        reference_height_m=args.reference_height_m,
        reference_gravity_z=args.reference_gravity_z,
        key_body_height_m=args.key_body_height_m,
        use_contact_mismatch_terminate=args.use_contact_mismatch_terminate,
        contact_mismatch_fraction=args.contact_mismatch_fraction,
        contact_mismatch_consecutive_steps=args.contact_mismatch_consecutive_steps,
        consecutive_failure_steps=args.consecutive_failure_steps,
        min_failure_step=args.min_failure_step,
    )
    if (
        thresholds.consecutive_failure_steps < 1
        or thresholds.contact_mismatch_consecutive_steps < 1
        or thresholds.min_failure_step < 0
    ):
        raise ValueError("Failure step settings must be positive/non-negative.")
    if not 0.0 <= thresholds.contact_mismatch_fraction <= 1.0:
        raise ValueError("--contact-mismatch-fraction must be in [0, 1].")
    recomputed: list[dict[str, Any]] = []
    errors: list[dict[str, str]] = []
    for job in data["jobs"]:
        if job.get("status") != "success":
            continue
        try:
            result = summarize_raw(Path(job["raw_trace_npz"]), thresholds, args.include_partial)
            recomputed.append({
                "key": job["key"],
                "method": job["method"],
                "group": job["group"],
                "case": job["case"],
                **result,
            })
        except BaseException as error:
            errors.append({"key": str(job.get("key")), "error": f"{type(error).__name__}: {error}"})
    grouped: dict[str, Any] = {}
    for dimension in ("method", "group"):
        for name in sorted({record[dimension] for record in recomputed}):
            grouped[f"{dimension}:{name}"] = _aggregate_job_summaries(
                [record for record in recomputed if record[dimension] == name]
            )
    payload = {
        "format": "ohm.dp3_benchmark_recomputed.v2",
        "source_results": str(input_path),
        "recomputed_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "thresholds": asdict(thresholds),
        "include_partial": bool(args.include_partial),
        "summary": _aggregate_job_summaries(recomputed),
        "grouped_summaries": grouped,
        "jobs": recomputed,
        "errors": errors,
    }
    output = (
        Path(args.output).expanduser().resolve()
        if args.output
        else input_path.with_name(f"{input_path.stem}_recomputed.json")
    )
    _write_json_atomic(output, payload)
    print(f"Recomputed {len(recomputed)} jobs from raw traces; output: {output}")
    if errors:
        print(f"Failed to recompute {len(errors)} jobs; see output errors.", file=sys.stderr)
    return 1 if errors else 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    run_parser = subparsers.add_parser("run", help="Launch simulator jobs and record raw traces.")
    run_parser.add_argument("--manifest", required=True)
    run_parser.add_argument("--output-dir", "--output_dir", required=True)
    run_parser.add_argument("--method", action="append", help="Method name from manifest; repeatable.")
    run_parser.add_argument("--checkpoint", help="Override checkpoint for one selected method.")
    run_parser.add_argument("--eval-script", default=str(DEFAULT_EVAL_SCRIPT))
    run_parser.add_argument("--gpus", default="0", help="Comma-separated physical GPU ids.")
    run_parser.add_argument("--num-workers", "--num_workers", type=int, default=None)
    run_parser.add_argument("--num-envs", "--num_envs", type=int, default=None)
    run_parser.add_argument("--num-eval-steps", "--num_eval_steps", type=int, default=None)
    run_parser.add_argument("--resume", action="store_true")
    run_parser.add_argument("--dry-run", action="store_true", help="Validate and print job plans; do not start sim.")
    run_parser.set_defaults(func=command_run)

    recompute_parser = subparsers.add_parser("recompute", help="Recompute metrics from saved raw NPZ traces.")
    recompute_parser.add_argument("--input", required=True)
    recompute_parser.add_argument("--output")
    recompute_parser.add_argument(
        "--nan-terminate",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Treat non-finite simulator/action state as immediate failure.",
    )
    recompute_parser.add_argument("--robot-root-height-min-m", type=_optional_float, default=0.30)
    recompute_parser.add_argument("--robot-tilt-max-rad", type=_optional_float, default=1.0471975512)
    recompute_parser.add_argument("--object-translation-m", type=_optional_float, default=0.25)
    recompute_parser.add_argument("--object-rotation-rad", type=_optional_float, default=1.5707963268)
    recompute_parser.add_argument(
        "--reference-height-m",
        type=_optional_float,
        default=None,
        help="Optional BadTracking-style reference-height failure threshold; off by default.",
    )
    recompute_parser.add_argument(
        "--reference-gravity-z",
        type=_optional_float,
        default=None,
        help="Optional BadTracking-style relative-gravity threshold; off by default.",
    )
    recompute_parser.add_argument(
        "--key-body-height-m",
        type=_optional_float,
        default=None,
        help="Optional BadTracking-style key-body height threshold; off by default.",
    )
    recompute_parser.add_argument(
        "--use_contact_mismatch_terminate",
        "--use-contact-mismatch-terminate",
        type=_parse_bool,
        nargs="?",
        const=True,
        default=False,
        help="True/False: terminate after consecutive desired-vs-actual contact mismatch frames.",
    )
    recompute_parser.add_argument(
        "--contact-mismatch-fraction",
        type=float,
        default=0.0,
        help="Mismatch fraction strictly above this value counts as a mismatch frame.",
    )
    recompute_parser.add_argument("--contact-mismatch-consecutive-steps", type=int, default=3)
    recompute_parser.add_argument("--consecutive-failure-steps", type=int, default=3)
    recompute_parser.add_argument("--min-failure-step", type=int, default=3)
    recompute_parser.add_argument("--include-partial", action="store_true")
    recompute_parser.set_defaults(func=command_recompute)
    return parser


def main() -> int:
    args = build_parser().parse_args()
    try:
        return int(args.func(args))
    except (KeyboardInterrupt, SystemExit):
        raise
    except BaseException as error:
        print(f"ERROR: {type(error).__name__}: {error}", file=sys.stderr)
        if os.environ.get("OHM_BENCHMARK_DEBUG") == "1":
            traceback.print_exc()
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
