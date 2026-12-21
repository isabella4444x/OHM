# OHM DP3 benchmark

This benchmark follows the `vid2dex/benchmark` split between online rollout and
offline recomputation:

- `run` starts Isaac Sim jobs, writes one `raw_trace.npz` per method/case, and
  maintains a `benchmark_results.json` index.
- `recompute` never starts the simulator. It applies new failure thresholds and
  rebuilds per-episode, per-source, per-method, and per-group metrics from the
  saved traces.

The result layout follows vid2dex. The primary metrics are exposed at every
comparison level:

- `summary.mean_pre_termination_length` and
  `summary.mean_pre_termination_ratio` aggregate all benchmark episodes;
- `group_summaries.<group>` contains the same aggregate per manifest group;
- `method_summaries.<method>` contains the same aggregate per method;
- `results.<method/group/motion>.benchmark_metrics` contains
  `benchmark/mean_pre_termination_length` and
  `benchmark/mean_pre_termination_ratio` for one individual motion/sequence;
- `case_results.<method/group/case>` retains the worker/case-level aggregate and
  file locations for diagnostics.

Thus `summary.successful_sequences` and each group summary count individual
motions, not worker cases. Every motion record also carries `motion_file`,
`source_motion_id`, its own episode count, termination counts/reasons, and its
own pre-termination length/ratio.

`pre_termination_length` is the number of valid rollout steps strictly before
the first offline termination step. `pre_termination_ratio` is that value
divided by the corresponding rollout/reference length. Raw rollout length is
kept separate and is never substituted for pre-termination length.

The raw trace contains rewards and episode boundaries plus a compact core set:
robot height/reference-relative tilt, task-object pose error,
desired-vs-actual contact mismatch, one action-smoothness signal, and optional
reference-tracking diagnostics.
Rotations are stored in radians. The simulator setup, student inference loop,
and raw-trace capture all live in `benchmark_dp3.py`.

## Run

Use the OHM simulation environment:

```bash
# Run from the repository root
source /root/.holosoma_deps/miniconda3/etc/profile.d/conda.sh
conda activate hssim

python benchmark/benchmark_dp3.py run \
  --manifest benchmark/benchmark_manifest.json \
  --output-dir runs/benchmark/dagger_best \
  --gpus 0,1,2,3 \
  --num-workers 4
```

`--output-dir` is the root for exactly one benchmark run. By default the command
refuses a non-empty directory, so a new run cannot silently replace an older
run's files. To intentionally resume/reuse the exact directory, pass
`--overwrite-output-dir`. This flag never clears the directory; it only permits
individual files at the benchmark's exact output paths to be replaced.

To record videos in the same style as vid2dex, add the run-level video flags:

```bash
python benchmark/benchmark_dp3.py run \
  --manifest benchmark/benchmark_manifest.json \
  --output-dir runs/benchmark/dagger_best_video \
  --gpus 0,1 \
  --num-workers 2 \
  --video \
  --video-length 500 \
  --video-interval 1
```

Every manifest case records into its own `<job_output>/videos/` directory, for
example `dagger_student/largebox_seen/sub7_8/videos/`. Headless video recording
is supported. `--no-video` explicitly overrides `video_enabled: true` from the
manifest.

`CUDA_VISIBLE_DEVICES` is set per worker and each worker sees its assigned GPU
as `cuda:0`. `--num-workers` defaults to the number of listed GPU ids. Each
worker also gets a distinct OHM URDF-to-USD cache namespace, preventing
concurrent Isaac Sim startup from racing on generated USD files.

On a busy machine, validate all paths and generated job environments without
starting Isaac Sim:

```bash
python3 benchmark/benchmark_dp3.py run \
  --manifest benchmark/benchmark_manifest.json \
  --output-dir /tmp/ohm_benchmark_dry_run \
  --gpus 0,1 --num-workers 2 --dry-run
```

The manifest defines methods and groups. A job is the Cartesian product of
selected methods and cases. `defaults.env`, `methods.<name>.env`, and each
case's `env` are merged in that order. Common keys include `num_envs`,
`num_eval_steps`, `randomization_mode`, `video_enabled`, object/robot asset
paths, and contact settings. `extra_args` are appended directly to the local
OHM experiment configuration parsed inside each benchmark worker.

To evaluate one checkpoint without editing the manifest, select one method and
override it:

```bash
python benchmark/benchmark_dp3.py run \
  --manifest benchmark/benchmark_manifest.json \
  --method dagger_student \
  --checkpoint /path/to/ablation.ckpt \
  --output-dir runs/benchmark/ablation \
  --gpus 0,1
```

## Recompute

```bash
python benchmark/benchmark_dp3.py recompute \
  --input runs/benchmark/dagger_best/benchmark_results.json \
  --object-translation-m 0.20 \
  --use_contact_mismatch_terminate=True \
  --contact-mismatch-fraction 0.0 \
  --contact-mismatch-consecutive-steps 3
```

Any threshold accepts `none` to disable that failure component. Partial
episodes are excluded by default because they did not reach a simulator
boundary; pass `--include-partial` to retain them in per-episode details (they
still do not count as successes).

The default failure profile is task/interaction oriented rather than a copy of
`BadTrackingZOnly`:

- non-finite simulator/action state terminates immediately;
- absolute actual-vs-reference base height error above 0.30 m or the norm of
  the reference-vs-actual base projected-gravity difference above 0.8 is a
  stability failure. The gravity metric uses the same reference link as DAgger;
  pure world-yaw differences do not change projected gravity. Adjust the latter
  with `--reference-gravity-error`. The old root-up-axis angle is diagnostic only by default;
- task-object absolute z error above 0.25 m or rotation above 90 degrees from the
  final per-environment task reference is an interaction/task-state failure;
- choose object position failure mode with `--object-pos-error-mode`:
  `xyz` uses Euclidean xyz distance, `z` (default) uses absolute z
  difference, and `xy` uses Euclidean xy distance. All use the single
  threshold `--object-translation-m 0.25` (`none` disables position failure).
  New traces record all three metrics for later recomputation. Old traces with
  only 3D distance support `xyz` but cannot recover z/xy errors;
- ordinary failures must persist for 3 steps and no termination is eligible
  before step 3;
- absolute world-upright tilt remains recorded as `robot_tilt_rad` for
  diagnostics and can be enabled with `--robot-tilt-max-rad`, but is disabled
  by default;
- base height error is `abs(ref_pos_w.z - robot_ref_pos_w.z)`, comparing the
  same configured reference link. Adjust it with `--reference-height-m`;
  fixed minimum root height is disabled by default (`--robot-root-height-min-m none`);
- reference gravity/key-body tracking thresholds remain disabled by default;
  enable them with `--reference-gravity-z` and `--key-body-height-m`.

Contact mismatch termination is disabled by default. Set it explicitly with
`--use_contact_mismatch_terminate=True` or
`--use_contact_mismatch_terminate=False`. A mismatch
frame is one where the aligned desired-vs-actual mismatch fraction is strictly
above `--contact-mismatch-fraction` (default 0, i.e. any mismatch). It must
persist for `--contact-mismatch-consecutive-steps` frames (default 3). Actual
contacts are binarized at the force threshold recorded in raw metadata; the
run-manifest default is 1 N. Recompute refuses contact termination if the raw
run had contact matching disabled, avoiding vid2dex's silent all-False fallback.

Action stability is represented only by `action_delta_rms` and is reported
rather than used as a universal binary failure threshold, because action scales
differ across controllers. The core comparison metrics are success/completion,
robot fall stability, object task-state error, contact mismatch, and action
smoothness. The three compact BadTracking-style reference signals remain
optional diagnostics/ablation inputs.
