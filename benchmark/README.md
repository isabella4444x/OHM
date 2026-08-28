# OHM DP3 benchmark

This benchmark follows the `vid2dex/benchmark` split between online rollout and
offline recomputation:

- `run` starts Isaac Sim jobs, writes one `raw_trace.npz` per method/case, and
  maintains a `benchmark_results.json` index.
- `recompute` never starts the simulator. It applies new failure thresholds and
  rebuilds per-episode, per-source, per-method, and per-group metrics from the
  saved traces.

The raw trace contains rewards and episode boundaries plus a compact core set:
robot height/tilt, task-object pose error, desired-vs-actual contact mismatch,
one action-smoothness signal, and optional reference-tracking diagnostics.
Rotations are stored in radians. Existing eval behavior is unchanged unless
`BENCHMARK_RAW_NPZ` (or `--benchmark-raw-npz`) is provided.

## Run

Use the same environment as `scripts/distill/run_eval_distill_multi.sh`:

```bash
cd /root/OHM
source /root/.holosoma_deps/miniconda3/etc/profile.d/conda.sh
conda activate hssim

python benchmark/benchmark_dp3.py run \
  --manifest benchmark/benchmark_manifest.json \
  --output-dir runs/benchmark/dagger_best \
  --gpus 0,1,2,3 \
  --num-workers 4
```

`CUDA_VISIBLE_DEVICES` is set per worker and the evaluator sees its assigned GPU
as `cuda:0`. `--num-workers` defaults to the number of distinct GPU ids.
Jobs assigned to the same physical GPU are serialized even when more workers
are requested, preventing accidental same-GPU simulator overlap.
`--resume` skips jobs with both raw and metrics outputs already present.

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
case's `env` are merged in that order. Common lowercase keys such as
`num_envs`, `randomization_mode`, and `video_enabled` map to the corresponding
variables in `run_eval_distill_multi.sh`; uppercase environment names are also
accepted. `extra_args` are passed to `eval_distill.py` through the shell script.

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
- robot root height below 0.30 m or absolute robot tilt above 60 degrees is a
  stability failure;
- task-object translation above 0.25 m or rotation above 90 degrees from the
  final per-environment task reference is an interaction/task-state failure;
- ordinary failures must persist for 3 steps and no termination is eligible
  before step 3;
- reference root/key-body tracking thresholds are disabled by default, but can
  be enabled with `--reference-height-m`, `--reference-gravity-z`, and
  `--key-body-height-m` for a BadTracking-style ablation.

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
