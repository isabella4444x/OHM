# Climbing expert benchmark

Manifest: `benchmark/benchmark_expert_climbing_manifest.json`.
Four jobs bind each checkpoint to its own motions, contacts and static terrain.
All 13 motion terrain provenance files were checked against world-space collision
triangle geometry, including mesh scales and fixed-joint transforms. Each group
also matches its expert saved motion list and terrain. This is a configuration
and geometry check, not a simulator performance result.

The manifest uses 12 environments (divisible by both 3 and 4 motions), 2200
simulation steps, no trajectory/startup/reset randomization and no pointcloud
inputs. Cameras/video are off unless requested. Experts retain their saved actor
observations and controller. The longest reference is 1097 frames at 50 Hz.

## Termination and scoring

`run` always passes `--no-terminate`: simulator bad-tracking and timeout terms
are disabled. Motion wraps remain. Raw traces are scored afterward using the
first threshold violation. Defaults are object-task oriented and MUST be
overridden for this manifest: object metrics are absent for climbing.
Thresholds are CLI arguments, not manifest env fields.

RL-style scoring below uses reference height 0.5 m, gravity z difference 0.8,
key wrist/ankle height 0.25 m, one failure step and no warmup exclusion.
DAgger-style scoring uses the same height checks, 3D gravity distance 0.8 and
three consecutive failure steps. This does not enable GroundMotion termination.
NaN detection stays enabled; contact mismatch is recorded but not a failure gate.

Raw measurements are pre-action, whereas the live environment checks termination
inside its step. Offline first-failure timing is therefore not guaranteed bitwise
identical to live termination (including possible one-step differences). No claim
of a live RL-vs-DAgger rollout comparison is made by recomputing scores.

## Run once with RL-style scoring

Choose free physical GPU IDs; the example uses 4,5. Do not reuse occupied cards.

```bash
# Run from the repository root
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate hssim
python benchmark/benchmark_expert.py run \
  --manifest benchmark/benchmark_expert_climbing_manifest.json \
  --output-dir tmp/benchmark_climbing_experts_rl \
  --gpus 4,5 --num-workers 2 \
  --object-translation-m none --object-rotation-rad none \
  --reference-height-m 0.5 --reference-gravity-z 0.8 \
  --reference-gravity-error none --key-body-height-m 0.25 \
  --consecutive-failure-steps 1 --min-failure-step 0
```

Append `--video --video-length 1200` to request a representative environment
video per job. Append `--dry-run` only for job/path validation (no simulation).
Use a new output directory for a second run. Trailing incomplete motion segments
are excluded by default; repeated completed cycles are included, so differing
motion lengths can contribute different episode counts. Inspect per-motion
results, not only the aggregate.

## Re-score identical traces with DAgger-style criteria (no GPU rollout)

```bash
python benchmark/benchmark_expert.py recompute \
  --input tmp/benchmark_climbing_experts_rl/benchmark_results.json \
  --output tmp/benchmark_climbing_experts_rl/benchmark_results_dagger.json \
  --object-translation-m none --object-rotation-rad none \
  --reference-height-m 0.5 --reference-gravity-z none \
  --reference-gravity-error 0.8 --key-body-height-m 0.25 \
  --consecutive-failure-steps 3 --min-failure-step 0
```

Validated without Isaac startup: four manifest jobs, all required files, each
checkpoint's resolved configuration, terrain flag and path, saved algorithm
preservation, termination disabled, and existing object-manifest fallback.
No benchmark simulations were launched during preparation.
