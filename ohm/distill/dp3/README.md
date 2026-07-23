# OHM DP3 distillation

This pipeline trains a diffusion-policy student directly from OHM processed
WebDataset-style tar files.

## Data contract

- observation: `proprio` `(T,57)` and camera `observation_pointcloud` `(T,2048,3)`
- reference condition: `motion_condition` `(T,58)` and `condition_pointcloud` `(T,1024,3)`
- target: expert `actions` `(T,29)` with `action_loss_mask`

The action representation is selected consistently across processing, training,
and evaluation with `USE_DELTA_ACTION`:

- `False` (default): the existing normalized absolute controller,
  `q_target = q_default + action_scale * action`.
- `True`: normalized current-joint delta using the same per-DOF scales as the
  expert absolute controller,
  `delta_action = (clip(expert_q_target) - q_current) / action_scales`; the
  student controller freezes
  `q_target = clip(q_current + action_scales * delta_action)` once per
  environment step. Both preprocessing and control use the robot's soft joint
  limits for the clip.

Processed metadata records `use_delta_action`, `action_type`, `action_units`,
and `delta_action_reference`. Training and evaluation reject mismatched
datasets/checkpoints/controllers instead of silently applying the wrong action
semantics.

`motion_condition` is reference-trajectory data, not measured robot state. Its
layout is left/right wrist pose, left/right ankle pose, then the positions of
the remaining tracked bodies. The exact slices and body names are recorded in
each episode's `motion_condition_layout` metadata.

All geometric inputs are expressed in the ego-camera frame: motion poses,
object/terrain condition clouds, depth observation clouds, and synthetic robot
clouds. `pointcloud_utils.py` owns pose conversion, template loading, FPS, and
the `build_condition_pointcloud` / `build_robot_pointcloud` implementations.

The synthetic robot cloud is built from actual robot link poses and per-link
URDF/NPZ surface templates. It is an optional observation source, not a
condition. With the default source mask, it is concatenated with the segmented
depth cloud before the observation DP3 encoder. Disable it with:

```bash
bash scripts/distill/train_ddp.sh task.use_synthetic_robot_pointcloud=false
```

The dataset extracts required `.npy` members once into an mmap cache. DDP ranks
share the cache through the operating-system page cache instead of repeatedly
decompressing the tar.

## Train

```bash
INPUT_DIR=data/collect/raw/woodchair_002_w_hands \
OUTPUT=data/collect/processed/woodchair_002_w_hands/data.tar \
bash scripts/collect/run_process_distill_data.sh

OHM_DP3_DATA=/home/salty/OHM/data/collect/processed/woodchair_002_w_hands/data.tar \
NUM_GPUS=1 MIXED_PRECISION=no \
bash scripts/distill/train_ddp.sh
```

Hydra overrides can be appended to the command, for example:

```bash
bash scripts/distill/train_ddp.sh \
  training.num_epochs=1 training.max_train_steps=2 \
  dataloader.batch_size=4 logging.mode=disabled
```

Use `NUM_GPUS=2` (or more) to launch Accelerate DDP.

## Delta-action workflow

Existing absolute raw rollouts can be reprocessed without recollection:

```bash
USE_DELTA_ACTION=True bash scripts/collect/run_process_distill_data.sh
```

The default output is suffixed with `_delta`, so the absolute processed tar is
not overwritten. Train and evaluate with the same switch:

```bash
USE_DELTA_ACTION=True bash scripts/distill/train_ddp.sh

USE_DELTA_ACTION=True CHECKPOINT=/path/to/delta_checkpoint.ckpt \
  bash scripts/distill/run_eval_distill.sh
```

`USE_DELTA_ACTION=True` selects `JointPositionDeltaActionTerm` during eval.
The expert collector still uses its original absolute-action controller and,
when requested, serializes the equivalent current-joint delta supervision.

For action replay, the default `DELTA_REPLAY_MODE=recorded-target` reconstructs
the safe PD target stored by each delta label, then re-anchors the command to
the live joint position before passing it through the delta controller. This
avoids accumulating an open-loop recorded delta after simulator state drift.
Use `DELTA_REPLAY_MODE=recorded-delta` only to debug that open-loop behavior.

## Absolute-action and condition distribution analysis

The analysis workflow intentionally uses the original absolute-action contract
(`USE_DELTA_ACTION=False`). First capture the exact reference conditions and
actions seen by an online eval rollout:

```bash
USE_DELTA_ACTION=False VIDEO_ENABLED=False NUM_ENVS=4 NUM_EVAL_STEPS=128 \
  DISTRIBUTION_DUMP_NPZ=logs/dp3/<run>/eval_rollout/distribution_samples.npz \
  bash scripts/distill/run_eval_distill.sh
```

Then compare expert labels, held-out teacher-forced student predictions, online
student predictions, and training/eval conditions:

```bash
CHECKPOINT=logs/dp3/<run>/checkpoints/<checkpoint>.ckpt \
DATA=data/collect/processed/<dataset>/data.tar \
EVAL_DUMP=logs/dp3/<run>/eval_rollout/distribution_samples.npz \
OUTPUT_DIR=logs/dp3/<run>/distribution_analysis \
  bash scripts/distill/run_analyze_dp3_distributions.sh
```

The condition report contains two deliberately separate comparisons:

- `matched_same_timestep` reconstructs reference conditions only from arrays
  saved by collect/process and pairs them with training actual conditions at
  the same trajectory timestep. This isolates the actual/reference source and
  camera-frame difference.
- `online_eval_vs_stored_reference_same_timestep` verifies that the tensors
  built online by eval equal the reference tensors reconstructed from the
  stored arrays. `online_eval_input_vs_full_training_distribution` is retained
  as an OOD diagnostic, but is explicitly not phase-matched.

Outputs are `summary.json`, the full `distribution_analysis.json`, and action
and condition histogram PNGs. For the original controller, action error is also
reported as absolute PD-target error in radians using the configured per-joint
action scales.
