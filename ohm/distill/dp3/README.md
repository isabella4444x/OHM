# OHM DP3 distillation

This pipeline trains a diffusion-policy student directly from OHM processed
WebDataset-style tar files.

## Data contract

- observation: `proprio` and `observation_pointcloud` `(T,2048,3)`
- reference condition: `motion_condition` `(T,62)` and `condition_pointcloud` `(T,1024,3)`
- target: expert `actions` `(T,29)` with `action_loss_mask`

The default base-pose contract uses `WITH_BASE=True` and
`RELATIVE_POSE_TO_BASE=True`:

- `proprio`: pelvis pose 7, four wrist/ankle poses 28, joint positions 29.
- `motion_condition`: pelvis pose 7, four wrist/ankle poses 28, and the
  positions of the nine remaining tracked bodies 27.
- Pelvis poses are env-local XYZW poses. Wrist/ankle poses and remaining
  tracked-body positions follow `RELATIVE_POSE_TO_BASE`.

Point-cloud coordinates are controlled independently by `PC_FRAME=cam|base`.
All observation, synthetic-robot, object-condition, and terrain-condition
clouds use that one frame family. `cam` means ego camera; `base` means the
pelvis yaw-only heading frame. For hindsight actual conditions, transition row
`t` stores `object(t+1) @ frame(t+1)`; it never combines a future object with
`frame(t)`. Changing `RELATIVE_POSE_TO_BASE` does not change any point cloud.

Collection uses `INCLUDE_ROBOT_ALL=True` by default. The camera raycaster then
includes the manipulated object plus the same complete G1 link set used by
InstinctLab, and both the saved depth image and online observation point cloud
see those meshes. Set `INCLUDE_ROBOT_ALL=False` to restore partial robot mesh
selection via `INCLUDE_HANDS` and `INCLUDE_FOOTS`; those two switches are
ignored while the all-robot mode is enabled.

With `USE_DEPTH=True`, collection starts from a `120x213` 16:9 camera raster and
stores only the normalized, cropped, resized `1x18x32` float16 student input;
processing converts it to float32 without storing a duplicate full-resolution
depth stream. `DEPTH_NORMALIZATION_MAX_M=2.0` clips and normalizes the student
input independently of the camera sensor's physical far-clipping distance.
`DEPTH_SOURCE=noised|raw` and the normalization maximum must match in collect,
process, and train. DAgGER/eval reads both settings from the checkpoint and
applies the identical online preprocessing.

`SAVE_EGO_CAMERA_SAMPLED_FRAMES=True` is visualization/debug output only. It
writes interval samples using the configured `DEPTH_SOURCE`, with the same
validity handling, clipping, and `DEPTH_NORMALIZATION_MAX_M` normalization as
the student input. It retains the native `120x213` camera resolution (no crop
or resize) and writes full-range uint16 PNGs. These samples are not placed in
`data.tar`; the student depth channel remains the compact `1x18x32` tensor.

Set both switches to `False` to retain the legacy `(57,58)` contract. Setting
`RELATIVE_POSE_TO_BASE=True` without `WITH_BASE=True` is rejected.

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

`motion_condition` is reference-trajectory data, not measured robot state. The
exact slices, body names, and per-pose coordinate frames are recorded in each
episode's `motion_condition_layout` metadata. `pointcloud_utils.py` owns pose
conversion, template loading, FPS, and the `build_condition_pointcloud` /
`build_robot_pointcloud` implementations.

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
WITH_BASE=True RELATIVE_POSE_TO_BASE=True PC_FRAME=cam \
bash scripts/collect/run_process_distill_data.sh

OHM_DP3_DATA=/home/salty/OHM/data/collect/processed/woodchair_002_w_hands/data.tar \
WITH_BASE=True RELATIVE_POSE_TO_BASE=True PC_FRAME=cam \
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

## Point-cloud encoder ablations

`train_ddp.sh` exposes the implemented backbones directly:

```bash
# Existing shared-MLP + global-max baseline.
POINTCLOUD_ENCODER=dp3 SHARE_ENCODER=False \
  bash scripts/distill/train_ddp.sh

# Hierarchical PointNet++ using the installed pointnet2_ops CUDA extension.
POINTCLOUD_ENCODER=pointnet2_ssg_cuda SHARE_ENCODER=False \
  bash scripts/distill/train_ddp.sh

# Pure-PyTorch hierarchical k-NN PointNet++ or dynamic-graph DGCNN.
POINTCLOUD_ENCODER=pointnet2 SHARE_ENCODER=False \
  bash scripts/distill/train_ddp.sh
POINTCLOUD_ENCODER=dgcnn SHARE_ENCODER=False \
  bash scripts/distill/train_ddp.sh
```

`pointnet2_ssg_cuda` is the recommended first local-neighborhood ablation on
the training GPU. It uses FPS plus radius neighborhoods; `pointnet2` uses FPS
plus k-NN. The installed `pointnet2_ops` supplies CUDA FPS, so PyTorch3D is not
required on this machine. `SHARE_ENCODER=True` ties observation and condition
point-cloud weights. That reduces encoder parameters, but both clouds still
need separate forward activations, so it is not expected to halve step time or
activation memory. Keep the source mask enabled when sharing so observation,
synthetic-robot, and condition points remain distinguishable.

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
