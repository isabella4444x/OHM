# Joint-condition experiment

`use_joints_condition=True` selects the versioned `base_joint_q_qvel_v1`
layout. The old geometry layout remains available with False and through
the original training configs. No automatic CONFIG_NAME selection is used.

## Inputs

- Proprio (100D): actual torso xyz/xyzw (7), joint q (29), torso angular
  velocity (3), joint qvel (29), projected gravity (3), previous action (29).
- Motion condition (65D): torso xyz/xyzw (7), joint q (29), joint qvel (29).
- Torso poses retain env-local translation and world-axis orientation.
  Joint values retain simulator DOF order, radians and radians/second.
- PC/depth observations, object-condition PC, and the 29D action interface
  are unchanged. Depth is an observation, not an object-reference condition.

`use_actual_condition` is the only public hindsight switch. The old
`use_actual_object_condition` option and the proposed separate
`use_actual_action` option are not supported. An old metadata key is read
only for backwards-compatible inspection of historical artifacts.

- False: object reference PC and reference robot motion condition.
- True: actual object PC and, for joint-layout students, actual robot
  base/q/qvel. The legacy geometry representation retains its historical
  reference-body construction when use_joints_condition=False.
- The offline collector's recorded action remains the label (`action_field`
  and `use_delta_action` keep their existing meanings). DAgger uses executed
  actions for hindsight samples and queried expert actions for reference
  samples; clean teacher-mix reference anchors remain reference-conditioned.
- Proprio always uses actual observations, independently of this switch.

The row-time contract is unchanged: motion row r uses robot state at r;
actual object PC uses object(r+1) in cam/base(r+1) with the existing offset.
Dense and extra motion windows index the same row series. No additional
shift is introduced for q/qvel. Online eval/inference uses reference motion
and object trajectories because future actual states do not yet exist.

## Process and train on 31985

```bash
# Run from the repository root
USE_JOINTS_CONDITION=True USE_ACTUAL_CONDITION=True USE_DEPTH=True \
  DATASET_NAME=sub7_8_largebox_torso_0904 \
  bash scripts/collect/run_process_distill_data_multi.sh

CONFIG_NAME=train_ohm_dp3_joint_condition \
  DATASET_NAME=sub7_8_largebox_torso_0904_depth_joints \
  USE_PC=True USE_DEPTH=False \
  bash scripts/distill/train_ddp.sh
```

The process script defaults to a separate `_joints` output suffix; specify
different OUTPUT paths when comparing actual/reference datasets. For a
reference dataset set USE_ACTUAL_CONDITION=False in both commands. Train
depth-only with USE_PC=False USE_DEPTH=True, or both with both True.
The new config has history 2 visual / 6 proprio, horizon 12, execution 1,
extra offsets [12,24], and resume=False. Start a new checkpoint: input-layer
weights and normalizers from 128D/62D checkpoints are not interchangeable.

The input MLPs use shape_meta; the diffusion and visual backbones are unchanged.
Legacy body-position/quaternion augmentation is rejected for joint layouts.
Object PC augmentation remains independently configurable.

## Tests

```bash
CUDA_VISIBLE_DEVICES= python -m pytest benchmark/test_joints_condition.py -q
OHM_JOINTS_TEST_RAW=data/collect/raw/sub7_8_largebox_torso_0904/data.tar \
  CUDA_VISIBLE_DEVICES= python -m pytest benchmark/test_joints_condition.py -q
```
