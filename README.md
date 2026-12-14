# OHM

OHM trains a humanoid to follow human motion during object interaction, sitting,
and climbing. First, retarget human demonstrations to the Unitree G1. Then train
tracking experts in simulation. Finally, distill their actions into a shared
visuomotor diffusion policy.

Run the examples from the repository root in Bash. Use the same shell for
training and rollout collection so the motion and object settings carry over.
The examples assume a configured simulation environment with Isaac Sim,
Isaac Lab and PyTorch. On Superman, activate it with `conda activate hssim`.

The repository expects local directories or symlinks for `assets/` (robot and
scene models), `data/` (motions and rollouts), and `logs/` (training runs).
A fresh clone requires these resources separately.

## 1. Retargeting

This example uses two OMOMO sequences from
`data/retargeting/demo_data/OMOMO_new/`. Pass the filenames without `.pt`.

```bash
bash scripts/retarget/run_omomo_batch_retarget_obj_interact.sh \
  --object-name trashcan --file-list sub2_trashcan_003 sub2_trashcan_004
```

The batch script solves for G1 joint positions, converts them to tracking
trajectories, and computes contacts. Existing outputs are skipped by default.

| Output | Directory under `data/retargeting/` |
| --- | --- |
| Joint trajectories | `demo_results/g1/object_interaction/` |
| RL reference motions | `converted_res/object_interaction/` |
| Matching contact labels | `contact_res/object_interaction/` |

For other motion sources, see the [AMASS](scripts/retarget/run_amass_batch_retarget_robot_only.sh),
[LAFAN](scripts/retarget/run_lafan_batch_retarget_robot_only.sh), and
[climbing](scripts/retarget/run_climbing_batch_retarget.sh) launchers.

## 2. Train RL experts

Train one whole-body tracking expert on the two converted motions. Each motion
must have a corresponding contact file in the same position in the list.

```bash
motions=data/retargeting/converted_res/object_interaction
export MOTION_FILES="$motions/sub2_trashcan_003_mj_w_obj.npz,$motions/sub2_trashcan_004_mj_w_obj.npz"
export CONTACT_FILES="${MOTION_FILES//converted_res/contact_res}"
export OBJECT_URDF_FILE=assets/objects/trashcan/trashcan.urdf
TRAINING_NUM_ENVS=4096 bash scripts/rl/run_train_multi_trajs_randomization.sh
```

Adjust the environment count to fit GPU memory. Keep the selected
`model_*.pt` and its run configuration together under `logs/rl/WholeBodyTracking/`.
The collector uses the expert configuration to reconstruct the rollout environment.

For [sitting](scripts/rl/run_train_multi_sitting.sh) and
[climbing](scripts/rl/run_train_multi_climbing.sh), use the task-specific
launchers to pair the reference motions with their support geometry.

## 3. Distill a visuomotor policy

### Offline behavior cloning

Set `CHECKPOINT` to the expert file from step 2. The collector defaults to a
largebox experiment, so keep the three exported variables from step 2 set.

```bash
read -r -p "Path to the trained expert model_*.pt: " CHECKPOINT
export CHECKPOINT
export DATASET_NAME=trashcan_003_004
bash scripts/collect/run_collect_multi.sh
bash scripts/collect/run_process_distill_data_multi.sh
```

Collection writes episodes to `data/collect/raw/$DATASET_NAME/`. Processing
writes a dataset under `data/collect/processed/`. Use the **processed directory
name** printed by the processor, including any modality suffix. Select a DP3
configuration matching its observations and reference representation.

```bash
read -r -p "Processed dataset directory name: " DATASET_NAME
CONFIG_NAME=train_ohm_dp3_joint_relative NUM_GPUS=1 bash scripts/distill/train_ddp.sh
```

### Online multi-expert DAgger

DAgger collects states visited by the student, queries the corresponding
experts for action labels, and updates one student across groups. Prepare a
[manifest](scripts/dagger/expert_groups_all_obj_interaction_V2.json) with one
entry per available expert. Match each checkpoint to its object URDF and
training motions. The full example requires multiple experts.

```bash
EXPERT_GROUPS=scripts/dagger/expert_groups_all_obj_interaction_V2.json \
  bash scripts/dagger/run_dagger_multi_roll_all_obj_interaction.sh
```

Check the student configuration and normalization dataset before launching.
To initialize from offline training, set `STUDENT_CHECKPOINT` to a compatible
student checkpoint and match `STUDENT_CONFIG_NAME` to its architecture.
Runs are written under `logs/dagger/`. Use the
[evaluation launcher](scripts/distill/run_eval_distill_multi.sh) with the
student checkpoint and held-out motions.
