# OHM

OHM trains a humanoid to follow human motion during object interaction, sitting,
and climbing. First, retarget human demonstrations to the Unitree G1. Then train
tracking experts in simulation. Finally, distill their actions into a shared
visuomotor diffusion policy.

## Installation

Use Bash on Linux with Conda. Install only the environment you need.
If you already have converted motions and contact labels, start with `hssim`.

| Conda environment | Python | Use |
| --- | --- | --- |
| `hsretargeting` | 3.11 | Motion retargeting, MuJoCo conversion and contact labels |
| `hssim` | 3.10 | RL experts, rollout collection, offline BC, DAgger and evaluation |

```bash
git clone https://github.com/isabella4444x/OHM.git
cd OHM
```

Run all commands from the repository root. The requirements below install
OHM in editable mode using the dependency groups in [pyproject.toml](pyproject.toml).
They pin key versions from the working environments. The dated Conda exports
under `docs/` contain machine-specific paths.

### hsretargeting

The retargeting example uses CPU PyTorch and does not require Isaac Sim.

```bash
conda create -n hsretargeting python=3.11 pip -y
conda activate hsretargeting
python -m pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements/hsretargeting.txt
python -c "import cvxpy, igl, mujoco, torch, ohm.retarget.examples.parallel_robot_retarget; print(torch.__version__)"
```

### hssim

The simulation setup uses an NVIDIA GPU, Isaac Sim 4.5.0 (standalone Linux
distribution), Isaac Lab 2.1.0 and PyTorch 2.5.1 with CUDA 11.8.
Extract Isaac Sim to the directory below or adjust `ISAACSIM_PATH`.
For an existing Isaac Lab checkout, skip the clone and use its actual path.
The `_isaac_sim` symlink should point to the extracted simulator directory.

```bash
conda create -n hssim python=3.10 pip -y
conda activate hssim
export ISAACSIM_PATH="$HOME/software/IsaacSim-4.5.0"
export ISAACLAB_PATH="$HOME/software/IsaacLab-2.1.0"
test -f "$ISAACSIM_PATH/setup_conda_env.sh" || echo "Check ISAACSIM_PATH before continuing"
git clone --branch v2.1.0 --depth 1 https://github.com/isaac-sim/IsaacLab.git "$ISAACLAB_PATH"
ln -s "$ISAACSIM_PATH" "$ISAACLAB_PATH/_isaac_sim"
python -m pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu118
python -m pip install -e "$ISAACLAB_PATH/source/isaaclab" -e "$ISAACLAB_PATH/source/isaaclab_assets" -r requirements/hssim.txt
```

In each new training shell, activate the environment and load the simulator
paths. Skip the last four lines if your Conda activation hook already sets
them. Use the same installation paths as above.

```bash
conda activate hssim
export ISAACSIM_PATH="$HOME/software/IsaacSim-4.5.0"
export ISAACLAB_PATH="$HOME/software/IsaacLab-2.1.0"
source "$ISAACSIM_PATH/setup_conda_env.sh"
export PYTHONPATH="$CONDA_PREFIX/lib/python3.10/site-packages:${PYTHONPATH:-}"
```

Check that Python sees Isaac Sim and the GPU before starting a run.

```bash
python - <<'PYTHON'
from importlib.util import find_spec
import torch, isaaclab, hydra, accelerate, tensordict, warp, ohm
assert find_spec("isaacsim") is not None, "Check the Isaac Sim environment setup"
assert torch.cuda.is_available(), "Check the NVIDIA driver and PyTorch CUDA build"
print(torch.__version__, torch.cuda.get_device_name(0))
PYTHON
```

### Assets and data

The files required by the examples below are not yet available for download.

- [ ] **TODO** Upload `assets/` (robot, object and scene models) and add the download link.
- [ ] **TODO** Upload `data/` (motion data) and add the download link.

If you already have these files, place or symlink both directories at the repository root.
Use a writable `logs/` directory for checkpoints. Keep the same shell for
RL and collection so the motion and object settings carry over.

## 1. Retargeting

This example uses two OMOMO sequences from
`data/retargeting/demo_data/OMOMO_new/`. Pass the filenames without `.pt`.

```bash
conda activate hsretargeting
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

Switch to [hssim](#hssim) and load the simulator paths before proceeding.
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
