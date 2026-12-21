# OHM

[![Hugging Face Model](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Model-FFD21E)](https://huggingface.co/isabella4444x/OHM-G1)
[![Hugging Face Dataset](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Dataset-FFD21E)](https://huggingface.co/datasets/isabella4444x/OHM-Data)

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

### Assets, motions and weights

Download the [OHM-G1 student](https://huggingface.co/isabella4444x/OHM-G1) and the [OHM-Data benchmark files](https://huggingface.co/datasets/isabella4444x/OHM-Data) from Hugging Face. Both repositories are public.

**Direct downloads** · [Epoch 250 checkpoint](https://huggingface.co/isabella4444x/OHM-G1/resolve/main/ohm_all3_pc_epoch0250.ckpt?download=true) · [Shared assets](https://huggingface.co/datasets/isabella4444x/OHM-Data/resolve/main/assets.zip?download=true) · [Object interaction](https://huggingface.co/datasets/isabella4444x/OHM-Data/resolve/main/object_interaction.zip?download=true) · [Climbing](https://huggingface.co/datasets/isabella4444x/OHM-Data/resolve/main/climbing.zip?download=true) · [Sitting](https://huggingface.co/datasets/isabella4444x/OHM-Data/resolve/main/sitting.zip?download=true)

For automatic installation, run these commands from a clean checkout with the
[Hugging Face CLI](https://huggingface.co/docs/huggingface_hub/en/guides/cli) installed.

```bash
hf download isabella4444x/OHM-Data --repo-type dataset --local-dir ../ohm-data
hf download isabella4444x/OHM-G1 --local-dir ../ohm-model
bash benchmark/install_all3.sh ../ohm-data ../ohm-model
```

The installer verifies the five SHA-256 hashes before extraction. For manual
installation, unpack all four ZIPs at the repository root and copy the model
to the path below. The benchmark subset includes 97 paired motion and contact
files. It excludes raw human datasets, training logs and individual RL experts.
With the simulator installed, skip to [Benchmark](#benchmark) for inference.

| Path | Contents |
| --- | --- |
| `assets/` | G1 meshes, object and scene assets, and point clouds |
| `data/retargeting/` | Converted motions, contact labels and climbing terrain files |
| `data/generated_new/` | Generated clips and their matching labels |
| `checkpoints/ohm_all3_pc_epoch0250.ckpt` | Shared point-cloud student, epoch 250, EMA weights for inference |

Use a writable `logs/` directory. Run commands from the repository root.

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

## 3. Train one point-cloud policy across all three tasks

Activate `hssim`. Edit the expert checkpoint and configuration paths in the
[training groups](scripts/dagger/expert_groups_all3_seen.json) and
[smoke groups](scripts/dagger/expert_groups_all3_smoke.json) to match your RL runs.
Keep each expert paired with its motions, contacts and scene. Online DAgger
collects its own rollouts. It does not require an offline BC dataset.

```bash
# Check arguments and file paths without starting Isaac Sim.
bash scripts/dagger/run_all3_seen_pc.sh --dry-run

# Run one short epoch with all three tasks before a full run.
CUDA_VISIBLE_DEVICES=0 bash scripts/dagger/run_all3_seen_pc.sh smoke

# Use a new output directory for each independent run.
CUDA_VISIBLE_DEVICES=0,1 OUTPUT_DIR=logs/dagger/all3_pc NUM_EPOCHS=250 \
  bash scripts/dagger/run_all3_seen_pc.sh
```

The full run rotates through 25 expert groups covering 57 SEEN motions
(40 object interaction, 10 climbing, 7 sitting). Each epoch selects two
groups per task. By default each GPU runs one worker with 40 environments.
The launcher saves checkpoints every 10 epochs and evaluates every 20.

To resume after 100 completed epochs, keep the original output directory
and its full training checkpoint `checkpoints/epoch=0100.ckpt`.
Replay starts empty on restart. The inference download cannot resume training.

```bash
CUDA_VISIBLE_DEVICES=0,1 OUTPUT_DIR=logs/dagger/all3_pc NUM_EPOCHS=250 \
  bash scripts/dagger/run_all3_seen_pc.sh resume 100
```

## Benchmark

Use the six manifests in `benchmark/all3_<task>_<split>.json`.
The launcher defaults to the epoch 250 weights above. To evaluate another
student, set `CHECKPOINT` to its path. Use a separate output directory for
each run to avoid mixing results.

```bash
bash benchmark/run_all3_pc.sh object_interaction SEEN --dry-run
GPUS=0 bash benchmark/run_all3_pc.sh sitting UNSEEN --video
GPUS=0,1 bash benchmark/run_all3_pc.sh all all
```

Results go to `results/benchmark/all3_pc_<timestamp>/<task>/<split>/`.
A dry run only checks the evaluation plan. Keep SEEN and UNSEEN results separate.

## Optional baseline — offline behavior cloning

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
