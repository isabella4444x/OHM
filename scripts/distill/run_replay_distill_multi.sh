#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" >/dev/null && pwd)"
PROJECT_ROOT="$(cd -- "$SCRIPT_DIR/../.." >/dev/null && pwd)"
cd "$PROJECT_ROOT"

if [[ -f "$HOME/.holosoma_deps/miniconda3/etc/profile.d/conda.sh" ]]; then
  # shellcheck disable=SC1091
  source "$HOME/.holosoma_deps/miniconda3/etc/profile.d/conda.sh"
  conda activate hssim
elif [[ -f "$PROJECT_ROOT/scripts/source_isaacsim_setup.sh" ]]; then
  # shellcheck disable=SC1091
  source "$PROJECT_ROOT/scripts/source_isaacsim_setup.sh"
fi

DATASET_NAME="${DATASET_NAME:-sub3_largebox_003_004_005_multi_w_hands_contact_traj_dr}"
DATA="${DATA:-data/collect/processed/$DATASET_NAME/data.tar}"
REPLAY_TEMPLATE_FILE="${REPLAY_TEMPLATE_FILE:-data/retargeting/converted_res/object_interaction/sub3_largebox_004_mj_w_obj.npz}"
REPLAY_CONTACT_FILE="${REPLAY_CONTACT_FILE:-${REPLAY_TEMPLATE_FILE/\/converted_res\//\/contact_res\/}}"
TRAJ_ID="${TRAJ_ID:-${TRAJ_IDX:-0}}"
USE_D435_CAMERA="${USE_D435_CAMERA:-False}"

case "${USE_D435_CAMERA,,}" in
  true|1|yes|y|on) USE_D435_CAMERA_TYRO=True ;;
  false|0|no|n|off) USE_D435_CAMERA_TYRO=False ;;
  *) echo "USE_D435_CAMERA must be true/false or 1/0" >&2; exit 2 ;;
esac

[[ -f "$REPLAY_TEMPLATE_FILE" ]] || { echo "Missing replay buffer template" >&2; exit 1; }
[[ -f "$REPLAY_CONTACT_FILE" ]] || { echo "Missing replay contact template" >&2; exit 1; }

[[ "$TRAJ_ID" =~ ^[0-9]+$ ]] || { echo "TRAJ_ID must be a non-negative integer" >&2; exit 2; }
TRAJ_IDX="$TRAJ_ID"

selected="$(python "$PROJECT_ROOT/scripts/collect/multi_dataset_info.py" \
  "$DATA" --anonymous --trajectory-index "$TRAJ_ID")"

NUM_ENVS="${NUM_ENVS:-1}"
if ! [[ "$NUM_ENVS" =~ ^[1-9][0-9]*$ ]]; then
  echo "NUM_ENVS must be a positive integer" >&2
  exit 2
fi

export DATASET_NAME DATA TRAJ_IDX NUM_ENVS
export MOTION_FILE="$REPLAY_TEMPLATE_FILE"
export CONTACT_FILE="$REPLAY_CONTACT_FILE"
export USE_PC="${USE_PC:-True}"
export VISUALIZE_CONDITION_PC="${VISUALIZE_CONDITION_PC:-False}"
export CONDITION_PC_POINT_RADIUS="${CONDITION_PC_POINT_RADIUS:-0.006}"
if [[ "${VISUALIZE_CONDITION_PC,,}" == "true" || "${VISUALIZE_CONDITION_PC}" == "1" ]]; then
  USE_PC=True
  export USE_PC
fi
export HIDE_SOURCE_TEMPLATE_INFO=True

echo "Replaying mixed processed trajectories"
echo "Data: $DATA"
echo "Selected: $selected"
echo "Replay envs: $NUM_ENVS; use_pc=$USE_PC"
echo "D435 camera profile: $USE_D435_CAMERA_TYRO"

if [[ "${VISUALIZE_CONDITION_PC,,}" == "true" || "${VISUALIZE_CONDITION_PC}" == "1" ]]; then
  ENV_CLASS=ohm.rl.envs.wbt.wbt_pointcloud_manager.WholeBodyTrackingPointCloudManager
else
  ENV_CLASS=ohm.rl.envs.wbt.wbt_manager.WholeBodyTrackingManager
fi

exec bash "$SCRIPT_DIR/run_replay_distill.sh" \
  --env-class "$ENV_CLASS" \
  --simulator.config.scene.ego-pointcloud.use-d435-camera "$USE_D435_CAMERA_TYRO" \
  "$@"
