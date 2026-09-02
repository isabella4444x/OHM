#!/usr/bin/env bash
set -euo pipefail

# Collect ray-caster point-cloud rollouts from one multi-sequence WBT expert.
# All collection behavior remains in run_collect_with_pc.sh; this wrapper
# supplies the fixed multi environment and aligned motion/contact lists.

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" >/dev/null && pwd)"
PROJECT_ROOT="$(cd -- "$SCRIPT_DIR/../.." >/dev/null && pwd)"
cd "$PROJECT_ROOT"

# CHECKPOINT="${CHECKPOINT:-logs/rl/WholeBodyTracking/20260731_142914-g1_29dof_wbt_largebox_multi_3seq_traj_dr-locomotion/model_29999.pt}"
CHECKPOINT="${CHECKPOINT:-logs/rl/WholeBodyTracking/20260824_063716-g1_29dof_wbt_largebox_multi_10seq_traj_dr-locomotion/model_08000.pt}"

DEFAULT_MOTION_FILES="data/retargeting/converted_res/object_interaction/sub7_largebox_042_mj_w_obj.npz"
DEFAULT_MOTION_FILES+=",data/retargeting/converted_res/object_interaction/sub7_largebox_043_mj_w_obj.npz"
DEFAULT_MOTION_FILES+=",data/retargeting/converted_res/object_interaction/sub7_largebox_045_mj_w_obj.npz"
DEFAULT_MOTION_FILES+=",data/retargeting/converted_res/object_interaction/sub7_largebox_046_mj_w_obj.npz"
DEFAULT_MOTION_FILES+=",data/retargeting/converted_res/object_interaction/sub7_largebox_047_mj_w_obj.npz"
DEFAULT_MOTION_FILES+=",data/retargeting/converted_res/object_interaction/sub8_largebox_042_mj_w_obj.npz"
DEFAULT_MOTION_FILES+=",data/retargeting/converted_res/object_interaction/sub8_largebox_043_mj_w_obj.npz"
DEFAULT_MOTION_FILES+=",data/retargeting/converted_res/object_interaction/sub8_largebox_045_mj_w_obj.npz"
DEFAULT_MOTION_FILES+=",data/retargeting/converted_res/object_interaction/sub8_largebox_046_mj_w_obj.npz"
DEFAULT_MOTION_FILES+=",data/retargeting/converted_res/object_interaction/sub8_largebox_047_mj_w_obj.npz"
MOTION_FILES="${MOTION_FILES:-$DEFAULT_MOTION_FILES}"
CONTACT_FILES="${CONTACT_FILES:-}"

trim_whitespace() {
  local value="$1"
  value="${value#"${value%%[![:space:]]*}"}"
  value="${value%"${value##*[![:space:]]}"}"
  printf '%s' "$value"
}

split_csv() {
  local csv="$1"
  local -n output_ref="$2"
  local raw_values=()
  IFS=',' read -r -a raw_values <<< "$csv"
  output_ref=()
  local raw_value value
  for raw_value in "${raw_values[@]}"; do
    value="$(trim_whitespace "$raw_value")"
    [[ -n "$value" ]] || {
      echo "Motion/contact lists cannot contain empty paths" >&2
      exit 2
    }
    output_ref+=("$value")
  done
}

python_string_list() {
  local result="["
  local value
  for value in "$@"; do
    if [[ "$value" == *"'"* || "$value" == *'\'* ]]; then
      echo "Paths containing quotes or backslashes are not supported: $value" >&2
      exit 2
    fi
    result+="'$value',"
  done
  result="${result%,}]"
  printf '%s' "$result"
}

motion_files=()
split_csv "$MOTION_FILES" motion_files
if (( ${#motion_files[@]} < 2 )); then
  echo "Multi-sequence collection requires at least two MOTION_FILES" >&2
  exit 2
fi

contact_files=()
if [[ -n "$CONTACT_FILES" ]]; then
  split_csv "$CONTACT_FILES" contact_files
else
  for motion_file in "${motion_files[@]}"; do
    contact_file="${motion_file/\/converted_res\//\/contact_res\/}"
    if [[ "$contact_file" == "$motion_file" ]]; then
      echo "Cannot infer contact file; motion is not under converted_res: $motion_file" >&2
      exit 2
    fi
    contact_files+=("$contact_file")
  done
fi
if (( ${#motion_files[@]} != ${#contact_files[@]} )); then
  echo "CONTACT_FILES and MOTION_FILES must have the same number of entries" >&2
  exit 2
fi
for path in "$CHECKPOINT" "${motion_files[@]}" "${contact_files[@]}"; do
  [[ -f "$path" ]] || { echo "Missing required file: $path" >&2; exit 1; }
done

motion_files_literal="$(python_string_list "${motion_files[@]}")"
contact_files_literal="$(python_string_list "${contact_files[@]}")"

export CHECKPOINT
export MOTION_FILE="${motion_files[0]}"
export CONTACT_FILE="${contact_files[0]}"
export OBJECT_URDF_FILE="${OBJECT_URDF_FILE:-assets/objects/largebox/largebox.urdf}"
export CONTACT_ENABLED="${CONTACT_ENABLED:-True}"
export RANDOMIZATION_MODE="${RANDOMIZATION_MODE:-both}"
export RANDOMIZE_TRAJECTORY="${RANDOMIZE_TRAJECTORY:-True}"
export VALIDATE_TRAJECTORY="${VALIDATE_TRAJECTORY:-True}"
export USE_VIS_TRAJ="${USE_VIS_TRAJ:-False}"
export START_AT_TIMESTEP_ZERO_PROB="${START_AT_TIMESTEP_ZERO_PROB:-1.0}"
export MIN_LEN_RATIO="${MIN_LEN_RATIO:-0.3}"

export DATASET_NAME="${DATASET_NAME:-sub7_8_largebox_10trajs_multi_w_hands_contact_traj_dr_dynamics_d435}"
export OUTPUT_DIR="${OUTPUT_DIR:-data/collect/raw/$DATASET_NAME}"
export TOTAL_STEPS="${TOTAL_STEPS:-80000}"
export NUM_ENVS="${NUM_ENVS:-50}"
export HEADLESS="${HEADLESS:-True}"
export COLLECT_OBSERVATION_POINTCLOUD="${COLLECT_OBSERVATION_POINTCLOUD:-True}"
export COLLECT_CAMERA_TIMESERIES="${COLLECT_CAMERA_TIMESERIES:-False}"
export USE_DEPTH="${USE_DEPTH:-False}"
export COLLECT_DEBUG_CHANNELS="${COLLECT_DEBUG_CHANNELS:-False}"
export ANONYMIZE_SOURCE_ROUTING=True
export NUM_OBSERVATION_POINTS="${NUM_OBSERVATION_POINTS:-2048}"
export INCLUDE_HANDS="${INCLUDE_HANDS:-True}"
export INCLUDE_FOOTS="${INCLUDE_FOOTS:-False}"
export INCLUDE_TERRAIN="${INCLUDE_TERRAIN:-False}"
export USE_D435_CAMERA="${USE_D435_CAMERA:-True}"
export CAMERA_EXTRINSICS_RANDOMIZATION="${CAMERA_EXTRINSICS_RANDOMIZATION:-False}"
export VIDEO_ENABLED="${VIDEO_ENABLED:-True}"

if ! [[ "$NUM_ENVS" =~ ^[1-9][0-9]*$ ]] || (( NUM_ENVS < ${#motion_files[@]} )); then
  echo "NUM_ENVS must be an integer >= number of motions (${#motion_files[@]})" >&2
  exit 2
fi

echo "Collecting multi-sequence PC rollouts"
echo "Checkpoint: $CHECKPOINT"
echo "Template sequences: ${#motion_files[@]}"
echo "Independent augmented references: $NUM_ENVS"
echo "Saved identity: traj_id only"
echo "D435 camera profile: $USE_D435_CAMERA"
echo "Depth observation data: $USE_DEPTH"
echo "Camera extrinsics randomization: $CAMERA_EXTRINSICS_RANDOMIZATION"
echo "Output: $OUTPUT_DIR"

exec bash "$SCRIPT_DIR/run_collect_with_pc.sh" \
  --env-class ohm.rl.envs.wbt.wbt_pointcloud_manager_multi.WholeBodyTrackingPointCloudManagerMulti \
  --command.setup-terms.motion-command.params.motion-config.motion-files "$motion_files_literal" \
  --command.setup-terms.motion-command.params.motion-config.contact-files "$contact_files_literal" \
  "$@"
