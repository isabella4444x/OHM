#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" >/dev/null && pwd)"
PROJECT_ROOT="$(cd -- "$SCRIPT_DIR/../.." >/dev/null && pwd)"
cd "$PROJECT_ROOT"

# Comma-separated, ordered lists. Each motion receives a fixed, near-equal
# share of environments in WholeBodyTrackingManagerMulti.
DEFAULT_MOTION_FILES="data/retargeting/converted_res/object_interaction/sub3_largebox_003_mj_w_obj.npz"
DEFAULT_MOTION_FILES+=",data/retargeting/converted_res/object_interaction/sub3_largebox_004_mj_w_obj.npz"
DEFAULT_MOTION_FILES+=",data/retargeting/converted_res/object_interaction/sub3_largebox_005_mj_w_obj.npz"
DEFAULT_MOTION_FILES+=",data/retargeting/converted_res/object_interaction/sub7_largebox_042_mj_w_obj.npz"
DEFAULT_MOTION_FILES+=",data/retargeting/converted_res/object_interaction/sub7_largebox_043_mj_w_obj.npz"
DEFAULT_MOTION_FILES+=",data/retargeting/converted_res/object_interaction/sub7_largebox_045_mj_w_obj.npz"
DEFAULT_MOTION_FILES+=",data/retargeting/converted_res/object_interaction/sub7_largebox_046_mj_w_obj.npz"
DEFAULT_MOTION_FILES+=",data/retargeting/converted_res/object_interaction/sub7_largebox_047_mj_w_obj.npz"
DEFAULT_MOTION_FILES+=",data/retargeting/converted_res/object_interaction/sub8_largebox_042_mj_w_obj.npz"
DEFAULT_MOTION_FILES+=",data/retargeting/converted_res/object_interaction/sub8_largebox_043_mj_w_obj.npz"
DEFAULT_MOTION_FILES+=",data/retargeting/converted_res/object_interaction/sub8_largebox_045_mj_w_obj.npz"
DEFAULT_MOTION_FILES+=",data/retargeting/converted_res/object_interaction/sub8_largebox_046_mj_w_obj.npz"
DEFAULT_MOTION_FILES+=",data/retargeting/converted_res/object_interaction/sub8_largebox_047_mj_w_obj.npz"
DEFAULT_MOTION_FILES+=",data/retargeting/converted_res/object_interaction/sub10_largebox_014_mj_w_obj.npz"
DEFAULT_MOTION_FILES+=",data/retargeting/converted_res/object_interaction/sub10_largebox_022_mj_w_obj.npz"
DEFAULT_MOTION_FILES+=",data/retargeting/converted_res/object_interaction/sub10_largebox_024_mj_w_obj.npz"
DEFAULT_MOTION_FILES+=",data/retargeting/converted_res/object_interaction/sub10_largebox_026_mj_w_obj.npz"
DEFAULT_MOTION_FILES+=",data/retargeting/converted_res/object_interaction/sub10_largebox_052_mj_w_obj.npz"
DEFAULT_MOTION_FILES+=",data/retargeting/converted_res/object_interaction/sub10_largebox_081_mj_w_obj.npz"
DEFAULT_MOTION_FILES+=",data/retargeting/converted_res/object_interaction/sub10_largebox_082_mj_w_obj.npz"
DEFAULT_MOTION_FILES+=",data/retargeting/converted_res/object_interaction/sub10_largebox_083_mj_w_obj.npz"
DEFAULT_MOTION_FILES+=",data/retargeting/converted_res/object_interaction/sub10_largebox_084_mj_w_obj.npz"
DEFAULT_MOTION_FILES+=",data/retargeting/converted_res/object_interaction/sub10_largebox_085_mj_w_obj.npz"
DEFAULT_MOTION_FILES+=",data/retargeting/converted_res/object_interaction/sub12_largebox_012_mj_w_obj.npz"
DEFAULT_MOTION_FILES+=",data/retargeting/converted_res/object_interaction/sub12_largebox_020_mj_w_obj.npz"
DEFAULT_MOTION_FILES+=",data/retargeting/converted_res/object_interaction/sub12_largebox_041_mj_w_obj.npz"
DEFAULT_MOTION_FILES+=",data/retargeting/converted_res/object_interaction/sub12_largebox_042_mj_w_obj.npz"
DEFAULT_MOTION_FILES+=",data/retargeting/converted_res/object_interaction/sub12_largebox_043_mj_w_obj.npz"
DEFAULT_MOTION_FILES+=",data/retargeting/converted_res/object_interaction/sub12_largebox_044_mj_w_obj.npz"
DEFAULT_MOTION_FILES+=",data/retargeting/converted_res/object_interaction/sub12_largebox_045_mj_w_obj.npz"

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
    [[ -n "$value" ]] || { echo "Motion/contact lists cannot contain empty paths" >&2; exit 2; }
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
  echo "Multi-sequence training requires at least two MOTION_FILES" >&2
  exit 2
fi
for path in "${motion_files[@]}"; do
  [[ -f "$path" ]] || { echo "Missing motion file: $path" >&2; exit 1; }
done

export CONTACT_ENABLED="${CONTACT_ENABLED:-True}"
contact_files=()
case "${CONTACT_ENABLED,,}" in
  true|1)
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
    if (( ${#contact_files[@]} != ${#motion_files[@]} )); then
      echo "CONTACT_FILES and MOTION_FILES must have the same number of entries" >&2
      exit 2
    fi
    for path in "${contact_files[@]}"; do
      [[ -f "$path" ]] || { echo "Missing contact file: $path" >&2; exit 1; }
    done
    ;;
  false|0)
    ;;
  *)
    echo "CONTACT_ENABLED must be True/False or 1/0" >&2
    exit 2
    ;;
esac

motion_files_literal="$(python_string_list "${motion_files[@]}")"
contact_files_literal="$(python_string_list "${contact_files[@]}")"

# Reuse the established variant setup while selecting the independent multi
# manager and explicit motion/contact lists. The first scalar paths only feed
# the variant script's legacy preflight checks; the lists take precedence.
export MOTION_FILE="${motion_files[0]}"
export CONTACT_FILE="${contact_files[0]:-}"
export OBJECT_URDF_FILE="${OBJECT_URDF_FILE:-assets/objects/largebox/largebox.urdf}"
export TRAINING_NUM_ENVS="${TRAINING_NUM_ENVS:-4096}"
export TRAINING_NAME="${TRAINING_NAME:-g1_29dof_wbt_largebox_multi_${#motion_files[@]}seq_traj_dr}"

export RANDOMIZATION_MODE="${RANDOMIZATION_MODE:-both}"
export RANDOMIZE_TRAJECTORY="${RANDOMIZE_TRAJECTORY:-True}"
export VIDEO_UPLOAD_TO_WANDB="${VIDEO_UPLOAD_TO_WANDB:-False}"
export TRAJECTORY_GLOBAL_ROTATION_RANGE="${TRAJECTORY_GLOBAL_ROTATION_RANGE:-0.05}"
export TRAJECTORY_GLOBAL_TRANSLATION_RANGE="${TRAJECTORY_GLOBAL_TRANSLATION_RANGE:-[0.02,0.02,0.0]}"
export TRAJECTORY_ROTATION_RANGE="${TRAJECTORY_ROTATION_RANGE:-0.1}"
export TRAJECTORY_TRANSLATION_RANGE="${TRAJECTORY_TRANSLATION_RANGE:-[0.04,0.04,0.0]}"
export TRAJECTORY_ROOT_ROTATION_RANGE="${TRAJECTORY_ROOT_ROTATION_RANGE:-0.015}"
export TRAJECTORY_ROOT_TRANSLATION_RANGE="${TRAJECTORY_ROOT_TRANSLATION_RANGE:-[0.005,0.005,0.0]}"
export TRAJECTORY_ANKLE_ROTATION_RANGE="${TRAJECTORY_ANKLE_ROTATION_RANGE:-0.015}"
export TRAJECTORY_ANKLE_TRANSLATION_RANGE="${TRAJECTORY_ANKLE_TRANSLATION_RANGE:-[0.005,0.005,0.0]}"
export VALIDATE_TRAJECTORY="${VALIDATE_TRAJECTORY:-True}"
export TRAJECTORY_VALIDATION_THRESHOLD="${TRAJECTORY_VALIDATION_THRESHOLD:-0.08}"
export TRAJECTORY_VALIDATION_PROJECTION_THRESHOLD="${TRAJECTORY_VALIDATION_PROJECTION_THRESHOLD:-0.05}"
export TRAJECTORY_MAX_VALIDATION_ATTEMPTS="${TRAJECTORY_MAX_VALIDATION_ATTEMPTS:-3}"
export TRAJECTORY_VALIDATION_IK_ITERATIONS="${TRAJECTORY_VALIDATION_IK_ITERATIONS:-8}"
export TRAJECTORY_VALIDATION_IK_DAMPING="${TRAJECTORY_VALIDATION_IK_DAMPING:-0.05}"
export TRAJECTORY_VALIDATION_ORIENTATION_THRESHOLD="${TRAJECTORY_VALIDATION_ORIENTATION_THRESHOLD:-0.2}"
export TRAJECTORY_VALIDATION_PROJECTION_ORIENTATION_THRESHOLD="${TRAJECTORY_VALIDATION_PROJECTION_ORIENTATION_THRESHOLD:-0.15}"
export TRAJECTORY_VALIDATION_ORIENTATION_WEIGHT="${TRAJECTORY_VALIDATION_ORIENTATION_WEIGHT:-0.25}"
export TRAJECTORY_VALIDATION_POSTURE_GAIN="${TRAJECTORY_VALIDATION_POSTURE_GAIN:-0.1}"
export TRAJECTORY_ORIGINAL_REFERENCE_FRACTION="${TRAJECTORY_ORIGINAL_REFERENCE_FRACTION:-0.05}"

echo "Multi-sequence motions (${#motion_files[@]}): ${motion_files[*]}"
echo "Fixed env split: $TRAINING_NUM_ENVS environments across ${#motion_files[@]} motions"
echo "Original-reference fraction: $TRAJECTORY_ORIGINAL_REFERENCE_FRACTION per motion"

exec bash "$SCRIPT_DIR/run_train_variant.sh" \
  --env-class ohm.rl.envs.wbt.wbt_manager_multi.WholeBodyTrackingManagerMulti \
  --command.setup-terms.motion-command.params.motion-config.motion-files "$motion_files_literal" \
  --command.setup-terms.motion-command.params.motion-config.contact-files "$contact_files_literal" \
  "$@"
