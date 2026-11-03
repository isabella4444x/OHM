#!/usr/bin/env bash
set -euo pipefail

# Evaluate one multi-sequence WBT expert on an explicit, ordered motion list.
# The list is split evenly across environments by WholeBodyTrackingManagerMulti.

SOURCE="${BASH_SOURCE[0]:-${(%):-%x}}"
while [ -h "$SOURCE" ]; do
  DIR="$(cd -P "$(dirname "$SOURCE")" >/dev/null && pwd)"
  SOURCE="$(readlink "$SOURCE")"
  [[ $SOURCE != /* ]] && SOURCE="$DIR/$SOURCE"
done
SCRIPT_DIR="$(cd -P "$(dirname "$SOURCE")" >/dev/null && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/../.." >/dev/null && pwd)"
cd "$PROJECT_ROOT"

CHECKPOINT_DIR="${CHECKPOINT_DIR:-logs/rl/WholeBodyTracking/20260731_142914-g1_29dof_wbt_largebox_multi_3seq_traj_dr-locomotion}"
if [[ -n "${CHECKPOINT:-}" ]]; then
  CHECKPOINT="$CHECKPOINT"
else
  CHECKPOINT="$(find "$CHECKPOINT_DIR" -maxdepth 1 -type f -name 'model_*.pt' -print | sort -V | tail -n 1)"
fi
[[ -n "$CHECKPOINT" && -f "$CHECKPOINT" ]] || {
  echo "No checkpoint found under: $CHECKPOINT_DIR" >&2
  exit 1
}

DEFAULT_MOTION_FILES="data/retargeting/converted_res/object_interaction/sub3_largebox_003_mj_w_obj.npz"
DEFAULT_MOTION_FILES+=",data/retargeting/converted_res/object_interaction/sub3_largebox_004_mj_w_obj.npz"
DEFAULT_MOTION_FILES+=",data/retargeting/converted_res/object_interaction/sub3_largebox_005_mj_w_obj.npz"
MOTION_FILES="${MOTION_FILES:-$DEFAULT_MOTION_FILES}"
CONTACT_FILES="${CONTACT_FILES:-}"
OBJECT_URDF_FILE="${OBJECT_URDF_FILE:-assets/objects/largebox/largebox.urdf}"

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
  echo "Multi-sequence evaluation requires at least two MOTION_FILES" >&2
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
if (( ${#contact_files[@]} != ${#motion_files[@]} )); then
  echo "CONTACT_FILES and MOTION_FILES must have the same number of entries" >&2
  exit 2
fi
for path in "${motion_files[@]}" "${contact_files[@]}" "$OBJECT_URDF_FILE"; do
  [[ -f "$path" ]] || { echo "Missing required file: $path" >&2; exit 1; }
done

motion_files_literal="$(python_string_list "${motion_files[@]}")"
contact_files_literal="$(python_string_list "${contact_files[@]}")"

RANDOMIZE_TRAJECTORY="${RANDOMIZE_TRAJECTORY:-True}"
if [[ -z "${VALIDATE_TRAJECTORY+x}" ]]; then
  VALIDATE_TRAJECTORY="$RANDOMIZE_TRAJECTORY"
fi
USE_VIS_TRAJ="${USE_VIS_TRAJ:-False}"

TRAJECTORY_GLOBAL_ROTATION_RANGE="${TRAJECTORY_GLOBAL_ROTATION_RANGE:-0.05}"
TRAJECTORY_GLOBAL_TRANSLATION_RANGE="${TRAJECTORY_GLOBAL_TRANSLATION_RANGE:-[0.02,0.02,0.0]}"
TRAJECTORY_ROTATION_RANGE="${TRAJECTORY_ROTATION_RANGE:-0.1}"
TRAJECTORY_TRANSLATION_RANGE="${TRAJECTORY_TRANSLATION_RANGE:-[0.04,0.04,0.0]}"
TRAJECTORY_ROOT_ROTATION_RANGE="${TRAJECTORY_ROOT_ROTATION_RANGE:-0.015}"
TRAJECTORY_ROOT_TRANSLATION_RANGE="${TRAJECTORY_ROOT_TRANSLATION_RANGE:-[0.005,0.005,0.0]}"
TRAJECTORY_ANKLE_ROTATION_RANGE="${TRAJECTORY_ANKLE_ROTATION_RANGE:-0.015}"
TRAJECTORY_ANKLE_TRANSLATION_RANGE="${TRAJECTORY_ANKLE_TRANSLATION_RANGE:-[0.005,0.005,0.0]}"
TRAJECTORY_VALIDATION_THRESHOLD="${TRAJECTORY_VALIDATION_THRESHOLD:-0.08}"
TRAJECTORY_VALIDATION_PROJECTION_THRESHOLD="${TRAJECTORY_VALIDATION_PROJECTION_THRESHOLD:-0.05}"
TRAJECTORY_MAX_VALIDATION_ATTEMPTS="${TRAJECTORY_MAX_VALIDATION_ATTEMPTS:-3}"
TRAJECTORY_VALIDATION_IK_ITERATIONS="${TRAJECTORY_VALIDATION_IK_ITERATIONS:-8}"
TRAJECTORY_VALIDATION_IK_DAMPING="${TRAJECTORY_VALIDATION_IK_DAMPING:-0.05}"
TRAJECTORY_VALIDATION_ORIENTATION_THRESHOLD="${TRAJECTORY_VALIDATION_ORIENTATION_THRESHOLD:-0.2}"
TRAJECTORY_VALIDATION_PROJECTION_ORIENTATION_THRESHOLD="${TRAJECTORY_VALIDATION_PROJECTION_ORIENTATION_THRESHOLD:-0.15}"
TRAJECTORY_VALIDATION_ORIENTATION_WEIGHT="${TRAJECTORY_VALIDATION_ORIENTATION_WEIGHT:-0.25}"
TRAJECTORY_VALIDATION_POSTURE_GAIN="${TRAJECTORY_VALIDATION_POSTURE_GAIN:-0.1}"
TRAJECTORY_ORIGINAL_REFERENCE_FRACTION="${TRAJECTORY_ORIGINAL_REFERENCE_FRACTION:-0.05}"

NUM_ENVS="${NUM_ENVS:-6}"
MAX_EVAL_STEPS="${MAX_EVAL_STEPS:-355}"
HEADLESS_VALUE="${HEADLESS:-True}"
LOGGER_PRESET="${LOGGER_PRESET:-disabled}"
ISAAC_ENV_SPACING="${ISAAC_ENV_SPACING:-2.5}"

VIEWER_ENABLE_TRACKING="${VIEWER_ENABLE_TRACKING:-True}"
VIEWER_CAMERA_POS="${VIEWER_CAMERA_POS:-3.0,-3.0,1.8}"
VIEWER_CAMERA_TARGET="${VIEWER_CAMERA_TARGET:-0.0,0.0,0.8}"
VIDEO_CAMERA_MODE="${VIDEO_CAMERA_MODE:-fixed}"
VIDEO_CAMERA_OFFSET="${VIDEO_CAMERA_OFFSET:-2.2,-2.2,1.2}"
VIDEO_CAMERA_TARGET_OFFSET="${VIDEO_CAMERA_TARGET_OFFSET:-0.0,0.0,0.3}"

VIDEO_ENABLED="${VIDEO_ENABLED:-True}"
VIDEO_CONTINUOUS="${VIDEO_CONTINUOUS:-True}"
VIDEO_LENGTH="${VIDEO_LENGTH:-355}"
VIDEO_INTERVAL="${VIDEO_INTERVAL:-1}"
VIDEO_WIDTH="${VIDEO_WIDTH:-1280}"
VIDEO_HEIGHT="${VIDEO_HEIGHT:-720}"
VIDEO_PLAYBACK_RATE="${VIDEO_PLAYBACK_RATE:-1.0}"
VIDEO_RECORD_ENV_ID="${VIDEO_RECORD_ENV_ID:-0}"
VIDEO_UPLOAD_TO_WANDB="${VIDEO_UPLOAD_TO_WANDB:-False}"

normalize_bool() {
  case "${1,,}" in
    true|1|on|yes) echo True ;;
    false|0|off|no) echo False ;;
    *) echo "Expected a boolean value, got: $1" >&2; return 2 ;;
  esac
}

RANDOMIZE_TRAJECTORY_TYRO="$(normalize_bool "$RANDOMIZE_TRAJECTORY")"
VALIDATE_TRAJECTORY_TYRO="$(normalize_bool "$VALIDATE_TRAJECTORY")"
USE_VIS_TRAJ_TYRO="$(normalize_bool "$USE_VIS_TRAJ")"
HEADLESS_TYRO="$(normalize_bool "$HEADLESS_VALUE")"
VIEWER_ENABLE_TRACKING_TYRO="$(normalize_bool "$VIEWER_ENABLE_TRACKING")"
VIDEO_ENABLED_TYRO="$(normalize_bool "$VIDEO_ENABLED")"
VIDEO_CONTINUOUS_TYRO="$(normalize_bool "$VIDEO_CONTINUOUS")"
VIDEO_UPLOAD_TO_WANDB_TYRO="$(normalize_bool "$VIDEO_UPLOAD_TO_WANDB")"
if [[ "$HEADLESS_TYRO" == True ]]; then export HEADLESS=1; else export HEADLESS=0; fi

if ! [[ "$NUM_ENVS" =~ ^[1-9][0-9]*$ ]] || (( NUM_ENVS < ${#motion_files[@]} )); then
  echo "NUM_ENVS must be an integer >= number of motions (${#motion_files[@]})" >&2
  exit 2
fi
if (( VIDEO_RECORD_ENV_ID < 0 || VIDEO_RECORD_ENV_ID >= NUM_ENVS )); then
  echo "VIDEO_RECORD_ENV_ID must be in [0, NUM_ENVS)" >&2
  exit 2
fi
if [[ "$(awk -F',' '{print NF}' <<< "$VIEWER_CAMERA_POS")" -ne 3 \
   || "$(awk -F',' '{print NF}' <<< "$VIEWER_CAMERA_TARGET")" -ne 3 ]]; then
  echo "VIEWER_CAMERA_POS and VIEWER_CAMERA_TARGET require three comma-separated values" >&2
  exit 2
fi

case "$(uname -s)" in
  Linux*) ;;
  *) echo "This script requires Linux/IsaacSim" >&2; exit 1 ;;
esac
if [[ -f "$HOME/.holosoma_deps/miniconda3/etc/profile.d/conda.sh" ]]; then
  # shellcheck disable=SC1091
  source "$HOME/.holosoma_deps/miniconda3/etc/profile.d/conda.sh"
  conda activate hssim
elif [[ -f "$PROJECT_ROOT/scripts/source_isaacsim_setup.sh" ]]; then
  # shellcheck disable=SC1091
  source "$PROJECT_ROOT/scripts/source_isaacsim_setup.sh"
fi

if [[ "$RANDOMIZE_TRAJECTORY_TYRO" == True ]]; then
  TRAJECTORY_MODE=on
else
  TRAJECTORY_MODE=off
fi
VIDEO_SAVE_DIR="${VIDEO_SAVE_DIR:-/root/OHM/logs/videos/eval_multi_trajs_${TRAJECTORY_MODE}}"
VIEWER_CAMERA_POS_ARG="[$VIEWER_CAMERA_POS]"
VIEWER_CAMERA_TARGET_ARG="[$VIEWER_CAMERA_TARGET]"
case "$VIDEO_CAMERA_MODE" in
  fixed)
    video_camera_args=(logger.video.camera:fixed-camera-config
      --logger.video.camera.position "$VIEWER_CAMERA_POS_ARG"
      --logger.video.camera.target "$VIEWER_CAMERA_TARGET_ARG") ;;
  cartesian)
    video_camera_args=(logger.video.camera:cartesian-camera-config
      --logger.video.camera.offset "[$VIDEO_CAMERA_OFFSET]"
      --logger.video.camera.target-offset "[$VIDEO_CAMERA_TARGET_OFFSET]") ;;
  *) echo "VIDEO_CAMERA_MODE must be fixed or cartesian" >&2; exit 2 ;;
esac

echo "Evaluating multi-sequence largebox expert"
echo "Checkpoint: $CHECKPOINT"
echo "Motions (${#motion_files[@]}): ${motion_files[*]}"
echo "Fixed env split: $NUM_ENVS environments across ${#motion_files[@]} motions"
echo "Trajectory randomization / validation: $RANDOMIZE_TRAJECTORY_TYRO / $VALIDATE_TRAJECTORY_TYRO"
echo "Trajectory visualization: $USE_VIS_TRAJ_TYRO (wrists=yellow, ankles=green)"
echo "Evaluation steps: $MAX_EVAL_STEPS"
echo "Video: enabled=$VIDEO_ENABLED_TYRO length=$VIDEO_LENGTH save_dir=$VIDEO_SAVE_DIR"

python -m ohm.rl.eval_agent \
  --checkpoint "$CHECKPOINT" \
  logger:"$LOGGER_PRESET" \
  simulator.config.viewer.camera:fixed-camera-config \
  "${video_camera_args[@]}" \
  --env-class ohm.rl.envs.wbt.wbt_manager_multi.WholeBodyTrackingManagerMulti \
  --robot.object.object_urdf_path "$OBJECT_URDF_FILE" \
  --training.headless "$HEADLESS_TYRO" \
  --training.num-envs "$NUM_ENVS" \
  --training.max-eval-steps "$MAX_EVAL_STEPS" \
  --training.export-onnx False \
  --command.setup-terms.motion-command.params.motion-config.motion-files "$motion_files_literal" \
  --command.setup-terms.motion-command.params.motion-config.contact-files "$contact_files_literal" \
  --command.setup-terms.motion-command.params.motion-config.randomize-trajectory "$RANDOMIZE_TRAJECTORY_TYRO" \
  --command.setup-terms.motion-command.params.motion-config.validate-trajectory "$VALIDATE_TRAJECTORY_TYRO" \
  --command.setup-terms.motion-command.params.motion-config.use-vis-traj "$USE_VIS_TRAJ_TYRO" \
  --command.setup-terms.motion-command.params.motion-config.trajectory-global-rotation-range "$TRAJECTORY_GLOBAL_ROTATION_RANGE" \
  --command.setup-terms.motion-command.params.motion-config.trajectory-global-translation-range "$TRAJECTORY_GLOBAL_TRANSLATION_RANGE" \
  --command.setup-terms.motion-command.params.motion-config.trajectory-rotation-range "$TRAJECTORY_ROTATION_RANGE" \
  --command.setup-terms.motion-command.params.motion-config.trajectory-translation-range "$TRAJECTORY_TRANSLATION_RANGE" \
  --command.setup-terms.motion-command.params.motion-config.trajectory-root-rotation-range "$TRAJECTORY_ROOT_ROTATION_RANGE" \
  --command.setup-terms.motion-command.params.motion-config.trajectory-root-translation-range "$TRAJECTORY_ROOT_TRANSLATION_RANGE" \
  --command.setup-terms.motion-command.params.motion-config.trajectory-ankle-rotation-range "$TRAJECTORY_ANKLE_ROTATION_RANGE" \
  --command.setup-terms.motion-command.params.motion-config.trajectory-ankle-translation-range "$TRAJECTORY_ANKLE_TRANSLATION_RANGE" \
  --command.setup-terms.motion-command.params.motion-config.trajectory-validation-threshold "$TRAJECTORY_VALIDATION_THRESHOLD" \
  --command.setup-terms.motion-command.params.motion-config.trajectory-validation-projection-threshold "$TRAJECTORY_VALIDATION_PROJECTION_THRESHOLD" \
  --command.setup-terms.motion-command.params.motion-config.trajectory-max-validation-attempts "$TRAJECTORY_MAX_VALIDATION_ATTEMPTS" \
  --command.setup-terms.motion-command.params.motion-config.trajectory-validation-ik-iterations "$TRAJECTORY_VALIDATION_IK_ITERATIONS" \
  --command.setup-terms.motion-command.params.motion-config.trajectory-validation-ik-damping "$TRAJECTORY_VALIDATION_IK_DAMPING" \
  --command.setup-terms.motion-command.params.motion-config.trajectory-validation-orientation-threshold "$TRAJECTORY_VALIDATION_ORIENTATION_THRESHOLD" \
  --command.setup-terms.motion-command.params.motion-config.trajectory-validation-projection-orientation-threshold "$TRAJECTORY_VALIDATION_PROJECTION_ORIENTATION_THRESHOLD" \
  --command.setup-terms.motion-command.params.motion-config.trajectory-validation-orientation-weight "$TRAJECTORY_VALIDATION_ORIENTATION_WEIGHT" \
  --command.setup-terms.motion-command.params.motion-config.trajectory-validation-posture-gain "$TRAJECTORY_VALIDATION_POSTURE_GAIN" \
  --command.setup-terms.motion-command.params.motion-config.trajectory-original-reference-fraction "$TRAJECTORY_ORIGINAL_REFERENCE_FRACTION" \
  --simulator.config.use-contact-match True \
  --simulator.config.scene.env-spacing "$ISAAC_ENV_SPACING" \
  --simulator.config.viewer.enable-tracking "$VIEWER_ENABLE_TRACKING_TYRO" \
  --simulator.config.viewer.camera.position "$VIEWER_CAMERA_POS_ARG" \
  --simulator.config.viewer.camera.target "$VIEWER_CAMERA_TARGET_ARG" \
  --logger.video.enabled "$VIDEO_ENABLED_TYRO" \
  --logger.video.continuous "$VIDEO_CONTINUOUS_TYRO" \
  --logger.video.video-length "$VIDEO_LENGTH" \
  --logger.video.interval "$VIDEO_INTERVAL" \
  --logger.video.width "$VIDEO_WIDTH" \
  --logger.video.height "$VIDEO_HEIGHT" \
  --logger.video.playback-rate "$VIDEO_PLAYBACK_RATE" \
  --logger.video.record-env-id "$VIDEO_RECORD_ENV_ID" \
  --logger.video.save-dir "$VIDEO_SAVE_DIR" \
  --logger.video.upload-to-wandb "$VIDEO_UPLOAD_TO_WANDB_TYRO" \
  "$@"
