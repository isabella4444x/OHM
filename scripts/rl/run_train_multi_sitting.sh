#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" >/dev/null && pwd)"
PROJECT_ROOT="$(cd -- "$SCRIPT_DIR/../.." >/dev/null && pwd)"
cd "$PROJECT_ROOT"

# Comma-separated, ordered lists. Each motion receives a fixed, near-equal
# share of environments in WholeBodyTrackingSitting.
DEFAULT_MOTION_FILES="data/retargeting/converted_res/sitting/four_leg_stool/CMU_SitStepStoolStandUp_13_06_mj_fps50.npz"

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
if (( ${#motion_files[@]} < 1 )); then
  echo "Sitting training requires at least one MOTION_FILE" >&2
  exit 2
fi
for path in "${motion_files[@]}"; do
  [[ -f "$path" ]] || { echo "Missing motion file: $path" >&2; exit 1; }
done

export CONTACT_ENABLED="${CONTACT_ENABLED:-True}"
# Labels are also required by geometry fitting when contact rewards are disabled.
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
for path in "${contact_files[@]}"; do
  [[ -f "$path" ]] || { echo "Missing contact file: $path" >&2; exit 1; }
done

motion_files_literal="$(python_string_list "${motion_files[@]}")"
contact_files_literal="$(python_string_list "${contact_files[@]}")"

# Reuse the established variant setup with the sitting environment and explicit
# motion/contact lists. The first scalar paths only feed
# the variant script's legacy preflight checks; the lists take precedence.
export MOTION_FILE="${motion_files[0]}"
export CONTACT_FILE="${contact_files[0]:-}"
export OBJECT_URDF_FILE="${OBJECT_URDF_FILE:-assets/scenes/sitting/CMU_SitStepStoolStandUp_13_06_mj_fps50/four_leg_stool/four_leg_stool.urdf}"
export TRAINING_NUM_ENVS="${TRAINING_NUM_ENVS:-1024}"
export TRAINING_NAME="${TRAINING_NAME:-sitting_13_06_ground_motion}"
export TRAINING_HEADLESS="${TRAINING_HEADLESS:-True}"
export ISAAC_ENV_SPACING="${ISAAC_ENV_SPACING:-5.0}"
TRAINING_ITERATIONS="${TRAINING_ITERATIONS:-1000000}"
TRACKING_MODE="${TRACKING_MODE:-ground_motion}" # ground_motion | z_only
GROUND_Z_THRESHOLD="${GROUND_Z_THRESHOLD:-0.25}"
GROUND_XY_THRESHOLD="${GROUND_XY_THRESHOLD:-0.5}"
GROUND_GRAVITY_THRESHOLD="${GROUND_GRAVITY_THRESHOLD:-0.8}"
GROUND_BODY_THRESHOLD="${GROUND_BODY_THRESHOLD:-0.3}"
GROUND_FAILURE_STEPS="${GROUND_FAILURE_STEPS:-3}"
# Sitting intentionally supports the pelvis/hips on furniture, as ground skills
# intentionally use non-foot contacts. Keep contact-label supervision enabled.
UNDESIRED_CONTACT_WEIGHT="${UNDESIRED_CONTACT_WEIGHT:-0.0}"
RESUME_CKPT="${RESUME_CKPT:-}"
export OBJECT_SCALE_RANGE="${OBJECT_SCALE_RANGE:-(0.95,1.05)}"
export VIDEO_ENABLED="${VIDEO_ENABLED:-True}"
export VIDEO_INTERVAL="${VIDEO_INTERVAL:-200}"
export VIDEO_WIDTH="${VIDEO_WIDTH:-640}"
export VIDEO_HEIGHT="${VIDEO_HEIGHT:-480}"
export VIEWER_ENABLE_TRACKING="${VIEWER_ENABLE_TRACKING:-True}"
export VIEWER_CAMERA_POS="${VIEWER_CAMERA_POS:-2.5,-2.5,1.6}"
export VIEWER_CAMERA_TARGET="${VIEWER_CAMERA_TARGET:-0.0,0.0,0.8}"
VIDEO_RECORD_ENV_ID="${VIDEO_RECORD_ENV_ID:-0}"
VIDEO_CAMERA_OFFSET="${VIDEO_CAMERA_OFFSET:-[2.0,2.0,1.0]}"
VIDEO_CAMERA_TARGET_OFFSET="${VIDEO_CAMERA_TARGET_OFFSET:-[0.0,0.0,-0.2]}"

export RANDOMIZATION_MODE="${RANDOMIZATION_MODE:-both}"
export RANDOMIZE_TRAJECTORY="${RANDOMIZE_TRAJECTORY:-True}"
export VIDEO_UPLOAD_TO_WANDB="${VIDEO_UPLOAD_TO_WANDB:-False}"
export TRAJECTORY_GLOBAL_ROTATION_RANGE="${TRAJECTORY_GLOBAL_ROTATION_RANGE:-0.05}"
export TRAJECTORY_GLOBAL_TRANSLATION_RANGE="${TRAJECTORY_GLOBAL_TRANSLATION_RANGE:-[0.02,0.02,0.0]}"
# Sitting uses one shared robot/stool XY/yaw transform. Independent local
# root/ankle/wrist deformations would invalidate the fitted support contact.
export TRAJECTORY_ROTATION_RANGE=0.0
export TRAJECTORY_TRANSLATION_RANGE='[0.0,0.0,0.0]'
export TRAJECTORY_ROOT_ROTATION_RANGE=0.0
export TRAJECTORY_ROOT_TRANSLATION_RANGE='[0.0,0.0,0.0]'
export TRAJECTORY_ANKLE_ROTATION_RANGE=0.0
export TRAJECTORY_ANKLE_TRANSLATION_RANGE='[0.0,0.0,0.0]'
# Sitting performs mandatory CPU geometry/contact validation before scene creation.
# Generic online IK validation would duplicate references and is disabled by the env.
export VALIDATE_TRAJECTORY=False
export TRAJECTORY_ORIGINAL_REFERENCE_FRACTION="${TRAJECTORY_ORIGINAL_REFERENCE_FRACTION:-0.05}"

echo "Multi-sequence motions (${#motion_files[@]}): ${motion_files[*]}"
echo "Fixed env split: $TRAINING_NUM_ENVS environments across ${#motion_files[@]} motions"
echo "Original-reference fraction: $TRAJECTORY_ORIGINAL_REFERENCE_FRACTION per motion"

resume_args=()
tracking_args=()
case "$TRACKING_MODE" in
  ground_motion)
    tracking_args+=(--termination.terms.bad-tracking.func ohm.rl.managers.termination.terms.wbt:BadTrackingGroundMotion)
    for field in z_threshold xy_threshold gravity_threshold body_threshold failure_steps; do
      variable="GROUND_${field^^}"
      tracking_args+=("--termination.terms.bad-tracking.params.ground-${field//_/-}" "${!variable}")
    done ;;
  z_only)
    tracking_args+=(--termination.terms.bad-tracking.func ohm.rl.managers.termination.terms.wbt:BadTrackingZOnly) ;;
  *) echo "Invalid TRACKING_MODE: $TRACKING_MODE" >&2; exit 2 ;;
esac
echo "Tracking mode: $TRACKING_MODE"
if [[ -n "$RESUME_CKPT" ]]; then
  [[ -f "$RESUME_CKPT" ]] || { echo "Missing checkpoint: $RESUME_CKPT" >&2; exit 1; }
  resume_args+=(--training.checkpoint "$RESUME_CKPT" --algo.config.load-optimizer True)
fi

# The stool is a fixed terrain articulation with physical collisions. Its NPZ
# contains robot references and contact labels, not dynamic object trajectories.
# Use WBT observations/rewards rather than the dynamic-object tracking terms.
exec bash "$SCRIPT_DIR/run_train_variant.sh" \
  observation:g1-29dof-wbt \
  reward:g1-29dof-wbt \
  --reward.terms.undesired-contacts.weight "$UNDESIRED_CONTACT_WEIGHT" \
  --robot.object.is-terrain True \
  --simulator.config.terrain-scale-anchor-bottom True \
  --algo.config.num-learning-iterations "$TRAINING_ITERATIONS" \
  logger.video.camera:cartesian-camera-config \
  --logger.video.camera.offset "$VIDEO_CAMERA_OFFSET" \
  --logger.video.camera.target-offset "$VIDEO_CAMERA_TARGET_OFFSET" \
  --logger.video.record-env-id "$VIDEO_RECORD_ENV_ID" \
  --env-class ohm.rl.envs.wbt.wbt_manager_sitting.WholeBodyTrackingSitting \
  --command.setup-terms.motion-command.params.motion-config.motion-files "$motion_files_literal" \
  --command.setup-terms.motion-command.params.motion-config.contact-files "$contact_files_literal" \
  "${resume_args[@]}" \
  "${tracking_args[@]}" \
  "$@"
