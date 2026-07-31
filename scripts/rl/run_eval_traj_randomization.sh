#!/usr/bin/env bash
set -euo pipefail

# Evaluate the largebox trajectory-randomized RL expert with trajectory
# augmentation either enabled or disabled. Examples:
#   bash scripts/rl/run_eval_traj_randomization.sh
#   RANDOMIZE_TRAJECTORY=False bash scripts/rl/run_eval_traj_randomization.sh

SOURCE="${BASH_SOURCE[0]:-${(%):-%x}}"
while [ -h "$SOURCE" ]; do
  DIR="$(cd -P "$(dirname "$SOURCE")" >/dev/null && pwd)"
  SOURCE="$(readlink "$SOURCE")"
  [[ $SOURCE != /* ]] && SOURCE="$DIR/$SOURCE"
done
SCRIPT_DIR="$(cd -P "$(dirname "$SOURCE")" >/dev/null && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/../.." >/dev/null && pwd)"

CHECKPOINT_DIR="${CHECKPOINT_DIR:-logs/rl/WholeBodyTracking/20260728_142651-g1_29dof_wbt_largebox_interaction_contact_traj_dr_both-locomotion}"
CHECKPOINT="${CHECKPOINT:-$CHECKPOINT_DIR/model_12000.pt}"
MOTION_FILE="${MOTION_FILE:-data/retargeting/converted_res/object_interaction/sub3_largebox_003_mj_w_obj.npz}"
CONTACT_FILE="${CONTACT_FILE:-data/retargeting/contact_res/object_interaction/sub3_largebox_003_mj_w_obj.npz}"
OBJECT_URDF_FILE="${OBJECT_URDF_FILE:-assets/objects/largebox/largebox.urdf}"

RANDOMIZE_TRAJECTORY="${RANDOMIZE_TRAJECTORY:-True}"
if [[ -z "${VALIDATE_TRAJECTORY+x}" ]]; then
  VALIDATE_TRAJECTORY="$RANDOMIZE_TRAJECTORY"
fi
USE_VIS_TRAJ="${USE_VIS_TRAJ:-True}"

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
TRAJECTORY_ORIGINAL_REFERENCE_FRACTION="${TRAJECTORY_ORIGINAL_REFERENCE_FRACTION:-0.05}"

NUM_ENVS="${NUM_ENVS:-16}"
MAX_EVAL_STEPS="${MAX_EVAL_STEPS:-325}"
HEADLESS="${HEADLESS:-True}"
LOGGER_PRESET="${LOGGER_PRESET:-disabled}"
ISAAC_ENV_SPACING="${ISAAC_ENV_SPACING:-2.5}"

VIEWER_ENABLE_TRACKING="${VIEWER_ENABLE_TRACKING:-True}"
VIEWER_CAMERA_POS="${VIEWER_CAMERA_POS:-2.5,-2.5,1.6}"
VIEWER_CAMERA_TARGET="${VIEWER_CAMERA_TARGET:-0.0,0.0,0.8}"

VIDEO_ENABLED="${VIDEO_ENABLED:-True}"
VIDEO_CONTINUOUS="${VIDEO_CONTINUOUS:-True}"
VIDEO_LENGTH="${VIDEO_LENGTH:-325}"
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
HEADLESS_TYRO="$(normalize_bool "$HEADLESS")"
VIDEO_ENABLED_TYRO="$(normalize_bool "$VIDEO_ENABLED")"
VIDEO_CONTINUOUS_TYRO="$(normalize_bool "$VIDEO_CONTINUOUS")"
VIDEO_UPLOAD_TO_WANDB_TYRO="$(normalize_bool "$VIDEO_UPLOAD_TO_WANDB")"

if [[ "$RANDOMIZE_TRAJECTORY_TYRO" == True ]]; then
  TRAJECTORY_MODE="on"
else
  TRAJECTORY_MODE="off"
fi
VIDEO_SAVE_DIR="${VIDEO_SAVE_DIR:-/root/OHM/logs/videos/eval_traj_randomization_${TRAJECTORY_MODE}}"

if [[ "$(awk -F',' '{print NF}' <<< "$VIEWER_CAMERA_POS")" -ne 3 \
   || "$(awk -F',' '{print NF}' <<< "$VIEWER_CAMERA_TARGET")" -ne 3 ]]; then
  echo "VIEWER_CAMERA_POS and VIEWER_CAMERA_TARGET must contain three comma-separated numbers." >&2
  exit 2
fi
if (( VIDEO_RECORD_ENV_ID < 0 || VIDEO_RECORD_ENV_ID >= NUM_ENVS )); then
  echo "VIDEO_RECORD_ENV_ID must be in [0, NUM_ENVS)." >&2
  exit 2
fi

cd "$PROJECT_ROOT"
for path in "$CHECKPOINT" "$MOTION_FILE" "$CONTACT_FILE" "$OBJECT_URDF_FILE"; do
  [[ -f "$path" ]] || { echo "Missing required file: $path" >&2; exit 1; }
done

case "$(uname -s)" in
  Linux*) ;;
  *) echo "This script requires Linux/IsaacSim." >&2; exit 1 ;;
esac

if [[ -f "$HOME/.holosoma_deps/miniconda3/etc/profile.d/conda.sh" ]]; then
  # shellcheck disable=SC1091
  source "$HOME/.holosoma_deps/miniconda3/etc/profile.d/conda.sh"
  conda activate hssim
elif [[ -f "$PROJECT_ROOT/scripts/source_isaacsim_setup.sh" ]]; then
  # shellcheck disable=SC1091
  source "$PROJECT_ROOT/scripts/source_isaacsim_setup.sh"
fi

VIEWER_CAMERA_POS_ARG="[$VIEWER_CAMERA_POS]"
VIEWER_CAMERA_TARGET_ARG="[$VIEWER_CAMERA_TARGET]"

echo "Evaluating trajectory-randomized largebox expert"
echo "Checkpoint: $CHECKPOINT"
echo "Trajectory randomization: $RANDOMIZE_TRAJECTORY_TYRO"
echo "Trajectory validation: $VALIDATE_TRAJECTORY_TYRO"
echo "Trajectory visualization: $USE_VIS_TRAJ_TYRO (wrists=yellow, ankles=green)"
echo "Environments / steps: $NUM_ENVS / $MAX_EVAL_STEPS"
echo "Camera position / target: $VIEWER_CAMERA_POS / $VIEWER_CAMERA_TARGET"
echo "Video: enabled=$VIDEO_ENABLED_TYRO continuous=$VIDEO_CONTINUOUS_TYRO length=$VIDEO_LENGTH playback=$VIDEO_PLAYBACK_RATE"
echo "Video save directory: $VIDEO_SAVE_DIR"

python -m ohm.rl.eval_agent \
  --checkpoint "$CHECKPOINT" \
  logger:"$LOGGER_PRESET" \
  simulator.config.viewer.camera:fixed-camera-config \
  logger.video.camera:fixed-camera-config \
  --robot.object.object_urdf_path "$OBJECT_URDF_FILE" \
  --training.headless "$HEADLESS_TYRO" \
  --training.num-envs "$NUM_ENVS" \
  --training.max-eval-steps "$MAX_EVAL_STEPS" \
  --training.export-onnx False \
  --command.setup-terms.motion-command.params.motion-config.motion-file "$MOTION_FILE" \
  --command.setup-terms.motion-command.params.motion-config.contact-file "$CONTACT_FILE" \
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
  --command.setup-terms.motion-command.params.motion-config.trajectory-original-reference-fraction "$TRAJECTORY_ORIGINAL_REFERENCE_FRACTION" \
  --simulator.config.use-contact-match True \
  --simulator.config.scene.env-spacing "$ISAAC_ENV_SPACING" \
  --simulator.config.viewer.enable-tracking "$VIEWER_ENABLE_TRACKING" \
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
  --logger.video.camera.position "$VIEWER_CAMERA_POS_ARG" \
  --logger.video.camera.target "$VIEWER_CAMERA_TARGET_ARG" \
  "$@"
