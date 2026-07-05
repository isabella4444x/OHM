#!/usr/bin/env bash
set -euo pipefail

# Headless evaluation with video recording. Video save_dir is intentionally not
# specified; OHM stores videos in the eval experiment renderings_training/ dir.

SOURCE="${BASH_SOURCE[0]:-${(%):-%x}}"
while [ -h "$SOURCE" ]; do
  DIR="$(cd -P "$(dirname "$SOURCE")" >/dev/null && pwd)"
  SOURCE="$(readlink "$SOURCE")"
  [[ $SOURCE != /* ]] && SOURCE="$DIR/$SOURCE"
done
SCRIPT_DIR="$(cd -P "$(dirname "$SOURCE")" >/dev/null && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/../.." >/dev/null && pwd)"

CHECKPOINT="${CHECKPOINT:-logs/rl/WholeBodyTracking/20260703_101928-g1_29dof_wbt_trashcan_interaction_contact_dr_both-locomotion/model_12000.pt}"
MOTION_FILE="${MOTION_FILE:-data/retargeting/converted_res/object_interaction/sub2_trashcan_010_mj_w_obj.npz}"
OBJECT_URDF_FILE="${OBJECT_URDF_FILE:-assets/objects/trashcan/trashcan.urdf}"

NUM_ENVS="${NUM_ENVS:-4}"
MAX_EVAL_STEPS="${MAX_EVAL_STEPS:-2000}"
HEADLESS="${HEADLESS:-True}"
LOGGER_PRESET="${LOGGER_PRESET:-disabled}"
ISAAC_ENV_SPACING="${ISAAC_ENV_SPACING:-2.5}"
VIEWER_ENABLE_TRACKING="${VIEWER_ENABLE_TRACKING:-True}"
VIEWER_CAMERA_TYPE="${VIEWER_CAMERA_TYPE:-fixed}"
VIEWER_CAMERA_POS="${VIEWER_CAMERA_POS:-2.5,-2.5,1.6}"
VIEWER_CAMERA_TARGET="${VIEWER_CAMERA_TARGET:-0.0,0.0,0.8}"
VIDEO_ENABLED="${VIDEO_ENABLED:-True}"
VIDEO_INTERVAL="${VIDEO_INTERVAL:-1}"
VIDEO_WIDTH="${VIDEO_WIDTH:-1280}"
VIDEO_HEIGHT="${VIDEO_HEIGHT:-720}"
VIDEO_UPLOAD_TO_WANDB="${VIDEO_UPLOAD_TO_WANDB:-False}"

if [[ "$VIEWER_CAMERA_TYPE" != "fixed" ]]; then
  echo "Error: VIEWER_CAMERA_TYPE=$VIEWER_CAMERA_TYPE is not supported by this demo script. Use 'fixed'." >&2
  exit 1
fi

if [[ "$(awk -F',' '{print NF}' <<< "$VIEWER_CAMERA_POS")" -ne 3 || "$(awk -F',' '{print NF}' <<< "$VIEWER_CAMERA_TARGET")" -ne 3 ]]; then
  echo "Error: VIEWER_CAMERA_POS and VIEWER_CAMERA_TARGET must each contain 3 comma-separated numbers." >&2
  exit 1
fi

case "${HEADLESS,,}" in
  true|1) HEADLESS_TYRO=True; export HEADLESS=1 ;;
  false|0) HEADLESS_TYRO=False; export HEADLESS=0 ;;
  *) echo "HEADLESS must be true/false or 1/0" >&2; exit 2 ;;
esac

VIEWER_CAMERA_POS_ARG="[$VIEWER_CAMERA_POS]"
VIEWER_CAMERA_TARGET_ARG="[$VIEWER_CAMERA_TARGET]"

case "$(uname -s)" in
  Linux*) echo "Detected Linux OS - proceeding..." ;;
  Darwin*) echo "Error: Mac OS is not supported. This script requires Ubuntu/Linux for IsaacSim." >&2; exit 1 ;;
  CYGWIN*|MINGW*) echo "Error: Windows is not supported. This script requires Ubuntu/Linux for IsaacSim." >&2; exit 1 ;;
  *) echo "Error: Unsupported operating system: $(uname -s). This script requires Ubuntu/Linux for IsaacSim." >&2; exit 1 ;;
esac

cd "$PROJECT_ROOT"

if [[ -f "$HOME/.holosoma_deps/miniconda3/etc/profile.d/conda.sh" ]]; then
  # shellcheck disable=SC1091
  source "$HOME/.holosoma_deps/miniconda3/etc/profile.d/conda.sh"
  conda activate hssim
elif [[ -f "$PROJECT_ROOT/scripts/source_isaacsim_setup.sh" ]]; then
  # shellcheck disable=SC1091
  source "$PROJECT_ROOT/scripts/source_isaacsim_setup.sh"
fi

echo "Running OHM eval with headless video..."
echo "Checkpoint: $CHECKPOINT"
echo "Motion file: $MOTION_FILE"
echo "Logger preset: $LOGGER_PRESET"
echo "Num envs: $NUM_ENVS"
echo "Headless: $HEADLESS_TYRO"
echo "Max eval steps: $MAX_EVAL_STEPS"
echo "Isaac env spacing: $ISAAC_ENV_SPACING"
echo "Viewer/video camera position: $VIEWER_CAMERA_POS"
echo "Viewer/video camera target: $VIEWER_CAMERA_TARGET"
echo "Video enabled: $VIDEO_ENABLED"
echo "Video interval: $VIDEO_INTERVAL"
echo "Video upload to wandb: $VIDEO_UPLOAD_TO_WANDB"
echo "Video save dir: default eval renderings_training/"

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
  --simulator.config.scene.env-spacing "$ISAAC_ENV_SPACING" \
  --simulator.config.viewer.enable-tracking "$VIEWER_ENABLE_TRACKING" \
  --simulator.config.viewer.camera.position "$VIEWER_CAMERA_POS_ARG" \
  --simulator.config.viewer.camera.target "$VIEWER_CAMERA_TARGET_ARG" \
  --logger.video.enabled "$VIDEO_ENABLED" \
  --logger.video.interval "$VIDEO_INTERVAL" \
  --logger.video.width "$VIDEO_WIDTH" \
  --logger.video.height "$VIDEO_HEIGHT" \
  --logger.video.upload-to-wandb "$VIDEO_UPLOAD_TO_WANDB" \
  --logger.video.camera.position "$VIEWER_CAMERA_POS_ARG" \
  --logger.video.camera.target "$VIEWER_CAMERA_TARGET_ARG" \
  "$@"
