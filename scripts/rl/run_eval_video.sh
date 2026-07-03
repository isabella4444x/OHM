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

CHECKPOINT="${CHECKPOINT:-logs/experts/sub3_woodchair_002_mj_w_obj/model_29999.pt}"
# Empty values preserve the exact environment embedded in the checkpoint.
MOTION_FILE="${MOTION_FILE:-}"
OBJECT_URDF_FILE="${OBJECT_URDF_FILE:-}"

NUM_ENVS="${NUM_ENVS:-4}"
MAX_EVAL_STEPS="${MAX_EVAL_STEPS:-}"
EVAL_PROGRESS_INTERVAL="${EVAL_PROGRESS_INTERVAL:-10}"
HEADLESS="${HEADLESS:-True}"
LOGGER_PRESET="${LOGGER_PRESET:-}"
ISAAC_ENV_SPACING="${ISAAC_ENV_SPACING:-}"
VIEWER_ENABLE_TRACKING="${VIEWER_ENABLE_TRACKING:-True}"
VIEWER_CAMERA_TYPE="${VIEWER_CAMERA_TYPE:-fixed}"
VIEWER_CAMERA_POS="${VIEWER_CAMERA_POS:-2.5,-2.5,1.6}"
VIEWER_CAMERA_TARGET="${VIEWER_CAMERA_TARGET:-0.0,0.0,0.8}"
VIDEO_ENABLED="${VIDEO_ENABLED:-True}"
VIDEO_LENGTH="${VIDEO_LENGTH:-1000}"
VIDEO_WIDTH="${VIDEO_WIDTH:-1280}"
VIDEO_HEIGHT="${VIDEO_HEIGHT:-720}"
VIDEO_UPLOAD_TO_WANDB="${VIDEO_UPLOAD_TO_WANDB:-False}"
VIDEO_SAVE_DIR="${VIDEO_SAVE_DIR:-}"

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

case "${VIDEO_ENABLED,,}" in
  true|1)
    VIDEO_ENABLED_TYRO=True
    [[ -n "$MAX_EVAL_STEPS" ]] || MAX_EVAL_STEPS="$VIDEO_LENGTH"
    ;;
  false|0) VIDEO_ENABLED_TYRO=False ;;
  *) echo "VIDEO_ENABLED must be true/false or 1/0" >&2; exit 2 ;;
esac

VIEWER_CAMERA_POS_ARG="[$VIEWER_CAMERA_POS]"
VIEWER_CAMERA_TARGET_ARG="[$VIEWER_CAMERA_TARGET]"

if ! [[ "$VIDEO_LENGTH" =~ ^[1-9][0-9]*$ ]]; then
  echo "VIDEO_LENGTH must be a positive number of frames" >&2
  exit 2
fi

if ! [[ "$EVAL_PROGRESS_INTERVAL" =~ ^[1-9][0-9]*$ ]]; then
  echo "EVAL_PROGRESS_INTERVAL must be a positive number of steps" >&2
  exit 2
fi

if [[ -n "$MAX_EVAL_STEPS" ]] && ! [[ "$MAX_EVAL_STEPS" =~ ^[1-9][0-9]*$ ]]; then
  echo "MAX_EVAL_STEPS must be empty or a positive number of steps" >&2
  exit 2
fi

case "$(uname -s)" in
  Linux*) echo "Detected Linux OS - proceeding..." ;;
  Darwin*) echo "Error: Mac OS is not supported. This script requires Ubuntu/Linux for IsaacSim." >&2; exit 1 ;;
  CYGWIN*|MINGW*) echo "Error: Windows is not supported. This script requires Ubuntu/Linux for IsaacSim." >&2; exit 1 ;;
  *) echo "Error: Unsupported operating system: $(uname -s). This script requires Ubuntu/Linux for IsaacSim." >&2; exit 1 ;;
esac

cd "$PROJECT_ROOT"

CHECKPOINT_ABS="$(realpath "$CHECKPOINT")"
if [[ -z "$VIDEO_SAVE_DIR" ]]; then
  VIDEO_SAVE_DIR="$(dirname "$CHECKPOINT_ABS")/videos"
fi

ENV_OVERRIDE_ARGS=()
[[ -n "$MOTION_FILE" ]] && ENV_OVERRIDE_ARGS+=(--command.setup-terms.motion-command.params.motion-config.motion-file "$MOTION_FILE")
[[ -n "$OBJECT_URDF_FILE" ]] && ENV_OVERRIDE_ARGS+=(--robot.object.object_urdf_path "$OBJECT_URDF_FILE")
[[ -n "$ISAAC_ENV_SPACING" ]] && ENV_OVERRIDE_ARGS+=(--simulator.config.scene.env-spacing "$ISAAC_ENV_SPACING")
[[ -n "$LOGGER_PRESET" ]] && ENV_OVERRIDE_ARGS+=(logger:"$LOGGER_PRESET")
[[ -n "$MAX_EVAL_STEPS" ]] && ENV_OVERRIDE_ARGS+=(--training.max-eval-steps "$MAX_EVAL_STEPS")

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
echo "Motion file: ${MOTION_FILE:-from checkpoint config}"
echo "Object URDF: ${OBJECT_URDF_FILE:-from checkpoint config}"
echo "Logger preset: ${LOGGER_PRESET:-from checkpoint eval config}"
echo "Num envs: $NUM_ENVS"
echo "Headless: $HEADLESS_TYRO"
echo "Max eval steps: ${MAX_EVAL_STEPS:-auto from reference motion length}"
echo "Eval progress interval: $EVAL_PROGRESS_INTERVAL"
echo "Isaac env spacing: ${ISAAC_ENV_SPACING:-from checkpoint config}"
echo "Viewer/video camera position: $VIEWER_CAMERA_POS"
echo "Viewer/video camera target: $VIEWER_CAMERA_TARGET"
echo "Video enabled: $VIDEO_ENABLED"
echo "Video mode: one continuous recording across episode resets"
echo "Video length: at most $VIDEO_LENGTH frames"
echo "Video upload to wandb: $VIDEO_UPLOAD_TO_WANDB"
echo "Video save dir: $VIDEO_SAVE_DIR"

python -m ohm.rl.eval_agent \
  --checkpoint "$CHECKPOINT" \
  simulator.config.viewer.camera:fixed-camera-config \
  --training.headless "$HEADLESS_TYRO" \
  --training.num-envs "$NUM_ENVS" \
  --training.eval-progress-interval "$EVAL_PROGRESS_INTERVAL" \
  --training.export-onnx False \
  --simulator.config.viewer.enable-tracking "$VIEWER_ENABLE_TRACKING" \
  --simulator.config.viewer.camera.position "$VIEWER_CAMERA_POS_ARG" \
  --simulator.config.viewer.camera.target "$VIEWER_CAMERA_TARGET_ARG" \
  --logger.video.enabled "$VIDEO_ENABLED_TYRO" \
  --logger.video.continuous True \
  --logger.video.video-length "$VIDEO_LENGTH" \
  --logger.video.save-dir "$VIDEO_SAVE_DIR" \
  --logger.video.width "$VIDEO_WIDTH" \
  --logger.video.height "$VIDEO_HEIGHT" \
  --logger.video.upload-to-wandb "$VIDEO_UPLOAD_TO_WANDB" \
  "${ENV_OVERRIDE_ARGS[@]}" \
  "$@"
