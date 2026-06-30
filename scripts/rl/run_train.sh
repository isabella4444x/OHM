#!/usr/bin/env bash
set -euo pipefail

# 30981 OHM object-interaction WBT training demo.
# Video save_dir is intentionally not specified: OHM will save videos under the
# current experiment directory, e.g. logs/rl/.../renderings_training/.

SOURCE="${BASH_SOURCE[0]:-${(%):-%x}}"
while [ -h "$SOURCE" ]; do
  DIR="$(cd -P "$(dirname "$SOURCE")" >/dev/null && pwd)"
  SOURCE="$(readlink "$SOURCE")"
  [[ $SOURCE != /* ]] && SOURCE="$DIR/$SOURCE"
done
SCRIPT_DIR="$(cd -P "$(dirname "$SOURCE")" >/dev/null && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/../.." >/dev/null && pwd)"

TRAINING_NUM_ENVS="${TRAINING_NUM_ENVS:-4096}"
TRAINING_HEADLESS="${TRAINING_HEADLESS:-True}"
TRAINING_NAME="${TRAINING_NAME:-g1_29dof_wbt_woodchair_interaction}"
LOGGER_PRESET="${LOGGER_PRESET:-wandb}"
MOTION_FILE="${MOTION_FILE:-data/retargeting/converted_res/object_interaction/sub3_woodchair_002_mj_w_obj.npz}"
OBJECT_URDF_FILE="${OBJECT_URDF_FILE:-assets/objects/woodchair/woodchair.urdf}"


ISAAC_ENV_SPACING="${ISAAC_ENV_SPACING:-2.5}"
INIT_AT_RANDOM_EP_LEN="${INIT_AT_RANDOM_EP_LEN:-False}"
VIEWER_ENABLE_TRACKING="${VIEWER_ENABLE_TRACKING:-True}"
VIEWER_CAMERA_TYPE="${VIEWER_CAMERA_TYPE:-fixed}"
VIEWER_CAMERA_POS="${VIEWER_CAMERA_POS:-2.5,-2.5,1.6}"
VIEWER_CAMERA_TARGET="${VIEWER_CAMERA_TARGET:-0.0,0.0,0.8}"
VIDEO_ENABLED="${VIDEO_ENABLED:-True}"
VIDEO_INTERVAL="${VIDEO_INTERVAL:-200}"
VIDEO_WIDTH="${VIDEO_WIDTH:-1280}"
VIDEO_HEIGHT="${VIDEO_HEIGHT:-720}"
VIDEO_UPLOAD_TO_WANDB="${VIDEO_UPLOAD_TO_WANDB:-True}"

if [[ "$VIEWER_CAMERA_TYPE" != "fixed" ]]; then
  echo "Error: VIEWER_CAMERA_TYPE=$VIEWER_CAMERA_TYPE is not supported by this demo script. Use 'fixed'." >&2
  exit 1
fi

if [[ "$(awk -F',' '{print NF}' <<< "$VIEWER_CAMERA_POS")" -ne 3 || "$(awk -F',' '{print NF}' <<< "$VIEWER_CAMERA_TARGET")" -ne 3 ]]; then
  echo "Error: VIEWER_CAMERA_POS and VIEWER_CAMERA_TARGET must each contain 3 comma-separated numbers." >&2
  exit 1
fi

VIEWER_CAMERA_POS_ARG="[$VIEWER_CAMERA_POS]"
VIEWER_CAMERA_TARGET_ARG="[$VIEWER_CAMERA_TARGET]"

case "$(uname -s)" in
  Linux*)
    echo "Detected Linux OS - proceeding..."
    ;;
  Darwin*)
    echo "Error: Mac OS is not supported. This script requires Ubuntu/Linux for IsaacSim." >&2
    exit 1
    ;;
  CYGWIN*|MINGW*)
    echo "Error: Windows is not supported. This script requires Ubuntu/Linux for IsaacSim." >&2
    exit 1
    ;;
  *)
    echo "Error: Unsupported operating system: $(uname -s). This script requires Ubuntu/Linux for IsaacSim." >&2
    exit 1
    ;;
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

echo "Running OHM object-aware whole-body tracking training..."
echo "Logger preset: $LOGGER_PRESET"
echo "Training num_envs: $TRAINING_NUM_ENVS"
echo "Training headless: $TRAINING_HEADLESS"
echo "Isaac env spacing: $ISAAC_ENV_SPACING"
echo "Init at random ep len: $INIT_AT_RANDOM_EP_LEN"
echo "Viewer tracking: $VIEWER_ENABLE_TRACKING"
echo "Viewer camera type: $VIEWER_CAMERA_TYPE"
echo "Viewer camera position: $VIEWER_CAMERA_POS"
echo "Viewer camera target: $VIEWER_CAMERA_TARGET"
echo "Video enabled: $VIDEO_ENABLED"
echo "Video interval: $VIDEO_INTERVAL"
echo "Video upload to wandb: $VIDEO_UPLOAD_TO_WANDB"
echo "Video save dir: default experiment renderings_training/"

python -m ohm.rl.train_agent \
  exp:g1-29dof-wbt-w-object \
  logger:"$LOGGER_PRESET" \
  simulator.config.viewer.camera:fixed-camera-config \
  algo:ppo \
  --robot.object.object_urdf_path "$OBJECT_URDF_FILE" \
  --command.setup-terms.motion-command.params.motion-config.motion-file "$MOTION_FILE" \
  --training.num-envs "$TRAINING_NUM_ENVS" \
  --training.headless "$TRAINING_HEADLESS" \
  --training.name "$TRAINING_NAME" \
  --simulator.config.scene.env-spacing "$ISAAC_ENV_SPACING" \
  --simulator.config.viewer.enable-tracking "$VIEWER_ENABLE_TRACKING" \
  --simulator.config.viewer.camera.position "$VIEWER_CAMERA_POS_ARG" \
  --simulator.config.viewer.camera.target "$VIEWER_CAMERA_TARGET_ARG" \
  --algo.config.init-at-random-ep-len "$INIT_AT_RANDOM_EP_LEN" \
  --logger.video.enabled "$VIDEO_ENABLED" \
  --logger.video.interval "$VIDEO_INTERVAL" \
  --logger.video.width "$VIDEO_WIDTH" \
  --logger.video.height "$VIDEO_HEIGHT" \
  --logger.video.upload-to-wandb "$VIDEO_UPLOAD_TO_WANDB"

echo "Done!"
