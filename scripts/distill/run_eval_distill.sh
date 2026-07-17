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

CHECKPOINT="${CHECKPOINT:-}"
NUM_ENVS="${NUM_ENVS:-1}"
NUM_EVAL_STEPS="${NUM_EVAL_STEPS:-500}"
DEVICE="${DEVICE:-}"
HEADLESS="${HEADLESS:-True}"
SEED="${SEED:-42}"

EXP_PRESET="${EXP_PRESET:-exp:g1-29dof-wbt-w-object}"
LOGGER_PRESET="${LOGGER_PRESET:-logger:disabled}"
VIEWER_CAMERA_PRESET="${VIEWER_CAMERA_PRESET:-simulator.config.viewer.camera:fixed-camera-config}"
RANDOMIZATION_MODE="${RANDOMIZATION_MODE:-none}"
MOTION_FILE="${MOTION_FILE:-data/retargeting/converted_res/object_interaction/sub3_woodchair_002_mj_w_obj.npz}"
OBJECT_URDF_FILE="${OBJECT_URDF_FILE:-assets/objects/woodchair/woodchair.urdf}"
CONTACT_ENABLED="${CONTACT_ENABLED:-True}"
CONTACT_FILE="${CONTACT_FILE:-}"
ISAAC_ENV_SPACING="${ISAAC_ENV_SPACING:-2.5}"
VIEWER_ENABLE_TRACKING="${VIEWER_ENABLE_TRACKING:-True}"

INCLUDE_TERRAIN="${INCLUDE_TERRAIN:-False}"
INCLUDE_HANDS="${INCLUDE_HANDS:-True}"
INCLUDE_FOOTS="${INCLUDE_FOOTS:-False}"

VIDEO_ENABLED="${VIDEO_ENABLED:-True}"
VIDEO_LENGTH="${VIDEO_LENGTH:-1000}"
VIDEO_INTERVAL="${VIDEO_INTERVAL:-1}"
VIDEO_WIDTH="${VIDEO_WIDTH:-1280}"
VIDEO_HEIGHT="${VIDEO_HEIGHT:-720}"
VIDEO_CAMERA_MODE="${VIDEO_CAMERA_MODE:-fixed}"
VIDEO_CAMERA_OFFSET="${VIDEO_CAMERA_OFFSET:-2.5,-2.5,1.4}"
VIDEO_CAMERA_TARGET_OFFSET="${VIDEO_CAMERA_TARGET_OFFSET:-0.0,0.0,0.6}"
VIDEO_CAMERA_POS="${VIDEO_CAMERA_POS:-2.5,-2.5,1.6}"
VIDEO_CAMERA_TARGET="${VIDEO_CAMERA_TARGET:-0.0,0.0,0.8}"
VIDEO_TRACKING_BODY="${VIDEO_TRACKING_BODY:-pelvis}"
VIDEO_CAMERA_SMOOTHING="${VIDEO_CAMERA_SMOOTHING:-0.0}"

OUTPUT_DIR="${OUTPUT_DIR:-}"
OBJECT_POINTCLOUD_PATH="${OBJECT_POINTCLOUD_PATH:-assets/objects/woodchair/woodchair_pc.npz}"
ROBOT_POINTCLOUD_PATH="${ROBOT_POINTCLOUD_PATH:-assets/robots/g1/pointclouds/main_mesh_collision_halfspherehand_links_pc.npz}"
ROBOT_POINTCLOUD_MODE="${ROBOT_POINTCLOUD_MODE:-}"
DATASET_NAME="${DATASET_NAME:-V3_woodchair_002_w_hands_contact_dr}"
export OHM_DP3_DATA="${OHM_DP3_DATA:-$PROJECT_ROOT/data/collect/processed/$DATASET_NAME/data.tar}"
INIT_DATA="${INIT_DATA:-}"
INIT_TRAJ_IDX="${INIT_TRAJ_IDX:-0}"
INIT_FRAME_IDX="${INIT_FRAME_IDX:-0}"
ALIGN_INIT_FROM_PROCESSED="${ALIGN_INIT_FROM_PROCESSED:-False}"
REQUIRE_EXACT_INIT_STATE="${REQUIRE_EXACT_INIT_STATE:-True}"
START_AT_TIMESTEP_ZERO_PROB="${START_AT_TIMESTEP_ZERO_PROB:-1.0}"
METRICS_JSON="${METRICS_JSON:-}"
NO_EMA="${NO_EMA:-False}"

OBJECT_SCALE_RANGE="${OBJECT_SCALE_RANGE:-(0.9,1.1)}"
OBJECT_MASS_SCALE_RANGE="${OBJECT_MASS_SCALE_RANGE:-[0.9,1.1]}"
OBJECT_FRICTION_SCALE_RANGE="${OBJECT_FRICTION_SCALE_RANGE:-[0.8,1.2]}"
ROBOT_POSITION_NOISE="${ROBOT_POSITION_NOISE:-[0.01,0.01,0.01]}"
ROBOT_POSITION_NOISE_LIMIT="${ROBOT_POSITION_NOISE_LIMIT:-[0.03,0.03,0.03]}"
ROBOT_ROTATION_NOISE="${ROBOT_ROTATION_NOISE:-0.03}"
ROBOT_ROTATION_NOISE_LIMIT="${ROBOT_ROTATION_NOISE_LIMIT:-0.1}"

if [[ -z "$CHECKPOINT" ]]; then
  echo "Set CHECKPOINT to an explicit DP3 .ckpt file." >&2
  exit 2
fi
[[ "$CHECKPOINT" == *.ckpt ]] || { echo "CHECKPOINT must be a .ckpt file: $CHECKPOINT" >&2; exit 2; }
for path in "$CHECKPOINT" "$OHM_DP3_DATA" "$MOTION_FILE" "$OBJECT_URDF_FILE" "$OBJECT_POINTCLOUD_PATH" "$ROBOT_POINTCLOUD_PATH"; do
  [[ -e "$path" ]] || { echo "Missing required file: $path" >&2; exit 1; }
done
if [[ "${ALIGN_INIT_FROM_PROCESSED,,}" == "true" || "$ALIGN_INIT_FROM_PROCESSED" == "1" ]]; then
  if [[ -n "$INIT_DATA" ]]; then
    [[ -e "$INIT_DATA" ]] || { echo "Missing processed init data: $INIT_DATA" >&2; exit 1; }
  fi
fi

case "${CONTACT_ENABLED,,}" in
  true|1)
    if [[ -z "$CONTACT_FILE" ]]; then
      CONTACT_FILE="${MOTION_FILE/\/converted_res\//\/contact_res\/}"
      [[ "$CONTACT_FILE" != "$MOTION_FILE" ]] || {
        echo "Cannot infer CONTACT_FILE because MOTION_FILE is not under converted_res" >&2
        exit 2
      }
    fi
    [[ -e "$CONTACT_FILE" ]] || { echo "Missing contact file: $CONTACT_FILE" >&2; exit 1; }
    CONTACT_ARGS=(
      --simulator.config.use-contact-match True
      --command.setup-terms.motion-command.params.motion-config.contact-file "$CONTACT_FILE"
    )
    ;;
  false|0) CONTACT_ARGS=(--simulator.config.use-contact-match False) ;;
  *) echo "CONTACT_ENABLED must be true/false or 1/0" >&2; exit 2 ;;
esac

RANDOMIZATION_ARGS=()
case "${RANDOMIZATION_MODE,,}" in
  none)
    RANDOMIZATION_MODE=none
    RANDOMIZATION_PRESET="randomization:g1-29dof-wbt-minimal"
    RANDOMIZE_ROBOT_INITIAL_POSE=False
    ;;
  object|both)
    RANDOMIZATION_MODE="${RANDOMIZATION_MODE,,}"
    RANDOMIZATION_PRESET="randomization:g1-29dof-wbt-simple-w-object"
    [[ "$RANDOMIZATION_MODE" == both ]] && RANDOMIZE_ROBOT_INITIAL_POSE=True || RANDOMIZE_ROBOT_INITIAL_POSE=False
    RANDOMIZATION_ARGS+=(
      --randomization.setup-terms.scale-object-rigid-body-mass-startup.params.object-mass-scale-range "$OBJECT_MASS_SCALE_RANGE"
      --randomization.setup-terms.scale-object-rigid-body-friction-startup.params.object-friction-scale-range "$OBJECT_FRICTION_SCALE_RANGE"
      --simulator.config.randomize-object-scale True
      --simulator.config.object-scale-range.x "$OBJECT_SCALE_RANGE"
      --simulator.config.object-scale-range.y "$OBJECT_SCALE_RANGE"
      --simulator.config.object-scale-range.z "$OBJECT_SCALE_RANGE"
      --simulator.config.scene.replicate-physics False
    )
    ;;
  robot_init)
    RANDOMIZATION_MODE=robot_init
    RANDOMIZATION_PRESET="randomization:g1-29dof-wbt-minimal"
    RANDOMIZE_ROBOT_INITIAL_POSE=True
    ;;
  *) echo "RANDOMIZATION_MODE must be none, object, robot_init, or both" >&2; exit 2 ;;
esac

RANDOMIZATION_ARGS+=(
  --command.setup-terms.motion-command.params.motion-config.noise-to-initial-pose.overall-noise-scale 0.0
  --command.setup-terms.motion-command.params.motion-config.noise-to-initial-pose.randomize-robot-initial-pose "$RANDOMIZE_ROBOT_INITIAL_POSE"
  --command.setup-terms.motion-command.params.motion-config.noise-to-initial-pose.robot-position-noise "$ROBOT_POSITION_NOISE"
  --command.setup-terms.motion-command.params.motion-config.noise-to-initial-pose.robot-position-noise-limit "$ROBOT_POSITION_NOISE_LIMIT"
  --command.setup-terms.motion-command.params.motion-config.noise-to-initial-pose.robot-rotation-noise "$ROBOT_ROTATION_NOISE"
  --command.setup-terms.motion-command.params.motion-config.noise-to-initial-pose.robot-rotation-noise-limit "$ROBOT_ROTATION_NOISE_LIMIT"
)

ARGS=(
  --checkpoint "$CHECKPOINT"
  --randomization-mode "$RANDOMIZATION_MODE"
  --num-envs "$NUM_ENVS"
  --num-eval-steps "$NUM_EVAL_STEPS"
  --seed "$SEED"
  --video-length "$VIDEO_LENGTH"
  --video-interval "$VIDEO_INTERVAL"
  --video-width "$VIDEO_WIDTH"
  --video-height "$VIDEO_HEIGHT"
  --video-camera-mode "$VIDEO_CAMERA_MODE"
  --video-camera-offset "$VIDEO_CAMERA_OFFSET"
  --video-camera-target-offset "$VIDEO_CAMERA_TARGET_OFFSET"
  --video-camera-position "$VIDEO_CAMERA_POS"
  --video-camera-target "$VIDEO_CAMERA_TARGET"
  --video-tracking-body "$VIDEO_TRACKING_BODY"
  --video-camera-smoothing "$VIDEO_CAMERA_SMOOTHING"
)
[[ -n "$DEVICE" ]] && ARGS+=(--device "$DEVICE")
[[ -n "$OUTPUT_DIR" ]] && ARGS+=(--output-dir "$OUTPUT_DIR")
[[ -n "$OBJECT_POINTCLOUD_PATH" ]] && ARGS+=(--object-pointcloud-path "$OBJECT_POINTCLOUD_PATH")
[[ -n "$ROBOT_POINTCLOUD_PATH" ]] && ARGS+=(--robot-pointcloud-path "$ROBOT_POINTCLOUD_PATH")
[[ -n "$ROBOT_POINTCLOUD_MODE" ]] && ARGS+=(--robot-pointcloud-mode "$ROBOT_POINTCLOUD_MODE")
[[ -n "$METRICS_JSON" ]] && ARGS+=(--metrics-json "$METRICS_JSON")
if [[ "${ALIGN_INIT_FROM_PROCESSED,,}" == "true" || "$ALIGN_INIT_FROM_PROCESSED" == "1" ]]; then
  [[ -n "$INIT_DATA" ]] && ARGS+=(--init-data "$INIT_DATA")
  ARGS+=(--init-traj-idx "$INIT_TRAJ_IDX" --init-frame-idx "$INIT_FRAME_IDX")
fi
[[ "${VIDEO_ENABLED,,}" == "true" || "$VIDEO_ENABLED" == "1" ]] && ARGS+=(--video)
[[ "${NO_EMA,,}" == "true" || "$NO_EMA" == "1" ]] && ARGS+=(--no-ema)
case "${ALIGN_INIT_FROM_PROCESSED,,}" in
  true|1) ARGS+=(--align-init-from-processed) ;;
  false|0) ARGS+=(--no-align-init-from-processed) ;;
  *) echo "ALIGN_INIT_FROM_PROCESSED must be true/false or 1/0" >&2; exit 2 ;;
esac
case "${REQUIRE_EXACT_INIT_STATE,,}" in
  true|1) ARGS+=(--require-exact-init-state) ;;
  false|0) ARGS+=(--no-require-exact-init-state) ;;
  *) echo "REQUIRE_EXACT_INIT_STATE must be true/false or 1/0" >&2; exit 2 ;;
esac
case "${HEADLESS,,}" in
  true|1)
    HEADLESS_TYRO=True
    export HEADLESS=1
    ARGS+=(--headless)
    ;;
  false|0)
    HEADLESS_TYRO=False
    export HEADLESS=0
    ARGS+=(--no-headless)
    ;;
  *) echo "HEADLESS must be true/false or 1/0" >&2; exit 2 ;;
esac

ENV_ARGS=(
  "$EXP_PRESET"
  "$LOGGER_PRESET"
  "$VIEWER_CAMERA_PRESET"
  "$RANDOMIZATION_PRESET"
  --robot.object.object_urdf_path "$OBJECT_URDF_FILE"
  --command.setup-terms.motion-command.params.motion-config.motion-file "$MOTION_FILE"
  --training.num-envs "$NUM_ENVS"
  --training.headless "$HEADLESS_TYRO"
  --training.seed "$SEED"
  --training.export-onnx False
  --simulator.config.scene.env-spacing "$ISAAC_ENV_SPACING"
  --simulator.config.viewer.enable-tracking "$VIEWER_ENABLE_TRACKING"
  --simulator.config.scene.ego-pointcloud.include-terrain "$INCLUDE_TERRAIN"
  --simulator.config.scene.ego-pointcloud.include-hands "$INCLUDE_HANDS"
  --simulator.config.scene.ego-pointcloud.include-foots "$INCLUDE_FOOTS"
  --command.setup-terms.motion-command.params.motion-config.start-at-timestep-zero-prob "$START_AT_TIMESTEP_ZERO_PROB"
  "${CONTACT_ARGS[@]}"
  "${RANDOMIZATION_ARGS[@]}"
)

echo "Evaluating OHM DP3 distill policy..."
echo "Dataset name: $DATASET_NAME"
echo "Student distill data: $OHM_DP3_DATA"
echo "DP3 checkpoint: $CHECKPOINT"
echo "Initial state: motion/reference start (start_at_timestep_zero_prob=$START_AT_TIMESTEP_ZERO_PROB)"
echo "Processed-state replay override: enabled=$ALIGN_INIT_FROM_PROCESSED required=$REQUIRE_EXACT_INIT_STATE data=${INIT_DATA:-<infer-from-checkpoint>} trajectory=$INIT_TRAJ_IDX frame=$INIT_FRAME_IDX"
echo "Motion file: $MOTION_FILE"
echo "Object URDF: $OBJECT_URDF_FILE"
echo "Object point cloud: $OBJECT_POINTCLOUD_PATH"
echo "Robot link point clouds: $ROBOT_POINTCLOUD_PATH"
echo "Contact: $CONTACT_ENABLED${CONTACT_FILE:+ ($CONTACT_FILE)}"
echo "Randomization mode: $RANDOMIZATION_MODE"
if [[ "$RANDOMIZATION_MODE" == object || "$RANDOMIZATION_MODE" == both ]]; then
  echo "Object scale range (independent XYZ factors): $OBJECT_SCALE_RANGE"
  echo "Object mass scale range: $OBJECT_MASS_SCALE_RANGE"
  echo "Object friction scale range: $OBJECT_FRICTION_SCALE_RANGE"
fi
if [[ "$RANDOMIZATION_MODE" == robot_init || "$RANDOMIZATION_MODE" == both ]]; then
  echo "Robot root position Gaussian std/limit: $ROBOT_POSITION_NOISE / $ROBOT_POSITION_NOISE_LIMIT"
  echo "Robot yaw Gaussian std/limit: $ROBOT_ROTATION_NOISE / $ROBOT_ROTATION_NOISE_LIMIT"
fi
echo "Eval steps/envs: $NUM_EVAL_STEPS/$NUM_ENVS"
echo "Video: $VIDEO_ENABLED"

python scripts/distill/eval_distill.py \
  "${ARGS[@]}" \
  "${ENV_ARGS[@]}" \
  "$@"
