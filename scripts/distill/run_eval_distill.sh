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

# CHECKPOINT="${CHECKPOINT:-logs/dp3/2026.08.04/15.19.48_train_ohm_dp3_ohm_processed/checkpoints/latest.ckpt}"
CHECKPOINT="${CHECKPOINT:-logs/dagger/2026.08.10/23.50.54_largebox_dp3_multi_dagger/checkpoints/latest.ckpt}"

NUM_ENVS="${NUM_ENVS:-4}"
NUM_EVAL_STEPS="${NUM_EVAL_STEPS:-500}"
EXECUTION_ACTION_STEPS="${EXECUTION_ACTION_STEPS:-}"
DEVICE="${DEVICE:-}"
HEADLESS="${HEADLESS:-True}"
SEED="${SEED:-42}"

EXP_PRESET="${EXP_PRESET:-exp:g1-29dof-wbt-w-object}"
LOGGER_PRESET="${LOGGER_PRESET:-logger:disabled}"
VIEWER_CAMERA_PRESET="${VIEWER_CAMERA_PRESET:-simulator.config.viewer.camera:fixed-camera-config}"
RANDOMIZATION_MODE="${RANDOMIZATION_MODE:-none}"
RANDOMIZE_TRAJECTORY="${RANDOMIZE_TRAJECTORY:-False}"
if [[ -z "${VALIDATE_TRAJECTORY+x}" ]]; then
  VALIDATE_TRAJECTORY="$RANDOMIZE_TRAJECTORY"
fi
USE_VIS_TRAJ="${USE_VIS_TRAJ:-False}"
# Keep reset-state noise separate from simulator startup randomization. The
# default eval preset disables startup DR, while the motion command retains its
# configured initial pose noise.
INITIAL_NOISE_SCALE="${INITIAL_NOISE_SCALE:-1.0}"
RANDOMIZE_ROBOT_INITIAL_POSE="${RANDOMIZE_ROBOT_INITIAL_POSE:-True}"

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
# MOTION_FILE="${MOTION_FILE:-data/retargeting/converted_res/object_interaction/sub3_woodchair_002_mj_w_obj.npz}"
# OBJECT_URDF_FILE="${OBJECT_URDF_FILE:-assets/objects/woodchair/woodchair.urdf}"
MOTION_FILE="${MOTION_FILE:-data/retargeting/converted_res/object_interaction/sub3_largebox_004_mj_w_obj.npz}"
OBJECT_URDF_FILE="${OBJECT_URDF_FILE:-assets/objects/largebox/largebox.urdf}"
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
OBJECT_POINTCLOUD_PATH="${OBJECT_POINTCLOUD_PATH:-assets/objects/largebox/largebox_pc.npz}"
ROBOT_POINTCLOUD_PATH="${ROBOT_POINTCLOUD_PATH:-assets/robots/g1/pointclouds/main_mesh_collision_halfspherehand_links_pc.npz}"
ROBOT_POINTCLOUD_MODE="${ROBOT_POINTCLOUD_MODE:-}"
USE_DELTA_ACTION="${USE_DELTA_ACTION:-False}"
case "${USE_DELTA_ACTION,,}" in
  true|1|yes|y) DEFAULT_DATASET_NAME=sub3_largebox_003_004_005_multi_w_hands_contact_traj_dr_delta ;;
  false|0|no|n) DEFAULT_DATASET_NAME=sub3_largebox_003_004_005_multi_w_hands_contact_traj_dr ;;
  *) echo "USE_DELTA_ACTION must be true/false or 1/0" >&2; exit 2 ;;
esac
DATASET_NAME="${DATASET_NAME:-$DEFAULT_DATASET_NAME}"
export OHM_DP3_DATA="${OHM_DP3_DATA:-$PROJECT_ROOT/data/collect/processed/$DATASET_NAME/data.tar}"
START_AT_TIMESTEP_ZERO_PROB="${START_AT_TIMESTEP_ZERO_PROB:-1.0}"
METRICS_JSON="${METRICS_JSON:-}"
DISTRIBUTION_DUMP_NPZ="${DISTRIBUTION_DUMP_NPZ:-}"
DISTRIBUTION_DUMP_MAX_SAMPLES="${DISTRIBUTION_DUMP_MAX_SAMPLES:-512}"
TEMPORAL_TRACE_JSON="${TEMPORAL_TRACE_JSON:-}"
TEMPORAL_TRACE_MAX_STEPS="${TEMPORAL_TRACE_MAX_STEPS:-64}"
NO_EMA="${NO_EMA:-False}"
WITH_BASE="${WITH_BASE:-}"
RELATIVE_POSE_TO_BASE="${RELATIVE_POSE_TO_BASE:-}"

OBJECT_SCALE_RANGE="${OBJECT_SCALE_RANGE:-(0.9,1.1)}"
OBJECT_MASS_SCALE_RANGE="${OBJECT_MASS_SCALE_RANGE:-[0.9,1.1]}"
OBJECT_FRICTION_SCALE_RANGE="${OBJECT_FRICTION_SCALE_RANGE:-[0.8,1.2]}"
ROBOT_POSITION_NOISE="${ROBOT_POSITION_NOISE:-[0.01,0.01,0.01]}"
ROBOT_POSITION_NOISE_LIMIT="${ROBOT_POSITION_NOISE_LIMIT:-[0.03,0.03,0.03]}"
ROBOT_ROTATION_NOISE="${ROBOT_ROTATION_NOISE:-0.03}"
ROBOT_ROTATION_NOISE_LIMIT="${ROBOT_ROTATION_NOISE_LIMIT:-0.1}"

normalize_bool_tyro() {
  case "${1,,}" in
    true|1|yes|y|on) echo True ;;
    false|0|no|n|off) echo False ;;
    *) echo "Expected a boolean value, got '$1'" >&2; return 2 ;;
  esac
}

RANDOMIZE_TRAJECTORY_TYRO="$(normalize_bool_tyro "$RANDOMIZE_TRAJECTORY")"
VALIDATE_TRAJECTORY_TYRO="$(normalize_bool_tyro "$VALIDATE_TRAJECTORY")"
USE_VIS_TRAJ_TYRO="$(normalize_bool_tyro "$USE_VIS_TRAJ")"
if [[ "$RANDOMIZE_TRAJECTORY_TYRO" == True && "$VALIDATE_TRAJECTORY_TYRO" != True ]]; then
  echo "RANDOMIZE_TRAJECTORY=True eval requires VALIDATE_TRAJECTORY=True." >&2
  exit 2
fi
if [[ "$RANDOMIZE_TRAJECTORY_TYRO" == True ]]; then
  TRAJECTORY_MODE=traj_on
  RANDOMIZE_TRAJECTORY_CLI=--randomize-trajectory
else
  TRAJECTORY_MODE=traj_off
  RANDOMIZE_TRAJECTORY_CLI=--no-randomize-trajectory
fi
if [[ "$VALIDATE_TRAJECTORY_TYRO" == True ]]; then
  VALIDATE_TRAJECTORY_CLI=--validate-trajectory
else
  VALIDATE_TRAJECTORY_CLI=--no-validate-trajectory
fi
if [[ -z "$OUTPUT_DIR" ]]; then
  CHECKPOINT_NAME="$(basename "${CHECKPOINT%.ckpt}")"
  OUTPUT_DIR="$(dirname "$(dirname "$CHECKPOINT")")/eval_rollout_${CHECKPOINT_NAME}_${TRAJECTORY_MODE}"
fi

if [[ -z "$CHECKPOINT" ]]; then
  echo "Set CHECKPOINT to an explicit DP3 .ckpt file." >&2
  exit 2
fi
[[ "$CHECKPOINT" == *.ckpt ]] || { echo "CHECKPOINT must be a .ckpt file: $CHECKPOINT" >&2; exit 2; }
for path in "$CHECKPOINT" "$OHM_DP3_DATA" "$MOTION_FILE" "$OBJECT_URDF_FILE" "$OBJECT_POINTCLOUD_PATH" "$ROBOT_POINTCLOUD_PATH"; do
  [[ -e "$path" ]] || { echo "Missing required file: $path" >&2; exit 1; }
done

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
    ;;
  object|both)
    RANDOMIZATION_MODE="${RANDOMIZATION_MODE,,}"
    RANDOMIZATION_PRESET="randomization:g1-29dof-wbt-simple-w-object"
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
    ;;
  *) echo "RANDOMIZATION_MODE must be none, object, robot_init, or both" >&2; exit 2 ;;
esac

RANDOMIZATION_ARGS+=(
  --command.setup-terms.motion-command.params.motion-config.noise-to-initial-pose.overall-noise-scale "$INITIAL_NOISE_SCALE"
  --command.setup-terms.motion-command.params.motion-config.noise-to-initial-pose.randomize-robot-initial-pose "$RANDOMIZE_ROBOT_INITIAL_POSE"
  --command.setup-terms.motion-command.params.motion-config.noise-to-initial-pose.robot-position-noise "$ROBOT_POSITION_NOISE"
  --command.setup-terms.motion-command.params.motion-config.noise-to-initial-pose.robot-position-noise-limit "$ROBOT_POSITION_NOISE_LIMIT"
  --command.setup-terms.motion-command.params.motion-config.noise-to-initial-pose.robot-rotation-noise "$ROBOT_ROTATION_NOISE"
  --command.setup-terms.motion-command.params.motion-config.noise-to-initial-pose.robot-rotation-noise-limit "$ROBOT_ROTATION_NOISE_LIMIT"
)

ACTION_PRESET_ARGS=()
case "${USE_DELTA_ACTION,,}" in
  true|1|yes|y)
    USE_DELTA_ACTION=True
    DELTA_ACTION_CLI=--use-delta-action
    ACTION_PRESET_ARGS+=(action:g1-29dof-joint-pos-delta)
    ;;
  false|0|no|n)
    USE_DELTA_ACTION=False
    DELTA_ACTION_CLI=--no-use-delta-action
    ;;
  *) echo "USE_DELTA_ACTION must be true/false or 1/0" >&2; exit 2 ;;
esac

ARGS=(
  --checkpoint "$CHECKPOINT"
  --randomization-mode "$RANDOMIZATION_MODE"
  "$RANDOMIZE_TRAJECTORY_CLI"
  "$VALIDATE_TRAJECTORY_CLI"
  --num-envs "$NUM_ENVS"
  --num-eval-steps "$NUM_EVAL_STEPS"
  --no_terminate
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
  "$DELTA_ACTION_CLI"
)
[[ -n "$DEVICE" ]] && ARGS+=(--device "$DEVICE")
[[ -n "$EXECUTION_ACTION_STEPS" ]] && ARGS+=(--execution-action-steps "$EXECUTION_ACTION_STEPS")
[[ -n "$OUTPUT_DIR" ]] && ARGS+=(--output-dir "$OUTPUT_DIR")
[[ -n "$OBJECT_POINTCLOUD_PATH" ]] && ARGS+=(--object-pointcloud-path "$OBJECT_POINTCLOUD_PATH")
[[ -n "$ROBOT_POINTCLOUD_PATH" ]] && ARGS+=(--robot-pointcloud-path "$ROBOT_POINTCLOUD_PATH")
[[ -n "$ROBOT_POINTCLOUD_MODE" ]] && ARGS+=(--robot-pointcloud-mode "$ROBOT_POINTCLOUD_MODE")
[[ -n "$METRICS_JSON" ]] && ARGS+=(--metrics-json "$METRICS_JSON")
if [[ -n "$WITH_BASE" ]]; then
  case "${WITH_BASE,,}" in
    true|1|yes|y|on) ARGS+=(--with-base) ;;
    false|0|no|n|off) ARGS+=(--no-with-base) ;;
    *) echo "WITH_BASE must be empty or a boolean" >&2; exit 2 ;;
  esac
fi
if [[ -n "$RELATIVE_POSE_TO_BASE" ]]; then
  case "${RELATIVE_POSE_TO_BASE,,}" in
    true|1|yes|y|on) ARGS+=(--relative-pose-to-base) ;;
    false|0|no|n|off) ARGS+=(--no-relative-pose-to-base) ;;
    *) echo "RELATIVE_POSE_TO_BASE must be empty or a boolean" >&2; exit 2 ;;
  esac
fi
if [[ -n "$DISTRIBUTION_DUMP_NPZ" ]]; then
  ARGS+=(
    --distribution-dump-npz "$DISTRIBUTION_DUMP_NPZ"
    --distribution-dump-max-samples "$DISTRIBUTION_DUMP_MAX_SAMPLES"
  )
fi
if [[ -n "$TEMPORAL_TRACE_JSON" ]]; then
  ARGS+=(
    --temporal-trace-json "$TEMPORAL_TRACE_JSON"
    --temporal-trace-max-steps "$TEMPORAL_TRACE_MAX_STEPS"
  )
fi
[[ "${VIDEO_ENABLED,,}" == "true" || "$VIDEO_ENABLED" == "1" ]] && ARGS+=(--video)
[[ "${NO_EMA,,}" == "true" || "$NO_EMA" == "1" ]] && ARGS+=(--no-ema)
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
  "${ACTION_PRESET_ARGS[@]}"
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
  --command.setup-terms.motion-command.params.motion-config.use-vis-traj "$USE_VIS_TRAJ_TYRO"
  --command.setup-terms.motion-command.params.motion-config.trajectory-global-rotation-range "$TRAJECTORY_GLOBAL_ROTATION_RANGE"
  --command.setup-terms.motion-command.params.motion-config.trajectory-global-translation-range "$TRAJECTORY_GLOBAL_TRANSLATION_RANGE"
  --command.setup-terms.motion-command.params.motion-config.trajectory-rotation-range "$TRAJECTORY_ROTATION_RANGE"
  --command.setup-terms.motion-command.params.motion-config.trajectory-translation-range "$TRAJECTORY_TRANSLATION_RANGE"
  --command.setup-terms.motion-command.params.motion-config.trajectory-root-rotation-range "$TRAJECTORY_ROOT_ROTATION_RANGE"
  --command.setup-terms.motion-command.params.motion-config.trajectory-root-translation-range "$TRAJECTORY_ROOT_TRANSLATION_RANGE"
  --command.setup-terms.motion-command.params.motion-config.trajectory-ankle-rotation-range "$TRAJECTORY_ANKLE_ROTATION_RANGE"
  --command.setup-terms.motion-command.params.motion-config.trajectory-ankle-translation-range "$TRAJECTORY_ANKLE_TRANSLATION_RANGE"
  --command.setup-terms.motion-command.params.motion-config.trajectory-validation-threshold "$TRAJECTORY_VALIDATION_THRESHOLD"
  --command.setup-terms.motion-command.params.motion-config.trajectory-validation-projection-threshold "$TRAJECTORY_VALIDATION_PROJECTION_THRESHOLD"
  --command.setup-terms.motion-command.params.motion-config.trajectory-max-validation-attempts "$TRAJECTORY_MAX_VALIDATION_ATTEMPTS"
  --command.setup-terms.motion-command.params.motion-config.trajectory-validation-ik-iterations "$TRAJECTORY_VALIDATION_IK_ITERATIONS"
  --command.setup-terms.motion-command.params.motion-config.trajectory-validation-ik-damping "$TRAJECTORY_VALIDATION_IK_DAMPING"
  --command.setup-terms.motion-command.params.motion-config.trajectory-validation-orientation-threshold "$TRAJECTORY_VALIDATION_ORIENTATION_THRESHOLD"
  --command.setup-terms.motion-command.params.motion-config.trajectory-validation-projection-orientation-threshold "$TRAJECTORY_VALIDATION_PROJECTION_ORIENTATION_THRESHOLD"
  --command.setup-terms.motion-command.params.motion-config.trajectory-validation-orientation-weight "$TRAJECTORY_VALIDATION_ORIENTATION_WEIGHT"
  --command.setup-terms.motion-command.params.motion-config.trajectory-validation-posture-gain "$TRAJECTORY_VALIDATION_POSTURE_GAIN"
  --command.setup-terms.motion-command.params.motion-config.trajectory-original-reference-fraction "$TRAJECTORY_ORIGINAL_REFERENCE_FRACTION"
  "${CONTACT_ARGS[@]}"
  "${RANDOMIZATION_ARGS[@]}"
)

echo "Evaluating OHM DP3 distill policy..."
echo "Dataset name: $DATASET_NAME"
echo "Student distill data: $OHM_DP3_DATA"
echo "DP3 checkpoint: $CHECKPOINT"
echo "Action mode: $([[ "$USE_DELTA_ACTION" == True ]] && echo joint_position_delta_action || echo absolute_action)"
echo "Base-pose contract override: with_base=${WITH_BASE:-from checkpoint}; relative_pose_to_base=${RELATIVE_POSE_TO_BASE:-from checkpoint}"
echo "Initial state: motion/reference start (start_at_timestep_zero_prob=$START_AT_TIMESTEP_ZERO_PROB)"
echo "Motion file: $MOTION_FILE"
echo "Object URDF: $OBJECT_URDF_FILE"
echo "Object point cloud: $OBJECT_POINTCLOUD_PATH"
echo "Robot link point clouds: $ROBOT_POINTCLOUD_PATH"
echo "Contact: $CONTACT_ENABLED${CONTACT_FILE:+ ($CONTACT_FILE)}"
echo "Basic randomization mode: $RANDOMIZATION_MODE"
echo "Trajectory randomization / validation: $RANDOMIZE_TRAJECTORY_TYRO / $VALIDATE_TRAJECTORY_TYRO"
echo "Condition reference: $([[ "$RANDOMIZE_TRAJECTORY_TYRO" == True ]] && echo per-env_validated_augmented_reference || echo original_reference_motion)"
echo "Trajectory ranges: global(rot=$TRAJECTORY_GLOBAL_ROTATION_RANGE, trans=$TRAJECTORY_GLOBAL_TRANSLATION_RANGE), interaction(rot=$TRAJECTORY_ROTATION_RANGE, trans=$TRAJECTORY_TRANSLATION_RANGE)"
echo "Trajectory residual ranges: root(rot=$TRAJECTORY_ROOT_ROTATION_RANGE, trans=$TRAJECTORY_ROOT_TRANSLATION_RANGE), ankles(rot=$TRAJECTORY_ANKLE_ROTATION_RANGE, trans=$TRAJECTORY_ANKLE_TRANSLATION_RANGE)"
echo "Termination: disabled (--no_terminate)"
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
echo "Execution action steps: ${EXECUTION_ACTION_STEPS:-from checkpoint}"
echo "Video: $VIDEO_ENABLED"
echo "Output directory: $OUTPUT_DIR"
echo "Distribution dump: ${DISTRIBUTION_DUMP_NPZ:-disabled}"
echo "Temporal trace: ${TEMPORAL_TRACE_JSON:-disabled}"

python scripts/distill/eval_distill.py \
  "${ARGS[@]}" \
  "${ENV_ARGS[@]}" \
  "$@"
