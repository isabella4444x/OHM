#!/usr/bin/env bash
set -euo pipefail

# Evaluate a student DP3 checkpoint on several reference sequences.
# No RL/expert checkpoint is used. This supports BC and DAgGER students.
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" >/dev/null && pwd)"
PROJECT_ROOT="$(cd -- "$SCRIPT_DIR/../.." >/dev/null && pwd)"
cd "$PROJECT_ROOT"
if [[ -f "$HOME/.holosoma_deps/miniconda3/etc/profile.d/conda.sh" ]]; then
  source "$HOME/.holosoma_deps/miniconda3/etc/profile.d/conda.sh"
  conda activate hssim
elif [[ -f "$PROJECT_ROOT/scripts/source_isaacsim_setup.sh" ]]; then
  source "$PROJECT_ROOT/scripts/source_isaacsim_setup.sh"
fi

# CHECKPOINT="${CHECKPOINT:-logs/dagger/2026.08.20/00.49.52_largebox_dp3_multi_dagger/checkpoints/latest.ckpt}"
# CHECKPOINT="${CHECKPOINT:-logs/dagger/2026.08.20/19.33.42_largebox_dp3_multi_dagger/checkpoints/epoch=0045.ckpt}"
CHECKPOINT="${CHECKPOINT:-logs/dagger/2026.08.25/11.42.59_largebox_dp3_multi_dagger/checkpoints/best.ckpt}"

MOTION_FILES="${MOTION_FILES:-data/retargeting/converted_res/object_interaction/sub3_largebox_003_mj_w_obj.npz,data/retargeting/converted_res/object_interaction/sub3_largebox_004_mj_w_obj.npz,data/retargeting/converted_res/object_interaction/sub3_largebox_005_mj_w_obj.npz}"

# DEFAULT_MOTION_FILES="data/retargeting/converted_res/object_interaction/sub3_largebox_003_mj_w_obj.npz"
# DEFAULT_MOTION_FILES+=",data/retargeting/converted_res/object_interaction/sub3_largebox_004_mj_w_obj.npz"
# DEFAULT_MOTION_FILES+=",data/retargeting/converted_res/object_interaction/sub3_largebox_005_mj_w_obj.npz"
# DEFAULT_MOTION_FILES+=",data/retargeting/converted_res/object_interaction/sub3_largebox_028_mj_w_obj.npz"
# DEFAULT_MOTION_FILES+=",data/retargeting/converted_res/object_interaction/sub3_largebox_029_mj_w_obj.npz"
# DEFAULT_MOTION_FILES+=",data/retargeting/converted_res/object_interaction/sub3_largebox_030_mj_w_obj.npz"
# DEFAULT_MOTION_FILES="data/retargeting/converted_res/object_interaction/sub7_largebox_042_mj_w_obj.npz"
# DEFAULT_MOTION_FILES+=",data/retargeting/converted_res/object_interaction/sub7_largebox_043_mj_w_obj.npz"
# DEFAULT_MOTION_FILES+=",data/retargeting/converted_res/object_interaction/sub7_largebox_045_mj_w_obj.npz"
# DEFAULT_MOTION_FILES+=",data/retargeting/converted_res/object_interaction/sub7_largebox_046_mj_w_obj.npz"
# DEFAULT_MOTION_FILES+=",data/retargeting/converted_res/object_interaction/sub7_largebox_047_mj_w_obj.npz"
# DEFAULT_MOTION_FILES+=",data/retargeting/converted_res/object_interaction/sub8_largebox_042_mj_w_obj.npz"
# DEFAULT_MOTION_FILES+=",data/retargeting/converted_res/object_interaction/sub8_largebox_043_mj_w_obj.npz"
# DEFAULT_MOTION_FILES+=",data/retargeting/converted_res/object_interaction/sub8_largebox_045_mj_w_obj.npz"
# DEFAULT_MOTION_FILES+=",data/retargeting/converted_res/object_interaction/sub8_largebox_046_mj_w_obj.npz"
# DEFAULT_MOTION_FILES+=",data/retargeting/converted_res/object_interaction/sub8_largebox_047_mj_w_obj.npz"
# MOTION_FILES="${MOTION_FILES:-$DEFAULT_MOTION_FILES}"

CONTACT_FILES="${CONTACT_FILES:-}"
OBJECT_URDF_FILE="${OBJECT_URDF_FILE:-assets/objects/largebox/largebox.urdf}"
OBJECT_POINTCLOUD_PATH="${OBJECT_POINTCLOUD_PATH:-assets/objects/largebox/largebox_pc.npz}"
ROBOT_POINTCLOUD_PATH="${ROBOT_POINTCLOUD_PATH:-assets/robots/g1/pointclouds/main_mesh_collision_halfspherehand_links_pc.npz}"
NUM_ENVS="${NUM_ENVS:-32}"
NUM_EVAL_STEPS="${NUM_EVAL_STEPS:-500}"
ISAAC_ENV_SPACING="${ISAAC_ENV_SPACING:-2.5}"
VIEWER_ENABLE_TRACKING="${VIEWER_ENABLE_TRACKING:-True}"
HEADLESS="${HEADLESS:-True}"
SEED="${SEED:-42}"
DEVICE="${DEVICE:-cuda:0}"
USE_D435_CAMERA="${USE_D435_CAMERA:-False}"
OUTPUT_DIR="${OUTPUT_DIR:-}"
RANDOMIZATION_MODE="${RANDOMIZATION_MODE:-none}"
RANDOMIZE_TRAJECTORY="${RANDOMIZE_TRAJECTORY:-False}"
VALIDATE_TRAJECTORY="${VALIDATE_TRAJECTORY:-$RANDOMIZE_TRAJECTORY}"
USE_VIS_TRAJ="${USE_VIS_TRAJ:-True}"
# Three independent axes:
# - object startup DR: scale/mass/friction, sampled when IsaacSim is created;
# - robot initial-pose DR: root XYZ/yaw, sampled on reset;
# - legacy reset-state noise: amplitudes multiplied by OVERALL_NOISE_SCALE.
# RANDOMIZATION_MODE supplies convenient defaults; either boolean can be
# overridden explicitly. Clean simulator/reset-state evaluation is the default
# and matches the expert checkpoint's overall reset noise scale of zero;
# trajectory augmentation remains a separate switch below.
RANDOMIZE_OBJECT_STARTUP="${RANDOMIZE_OBJECT_STARTUP:-}"
RANDOMIZE_ROBOT_INITIAL_POSE="${RANDOMIZE_ROBOT_INITIAL_POSE:-}"
OVERALL_NOISE_SCALE="${OVERALL_NOISE_SCALE:-0.0}"

OBJECT_SCALE_RANGE="${OBJECT_SCALE_RANGE:-[0.9,1.1]}"
OBJECT_MASS_SCALE_RANGE="${OBJECT_MASS_SCALE_RANGE:-[0.9,1.1]}"
OBJECT_FRICTION_SCALE_RANGE="${OBJECT_FRICTION_SCALE_RANGE:-[0.8,1.2]}"
ROBOT_POSITION_NOISE="${ROBOT_POSITION_NOISE:-[0.01,0.01,0.01]}"
ROBOT_POSITION_NOISE_LIMIT="${ROBOT_POSITION_NOISE_LIMIT:-[0.03,0.03,0.03]}"
ROBOT_ROTATION_NOISE="${ROBOT_ROTATION_NOISE:-0.03}"
ROBOT_ROTATION_NOISE_LIMIT="${ROBOT_ROTATION_NOISE_LIMIT:-0.1}"
CONTACT_ENABLED="${CONTACT_ENABLED:-True}"
START_AT_TIMESTEP_ZERO_PROB="${START_AT_TIMESTEP_ZERO_PROB:-1.0}"
DATASET_NAME="${DATASET_NAME:-sub3_largebox_003_004_005_multi_w_hands_contact_traj_dr_dynamics}"
export OHM_DP3_DATA="${OHM_DP3_DATA:-$PROJECT_ROOT/data/collect/processed/$DATASET_NAME/data.tar}"
USE_DELTA_ACTION="${USE_DELTA_ACTION:-}"
WITH_BASE="${WITH_BASE:-}"
RELATIVE_POSE_TO_BASE="${RELATIVE_POSE_TO_BASE:-}"
VIDEO_ENABLED="${VIDEO_ENABLED:-True}"
VIDEO_LENGTH="${VIDEO_LENGTH:-500}"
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
METRICS_JSON="${METRICS_JSON:-}"
DISTRIBUTION_DUMP_NPZ="${DISTRIBUTION_DUMP_NPZ:-}"
TEMPORAL_TRACE_JSON="${TEMPORAL_TRACE_JSON:-}"
BENCHMARK_RAW_NPZ="${BENCHMARK_RAW_NPZ:-}"
BENCHMARK_CONTACT_FORCE_THRESHOLD="${BENCHMARK_CONTACT_FORCE_THRESHOLD:-1.0}"

split_csv() {
  local csv="$1" name="$2"; local -n out="$name"; out=()
  IFS=',' read -r -a vals <<< "$csv"
  for value in "${vals[@]}"; do
    [[ -n "$value" ]] || { echo "Empty path in list" >&2; exit 2; }
    out+=("$value")
  done
}
pylist() {
  local out="[" value
  for value in "$@"; do
    [[ "$value" != *"'"* && "$value" != *'\\'* ]] || { echo "Unsafe path: $value" >&2; exit 2; }
    out+="'$value',"
  done
  printf '%s]' "${out%,}"
}
bool() {
  case "${1,,}" in true|1|yes|y|on) echo True;; false|0|no|n|off) echo False;; *) echo "Invalid boolean: $1" >&2; exit 2;; esac
}

USE_D435_CAMERA_TYRO="$(bool "$USE_D435_CAMERA")"

motion_files=(); split_csv "$MOTION_FILES" motion_files
(( ${#motion_files[@]} >= 1 )) || { echo "Need at least one MOTION_FILES entry" >&2; exit 2; }
contact_files=()
if [[ -n "$CONTACT_FILES" ]]; then split_csv "$CONTACT_FILES" contact_files
else
  for motion in "${motion_files[@]}"; do
    contact="${motion/converted_res/contact_res}"
    [[ "$contact" != "$motion" ]] || { echo "Cannot infer contact file: $motion" >&2; exit 2; }
    contact_files+=("$contact")
  done
fi
(( ${#contact_files[@]} == ${#motion_files[@]} )) || { echo "MOTION_FILES/CONTACT_FILES mismatch" >&2; exit 2; }
[[ -f "$CHECKPOINT" ]] || { echo "Missing student checkpoint: $CHECKPOINT" >&2; exit 1; }
for path in "$OBJECT_URDF_FILE" "$OBJECT_POINTCLOUD_PATH" "$ROBOT_POINTCLOUD_PATH" "${motion_files[@]}"; do
  [[ -f "$path" ]] || { echo "Missing required file: $path" >&2; exit 1; }
done

CONTACT_ARGS=(--simulator.config.use-contact-match False)
if [[ "$(bool "$CONTACT_ENABLED")" == True ]]; then
  for path in "${contact_files[@]}"; do [[ -f "$path" ]] || { echo "Missing contact file: $path" >&2; exit 1; }; done
  CONTACT_ARGS=(--simulator.config.use-contact-match True
    --command.setup-terms.motion-command.params.motion-config.contact-files "$(pylist "${contact_files[@]}")")
fi
[[ "$NUM_ENVS" =~ ^[1-9][0-9]*$ ]] && (( NUM_ENVS >= ${#motion_files[@]} )) || { echo "NUM_ENVS too small" >&2; exit 2; }
RANDOMIZE_TRAJECTORY_TYRO="$(bool "$RANDOMIZE_TRAJECTORY")"
VALIDATE_TRAJECTORY_TYRO="$(bool "$VALIDATE_TRAJECTORY")"
USE_VIS_TRAJ_TYRO="$(bool "$USE_VIS_TRAJ")"
HEADLESS_TYRO="$(bool "$HEADLESS")"
[[ "$RANDOMIZE_TRAJECTORY_TYRO" == True && "$VALIDATE_TRAJECTORY_TYRO" != True ]] && { echo "Randomized eval requires validation" >&2; exit 2; }
[[ "$HEADLESS_TYRO" == True ]] && export HEADLESS=1 || export HEADLESS=0

requested_randomization_mode="${RANDOMIZATION_MODE,,}"
case "$requested_randomization_mode" in
  none)
    default_object=False
    default_robot=False
    ;;
  object)
    default_object=True
    default_robot=False
    ;;
  both)
    default_object=True
    default_robot=True
    ;;
  robot_init)
    default_object=False
    default_robot=True
    ;;
  *) echo "Invalid RANDOMIZATION_MODE" >&2; exit 2 ;;
esac
[[ -z "$RANDOMIZE_OBJECT_STARTUP" ]] && RANDOMIZE_OBJECT_STARTUP="$default_object"
[[ -z "$RANDOMIZE_ROBOT_INITIAL_POSE" ]] && RANDOMIZE_ROBOT_INITIAL_POSE="$default_robot"
RANDOMIZE_OBJECT_STARTUP="$(bool "$RANDOMIZE_OBJECT_STARTUP")"
RANDOMIZE_ROBOT_INITIAL_POSE="$(bool "$RANDOMIZE_ROBOT_INITIAL_POSE")"

OBJECT_RANDOMIZATION_ARGS=()
if [[ "$RANDOMIZE_OBJECT_STARTUP" == True ]]; then
  RANDOMIZATION_PRESET="randomization:g1-29dof-wbt-simple-w-object"
  OBJECT_RANDOMIZATION_ARGS+=(
    --randomization.setup-terms.scale-object-rigid-body-mass-startup.params.object-mass-scale-range "$OBJECT_MASS_SCALE_RANGE"
    --randomization.setup-terms.scale-object-rigid-body-friction-startup.params.object-friction-scale-range "$OBJECT_FRICTION_SCALE_RANGE"
    --simulator.config.randomize-object-scale True
    --simulator.config.object-scale-range.x "$OBJECT_SCALE_RANGE"
    --simulator.config.object-scale-range.y "$OBJECT_SCALE_RANGE"
    --simulator.config.object-scale-range.z "$OBJECT_SCALE_RANGE"
    --simulator.config.scene.replicate-physics False
  )
else
  RANDOMIZATION_PRESET="randomization:g1-29dof-wbt-minimal"
  OBJECT_RANDOMIZATION_ARGS+=(--simulator.config.randomize-object-scale False)
fi

if [[ "$RANDOMIZE_OBJECT_STARTUP" == True && "$RANDOMIZE_ROBOT_INITIAL_POSE" == True ]]; then
  RANDOMIZATION_MODE=both
elif [[ "$RANDOMIZE_OBJECT_STARTUP" == True ]]; then
  RANDOMIZATION_MODE=object
elif [[ "$RANDOMIZE_ROBOT_INITIAL_POSE" == True ]]; then
  RANDOMIZATION_MODE=robot_init
else
  RANDOMIZATION_MODE=none
fi
RANDOMIZATION_ARGS=(
  --command.setup-terms.motion-command.params.motion-config.noise-to-initial-pose.overall-noise-scale "$OVERALL_NOISE_SCALE"
  --command.setup-terms.motion-command.params.motion-config.noise-to-initial-pose.randomize-robot-initial-pose "$RANDOMIZE_ROBOT_INITIAL_POSE"
  --command.setup-terms.motion-command.params.motion-config.noise-to-initial-pose.robot-position-noise "$ROBOT_POSITION_NOISE"
  --command.setup-terms.motion-command.params.motion-config.noise-to-initial-pose.robot-position-noise-limit "$ROBOT_POSITION_NOISE_LIMIT"
  --command.setup-terms.motion-command.params.motion-config.noise-to-initial-pose.robot-rotation-noise "$ROBOT_ROTATION_NOISE"
  --command.setup-terms.motion-command.params.motion-config.noise-to-initial-pose.robot-rotation-noise-limit "$ROBOT_ROTATION_NOISE_LIMIT"
  "${OBJECT_RANDOMIZATION_ARGS[@]}"
)
ACTION_ARGS=()
case "${USE_DELTA_ACTION,,}" in "") ;; true|1|yes|y|on) ACTION_ARGS+=(--use-delta-action) ;; false|0|no|n|off) ACTION_ARGS+=(--no-use-delta-action) ;; *) echo "Invalid USE_DELTA_ACTION" >&2; exit 2;; esac
BASE_ARGS=()
[[ -n "$WITH_BASE" ]] && BASE_ARGS+=(--with-base "$(bool "$WITH_BASE")")
[[ -n "$RELATIVE_POSE_TO_BASE" ]] && BASE_ARGS+=(--relative-pose-to-base "$(bool "$RELATIVE_POSE_TO_BASE")")
[[ -z "$OUTPUT_DIR" ]] && OUTPUT_DIR="$(dirname "$(dirname "$CHECKPOINT")")/eval_rollout_multi_$(basename "${CHECKPOINT%.ckpt}")"

ARGS=(--checkpoint "$CHECKPOINT" --num-envs "$NUM_ENVS" --num-eval-steps "$NUM_EVAL_STEPS" --no-terminate
  --seed "$SEED" --randomization-mode "$RANDOMIZATION_MODE"
  --video-length "$VIDEO_LENGTH" --video-interval "$VIDEO_INTERVAL"
  --video-width "$VIDEO_WIDTH" --video-height "$VIDEO_HEIGHT"
  --video-camera-mode "$VIDEO_CAMERA_MODE"
  --video-camera-offset "$VIDEO_CAMERA_OFFSET"
  --video-camera-target-offset "$VIDEO_CAMERA_TARGET_OFFSET"
  --video-camera-position "$VIDEO_CAMERA_POS"
  --video-camera-target "$VIDEO_CAMERA_TARGET"
  --video-tracking-body "$VIDEO_TRACKING_BODY"
  --video-camera-smoothing "$VIDEO_CAMERA_SMOOTHING"
  --object-pointcloud-path "$OBJECT_POINTCLOUD_PATH"
  --robot-pointcloud-path "$ROBOT_POINTCLOUD_PATH")
if [[ "$RANDOMIZE_TRAJECTORY_TYRO" == True ]]; then
  ARGS+=(--randomize-trajectory)
else
  ARGS+=(--no-randomize-trajectory)
fi
if [[ "$VALIDATE_TRAJECTORY_TYRO" == True ]]; then
  ARGS+=(--validate-trajectory)
else
  ARGS+=(--no-validate-trajectory)
fi
[[ "${VIDEO_ENABLED,,}" == true || "${VIDEO_ENABLED,,}" == 1 ]] && ARGS+=(--video)
[[ -n "$DEVICE" ]] && ARGS+=(--device "$DEVICE")
[[ -n "$METRICS_JSON" ]] && ARGS+=(--metrics-json "$METRICS_JSON")
[[ -n "$DISTRIBUTION_DUMP_NPZ" ]] && ARGS+=(--distribution-dump-npz "$DISTRIBUTION_DUMP_NPZ")
[[ -n "$TEMPORAL_TRACE_JSON" ]] && ARGS+=(--temporal-trace-json "$TEMPORAL_TRACE_JSON")
[[ -n "$BENCHMARK_RAW_NPZ" ]] && ARGS+=(--benchmark-raw-npz "$BENCHMARK_RAW_NPZ")
[[ -n "$BENCHMARK_RAW_NPZ" ]] && ARGS+=(--benchmark-contact-force-threshold "$BENCHMARK_CONTACT_FORCE_THRESHOLD")
ARGS+=("${ACTION_ARGS[@]}" "${BASE_ARGS[@]}")
motion_literal="$(pylist "${motion_files[@]}")"
ENV_ARGS=("exp:g1-29dof-wbt-w-object" "logger:disabled" "simulator.config.viewer.camera:fixed-camera-config" "$RANDOMIZATION_PRESET"
  --env-class ohm.rl.envs.wbt.wbt_manager_multi.WholeBodyTrackingManagerMulti
  --robot.object.object_urdf_path "$OBJECT_URDF_FILE" --training.num-envs "$NUM_ENVS"
  --training.headless "$HEADLESS_TYRO" --training.seed "$SEED" --training.export-onnx False
  --simulator.config.scene.env-spacing "$ISAAC_ENV_SPACING"
  --simulator.config.viewer.enable-tracking "$VIEWER_ENABLE_TRACKING"
  --simulator.config.scene.ego-pointcloud.use-d435-camera "$USE_D435_CAMERA_TYRO"
  --simulator.config.scene.ego-pointcloud.include-terrain False
  --simulator.config.scene.ego-pointcloud.include-hands True
  --simulator.config.scene.ego-pointcloud.include-foots False
  --command.setup-terms.motion-command.params.motion-config.motion-files "$motion_literal"
  --command.setup-terms.motion-command.params.motion-config.randomize-trajectory "$RANDOMIZE_TRAJECTORY_TYRO"
  --command.setup-terms.motion-command.params.motion-config.validate-trajectory "$VALIDATE_TRAJECTORY_TYRO"
  --command.setup-terms.motion-command.params.motion-config.use-vis-traj "$USE_VIS_TRAJ_TYRO"
  --command.setup-terms.motion-command.params.motion-config.start-at-timestep-zero-prob "$START_AT_TIMESTEP_ZERO_PROB"
  --command.setup-terms.motion-command.params.motion-config.trajectory-original-reference-fraction 0.05
  "${RANDOMIZATION_ARGS[@]}"
  "${CONTACT_ARGS[@]}")

echo "Evaluating student only (no RL expert)"
echo "Student: $CHECKPOINT"
echo "D435 camera profile: $USE_D435_CAMERA_TYRO"
echo "Motions (${#motion_files[@]}), assignment: env_id % ${#motion_files[@]}"
echo "Trajectory randomization / validation: $RANDOMIZE_TRAJECTORY_TYRO / $VALIDATE_TRAJECTORY_TYRO"
echo "Randomization: mode=$RANDOMIZATION_MODE object_startup=$RANDOMIZE_OBJECT_STARTUP robot_initial_pose=$RANDOMIZE_ROBOT_INITIAL_POSE overall_noise_scale=$OVERALL_NOISE_SCALE"
if [[ "$RANDOMIZE_OBJECT_STARTUP" == True ]]; then
  echo "Object startup ranges: scale=$OBJECT_SCALE_RANGE mass=$OBJECT_MASS_SCALE_RANGE friction=$OBJECT_FRICTION_SCALE_RANGE"
fi
echo "Envs/steps: $NUM_ENVS/$NUM_EVAL_STEPS; output: $OUTPUT_DIR"
python scripts/distill/eval_distill.py "${ARGS[@]}" --output-dir "$OUTPUT_DIR" "${ENV_ARGS[@]}" "$@"
