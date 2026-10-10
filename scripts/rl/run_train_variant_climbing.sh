#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" >/dev/null && pwd)"
PROJECT_ROOT="$(cd -- "$SCRIPT_DIR/../.." >/dev/null && pwd)"
cd "$PROJECT_ROOT"

CONTACT_ENABLED="${CONTACT_ENABLED:-False}"
RANDOMIZATION_MODE="${RANDOMIZATION_MODE:-none}"
TRAINING_NUM_ENVS="${TRAINING_NUM_ENVS:-4096}"
TRAINING_HEADLESS="${TRAINING_HEADLESS:-True}"
TRAINING_NAME="${TRAINING_NAME:-g1_29dof_wbt_climbing_variant}"
LOGGER_PRESET="${LOGGER_PRESET:-wandb}"
MOTION_FILE="${MOTION_FILE:-data/retargeting/converted_res/climbing/mocap_climb_seq_0_mj.npz}"
CONTACT_FILE="${CONTACT_FILE:-}"
OBJECT_URDF_FILE="${OBJECT_URDF_FILE:-assets/scenes/climb/mocap_climb_seq_0/multi_boxes.urdf}"
ISAAC_ENV_SPACING="${ISAAC_ENV_SPACING:-5.0}"
INIT_AT_RANDOM_EP_LEN="${INIT_AT_RANDOM_EP_LEN:-False}"
VIEWER_ENABLE_TRACKING="${VIEWER_ENABLE_TRACKING:-True}"
VIEWER_CAMERA_POS="${VIEWER_CAMERA_POS:-2.5,-2.5,1.6}"
VIEWER_CAMERA_TARGET="${VIEWER_CAMERA_TARGET:-0.0,0.0,0.8}"
VIDEO_ENABLED="${VIDEO_ENABLED:-True}"
VIDEO_INTERVAL="${VIDEO_INTERVAL:-200}"
VIDEO_WIDTH="${VIDEO_WIDTH:-1280}"
VIDEO_HEIGHT="${VIDEO_HEIGHT:-720}"
VIDEO_UPLOAD_TO_WANDB="${VIDEO_UPLOAD_TO_WANDB:-True}"

OBJECT_SCALE_RANGE="${OBJECT_SCALE_RANGE:-(0.9,1.1)}"
OBJECT_MASS_SCALE_RANGE="${OBJECT_MASS_SCALE_RANGE:-[0.9,1.1]}"
OBJECT_FRICTION_SCALE_RANGE="${OBJECT_FRICTION_SCALE_RANGE:-[0.8,1.2]}"
ROBOT_POSITION_NOISE="${ROBOT_POSITION_NOISE:-[0.01,0.01,0.01]}"
ROBOT_POSITION_NOISE_LIMIT="${ROBOT_POSITION_NOISE_LIMIT:-[0.03,0.03,0.03]}"
ROBOT_ROTATION_NOISE="${ROBOT_ROTATION_NOISE:-0.03}"
ROBOT_ROTATION_NOISE_LIMIT="${ROBOT_ROTATION_NOISE_LIMIT:-0.1}"

for path in "$MOTION_FILE" "$OBJECT_URDF_FILE"; do
  [[ -f "$path" ]] || { echo "Missing required file: $path" >&2; exit 1; }
done
[[ "$(awk -F',' '{print NF}' <<< "$VIEWER_CAMERA_POS")" -eq 3 ]] || { echo "Invalid VIEWER_CAMERA_POS" >&2; exit 2; }
[[ "$(awk -F',' '{print NF}' <<< "$VIEWER_CAMERA_TARGET")" -eq 3 ]] || { echo "Invalid VIEWER_CAMERA_TARGET" >&2; exit 2; }

set +u  # Conda CUDA activation hooks read optional unset variables.
conda_root="${CONDA_ROOT:-}"
if [[ -z "$conda_root" && -n "${CONDA_EXE:-}" ]]; then
  conda_root="$(dirname -- "$(dirname -- "$CONDA_EXE")")"
fi
if [[ -z "$conda_root" ]]; then
  for candidate in "${HOME}/miniconda3" "${HOME}/.holosoma_deps/miniconda3"; do
    if [[ -f "$candidate/etc/profile.d/conda.sh" ]]; then conda_root="$candidate"; break; fi
  done
fi
[[ -f "$conda_root/etc/profile.d/conda.sh" ]] || { echo "Cannot find Conda; set CONDA_ROOT to your installation directory." >&2; exit 1; }
source "$conda_root/etc/profile.d/conda.sh"
conda activate "${CONDA_ENV_NAME:-hssim}"
set -u

variant_args=()
case "${CONTACT_ENABLED,,}" in
  true|1)
    if [[ -z "$CONTACT_FILE" ]]; then
      CONTACT_FILE="${MOTION_FILE/\/converted_res\//\/contact_res\/}"
      [[ "$CONTACT_FILE" != "$MOTION_FILE" ]] || {
        echo "Cannot infer CONTACT_FILE because MOTION_FILE is not under converted_res" >&2
        exit 2
      }
    fi
    python - "$MOTION_FILE" "$CONTACT_FILE" <<'PY'
import sys
import numpy as np
with np.load(sys.argv[1], allow_pickle=False) as motion, np.load(sys.argv[2], allow_pickle=False) as data:
    if "contact" not in data or data["contact"].shape[1:] != (15, 2):
        raise SystemExit(
            "Contact file has no canonical desired-contact labels [T, 15, 2]. "
            "Run scripts/retarget/run_process_contact.sh first."
        )
    if data["contact"].shape[0] != motion["joint_pos"].shape[0]:
        raise SystemExit("Motion/contact frame counts do not match")
PY
    variant_args+=(
      --simulator.config.use-contact-match True
      --command.setup-terms.motion-command.params.motion-config.contact-file "$CONTACT_FILE"
    )
    ;;
  false|0) ;;
  *) echo "CONTACT_ENABLED must be true/false or 1/0" >&2; exit 2 ;;
esac

case "$RANDOMIZATION_MODE" in
  none)
    RANDOMIZATION_PRESET="randomization:g1-29dof-wbt-minimal"
    RANDOMIZE_ROBOT_INITIAL_POSE=False
    ;;
  object|both)
    RANDOMIZATION_PRESET="randomization:g1-29dof-wbt-simple-w-object"
    [[ "$RANDOMIZATION_MODE" == both ]] && RANDOMIZE_ROBOT_INITIAL_POSE=True || RANDOMIZE_ROBOT_INITIAL_POSE=False
    variant_args+=(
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
    RANDOMIZATION_PRESET="randomization:g1-29dof-wbt-minimal"
    RANDOMIZE_ROBOT_INITIAL_POSE=True
    ;;
  *) echo "RANDOMIZATION_MODE must be none, object, robot_init, or both" >&2; exit 2 ;;
esac

variant_args+=(
  --command.setup-terms.motion-command.params.motion-config.noise-to-initial-pose.overall-noise-scale 0.0
  --command.setup-terms.motion-command.params.motion-config.noise-to-initial-pose.randomize-robot-initial-pose "$RANDOMIZE_ROBOT_INITIAL_POSE"
  --command.setup-terms.motion-command.params.motion-config.noise-to-initial-pose.robot-position-noise "$ROBOT_POSITION_NOISE"
  --command.setup-terms.motion-command.params.motion-config.noise-to-initial-pose.robot-position-noise-limit "$ROBOT_POSITION_NOISE_LIMIT"
  --command.setup-terms.motion-command.params.motion-config.noise-to-initial-pose.robot-rotation-noise "$ROBOT_ROTATION_NOISE"
  --command.setup-terms.motion-command.params.motion-config.noise-to-initial-pose.robot-rotation-noise-limit "$ROBOT_ROTATION_NOISE_LIMIT"
)

echo "Training variant: contact=$CONTACT_ENABLED randomization=$RANDOMIZATION_MODE"
if [[ "${CONTACT_ENABLED,,}" == true || "$CONTACT_ENABLED" == 1 ]]; then
  echo "Contact file: $CONTACT_FILE"
  echo "Contact thresholds: object=1.0N terrain=1.0N"
  echo "Contact rewards: correctness=0.1 mismatch=0.0"
fi
if [[ "$RANDOMIZATION_MODE" == object || "$RANDOMIZATION_MODE" == both ]]; then
  echo "Object scale range (independent XYZ factors): $OBJECT_SCALE_RANGE"
  echo "Object mass scale range: $OBJECT_MASS_SCALE_RANGE"
  echo "Object friction scale range: $OBJECT_FRICTION_SCALE_RANGE"
fi
if [[ "$RANDOMIZATION_MODE" == robot_init || "$RANDOMIZATION_MODE" == both ]]; then
  echo "Robot root position Gaussian std/limit: $ROBOT_POSITION_NOISE / $ROBOT_POSITION_NOISE_LIMIT"
  echo "Robot yaw Gaussian std/limit: $ROBOT_ROTATION_NOISE / $ROBOT_ROTATION_NOISE_LIMIT"
fi

python -m ohm.rl.train_agent \
  exp:g1-29dof-wbt-w-object \
  observation:g1-29dof-wbt \
  reward:g1-29dof-wbt \
  logger:"$LOGGER_PRESET" \
  simulator.config.viewer.camera:fixed-camera-config \
  "$RANDOMIZATION_PRESET" \
  algo:ppo \
  --robot.object.object_urdf_path "$OBJECT_URDF_FILE" \
  --robot.object.is-terrain True \
  --command.setup-terms.motion-command.params.motion-config.motion-file "$MOTION_FILE" \
  --training.num-envs "$TRAINING_NUM_ENVS" \
  --training.headless "$TRAINING_HEADLESS" \
  --training.name "$TRAINING_NAME" \
  --simulator.config.scene.env-spacing "$ISAAC_ENV_SPACING" \
  --simulator.config.viewer.enable-tracking "$VIEWER_ENABLE_TRACKING" \
  --simulator.config.viewer.camera.position "[$VIEWER_CAMERA_POS]" \
  --simulator.config.viewer.camera.target "[$VIEWER_CAMERA_TARGET]" \
  --algo.config.init-at-random-ep-len "$INIT_AT_RANDOM_EP_LEN" \
  --logger.video.enabled "$VIDEO_ENABLED" \
  --logger.video.interval "$VIDEO_INTERVAL" \
  --logger.video.width "$VIDEO_WIDTH" \
  --logger.video.height "$VIDEO_HEIGHT" \
  --logger.video.upload-to-wandb "$VIDEO_UPLOAD_TO_WANDB" \
  "${variant_args[@]}" \
  "$@"
