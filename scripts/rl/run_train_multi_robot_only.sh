#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" >/dev/null && pwd)"
PROJECT_ROOT="$(cd -- "$SCRIPT_DIR/../.." >/dev/null && pwd)"
cd "$PROJECT_ROOT"

# ===== Experiment name: edit this value freely (e.g. getup-v1, crawl-v2) =====
# Priority: --training-name NAME > TRAINING_NAME environment variable > default below.
# Used as training.name in the run/log directory and logger configuration.
TRAINING_NAME="${TRAINING_NAME:-CMU_GetUp-multi}"


CONTACT_ENABLED="${CONTACT_ENABLED:-False}"
RANDOMIZATION_MODE="${RANDOMIZATION_MODE:-robot_init}"
TRAINING_NUM_ENVS="${TRAINING_NUM_ENVS:-2048}"
TRAINING_HEADLESS="${TRAINING_HEADLESS:-True}"

LOGGER_PRESET="${LOGGER_PRESET:-wandb}"
ISAAC_ENV_SPACING="${ISAAC_ENV_SPACING:-2.5}"
INIT_AT_RANDOM_EP_LEN="${INIT_AT_RANDOM_EP_LEN:-False}"
VIEWER_ENABLE_TRACKING="${VIEWER_ENABLE_TRACKING:-True}"
VIEWER_CAMERA_POS="${VIEWER_CAMERA_POS:-2.5,-2.5,1.6}"
VIEWER_CAMERA_TARGET="${VIEWER_CAMERA_TARGET:-0.0,0.0,0.8}"
VIDEO_ENABLED="${VIDEO_ENABLED:-True}"
VIDEO_INTERVAL="${VIDEO_INTERVAL:-200}"
VIDEO_WIDTH="${VIDEO_WIDTH:-1280}"
VIDEO_HEIGHT="${VIDEO_HEIGHT:-720}"
VIDEO_UPLOAD_TO_WANDB="${VIDEO_UPLOAD_TO_WANDB:-False}"

ROBOT_POSITION_NOISE="${ROBOT_POSITION_NOISE:-[0.01,0.01,0.01]}"
ROBOT_POSITION_NOISE_LIMIT="${ROBOT_POSITION_NOISE_LIMIT:-[0.03,0.03,0.03]}"
ROBOT_ROTATION_NOISE="${ROBOT_ROTATION_NOISE:-0.03}"
ROBOT_ROTATION_NOISE_LIMIT="${ROBOT_ROTATION_NOISE_LIMIT:-0.1}"
RANDOMIZE_TRAJECTORY="${RANDOMIZE_TRAJECTORY:-True}"
TRAJECTORY_GLOBAL_ROTATION_RANGE="${TRAJECTORY_GLOBAL_ROTATION_RANGE:-0.05}"
TRAJECTORY_GLOBAL_TRANSLATION_RANGE="${TRAJECTORY_GLOBAL_TRANSLATION_RANGE:-[0.02,0.02,0.0]}"
TRAJECTORY_ROTATION_RANGE="${TRAJECTORY_ROTATION_RANGE:-0.0}"
TRAJECTORY_TRANSLATION_RANGE="${TRAJECTORY_TRANSLATION_RANGE:-[0.0,0.0,0.0]}"
TRAJECTORY_ROOT_ROTATION_RANGE="${TRAJECTORY_ROOT_ROTATION_RANGE:-0.015}"
TRAJECTORY_ROOT_TRANSLATION_RANGE="${TRAJECTORY_ROOT_TRANSLATION_RANGE:-[0.005,0.005,0.0]}"
TRAJECTORY_ANKLE_ROTATION_RANGE="${TRAJECTORY_ANKLE_ROTATION_RANGE:-0.015}"
TRAJECTORY_ANKLE_TRANSLATION_RANGE="${TRAJECTORY_ANKLE_TRANSLATION_RANGE:-[0.005,0.005,0.0]}"
VALIDATE_TRAJECTORY="${VALIDATE_TRAJECTORY:-True}"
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

# Paths may be absolute or relative to MOTION_DIR / CONTACT_DIR.
MOTION_DIR="${MOTION_DIR:-data/retargeting/converted_res/robot_only}"
CONTACT_DIR="${CONTACT_DIR:-data/retargeting/contact_res/robot_only}"
# Bash assignment: no spaces around =.
DEFAULT_MOTION_FILES="CMU_GetUpProne_140_01_mj_fps50.npz"
DEFAULT_MOTION_FILES+=",CMU_GetUpProne_140_02_mj_fps50.npz"
DEFAULT_MOTION_FILES+=",CMU_GetUpSide_140_04_mj_fps50.npz"
DEFAULT_MOTION_FILES+=",CMU_GetUpSupine_140_08_mj_fps50.npz"
DEFAULT_MOTION_FILES+=",CMU_GetUpSupine_140_08_mj_fps50.npz"
DEFAULT_MOTION_FILES+=",CMU_GetUpSupine_140_09_mj_fps50.npz"


MOTION_FILES="${MOTION_FILES:-$DEFAULT_MOTION_FILES}"



# MOTION_FILES="${MOTION_FILES:-, CMU_GetUpProne_140_02_mj_fps50.npz, CMU_GetUpSide_140_04_mj_fps50.npz}"
CONTACT_FILES="${CONTACT_FILES:-}"
MAX_ITERATIONS="${MAX_ITERATIONS:-30000}"
VIDEO_CAMERA_OFFSET="${VIDEO_CAMERA_OFFSET:-2.5,-2.5,1.6}"
VIDEO_CAMERA_TARGET_OFFSET="${VIDEO_CAMERA_TARGET_OFFSET:-0,0,0.3}"
VIDEO_RECORD_ENV_ID="${VIDEO_RECORD_ENV_ID:-0}"
# Ground skills intentionally make non-foot contacts. Set a negative weight for locomotion if desired.
UNDESIRED_CONTACT_WEIGHT="${UNDESIRED_CONTACT_WEIGHT:-0.0}"
PYTHON="${PYTHON:-/root/miniconda3/envs/hssim/bin/python}"
# Ground-motion checks always compare with the current reference frame.
TRACKING_MODE="${TRACKING_MODE:-ground_motion}" # ground_motion | z_only
GROUND_Z_THRESHOLD="${GROUND_Z_THRESHOLD:-0.25}"
GROUND_XY_THRESHOLD="${GROUND_XY_THRESHOLD:-0.5}"
GROUND_GRAVITY_THRESHOLD="${GROUND_GRAVITY_THRESHOLD:-0.8}"
GROUND_BODY_THRESHOLD="${GROUND_BODY_THRESHOLD:-0.3}"
GROUND_FAILURE_STEPS="${GROUND_FAILURE_STEPS:-3}"
DRY_RUN=0
extra_args=()
while (($#)); do
  case "$1" in
    --help|-h)
      cat <<'HELP'
Multi-motion G1 robot-only tracking on flat ground (no object).
  --motion-files FILE [FILE ...]  Replace defaults; comma lists also accepted.
  --contact-files FILE [FILE ...] Ordered paired contact files (otherwise inferred).
  --motion-dir DIR / --contact-dir DIR
  --num-envs N / --max-iterations N / --training-name NAME / --logger wandb|disabled
  --headless True|False / --contact-enabled True|False
  --randomization-mode none|robot_init / --randomize-trajectory True|False
  --validate-trajectory True|False
  --video-enabled True|False / --video-interval N / --video-width N / --video-height N
  --video-record-env-id N / --video-upload-to-wandb True|False
  --viewer-enable-tracking True|False
  --viewer-camera-pos X,Y,Z / --viewer-camera-target X,Y,Z
  --video-camera-offset X,Y,Z / --video-camera-target-offset X,Y,Z
  --tracking-mode ground_motion|z_only (default: ground_motion)
  --ground-z-threshold / --ground-xy-threshold / --ground-gravity-threshold
  --ground-body-threshold / --ground-failure-steps
  --dry-run  Validate files and print command without launching IsaacSim.
All editable defaults above/below accept matching uppercase environment variables.
Additional native train_agent arguments can be supplied after --.
Example: bash scripts/rl/run_train_multi_robot_only.sh --num-envs 8 --max-iterations 2 --logger disabled
Environment-to-motion assignment: env_id % number_of_motions.
HELP
      exit 0 ;;
    --dry-run) DRY_RUN=1; shift ;;
    --motion-files|--contact-files)
      option="$1"; shift; values=()
      while (($#)) && [[ "$1" != --* ]]; do values+=("$1"); shift; done
      ((${#values[@]})) || { echo "Missing files for $option" >&2; exit 2; }
      csv=$(IFS=,; echo "${values[*]}")
      if [[ "$option" == --motion-files ]]; then MOTION_FILES="$csv"; else CONTACT_FILES="$csv"; fi ;;
    --) shift; extra_args+=("$@"); break ;;
    --*)
      key="${1#--}"; key="${key//-/_}"; key="${key^^}"
      case "$key" in
        NUM_ENVS) key=TRAINING_NUM_ENVS;; HEADLESS) key=TRAINING_HEADLESS;; LOGGER) key=LOGGER_PRESET;;
      esac
      case "$key" in
        TRACKING_MODE|GROUND_*|MOTION_DIR|CONTACT_DIR|TRAINING_NUM_ENVS|TRAINING_HEADLESS|TRAINING_NAME|MAX_ITERATIONS|LOGGER_PRESET|CONTACT_ENABLED|RANDOMIZATION_MODE|RANDOMIZE_TRAJECTORY|VALIDATE_TRAJECTORY|VIDEO_*|VIEWER_*|TRAJECTORY_*|ROBOT_*|UNDESIRED_CONTACT_WEIGHT|ISAAC_ENV_SPACING)
          [[ $# -ge 2 && "$2" != --* ]] || { echo "Missing value: $1" >&2; exit 2; }
          [[ -v "$key" ]] || { echo "Unknown option: $1" >&2; exit 2; }
          printf -v "$key" '%s' "$2"; shift 2 ;;
        *) echo "Unknown option $1; use -- for native train_agent arguments" >&2; exit 2 ;;
      esac ;;
    *) echo "Unexpected argument: $1" >&2; exit 2 ;;
  esac
done
# Python selection does not activate conda or alter an existing training session.
[[ -x "$PYTHON" ]] || { echo "Set PYTHON to the hssim Python executable" >&2; exit 1; }
export PATH="$(dirname "$PYTHON"):$PATH"
list_file=$(mktemp)
trap 'rm -f "$list_file"' EXIT
"$PYTHON" - "$MOTION_FILES" "$CONTACT_FILES" "$MOTION_DIR" "$CONTACT_DIR" "$CONTACT_ENABLED" "$TRAINING_NUM_ENVS" "$VIDEO_RECORD_ENV_ID" > "$list_file" <<'CHECK'
import sys,json
from pathlib import Path
import numpy as np
motions,contacts,md,cd,enabled,nenvs,record=sys.argv[1:]
def paths(csv,base):
    out=[]
    for value in csv.split(','):
        value=value.strip()
        if not value: raise SystemExit('Empty file list entry')
        p=Path(value)
        if not p.is_absolute() and not p.is_file(): p=Path(base)/p
        if not p.is_file(): raise SystemExit(f'Missing input: {p}')
        out.append(str(p.absolute()))
    return out
ms=paths(motions,md)
if len(ms)<2 or int(nenvs)<len(ms): raise SystemExit('Require >=2 motions and num_envs >= motion count')
if not 0<=int(record)<int(nenvs): raise SystemExit('record_env_id outside environment range')
if enabled.lower() not in ('true','false','0','1'): raise SystemExit('Invalid CONTACT_ENABLED')
cs=paths(contacts,cd) if contacts else [str(Path(cd).absolute()/Path(p).name) for p in ms]
if enabled.lower() in ('false','0'): cs=[]
if cs and len(cs)!=len(ms): raise SystemExit('Motion/contact list sizes differ')
for i,p in enumerate(ms):
    with np.load(p,allow_pickle=False) as d:
        if 'object_pos_w' in d: raise SystemExit(f'Object trajectory supplied to robot-only launcher: {p}')
        for k in ('joint_pos','joint_vel','body_pos_w','body_quat_w','body_lin_vel_w','body_ang_vel_w'):
            if k not in d or not np.isfinite(d[k]).all(): raise SystemExit(f'Missing/nonfinite {k}: {p}')
        n=len(d['joint_pos'])
        if n<2 or d['joint_pos'].shape[1]!=36: raise SystemExit(f'Invalid G1 motion shape: {p}')
        if not np.isclose(float(np.asarray(d['fps']).item()),50): raise SystemExit(f'Expected converted 50 FPS: {p}')
        if cs:
            with np.load(cs[i],allow_pickle=False) as c:
                if c['contact'].shape!=(n,15,2): raise SystemExit(f'Contact shape mismatch: {cs[i]}')
        print(f'Motion {i}: {Path(p).name}: {n} steps ({n/50:.2f}s)',file=sys.stderr)
print(ms[0]); print(cs[0] if cs else '')
print(repr(ms)); print(repr(cs))
CHECK
mapfile -t checked < "$list_file"
MOTION_FILE="${checked[0]}"; CONTACT_FILE="${checked[1]}"
motion_files_literal="${checked[2]}"; contact_files_literal="${checked[3]}"
set -- "${extra_args[@]}"

variant_args=()
case "$TRACKING_MODE" in
  ground_motion)
    variant_args+=(--termination.terms.bad-tracking.func ohm.rl.managers.termination.terms.wbt:BadTrackingGroundMotion)
    for field in z_threshold xy_threshold gravity_threshold body_threshold failure_steps; do
      variable="GROUND_${field^^}"
      variant_args+=("--termination.terms.bad-tracking.params.ground-${field//_/-}" "${!variable}")
    done ;;
  z_only) ;; 
  *) echo "Invalid TRACKING_MODE: $TRACKING_MODE" >&2; exit 2 ;;
esac
case "${CONTACT_ENABLED,,}" in
  true|1)
    if [[ -z "$CONTACT_FILE" ]]; then
      CONTACT_FILE="${MOTION_FILE/\/converted_res\//\/contact_res\/}"
      [[ "$CONTACT_FILE" != "$MOTION_FILE" ]] || {
        echo "Cannot infer CONTACT_FILE because MOTION_FILE is not under converted_res" >&2
        exit 2
      }
    fi
    "$PYTHON" - "$MOTION_FILE" "$CONTACT_FILE" <<'PY'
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
  robot_init)
    RANDOMIZATION_PRESET="randomization:g1-29dof-wbt-minimal"
    RANDOMIZE_ROBOT_INITIAL_POSE=True
    ;;
  *) echo "RANDOMIZATION_MODE must be none or robot_init" >&2; exit 2 ;;
esac

variant_args+=(
  --command.setup-terms.motion-command.params.motion-config.randomize-trajectory "$RANDOMIZE_TRAJECTORY"
  --command.setup-terms.motion-command.params.motion-config.trajectory-global-rotation-range "$TRAJECTORY_GLOBAL_ROTATION_RANGE"
  --command.setup-terms.motion-command.params.motion-config.trajectory-global-translation-range "$TRAJECTORY_GLOBAL_TRANSLATION_RANGE"
  --command.setup-terms.motion-command.params.motion-config.trajectory-rotation-range "$TRAJECTORY_ROTATION_RANGE"
  --command.setup-terms.motion-command.params.motion-config.trajectory-translation-range "$TRAJECTORY_TRANSLATION_RANGE"
  --command.setup-terms.motion-command.params.motion-config.trajectory-root-rotation-range "$TRAJECTORY_ROOT_ROTATION_RANGE"
  --command.setup-terms.motion-command.params.motion-config.trajectory-root-translation-range "$TRAJECTORY_ROOT_TRANSLATION_RANGE"
  --command.setup-terms.motion-command.params.motion-config.trajectory-ankle-rotation-range "$TRAJECTORY_ANKLE_ROTATION_RANGE"
  --command.setup-terms.motion-command.params.motion-config.trajectory-ankle-translation-range "$TRAJECTORY_ANKLE_TRANSLATION_RANGE"
  --command.setup-terms.motion-command.params.motion-config.validate-trajectory "$VALIDATE_TRAJECTORY"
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
  --command.setup-terms.motion-command.params.motion-config.noise-to-initial-pose.overall-noise-scale 0.0
  --command.setup-terms.motion-command.params.motion-config.noise-to-initial-pose.randomize-robot-initial-pose "$RANDOMIZE_ROBOT_INITIAL_POSE"
  --command.setup-terms.motion-command.params.motion-config.noise-to-initial-pose.robot-position-noise "$ROBOT_POSITION_NOISE"
  --command.setup-terms.motion-command.params.motion-config.noise-to-initial-pose.robot-position-noise-limit "$ROBOT_POSITION_NOISE_LIMIT"
  --command.setup-terms.motion-command.params.motion-config.noise-to-initial-pose.robot-rotation-noise "$ROBOT_ROTATION_NOISE"
  --command.setup-terms.motion-command.params.motion-config.noise-to-initial-pose.robot-rotation-noise-limit "$ROBOT_ROTATION_NOISE_LIMIT"
)

echo "Experiment name: $TRAINING_NAME"
echo "Training variant: contact=$CONTACT_ENABLED randomization=$RANDOMIZATION_MODE trajectory=$RANDOMIZE_TRAJECTORY"
if [[ "${RANDOMIZE_TRAJECTORY,,}" == true || "$RANDOMIZE_TRAJECTORY" == 1 ]]; then
  echo "T_global (all robot body targets) yaw/translation: +/-$TRAJECTORY_GLOBAL_ROTATION_RANGE rad / +/-$TRAJECTORY_GLOBAL_TRANSLATION_RANGE m"
  echo "Wrist residual (disabled by default for robot-only) yaw/translation: +/-$TRAJECTORY_ROTATION_RANGE rad / +/-$TRAJECTORY_TRANSLATION_RANGE m"
  echo "Root micro-residual yaw/translation: +/-$TRAJECTORY_ROOT_ROTATION_RANGE rad / +/-$TRAJECTORY_ROOT_TRANSLATION_RANGE m"
  echo "Shared-ankle micro-residual yaw/translation: +/-$TRAJECTORY_ANKLE_ROTATION_RANGE rad / +/-$TRAJECTORY_ANKLE_TRANSLATION_RANGE m"
fi
if [[ "${VALIDATE_TRAJECTORY,,}" == true || "$VALIDATE_TRAJECTORY" == 1 ]]; then
  echo "Trajectory validation: full-length position_threshold=${TRAJECTORY_VALIDATION_THRESHOLD}m projection_threshold=${TRAJECTORY_VALIDATION_PROJECTION_THRESHOLD}m orientation_threshold=${TRAJECTORY_VALIDATION_ORIENTATION_THRESHOLD}rad projection_orientation_threshold=${TRAJECTORY_VALIDATION_PROJECTION_ORIENTATION_THRESHOLD}rad original_fraction=${TRAJECTORY_ORIGINAL_REFERENCE_FRACTION} attempts=$TRAJECTORY_MAX_VALIDATION_ATTEMPTS iterations=$TRAJECTORY_VALIDATION_IK_ITERATIONS damping=$TRAJECTORY_VALIDATION_IK_DAMPING orientation_weight=$TRAJECTORY_VALIDATION_ORIENTATION_WEIGHT posture_gain=$TRAJECTORY_VALIDATION_POSTURE_GAIN"
fi
if [[ "${CONTACT_ENABLED,,}" == true || "$CONTACT_ENABLED" == 1 ]]; then
  echo "Contact file: $CONTACT_FILE"
  echo "Contact thresholds: object=1.0N terrain=1.0N"
  echo "Contact rewards: correctness=0.1 mismatch=0.0"
fi
if [[ "$RANDOMIZATION_MODE" == robot_init || "$RANDOMIZATION_MODE" == both ]]; then
  echo "Robot root position Gaussian std/limit: $ROBOT_POSITION_NOISE / $ROBOT_POSITION_NOISE_LIMIT"
  echo "Robot yaw Gaussian std/limit: $ROBOT_ROTATION_NOISE / $ROBOT_ROTATION_NOISE_LIMIT"
fi

cmd=( "$PYTHON" -m ohm.rl.train_agent \
  exp:g1-29dof-wbt \
  logger:"$LOGGER_PRESET" \
  simulator.config.viewer.camera:fixed-camera-config \
  "$RANDOMIZATION_PRESET" \
  algo:ppo \
  --command.setup-terms.motion-command.params.motion-config.motion-file "$MOTION_FILE" \
  --robot.asset.urdf-file g1/main_mesh_collision_halfspherehand.urdf \
  --env-class ohm.rl.envs.wbt.wbt_manager_multi.WholeBodyTrackingManagerMulti \
  --command.setup-terms.motion-command.params.motion-config.motion-files "$motion_files_literal" \
  --command.setup-terms.motion-command.params.motion-config.contact-files "$contact_files_literal" \
  --algo.config.num-learning-iterations "$MAX_ITERATIONS" \
  --reward.terms.undesired-contacts.weight "$UNDESIRED_CONTACT_WEIGHT" \
  --logger.video.record-env-id "$VIDEO_RECORD_ENV_ID" \
  --logger.video.camera.offset "[$VIDEO_CAMERA_OFFSET]" \
  --logger.video.camera.target-offset "[$VIDEO_CAMERA_TARGET_OFFSET]" \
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
)
if ((DRY_RUN)); then printf "%q " "${cmd[@]}"; printf "\n"; else exec "${cmd[@]}"; fi
