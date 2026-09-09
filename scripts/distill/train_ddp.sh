#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" >/dev/null && pwd)"
PROJECT_ROOT="$(cd -- "$SCRIPT_DIR/../.." >/dev/null && pwd)"
cd "$PROJECT_ROOT"

# The mmap-backed processed dataset keeps one descriptor per episode field.
# Multi-sequence datasets can exceed the shell default (usually 1024).
OPEN_FILE_LIMIT="${OPEN_FILE_LIMIT:-65536}"
ulimit -Sn "$OPEN_FILE_LIMIT"

if [[ -f "$HOME/.holosoma_deps/miniconda3/etc/profile.d/conda.sh" ]]; then
  source "$HOME/.holosoma_deps/miniconda3/etc/profile.d/conda.sh"
  export NVCC_PREPEND_FLAGS="${NVCC_PREPEND_FLAGS:-}"
  conda activate hssim
fi

NUM_GPUS="${NUM_GPUS:-1}"
MIXED_PRECISION="${MIXED_PRECISION:-no}"
# Select the config manually; USE_PC/USE_DEPTH never switch it.
CONFIG_NAME="${CONFIG_NAME:-train_ohm_dp3_joint_relative}"
# Explicitly set these only when resuming a matching experiment.
RESUME_DIR="${RESUME_DIR:-}"
WANDB_RUN_ID="${WANDB_RUN_ID:-}"
WANDB_MODE="${WANDB_MODE:-online}"
WANDB_PROJECT="${WANDB_PROJECT:-ohm_dp3}"
WANDB_GROUP="${WANDB_GROUP:-ohm_dp3_distill}"
WANDB_NAME="${WANDB_NAME:-}"
WANDB_MESSAGE="${WANDB_MESSAGE:-}"
USE_DELTA_ACTION="${USE_DELTA_ACTION:-False}"
USE_PC="${USE_PC:-True}"
USE_DEPTH="${USE_DEPTH:-False}"
USE_SYNTHETIC_ROBOT_POINTCLOUD="${USE_SYNTHETIC_ROBOT_POINTCLOUD:-False}"
DEPTH_SOURCE="${DEPTH_SOURCE:-noised}"
DEPTH_NORMALIZATION_MAX_M="${DEPTH_NORMALIZATION_MAX_M:-2.0}"
WITH_BASE="${WITH_BASE:-True}"
RELATIVE_POSE_TO_BASE="${RELATIVE_POSE_TO_BASE:-True}"
PC_FRAME="${PC_FRAME:-cam}"
POINTCLOUD_ENCODER="${POINTCLOUD_ENCODER:-dp3}"
SHARE_ENCODER="${SHARE_ENCODER:-False}"
USE_D435_CAMERA="${USE_D435_CAMERA:-True}"

case "${USE_DELTA_ACTION,,}" in
  true|1|yes|y)
    USE_DELTA_ACTION_HYDRA=true
    DEFAULT_DATASET_NAME=sub7_8_largebox_torso_0904_depth_joints_delta
    ;;
  false|0|no|n)
    USE_DELTA_ACTION_HYDRA=false
    DEFAULT_DATASET_NAME=sub7_8_largebox_torso_0904_depth_joints
    ;;
  *) echo "USE_DELTA_ACTION must be true/false or 1/0" >&2; exit 2 ;;
esac
case "${USE_DEPTH,,}" in
  true|1|yes|y|on) USE_DEPTH_HYDRA=true ;;
  false|0|no|n|off) USE_DEPTH_HYDRA=false ;;
  *) echo "USE_DEPTH must be true/false or 1/0" >&2; exit 2 ;;
esac
case "${USE_PC,,}" in
  true|1|yes|y|on) USE_PC_HYDRA=true ;;
  false|0|no|n|off) USE_PC_HYDRA=false ;;
  *) echo "USE_PC must be true/false or 1/0" >&2; exit 2 ;;
esac
case "${USE_SYNTHETIC_ROBOT_POINTCLOUD,,}" in
  true|1|yes|y|on) USE_SYNTHETIC_ROBOT_POINTCLOUD_HYDRA=true ;;
  false|0|no|n|off) USE_SYNTHETIC_ROBOT_POINTCLOUD_HYDRA=false ;;
  *) echo "USE_SYNTHETIC_ROBOT_POINTCLOUD must be true/false or 1/0" >&2; exit 2 ;;
esac
if [[ "$USE_PC_HYDRA" != true && "$USE_DEPTH_HYDRA" != true ]]; then
  echo "At least one visual observation must be enabled: USE_PC=True and/or USE_DEPTH=True" >&2
  exit 2
fi
if [[ "$USE_PC_HYDRA" != true && "$USE_SYNTHETIC_ROBOT_POINTCLOUD_HYDRA" == true ]]; then
  echo "USE_SYNTHETIC_ROBOT_POINTCLOUD=True requires USE_PC=True" >&2
  exit 2
fi
case "${DEPTH_SOURCE,,}" in
  raw|noised) DEPTH_SOURCE_HYDRA="${DEPTH_SOURCE,,}" ;;
  *) echo "DEPTH_SOURCE must be raw or noised" >&2; exit 2 ;;
esac
python - "$DEPTH_NORMALIZATION_MAX_M" <<'PY'
import math
import sys

try:
    value = float(sys.argv[1])
except ValueError as exc:
    raise SystemExit("DEPTH_NORMALIZATION_MAX_M must be a positive number") from exc
if not math.isfinite(value) or value <= 0:
    raise SystemExit("DEPTH_NORMALIZATION_MAX_M must be a positive number")
PY

case "${WITH_BASE,,}" in
  true|1|yes|y|on) WITH_BASE_HYDRA=true ;;
  false|0|no|n|off) WITH_BASE_HYDRA=false ;;
  *) echo "WITH_BASE must be true/false or 1/0" >&2; exit 2 ;;
esac
case "${RELATIVE_POSE_TO_BASE,,}" in
  true|1|yes|y|on) RELATIVE_POSE_TO_BASE_HYDRA=true ;;
  false|0|no|n|off) RELATIVE_POSE_TO_BASE_HYDRA=false ;;
  *) echo "RELATIVE_POSE_TO_BASE must be true/false or 1/0" >&2; exit 2 ;;
esac
case "${PC_FRAME,,}" in
  cam) PC_FRAME_HYDRA=cam ;;
  base) PC_FRAME_HYDRA=base ;;
  *) echo "PC_FRAME must be cam or base" >&2; exit 2 ;;
esac
case "${POINTCLOUD_ENCODER,,}" in
  dp3|dp3_large|dgcnn|pointnet2|pointnet2_ssg_cuda)
    POINTCLOUD_ENCODER_HYDRA="${POINTCLOUD_ENCODER,,}"
    ;;
  *)
    echo "POINTCLOUD_ENCODER must be dp3, dp3_large, dgcnn, pointnet2, or pointnet2_ssg_cuda" >&2
    exit 2
    ;;
esac
case "${SHARE_ENCODER,,}" in
  true|1|yes|y|on) SHARE_ENCODER_HYDRA=true ;;
  false|0|no|n|off) SHARE_ENCODER_HYDRA=false ;;
  *) echo "SHARE_ENCODER must be true/false or 1/0" >&2; exit 2 ;;
esac
case "${USE_D435_CAMERA,,}" in
  true|1|yes|y|on) USE_D435_CAMERA_HYDRA=true ;;
  false|0|no|n|off) USE_D435_CAMERA_HYDRA=false ;;
  *) echo "USE_D435_CAMERA must be true/false or 1/0" >&2; exit 2 ;;
esac
if [[ "$RELATIVE_POSE_TO_BASE_HYDRA" == true && "$WITH_BASE_HYDRA" != true ]]; then
  echo "RELATIVE_POSE_TO_BASE=True requires WITH_BASE=True" >&2
  exit 2
fi
# This processed tar already contains PC and depth. Selecting model inputs
# must not rename it or append another '_depth' suffix.
DATASET_NAME="${DATASET_NAME:-sub7_8_largebox_torso_0904_depth_joints}"
export OHM_DP3_DATA="${OHM_DP3_DATA:-$PROJECT_ROOT/data/collect/processed/$DATASET_NAME/data.tar}"
export OHM_DP3_CACHE="${OHM_DP3_CACHE:-$PROJECT_ROOT/data/collect/processed/.ohm_dp3_cache_${DATASET_NAME}}"

# Fail before model/GPU initialization, with the original data-path error.
python - "$OHM_DP3_DATA" <<'PY'
import glob
import os
import sys

pattern = os.path.expanduser(sys.argv[1])
if not any(os.path.isfile(path) for path in glob.glob(pattern)):
    raise SystemExit(
        f"No processed data tar matched: {pattern}\n"
        "Set DATASET_NAME or OHM_DP3_DATA to an existing processed dataset. "
        "USE_PC/USE_DEPTH select inputs from that same tar."
    )
PY

echo "Dataset name: $DATASET_NAME"
echo "OHM DP3 data: $OHM_DP3_DATA"
echo "Use delta action: $USE_DELTA_ACTION_HYDRA"
echo "Use observation PC / depth: $USE_PC_HYDRA / $USE_DEPTH_HYDRA"
echo "Use synthetic robot PC: $USE_SYNTHETIC_ROBOT_POINTCLOUD_HYDRA"
echo "Use depth observation: $USE_DEPTH_HYDRA"
echo "Depth source / frame / normalization / compact input: $DEPTH_SOURCE_HYDRA / ego_camera_projective_x_forward / ${DEPTH_NORMALIZATION_MAX_M}m / 1x18x32"
echo "With base / relative endpoint poses: $WITH_BASE_HYDRA / $RELATIVE_POSE_TO_BASE_HYDRA"
echo "Shared observation/synthetic/condition PC frame: $PC_FRAME_HYDRA"
echo "Point-cloud encoder / shared weights: $POINTCLOUD_ENCODER_HYDRA / $SHARE_ENCODER_HYDRA"
echo "D435 camera data/deployment profile: $USE_D435_CAMERA_HYDRA"
echo "GPUs: $NUM_GPUS; mixed precision: $MIXED_PRECISION; config: $CONFIG_NAME"
echo "W&B: mode=$WANDB_MODE project=$WANDB_PROJECT group=$WANDB_GROUP name=${WANDB_NAME:-<config-default>} message=${WANDB_MESSAGE:-<empty>}"

launch_args=(--num_processes "$NUM_GPUS" --num_machines 1 --mixed_precision "$MIXED_PRECISION" --dynamo_backend no)
if (( NUM_GPUS > 1 )); then
  launch_args+=(--multi_gpu)
fi

hydra_args=(
  "logging.mode=$WANDB_MODE"
  "logging.project=$WANDB_PROJECT"
  "logging.group=$WANDB_GROUP"
  "message=$WANDB_MESSAGE"
  "use_delta_action=$USE_DELTA_ACTION_HYDRA"
  "task.use_observation_pointcloud=$USE_PC_HYDRA"
  "task.use_depth=$USE_DEPTH_HYDRA"
  "task.use_synthetic_robot_pointcloud=$USE_SYNTHETIC_ROBOT_POINTCLOUD_HYDRA"
  "task.depth_source=$DEPTH_SOURCE_HYDRA"
  "task.depth_normalization_max_m=$DEPTH_NORMALIZATION_MAX_M"
  "task.with_base=$WITH_BASE_HYDRA"
  "task.relative_pose_to_base=$RELATIVE_POSE_TO_BASE_HYDRA"
  "task.pc_frame=$PC_FRAME_HYDRA"
  "policy.encoder_type=$POINTCLOUD_ENCODER_HYDRA"
  "policy.share_encoder=$SHARE_ENCODER_HYDRA"
  "camera.use_d435_camera=$USE_D435_CAMERA_HYDRA"
)
if [[ -n "$WANDB_NAME" ]]; then
  hydra_args+=("logging.name=$WANDB_NAME")
fi

# Optional explicit overrides; no automatic CONFIG_NAME or layout selection.
if [[ -n "$RESUME_DIR" ]]; then
  hydra_args+=("training.resume=true" "hydra.run.dir=$RESUME_DIR"
    "logging.id=$WANDB_RUN_ID" "logging.resume=must"
    "logging.name=2026.09.08-17.07.02_train_ohm_dp3_joint_relative_ohm_processed_joints_")
fi

for option in USE_JOINTS_CONDITION USE_ACTUAL_CONDITION; do
  if [[ -n "${!option:-}" ]]; then
    case "${!option}" in
      [Tt]rue|true|1|yes|on) condition_value=true ;;
      [Ff]alse|false|0|no|off) condition_value=false ;;
      *) echo "$option must be true/false" >&2; exit 2 ;;
    esac
    hydra_args+=("++task.${option,,}=$condition_value")
  fi
done

accelerate launch "${launch_args[@]}" scripts/distill/train.py \
  --config-name "$CONFIG_NAME" \
  "${hydra_args[@]}" \
  "$@"
