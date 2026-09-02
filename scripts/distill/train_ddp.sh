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
  conda activate hssim
fi

NUM_GPUS="${NUM_GPUS:-1}"
MIXED_PRECISION="${MIXED_PRECISION:-no}"
CONFIG_NAME="${CONFIG_NAME:-train_ohm_dp3}"
WANDB_MODE="${WANDB_MODE:-online}"
WANDB_PROJECT="${WANDB_PROJECT:-ohm_dp3}"
WANDB_GROUP="${WANDB_GROUP:-ohm_dp3_distill}"
WANDB_NAME="${WANDB_NAME:-}"
WANDB_MESSAGE="${WANDB_MESSAGE:-}"
USE_DELTA_ACTION="${USE_DELTA_ACTION:-False}"
USE_DEPTH="${USE_DEPTH:-False}"
DEPTH_SOURCE="${DEPTH_SOURCE:-noised}"
WITH_BASE="${WITH_BASE:-True}"
RELATIVE_POSE_TO_BASE="${RELATIVE_POSE_TO_BASE:-True}"
PC_FRAME="${PC_FRAME:-cam}"
POINTCLOUD_ENCODER="${POINTCLOUD_ENCODER:-dp3}"
SHARE_ENCODER="${SHARE_ENCODER:-False}"
USE_D435_CAMERA="${USE_D435_CAMERA:-False}"

case "${USE_DELTA_ACTION,,}" in
  true|1|yes|y)
    USE_DELTA_ACTION_HYDRA=true
    DEFAULT_DATASET_NAME=sub3_largebox_003_w_hands_contact_traj_dr_delta
    ;;
  false|0|no|n)
    USE_DELTA_ACTION_HYDRA=false
    DEFAULT_DATASET_NAME=sub3_largebox_003_w_hands_contact_traj_dr
    ;;
  *) echo "USE_DELTA_ACTION must be true/false or 1/0" >&2; exit 2 ;;
esac
case "${USE_DEPTH,,}" in
  true|1|yes|y|on) USE_DEPTH_HYDRA=true; DEPTH_SUFFIX=_depth ;;
  false|0|no|n|off) USE_DEPTH_HYDRA=false; DEPTH_SUFFIX= ;;
  *) echo "USE_DEPTH must be true/false or 1/0" >&2; exit 2 ;;
esac
case "${DEPTH_SOURCE,,}" in
  raw|noised) DEPTH_SOURCE_HYDRA="${DEPTH_SOURCE,,}" ;;
  *) echo "DEPTH_SOURCE must be raw or noised" >&2; exit 2 ;;
esac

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
DEFAULT_DATASET_NAME="${DEFAULT_DATASET_NAME}${DEPTH_SUFFIX}"
DATASET_NAME="${DATASET_NAME:-$DEFAULT_DATASET_NAME}"
export OHM_DP3_DATA="${OHM_DP3_DATA:-$PROJECT_ROOT/data/collect/processed/$DATASET_NAME/data.tar}"
export OHM_DP3_CACHE="${OHM_DP3_CACHE:-$PROJECT_ROOT/data/collect/processed/.ohm_dp3_cache_${DATASET_NAME}}"

echo "Dataset name: $DATASET_NAME"
echo "OHM DP3 data: $OHM_DP3_DATA"
echo "Use delta action: $USE_DELTA_ACTION_HYDRA"
echo "Use depth observation: $USE_DEPTH_HYDRA"
echo "Depth source / compact input: $DEPTH_SOURCE_HYDRA / 1x18x32"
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
  "task.use_depth=$USE_DEPTH_HYDRA"
  "task.depth_source=$DEPTH_SOURCE_HYDRA"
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

accelerate launch "${launch_args[@]}" scripts/distill/train.py \
  --config-name "$CONFIG_NAME" \
  "${hydra_args[@]}" \
  "$@"
