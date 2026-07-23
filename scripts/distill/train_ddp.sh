#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" >/dev/null && pwd)"
PROJECT_ROOT="$(cd -- "$SCRIPT_DIR/../.." >/dev/null && pwd)"
cd "$PROJECT_ROOT"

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
DATASET_NAME="${DATASET_NAME:-sub3_largebox_003_w_hands_contact_dr}"
export OHM_DP3_DATA="${OHM_DP3_DATA:-$PROJECT_ROOT/data/collect/processed/$DATASET_NAME/data.tar}"
export OHM_DP3_CACHE="${OHM_DP3_CACHE:-$PROJECT_ROOT/data/collect/processed/.ohm_dp3_cache_${DATASET_NAME}}"

echo "Dataset name: $DATASET_NAME"
echo "OHM DP3 data: $OHM_DP3_DATA"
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
)
if [[ -n "$WANDB_NAME" ]]; then
  hydra_args+=("logging.name=$WANDB_NAME")
fi

accelerate launch "${launch_args[@]}" scripts/distill/train.py \
  --config-name "$CONFIG_NAME" \
  "${hydra_args[@]}" \
  "$@"
