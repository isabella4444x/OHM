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

CHECKPOINT="${CHECKPOINT:-logs/dp3/2026.07.21/14.41.11_train_ohm_dp3_ohm_processed/checkpoints/epoch=0176-val_loss=0.005.ckpt}"
DATA="${DATA:-data/collect/processed/V2_sub3_largebox_003_w_hands_contact_dr/data.tar}"
EVAL_DUMP="${EVAL_DUMP:-logs/dp3/2026.07.21/14.41.11_train_ohm_dp3_ohm_processed/eval_rollout/distribution_samples.npz}"
OUTPUT_DIR="${OUTPUT_DIR:-logs/dp3/2026.07.21/14.41.11_train_ohm_dp3_ohm_processed/distribution_analysis}"
DEVICE="${DEVICE:-cuda:0}"
BATCH_SIZE="${BATCH_SIZE:-16}"
MAX_OFFLINE_SAMPLES="${MAX_OFFLINE_SAMPLES:-512}"
MAX_POINT_ROWS="${MAX_POINT_ROWS:-300000}"
SEED="${SEED:-42}"
NO_EMA="${NO_EMA:-False}"

for path in "$CHECKPOINT" "$DATA" "$EVAL_DUMP"; do
  [[ -f "$path" ]] || { echo "Missing required file: $path" >&2; exit 1; }
done

ARGS=(
  --checkpoint "$CHECKPOINT"
  --data "$DATA"
  --eval-dump "$EVAL_DUMP"
  --output-dir "$OUTPUT_DIR"
  --device "$DEVICE"
  --batch-size "$BATCH_SIZE"
  --max-offline-samples "$MAX_OFFLINE_SAMPLES"
  --max-point-rows "$MAX_POINT_ROWS"
  --seed "$SEED"
)
case "${NO_EMA,,}" in
  true|1|yes|y) ARGS+=(--no-ema) ;;
  false|0|no|n) ;;
  *) echo "NO_EMA must be true/false or 1/0" >&2; exit 2 ;;
esac

echo "Analyzing original OHM absolute-action DP3 distributions..."
echo "Checkpoint: $CHECKPOINT"
echo "Processed expert data: $DATA"
echo "Online eval dump: $EVAL_DUMP"
echo "Output: $OUTPUT_DIR"

python scripts/distill/analyze_dp3_distributions.py "${ARGS[@]}" "$@"
