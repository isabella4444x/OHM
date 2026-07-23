#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" >/dev/null && pwd)"
PROJECT_ROOT="$(cd -- "$SCRIPT_DIR/../.." >/dev/null && pwd)"
cd "$PROJECT_ROOT"

if [[ -f "$HOME/.holosoma_deps/miniconda3/etc/profile.d/conda.sh" ]]; then
  source "$HOME/.holosoma_deps/miniconda3/etc/profile.d/conda.sh"
  conda activate hssim
fi

USE_DELTA_ACTION="${USE_DELTA_ACTION:-False}"
case "${USE_DELTA_ACTION,,}" in
  true|1|yes|y)
    DEFAULT_DATASET_NAME=V2_sub3_largebox_003_w_hands_contact_dr_delta
    DELTA_ACTION_FLAG=--use-delta-action
    ;;
  false|0|no|n)
    DEFAULT_DATASET_NAME=V2_sub3_largebox_003_w_hands_contact_dr
    DELTA_ACTION_FLAG=--no-use-delta-action
    ;;
  *) echo "USE_DELTA_ACTION must be true/false or 1/0" >&2; exit 2 ;;
esac
DATASET_NAME="${DATASET_NAME:-$DEFAULT_DATASET_NAME}"
INPUT="${INPUT:-data/collect/processed/$DATASET_NAME/data.tar}"
SAMPLE_IDX="${SAMPLE_IDX:-0}"
FPS="${FPS:-30}"

[[ -f "$INPUT" ]] || { echo "Missing processed data: $INPUT" >&2; exit 1; }

echo "Visualizing OHM processed distill data..."
echo "Data: $INPUT"
echo "Action mode: $([[ "$DELTA_ACTION_FLAG" == --use-delta-action ]] && echo joint_position_delta_action || echo absolute_action)"

python scripts/distill/visualize_distill_data.py \
  --input "$INPUT" --sample-idx "$SAMPLE_IDX" --fps "$FPS" \
  "$DELTA_ACTION_FLAG" "$@"
