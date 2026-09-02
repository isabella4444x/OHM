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

DATASET_NAME="${DATASET_NAME:-sub7_8_largebox_10trajs_multi_w_hands_contact_traj_dr_dynamics_d435}"
INPUT_DIR="${INPUT_DIR:-data/collect/raw/$DATASET_NAME}"
OUTPUT_DATASET_NAME="${OUTPUT_DATASET_NAME:-$DATASET_NAME}"
USE_DELTA_ACTION="${USE_DELTA_ACTION:-False}"
USE_DEPTH="${USE_DEPTH:-False}"
PC_FRAME="${PC_FRAME:-cam}"
DEPTH_SOURCE="${DEPTH_SOURCE:-noised}"
case "${USE_DELTA_ACTION,,}" in
  true|1|yes|y) ACTION_SUFFIX="_delta" ;;
  false|0|no|n) ACTION_SUFFIX="" ;;
  *) echo "USE_DELTA_ACTION must be true/false or 1/0" >&2; exit 2 ;;
esac
case "${USE_DEPTH,,}" in
  true|1|yes|y|on) DEPTH_SUFFIX="_depth" ;;
  false|0|no|n|off) DEPTH_SUFFIX="" ;;
  *) echo "USE_DEPTH must be true/false or 1/0" >&2; exit 2 ;;
esac
DEFAULT_OUTPUT="data/collect/processed/${OUTPUT_DATASET_NAME}${ACTION_SUFFIX}${DEPTH_SUFFIX}/data.tar"
OUTPUT="${OUTPUT:-${OUTPUT_DIR:-$DEFAULT_OUTPUT}}"

echo "Validating traj_id-only raw trajectories..."
python "$SCRIPT_DIR/multi_dataset_info.py" "$INPUT_DIR" --anonymous --quiet
echo "Processing multi-sequence distillation data..."
echo "Input: $INPUT_DIR"
echo "Output: $OUTPUT"
echo "Trajectory identity: traj_id only"

export DATASET_NAME INPUT_DIR OUTPUT_DATASET_NAME OUTPUT USE_DELTA_ACTION USE_DEPTH PC_FRAME DEPTH_SOURCE
export ANONYMIZE_SOURCE_ROUTING=True
bash "$SCRIPT_DIR/run_process_distill_data.sh"

echo "Validating processed traj_id-only dataset..."
python "$SCRIPT_DIR/multi_dataset_info.py" "$OUTPUT" --anonymous
