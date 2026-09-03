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

DATASET_NAME="${DATASET_NAME:-sub7_8_largebox_10trajs_multi_w_hands_contact_traj_dr_dynamics_d435_213x120_norm2m_depth}"
# DATASET_NAME="${DATASET_NAME:-sub3_largebox_003_004_005_multi_w_hands_contact_traj_dr_dynamics}"
EPISODE="${EPISODE:-data/collect/processed/$DATASET_NAME/data.tar}"
TRAJ_ID="${TRAJ_ID:-${TRAJECTORY:-0}}"
[[ "$TRAJ_ID" =~ ^[0-9]+$ ]] || { echo "TRAJ_ID must be a non-negative integer" >&2; exit 2; }

selected="$(python "$SCRIPT_DIR/multi_dataset_info.py" "$EPISODE" \
  --anonymous --trajectory-index "$TRAJ_ID")"
echo "Visualizing mixed processed trajectories"
echo "Data: $EPISODE"
echo "Selected: $selected"

export DATASET_NAME EPISODE
exec bash "$SCRIPT_DIR/run_visualize_distill_data.sh" --trajectory "$TRAJ_ID" "$@"
