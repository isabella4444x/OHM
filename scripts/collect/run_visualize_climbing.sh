#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" >/dev/null && pwd)"
PROJECT_ROOT="$(cd -- "$SCRIPT_DIR/../.." >/dev/null && pwd)"
cd "$PROJECT_ROOT"

CLIMBING_GROUP="${CLIMBING_GROUP:-mocap_climb_seq_1_mj_w_c_random}"
DATASET_NAME="${DATASET_NAME:-climbing_${CLIMBING_GROUP}_pc}"
EPISODE="${EPISODE:-data/collect/processed/$DATASET_NAME/data.tar}"
TRAJ_ID="${TRAJ_ID:-${TRAJECTORY:-0}}"
ROBOT_URDF="${ROBOT_URDF:-assets/robots/g1/main_mesh_collision_halfspherehand_d435.urdf}"
FPS="${FPS:-50}"
PYTHON_BIN="${PYTHON_BIN:-${CONDA_ROOT:-$HOME/miniconda3}/envs/${CONDA_ENV_NAME:-hssim}/bin/python}"

[[ "$TRAJ_ID" =~ ^[0-9]+$ ]] || { echo "TRAJ_ID must be a non-negative integer" >&2; exit 2; }
[[ -f "$EPISODE" ]] || { echo "Missing processed data: $EPISODE" >&2; exit 1; }
[[ -f "$ROBOT_URDF" ]] || { echo "Missing robot URDF: $ROBOT_URDF" >&2; exit 1; }
[[ -x "$PYTHON_BIN" ]] || { echo "Missing Python: $PYTHON_BIN" >&2; exit 1; }
OBJECT_URDF="${OBJECT_URDF:-$("$PYTHON_BIN" - "$CLIMBING_GROUP" <<'PY'
import json, sys
from pathlib import Path
groups = json.loads(Path("scripts/dagger/expert_groups_all_climbing_V2.json").read_text())["groups"]
group = next((item for item in groups if item["name"] == sys.argv[1]), None)
if group is None:
    raise SystemExit(f"Unknown climbing group: {sys.argv[1]}")
print(group["object_urdf"])
PY
)}"
[[ -f "$OBJECT_URDF" ]] || { echo "Missing box URDF: $OBJECT_URDF" >&2; exit 1; }

selected="$("$PYTHON_BIN" "$SCRIPT_DIR/multi_dataset_info.py" "$EPISODE" \
  --anonymous --trajectory-index "$TRAJ_ID")"
echo "Visualizing climbing processed trajectories with Viser"
echo "Data: $EPISODE"
echo "Selected: $selected"
echo "Robot URDF: $ROBOT_URDF"
echo "Box URDF: $OBJECT_URDF"
echo "FPS: $FPS"

exec "$PYTHON_BIN" -m ohm.collect.Viser_visualize_data "$EPISODE" \
  --robot-urdf "$ROBOT_URDF" --object-urdf "$OBJECT_URDF" \
  --fps "$FPS" --trajectory "$TRAJ_ID" "$@"
