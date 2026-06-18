#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" >/dev/null && pwd)"
PROJECT_ROOT="$(cd -- "$SCRIPT_DIR/../.." >/dev/null && pwd)"
cd "$PROJECT_ROOT"

EPISODE="${EPISODE:-data/mocap/rollout/data.tar}"
ROBOT_URDF="${ROBOT_URDF:-assets/robots/g1/g1_29dof.urdf}"
FPS="${FPS:-50}"

python -m ohm.collect.Viser_visualize_data "$EPISODE" --robot-urdf "$ROBOT_URDF" --fps "$FPS"
