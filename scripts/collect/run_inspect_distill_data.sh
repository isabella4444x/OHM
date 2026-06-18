#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" >/dev/null && pwd)"
PROJECT_ROOT="$(cd -- "$SCRIPT_DIR/../.." >/dev/null && pwd)"
cd "$PROJECT_ROOT"

INPUT="${INPUT:-data/mocap/rollout}"
TRAJECTORY_INDEX="${TRAJECTORY_INDEX:-0}"

python -m ohm.collect.inspect "$INPUT" --trajectory-index "$TRAJECTORY_INDEX"
