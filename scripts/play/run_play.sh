#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" >/dev/null && pwd)"
PROJECT_ROOT="$(cd -- "$SCRIPT_DIR/../.." >/dev/null && pwd)"
cd "$PROJECT_ROOT"

# Default example: play an exported G1 WBT policy through the deployment runtime.
MODEL_PATH="${MODEL_PATH:-checkpoints/exported/g1_wbt.onnx}"

python -m ohm.play.run_policy \
  inference:g1-29dof-wbt \
  --task.model-path "$MODEL_PATH" \
  --secondary none
