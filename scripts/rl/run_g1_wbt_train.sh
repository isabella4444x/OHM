#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" >/dev/null && pwd)"
PROJECT_ROOT="$(cd -- "$SCRIPT_DIR/../.." >/dev/null && pwd)"
cd "$PROJECT_ROOT"

# Train one G1 WBT expert over every compatible .npz in MOTION_DIR.
MOTION_DIR="${MOTION_DIR:-data/retarget_data/wbt/g1/general}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"

python -m ohm.rl.train_agent \
  exp:g1-29dof-wbt \
  logger:wandb \
  --command.setup-terms.motion-command.params.motion-config.motion-dir="$MOTION_DIR" \
  --command.setup-terms.motion-command.params.motion-config.motion-file=""

# Evaluation example:
# python -m ohm.rl.eval_agent --checkpoint checkpoints/model.pt
