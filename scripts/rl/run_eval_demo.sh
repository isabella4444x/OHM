#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" >/dev/null && pwd)"
PROJECT_ROOT="$(cd -- "$SCRIPT_DIR/../.." >/dev/null && pwd)"
cd "$PROJECT_ROOT"

# Evaluate a training checkpoint inside the RL simulator and report rollout metrics.
CHECKPOINT="${CHECKPOINT:-logs/rl/largebox/model_12000.pt}"
MOTION_FILE="${MOTION_FILE:-data/retargeting/converted_res/object_interaction/sub3_largebox_003_mj_w_obj.npz}"
NUM_ENVS="${NUM_ENVS:-4}"
MAX_EVAL_STEPS="${MAX_EVAL_STEPS:-2000}"
HEADLESS="${HEADLESS:-False}"

python -m ohm.rl.eval_agent \
  --checkpoint "$CHECKPOINT" \
  --training.headless="$HEADLESS" \
  --training.num-envs="$NUM_ENVS" \
  --training.max-eval-steps="$MAX_EVAL_STEPS" \
  --command.setup-terms.motion-command.params.motion-config.motion-file="$MOTION_FILE" \
  "$@"
