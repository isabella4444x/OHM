#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" >/dev/null && pwd)"
PROJECT_ROOT="$(cd -- "$SCRIPT_DIR/../.." >/dev/null && pwd)"
cd "$PROJECT_ROOT"

CHECKPOINT="${CHECKPOINT:-checkpoints/model.pt}"
OUTPUT_DIR="${OUTPUT_DIR:-data/mocap/rollout_pc}"
TOTAL_STEPS="${TOTAL_STEPS:-10000}"
NUM_ENVS="${NUM_ENVS:-16}"
HEADLESS="${HEADLESS:-true}"

case "${HEADLESS,,}" in
  true|1) HEADLESS_TYRO=True; export HEADLESS=1 ;;
  false|0) HEADLESS_TYRO=False; export HEADLESS=0 ;;
  *) echo "HEADLESS must be true/false or 1/0" >&2; exit 2 ;;
esac

python -m ohm.collect.play_collect_data_with_pc \
  --checkpoint "$CHECKPOINT" \
  --collect.config.output-dir "$OUTPUT_DIR" \
  --collect.config.total-steps "$TOTAL_STEPS" \
  --training.num-envs "$NUM_ENVS" \
  --training.headless "$HEADLESS_TYRO" \
  --training.export-onnx False \
  "$@"
