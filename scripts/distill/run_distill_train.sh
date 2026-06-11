#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" >/dev/null && pwd)"
PROJECT_ROOT="$(cd -- "$SCRIPT_DIR/../.." >/dev/null && pwd)"
cd "$PROJECT_ROOT"

# Train the baseline student from collected expert rollout episodes.
DATA_DIR="${DATA_DIR:-data/distill/g1}"
OUTPUT="${OUTPUT:-checkpoints/distill/g1_student.pt}"
DEVICE="${DEVICE:-cuda}"

python -m ohm.distill.train_cli "$DATA_DIR" \
  --output "$OUTPUT" \
  --horizon 16 \
  --epochs 100 \
  --batch-size 256 \
  --learning-rate 3e-4 \
  --device "$DEVICE"
