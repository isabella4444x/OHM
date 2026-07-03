#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" >/dev/null && pwd)"
export CONTACT_ENABLED=False
export RANDOMIZATION_MODE="${RANDOMIZATION_MODE:-both}"
export TRAINING_NAME="${TRAINING_NAME:-g1_29dof_wbt_woodchair_interaction_dr_${RANDOMIZATION_MODE}}"
exec bash "$SCRIPT_DIR/run_train_variant.sh" "$@"
