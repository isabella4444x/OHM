#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" >/dev/null && pwd)"
export CONTACT_ENABLED=True
export RANDOMIZATION_MODE=none
export TRAINING_NAME="${TRAINING_NAME:-g1_29dof_wbt_woodchair_interaction_contact}"
exec bash "$SCRIPT_DIR/run_train_variant.sh" "$@"
