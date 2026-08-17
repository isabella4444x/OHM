#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" >/dev/null && pwd)"
PROJECT_ROOT="$(cd -- "$SCRIPT_DIR/../.." >/dev/null && pwd)"
echo "[DEPRECATED] Use scripts/distill/run_eval_distill_multi.sh (student-only)." >&2
exec "$PROJECT_ROOT/scripts/distill/run_eval_distill_multi.sh" "$@"
