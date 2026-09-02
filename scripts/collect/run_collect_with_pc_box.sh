#!/usr/bin/env bash
set -euo pipefail

# Compatibility entry point. The maintained implementation is
# run_collect_with_pc.sh; new callers should invoke it directly.
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" >/dev/null && pwd)"
exec bash "$SCRIPT_DIR/run_collect_with_pc.sh" "$@"
