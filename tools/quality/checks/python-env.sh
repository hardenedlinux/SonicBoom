#!/usr/bin/env bash
# Static check over Python tests: any module that spawns a compiler must pass
# env=clean_env() to subprocess so sanitizer variables are not inherited by the
# child (see tools/quality/lib/check_python_env.py).

set -uo pipefail
# shellcheck source=../config.sh
source "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/config.sh"

CHECK=python-env

if ! boom_required_tools python3; then
  boom_record FAIL "$CHECK/toolchain" "python3 missing (see stderr)"
  exit 1
fi

log="$BOOM_LOG_DIR/python-env.log"
if python3 "$BOOM_Q_DIR/lib/check_python_env.py" --root "$BOOM_ROOT" \
     > "$log" 2>&1; then
  summary="$(grep -E '^summary ' "$log" | tail -1)"
  boom_record PASS "$CHECK/static" "${summary:-clean}"
  exit 0
fi
summary="$(grep -E '^summary ' "$log" | tail -1)"
boom_record FAIL "$CHECK/static" "see python-env.log${summary:+; $summary}"
exit 1
