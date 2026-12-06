#!/usr/bin/env bash
# spec-identity-ab.sh — speculative decoding must not change the tokens.
#
# Runs the code-edit benchmark under SONICBOOM_SPEC=off and SONICBOOM_SPEC=auto
# for a model (or all three test models) and requires every turn's token hash
# to agree between the two arms. This is the token-identity half of the
# numerics-release rule in docs/tuning.md: the spec probe and the length policy
# pick a path from measured time, so the tokens must be identical whatever
# path they pick.
#
#   tools/spec-identity-ab.sh [--reps N] [--data DIR] [CONFIG...]
#
# CONFIG is one of:
#   gemma4   $SONICBOOM_GEMMA_GGUF  (default: gemma-4-E4B-it-Q5_K_M.gguf)
#   qwen7b   $SONICBOOM_QWEN_GGUF   (default: qwen2.5-7b-instruct-1m-q4_k_m.gguf)
#   qwen36   $SONICBOOM_QWEN36_GGUF (default: Qwen3.6-35B-A3B-Q4_K_M.gguf)
#
# The archive of a run is kept under ${SPEC_IDENTITY_WORK:-/tmp/spec-identity}.
# Holds /tmp/sb-bench.lock: every arm is a measured GPU run.
set -uo pipefail

ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
MODELS=${SONICBOOM_MODELS_DIR:-$HOME/Project/SonicBoom-models}
BUILD=${SONICBOOM_BUILD_DIR:-$ROOT/build}
BENCH=$BUILD/tools/bench/codeedit_bench
DATA=$ROOT/tools/bench/codeedit
WORK=${SPEC_IDENTITY_WORK:-/tmp/spec-identity}
LOCK=/tmp/sb-bench.lock
REPS=1

config_path() {
  case "$1" in
    gemma4) echo "${SONICBOOM_GEMMA_GGUF:-$MODELS/gemma-4-E4B-it-Q5_K_M.gguf}" ;;
    qwen7b) echo "${SONICBOOM_QWEN_GGUF:-$MODELS/qwen2.5-7b-instruct-1m-q4_k_m.gguf}" ;;
    qwen36) echo "${SONICBOOM_QWEN36_GGUF:-$MODELS/Qwen3.6-35B-A3B-Q4_K_M.gguf}" ;;
    *) echo "unknown config: $1 (use gemma4, qwen7b or qwen36)" >&2; return 1 ;;
  esac
}

one() { # CONFIG MODEL
  local cfg=$1 model=$2
  local off=$WORK/$cfg-off.log auto=$WORK/$cfg-auto.log
  echo "== $cfg"
  SONICBOOM_SPEC=off "$BENCH" --model "$model" --data "$DATA" \
      --reps "$REPS" >"$off" 2>&1 || { echo "  off run failed ($off)"; return 1; }
  SONICBOOM_SPEC=auto "$BENCH" --model "$model" --data "$DATA" \
      --reps "$REPS" >"$auto" 2>&1 || { echo "  auto run failed ($auto)"; return 1; }
  sed -nE 's/^turn=([0-9]+) .*hash=([0-9a-f]+).*/\1 \2/p' "$off"  | sort -u >"$WORK/$cfg-hash-off"
  sed -nE 's/^turn=([0-9]+) .*hash=([0-9a-f]+).*/\1 \2/p' "$auto" | sort -u >"$WORK/$cfg-hash-auto"
  if [ ! -s "$WORK/$cfg-hash-off" ]; then
    echo "  FAIL: no turn hashes in the off arm ($off)"
    return 1
  fi
  if ! cmp -s "$WORK/$cfg-hash-off" "$WORK/$cfg-hash-auto"; then
    echo "  FAIL: off/auto turn hashes differ"
    diff -u "$WORK/$cfg-hash-off" "$WORK/$cfg-hash-auto" | head -20 | sed 's/^/    /'
    return 1
  fi
  echo "  PASS: $(wc -l <"$WORK/$cfg-hash-off") turns identical"
}

main() {
  local -a cfgs=()
  while [ $# -gt 0 ]; do
    case "$1" in
      --reps) REPS=${2:?--reps needs N}; shift 2 ;;
      --data) DATA=${2:?--data needs DIR}; shift 2 ;;
      -h|--help) sed -n '2,23p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
      -*) echo "unknown argument: $1" >&2; exit 2 ;;
      *) cfgs+=("$1"); shift ;;
    esac
  done
  [ ${#cfgs[@]} -gt 0 ] || cfgs=(gemma4 qwen7b qwen36)
  [ -x "$BENCH" ] || { echo "missing $BENCH" >&2; exit 1; }
  mkdir -p "$WORK"
  exec 9>"$LOCK"
  flock 9
  local rc=0 cfg model
  for cfg in "${cfgs[@]}"; do
    model=$(config_path "$cfg") || { rc=1; continue; }
    if [ ! -f "$model" ]; then echo "== $cfg: missing $model"; rc=1; continue; fi
    one "$cfg" "$model" || rc=1
  done
  [ $rc = 0 ] && echo "spec-identity-ab: PASS" || echo "spec-identity-ab: FAIL"
  return $rc
}

main "$@"
