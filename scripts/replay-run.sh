#!/bin/bash
set -euo pipefail
[ $# -eq 2 ] || { echo "usage: replay-run.sh <source-run> <new-run>" >&2; exit 2; }
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SOURCE="$(cd "$1" && pwd)"
[ ! -e "$2" ] || { echo "replay-run: $2 exists; give a new run directory" >&2; exit 2; }
mkdir -p "$2"; NEW="$(cd "$2" && pwd)"
cd "$ROOT"
unset FINCH_MEMORY_EMBED_FALLBACK_CMD
TOOL="python3 $ROOT/bench/tools/finch_memory_case_replay.py"
INDEX="$NEW/replay_index.json"
$TOOL index "$SOURCE" "$INDEX"
RESOLVER="$TOOL answer $(printf %q "$INDEX")"
PREPARE_ARGS="$($TOOL prepare-args "$SOURCE" "$RESOLVER")"
eval "PREPARE=($PREPARE_ARGS)"
B="$ROOT/target/release/finch-memory-bench"
"$B" prepare --run-dir "$NEW" "${PREPARE[@]}"
"$B" retrieve --run-dir "$NEW"
$TOOL compare "$SOURCE" "$NEW"
