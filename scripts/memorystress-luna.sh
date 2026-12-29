#!/bin/bash
set -euo pipefail
NAME="$1"; REASONING="${REASONING:-low}"
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
K="${FINCH_BENCH_KEEP_DIR:-$ROOT/target/keep}"
INPUT="${INPUT:-$K/bench-data/MemoryStress/data/memorystress_v1.json}"
EMBED_CACHE="${EMBED_CACHE:-$K/bench-caches/memorystress-v1-text-embedding-3-small.jsonl}"
RUN="${FINCH_BENCH_RUNS_DIR:-$ROOT/target/bench-runs}/$NAME"; LOG="$RUN/arm.log"; WORK="$RUN/work"
cd "$ROOT"; export CARGO_TARGET_DIR="${CARGO_TARGET_DIR:-$ROOT/target}"
ENV_FILE="${FINCH_ENV_FILE:-$ROOT/.env}"
[ -f "$ENV_FILE" ] && { set -a; source "$ENV_FILE"; set +a; }
export FINCH_MEMORY_SELECTOR_FAST_PATH=0 FINCH_MEMORY_OPENAI_REASONING="$REASONING" FINCH_MEMORY_SKIP_IDENTITY=1
export FINCH_MEMORY_EMBED_MODEL=text-embedding-3-small FINCH_MEMORY_EMBED_DIMENSIONS=1536
export FINCH_MEMORY_EMBED_FALLBACK_CMD="python3 $ROOT/bench/tools/finch_memory_embed_one.py"
export FINCH_MEMORY_EMBED_FALLBACK_APPEND="$RUN/embedding-fallback.jsonl"
if [ -z "${SSL_CERT_FILE:-}" ]; then SSL_CERT_FILE="$(python3 -c 'import certifi; print(certifi.where())' 2>/dev/null || true)"; [ -n "$SSL_CERT_FILE" ] && export SSL_CERT_FILE; fi
ulimit -n 65536
mkdir -p "$RUN"
B="$ROOT/target/release/finch-memory-bench"
LUNA="python3 bench/tools/finch_memory_openai_command.py"
log(){ echo "$(date -u +%Y-%m-%dT%H:%M:%SZ) $*" | tee -a "$LOG"; }
log "prepare"
"$B" prepare --run-dir "$RUN" --work-dir "$WORK" --benchmark memorystress \
  --input "$INPUT" \
  --embedding-cache "$EMBED_CACHE" \
  --embedding-dim 256 --budgets 4096 --k 5 --scan-limit 1000 --write-policy raw-only \
  --extractor-command "$LUNA extractor --model gpt-6-luna" \
  --state-selector-command "$LUNA state-selector --model gpt-6-luna" </dev/null >>"$LOG" 2>&1
log "retrieve"
"$B" retrieve --run-dir "$RUN" --work-dir "$WORK" </dev/null >>"$LOG" 2>&1
log "done"
