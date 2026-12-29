#!/bin/bash
set -euo pipefail
NAME="$1"; LIMIT="${2:-}"; STAGES="${3:-prepare,retrieve}"
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
K="${FINCH_BENCH_KEEP_DIR:-$ROOT/target/keep}"
RUN="${FINCH_BENCH_RUNS_DIR:-$ROOT/target/bench-runs}/$NAME"; LOG="$RUN/arm.log"
VAULT="$K/bench-caches/meme-store3-llm-cache"
cd "$ROOT"; export CARGO_TARGET_DIR="${CARGO_TARGET_DIR:-$ROOT/target}"
ENV_FILE="${FINCH_ENV_FILE:-$ROOT/.env}"
[ -f "$ENV_FILE" ] && { set -a; source "$ENV_FILE"; set +a; }
export FINCH_MEMORY_SELECTOR_FAST_PATH=0
if [ -z "${SSL_CERT_FILE:-}" ]; then SSL_CERT_FILE="$(python3 -c 'import certifi; print(certifi.where())' 2>/dev/null || true)"; [ -n "$SSL_CERT_FILE" ] && export SSL_CERT_FILE; fi
mkdir -p "$RUN/caches"; [ -d "$RUN/caches/llm" ] || cp -c -R "$VAULT" "$RUN/caches/llm"
B="$ROOT/target/release/finch-memory-bench"
RESOLVER="python3 bench/tools/finch_memory_replay_resolver.py $RUN/caches/llm"
log(){ echo "$(date -u +%Y-%m-%dT%H:%M:%SZ) $*" | tee -a "$LOG"; }
LIM=(); [ -n "$LIMIT" ] && LIM=(--limit "$LIMIT")
if [[ "$STAGES" == *prepare* ]]; then log "prepare (limit=${LIMIT:-none})"
FINCH_MEMORY_STREAM_WORKERS=6 "$B" prepare --run-dir "$RUN" --benchmark meme \
  --input $K/bench-data/MEME/MEME-public/dataset/meme_filler32k.json \
  --embedding-cache $K/bench-caches/meme-filler32k-text-embedding-3-small-20260704-defaults.jsonl \
  --embedding-dim 256 --budgets 4096 --k 5 --scan-limit 1000 --write-policy raw-only \
  --extractor-command "$RESOLVER" --state-selector-command "$RESOLVER" ${LIM[@]+"${LIM[@]}"} >>"$LOG" 2>&1; fi
if [[ "$STAGES" == *retrieve* ]]; then log "retrieve"; FINCH_MEMORY_STREAM_WORKERS=6 "$B" retrieve --run-dir "$RUN" >>"$LOG" 2>&1; fi
if [[ "$STAGES" == *answer* ]]; then log "answer"; "$B" answer --run-dir "$RUN" --answer-mode vector --answer-workers 4 \
  --reader-command "python3 bench/tools/finch_memory_openai_command.py reader --model gpt-4.1-mini" >>"$LOG" 2>&1; fi
if [[ "$STAGES" == *judge* ]]; then log "judge"; "$B" judge --run-dir "$RUN" \
  --judge-command "python3 bench/tools/finch_memory_openai_command.py judge --model gpt-4o" >>"$LOG" 2>&1; fi
log "done"
