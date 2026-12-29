#!/bin/bash
set -euo pipefail
NAME="$1"; SEED="${2:-}"; STAGES="${3:-prepare,retrieve,answer,judge}"
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
K="${FINCH_BENCH_KEEP_DIR:-$ROOT/target/keep}"
RUN="${FINCH_BENCH_RUNS_DIR:-$ROOT/target/bench-runs}/$NAME"; LOG="$RUN/arm.log"; WORK="$RUN/work"
cd "$ROOT"; export CARGO_TARGET_DIR="${CARGO_TARGET_DIR:-$ROOT/target}"
ENV_FILE="${FINCH_ENV_FILE:-$ROOT/.env}"
[ -f "$ENV_FILE" ] && { set -a; source "$ENV_FILE"; set +a; }
export FINCH_MEMORY_SELECTOR_FAST_PATH=0 FINCH_MEMORY_OPENAI_REASONING=medium
if [ -z "${SSL_CERT_FILE:-}" ]; then SSL_CERT_FILE="$(python3 -c 'import certifi; print(certifi.where())' 2>/dev/null || true)"; [ -n "$SSL_CERT_FILE" ] && export SSL_CERT_FILE; fi
ulimit -n 65536
mkdir -p "$RUN/caches"
if [ -n "$SEED" ] && [ ! -d "$RUN/caches/llm" ]; then
  cp -c -R "$ROOT/target/bench-runs/$SEED/caches/llm" "$RUN/caches/llm"
fi
B="$ROOT/target/release/finch-memory-bench"
CODEX="python3 bench/tools/finch_memory_codex_command.py"
log(){ echo "$(date -u +%Y-%m-%dT%H:%M:%SZ) $*" | tee -a "$LOG"; }
if [[ "$STAGES" == *prepare* ]]; then log "prepare"
FINCH_MEMORY_STREAM_WORKERS=${WORKERS:-6} "$B" prepare --run-dir "$RUN" --work-dir "$WORK" --benchmark meme \
  --input $K/bench-data/MEME/MEME-public/dataset/meme_filler32k.json \
  --embedding-cache $K/bench-caches/meme-filler32k-text-embedding-3-small-20260704-defaults.jsonl \
  --embedding-dim 256 --budgets 4096 --k 5 --scan-limit 1000 --write-policy raw-only \
  --extractor-command "$CODEX extractor --model gpt-5.6-luna --effort medium" \
  --state-selector-command "$CODEX state-selector --model gpt-5.6-luna --effort medium" ${LIMIT:+--limit $LIMIT} </dev/null >>"$LOG" 2>&1; fi
if [[ "$STAGES" == *retrieve* ]]; then log "retrieve"
FINCH_MEMORY_STREAM_WORKERS=${WORKERS:-6} "$B" retrieve --run-dir "$RUN" --work-dir "$WORK" </dev/null >>"$LOG" 2>&1; fi
if [[ "$STAGES" == *answer* ]]; then log "answer"
"$B" answer --run-dir "$RUN" --work-dir "$WORK" --answer-mode vector --answer-workers 4 \
  --reader-command "python3 bench/tools/finch_memory_meme_answer_official.py --model gpt-4.1-mini" </dev/null >>"$LOG" 2>&1; fi
if [[ "$STAGES" == *judge* ]]; then log "judge"
M=$K/bench-data/MEME/MEME-public
python3 bench/tools/finch_memory_meme_official.py export --run-dir "$RUN" --out-dir "$RUN/official" \
  --meme-public-dir $M --setting filler32k --mode vector --budget-tokens 4096 \
  --agent-model gpt-4.1-mini --agent-type finch ${LIMIT:+--allow-missing} >>"$LOG" 2>&1
(cd $M/code && python3 -m eval.judge -d "$RUN/official" -o "$RUN/official/judge") </dev/null >>"$LOG" 2>&1
python3 bench/tools/finch_memory_meme_official.py summarize --judge-dir "$RUN/official/judge" \
  --out "$RUN/official/summary.json" >>"$LOG" 2>&1; fi
log "done"
