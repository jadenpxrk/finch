#!/bin/bash
set -euo pipefail
MODEL="${MODEL:-gpt-5.6-luna}"; READER="${READER:-$MODEL}"
NAME="$1"; SEED="${2:-}"; STAGES="${3:-prepare,retrieve,answer,judge}"
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
K="${FINCH_BENCH_KEEP_DIR:-$ROOT/target/keep}"
RUN="${FINCH_BENCH_RUNS_DIR:-$ROOT/target/bench-runs}/$NAME"; LOG="$RUN/arm.log"; WORK="$RUN/work"
cd "$ROOT"; export CARGO_TARGET_DIR="${CARGO_TARGET_DIR:-$ROOT/target}"
ENV_FILE="${FINCH_ENV_FILE:-$ROOT/.env}"
[ -f "$ENV_FILE" ] && { set -a; source "$ENV_FILE"; set +a; }
export FINCH_MEMORY_SELECTOR_FAST_PATH=0 FINCH_MEMORY_OPENAI_REASONING="${REASONING:-medium}"
if [ -z "${SSL_CERT_FILE:-}" ]; then SSL_CERT_FILE="$(python3 -c 'import certifi; print(certifi.where())' 2>/dev/null || true)"; [ -n "$SSL_CERT_FILE" ] && export SSL_CERT_FILE; fi
ulimit -n 65536
mkdir -p "$RUN/caches"
if [ -n "$SEED" ] && [ ! -d "$RUN/caches/llm" ]; then
  cp -c -R "$ROOT/target/bench-runs/$SEED/caches/llm" "$RUN/caches/llm"
fi
B="${BENCH_BIN:-$ROOT/target/release/finch-memory-bench}"
LUNA="${BACKEND_CMD:-python3 bench/tools/finch_memory_openai_command.py}"
log(){ echo "$(date -u +%Y-%m-%dT%H:%M:%SZ) $*" | tee -a "$LOG"; }
if [[ "$STAGES" == *prepare* ]]; then log "prepare"
FINCH_MEMORY_STREAM_WORKERS=6 "$B" prepare --run-dir "$RUN" --work-dir "$WORK" --benchmark meme \
  --input ${INPUT:-$K/bench-data/MEME/MEME-public/dataset/meme_filler32k.json} \
  --embedding-cache ${EMBED_CACHE:-$K/bench-caches/meme-filler32k-text-embedding-3-small-20260704-defaults.jsonl} \
  --embedding-dim 256 --budgets 4096 --k 5 --scan-limit 1000 --write-policy raw-only \
  --extractor-command "$LUNA extractor --model $MODEL" \
  --state-selector-command "$LUNA state-selector --model $MODEL" ${LIMIT:+--limit $LIMIT} </dev/null >>"$LOG" 2>&1; fi
if [[ "$STAGES" == *retrieve* ]]; then log "retrieve"
FINCH_MEMORY_STREAM_WORKERS=6 "$B" retrieve --run-dir "$RUN" --work-dir "$WORK" </dev/null >>"$LOG" 2>&1; fi
if [[ "$STAGES" == *answer* ]]; then log "answer"
"$B" answer --run-dir "$RUN" --work-dir "$WORK" --answer-mode vector --answer-workers 4 \
  --reader-command "python3 bench/tools/finch_memory_meme_answer_official.py --model $READER" </dev/null >>"$LOG" 2>&1; fi
if [[ "$STAGES" == *judge* ]]; then log "judge"
M=$K/bench-data/MEME/MEME-public
python3 bench/tools/finch_memory_meme_official.py export --run-dir "$RUN" --out-dir "$RUN/official" \
  --meme-public-dir $M --setting filler32k --mode vector --budget-tokens 4096 \
  --agent-model $READER --agent-type finch --diagnostic-non-headline ${LIMIT:+--allow-missing} >>"$LOG" 2>&1
(cd $M/code && python3 -m eval.judge -d "$RUN/official" -o "$RUN/official/judge") </dev/null >>"$LOG" 2>&1
python3 bench/tools/finch_memory_meme_official.py summarize --judge-dir "$RUN/official/judge" \
  --out "$RUN/official/summary.json" >>"$LOG" 2>&1; fi
log "done"
