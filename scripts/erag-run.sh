#!/bin/bash
set -euo pipefail
NAME="$1"; STAGES="${2:-prepare,retrieve,answer,export,judge-smoke}"
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PRIV="${FINCH_PRIVATE_DIR:-$ROOT}"
RUN="${FINCH_BENCH_RUNS_DIR:-$ROOT/target/bench-runs}/$NAME"; LOG="$RUN/arm.log"
DATA="${FINCH_BENCH_DATA_DIR:-$ROOT/target/keep/bench-data}/EnterpriseRAG-Bench"
PRIMARY="${PRIMARY_EMBED_CACHE:-$PRIV/target/bench-runs/enterpriserag-large3072-gpt41mini-20260828/ingest/openai-embeddings-large3072.f32}"
OLD_OVERLAY="${OVERLAY_EMBED_CACHE:-$PRIV/target/bench-runs/enterpriserag-hybrid-v6-20260829/ingest/expansion-overlay.f32}"
cd "$ROOT"; export CARGO_TARGET_DIR="${CARGO_TARGET_DIR:-$ROOT/target}"
ENV_FILE="${FINCH_ENV_FILE:-$PRIV/.env}"
[ -f "$ENV_FILE" ] && { set -a; source "$ENV_FILE"; set +a; }
if [ -z "${SSL_CERT_FILE:-}" ]; then SSL_CERT_FILE="$(python3 -c 'import certifi; print(certifi.where())' 2>/dev/null || true)"; [ -n "$SSL_CERT_FILE" ] && export SSL_CERT_FILE; fi
export FINCH_MEMORY_EMBED_MODEL=text-embedding-3-large FINCH_MEMORY_EMBED_DIMENSIONS=3072
export FINCH_MEMORY_EMBED_FALLBACK_CMD="python3 bench/tools/finch_memory_embed_one.py"
export FINCH_MEMORY_EMBED_FALLBACK_APPEND="$RUN/ingest/fallback-embeddings.jsonl"
mkdir -p "$RUN/ingest"
B="$ROOT/target/release/finch-memory-bench"
OVERLAY="$OLD_OVERLAY"; [ -s "$RUN/ingest/fallback-embeddings.jsonl" ] && OVERLAY="$RUN/ingest/fallback-embeddings.jsonl"
log(){ echo "$(date -u +%Y-%m-%dT%H:%M:%SZ) $*" | tee -a "$LOG"; }
if [[ "$STAGES" == *prepare* ]]; then log "prepare"
  "$B" prepare --run-dir "$RUN" --benchmark enterpriserag --input "$DATA" \
    --budgets 24576 --k 20 --scan-limit 1000 --embedding-dim 3072 \
    --embedding-cache "$PRIMARY" --embedding-overlay-cache "$OVERLAY" --write-policy raw-only \
    --query-expander-command "python3 bench/tools/finch_memory_enterpriserag_query_expander.py" \
    --retrieval-gap-command "python3 bench/tools/finch_memory_enterpriserag_retrieval_gap.py" \
    --source-rerank-command "python3 bench/tools/finch_memory_enterpriserag_source_rerank.py" >>"$LOG" 2>&1; fi
if [[ "$STAGES" == *retrieve* ]]; then log "retrieve"; FINCH_MEMORY_STREAM_WORKERS=6 "$B" retrieve --run-dir "$RUN" >>"$LOG" 2>&1; fi
if [[ "$STAGES" == *answer* ]]; then log "answer"; "$B" answer --run-dir "$RUN" --answer-mode hybrid_source --answer-workers 4 \
  --reader-command "python3 bench/tools/finch_memory_enterpriserag_answer_official.py" >>"$LOG" 2>&1; fi
if [[ "$STAGES" == *export* ]]; then log "export"; python3 bench/tools/finch_memory_enterpriserag_official.py export --run-dir "$RUN" --out "$RUN/official/answers.jsonl" >>"$LOG" 2>&1; fi
V=$PRIV/target/enterpriserag-venv/bin/python
JM="${JUDGE_MODEL:-gpt-5.6-luna}"; JD="${JUDGE_DIR:-full}"
if [[ "$STAGES" == *judge-smoke* ]]; then log "judge-smoke (5 questions)"; mkdir -p "$RUN/official/smoke"; $V bench/tools/finch_memory_enterpriserag_official.py judge --backend openai --model gpt-5.6-luna --reasoning max --parallelism 4 --limit 5 \
  --benchmark-dir "$DATA" --answers "$RUN/official/answers.jsonl" --results "$RUN/official/smoke/results.json" >>"$LOG" 2>&1; fi
if [[ "$STAGES" == *judge,* || "$STAGES" == *,judge || "$STAGES" == judge ]]; then log "judge (full, $JM)"; mkdir -p "$RUN/official/$JD"; $V bench/tools/finch_memory_enterpriserag_official.py judge --backend openai --model "$JM" --reasoning max --parallelism 4 \
  --benchmark-dir "$DATA" --answers "$RUN/official/answers.jsonl" --results "$RUN/official/$JD/results.json" >>"$LOG" 2>&1; fi
log "done"
