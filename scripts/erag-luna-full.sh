#!/bin/bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
P="${FINCH_PRIVATE_DIR:-$ROOT}"
B="$ROOT"
OLD="${OLD_RUN_DIR:-$B/target/bench-runs/erag-8b1f02d}"
RUN="${RUN_DIR:-$B/target/bench-runs/erag-8b1f02d-luna}"
LOG="$RUN/arm.log"
DATA="${FINCH_BENCH_DATA_DIR:-$B/target/keep/bench-data}/EnterpriseRAG-Bench"
PRIMARY="${PRIMARY_EMBED_CACHE:-$P/target/bench-runs/enterpriserag-large3072-gpt41mini-20260828/ingest/openai-embeddings-large3072.f32}"
OVERLAY="${OVERLAY_EMBED_CACHE:-$P/target/bench-runs/enterpriserag-hybrid-v6-20260829/ingest/expansion-overlay.f32}"
ENV_FILE="${FINCH_ENV_FILE:-$P/.env}"
[ -f "$ENV_FILE" ] && { set -a; source "$ENV_FILE"; set +a; }
if [ -z "${SSL_CERT_FILE:-}" ]; then SSL_CERT_FILE="$(python3 -c 'import certifi; print(certifi.where())' 2>/dev/null || true)"; [ -n "$SSL_CERT_FILE" ] && export SSL_CERT_FILE; fi
export FINCH_MEMORY_EMBED_MODEL=text-embedding-3-large FINCH_MEMORY_EMBED_DIMENSIONS=3072
export FINCH_MEMORY_EMBED_FALLBACK_CMD="python3 bench/tools/finch_memory_embed_one.py"
export FINCH_MEMORY_EMBED_FALLBACK_APPEND="$RUN/ingest/fallback-embeddings.jsonl"
mkdir -p "$RUN/ingest" "$RUN/official/retrieval_traces"
cd "$B"; export CARGO_TARGET_DIR="$B/target"
BIN="$B/target/release/finch-memory-bench"
LUNA="$P/.venv/bin/python $P/tools/finch_memory_enterpriserag_retrieval_cursor.py --backend api --model gpt-5.6-luna --reasoning medium --trace-dir $RUN/official/retrieval_traces"
log(){ echo "$(date -u +%Y-%m-%dT%H:%M:%SZ) $*" | tee -a "$LOG"; }
if [ -f "$RUN/config.json" ]; then log "prepare already done, skipping"; else
log "prepare (luna retrieval roles, reusing corpus + lexical index)"
"$BIN" prepare --run-dir "$RUN" --work-dir "$OLD/work" --benchmark enterpriserag --input "$DATA" \
  --budgets 24576 --k 20 --scan-limit 1000 --embedding-dim 3072 \
  --embedding-cache "$PRIMARY" --embedding-overlay-cache "$OVERLAY" --write-policy raw-only \
  --query-expander-command "$LUNA" --retrieval-gap-command "$LUNA" --source-rerank-command "$LUNA" >>"$LOG" 2>&1
fi
export FINCH_MEMORY_API_SERVICE_TIER=default
export FINCH_MEMORY_API_BUDGET_LEDGER="$RUN/official/retrieval-budget.json" FINCH_MEMORY_API_BUDGET_USD=15
log "retrieve (24 workers, luna roles, ledger cap 15 USD)"
FINCH_MEMORY_STREAM_WORKERS=24 "$BIN" retrieve --run-dir "$RUN" >>"$LOG" 2>&1
OUT=$RUN/official/answers-luna; mkdir -p "$OUT"
log "answer (luna reader, 16 workers)"
cd $P && $P/.venv/bin/python tools/finch_memory_enterpriserag_answer_codex.py \
  --backend api --model gpt-5.6-luna --half all --workers 16 --tool-budget 4 --max-output-tokens 16000 \
  --api-ledger "$OUT/api-budget.json" --api-budget-usd 10.0 \
  --packed-contexts "$RUN/packing/packed_contexts.jsonl" --run-dir "$RUN" --output-dir "$OUT" \
  --bench-bin $BIN >>"$LOG" 2>&1
python3 - "$OUT" <<'PY'
import json,sys,os
out=sys.argv[1]; cfg=json.load(open(os.path.join(out,"config.json")))
assert cfg.get("model")=="gpt-5.6-luna", f"reader model {cfg.get('model')!r}"
n=sum(1 for _ in open(os.path.join(out,"answers.jsonl"))); assert n==500, f"{n} answers"
print("reader gpt-5.6-luna confirmed, 500 answers")
PY
log "judge (gpt-6-luna max, 8 workers)"
mkdir -p "$RUN/official/judge-gpt6-luna-max"
cd $B && $P/target/enterpriserag-venv/bin/python bench/tools/finch_memory_enterpriserag_official.py judge --backend openai --model gpt-6-luna --reasoning max --parallelism 8 \
  --benchmark-dir "$DATA" --answers "$OUT/answers.jsonl" --results "$RUN/official/judge-gpt6-luna-max/results.json" >>"$LOG" 2>&1
log "done"
