#!/bin/bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
P="${FINCH_PRIVATE_DIR:-$ROOT}"
B="$ROOT"
RUN="${RUN_DIR:-$B/target/bench-runs/erag-8b1f02d}"
OUT="$RUN/official/answers-luna"
LOG="$RUN/arm.log"
DATA="${FINCH_BENCH_DATA_DIR:-$B/target/keep/bench-data}/EnterpriseRAG-Bench"
ENV_FILE="${FINCH_ENV_FILE:-$P/.env}"
[ -f "$ENV_FILE" ] && { set -a; source "$ENV_FILE"; set +a; }
if [ -z "${SSL_CERT_FILE:-}" ]; then SSL_CERT_FILE="$(python3 -c 'import certifi; print(certifi.where())' 2>/dev/null || true)"; [ -n "$SSL_CERT_FILE" ] && export SSL_CERT_FILE; fi
log(){ echo "$(date -u +%Y-%m-%dT%H:%M:%SZ) $*" | tee -a "$LOG"; }
mkdir -p "$OUT"
log "answer (private luna reader, gpt-5.6-luna medium, tool budget 4)"
cd $P && $P/.venv/bin/python tools/finch_memory_enterpriserag_answer_codex.py \
  --backend api --model gpt-5.6-luna --half all --workers 8 --tool-budget 4 --max-output-tokens 16000 \
  --api-ledger "$OUT/api-budget.json" --api-budget-usd 8.0 \
  --packed-contexts "$RUN/packing/packed_contexts.jsonl" --run-dir "$RUN" --output-dir "$OUT" \
  --bench-bin $B/target/release/finch-memory-bench >>"$LOG" 2>&1
python3 - "$OUT" <<'PY'
import json,sys,os
out=sys.argv[1]
cfg=json.load(open(os.path.join(out,"config.json")))
assert cfg.get("model")=="gpt-5.6-luna", f"reader model was {cfg.get('model')!r}, refusing to judge"
n=sum(1 for _ in open(os.path.join(out,"answers.jsonl")))
assert n==500, f"expected 500 answers, found {n}"
print("reader model gpt-5.6-luna confirmed; 500 answers")
PY
log "judge (gpt-6-luna max)"
mkdir -p "$RUN/official/judge-gpt6-luna-max"
cd $B && $P/target/enterpriserag-venv/bin/python bench/tools/finch_memory_enterpriserag_official.py judge --backend openai --model gpt-6-luna --reasoning max --parallelism 4 \
  --benchmark-dir "$DATA" --answers "$OUT/answers.jsonl" --results "$RUN/official/judge-gpt6-luna-max/results.json" >>"$LOG" 2>&1
log "done"
