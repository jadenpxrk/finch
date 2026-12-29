#!/bin/bash
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
M="${FINCH_BENCH_DATA_DIR:-$ROOT/target/keep/bench-data}/MEME/MEME-public"
R="${FINCH_BENCH_RUNS_DIR:-$ROOT/target/bench-runs}/$1"
ENV_FILE="${FINCH_ENV_FILE:-$ROOT/.env}"
[ -f "$ENV_FILE" ] && { set -a; source "$ENV_FILE"; set +a; }
if [ -z "${SSL_CERT_FILE:-}" ]; then SSL_CERT_FILE="$(python3 -c 'import certifi; print(certifi.where())' 2>/dev/null || true)"; [ -n "$SSL_CERT_FILE" ] && export SSL_CERT_FILE; fi
python3 bench/tools/finch_memory_meme_official.py export --run-dir "$R" --out-dir "$R/official" --meme-public-dir $M --setting $2 --mode vector --budget-tokens 4096 --agent-model ${AGENT_MODEL:-gpt-6.1-sol} --agent-type finch --diagnostic-non-headline --allow-missing 2>&1 | tail -2
(cd $M/code && python3 -m eval.judge -d "$R/official" -o "$R/official/judge") </dev/null > $R/judge.log 2>&1
python3 bench/tools/finch_memory_meme_official.py summarize --judge-dir "$R/official/judge" --out "$R/official/summary.json" >> $R/judge.log 2>&1
