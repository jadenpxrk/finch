#!/bin/bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ENV_FILE="${FINCH_ENV_FILE:-$ROOT/.env}"
[ -f "$ENV_FILE" ] && { set -a; source "$ENV_FILE"; set +a; }
if [ -z "${SSL_CERT_FILE:-}" ]; then SSL_CERT_FILE="$(python3 -c 'import certifi; print(certifi.where())' 2>/dev/null || true)"; [ -n "$SSL_CERT_FILE" ] && export SSL_CERT_FILE; fi
OUT="${FINCH_BENCH_DATA_DIR:-$ROOT/target/keep/bench-data}/longuser"; mkdir -p "$OUT"
for profile in consumer company; do
  python3 -I "$ROOT/scripts/longuser-gen.py" "$profile" "$OUT/$profile.json"
done
