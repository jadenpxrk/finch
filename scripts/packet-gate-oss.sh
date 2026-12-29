#!/bin/bash
set -euo pipefail
TAG="$1"; ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT" && cargo build --release -p finch-memory-bench 2>&1 | tail -1
t0=$(date +%s); "$ROOT/scripts/meme-baseline-oss.sh" "meme-$TAG" "" prepare,retrieve; t1=$(date +%s); echo "meme replay wall seconds: $((t1-t0))"
