#!/bin/bash
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"; cd "$ROOT"; SRC=$1; N=$2; W=$3; shift 3
ulimit -n 65536
for a in "$@"; do
  R=target/bench-runs/meme-cx-$a; [ -d $R ] || python3 scripts/meme-agent.py setup $SRC meme-cx-$a $a $N
  target/release/finch-memory-bench answer --run-dir $R --work-dir $R/work --answer-mode vector --answer-workers $W \
    --reader-command "python3 scripts/meme-agent.py reader $a" </dev/null > $R/arm.log 2>&1 &
done; wait
