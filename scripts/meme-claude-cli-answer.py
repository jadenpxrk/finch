#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "bench" / "tools"))
from finch_memory_claude_command import is_refusal
from finch_memory_meme_answer_official import MEME_ANSWER_PROTOCOL, build_prompt


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Answer Finch MEME packed contexts via Claude CLI using the official unified prompt."
    )
    parser.add_argument("--model", default="claude-haiku-5-5")
    parser.add_argument("--effort", default="medium")
    parser.add_argument("--timeout", type=int, default=180)
    args = parser.parse_args()
    prompt = build_prompt(json.load(sys.stdin))
    env = {k: v for k, v in os.environ.items() if not k.startswith("CLAUDECODE")}
    env.pop("ANTHROPIC_API_KEY", None)
    cmd = [
        "claude",
        "-p",
        "--model",
        args.model,
        "--effort",
        args.effort,
        "--no-session-persistence",
        "--output-format",
        "json",
        "--tools",
        "",
        "--strict-mcp-config",
        "--setting-sources",
        "",
    ]
    last_err = ""
    with tempfile.TemporaryDirectory(prefix="finch-meme-haiku-answer-") as workdir:
        for attempt in range(6):
            try:
                proc = subprocess.run(
                    cmd,
                    input=prompt,
                    capture_output=True,
                    text=True,
                    timeout=args.timeout,
                    env=env,
                    cwd=workdir,
                    check=False,
                )
            except subprocess.TimeoutExpired:
                last_err = "timeout"
                continue
            try:
                envelope = json.loads(proc.stdout)
            except json.JSONDecodeError:
                envelope = None
            refused = is_refusal(proc.stdout, envelope)
            ok = (
                proc.returncode == 0
                and isinstance(envelope, dict)
                and not envelope.get("is_error")
                and isinstance(envelope.get("result"), str)
            )
            if refused or ok:
                payload = {
                    "evidence_notes": [],
                    "answer": "Refused by model safety policy." if refused else envelope["result"].strip(),
                    "citations": [],
                    "confidence": "low" if refused else "medium",
                    "_claude_model": args.model,
                    "_meme_answer_protocol": MEME_ANSWER_PROTOCOL,
                }
                if refused:
                    payload["_claude_refused"] = True
                else:
                    payload["_claude_usage"] = envelope.get("usage") or {}
                print(json.dumps(payload, ensure_ascii=False))
                return 0
            last_err = f"rc={proc.returncode} stderr={proc.stderr[-300:]!r} stdout={proc.stdout[-300:]!r}"
            time.sleep(min(5 * (attempt + 1), 30))
    print(f"meme claude cli answer failed: {last_err}", file=sys.stderr)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
