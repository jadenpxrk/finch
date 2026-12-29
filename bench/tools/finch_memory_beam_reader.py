#!/usr/bin/env python3
"""BEAM reader adapter for finch-memory-bench using upstream answer_generation_for_rag and Claude Messages API."""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from finch_memory_http import ssl_context

REPO_ROOT = Path(__file__).resolve().parents[2]
BEAM_REPO = Path(
    os.environ.get(
        "FINCH_BEAM_DIR",
        Path(os.environ.get("FINCH_BENCH_DATA_DIR", REPO_ROOT / "target/keep/bench-data")) / "BEAM",
    )
)
sys.path.insert(0, str(BEAM_REPO))
from src.prompts import answer_generation_for_rag


def load_anthropic_key() -> str:
    env_key = os.environ.get("ANTHROPIC_API_KEY", "").strip()
    if env_key:
        return env_key
    env_path = Path("~/.config/finch/anthropic.env").expanduser()
    for line in env_path.read_text(encoding="utf-8").splitlines():
        if line.startswith("ANTHROPIC_API_KEY="):
            return line.split("=", 1)[1].strip()
    raise RuntimeError("ANTHROPIC_API_KEY not found in environment or ~/.config/finch/anthropic.env")


def call_messages_api(model: str, effort: str, prompt: str, timeout_s: int) -> tuple[str, dict]:
    key = load_anthropic_key()
    body = json.dumps(
        {
            "model": model,
            "max_tokens": 2048,
            "output_config": {"effort": effort},
            "messages": [{"role": "user", "content": prompt}],
        }
    ).encode("utf-8")
    req = urllib.request.Request(
        "https://api.anthropic.com/v1/messages",
        body,
        {
            "x-api-key": key,
            "anthropic-version": "2023-06-01",
            "content-type": "application/json",
        },
    )
    last_err = None
    wait = 5
    for _ in range(8):
        try:
            with urllib.request.urlopen(req, timeout=timeout_s, context=ssl_context()) as resp:
                envelope = json.load(resp)
        except urllib.error.HTTPError as err:
            last_err = f"API error {err.code}: {err.read().decode('utf-8', errors='replace')[:400]}"
            if err.code != 429 and err.code < 500:
                break
        except OSError as err:
            last_err = str(err)
        else:
            parts = [
                b.get("text", "")
                for b in (envelope.get("content") or [])
                if b.get("type") == "text"
            ]
            text = "\n".join(p for p in parts if p).strip()
            return text, envelope.get("usage") or {}
        time.sleep(wait)
        wait = min(wait * 2, 120)
    raise RuntimeError(f"Claude reader failed: {last_err}")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="claude-haiku-5-5")
    parser.add_argument("--effort", default="medium")
    parser.add_argument("--timeout", type=int, default=300)
    args = parser.parse_args()

    request = json.load(sys.stdin)
    context = request.get("context", "")
    question = request.get("question", "")
    prompt = answer_generation_for_rag.replace("<context>", context).replace("<question>", question)
    answer, usage = call_messages_api(args.model, args.effort, prompt, args.timeout)
    print(
        json.dumps(
            {
                "evidence_notes": [],
                "answer": answer,
                "citations": [],
                "confidence": "medium",
                "_claude_model": args.model,
                "_claude_usage": usage,
                "_beam_reader_protocol": "beam-upstream-rag-v1",
            },
            ensure_ascii=False,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
