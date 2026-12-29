#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

from finch_memory_http import LUNA_MODELS, load_dotenv, ssl_context, text_chat_completion as chat_completion


DEFAULT_MEME_ANSWER_MODEL = "gpt-4.1-mini"
MEME_ANSWER_PROTOCOL = "official-unified-v1"
UNIFIED_ANSWER_PROMPT = """Answer the user's question based ONLY on the context provided below.
If the information is not in the context, say you don't have that information.
Answer with ONLY the value. Do not explain or add context.

Context:
{context}

Question: {question}"""


def load_anthropic_key() -> str:
    key = os.getenv("ANTHROPIC_API_KEY", "").strip()
    if key:
        return key
    for candidate in (
        os.getenv("FINCH_ENV_FILE", ""),
        str(Path(__file__).resolve().parents[2] / ".env"),
        os.path.expanduser("~/.config/finch/anthropic.env"),
    ):
        if candidate and os.path.exists(candidate):
            for line in open(candidate, encoding="utf-8"):
                if line.startswith("ANTHROPIC_API_KEY="):
                    val = line.split("=", 1)[1].strip().strip('"').strip("'")
                    if val:
                        return val
    return ""


def anthropic_text_completion(key: str, model: str, prompt: str, effort: str | None) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "model": model,
        "max_tokens": 512,
        "messages": [{"role": "user", "content": prompt}],
    }
    if effort:
        payload["output_config"] = {"effort": effort}
    body = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        "https://api.anthropic.com/v1/messages",
        data=body,
        headers={
            "x-api-key": key,
            "anthropic-version": "2023-06-01",
            "content-type": "application/json",
        },
        method="POST",
    )
    wait = 5
    last_err: Exception | None = None
    for _ in range(8):
        try:
            with urllib.request.urlopen(req, timeout=180, context=ssl_context()) as resp:
                return json.load(resp)
        except urllib.error.HTTPError as err:
            last_err = err
            if err.code != 429 and err.code < 500:
                raise
        except OSError as err:
            last_err = err
        time.sleep(wait)
        wait = min(wait * 2, 120)
    raise RuntimeError(f"Anthropic completion failed: {last_err}")


def main() -> int:
    load_dotenv()
    parser = argparse.ArgumentParser(
        description="Answer Finch MEME packed contexts with the official MEME unified answer prompt."
    )
    parser.add_argument("--model", default=os.getenv("FINCH_MEMORY_MEME_ANSWER_MODEL", DEFAULT_MEME_ANSWER_MODEL))
    parser.add_argument("--effort", default=os.getenv("FINCH_MEMORY_MEME_ANSWER_EFFORT"))
    args = parser.parse_args()
    is_claude = args.model.startswith("claude-")
    is_fireworks = args.model.startswith("accounts/fireworks/")
    if (
        not is_claude
        and not args.model.startswith(DEFAULT_MEME_ANSWER_MODEL)
        and args.model not in LUNA_MODELS | {"deepseek-v4.1-flash"}
        and not is_fireworks
    ):
        print(f"MEME official answers must use {DEFAULT_MEME_ANSWER_MODEL}, claude, luna, or fireworks", file=sys.stderr)
        return 2
    request = json.load(sys.stdin)
    prompt = build_prompt(request)
    if is_claude:
        key = load_anthropic_key()
        if not key:
            print("ANTHROPIC_API_KEY is required", file=sys.stderr)
            return 2
        raw = anthropic_text_completion(key, args.model, prompt, args.effort)
        text_parts = [b.get("text", "") for b in raw.get("content") or [] if b.get("type") == "text"]
        answer = "\n".join(text_parts).strip()
        print(json.dumps({
            "evidence_notes": [],
            "answer": answer,
            "citations": [],
            "confidence": "medium",
            "_claude_model": raw.get("model", args.model),
            "_claude_usage": raw.get("usage"),
            "_meme_answer_protocol": MEME_ANSWER_PROTOCOL,
        }, ensure_ascii=False))
        return 0
    if is_fireworks:
        key = os.getenv("FIREWORKS_API_KEY")
        if not key:
            print("FIREWORKS_API_KEY is required", file=sys.stderr)
            return 2
        base_url = os.getenv("FIREWORKS_BASE_URL", "https://api.fireworks.ai/inference/v1")
    else:
        key = os.getenv("OPENAI_API_KEY")
        if not key:
            print("OPENAI_API_KEY is required", file=sys.stderr)
            return 2
        base_url = None

    raw = chat_completion(key, args.model, prompt, base_url=base_url)
    answer = ((raw["choices"][0]["message"].get("content")) or "").strip()
    print(json.dumps({
        "evidence_notes": [],
        "answer": answer,
        "citations": [],
        "confidence": "medium",
        "_openai_model": raw.get("model", args.model),
        "_openai_usage": raw.get("usage"),
        "_meme_answer_protocol": MEME_ANSWER_PROTOCOL,
    }, ensure_ascii=False))
    return 0


def build_prompt(request: dict[str, Any]) -> str:
    """Render the one official unified prompt. No branch may select another prompt."""
    return UNIFIED_ANSWER_PROMPT.format(
        context=request.get("context", ""),
        question=request.get("question", ""),
    )


if __name__ == "__main__":
    raise SystemExit(main())
