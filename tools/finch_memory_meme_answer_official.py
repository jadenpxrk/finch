#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import ssl
import sys
import time
import urllib.error
import urllib.request
from typing import Any


DEFAULT_MEME_ANSWER_MODEL = "gpt-4.1-mini"
MEME_ANSWER_PROTOCOL = "official-unified-v1"
UNIFIED_ANSWER_PROMPT = """Answer the user's question based ONLY on the context provided below.
If the information is not in the context, say you don't have that information.
Answer with ONLY the value. Do not explain or add context.

Context:
{context}

Question: {question}"""
NEGATIVE_STATE_ANSWER_PROMPT = """Answer the user's question based ONLY on the context provided below.
If the information is not in the context, say you don't have that information.
Answer with ONLY the value. Do not explain or add context.

The answer-target state listed below is authoritative for each listed slot. Its
packed values are in the matching ResolvedAnswerState entry. Read each slot on
its own support_state; never merge the listed slots into one state:
- supported with read_view current: answer from that slot's current_value, or
  from its members when the entry has members and no current_value.
- supported with read_view set: answer from that slot's members.
- supported with read_view timeline: answer from that slot's packed history.
- unsupported, deleted, or no_evidence: that slot has no current value. Say you
  don't have that information, and do not answer it from an older value, a raw
  memory span, another slot, or your own inference.
Raw memory and other state may supply additional, directly stated details for
supported or unlisted slots. They never override a listed current value or a
listed unsupported, deleted, or no_evidence disposition. When no answer-target
slot is listed, answer from the context.

Answer-target state:
{support}

Context:
{context}

Question: {question}"""
NEGATIVE_SUPPORT_STATES = frozenset({"unsupported", "deleted", "no_evidence"})


def main() -> int:
    load_dotenv()
    parser = argparse.ArgumentParser(
        description="Answer Finch MEME packed contexts with the official MEME unified answer prompt."
    )
    parser.add_argument("--model", default=os.getenv("FINCH_MEMORY_MEME_ANSWER_MODEL", DEFAULT_MEME_ANSWER_MODEL))
    args = parser.parse_args()
    if not args.model.startswith(DEFAULT_MEME_ANSWER_MODEL):
        print(f"MEME official answers must use {DEFAULT_MEME_ANSWER_MODEL}", file=sys.stderr)
        return 2
    key = os.getenv("OPENAI_API_KEY")
    if not key:
        print("OPENAI_API_KEY is required", file=sys.stderr)
        return 2

    request = json.load(sys.stdin)
    prompt = build_prompt(request)
    raw = chat_completion(key, args.model, prompt)
    answer = raw["choices"][0]["message"]["content"].strip()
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
    contract = request.get("support_contract")
    slots = contract.get("slots") if isinstance(contract, dict) else None
    has_negative_target = any(
        isinstance(slot, dict) and slot.get("state") in NEGATIVE_SUPPORT_STATES
        for slot in slots or []
    )
    values = {
        "context": request.get("context", ""),
        "question": request.get("question", ""),
    }
    if has_negative_target:
        return NEGATIVE_STATE_ANSWER_PROMPT.format(
            support=render_support_contract(contract),
            **values,
        )
    return UNIFIED_ANSWER_PROMPT.format(**values)


def render_support_contract(contract: Any) -> str:
    """Render the packed per-slot answer-target states verbatim, no aggregate."""
    slots = contract.get("slots") if isinstance(contract, dict) else None
    lines = [
        "- slot_id: {}; slot: {} / {}; read_view: {}; support_state: {}".format(
            slot.get("slot_id", ""),
            slot.get("subject") or "",
            slot.get("predicate") or "",
            slot.get("view", ""),
            slot.get("state", ""),
        )
        for slot in slots or []
        if isinstance(slot, dict)
    ]
    return "\n".join(lines) if lines else "- none"


def chat_completion(key: str, model: str, prompt: str) -> dict[str, Any]:
    payload = json.dumps({
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0,
        "max_tokens": 500,
    }).encode("utf-8")
    request = urllib.request.Request(
        "https://api.openai.com/v1/chat/completions",
        data=payload,
        headers={
            "Authorization": f"Bearer {key}",
            "Content-Type": "application/json",
        },
        method="POST",
    )
    return post_with_retries(request)


def post_with_retries(request: urllib.request.Request) -> dict[str, Any]:
    for attempt in range(5):
        try:
            with urllib.request.urlopen(request, timeout=120, context=ssl_context()) as response:
                return json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as err:
            message = err.read().decode("utf-8", errors="replace")
            if err.code not in (429, 500, 502, 503, 504) or attempt == 4:
                raise SystemExit(message) from err
        except (ConnectionError, TimeoutError, urllib.error.URLError) as err:
            if attempt == 4:
                raise SystemExit(str(err)) from err
        time.sleep(2 * (attempt + 1))
    raise SystemExit("chat completion failed")


def ssl_context():
    try:
        import certifi

        return ssl.create_default_context(cafile=certifi.where())
    except Exception:
        return ssl.create_default_context()


def load_dotenv(path: str = ".env") -> None:
    if not os.path.exists(path):
        return
    with open(path, encoding="utf-8") as file:
        for raw_line in file:
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, value = line.split("=", 1)
            key = key.strip()
            value = value.strip().strip("\"'")
            if key and key not in os.environ:
                os.environ[key] = value


if __name__ == "__main__":
    raise SystemExit(main())
