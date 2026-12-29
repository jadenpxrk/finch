#!/usr/bin/env python3
"""Anthropic Messages API reader for the official EnterpriseRAG answer protocol."""
from __future__ import annotations

import argparse
import json
import os
import random
import re
import sys
import time
import urllib.error
import urllib.request

from finch_memory_enterpriserag_answer_official import ANSWER_PROMPT, context_sources
from finch_memory_http import ssl_context

ANSWER_SCHEMA = {
    "type": "object",
    "properties": {
        "answerable": {"type": "boolean"},
        "answer": {"type": "string"},
        "citations": {"type": "array", "items": {"type": "string"}},
        "document_ids": {"type": "array", "items": {"type": "string"}},
    },
    "required": ["answerable", "answer", "citations", "document_ids"],
    "additionalProperties": False,
}


def load_anthropic_key() -> str:
    if os.environ.get("ANTHROPIC_API_KEY"):
        return os.environ["ANTHROPIC_API_KEY"].strip()
    env_candidates = [
        os.environ.get("FINCH_ENV_FILE", ""),
        os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", ".env"),
        os.path.expanduser("~/.config/finch/anthropic.env"),
    ]
    for path in env_candidates:
        if path and os.path.exists(path):
            with open(path, encoding="utf-8") as handle:
                for line in handle:
                    if line.startswith("ANTHROPIC_API_KEY="):
                        return line.split("=", 1)[1].strip().strip('"').strip("'")
    raise SystemExit("ANTHROPIC_API_KEY not found")


def call_messages(key: str, model: str, prompt: str) -> dict | None:
    payload = {
        "model": model,
        "max_tokens": 2048,
        "messages": [{"role": "user", "content": prompt}],
        "tools": [
            {
                "name": "emit_answer",
                "description": "Emit the grounded JSON answer.",
                "input_schema": ANSWER_SCHEMA,
            }
        ],
        "tool_choice": {"type": "tool", "name": "emit_answer"},
    }
    request = urllib.request.Request(
        "https://api.anthropic.com/v1/messages",
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "x-api-key": key,
            "anthropic-version": "2023-06-01",
            "content-type": "application/json",
        },
        method="POST",
    )
    max_attempts = 16
    for attempt in range(max_attempts):
        try:
            with urllib.request.urlopen(request, timeout=300, context=ssl_context()) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as error:
            body = error.read().decode("utf-8", errors="replace")
            if error.code not in (429, 500, 502, 503, 529) or attempt == max_attempts - 1:
                print(f"Anthropic HTTP {error.code}: {body[:400]}", file=sys.stderr)
                return None
        except (ConnectionError, TimeoutError, urllib.error.URLError) as error:
            if attempt == max_attempts - 1:
                print(str(error), file=sys.stderr)
                return None
        delay = min(30.0, 0.5 * (2**attempt))
        time.sleep(delay + random.uniform(0.0, delay * 0.25))
    return None


def parse_tool_response(
    raw: dict, allowed_memory_ids: set[str], allowed_document_ids: set[str]
) -> tuple[bool, str, list[str], list[str]]:
    payload = None
    for block in raw.get("content") or []:
        if block.get("type") == "tool_use" and isinstance(block.get("input"), dict):
            payload = block["input"]
            break
    if payload is None:
        text = "".join(
            block.get("text", "")
            for block in raw.get("content") or []
            if block.get("type") == "text"
        ).strip()
        if text.startswith("```"):
            text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text, flags=re.DOTALL)
        try:
            parsed = json.loads(text)
            if isinstance(parsed, dict):
                payload = parsed
        except json.JSONDecodeError:
            return True, text, [], []
    if not isinstance(payload, dict):
        return False, "", [], []
    answerable = payload.get("answerable")
    if not isinstance(answerable, bool):
        answerable = True
    answer = payload.get("answer")
    if not isinstance(answer, str):
        return answerable, "", [], []
    citations = payload.get("citations")
    if not isinstance(citations, list):
        citations = []
    document_ids = payload.get("document_ids")
    if not isinstance(document_ids, list):
        document_ids = []
    return (
        answerable,
        answer.strip(),
        list(
            dict.fromkeys(
                c for c in citations if isinstance(c, str) and c in allowed_memory_ids
            )
        ),
        list(
            dict.fromkeys(
                d for d in document_ids if isinstance(d, str) and d in allowed_document_ids
            )
        ),
    )


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    args = parser.parse_args()
    request = json.load(sys.stdin)
    if request.get("benchmark") != "enterpriserag":
        print("EnterpriseRAG Claude reader requires benchmark=enterpriserag", file=sys.stderr)
        return 2
    if request.get("answer_protocol") != "enterpriserag-official-v1":
        print("official EnterpriseRAG answer protocol marker is missing", file=sys.stderr)
        return 2
    key = load_anthropic_key()
    context = request.get("context", "")
    prompt = ANSWER_PROMPT.format(
        context_documents=context,
        question=request.get("question", ""),
    )
    source_by_memory_id = context_sources(context)
    allowed_memory_ids = set(request.get("memory_ids") or [])
    allowed_document_ids = set(source_by_memory_id.values())

    raw = None
    answerable, answer, citations, document_ids = False, "", [], []
    for attempt in range(3):
        raw = call_messages(key, args.model, prompt)
        if raw is None:
            return 1
        answerable, answer, citations, document_ids = parse_tool_response(
            raw, allowed_memory_ids, allowed_document_ids
        )
        if answer:
            break
        if attempt < 2:
            time.sleep(1.0 + attempt)
    if not answer or raw is None:
        print("EnterpriseRAG Claude reader received empty response", file=sys.stderr)
        return 1
    if not answerable:
        answer = "I couldn't find that information in the provided documents."
        citations = []
        document_ids = []
    if not document_ids:
        document_ids = list(
            dict.fromkeys(
                source_by_memory_id[c] for c in citations if c in source_by_memory_id
            )
        )
    print(
        json.dumps(
            {
                "answer": answer,
                "citations": citations,
                "confidence": "medium",
                "document_ids": document_ids,
                "_anthropic_model": raw.get("model"),
                "_anthropic_usage": raw.get("usage") or {},
                "_finch_answer_protocol": "enterpriserag-official-v1",
            },
            ensure_ascii=False,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
