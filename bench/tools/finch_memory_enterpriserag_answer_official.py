#!/usr/bin/env python3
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

from finch_memory_http import completion_text, load_dotenv, ssl_context


ANSWER_PROMPT = """You are a helpful and precise assistant that generates answers based on the provided documents. The documents came from a retrieval system which is imperfect. Base your answer purely on the documents and do not make up any information. Many of the documents provided are likely to be irrelevant. Be concise and only provide information directly relevant to the query.

## Context Documents
{context_documents}

## Question
{question}

## Answer
Return one JSON object with exactly these fields:
- "answerable": true only when at least one passage directly supplies information needed to answer the question
- "answer": a concise answer to the question
- "citations": the Memory IDs of only the passages that directly support the answer
- "document_ids": the source IDs of only the documents that directly support the answer

Do not answer from background knowledge, topic similarity, or assumptions. If no passage directly supports an answer, set "answerable" to false, set "answer" to exactly "I couldn't find that information in the provided documents.", and return empty citation and document ID arrays. If the documents support only part of a multi-part question, set "answerable" to true, answer the supported part, and explicitly say which requested information was not found. Use Memory and source IDs exactly as shown in the context. Do not cite irrelevant evidence.
"""


def main() -> int:
    load_dotenv()
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--model", default=os.getenv("ENTERPRISERAG_ANSWER_MODEL", "gpt-4.1-mini")
    )
    args = parser.parse_args()
    if args.model != "gpt-4.1-mini":
        print(
            "official Finch EnterpriseRAG answering is locked to gpt-4.1-mini; "
            "GPT-5.4 judging must run through the Codex CLI launcher",
            file=sys.stderr,
        )
        return 2
    request = json.load(sys.stdin)
    if request.get("benchmark") != "enterpriserag":
        print("official EnterpriseRAG reader requires benchmark=enterpriserag", file=sys.stderr)
        return 2
    if request.get("answer_protocol") != "enterpriserag-official-v1":
        print("official EnterpriseRAG answer protocol marker is missing", file=sys.stderr)
        return 2
    key = os.getenv("OPENAI_API_KEY")
    if not key:
        print("OPENAI_API_KEY is required", file=sys.stderr)
        return 2

    context = request.get("context", "")
    prompt = ANSWER_PROMPT.format(
        context_documents=context,
        question=request.get("question", ""),
    )
    source_by_memory_id = context_sources(context)
    allowed_ids = (
        set(request.get("memory_ids") or []),
        set(source_by_memory_id.values()),
    )
    for strict_json in (False, True):
        outcome = completion_with_retries(key, args.model, prompt, allowed_ids, strict_json)
        if outcome is None:
            return 1
        raw, (answerable, answer, citations, document_ids) = outcome
        if answer:
            break
    if not answer or raw is None:
        usage = (raw or {}).get("usage") or {}
        print(
            "official EnterpriseRAG reader received three empty model responses; "
            f"last response used {usage.get('completion_tokens', 0)} completion tokens; "
            f"{completion_metadata(raw or {})}",
            file=sys.stderr,
        )
        return 1
    if not answerable:
        answer = "I couldn't find that information in the provided documents."
        citations = []
        document_ids = []
    if not document_ids:
        document_ids = list(
            dict.fromkeys(
                source_by_memory_id[citation]
                for citation in citations
                if citation in source_by_memory_id
            )
        )
    print(json.dumps({
        "answer": answer,
        "citations": citations,
        "confidence": "medium",
        "document_ids": document_ids,
        "_openai_model": raw.get("model"),
        "_openai_usage": raw.get("usage") or {},
        "_finch_answer_protocol": "enterpriserag-official-v1",
    }, ensure_ascii=False))
    return 0


def completion_with_retries(
    key: str,
    model: str,
    prompt: str,
    allowed_ids: tuple[set[str], set[str]],
    strict_json: bool,
) -> tuple[dict, tuple[bool, str, list[str], list[str]]] | None:
    """Up to three requests until one yields a non-empty answer; None when a request fails."""
    raw: dict | None = None
    parsed: tuple[bool, str, list[str], list[str]] = (False, "", [], [])
    for empty_attempt in range(3):
        raw = chat_completion(key, model, prompt, strict_json=strict_json)
        if raw is None:
            return None
        parsed = completion_answer(raw, *allowed_ids)
        if parsed[1]:
            break
        if empty_attempt < 2:
            time.sleep(1.0 + empty_attempt)
    return raw, parsed


def chat_completion(
    key: str, model: str, prompt: str, strict_json: bool = False
) -> dict | None:
    response_format = {"type": "json_object"}
    if strict_json:
        response_format = {
            "type": "json_schema",
            "json_schema": {
                "name": "grounded_answer",
                "strict": True,
                "schema": {
                    "type": "object",
                    "properties": {
                        "answer": {"type": "string"},
                        "answerable": {"type": "boolean"},
                        "citations": {
                            "type": "array",
                            "items": {"type": "string"},
                        },
                        "document_ids": {
                            "type": "array",
                            "items": {"type": "string"},
                        },
                    },
                    "required": [
                        "answerable",
                        "answer",
                        "citations",
                        "document_ids",
                    ],
                    "additionalProperties": False,
                },
            },
        }
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "response_format": response_format,
    }
    if model.lower().startswith(("gpt-5", "o1", "o3", "o4")):
        payload["max_completion_tokens"] = 4000
    else:
        payload["max_tokens"] = 1000
        payload["temperature"] = 0.0
    http_request = urllib.request.Request(
        "https://api.openai.com/v1/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Authorization": f"Bearer {key}",
            "Content-Type": "application/json",
        },
        method="POST",
    )
    max_attempts = 20
    for attempt in range(max_attempts):
        try:
            with urllib.request.urlopen(
                http_request, timeout=300, context=ssl_context()
            ) as response:
                return json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as error:
            message = error.read().decode("utf-8", errors="replace")
            if error.code not in (429, 500, 502, 503, 504) or attempt == max_attempts - 1:
                print(message, file=sys.stderr)
                return None
        except (ConnectionError, TimeoutError, urllib.error.URLError) as error:
            if attempt == max_attempts - 1:
                print(str(error), file=sys.stderr)
                return None
        delay = min(30.0, 0.5 * (2**attempt))
        time.sleep(delay + random.uniform(0.0, delay * 0.25))
    return None


def completion_metadata(raw: dict) -> str:
    choices = raw.get("choices") or []
    if not choices:
        return "choices=0"
    choice = choices[0]
    message = choice.get("message") or {}
    content = message.get("content")
    return (
        f"finish_reason={choice.get('finish_reason')!r}, "
        f"message_fields={sorted(message)}, content_type={type(content).__name__}, "
        f"refusal_present={bool(message.get('refusal'))}"
    )


def completion_answer(
    raw: dict,
    allowed_memory_ids: set[str],
    allowed_document_ids: set[str],
) -> tuple[bool, str, list[str], list[str]]:
    text = completion_text(raw)
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text, flags=re.DOTALL)
    try:
        payload = json.loads(text)
    except json.JSONDecodeError:
        return True, text, [], []
    if not isinstance(payload, dict):
        return True, text, [], []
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
                citation
                for citation in citations
                if isinstance(citation, str) and citation in allowed_memory_ids
            )
        ),
        list(
            dict.fromkeys(
                document_id
                for document_id in document_ids
                if isinstance(document_id, str)
                and document_id in allowed_document_ids
            )
        ),
    )


def context_sources(context: str) -> dict[str, str]:
    sources: dict[str, str] = {}
    current_memory_id: str | None = None
    for line in context.splitlines():
        memory_match = re.fullmatch(r"### Memory (\S+)", line)
        if memory_match:
            current_memory_id = memory_match.group(1)
            continue
        source_match = re.fullmatch(r"source_id:\s*(dsid_[A-Za-z0-9]+)\s*", line)
        if current_memory_id and source_match:
            sources[current_memory_id] = source_match.group(1)
    return sources


if __name__ == "__main__":
    raise SystemExit(main())
