#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import math
import os
import random
import re
import sys
import time
import urllib.error
import urllib.request

from finch_memory_http import completion_text, load_dotenv, ssl_context


SOURCE_RERANK_PROMPT = """You support a company-knowledge search engine. Given a question and one-line digests of candidate documents, score every document from 0 to 10 for how likely the full document contains information that directly helps answer the question. A score of 10 means the document almost certainly contains the answer; 0 means it is unrelated. Judge only from the digests. Do not answer the question. Every listed document id must receive a score. An empty result is invalid.

Question:
{question}

Candidate document digests:
{sources}

The caller plans to keep at most {max_keep} documents.

{output_instructions}
"""

PLAIN_OUTPUT_INSTRUCTIONS = """Return one JSON object with exactly this shape:
{"scores": {"<document-id>": <score>}}"""

STRICT_OUTPUT_INSTRUCTIONS = """Return one JSON object with exactly this shape:
{"ranked": [{"id": "<document-id>", "score": <score>}]}"""


def main() -> int:
    load_dotenv()
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--model",
        default=os.getenv("ENTERPRISERAG_RERANK_MODEL", "gpt-4.1-mini"),
    )
    args = parser.parse_args()
    if args.model != "gpt-4.1-mini":
        print("EnterpriseRAG source reranking is locked to gpt-4.1-mini", file=sys.stderr)
        return 2

    try:
        request = json.load(sys.stdin)
    except (json.JSONDecodeError, UnicodeDecodeError) as error:
        print(f"source reranking requires a JSON request: {error}", file=sys.stderr)
        return 2
    if not isinstance(request, dict):
        print("source reranking requires a JSON object", file=sys.stderr)
        return 2
    if request.get("purpose") != "source-rerank":
        print("source reranking requires purpose=source-rerank", file=sys.stderr)
        return 2
    question = request.get("question")
    if not isinstance(question, str) or not question.strip():
        print("source reranking requires a non-empty question", file=sys.stderr)
        return 2
    sources = request.get("sources")
    if not isinstance(sources, list) or not all(
        isinstance(digest, str) for digest in sources
    ):
        print("source reranking requires sources as a list of strings", file=sys.stderr)
        return 2

    requested_max = request.get("max_keep", 14)
    max_keep = (
        requested_max
        if isinstance(requested_max, int)
        and not isinstance(requested_max, bool)
        and requested_max > 0
        else 14
    )
    source_ids = list(dict.fromkeys(digest.split(":", 1)[0].strip() for digest in sources))
    if not source_ids:
        print(json.dumps({"scores": {}}))
        return 0

    key = os.getenv("OPENAI_API_KEY")
    if not key:
        print("OPENAI_API_KEY is required", file=sys.stderr)
        return 2

    prompt = rerank_prompt(question, sources, max_keep, PLAIN_OUTPUT_INSTRUCTIONS)
    scores: dict[str, float] | None = None
    for parse_attempt in range(3):
        raw = chat_completion(key, args.model, prompt)
        if raw is None:
            return 1
        scores = completion_scores(raw, source_ids)
        if scores is not None:
            break
        if parse_attempt < 2:
            time.sleep(1.0 + parse_attempt)
    if scores is None:
        strict_prompt = rerank_prompt(question, sources, max_keep, STRICT_OUTPUT_INSTRUCTIONS)
        raw = chat_completion(key, args.model, strict_prompt, strict_json=True)
        if raw is None:
            return 1
        scores = completion_ranked_scores(raw, source_ids)
    print(json.dumps({"scores": scores or {}}, ensure_ascii=False))
    return 0


def rerank_prompt(question: str, sources: list[str], max_keep: int, output_instructions: str) -> str:
    return SOURCE_RERANK_PROMPT.format(
        question=json.dumps(question.strip(), ensure_ascii=False),
        sources=json.dumps(sources, ensure_ascii=False, indent=2),
        max_keep=max_keep,
        output_instructions=output_instructions,
    )


def chat_completion(
    key: str, model: str, prompt: str, strict_json: bool = False
) -> dict | None:
    response_format = {"type": "json_object"}
    if strict_json:
        response_format = {
            "type": "json_schema",
            "json_schema": {
                "name": "source_rerank",
                "strict": True,
                "schema": {
                    "type": "object",
                    "properties": {
                        "ranked": {
                            "type": "array",
                            "items": {
                                "type": "object",
                                "properties": {
                                    "id": {"type": "string"},
                                    "score": {"type": "number"},
                                },
                                "required": ["id", "score"],
                                "additionalProperties": False,
                            },
                        }
                    },
                    "required": ["ranked"],
                    "additionalProperties": False,
                },
            },
        }
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "response_format": response_format,
        "temperature": 0.0,
        "max_tokens": 1200,
    }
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


def completion_scores(raw: dict, source_ids: list[str]) -> dict[str, float] | None:
    text = completion_text(raw)
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text, flags=re.DOTALL)
    try:
        payload = json.loads(text)
    except json.JSONDecodeError:
        return None
    if not isinstance(payload, dict) or not isinstance(payload.get("scores"), dict):
        return None
    return validated_scores(payload["scores"], source_ids)


def completion_ranked_scores(
    raw: dict, source_ids: list[str]
) -> dict[str, float] | None:
    text = completion_text(raw)
    try:
        payload = json.loads(text)
    except json.JSONDecodeError:
        return None
    if not isinstance(payload, dict) or not isinstance(payload.get("ranked"), list):
        return None
    raw_scores = {
        item.get("id"): item.get("score")
        for item in payload["ranked"]
        if isinstance(item, dict) and isinstance(item.get("id"), str)
    }
    return validated_scores(raw_scores, source_ids)


def validated_scores(
    raw_scores: dict, source_ids: list[str]
) -> dict[str, float] | None:
    scores: dict[str, float] = {}
    for source_id in source_ids:
        score = raw_scores.get(source_id)
        if (
            not isinstance(score, (int, float))
            or isinstance(score, bool)
            or not math.isfinite(score)
        ):
            continue
        scores[source_id] = min(10.0, max(0.0, float(score)))
    minimum_scores = max(1, min(len(source_ids), 3))
    return scores if len(scores) >= minimum_scores else None


if __name__ == "__main__":
    raise SystemExit(main())
