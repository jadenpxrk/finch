#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import sys
import time

from finch_memory_http import completion_queries, json_chat_completion as chat_completion, load_dotenv


RETRIEVAL_GAP_PROMPT = """You support a company-knowledge search engine. Given a question and one-line digests of documents already retrieved, decide whether the retrieved set is likely missing information needed to answer the question fully and precisely. If nothing important is missing, return {{\"queries\": []}}. Otherwise, return up to {max_queries} keyword search queries targeting only the missing information, phrased in vocabulary likely to appear in the missing source documents. Do not answer the question. Do not repeat queries that would re-find the documents already listed.

Question:
{question}

Retrieved document digests:
{retrieved}

Return one JSON object with exactly this shape:
{{\"queries\": [\"missing-information keyword query\"]}}
"""


def main() -> int:
    load_dotenv()
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--model",
        default=os.getenv("ENTERPRISERAG_GAP_MODEL", "gpt-4.1-mini"),
    )
    args = parser.parse_args()
    if args.model != "gpt-4.1-mini":
        print("EnterpriseRAG retrieval gap analysis is locked to gpt-4.1-mini", file=sys.stderr)
        return 2

    try:
        request = json.load(sys.stdin)
    except (json.JSONDecodeError, UnicodeDecodeError) as error:
        print(f"retrieval gap analysis requires a JSON request: {error}", file=sys.stderr)
        return 2
    if not isinstance(request, dict):
        print("retrieval gap analysis requires a JSON object", file=sys.stderr)
        return 2
    if request.get("purpose") != "retrieval-gap-analysis":
        print("retrieval gap analysis requires purpose=retrieval-gap-analysis", file=sys.stderr)
        return 2
    question = request.get("question")
    if not isinstance(question, str) or not question.strip():
        print("retrieval gap analysis requires a non-empty question", file=sys.stderr)
        return 2
    retrieved = request.get("retrieved")
    if not isinstance(retrieved, list) or not all(
        isinstance(digest, str) for digest in retrieved
    ):
        print("retrieval gap analysis requires retrieved as a list of strings", file=sys.stderr)
        return 2

    key = os.getenv("OPENAI_API_KEY")
    if not key:
        print("OPENAI_API_KEY is required", file=sys.stderr)
        return 2

    requested_max = request.get("max_queries", 4)
    max_queries = (
        requested_max
        if isinstance(requested_max, int)
        and not isinstance(requested_max, bool)
        and requested_max > 0
        else 4
    )
    prompt = RETRIEVAL_GAP_PROMPT.format(
        max_queries=max_queries,
        question=json.dumps(question.strip(), ensure_ascii=False),
        retrieved=json.dumps(retrieved, ensure_ascii=False, indent=2),
    )
    queries: list[str] | None = None
    for parse_attempt in range(3):
        raw = chat_completion(key, args.model, prompt)
        if raw is None:
            return 1
        queries = completion_queries(raw, max_queries)
        if queries is not None:
            break
        if parse_attempt < 2:
            time.sleep(1.0 + parse_attempt)
    print(json.dumps({"queries": queries or []}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
