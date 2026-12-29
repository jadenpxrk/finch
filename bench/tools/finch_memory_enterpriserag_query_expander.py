#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import sys
import time

from finch_memory_http import completion_queries, json_chat_completion as chat_completion, load_dotenv


QUERY_EXPANDER_PROMPT = """You support a company-knowledge search engine. Produce up to {max_queries} alternative keyword search queries for the question below. Use vocabulary likely to appear in source documents, including synonyms, expanded acronyms, technical or domain terms, and likely entity or feature names. Do not answer the question.

Question:
{question}

Return one JSON object with exactly this shape:
{{"queries": ["alternative keyword query"]}}
"""


def main() -> int:
    load_dotenv()
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--model",
        default=os.getenv("ENTERPRISERAG_EXPANDER_MODEL", "gpt-4.1-mini"),
    )
    args = parser.parse_args()
    if args.model != "gpt-4.1-mini":
        print(
            "EnterpriseRAG query expansion is locked to gpt-4.1-mini",
            file=sys.stderr,
        )
        return 2

    try:
        request = json.load(sys.stdin)
    except (json.JSONDecodeError, UnicodeDecodeError) as error:
        print(f"query expander requires a JSON request: {error}", file=sys.stderr)
        return 2
    if not isinstance(request, dict):
        print("query expander requires a JSON object", file=sys.stderr)
        return 2
    if request.get("purpose") != "query-expansion":
        print("query expander requires purpose=query-expansion", file=sys.stderr)
        return 2
    question = request.get("question")
    if not isinstance(question, str) or not question.strip():
        print("query expander requires a non-empty question", file=sys.stderr)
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
    prompt = QUERY_EXPANDER_PROMPT.format(
        max_queries=max_queries,
        question=json.dumps(question.strip(), ensure_ascii=False),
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
