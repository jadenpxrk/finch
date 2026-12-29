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


HYPOTHETICAL_ANSWER_PROMPT = """You support a company-knowledge search engine. Write a short plausible internal-company-document passage of 60-100 words that would directly answer the question below. Use concrete vocabulary, entity names, and phrasing typical of such documents. Invent plausible specifics freely. The passage is used only as a search probe and is never shown to users.

Question:
{question}

Return one JSON object with exactly this shape:
{{"passage": "short plausible internal-company-document passage"}}
"""


def main() -> int:
    load_dotenv()
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--model",
        default=os.getenv("ENTERPRISERAG_HYPOTHETICAL_MODEL", "gpt-4.1-mini"),
    )
    args = parser.parse_args()
    if args.model != "gpt-4.1-mini":
        print(
            "EnterpriseRAG hypothetical answers are locked to gpt-4.1-mini",
            file=sys.stderr,
        )
        return 2

    try:
        request = json.load(sys.stdin)
    except (json.JSONDecodeError, UnicodeDecodeError) as error:
        print(f"hypothetical answer requires a JSON request: {error}", file=sys.stderr)
        return 2
    if not isinstance(request, dict):
        print("hypothetical answer requires a JSON object", file=sys.stderr)
        return 2
    if request.get("purpose") != "hypothetical-answer":
        print("hypothetical answer requires purpose=hypothetical-answer", file=sys.stderr)
        return 2
    question = request.get("question")
    if not isinstance(question, str) or not question.strip():
        print("hypothetical answer requires a non-empty question", file=sys.stderr)
        return 2

    key = os.getenv("OPENAI_API_KEY")
    if not key:
        print("OPENAI_API_KEY is required", file=sys.stderr)
        return 2

    prompt = HYPOTHETICAL_ANSWER_PROMPT.format(
        question=json.dumps(question.strip(), ensure_ascii=False),
    )
    passage: str | None = None
    for parse_attempt in range(3):
        raw = chat_completion(key, args.model, prompt)
        if raw is None:
            return 1
        passage = completion_passage(raw)
        if passage is not None:
            break
        if parse_attempt < 2:
            time.sleep(1.0 + parse_attempt)
    print(json.dumps({"passage": passage or ""}, ensure_ascii=False))
    return 0


def chat_completion(key: str, model: str, prompt: str) -> dict | None:
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "response_format": {"type": "json_object"},
        "temperature": 0.0,
        "max_tokens": 220,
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


def completion_passage(raw: dict) -> str | None:
    text = completion_text(raw)
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text, flags=re.DOTALL)
    try:
        payload = json.loads(text)
    except json.JSONDecodeError:
        return None
    if not isinstance(payload, dict):
        return None
    passage = payload.get("passage")
    if not isinstance(passage, str) or not passage.strip():
        return None
    return passage.strip()[:600]


if __name__ == "__main__":
    raise SystemExit(main())
