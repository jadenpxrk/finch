#!/usr/bin/env python3
"""Official MEME answer command.

Environment:
  FINCH_MEMORY_OPENAI_REASONING_EFFORT  reasoning effort for gpt-5 models; default "medium".
"""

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


def main() -> int:
    load_dotenv()
    parser = argparse.ArgumentParser(
        description="Answer Finch MEME packed contexts with the official MEME unified answer prompt."
    )
    parser.add_argument("--model", default=os.getenv("FINCH_MEMORY_MEME_ANSWER_MODEL", DEFAULT_MEME_ANSWER_MODEL))
    args = parser.parse_args()
    if not args.model.startswith((DEFAULT_MEME_ANSWER_MODEL, "gpt-5.6-luna")):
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
    """Render the one official unified prompt. No branch may select another prompt."""
    return UNIFIED_ANSWER_PROMPT.format(
        context=request.get("context", ""),
        question=request.get("question", ""),
    )


def chat_completion(key: str, model: str, prompt: str) -> dict[str, Any]:
    body: dict[str, Any] = {"model": model, "messages": [{"role": "user", "content": prompt}]}
    if model.startswith("gpt-5"):
        body["reasoning_effort"] = os.getenv("FINCH_MEMORY_OPENAI_REASONING_EFFORT", "medium")
        body["max_completion_tokens"] = 16000
    else:
        body["temperature"] = 0
        body["max_tokens"] = 500
    payload = json.dumps(body).encode("utf-8")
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
            with urllib.request.urlopen(request, timeout=900, context=ssl_context()) as response:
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
