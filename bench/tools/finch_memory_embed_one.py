#!/usr/bin/env python3
"""Embed one text from stdin with the OpenAI embeddings API and print {"vector": [...]}."""
from __future__ import annotations

import json
import os
import sys
import time
import urllib.error
import urllib.request

from finch_memory_http import load_dotenv, ssl_context


def main() -> int:
    load_dotenv()
    model = os.getenv("FINCH_MEMORY_EMBED_MODEL", "text-embedding-3-large")
    dimensions = int(os.getenv("FINCH_MEMORY_EMBED_DIMENSIONS", "3072"))
    key = os.environ["OPENAI_API_KEY"]
    text = sys.stdin.read()
    body = json.dumps({"model": model, "input": [text], "dimensions": dimensions}).encode("utf-8")
    request = urllib.request.Request(
        "https://api.openai.com/v1/embeddings",
        data=body,
        headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
        method="POST",
    )
    delay = 1.0
    for attempt in range(6):
        try:
            with urllib.request.urlopen(request, timeout=120, context=ssl_context()) as response:
                payload = json.loads(response.read().decode("utf-8"))
            vector = payload["data"][0]["embedding"]
            print(json.dumps({"vector": vector}))
            return 0
        except (urllib.error.URLError, urllib.error.HTTPError, KeyError, json.JSONDecodeError) as error:
            print(f"embedding attempt {attempt + 1} failed: {error}", file=sys.stderr)
            time.sleep(delay)
            delay = min(delay * 2, 30)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
