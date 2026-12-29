"""OpenAI HTTP and environment helpers shared by the tools/ scripts, which import it from sys.path[0]."""
from __future__ import annotations

import json
import os
import random
import re
import ssl
import sys
import time
import urllib.error
import urllib.request
from typing import Any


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


def ssl_context():
    try:
        import certifi

        return ssl.create_default_context(cafile=certifi.where())
    except Exception:
        return ssl.create_default_context()


def completion_text(raw: dict) -> str:
    choices = raw.get("choices") or []
    if not choices:
        return ""
    return ((choices[0].get("message") or {}).get("content") or "").strip()


def completion_queries(raw: dict, max_queries: int) -> list[str] | None:
    text = completion_text(raw)
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text, flags=re.DOTALL)
    try:
        payload = json.loads(text)
    except json.JSONDecodeError:
        return None
    if not isinstance(payload, dict) or not isinstance(payload.get("queries"), list):
        return None
    return [
        query.strip()[:200]
        for query in payload["queries"]
        if isinstance(query, str) and query.strip()
    ][:max_queries]


def json_chat_completion(key: str, model: str, prompt: str) -> dict | None:
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "response_format": {"type": "json_object"},
        "temperature": 0.0,
        "max_tokens": 300,
    }
    http_request = urllib.request.Request(
        os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1") + "/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Authorization": f"Bearer {key}",
            **json.loads(os.getenv("OPENAI_EXTRA_HEADERS", "{}")),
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


LUNA_MODELS = {"gpt-5.6-luna", "gpt-6-luna"}


def text_chat_completion(
    key: str, model: str, prompt: str, base_url: str | None = None
) -> dict[str, Any]:
    body: dict[str, Any] = {"model": model, "messages": [{"role": "user", "content": prompt}]}
    if model in LUNA_MODELS:
        body["reasoning_effort"] = os.getenv("FINCH_MEMORY_OPENAI_REASONING", "medium")
        body["max_completion_tokens"] = 8000
    else:
        body["temperature"] = 0
        body["max_tokens"] = 8000 if "deepseek" in model.lower() else 500
    payload = json.dumps(body).encode("utf-8")
    root = base_url or os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1")
    request = urllib.request.Request(
        root.rstrip("/") + "/chat/completions",
        data=payload,
        headers={
            "Authorization": f"Bearer {key}",
            "User-Agent": "finch/0.1",
            **json.loads(os.getenv("OPENAI_EXTRA_HEADERS", "{}")),
            "Content-Type": "application/json",
        },
        method="POST",
    )
    return post_text_chat_request(request)


def post_text_chat_request(request: urllib.request.Request) -> dict[str, Any]:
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
