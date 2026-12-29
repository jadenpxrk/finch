#!/usr/bin/env python3
"""Query / HyDE expander for FINCH_EXPAND_COMMAND using Claude Haiku 5.5."""
import json
import os
import re
import sys
import time
import urllib.error
import urllib.request

API_URL = "https://api.anthropic.com/v1/messages"
MODEL = os.environ.get("FINCH_EXPAND_MODEL", "claude-haiku-5-5")

SYSTEM = (
    "You expand an enterprise search query into 3 short alternate search queries to improve "
    "recall when the user paraphrases internal documents. Write: "
    "(1) a concise technical/engineering phrasing using concrete domain jargon, acronyms, or "
    "system names that an internal PR, RFC, Slack thread, or design doc would use; "
    "(2) a concise operational/business phrasing (ticket, CRM note, call summary, runbook, or "
    "email wording); "
    "(3) a 1-sentence hypothetical excerpt of the document that would directly answer the question. "
    "Return ONLY a JSON array of 3 strings, with no markdown or extra text."
)


def expand_query(api_key: str, query: str) -> tuple[list[str], dict]:
    payload = json.dumps(
        {
            "model": MODEL,
            "max_tokens": 1024,
            "system": SYSTEM,
            "output_config": {"effort": "low"},
            "messages": [{"role": "user", "content": f"Question: {query}"}],
        }
    ).encode("utf-8")
    wait = 2.0
    for _ in range(5):
        req = urllib.request.Request(
            API_URL,
            data=payload,
            headers={
                "x-api-key": api_key,
                "anthropic-version": "2023-06-01",
                "content-type": "application/json",
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=45) as resp:
                body = json.loads(resp.read().decode("utf-8"))
                usage = body.get("usage") or {}
                text = "".join(
                    b.get("text", "")
                    for b in body.get("content", [])
                    if b.get("type") == "text"
                )
                match = re.search(r"\[.*\]", text, re.DOTALL)
                if match:
                    arr = json.loads(match.group(0))
                    out = [str(x).strip() for x in arr if isinstance(x, str) and x.strip()]
                    return out[:3], usage
                return [], usage
        except urllib.error.HTTPError as err:
            if err.code in (429, 500, 502, 503, 529):
                time.sleep(wait)
                wait = min(wait * 2, 20.0)
                continue
            return [], {}
        except Exception:
            time.sleep(wait)
            wait = min(wait * 2, 20.0)
    return [], {}


def main() -> None:
    payload = json.loads(sys.stdin.read())
    query = str(payload.get("query") or "").strip()
    if not query:
        print("[]")
        return
    api_key = os.environ.get("ANTHROPIC_API_KEY", "")
    queries: list[str] = []
    usage: dict = {}
    if api_key:
        queries, usage = expand_query(api_key, query)
    log_path = os.environ.get("FINCH_EXPAND_LOG")
    if log_path and usage:
        try:
            with open(log_path, "a", encoding="utf-8") as f:
                f.write(json.dumps({"n": len(queries), "usage": usage}) + "\n")
        except Exception:
            pass
    print(json.dumps(queries))


if __name__ == "__main__":
    main()
