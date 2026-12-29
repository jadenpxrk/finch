#!/usr/bin/env python3
"""Listwise reranker for FINCH_RERANK_COMMAND using Claude Haiku 5.5."""
import json
import os
import re
import sys
import time
import urllib.error
import urllib.request

API_URL = "https://api.anthropic.com/v1/messages"
MODEL = os.environ.get("FINCH_RERANK_MODEL", "claude-haiku-5-5")
TOP_K = int(os.environ.get("FINCH_RERANK_TOPK", "25"))
MAX_DOC_CHARS = int(os.environ.get("FINCH_RERANK_DOC_CHARS", "1200"))

SYSTEM = (
    "You are an enterprise search reranker. Given a user question and numbered candidate "
    "documents [0..N-1], select the documents most likely to contain the exact answer "
    "(including paraphrased wording, alternate technical terminology, or supporting multi-document "
    "policies/tickets). Evaluate all document types equally (notes, Slack threads, emails, call "
    "transcripts, PRs, tickets, and wiki pages) strictly by how directly their content matches "
    "every detail of the question. Return ONLY a JSON array of up to 25 distinct integer indices "
    "ordered from most relevant to least relevant, with no other text."
)


def clip(text: str, max_chars: int) -> str:
    text = " ".join(text.split())
    return text[:max_chars]


def call_anthropic(api_key: str, query: str, docs: list[str]) -> tuple[list[int], dict]:
    lines = [f"[{i}] {clip(doc, MAX_DOC_CHARS)}" for i, doc in enumerate(docs)]
    user_msg = (
        f"Question: {query}\n\n"
        f"Candidates ({len(docs)} total):\n" + "\n".join(lines) + "\n\n"
        f"Return a JSON array of up to {min(TOP_K, len(docs))} integer indices, most relevant first."
    )
    payload = json.dumps(
        {
            "model": MODEL,
            "max_tokens": 4096,
            "system": SYSTEM,
            "output_config": {"effort": os.environ.get("FINCH_RERANK_EFFORT", "high")},
            "messages": [{"role": "user", "content": user_msg}],
        }
    ).encode("utf-8")
    wait = 2.0
    for _ in range(6):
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
            with urllib.request.urlopen(req, timeout=90) as resp:
                body = json.loads(resp.read().decode("utf-8"))
                usage = body.get("usage") or {}
                text = "".join(
                    b.get("text", "")
                    for b in body.get("content", [])
                    if b.get("type") == "text"
                )
                match = re.search(r"\[[\s\d,]*\]", text)
                if match:
                    raw = json.loads(match.group(0))
                    ranked = []
                    seen = set()
                    for item in raw:
                        if isinstance(item, int) and 0 <= item < len(docs) and item not in seen:
                            seen.add(item)
                            ranked.append(item)
                    return ranked, usage
                return [], usage
        except urllib.error.HTTPError as err:
            if err.code in (429, 500, 502, 503, 529):
                time.sleep(wait)
                wait = min(wait * 2, 30.0)
                continue
            return [], {}
        except Exception:
            time.sleep(wait)
            wait = min(wait * 2, 30.0)
    return [], {}


def main() -> None:
    payload = json.loads(sys.stdin.read())
    query = str(payload.get("query") or "")
    docs = payload.get("documents") or []
    n = len(docs)
    if n == 0:
        print("[]")
        return
    api_key = os.environ.get("ANTHROPIC_API_KEY", "")
    ranked: list[int] = []
    usage: dict = {}
    if api_key:
        ranked, usage = call_anthropic(api_key, query, docs)
    scores = [0.35 / (20.0 + i) for i in range(n)]
    for pos, idx in enumerate(ranked):
        scores[idx] += 1.0 / (10.0 + pos)
    log_path = os.environ.get("FINCH_RERANK_LOG")
    if log_path and usage:
        try:
            with open(log_path, "a", encoding="utf-8") as f:
                f.write(json.dumps({"n": n, "ranked": len(ranked), "usage": usage}) + "\n")
        except Exception:
            pass
    print(json.dumps(scores))


if __name__ == "__main__":
    main()
