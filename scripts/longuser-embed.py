#!/usr/bin/env python3
"""Embed every turn and question of a MemoryStress-format dataset into a bench embedding cache.

usage: longuser-embed.py <dataset.json> <cache.jsonl>

The bench embeds texts the cache does not hold through FINCH_MEMORY_EMBED_FALLBACK_CMD, one call
each; this batch covers the bulk so a run needs few of those calls.
"""
import json
import os
import sys
import urllib.request

MODEL = "text-embedding-3-small"


def fnv1a(text: str) -> str:
    value = 0xCBF29CE484222325
    for byte in text.encode():
        value = ((value ^ byte) * 0x100000001B3) & 0xFFFFFFFFFFFFFFFF
    return f"{value:016x}"


def embed(texts: list[str]) -> list[list[float]]:
    request = urllib.request.Request(
        "https://api.openai.com/v1/embeddings",
        data=json.dumps({"model": MODEL, "input": texts, "dimensions": 1536}).encode(),
        headers={"Authorization": f"Bearer {os.environ['OPENAI_API_KEY']}", "Content-Type": "application/json"},
    )
    with urllib.request.urlopen(request, timeout=300) as response:
        return [row["embedding"] for row in json.loads(response.read())["data"]]


def main() -> int:
    data = json.load(open(sys.argv[1]))
    texts = {turn["content"] for session in data["sessions"] for turn in session["turns"] if turn["content"].strip()}
    texts |= {question["question"] for question in data["questions"]}
    texts = sorted(texts)
    with open(sys.argv[2], "w") as out:
        for start in range(0, len(texts), 256):
            batch = texts[start:start + 256]
            for text, vector in zip(batch, embed(batch)):
                out.write(json.dumps({"text_hash": fnv1a(text), "model": MODEL, "vector": vector}) + "\n")
    print(f"embedded {len(texts)} texts")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
