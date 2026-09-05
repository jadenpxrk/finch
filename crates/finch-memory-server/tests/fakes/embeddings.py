#!/usr/bin/env python3
"""Fake embeddings: deterministic FNV-1a bag of words, matching the Rust hash fallback."""
import json
import re
import sys

DEFAULT_DIM = int(sys.argv[1]) if len(sys.argv) > 1 else 256


def embed(text: str, dim: int) -> list[float]:
    out = [0.0] * dim
    for term in re.split(r"[^0-9a-zA-Z]+", text):
        if not term:
            continue
        h = 0xCBF29CE484222325
        for byte in term.lower().encode("utf-8"):
            h ^= byte
            h = (h * 0x100000001B3) & 0xFFFFFFFFFFFFFFFF
        out[h % dim] += 1.0
    norm = sum(value * value for value in out) ** 0.5
    return [value / norm for value in out] if norm else out


request = json.load(sys.stdin)
# The caller's configured width wins, exactly as the real tool forwards `dim` to OpenAI.
dim = request.get("dim") or DEFAULT_DIM
print(json.dumps({"vectors": [embed(text, dim) for text in request.get("texts", [])]}))
