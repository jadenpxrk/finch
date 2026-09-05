#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import ssl
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any


DEFAULT_EMBEDDING_MODEL = "text-embedding-3-small"


def main() -> int:
    load_dotenv()
    parser = argparse.ArgumentParser(
        description="Build Finch benchmark embedding-cache JSONL with OpenAI embeddings."
    )
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument(
        "--stdin",
        action="store_true",
        help='Read {"texts": [...]} on stdin and print {"vectors": [[...], ...]} on stdout.',
    )
    source.add_argument("--input", type=Path)
    source.add_argument("--extractor-cache-dir", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--model", default=os.getenv("FINCH_MEMORY_EMBEDDING_MODEL", DEFAULT_EMBEDDING_MODEL))
    parser.add_argument("--batch-size", type=int, default=128)
    args = parser.parse_args()

    key = os.getenv("OPENAI_API_KEY")
    if not key:
        print("OPENAI_API_KEY is required", file=sys.stderr)
        return 2
    if args.batch_size <= 0:
        print("--batch-size must be positive", file=sys.stderr)
        return 2

    if args.stdin:
        request = json.load(sys.stdin)
        texts = request.get("texts")
        if not isinstance(texts, list) or not all(isinstance(text, str) for text in texts):
            print("stdin request needs a texts array of strings", file=sys.stderr)
            return 2
        dim = request.get("dim")
        if dim is not None and (not isinstance(dim, int) or dim <= 0):
            print("stdin request dim must be a positive integer", file=sys.stderr)
            return 2
        vectors = []
        for start in range(0, len(texts), args.batch_size):
            vectors.extend(
                embed_batch(key, args.model, texts[start : start + args.batch_size], dim)
            )
        print(json.dumps({"vectors": vectors}, separators=(",", ":")))
        return 0

    if args.out is None:
        print("--out is required unless --stdin is used", file=sys.stderr)
        return 2
    records = (
        load_embedding_inputs(args.input)
        if args.input is not None
        else load_extractor_claim_inputs(args.extractor_cache_dir)
    )
    done = existing_hashes(args.out)
    pending = [record for record in records if record["text_hash"] not in done]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("a", encoding="utf-8") as out:
        for start in range(0, len(pending), args.batch_size):
            batch = pending[start : start + args.batch_size]
            vectors = embed_batch(key, args.model, [record["text"] for record in batch])
            for record, vector in zip(batch, vectors, strict=True):
                out.write(
                    json.dumps(
                        {
                            "text_hash": record["text_hash"],
                            "model": args.model,
                            "vector": vector,
                        },
                        separators=(",", ":"),
                    )
                )
                out.write("\n")
            out.flush()
            print(f"embedded {min(start + len(batch), len(pending))}/{len(pending)}", file=sys.stderr)
    return 0


def load_embedding_inputs(path: Path) -> list[dict[str, str]]:
    seen = set()
    out = []
    with path.open(encoding="utf-8") as fh:
        for line_no, line in enumerate(fh, start=1):
            if not line.strip():
                continue
            value = json.loads(line)
            text_hash = value.get("text_hash")
            text = value.get("text")
            if not isinstance(text_hash, str) or not isinstance(text, str):
                raise SystemExit(f"{path}:{line_no}: expected text_hash and text strings")
            if text_hash in seen:
                continue
            seen.add(text_hash)
            out.append({"text_hash": text_hash, "text": text})
    return out


def load_extractor_claim_inputs(path: Path) -> list[dict[str, str]]:
    seen = set()
    out = []
    for cache_path in sorted(path.glob("extractor-*.json")):
        value = json.loads(cache_path.read_text(encoding="utf-8"))
        response = value.get("response")
        if not isinstance(response, dict):
            continue
        for claim in response.get("claims", []):
            text = claim.get("text") if isinstance(claim, dict) else None
            if not isinstance(text, str) or not text:
                continue
            text_hash = fnv1a_hex(text)
            if text_hash in seen:
                continue
            seen.add(text_hash)
            out.append({"text_hash": text_hash, "text": text})
    return out


def fnv1a_hex(text: str) -> str:
    value = 0xCBF29CE484222325
    for byte in text.encode("utf-8"):
        value ^= byte
        value = (value * 0x100000001B3) & 0xFFFFFFFFFFFFFFFF
    return f"{value:016x}"


def existing_hashes(path: Path) -> set[str]:
    if not path.exists():
        return set()
    out = set()
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                value = json.loads(line)
                if isinstance(value.get("text_hash"), str):
                    out.add(value["text_hash"])
    return out


def embed_batch(
    key: str, model: str, texts: list[str], dim: int | None = None
) -> list[list[float]]:
    body: dict[str, Any] = {"model": model, "input": texts}
    if dim is not None:
        body["dimensions"] = dim
    payload = json.dumps(body).encode("utf-8")
    request = urllib.request.Request(
        "https://api.openai.com/v1/embeddings",
        data=payload,
        headers={
            "Authorization": f"Bearer {key}",
            "Content-Type": "application/json",
        },
        method="POST",
    )
    response = post_with_retries(request)
    data = sorted(response["data"], key=lambda item: item["index"])
    return [item["embedding"] for item in data]


def post_with_retries(request: urllib.request.Request) -> dict[str, Any]:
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
    raise SystemExit("embedding request failed")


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
