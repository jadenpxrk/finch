#!/usr/bin/env python3
from __future__ import annotations

import argparse
import http.client
import json
import os
import random
import struct
import sys
import time
import urllib.error
import urllib.request
from collections.abc import Iterator
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from pathlib import Path
from typing import Any

from finch_memory_http import load_dotenv, ssl_context


DEFAULT_EMBEDDING_MODEL = "text-embedding-3-small"
TEXT_HASH_PREFIX = '{"text_hash":"'


def main() -> int:
    load_dotenv()
    parser = argparse.ArgumentParser(
        description="Build Finch benchmark embedding-cache JSONL with OpenAI embeddings."
    )
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--input", type=Path)
    source.add_argument("--extractor-cache-dir", type=Path)
    source.add_argument("--query-expander-cache-dir", type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--model", default=os.getenv("FINCH_MEMORY_EMBEDDING_MODEL", DEFAULT_EMBEDDING_MODEL))
    parser.add_argument("--dimensions", type=int)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument(
        "--binary-f32",
        action="store_true",
        help="Write compact float32 vectors with .hashes and .meta.json sidecars.",
    )
    args = parser.parse_args()

    key = os.getenv("OPENAI_API_KEY")
    if not key:
        print("OPENAI_API_KEY is required", file=sys.stderr)
        return 2
    if args.batch_size <= 0:
        print("--batch-size must be positive", file=sys.stderr)
        return 2
    if args.dimensions is not None and args.dimensions <= 0:
        print("--dimensions must be positive", file=sys.stderr)
        return 2
    if args.workers <= 0:
        print("--workers must be positive", file=sys.stderr)
        return 2
    if args.binary_f32 and args.dimensions is None:
        print("--binary-f32 requires --dimensions", file=sys.stderr)
        return 2

    if args.input is not None:
        records = iter_embedding_inputs(args.input)
    elif args.extractor_cache_dir is not None:
        records = iter_extractor_claim_inputs(args.extractor_cache_dir)
    else:
        records = iter_query_expander_inputs(args.query_expander_cache_dir)
    write_embeddings(args, key, records)
    return 0


def write_embeddings(args: argparse.Namespace, key: str, records: Iterator[dict[str, str]]) -> None:
    args.out.parent.mkdir(parents=True, exist_ok=True)
    if args.binary_f32:
        done = prepare_binary_output(args.out, args.model, args.dimensions)
        vector_out = args.out.open("ab")
        hash_out = binary_hash_path(args.out).open("ab")
    else:
        done = existing_hashes(args.out)
        vector_out = args.out.open("a", encoding="utf-8")
        hash_out = None
    embedded = 0
    with vector_out as out:
        if hash_out is not None:
            hash_out.__enter__()
        try:
            with ThreadPoolExecutor(max_workers=args.workers) as executor:
                pending: set[Future] = set()
                for batch in iter_pending_batches(records, done, args.batch_size):
                    pending.add(
                        executor.submit(
                            embed_records, key, args.model, args.dimensions, batch
                        )
                    )
                    if len(pending) < args.workers:
                        continue
                    embedded += write_completed_batches(
                        out, pending, hash_out, args.dimensions
                    )
                    print(f"embedded {embedded}", file=sys.stderr)
                while pending:
                    embedded += write_completed_batches(
                        out, pending, hash_out, args.dimensions
                    )
                    print(f"embedded {embedded}", file=sys.stderr)
        finally:
            if hash_out is not None:
                hash_out.__exit__(None, None, None)


def iter_embedding_inputs(path: Path) -> Iterator[dict[str, str]]:
    with path.open(encoding="utf-8") as fh:
        for line_no, line in enumerate(fh, start=1):
            if not line.strip():
                continue
            value = json.loads(line)
            text_hash = value.get("text_hash")
            text = value.get("text")
            if not isinstance(text_hash, str) or not isinstance(text, str):
                raise SystemExit(f"{path}:{line_no}: expected text_hash and text strings")
            yield {"text_hash": text_hash, "text": text}


def iter_extractor_claim_inputs(path: Path) -> Iterator[dict[str, str]]:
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
            yield {"text_hash": text_hash, "text": text}


def iter_query_expander_inputs(path: Path) -> Iterator[dict[str, str]]:
    seen = set()
    for cache_path in sorted(path.glob("*.json")):
        value = json.loads(cache_path.read_text(encoding="utf-8"))
        purpose = value.get("purpose")
        if purpose not in {
            "query-expander",
            "retrieval-gap",
            "hypothetical-answer",
        }:
            continue
        response = value.get("response")
        if not isinstance(response, dict):
            continue
        if purpose == "hypothetical-answer":
            passage = response.get("passage")
            if not isinstance(passage, str):
                continue
            text = passage.strip()
            if not text:
                continue
            text_hash = fnv1a_hex(text)
            if text_hash in seen:
                continue
            seen.add(text_hash)
            yield {"text_hash": text_hash, "text": text}
            continue
        queries = response.get("queries")
        if not isinstance(queries, list):
            continue
        for query in queries:
            if not isinstance(query, str):
                continue
            text = query.strip()
            if not text:
                continue
            text_hash = fnv1a_hex(text)
            if text_hash in seen:
                continue
            seen.add(text_hash)
            yield {"text_hash": text_hash, "text": text}


def iter_pending_batches(
    records: Iterator[dict[str, str]], done: set[str], batch_size: int
) -> Iterator[list[dict[str, str]]]:
    batch = []
    for record in records:
        if record["text_hash"] in done:
            continue
        done.add(record["text_hash"])
        batch.append(record)
        if len(batch) == batch_size:
            yield batch
            batch = []
    if batch:
        yield batch


def embed_records(
    key: str,
    model: str,
    dimensions: int | None,
    batch: list[dict[str, str]],
) -> tuple[str, list[dict[str, str]], list[list[float]]]:
    vectors = embed_batch(
        key, model, dimensions, [record["text"] for record in batch]
    )
    return model, batch, vectors


def write_completed_batches(
    out, pending: set[Future], hash_out=None, dimensions: int | None = None
) -> int:
    completed, _ = wait(pending, return_when=FIRST_COMPLETED)
    embedded = 0
    for future in completed:
        pending.remove(future)
        model, batch, vectors = future.result()
        if hash_out is not None:
            hashes = []
            for record, vector in zip(batch, vectors, strict=True):
                if len(vector) != dimensions:
                    raise SystemExit(
                        f"embedding dimension {len(vector)} does not match {dimensions}"
                    )
                out.write(struct.pack(f"<{dimensions}f", *vector))
                hashes.append(int(record["text_hash"], 16))
            out.flush()
            hash_out.write(struct.pack(f"<{len(hashes)}Q", *hashes))
            hash_out.flush()
        else:
            for record, vector in zip(batch, vectors, strict=True):
                out.write(
                    json.dumps(
                        {
                            "text_hash": record["text_hash"],
                            "model": model,
                            "vector": vector,
                        },
                        separators=(",", ":"),
                    )
                )
                out.write("\n")
        embedded += len(batch)
    if embedded:
        out.flush()
    return embedded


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
            if line.startswith(TEXT_HASH_PREFIX):
                end = line.find('"', len(TEXT_HASH_PREFIX))
                if end != -1:
                    out.add(line[len(TEXT_HASH_PREFIX) : end])
                    continue
            if not line.strip():
                continue
            value = json.loads(line)
            if isinstance(value.get("text_hash"), str):
                out.add(value["text_hash"])
    return out


def binary_hash_path(path: Path) -> Path:
    return Path(f"{path}.hashes")


def binary_meta_path(path: Path) -> Path:
    return Path(f"{path}.meta.json")


def prepare_binary_output(path: Path, model: str, dimensions: int) -> set[str]:
    hash_path = binary_hash_path(path)
    meta_path = binary_meta_path(path)
    existing = [candidate.exists() for candidate in (path, hash_path, meta_path)]
    if any(existing) and not all(existing):
        raise SystemExit(
            f"incomplete binary embedding cache: expected {path}, {hash_path}, and {meta_path}"
        )
    if not any(existing):
        path.touch()
        hash_path.touch()
        meta_path.write_text(
            json.dumps(
                {
                    "format": "finch-embedding-f32le-v1",
                    "model": model,
                    "dimensions": dimensions,
                },
                separators=(",", ":"),
            ),
            encoding="utf-8",
        )
        return set()

    metadata = json.loads(meta_path.read_text(encoding="utf-8"))
    expected = {
        "format": "finch-embedding-f32le-v1",
        "model": model,
        "dimensions": dimensions,
    }
    if metadata != expected:
        raise SystemExit(
            f"binary embedding metadata mismatch: found {metadata!r}, expected {expected!r}"
        )

    vector_bytes = dimensions * 4
    hash_bytes = hash_path.stat().st_size
    if hash_bytes % 8:
        hash_bytes -= hash_bytes % 8
        with hash_path.open("r+b") as hashes:
            hashes.truncate(hash_bytes)
    completed = hash_bytes // 8
    vector_size = path.stat().st_size
    completed = min(completed, vector_size // vector_bytes)
    with hash_path.open("r+b") as hashes:
        hashes.truncate(completed * 8)
    with path.open("r+b") as vectors:
        vectors.truncate(completed * vector_bytes)

    data = hash_path.read_bytes()
    return {f"{value:016x}" for (value,) in struct.iter_unpack("<Q", data)}


def embed_batch(
    key: str, model: str, dimensions: int | None, texts: list[str]
) -> list[list[float]]:
    body: dict[str, Any] = {"model": model, "input": texts}
    if dimensions is not None:
        body["dimensions"] = dimensions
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
    max_attempts = 20
    for attempt in range(max_attempts):
        try:
            with urllib.request.urlopen(request, timeout=120, context=ssl_context()) as response:
                return json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as err:
            message = err.read().decode("utf-8", errors="replace")
            if (err.code != 429 and not 500 <= err.code < 600) or attempt == max_attempts - 1:
                raise SystemExit(message) from err
        except (
            ConnectionError,
            TimeoutError,
            http.client.IncompleteRead,
            urllib.error.URLError,
        ) as err:
            if attempt == max_attempts - 1:
                raise SystemExit(str(err)) from err
        delay = min(30.0, 0.5 * (2**attempt))
        time.sleep(delay + random.uniform(0.0, delay * 0.25))
    raise SystemExit("embedding request failed")


if __name__ == "__main__":
    raise SystemExit(main())
