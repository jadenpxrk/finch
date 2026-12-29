#!/usr/bin/env python3
"""Query embedder for FINCH_EMBED_COMMAND with SQLite cache + OpenAI fallback."""
import hashlib
import json
import os
import sqlite3
import struct
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

DB_PATH = Path(os.environ.get("FINCH_QUERY_EMBED_DB", "/home/ubuntu/work/query-embed-cache.sqlite"))
API_URL = "https://api.openai.com/v1/embeddings"
MODEL = os.environ.get("FINCH_EMBED_MODEL", "text-embedding-3-large")
MAX_ITEM_CHARS = 20_000
MAX_BATCH_CHARS = 80_000


def key_of(text: str) -> str:
    return hashlib.sha256(f"{MODEL}\0{text}".encode("utf-8")).hexdigest()


def pack_vec(vec: list[float]) -> bytes:
    return struct.pack(f"<{len(vec)}f", *vec)


def unpack_vec(blob: bytes) -> list[float]:
    n = len(blob) // 4
    return list(struct.unpack(f"<{n}f", blob))


def open_db() -> sqlite3.Connection:
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(DB_PATH), timeout=30.0)
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA synchronous=NORMAL")
    conn.execute("CREATE TABLE IF NOT EXISTS embeddings (key TEXT PRIMARY KEY, vec BLOB NOT NULL)")
    return conn


def load_cache(conn: sqlite3.Connection, keys: list[str]) -> dict[str, list[float]]:
    unique = list(dict.fromkeys(keys))
    if not unique:
        return {}
    placeholders = ",".join("?" for _ in unique)
    rows = conn.execute(f"SELECT key, vec FROM embeddings WHERE key IN ({placeholders})", unique).fetchall()
    return {k: unpack_vec(blob) for k, blob in rows}


def save_cache(conn: sqlite3.Connection, entries: list[tuple[str, list[float]]]) -> None:
    if not entries:
        return
    with conn:
        conn.executemany(
            "INSERT OR REPLACE INTO embeddings (key, vec) VALUES (?, ?)",
            [(k, pack_vec(v)) for k, v in entries],
        )


def embed_openai_batch(api_key: str, texts: list[str]) -> list[list[float]]:
    payload = json.dumps({"model": MODEL, "input": texts}).encode("utf-8")
    wait = 2.0
    for _ in range(6):
        req = urllib.request.Request(
            API_URL,
            data=payload,
            headers={
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=60) as resp:
                data = json.loads(resp.read().decode("utf-8"))
                rows = sorted(data["data"], key=lambda r: r["index"])
                return [r["embedding"] for r in rows]
        except urllib.error.HTTPError as err:
            if err.code in (429, 500, 502, 503):
                time.sleep(wait)
                wait = min(wait * 2, 30.0)
                continue
            raise
    raise RuntimeError("OpenAI embeddings failed after retries")


def embed_openai(texts: list[str]) -> list[list[float]]:
    api_key = os.environ.get("OPENAI_API_KEY", "")
    if not api_key:
        raise RuntimeError("OPENAI_API_KEY is not set")
    out: list[list[float]] = []
    batch: list[str] = []
    batch_chars = 0
    for raw in texts:
        clipped = raw[:MAX_ITEM_CHARS] if len(raw) > MAX_ITEM_CHARS else raw
        if not clipped.strip():
            clipped = " "
        if batch and (batch_chars + len(clipped) > MAX_BATCH_CHARS or len(batch) >= 64):
            out.extend(embed_openai_batch(api_key, batch))
            batch = []
            batch_chars = 0
        batch.append(clipped)
        batch_chars += len(clipped)
    if batch:
        out.extend(embed_openai_batch(api_key, batch))
    return out


def main() -> None:
    texts: list[str] = json.loads(sys.stdin.read())
    keys = [key_of(t) for t in texts]
    conn = open_db()
    try:
        cached = load_cache(conn, keys)
        missing_idx = [i for i, k in enumerate(keys) if k not in cached]
        if missing_idx:
            missing_texts = [texts[i] for i in missing_idx]
            vecs = embed_openai(missing_texts)
            to_save = []
            for idx, vec in zip(missing_idx, vecs):
                cached[keys[idx]] = vec
                to_save.append((keys[idx], vec))
            save_cache(conn, to_save)
    finally:
        conn.close()
    print(json.dumps([cached[k] for k in keys]))


if __name__ == "__main__":
    main()
