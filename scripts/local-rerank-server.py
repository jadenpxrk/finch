#!/usr/bin/env python3
from __future__ import annotations

import argparse
from collections import OrderedDict
import json
import os
import queue
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any


class TransformersScorer:
    def __init__(self, model_name: str, device: str, max_length: int) -> None:
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self.torch = torch
        self.device = device
        self.max_length = max_length
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        dtype = torch.float16 if device in ("cuda", "mps") else torch.float32
        self.model = AutoModelForSequenceClassification.from_pretrained(
            model_name,
            dtype=dtype,
        )
        self.model.to(device)
        self.model.eval()

    def score_batch(self, query: str, docs: list[str]) -> list[float]:
        inputs = self.tokenizer(
            [query] * len(docs),
            docs,
            padding=True,
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt",
        )
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        with self.torch.inference_mode():
            logits = self.model(**inputs).logits
            if logits.ndim > 1:
                logits = logits.squeeze(-1)
            values = logits.float().cpu().tolist()
        if isinstance(values, float):
            return [values]
        return [float(v) for v in values]


class RerankEngine:
    def __init__(
        self,
        model_name: str,
        threads: int,
        max_length: int,
        replicas: int,
        batch_size: int,
        cache_size: int,
        device: str,
    ) -> None:
        self.model_name = model_name
        self.batch_size = max(1, batch_size)
        self.cache_size = max(0, cache_size)
        self.cache_lock = threading.Lock()
        self.cache: OrderedDict[tuple[str, str], float] = OrderedDict()
        self.pool: queue.Queue[Any] = queue.Queue()
        self.backend = ""
        resolved_device = self._resolve_device(device)
        actual_replicas = 1 if resolved_device in ("cuda", "mps") else max(1, replicas)
        for _ in range(actual_replicas):
            model, backend = self._load_model(model_name, threads, max_length, resolved_device)
            self.backend = backend
            self.pool.put(model)

    @staticmethod
    def _resolve_device(requested: str) -> str:
        if requested != "auto":
            return requested
        try:
            import torch

            if torch.cuda.is_available():
                return "cuda"
            if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
                return "mps"
        except Exception:
            pass
        return "cpu"

    @staticmethod
    def _load_model(
        model_name: str, threads: int, max_length: int, device: str
    ) -> tuple[Any, str]:
        if device in ("cuda", "mps"):
            return TransformersScorer(model_name, device, max_length), f"transformers:{device}"
        try:
            from fastembed.rerank.cross_encoder import TextCrossEncoder

            model: Any = TextCrossEncoder(model_name=model_name, threads=threads)
            inner = getattr(model, "model", None)
            tok = getattr(inner, "tokenizer", None)
            if tok is not None and hasattr(tok, "enable_truncation") and max_length > 0:
                tok.enable_truncation(max_length=max_length)
            return model, "fastembed"
        except Exception:
            return TransformersScorer(model_name, "cpu", max_length), "transformers:cpu"

    def score(self, query: str, documents: list[str]) -> list[float]:
        if not documents:
            return []
        t0 = time.time()
        out: list[float | None] = [None] * len(documents)
        missing_by_doc: dict[str, list[int]] = {}
        with self.cache_lock:
            for idx, doc in enumerate(documents):
                key = (query, doc)
                cached = self.cache.get(key)
                if cached is not None:
                    self.cache.move_to_end(key)
                    out[idx] = cached
                else:
                    missing_by_doc.setdefault(doc, []).append(idx)

        missing_docs = sorted(missing_by_doc.keys(), key=len)
        if missing_docs:
            computed: list[float] = []
            model = self.pool.get()
            try:
                for start in range(0, len(missing_docs), self.batch_size):
                    chunk = missing_docs[start : start + self.batch_size]
                    if self.backend == "fastembed":
                        scores = model.rerank(query, chunk, batch_size=len(chunk))
                    else:
                        scores = model.score_batch(query, chunk)
                    computed.extend(float(s) for s in scores)
            finally:
                self.pool.put(model)

            with self.cache_lock:
                for doc, val in zip(missing_docs, computed):
                    for idx in missing_by_doc[doc]:
                        out[idx] = val
                    if self.cache_size > 0:
                        key = (query, doc)
                        self.cache[key] = val
                        self.cache.move_to_end(key)
                while len(self.cache) > self.cache_size:
                    self.cache.popitem(last=False)

        elapsed_ms = int((time.time() - t0) * 1000)
        print(
            f"rerank n={len(documents)} miss={len(missing_docs)} ms={elapsed_ms}",
            flush=True,
        )
        return [float(v) if v is not None else 0.0 for v in out]


def make_handler(engine: RerankEngine) -> type[BaseHTTPRequestHandler]:
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            return

        def send_json(self, code: int, payload: Any) -> None:
            body = json.dumps(payload).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:
            if self.path == "/health":
                self.send_json(
                    200,
                    {"status": "ok", "model": engine.model_name, "backend": engine.backend},
                )
                return
            self.send_json(404, {"error": "not found"})

        def do_POST(self) -> None:
            if self.path not in ("/rerank", "/"):
                self.send_json(404, {"error": "not found"})
                return
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length)
            try:
                req = json.loads(raw)
                query = str(req["query"])
                documents = [str(d) for d in req["documents"]]
            except Exception as err:
                self.send_json(400, {"error": str(err)})
                return
            scores = engine.score(query, documents)
            self.send_json(200, scores)

    return Handler


def main() -> int:
    ap = argparse.ArgumentParser(description="Local cross-encoder HTTP reranker for FINCH_RERANK_URL.")
    ap.add_argument("--model", default="BAAI/bge-reranker-v2-m3")
    ap.add_argument("--device", choices=("auto", "cpu", "cuda", "mps"), default="auto")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8787)
    ap.add_argument("--threads", type=int, default=max(1, (os.cpu_count() or 4) // 2))
    ap.add_argument("--replicas", type=int, default=2)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--max-length", type=int, default=512)
    ap.add_argument("--cache-size", type=int, default=50_000)
    args = ap.parse_args()
    t0 = time.time()
    engine = RerankEngine(
        args.model,
        args.threads,
        args.max_length,
        args.replicas,
        args.batch_size,
        args.cache_size,
        args.device,
    )
    print(
        f"ready backend={engine.backend} model={engine.model_name} "
        f"max_length={args.max_length} batch_size={args.batch_size} "
        f"listen=http://{args.host}:{args.port}/rerank load={time.time() - t0:.1f}s",
        flush=True,
    )
    server = ThreadingHTTPServer((args.host, args.port), make_handler(engine))
    server.serve_forever()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
