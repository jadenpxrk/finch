#!/usr/bin/env python3
"""Rerank and prune EnterpriseRAG top-k source candidates using Anthropic Messages API."""
from __future__ import annotations

import argparse
import concurrent.futures
import datetime
import json
import os
import random
import re
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

from finch_memory_http import ssl_context

RERANK_SCHEMA = {
    "type": "object",
    "properties": {
        "ranked": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "id": {"type": "string"},
                    "score": {"type": "number"},
                },
                "required": ["id", "score"],
                "additionalProperties": False,
            },
        }
    },
    "required": ["ranked"],
    "additionalProperties": False,
}

PROMPT_TEMPLATE = """You support an enterprise search engine over Slack, Jira, Linear, GitHub, Confluence, Gmail, Fireflies, and CRM documents.
Given a user question and candidate documents (each with its path, metadata, and best-matching snippet), score EVERY candidate document from 0 to 10 for how likely the FULL document contains information that directly helps answer the question.

Scoring scale:
- 9-10: Almost certainly a primary source answering the question (matches exact entity, customer, project, date, system, or topic).
- 6-8: Likely relevant or provides part of a multi-document / conflicting-info answer.
- 3-5: Possibly relevant background, weak match, or uncertain from snippet alone.
- 0-2: Clearly unrelated, wrong customer/project/version/date distractor.

Be careful with near-duplicate distractors: pay close attention to exact customer names, dates, PR/ticket numbers, project names, and channel/folder paths. Do not answer the question. Score EVERY listed document ID.

Question:
{question}

Candidate documents:
{candidates}
"""

META_KEYS = (
    "key",
    "pr_number",
    "meeting_id",
    "thread_id",
    "channel",
    "space",
    "project",
    "team",
    "owner_team",
    "customer_company",
    "related_account",
    "call_type",
    "issue_type",
    "status",
    "priority",
    "severity",
    "state",
    "author",
    "creator",
    "reporter",
    "assignee",
    "redwood_owner",
    "mailbox_owner",
    "created_at",
    "recorded_at",
    "first_email_at",
    "last_email_at",
    "updated_at",
    "last_updated",
    "merged_at",
    "due_date",
    "first_message_ts",
    "last_message_ts",
    "original_location",
    "labels",
    "linked_jira",
    "linked_linear",
    "linked_issues",
    "participants",
    "participants_internal",
    "participants_external",
    "redwood_attendees",
    "customer_attendees",
)


def load_anthropic_key() -> str:
    if os.environ.get("ANTHROPIC_API_KEY"):
        return os.environ["ANTHROPIC_API_KEY"].strip()
    env_candidates = [
        os.environ.get("FINCH_ENV_FILE", ""),
        str(Path(__file__).resolve().parents[2] / ".env"),
        os.path.expanduser("~/.config/finch/anthropic.env"),
    ]
    for path in env_candidates:
        if path and os.path.exists(path):
            with open(path, encoding="utf-8") as handle:
                for line in handle:
                    if line.startswith("ANTHROPIC_API_KEY="):
                        return line.split("=", 1)[1].strip().strip('"').strip("'")
    raise SystemExit("ANTHROPIC_API_KEY not found")


def fmt_ts(key: str, val: object) -> str:
    s = str(val).strip()
    if key.endswith("_ts") and re.fullmatch(r"\d{10}(?:\.\d+)?", s):
        try:
            dt = datetime.datetime.fromtimestamp(float(s), tz=datetime.timezone.utc)
            return dt.strftime("%Y-%m-%d")
        except (ValueError, OSError):
            pass
    return s


def extract_doc_metadata(sources_dir: Path, rel_path: str) -> tuple[str, str]:
    path = sources_dir / rel_path
    if not path.is_file():
        return "", ""
    if path.suffix == ".txt":
        try:
            first = next((l.strip() for l in path.read_text(encoding="utf-8", errors="replace").splitlines() if l.strip()), "")
        except OSError:
            first = ""
        return first[:160], f"path={rel_path}"
    try:
        data = json.loads(path.read_text(encoding="utf-8", errors="replace"))
    except (OSError, json.JSONDecodeError):
        return "", f"path={rel_path}"
    title_field = data.get("title_field_name")
    title = str(data.get(title_field, "")).strip()[:200] if isinstance(title_field, str) else ""
    parts = [f"path={rel_path}"]
    content_fields = set(data.get("content_field_names") or [])
    for k in META_KEYS:
        if k in content_fields or k not in data:
            continue
        v = data[k]
        if v is None or v == "" or v == []:
            continue
        if isinstance(v, list):
            rendered = ", ".join(str(x).strip() for x in v[:6] if str(x).strip())
            if len(v) > 6:
                rendered += ", ..."
        else:
            rendered = fmt_ts(k, v)
        if rendered:
            parts.append(f"{k}={rendered[:120]}")
    return title, " | ".join(parts)


def parse_candidates_from_body(body: str) -> list[tuple[str, str]]:
    """Return ordered list of (source_id, snippet) from unhydrated packed body."""
    blocks = re.split(r"(?m)^### Memory \S+\s*$", body)
    out: list[tuple[str, str]] = []
    seen: set[str] = set()
    for block in blocks:
        m = re.search(r"(?m)^source_id:\s*(dsid_[A-Za-z0-9_-]+)\s*$", block)
        if not m:
            continue
        src = m.group(1)
        if src in seen:
            continue
        seen.add(src)
        parts = block.split("\n\n", 1)
        snippet = parts[1].strip() if len(parts) > 1 else block.strip()
        out.append((src, snippet[:500]))
    return out


def call_anthropic_rerank(key: str, model: str, prompt: str) -> dict | None:
    payload = {
        "model": model,
        "max_tokens": 1024,
        "messages": [{"role": "user", "content": prompt}],
        "tools": [
            {
                "name": "emit_scores",
                "description": "Emit relevance scores (0-10) for every candidate document ID.",
                "input_schema": RERANK_SCHEMA,
            }
        ],
        "tool_choice": {"type": "tool", "name": "emit_scores"},
    }
    request = urllib.request.Request(
        "https://api.anthropic.com/v1/messages",
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "x-api-key": key,
            "anthropic-version": "2023-06-01",
            "content-type": "application/json",
        },
        method="POST",
    )
    for attempt in range(12):
        try:
            with urllib.request.urlopen(request, timeout=180, context=ssl_context()) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as error:
            body = error.read().decode("utf-8", errors="replace")
            if error.code not in (429, 500, 502, 503, 529) or attempt == 11:
                print(f"Anthropic HTTP {error.code}: {body[:300]}", file=sys.stderr)
                return None
        except (ConnectionError, TimeoutError, urllib.error.URLError) as error:
            if attempt == 11:
                print(str(error), file=sys.stderr)
                return None
        delay = min(30.0, 0.5 * (2**attempt))
        time.sleep(delay + random.uniform(0.0, delay * 0.25))
    return None


def parse_scores(raw: dict, allowed_ids: list[str]) -> dict[str, float]:
    allowed = set(allowed_ids)
    out: dict[str, float] = {}
    for block in raw.get("content") or []:
        if block.get("type") == "tool_use" and isinstance(block.get("input"), dict):
            ranked = block["input"].get("ranked")
            if isinstance(ranked, list):
                for item in ranked:
                    if not isinstance(item, dict):
                        continue
                    doc_id = item.get("id")
                    score = item.get("score")
                    if isinstance(doc_id, str) and doc_id in allowed and isinstance(score, (int, float)):
                        out[doc_id] = float(score)
    return out


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--src-packed", type=Path, required=True)
    parser.add_argument("--bench-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()

    key = load_anthropic_key()
    sources_dir = args.bench_dir / "generated_data" / "sources"
    uuid_index: dict[str, str] = json.loads(
        (args.bench_dir / "generated_data" / "uuid_index.json").read_text(encoding="utf-8")
    )

    existing: dict[str, dict] = {}
    if args.out.exists():
        for line in args.out.read_text(encoding="utf-8").splitlines():
            if line.strip():
                row = json.loads(line)
                existing[row["case_id"]] = row

    rows = [
        json.loads(line)
        for line in args.src_packed.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]

    meta_cache: dict[str, tuple[str, str]] = {}

    def get_meta(src: str) -> tuple[str, str]:
        if src not in meta_cache:
            rel = uuid_index.get(src, "")
            meta_cache[src] = extract_doc_metadata(sources_dir, rel) if rel else ("", "")
        return meta_cache[src]

    jobs = []
    for row in rows:
        cid = row["case_id"]
        if cid in existing:
            continue
        cands = parse_candidates_from_body(row["context"]["body"])
        cand_blocks = []
        allowed_ids = []
        for idx, (src, snippet) in enumerate(cands, start=1):
            title, meta = get_meta(src)
            allowed_ids.append(src)
            snippet_one = re.sub(r"\s+", " ", snippet).strip()
            cand_blocks.append(
                f"[{idx}] id={src}\n  meta: {meta}\n  title: {title}\n  snippet: {snippet_one}"
            )
        prompt = PROMPT_TEMPLATE.format(
            question=row["question"].strip(),
            candidates="\n\n".join(cand_blocks),
        )
        jobs.append((cid, allowed_ids, prompt))

    print(f"Reranking {len(jobs)} cases ({len(existing)} cached) with {args.model} ({args.workers} workers)...", flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)

    def run_one(job: tuple[str, list[str], str]) -> dict:
        cid, allowed_ids, prompt = job
        raw = call_anthropic_rerank(key, args.model, prompt)
        if raw is None:
            raise RuntimeError(f"rerank failed for {cid}")
        scores = parse_scores(raw, allowed_ids)
        return {
            "case_id": cid,
            "original_order": allowed_ids,
            "scores": scores,
            "model": raw.get("model"),
            "usage": raw.get("usage") or {},
        }

    done = 0
    total_in = 0
    total_out = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(run_one, job): job[0] for job in jobs}
        for fut in concurrent.futures.as_completed(futures):
            res = fut.result()
            existing[res["case_id"]] = res
            done += 1
            u = res.get("usage") or {}
            total_in += int(u.get("input_tokens") or 0)
            total_out += int(u.get("output_tokens") or 0)
            if done == 1 or done % 50 == 0 or done == len(jobs):
                print(f"  reranked {done}/{len(jobs)} (in={total_in:,}, out={total_out:,})", flush=True)

    with args.out.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(existing[row["case_id"]], ensure_ascii=False) + "\n")
    print(f"Wrote {len(rows)} rerank rows to {args.out} (in={total_in:,}, out={total_out:,})", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
