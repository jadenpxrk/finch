#!/usr/bin/env python3
"""Run finch ask across EnterpriseRAG questions (stratified 50-slice or full 500)."""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import subprocess
import threading
import time
from collections import defaultdict
from pathlib import Path

FATAL_API_ERROR_MARKERS = (
    "credit balance",
    "insufficient_quota",
    "exceeded your current quota",
    "billing",
    "invalid x-api-key",
    "authentication_error",
    "api key not valid",
    "api_key_invalid",
    "permission_error",
    "http 401",
    "http 402",
    "status 401",
    "status 402",
    "401 unauthorized",
    "402 payment required",
)


def is_fatal_api_error(message: str | None) -> bool:
    if not message:
        return False
    lower = message.lower()
    return any(marker in lower for marker in FATAL_API_ERROR_MARKERS)


def is_complete_row(row: dict) -> bool:
    return (
        not row.get("error")
        and not row.get("synth_error")
        and bool(str(row.get("answer") or "").strip())
    )


def load_completed_rows(traces_path: Path) -> dict[str, dict]:
    done_map: dict[str, dict] = {}
    if not traces_path.is_file():
        return done_map
    for line_no, line in enumerate(traces_path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            print(f"  WARN skipping truncated JSONL line {line_no} in {traces_path}", flush=True)
            continue
        if isinstance(row, dict) and is_complete_row(row):
            done_map[row["question_id"]] = row
    return done_map


def select_questions(all_qs: list[dict], mode: str) -> list[dict]:
    if mode == "all":
        return all_qs
    if mode == "half-a":
        return [q for i, q in enumerate(all_qs) if i % 2 == 0]
    if mode == "half-b":
        return [q for i, q in enumerate(all_qs) if i % 2 == 1]
    if mode == "hard185":
        hard = {"project_related", "semantic", "completeness"}
        return [q for q in all_qs if q["question_type"] in hard]
    if mode in ("slice50", "slice50b"):
        by_cat: dict[str, list[dict]] = defaultdict(list)
        for q in all_qs:
            by_cat[q["question_type"]].append(q)
        picked: list[dict] = []
        shift = 0 if mode == "slice50" else 1
        for cat in sorted(by_cat):
            items = by_cat[cat]
            k = max(1, round(len(items) * 50 / len(all_qs)))
            step = len(items) / k
            for j in range(k):
                idx = min(len(items) - 1, int(j * step + (step / 2.0 if shift else 0.0)))
                picked.append(items[idx])
        picked.sort(key=lambda q: q["question_id"])
        return picked[:50]
    raise SystemExit(f"unknown mode: {mode}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--questions", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument(
        "--finch-bin",
        type=Path,
        default=Path("/home/ubuntu/work/src/finch/target/release/finch"),
    )
    ap.add_argument("--mode", choices=("slice50", "slice50b", "half-a", "half-b", "hard185", "all"), default="slice50")
    ap.add_argument("--model", default="claude-haiku-5-5")
    ap.add_argument("--synth-model", default=None)
    ap.add_argument("--effort", default="high")
    ap.add_argument("--steps", type=int, default=20)
    ap.add_argument("--verify", action="store_true")
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()

    all_qs = [
        json.loads(line)
        for line in args.questions.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    qs = select_questions(all_qs, args.mode)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    traces_path = args.out_dir / "traces.jsonl"
    answers_path = args.out_dir / "answers.jsonl"

    done_map = load_completed_rows(traces_path)

    todo = [q for q in qs if q["question_id"] not in done_map]
    cached_selected = sum(1 for q in qs if q["question_id"] in done_map)
    print(
        f"Running finch ask ({args.mode}, {len(todo)} todo / {cached_selected} cached / {len(qs)} total) "
        f"model={args.model} synth={args.synth_model} effort={args.effort} steps={args.steps} workers={args.workers}",
        flush=True,
    )

    env = os.environ.copy()
    env.setdefault("FINCH_POSTGRES_URL", "postgres://finch:finch@localhost:55447/finch")
    env.setdefault("FINCH_STORE", "finch_documents")
    env.setdefault("FINCH_INDEX", "/home/ubuntu/work/finch-index")
    env.setdefault("FINCH_SPACE", "memory")
    env.setdefault("FINCH_EMBED_COMMAND", "python3 /home/ubuntu/work/embed_query.py")

    write_lock = threading.Lock()
    stop_event = threading.Event()
    fatal_reason: list[str] = []
    interrupted = False

    def run_one(q: dict) -> dict | None:
        if stop_event.is_set():
            return None
        qid = q["question_id"]
        t0 = time.time()
        cmd = [
            str(args.finch_bin),
            "ask",
            "--model",
            args.model,
            "--effort",
            args.effort,
            "--steps",
            str(args.steps),
            *(["--verify"] if args.verify else []),
            *(["--synth-model", args.synth_model] if args.synth_model else []),
            "--json",
            "--",
            q["question"],
        ]
        try:
            proc = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=600)
            elapsed = round(time.time() - t0, 2)
            if proc.returncode != 0:
                err_text = proc.stderr.strip()[:500] or f"exit {proc.returncode}"
                if is_fatal_api_error(err_text):
                    stop_event.set()
                return {
                    "question_id": qid,
                    "question_type": q["question_type"],
                    "answer": "",
                    "document_ids": [],
                    "tool_calls": 0,
                    "usage": {},
                    "elapsed_s": elapsed,
                    "error": err_text,
                }
            data = json.loads(proc.stdout)
            synth_err = data.get("synth_error")
            if is_fatal_api_error(synth_err):
                stop_event.set()
            return {
                "question_id": qid,
                "question_type": q["question_type"],
                "answer": str(data.get("answer") or ""),
                "document_ids": [str(x) for x in (data.get("document_ids") or [])],
                "tool_calls": int(data.get("tool_calls") or 0),
                "usage": data.get("usage") or {},
                "synth_usage": data.get("synth_usage") or {},
                "synth_error": synth_err,
                "trace": data.get("trace") or [],
                "elapsed_s": elapsed,
                "error": None,
            }
        except Exception as exc:
            err_text = str(exc)[:500]
            if is_fatal_api_error(err_text):
                stop_event.set()
            return {
                "question_id": qid,
                "question_type": q["question_type"],
                "answer": "",
                "document_ids": [],
                "tool_calls": 0,
                "usage": {},
                "elapsed_s": round(time.time() - t0, 2),
                "error": err_text,
            }

    completed = 0
    errors = 0
    pool = concurrent.futures.ThreadPoolExecutor(max_workers=args.workers)
    futs = {pool.submit(run_one, q): q for q in todo}
    try:
        for fut in concurrent.futures.as_completed(futs):
            if fut.cancelled():
                continue
            res = fut.result()
            if res is None:
                continue
            with write_lock:
                if is_complete_row(res):
                    done_map[res["question_id"]] = res
                with traces_path.open("a", encoding="utf-8") as tf:
                    tf.write(json.dumps(res, ensure_ascii=False) + "\n")
                    tf.flush()
                completed += 1
                err_msg = res.get("error") or res.get("synth_error")
                if err_msg:
                    errors += 1
                    print(f"  ERROR {res['question_id']}: {err_msg}", flush=True)
                    if is_fatal_api_error(str(err_msg)) and not fatal_reason:
                        stop_event.set()
                        fatal_reason.append(str(err_msg))
                        for pending in futs:
                            pending.cancel()
                        print(
                            "  FATAL API/billing error detected; stopping remaining work so you can resume with a new key.",
                            flush=True,
                        )
                if completed == 1 or completed % 10 == 0 or completed == len(todo):
                    u = res.get("usage") or {}
                    qid = res["question_id"]
                    tc = res["tool_calls"]
                    el = res["elapsed_s"]
                    inp = u.get("input_tokens", 0)
                    cr = u.get("cache_read_input_tokens", 0)
                    out = u.get("output_tokens", 0)
                    print(
                        f"  done {completed}/{len(todo)} (errors={errors}) last={qid} tools={tc} {el}s in={inp} cache_r={cr} out={out}",
                        flush=True,
                    )
    except KeyboardInterrupt:
        interrupted = True
        stop_event.set()
        for pending in futs:
            pending.cancel()
        print("\n  Interrupted; partial progress saved for resume.", flush=True)
    finally:
        pool.shutdown(wait=True, cancel_futures=True)

    ordered = [done_map[q["question_id"]] for q in qs if q["question_id"] in done_map]
    remaining = len(qs) - len(ordered)
    with answers_path.open("w", encoding="utf-8") as af:
        for row in ordered:
            af.write(
                json.dumps(
                    {
                        "question_id": row["question_id"],
                        "answer": row["answer"],
                        "document_ids": row["document_ids"],
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )
    tot_in = sum((r.get("usage") or {}).get("input_tokens", 0) for r in ordered)
    tot_cw = sum((r.get("usage") or {}).get("cache_creation_input_tokens", 0) for r in ordered)
    tot_cr = sum((r.get("usage") or {}).get("cache_read_input_tokens", 0) for r in ordered)
    tot_out = sum((r.get("usage") or {}).get("output_tokens", 0) for r in ordered)
    avg_tools = sum(r.get("tool_calls", 0) for r in ordered) / max(1, len(ordered))
    status_tag = "PAUSED" if (fatal_reason or interrupted or remaining > 0) else "FINISHED"
    print(
        f"{status_tag} {len(ordered)}/{len(qs)} (remaining={remaining}, errors={errors}) avg_tools={avg_tools:.1f} "
        f"in={tot_in:,} cache_w={tot_cw:,} cache_r={tot_cr:,} out={tot_out:,}",
        flush=True,
    )
    if fatal_reason:
        return 2
    if interrupted:
        return 130
    return 1 if (errors or remaining > 0) else 0


if __name__ == "__main__":
    raise SystemExit(main())
