#!/usr/bin/env python3
"""Blind BEAM benchmark runner (ingest, answer via finch ask, judge via upstream prompts + Claude CLI)."""
from __future__ import annotations

import argparse
import concurrent.futures
import datetime as dt
import json
import os
import re
import subprocess
import sys
import tempfile
import threading
import time
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace

CATEGORIES = [
    "abstention",
    "contradiction_resolution",
    "event_ordering",
    "information_extraction",
    "instruction_following",
    "knowledge_update",
    "multi_session_reasoning",
    "preference_following",
    "summarization",
    "temporal_reasoning",
]


def parse_anchor_date(raw: str | None) -> str | None:
    if not raw or not isinstance(raw, str):
        return None
    s = raw.strip()
    for fmt in ("%B-%d-%Y", "%B %d, %Y", "%b-%d-%Y", "%Y-%m-%d", "%B %d %Y"):
        try:
            return dt.datetime.strptime(s, fmt).strftime("%Y-%m-%d")
        except ValueError:
            continue
    return None


def iter_batches(chat_data: list, tier: str) -> list[tuple[int, int, dict]]:
    out: list[tuple[int, int, dict]] = []
    if tier == "10M":
        for p_idx, plan in enumerate(chat_data, start=1):
            if isinstance(plan, dict):
                batches = next(iter(plan.values()))
            else:
                batches = plan
            for b_idx, batch in enumerate(batches, start=1):
                out.append((p_idx, b_idx, batch))
    else:
        for b_idx, batch in enumerate(chat_data, start=1):
            out.append((1, b_idx, batch))
    return out


def list_chat_ids(beam_dir: Path, tier: str, start: int, end: int | None) -> list[str]:
    tier_dir = beam_dir / "chats" / tier
    ids = sorted(
        [p.name for p in tier_dir.iterdir() if p.is_dir() and p.name.isdigit()],
        key=int,
    )
    return ids[start:end]


def export_chat_docs(beam_dir: Path, tier: str, chat_id: str, docs_dir: Path) -> int:
    chat_dir = beam_dir / "chats" / tier / chat_id
    trunc_path = chat_dir / "chat_trunecated.json"
    chat_path = trunc_path if trunc_path.is_file() else (chat_dir / "chat.json")
    chat_data = json.loads(chat_path.read_text(encoding="utf-8"))
    docs_dir.mkdir(parents=True, exist_ok=True)
    current_date: str | None = None
    count = 0
    for plan_num, batch_num, batch in iter_batches(chat_data, tier):
        b_date = parse_anchor_date(batch.get("time_anchor"))
        if b_date:
            current_date = b_date
        turns = batch.get("turns") or []
        for turn_idx, turn in enumerate(turns, start=1):
            for msg in turn:
                m_date = parse_anchor_date(msg.get("time_anchor"))
                if m_date:
                    current_date = m_date
            doc_id = f"p{plan_num:02d}_b{batch_num:02d}_t{turn_idx:03d}"
            lines = [
                f"id: {doc_id}",
                f"title: Session {batch_num} Turn {turn_idx}" if tier != "10M" else f"Plan {plan_num} Session {batch_num} Turn {turn_idx}",
            ]
            if current_date:
                lines.append(f"date: {current_date}")
            lines.append(f"session_number: {batch_num}")
            lines.append(f"turn_number: {turn_idx}")
            lines.append("")
            for msg in turn:
                role = str(msg.get("role", "unknown")).upper()
                content = str(msg.get("content", ""))
                lines.append(f"{role}: {content}")
                lines.append("")
            (docs_dir / f"{doc_id}.txt").write_text("\n".join(lines), encoding="utf-8")
            count += 1
    return count


def store_name(tier: str, chat_id: str) -> str:
    return f"beam_{tier.lower()}_chat_{chat_id}"


def embed_cache_path(out_dir: Path, cid: str) -> Path:
    return out_dir / "embed-cache" / f"chat_{cid}.sqlite"


def cmd_ingest(args: argparse.Namespace) -> int:
    chat_ids = list_chat_ids(args.beam_dir, args.tier, args.start, args.end)
    print(
        f"Ingesting BEAM {args.tier}: {len(chat_ids)} chats (workers={args.workers}) -> {args.postgres_url}",
        flush=True,
    )

    def ingest_one(cid: str) -> tuple[str, int, float, str | None]:
        t0 = time.time()
        docs_dir = args.out_dir / "docs" / f"chat_{cid}"
        index_dir = args.out_dir / "indexes" / f"chat_{cid}"
        if (index_dir / "manifest.json").is_file() and not args.force:
            return cid, 0, 0.0, "skipped"
        n_docs = export_chat_docs(args.beam_dir, args.tier, cid, docs_dir)
        env = os.environ.copy()
        env.update(
            {
                "FINCH_POSTGRES_URL": args.postgres_url,
                "FINCH_STORE": store_name(args.tier, cid),
                "FINCH_INDEX": str(index_dir),
                "FINCH_SPACE": "memory",
                "FINCH_EMBED_COMMAND": f"python3 {args.embed_script}",
                "FINCH_EMBED_MODEL": args.embed_model,
                "FINCH_QUERY_EMBED_DB": str(embed_cache_path(args.out_dir, cid)),
            }
        )
        proc = subprocess.run(
            [str(args.finch_bin), "add", str(docs_dir)],
            env=env,
            capture_output=True,
            text=True,
            timeout=3600,
        )
        el = time.time() - t0
        if proc.returncode != 0:
            return cid, n_docs, el, f"ERR: {proc.stderr.strip()[:400]}"
        return cid, n_docs, el, proc.stdout.strip()

    errors = 0
    done_n = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
        futs = [pool.submit(ingest_one, cid) for cid in chat_ids]
        for fut in concurrent.futures.as_completed(futs):
            cid, n_docs, el, msg = fut.result()
            done_n += 1
            if msg and msg.startswith("ERR:"):
                errors += 1
                print(f"  [{done_n}/{len(chat_ids)}] ERROR chat {cid}: {msg}", flush=True)
            elif msg == "skipped":
                print(f"  [{done_n}/{len(chat_ids)}] chat {cid}: already indexed, skipping", flush=True)
            else:
                print(f"  [{done_n}/{len(chat_ids)}] chat {cid}: {n_docs} turns indexed in {el:.1f}s ({msg})", flush=True)
    print(f"INGEST_DONE (errors={errors})", flush=True)
    return 1 if errors else 0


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


def is_complete_answer_row(row: dict) -> bool:
    return (
        not row.get("error")
        and not row.get("synth_error")
        and bool(str(row.get("answer") or "").strip())
    )


def load_completed_traces(traces_path: Path) -> dict[tuple[str, str, int], dict]:
    done: dict[tuple[str, str, int], dict] = {}
    if not traces_path.is_file():
        return done
    for line_no, line in enumerate(traces_path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            print(f"  WARN skipping truncated JSONL line {line_no} in {traces_path}", flush=True)
            continue
        if isinstance(row, dict) and is_complete_answer_row(row):
            done[(str(row["chat_id"]), row["category"], int(row["q_index"]))] = row
    return done


def cmd_answer(args: argparse.Namespace) -> int:
    chat_ids = list_chat_ids(args.beam_dir, args.tier, args.start, args.end)
    embed_db = args.out_dir / "beam-embed-cache.sqlite"
    traces_path = args.out_dir / "traces.jsonl"
    rerank_log = args.out_dir / "rerank-usage.jsonl"
    results_root = args.out_dir / "results" / args.tier
    results_root.mkdir(parents=True, exist_ok=True)

    done = load_completed_traces(traces_path)

    tasks: list[tuple[str, str, int, str]] = []
    raw_questions: dict[str, dict] = {}
    selected_keys: set[tuple[str, str, int]] = set()
    for cid in chat_ids:
        pq_path = args.beam_dir / "chats" / args.tier / cid / "probing_questions" / "probing_questions.json"
        pq = json.loads(pq_path.read_text(encoding="utf-8"))
        raw_questions[cid] = pq
        for cat in CATEGORIES:
            for q_idx, item in enumerate(pq.get(cat) or []):
                key = (cid, cat, q_idx)
                selected_keys.add(key)
                if key not in done:
                    tasks.append((cid, cat, q_idx, str(item["question"])))

    cached_selected = sum(1 for k in selected_keys if k in done)
    total_qs = len(selected_keys)
    print(
        f"Answering BEAM {args.tier}: {len(tasks)} todo / {cached_selected} cached / {total_qs} total "
        f"(model={args.model} effort={args.effort} verify={args.verify} synth={args.synth_model} workers={args.workers})",
        flush=True,
    )

    write_lock = threading.Lock()
    stop_event = threading.Event()
    fatal_reason: list[str] = []
    interrupted = False
    completed = 0
    errors = 0

    def run_one(task: tuple[str, str, int, str]) -> dict | None:
        if stop_event.is_set():
            return None
        cid, cat, q_idx, q_text = task
        t0 = time.time()
        env = os.environ.copy()
        env.update(
            {
                "FINCH_POSTGRES_URL": args.postgres_url,
                "FINCH_STORE": store_name(args.tier, cid),
                "FINCH_INDEX": str(args.out_dir / "indexes" / f"chat_{cid}"),
                "FINCH_SPACE": "memory",
                "FINCH_EMBED_COMMAND": f"python3 {args.embed_script}",
                "FINCH_EMBED_MODEL": args.embed_model,
                "FINCH_QUERY_EMBED_DB": str(
                    embed_cache_path(args.out_dir, cid)
                    if embed_cache_path(args.out_dir, cid).is_file()
                    else embed_db
                ),
            }
        )
        if args.rerank_script:
            env["FINCH_RERANK_COMMAND"] = f"python3 {args.rerank_script}"
            env["FINCH_RERANK_MODEL"] = args.rerank_model
            env["FINCH_RERANK_EFFORT"] = args.rerank_effort
            env["FINCH_RERANK_DOC_CHARS"] = "1200"
            env["FINCH_RERANK_LOG"] = str(rerank_log)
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
            q_text,
        ]
        try:
            proc = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=480)
            elapsed = round(time.time() - t0, 2)
            if proc.returncode != 0:
                err_text = proc.stderr.strip()[:500] or f"exit {proc.returncode}"
                if is_fatal_api_error(err_text):
                    stop_event.set()
                return {
                    "chat_id": cid,
                    "category": cat,
                    "q_index": q_idx,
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
                "chat_id": cid,
                "category": cat,
                "q_index": q_idx,
                "answer": str(data.get("answer") or ""),
                "document_ids": [str(x) for x in (data.get("document_ids") or [])],
                "tool_calls": int(data.get("tool_calls") or 0),
                "usage": data.get("usage") or {},
                "search_usage": data.get("search_usage") or {},
                "synth_usage": data.get("synth_usage") or {},
                "synth_model": data.get("synth_model"),
                "synth_error": synth_err,
                "pass1_answer": data.get("pass1_answer"),
                "pass2_answer": data.get("pass2_answer"),
                "cited_doc_count": int(data.get("cited_doc_count") or 0),
                "hydrated_doc_count": int(data.get("hydrated_doc_count") or 0),
                "omitted_doc_count": int(data.get("omitted_doc_count") or 0),
                "elapsed_s": elapsed,
                "error": None,
            }
        except Exception as exc:
            err_text = str(exc)[:500]
            if is_fatal_api_error(err_text):
                stop_event.set()
            return {
                "chat_id": cid,
                "category": cat,
                "q_index": q_idx,
                "answer": "",
                "document_ids": [],
                "tool_calls": 0,
                "usage": {},
                "elapsed_s": round(time.time() - t0, 2),
                "error": err_text,
            }

    pool = concurrent.futures.ThreadPoolExecutor(max_workers=args.workers)
    futs = [pool.submit(run_one, t) for t in tasks]
    try:
        for fut in concurrent.futures.as_completed(futs):
            if fut.cancelled():
                continue
            res = fut.result()
            if res is None:
                continue
            with write_lock:
                if is_complete_answer_row(res):
                    done[(str(res["chat_id"]), res["category"], int(res["q_index"]))] = res
                with traces_path.open("a", encoding="utf-8") as tf:
                    tf.write(json.dumps(res, ensure_ascii=False) + "\n")
                    tf.flush()
                completed += 1
                err_msg = res.get("error") or res.get("synth_error")
                if err_msg:
                    errors += 1
                    print(
                        f"  ERROR chat={res['chat_id']} {res['category']}[{res['q_index']}]: {err_msg}",
                        flush=True,
                    )
                    if is_fatal_api_error(str(err_msg)) and not fatal_reason:
                        stop_event.set()
                        fatal_reason.append(str(err_msg))
                        for pending in futs:
                            pending.cancel()
                        print(
                            "  FATAL API/billing error detected; stopping remaining work so you can resume with a new key.",
                            flush=True,
                        )
                if completed == 1 or completed % 20 == 0 or completed == len(tasks):
                    u = res.get("usage") or {}
                    print(
                        f"  done {completed}/{len(tasks)} (errors={errors}) "
                        f"last=chat{res['chat_id']}/{res['category']}[{res['q_index']}] "
                        f"tools={res['tool_calls']} {res['elapsed_s']}s "
                        f"in={u.get('input_tokens',0)} cr={u.get('cache_read_input_tokens',0)} out={u.get('output_tokens',0)}",
                        flush=True,
                    )
    except KeyboardInterrupt:
        interrupted = True
        stop_event.set()
        for pending in futs:
            pending.cancel()
        print("\n  Interrupted; saving partial progress for resume.", flush=True)
    finally:
        pool.shutdown(wait=True, cancel_futures=True)

    for cid in chat_ids:
        pq = raw_questions[cid]
        out_obj: dict[str, list[dict]] = {}
        for cat in CATEGORIES:
            rows = []
            for q_idx, item in enumerate(pq.get(cat) or []):
                copy_item = dict(item)
                ans_row = done.get((cid, cat, q_idx))
                copy_item["llm_response"] = ans_row["answer"] if ans_row else ""
                rows.append(copy_item)
            out_obj[cat] = rows
        chat_out_dir = results_root / cid
        chat_out_dir.mkdir(parents=True, exist_ok=True)
        (chat_out_dir / args.result_filename).write_text(
            json.dumps(out_obj, indent=2, ensure_ascii=False), encoding="utf-8"
        )

    all_done = [done[k] for k in selected_keys if k in done]
    remaining = total_qs - len(all_done)
    tot_in = sum((r.get("usage") or {}).get("input_tokens", 0) for r in all_done)
    tot_cw = sum((r.get("usage") or {}).get("cache_creation_input_tokens", 0) for r in all_done)
    tot_cr = sum((r.get("usage") or {}).get("cache_read_input_tokens", 0) for r in all_done)
    tot_out = sum((r.get("usage") or {}).get("output_tokens", 0) for r in all_done)
    avg_tools = sum(r.get("tool_calls", 0) for r in all_done) / max(1, len(all_done))
    status_tag = "ANSWER_PAUSED" if (fatal_reason or interrupted or remaining > 0) else "ANSWER_DONE"
    print(
        f"{status_tag} {len(all_done)}/{total_qs} (remaining={remaining}, errors={errors}) "
        f"avg_tools={avg_tools:.1f} in={tot_in:,} cw={tot_cw:,} cr={tot_cr:,} out={tot_out:,}",
        flush=True,
    )
    if fatal_reason:
        return 2
    if interrupted:
        return 130
    return 1 if (errors or remaining > 0) else 0


class ClaudeCliJudge:
    """Calls claude CLI with --system-prompt '' and --tools '' (uses Claude subscription, $0 API)."""

    def __init__(self, model: str, reasoning: str, claude_bin: str = "claude") -> None:
        self.model = model
        self.reasoning = reasoning
        self.claude_bin = claude_bin
        self.workdir = tempfile.mkdtemp(prefix="beam-claude-judge-")

    def invoke(self, prompt_or_msgs: str | list[dict]) -> SimpleNamespace:
        sys_prompt = ""
        if isinstance(prompt_or_msgs, list):
            sys_parts = [m["content"] for m in prompt_or_msgs if m.get("role") == "system"]
            usr_parts = [m["content"] for m in prompt_or_msgs if m.get("role") != "system"]
            sys_prompt = "\n\n".join(sys_parts)
            prompt = "\n\n".join(usr_parts)
        else:
            prompt = str(prompt_or_msgs)

        env = {k: v for k, v in os.environ.items() if k != "ANTHROPIC_API_KEY"}
        cmd = [
            self.claude_bin,
            "-p",
            "--model",
            self.model,
            "--effort",
            self.reasoning,
            "--no-session-persistence",
            "--output-format",
            "json",
            "--tools",
            "",
            "--strict-mcp-config",
            "--setting-sources",
            "",
            "--system-prompt",
            sys_prompt,
        ]
        wait = 2.0
        for attempt in range(5):
            proc = subprocess.run(
                cmd,
                input=prompt,
                cwd=self.workdir,
                env=env,
                capture_output=True,
                text=True,
                timeout=180,
            )
            if proc.returncode == 0:
                try:
                    env_json = json.loads(proc.stdout)
                    return SimpleNamespace(content=str(env_json.get("result") or ""))
                except json.JSONDecodeError:
                    return SimpleNamespace(content=proc.stdout.strip())
            if attempt < 4:
                time.sleep(wait)
                wait = min(wait * 2, 20.0)
            else:
                raise RuntimeError(f"claude judge failed: {proc.stderr.strip()[:300]}")
        raise RuntimeError("claude judge exhausted retries")


def parse_judge_json(response: str) -> dict:
    s = response.strip()
    if s.startswith("```"):
        m = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", s, re.DOTALL)
        if m:
            s = m.group(1).strip()
    try:
        return json.loads(s)
    except json.JSONDecodeError:
        pass
    m = re.search(r"\{.*\}", s, re.DOTALL)
    if m:
        try:
            return json.loads(m.group(0))
        except json.JSONDecodeError:
            pass
    score_m = re.search(r'"?score"?\s*:\s*([01](?:\.\d+)?)', s)
    if score_m:
        return {"score": float(score_m.group(1)), "reason": s[:300]}
    raise ValueError(f"unparseable judge JSON: {s[:200]}")


def kendall_tau_b(x: list[int], y: list[int]) -> float:
    """Exact Kendall's tau-b matching scipy.stats.kendalltau(..., variant='b')."""
    n = len(x)
    if n < 2:
        return 0.0
    concordant = 0
    discordant = 0
    ties_x = 0
    ties_y = 0
    for i in range(n):
        for j in range(i + 1, n):
            dx = x[i] - x[j]
            dy = y[i] - y[j]
            if dx == 0 and dy == 0:
                continue
            elif dx == 0:
                ties_x += 1
            elif dy == 0:
                ties_y += 1
            elif (dx > 0 and dy > 0) or (dx < 0 and dy < 0):
                concordant += 1
            else:
                discordant += 1
    denom = ((concordant + discordant + ties_x) * (concordant + discordant + ties_y)) ** 0.5
    return (concordant - discordant) / denom if denom > 0 else 0.0


def llm_equivalence(first: str, second: str, judge: ClaudeCliJudge) -> bool:
    messages = [
        {
            "role": "system",
            "content": (
                "You are a binary classifier.\n"
                "If the TWO snippets describe the SAME event/fact, reply **YES**\n"
                "Otherwise reply **NO**. No extra words.\n"
                "DO NOT provide any exaplanation."
            ),
        },
        {
            "role": "user",
            "content": f"First snippet: {first} \nSecond snippet: {second}",
        },
    ]
    return "yes" in judge.invoke(messages).content.lower()


def score_event_ordering(rubric: list[str], llm_response: str, judge: ClaudeCliJudge) -> dict:
    system_list = [ln for ln in llm_response.split("\n") if ln.strip()]
    used: set[int] = set()
    system_canon: list[str] = []
    for s in system_list:
        matched = None
        for idx, r in enumerate(rubric):
            if idx in used:
                continue
            if llm_equivalence(r, s, judge):
                matched = idx
                break
        if matched is not None:
            system_canon.append(rubric[matched])
            used.add(matched)
        else:
            system_canon.append(s)

    ref_set = set(rubric)
    sys_set = set(system_canon)
    tp = len(ref_set & sys_set)
    fp = len([x for x in system_canon if x not in ref_set])
    fn = len([x for x in rubric if x not in sys_set])
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0

    union = list(dict.fromkeys(list(rubric) + system_canon))
    tie_rank = len(union) + 1
    ref_rank = {item: i + 1 for i, item in enumerate(rubric)}
    sys_rank = {item: i + 1 for i, item in enumerate(system_canon)}
    tau_b = kendall_tau_b(
        [ref_rank.get(u, tie_rank) for u in union],
        [sys_rank.get(u, tie_rank) for u in union],
    )
    tau_norm = (tau_b + 1.0) / 2.0
    return {
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "tau_norm": tau_norm,
        "final_score": tau_norm * f1,
    }


def cmd_judge(args: argparse.Namespace) -> int:
    sys.path.insert(0, str(args.beam_dir))
    from src.prompts import unified_llm_judge_base_prompt

    chat_ids = list_chat_ids(args.beam_dir, args.tier, args.start, args.end)
    results_root = args.out_dir / "results" / args.tier
    judge_ckpt_path = args.out_dir / f"judge-traces-{args.result_filename}.jsonl"
    judge = ClaudeCliJudge(model=args.judge_model, reasoning=args.judge_reasoning)

    per_chat: dict[str, dict[str, dict[int, dict]]] = defaultdict(lambda: defaultdict(dict))
    for cid in chat_ids:
        eval_path = results_root / cid / f"evaluation-{args.result_filename}"
        if eval_path.is_file():
            existing = json.loads(eval_path.read_text(encoding="utf-8"))
            for cat, rows in existing.items():
                for i, row in enumerate(rows):
                    if isinstance(row, dict) and "llm_judge_score" in row:
                        per_chat[cid][cat][i] = row
    if judge_ckpt_path.is_file():
        for line_no, line in enumerate(judge_ckpt_path.read_text(encoding="utf-8").splitlines(), start=1):
            if not line.strip():
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                print(f"  WARN skipping truncated judge JSONL line {line_no}", flush=True)
                continue
            if isinstance(rec, dict) and isinstance(rec.get("result"), dict) and "llm_judge_score" in rec["result"]:
                per_chat[str(rec["chat_id"])][str(rec["category"])][int(rec["q_index"])] = rec["result"]

    work_items: list[tuple[str, str, int, list[str], str]] = []
    missing_answers = 0
    for cid in chat_ids:
        ans_path = results_root / cid / args.result_filename
        pq_path = args.beam_dir / "chats" / args.tier / cid / "probing_questions" / "probing_questions.json"
        if not ans_path.is_file():
            missing_answers += sum(len(v) for v in json.loads(pq_path.read_text(encoding="utf-8")).values())
            continue
        ans_data = json.loads(ans_path.read_text(encoding="utf-8"))
        pq_data = json.loads(pq_path.read_text(encoding="utf-8"))
        for cat in CATEGORIES:
            pq_cat = pq_data.get(cat) or []
            ans_cat = ans_data.get(cat) or []
            for q_idx, pq_item in enumerate(pq_cat):
                llm_response = str(ans_cat[q_idx].get("llm_response") or "") if q_idx < len(ans_cat) else ""
                if not llm_response.strip():
                    missing_answers += 1
                    continue
                if q_idx in per_chat[cid][cat]:
                    continue
                work_items.append((cid, cat, q_idx, list(pq_item["rubric"]), llm_response))

    if missing_answers and not args.allow_incomplete:
        print(
            f"ERROR: {missing_answers} questions have no answer yet. Finish `answer` first, or pass --allow-incomplete.",
            flush=True,
        )
        return 1

    print(
        f"Judging BEAM {args.tier}: {len(work_items)} questions todo across {len(chat_ids)} chats "
        f"(missing_answers={missing_answers}, model={args.judge_model} effort={args.judge_reasoning} workers={args.workers})",
        flush=True,
    )

    def eval_one(item: tuple[str, str, int, list[str], str]) -> tuple[str, str, int, dict]:
        cid, cat, q_idx, rubric, llm_response = item
        responses = []
        total_score = 0.0
        for r_item in rubric:
            prompt = (
                unified_llm_judge_base_prompt.replace("<rubric_item>", r_item).replace(
                    "<llm_response>", llm_response
                )
            )
            raw = judge.invoke(prompt).content.strip()
            parsed = parse_judge_json(raw)
            total_score += float(parsed["score"])
            responses.append(parsed)
        llm_judge_score = total_score / max(1, len(rubric))
        if cat == "event_ordering":
            res = score_event_ordering(rubric, llm_response, judge)
            res["llm_judge_score"] = llm_judge_score
            res["llm_judge_responses"] = responses
        else:
            res = {
                "llm_judge_score": llm_judge_score,
                "llm_judge_responses": responses,
            }
        return cid, cat, q_idx, res

    done_count = 0
    write_lock = threading.Lock()
    interrupted = False
    pool = concurrent.futures.ThreadPoolExecutor(max_workers=args.workers)
    futs = [pool.submit(eval_one, item) for item in work_items]
    try:
        for fut in concurrent.futures.as_completed(futs):
            if fut.cancelled():
                continue
            cid, cat, q_idx, res = fut.result()
            with write_lock:
                per_chat[cid][cat][q_idx] = res
                with judge_ckpt_path.open("a", encoding="utf-8") as jf:
                    jf.write(
                        json.dumps(
                            {"chat_id": cid, "category": cat, "q_index": q_idx, "result": res},
                            ensure_ascii=False,
                        )
                        + "\n"
                    )
                    jf.flush()
                done_count += 1
                if done_count == 1 or done_count % 20 == 0 or done_count == len(work_items):
                    print(
                        f"  judged {done_count}/{len(work_items)} last=chat{cid}/{cat}[{q_idx}] "
                        f"score={res.get('tau_norm' if cat == 'event_ordering' else 'llm_judge_score'):.3f}",
                        flush=True,
                    )
    except KeyboardInterrupt:
        interrupted = True
        for pending in futs:
            pending.cancel()
        print("\n  Judge interrupted; partial checkpoints saved for resume.", flush=True)
    finally:
        pool.shutdown(wait=True, cancel_futures=True)

    cat_chat_avgs: dict[str, list[float]] = defaultdict(list)
    cat_llm_only_avgs: dict[str, list[float]] = defaultdict(list)
    judged_total = 0
    for cid in chat_ids:
        eval_out: dict[str, list[dict]] = {}
        for cat in CATEGORIES:
            ordered = [per_chat[cid][cat][i] for i in sorted(per_chat[cid][cat])]
            eval_out[cat] = ordered
            judged_total += len(ordered)
            if ordered:
                metric_key = "tau_norm" if cat == "event_ordering" else "llm_judge_score"
                cat_chat_avgs[cat].append(sum(float(r[metric_key]) for r in ordered) / len(ordered))
                cat_llm_only_avgs[cat].append(sum(float(r["llm_judge_score"]) for r in ordered) / len(ordered))
        eval_path = results_root / cid / f"evaluation-{args.result_filename}"
        eval_path.parent.mkdir(parents=True, exist_ok=True)
        eval_path.write_text(json.dumps(eval_out, indent=2, ensure_ascii=False), encoding="utf-8")

    summary = {
        "tier": args.tier,
        "chats": len(chat_ids),
        "judged_questions": judged_total,
        "missing_answers": missing_answers,
        "incomplete": bool(missing_answers or interrupted),
        "judge_model": args.judge_model,
        "judge_reasoning": args.judge_reasoning,
        "judge_backend": "claude-cli (--system-prompt '' --tools '')",
        "by_category_pct": {
            cat: round(100.0 * sum(vals) / len(vals), 2)
            for cat, vals in cat_chat_avgs.items()
            if vals
        },
        "event_ordering_llm_judge_pct": round(
            100.0 * sum(cat_llm_only_avgs["event_ordering"]) / max(1, len(cat_llm_only_avgs["event_ordering"])),
            2,
        ),
    }
    cats_present = list(summary["by_category_pct"].values())
    summary["overall_pct"] = round(sum(cats_present) / max(1, len(cats_present)), 2)
    summary_path = args.out_dir / f"beam_{args.tier}_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\n=== BEAM SUMMARY ===")
    print(json.dumps(summary, indent=2), flush=True)
    return 130 if interrupted else 0


def main() -> int:
    tools_dir = Path(__file__).resolve().parent
    repo_root = tools_dir.parents[1]
    default_beam_dir = Path(
        os.environ.get(
            "FINCH_BEAM_DIR",
            Path(os.environ.get("FINCH_BENCH_DATA_DIR", repo_root / "target/keep/bench-data")) / "BEAM",
        )
    )
    ap = argparse.ArgumentParser()
    ap.add_argument("--beam-dir", type=Path, default=default_beam_dir)
    ap.add_argument("--tier", choices=("100K", "500K", "1M", "10M"), default="100K")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--end", type=int, default=None)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_ing = sub.add_parser("ingest")
    p_ing.add_argument("--finch-bin", type=Path, required=True)
    p_ing.add_argument("--postgres-url", default="postgres://finch:finch@localhost:55499/finch")
    p_ing.add_argument("--embed-script", type=Path, default=tools_dir / "embed_query.py")
    p_ing.add_argument("--embed-model", default="text-embedding-3-small")
    p_ing.add_argument("--workers", type=int, default=4)
    p_ing.add_argument("--force", action="store_true")

    p_ans = sub.add_parser("answer")
    p_ans.add_argument("--finch-bin", type=Path, required=True)
    p_ans.add_argument("--postgres-url", default="postgres://finch:finch@localhost:55499/finch")
    p_ans.add_argument("--embed-script", type=Path, default=tools_dir / "embed_query.py")
    p_ans.add_argument("--embed-model", default="text-embedding-3-small")
    p_ans.add_argument("--rerank-script", type=Path, default=tools_dir / "rerank_haiku.py")
    p_ans.add_argument("--rerank-model", default="claude-haiku-5-5")
    p_ans.add_argument("--rerank-effort", default="high")
    p_ans.add_argument("--model", default="claude-haiku-5-5")
    p_ans.add_argument("--effort", default="high")
    p_ans.add_argument("--steps", type=int, default=20)
    p_ans.add_argument("--verify", action="store_true")
    p_ans.add_argument("--synth-model", default=None)
    p_ans.add_argument("--workers", type=int, default=8)
    p_ans.add_argument("--result-filename", default="finch-ask-haiku55.json")

    p_jdg = sub.add_parser("judge")
    p_jdg.add_argument("--judge-model", default="claude-opus-5-5")
    p_jdg.add_argument("--judge-reasoning", default="medium")
    p_jdg.add_argument("--workers", type=int, default=8)
    p_jdg.add_argument("--result-filename", default="finch-ask-haiku55.json")
    p_jdg.add_argument("--allow-incomplete", action="store_true")

    args = ap.parse_args()
    if args.cmd == "ingest":
        return cmd_ingest(args)
    if args.cmd == "answer":
        return cmd_answer(args)
    return cmd_judge(args)


if __name__ == "__main__":
    raise SystemExit(main())
