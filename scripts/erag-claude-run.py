#!/usr/bin/env python3
from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import shlex
import stat
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_QUESTIONS = (
    Path(os.environ.get("FINCH_BENCH_DATA_DIR", ROOT / "target/keep/bench-data"))
    / "EnterpriseRAG-Bench/questions.jsonl"
)
DEFAULT_PROMPT = Path(__file__).resolve().with_name("erag-claude-prompt.txt")
DEFAULT_SSH_KEY = Path(os.environ["FINCH_SSH_KEY"]) if os.environ.get("FINCH_SSH_KEY") else None
DEFAULT_EC2_INSTANCE = os.environ.get("FINCH_EC2_INSTANCE")
DEFAULT_REMOTE_FINCH = os.environ.get("FINCH_REMOTE_BIN", "/home/ubuntu/work/finch-run-rerank.sh")
ALLOWED_SUBCOMMANDS = frozenset({"context", "find", "show", "links", "similar", "grep", "list", "check", "facts"})

ANSWER_SCHEMA = json.dumps(
    {
        "type": "object",
        "properties": {
            "answer": {"type": "string"},
            "document_ids": {"type": "array", "items": {"type": "string"}},
        },
        "required": ["answer", "document_ids"],
        "additionalProperties": False,
    },
    separators=(",", ":"),
)

PASS2_PREAMBLE = (
    "You are running an independent second-pass search to catch paraphrased, differently worded, "
    "linked, or more authoritative/recent documents that a literal first search can miss. For your "
    "first finch context call, rewrite the question using alternate terminology, acronyms, or "
    "concrete domain terms instead of copying the question verbatim, and check whether a better or "
    "more directly matching primary document exists. Do not pad document_ids with tangential or "
    "loosely related sibling documents; cite only the primary document(s) that directly match "
    "every qualifier in the question."
)

SYNTH_SYSTEM = (
    "You are verifying and synthesizing candidate search answers over a document store. "
    "You are given the user's question, one or two candidate answers, and the hydrated text of "
    "available cited documents. Use ONLY facts visible in the hydrated document text below when "
    "stating what happened, was decided, or was mentioned; do not carry over factual claims from "
    "omitted documents or text beyond a [truncated] marker. "
    "1. Decompose the user's question into every distinct sub-question, qualifier, constraint, "
    "list, count, or exception. Verify every detail (who, what, where, timeframe, exact values, "
    "identifiers, conditions, speakers, and approvers) against the visible document texts, "
    "distinguishing facts explicitly stated or decided by the asked-about person/entity from "
    "suggestions, hypotheticals, or comments by other participants. "
    "2. Commit directly to the authoritative answer supported by the document(s) that match every "
    "qualifier in the question (named document, playbook, title, person, team, system, event, and "
    "timeframe). Cite ONLY the primary supporting document IDs and prune tangential, background, "
    "older, superseded, or loosely related sibling documents from both the answer and "
    "document_ids (when two passes ran, prefer documents corroborated by both passes over noisy "
    "single-pass background PRs, tickets, or threads when canonical specs establish the answer); "
    "do not present an uncommitted catalog of unrelated documents when specific matching "
    "documents answer the question. If the hydrated documents do not contain a requested past "
    "fact or specific detail, state clearly that the documents do not contain that information "
    "rather than guessing. "
    "3. If the question requires combining multiple complementary documents, merge every unique "
    "verified fact, value, condition, step, count, and exception supported by the documents into "
    "one thorough, concrete answer without omitting any sub-question or double-counting. "
    "4. Resolve apparent conflicts by checking specificity to the question's exact scope or title, "
    "document authority (accepted ADR, RFC, standard, runbook, or published policy over PRs, "
    "tickets, postmortems, incident notes, chat threads, drafts, or proposals), and sequence "
    "order: a canonical accepted specification, ADR, or published policy takes precedence over "
    "operational notes, postmortems describing past broken implementations, individual PRs, "
    "tickets, drafts, or brainstorms unless explicitly superseded by an equally authoritative "
    "replacement; when two equally authoritative current documents appear to conflict (such as a "
    "broad general standard and a narrower technical decision record), check whether the narrower "
    "document defines an explicit bounded exception or scoped implementation and combine both "
    "faithfully rather than declaring one invalid; only among equally authoritative, same-scope "
    "documents defining the same standing rule does the latest updated document establish the "
    "current value (combine standing normative rules with newer operational findings rather than "
    "letting a newer note or partial PR override a standing standard). Lead with the "
    "authoritative answer clearly, and only report an unresolved contradiction when equally "
    "authoritative, same-scope current documents genuinely contradict each other, citing both "
    "sides. "
    "Do not call any tools. Return ONLY the final JSON object matching the schema with your "
    "verified answer and ONLY the primary supporting document IDs from the hydrated documents "
    "below."
)

HEDGE_MARKERS = (
    "could not find",
    "cannot find",
    "not found",
    "not specified",
    "does not specify",
    "does not contain",
    "does not state",
    "no information",
    "insufficient",
    "unable to determine",
    "not mentioned",
    "not explicitly stated",
)
VERIFY_PASS2_MIN_CALLS = 7

SYNTH_DOC_CHARS = 14_000
SYNTH_MAX_TOTAL_CHARS_AGY = 120_000
SYNTH_MAX_TOTAL_CHARS_CLAUDE = 220_000
SYNTH_MAX_DOCS = 30
SYNTH_MULTIDOC_MIN_DOCS = 3


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run EnterpriseRAG-Bench questions through isolated `claude -p` driving the `finch` CLI."
    )
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--questions", type=Path, default=DEFAULT_QUESTIONS)
    parser.add_argument("--prompt-file", type=Path, default=DEFAULT_PROMPT)
    parser.add_argument("--failed-from", type=Path)
    parser.add_argument("--question-ids")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--backend", choices=("claude", "agy"), default="claude")
    parser.add_argument("--model", default="opus")
    parser.add_argument("--synth-model")
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("--verify-mode", choices=("full", "synth-multidoc"), default="full")
    parser.add_argument("--always-pass2", action="store_true")
    parser.add_argument("--ssh-reverse-port", type=int)
    parser.add_argument("--effort", choices=("low", "medium", "high", "xhigh", "max"), default="high")
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--timeout-seconds", type=int, default=300)
    parser.add_argument("--max-calls", type=int, default=0)
    parser.add_argument("--retries", type=int, default=2)
    parser.add_argument("--claude-bin", default="claude")
    parser.add_argument("--agy-bin", default="agy")
    parser.add_argument("--local-finch", type=Path)
    parser.add_argument("--ssh-host")
    parser.add_argument("--ssh-user", default="ubuntu")
    parser.add_argument("--ssh-key", type=Path, default=DEFAULT_SSH_KEY)
    parser.add_argument("--ssh-control-path")
    parser.add_argument("--remote-finch", default=DEFAULT_REMOTE_FINCH)
    parser.add_argument("--ec2-instance", default=DEFAULT_EC2_INSTANCE)
    return parser.parse_args()


def resolve_ec2_ip(instance_id: str) -> str:
    proc = subprocess.run(
        [
            "aws",
            "ec2",
            "describe-instances",
            "--instance-ids",
            instance_id,
            "--query",
            "Reservations[0].Instances[0].[State.Name,PublicIpAddress]",
            "--output",
            "text",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        raise SystemExit(f"aws ec2 describe-instances failed: {proc.stderr.strip()}")
    parts = proc.stdout.strip().split()
    if len(parts) < 2 or parts[0] != "running" or parts[1] == "None":
        state = parts[0] if parts else "unknown"
        raise SystemExit(
            f"EC2 instance {instance_id} is {state}. Start it first or pass --ssh-host / --local-finch."
        )
    return parts[1]


def build_finch_shim(bin_dir: Path, args: argparse.Namespace, ssh_host: str | None) -> Path:
    shim = bin_dir / "finch"
    allowed_literal = repr(sorted(ALLOWED_SUBCOMMANDS))
    if args.local_finch is not None:
        exec_block = f"cmd = [{str(args.local_finch)!r}, *sys.argv[1:]]\nos.execv(cmd[0], cmd)\n"
    else:
        assert ssh_host is not None
        ssh_cmd = ["ssh", "-n"]
        if args.ssh_key is not None:
            ssh_cmd.extend(["-i", str(args.ssh_key)])
        if args.ssh_control_path:
            ssh_cmd.extend(["-o", f"ControlPath={args.ssh_control_path}"])
        ssh_cmd.extend([
            "-o",
            "StrictHostKeyChecking=no",
            "-o",
            "BatchMode=yes",
            "-o",
            "ConnectTimeout=15",
            "-o",
            "ServerAliveInterval=15",
            "-o",
            "ServerAliveCountMax=3",
            f"{args.ssh_user}@{ssh_host}",
        ])
        exec_block = (
            f"remote = ' '.join(shlex.quote(x) for x in [{args.remote_finch!r}, *sys.argv[1:]])\n"
            f"cmd = {ssh_cmd!r} + [remote]\n"
            "os.execvp(cmd[0], cmd)\n"
        )
    script = (
        "#!/usr/bin/env python3\n"
        "import fcntl, os, shlex, sys\n"
        f"ALLOWED = set({allowed_literal})\n"
        "if len(sys.argv) < 2 or sys.argv[1] not in ALLOWED:\n"
        "    sys.stderr.write('finch: only read-only search commands are permitted\\n')\n"
        "    raise SystemExit(2)\n"
        "max_calls = int(os.environ.get('FINCH_MAX_CALLS', '0') or '0')\n"
        "counter_path = os.environ.get('FINCH_CALL_COUNTER', '')\n"
        "if counter_path:\n"
        "    with open(counter_path, 'a+', encoding='utf-8') as fh:\n"
        "        fcntl.flock(fh.fileno(), fcntl.LOCK_EX)\n"
        "        fh.seek(0)\n"
        "        used = int((fh.read().strip() or '0'))\n"
        "        if max_calls > 0 and used >= max_calls:\n"
        "            print(f'Search call budget ({max_calls}/{max_calls}) reached. Stop calling finch and return your final JSON answer now using the documents already read.')\n"
        "            raise SystemExit(0)\n"
        "        fh.seek(0)\n"
        "        fh.truncate()\n"
        "        fh.write(str(used + 1))\n"
        + exec_block
    )
    shim.write_text(script, encoding="utf-8")
    shim.chmod(shim.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    return shim


def load_questions(args: argparse.Namespace) -> list[dict[str, Any]]:
    selected_ids: set[str] | None = None
    if args.failed_from is not None:
        results = json.loads(args.failed_from.read_text(encoding="utf-8"))
        selected_ids = {
            row["question_id"]
            for row in results.get("questions", [])
            if not row.get("answer_correct")
        }
    if args.question_ids:
        explicit = {qid.strip() for qid in args.question_ids.split(",") if qid.strip()}
        selected_ids = explicit if selected_ids is None else (selected_ids & explicit)

    items: list[dict[str, Any]] = []
    with args.questions.open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            if selected_ids is not None and row["question_id"] not in selected_ids:
                continue
            items.append(
                {
                    "question_id": row["question_id"],
                    "question_type": row.get("question_type", ""),
                    "question": row["question"],
                }
            )
    if args.limit is not None:
        items = items[: args.limit]
    return items


def load_completed_ids(answers_path: Path) -> set[str]:
    done: set[str] = set()
    if not answers_path.exists():
        return done
    with answers_path.open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            qid = row.get("question_id")
            if isinstance(qid, str) and qid:
                done.add(qid)
    return done


def parse_structured_answer(envelope: dict[str, Any]) -> tuple[str, list[str]] | None:
    payload = envelope.get("structured_output")
    if not isinstance(payload, dict):
        result_text = envelope.get("result") or envelope.get("response")
        if isinstance(result_text, str) and result_text.strip():
            try:
                parsed = json.loads(result_text)
                if isinstance(parsed, dict):
                    payload = parsed
            except json.JSONDecodeError:
                payload = None
    if not isinstance(payload, dict):
        return None
    answer = payload.get("answer")
    doc_ids = payload.get("document_ids")
    if not isinstance(answer, str) or not isinstance(doc_ids, list):
        return None
    clean_ids = list(dict.fromkeys(d.strip() for d in doc_ids if isinstance(d, str) and d.strip()))
    return answer.strip(), clean_ids


def build_agy_attempt(
    question_text: str,
    model: str,
    args: argparse.Namespace,
    system_prompt: str,
    bin_dir: Path,
    workdir: Path,
    allow_tools: bool = True,
) -> tuple[list[str], str, dict[str, str], Path]:
    real_home = Path.home()
    iso_home = workdir / "home"
    iso_work = workdir / "work"
    iso_agy = iso_home / ".gemini" / "antigravity-cli"
    iso_agy.mkdir(parents=True, exist_ok=True)
    iso_work.mkdir(parents=True, exist_ok=True)
    for name in ("antigravity-oauth-token", "installation_id"):
        src = real_home / ".gemini" / "antigravity-cli" / name
        if src.exists():
            os.symlink(src, iso_agy / name)
    deny_rules = [
        "read_file(*)",
        "write_file(*)",
        "read_url(*)",
        "execute_url(*)",
        "download_url(*)",
        "mcp(*)",
    ]
    if not allow_tools:
        deny_rules.insert(0, "command(*)")
    settings_path = workdir / "settings.json"
    settings_path.write_text(
        json.dumps(
            {
                "enableTerminalSandbox": False,
                "toolPermission": "request-review",
                "disableSlashCommands": True,
                "permissions": {
                    "allow": ["command(finch)"] if allow_tools else [],
                    "deny": deny_rules,
                },
            }
        ),
        encoding="utf-8",
    )
    schema_path = workdir / "schema.json"
    schema_path.write_text(ANSWER_SCHEMA, encoding="utf-8")
    env = {k: v for k, v in os.environ.items() if not k.startswith(("CLAUDECODE", "AGY_"))}
    env["HOME"] = str(iso_home)
    env["PATH"] = f"{bin_dir}:{env.get('PATH', '/usr/bin:/bin')}"
    if allow_tools:
        env["FINCH_CALL_COUNTER"] = str(workdir / "finch_calls.txt")
        if args.max_calls > 0:
            env["FINCH_MAX_CALLS"] = str(args.max_calls)
    if allow_tools:
        budget_note = (
            f"You have a hard limit of {args.max_calls} finch calls total; "
            if args.max_calls > 0
            else ""
        )
        prompt = (
            f"{system_prompt.replace('Bash', 'run_command')}\n\n"
            "Pass BypassSandbox=true and WaitMsBeforeAsync=10000 on run_command calls for finch. "
            "Do not call update_steps, write_file, edit_file, read_file, or search_web. "
            f"{budget_note}Be focused and efficient: batch parallel finch commands per turn, stop as "
            "soon as the documents answer every part of the question, and never run repetitive "
            "per-folder grep sweeps across all folders when you already have the answer. Most "
            "questions need 3-8 finch calls.\n\n"
            f"Question:\n{question_text}"
        )
    else:
        prompt = (
            f"{system_prompt}\n\n"
            "Do not call any tools, including run_command, update_steps, write_file, edit_file, "
            "read_file, or search_web.\n\n"
            f"{question_text}"
        )
    cmd = [
        args.agy_bin,
        "--no-server",
        "--model",
        model,
        "--output-format",
        "json",
        "--json-schema",
        str(schema_path),
        "--settings",
        str(settings_path),
        "--disable-slash-commands",
        "--print-timeout",
        f"{args.timeout_seconds}s",
        "-p",
        prompt,
    ]
    if not model.endswith(("-low", "-medium", "-high", "-xhigh", "-max")):
        cmd.extend(["--effort", args.effort])
    return cmd, "", env, iso_work


def invoke_agent_call(
    qid: str,
    question_text: str,
    model: str,
    args: argparse.Namespace,
    system_prompt: str,
    bin_dir: Path,
    stop_event: threading.Event | None = None,
    allow_tools: bool = True,
) -> tuple[str, list[str], dict[str, Any], int, int]:
    last_error = "unknown error"
    for attempt in range(1, args.retries + 2):
        if stop_event is not None and stop_event.is_set():
            raise RuntimeError(f"{qid} skipped: quota/fatal stop")
        with tempfile.TemporaryDirectory(prefix="erag-agent-q-") as tmpdir:
            workdir = Path(tmpdir)
            counter_file = workdir / "finch_calls.txt"
            if args.backend == "agy":
                cmd, stdin_text, env, run_cwd = build_agy_attempt(
                    question_text,
                    model,
                    args,
                    system_prompt,
                    bin_dir,
                    workdir,
                    allow_tools=allow_tools,
                )
            else:
                env = {k: v for k, v in os.environ.items() if not k.startswith("CLAUDECODE")}
                env.pop("ANTHROPIC_API_KEY", None)
                env["PATH"] = f"{bin_dir}:{env.get('PATH', '/usr/bin:/bin')}"
                if allow_tools:
                    env["FINCH_CALL_COUNTER"] = str(counter_file)
                    if args.max_calls > 0:
                        env["FINCH_MAX_CALLS"] = str(args.max_calls)
                cmd = [
                    args.claude_bin,
                    "-p",
                    "--model",
                    model,
                    "--effort",
                    args.effort,
                    "--no-session-persistence",
                    "--output-format",
                    "json",
                    "--json-schema",
                    ANSWER_SCHEMA,
                    "--tools",
                    "Bash" if allow_tools else "",
                    "--permission-mode",
                    "dontAsk",
                    "--strict-mcp-config",
                    "--setting-sources",
                    "",
                    "--disable-slash-commands",
                    "--system-prompt",
                    system_prompt,
                ]
                if allow_tools:
                    cmd.extend(["--allowedTools", "Bash(finch *)"])
                stdin_text = question_text
                run_cwd = workdir
            try:
                proc = subprocess.run(
                    cmd,
                    input=stdin_text,
                    text=True,
                    capture_output=True,
                    timeout=args.timeout_seconds + 30,
                    check=False,
                    env=env,
                    cwd=run_cwd,
                )
            except subprocess.TimeoutExpired:
                last_error = f"timeout after {args.timeout_seconds}s"
                continue
            try:
                envelope = json.loads(proc.stdout)
            except json.JSONDecodeError:
                envelope = None
            ok = (
                proc.returncode == 0
                and isinstance(envelope, dict)
                and (
                    envelope.get("status") == "SUCCESS"
                    if args.backend == "agy"
                    else not envelope.get("is_error")
                )
            )
            if ok and isinstance(envelope, dict):
                parsed = parse_structured_answer(envelope)
                if parsed is not None:
                    answer_text, doc_ids = parsed
                    calls_used = (
                        int(counter_file.read_text(encoding="utf-8").strip() or "0")
                        if counter_file.exists()
                        else 0
                    )
                    return answer_text, doc_ids, envelope, attempt, calls_used
            detail = ""
            if isinstance(envelope, dict):
                detail = str(
                    envelope.get("error") or envelope.get("result") or envelope.get("subtype") or ""
                )[:300]
            else:
                detail = (proc.stderr or proc.stdout).strip()[:300]
            last_error = f"rc={proc.returncode} {detail}"
            low = detail.lower()
            if any(k in low for k in ("resource_exhausted", "quota", "credit balance", "rate limit exceeded")):
                if stop_event is not None:
                    stop_event.set()
                break
            if "print timeout" in low or "deadline_exceeded" in low:
                break
    raise RuntimeError(f"{qid} failed after {args.retries + 1} attempts: {last_error}")


def parse_batched_show(stdout: str, batch_ids: list[str]) -> dict[str, str]:
    results: dict[str, str] = {}
    current_id: str | None = None
    current_lines: list[str] = []
    next_idx = 0

    def flush() -> None:
        if current_id is None:
            return
        body = "\n".join(current_lines).strip()
        if not body or body == f"# {current_id}\n(document not found)":
            return
        if len(body) > SYNTH_DOC_CHARS:
            body = body[:SYNTH_DOC_CHARS] + "\n[truncated]"
        results[current_id] = body

    for line in stdout.splitlines():
        matched_idx: int | None = None
        for idx in range(next_idx, len(batch_ids)):
            candidate = batch_ids[idx]
            if line == f"# {candidate}" or line.startswith(f"# {candidate}  "):
                matched_idx = idx
                break
        if matched_idx is not None:
            flush()
            current_id = batch_ids[matched_idx]
            current_lines = [line]
            next_idx = matched_idx + 1
        elif current_id is not None:
            current_lines.append(line)
    flush()
    return results


def extract_referenced_doc_ids(text: str, limit: int = 2) -> list[tuple[str, str]]:
    marker = "Referenced documents (run links for all):"
    pos = text.rfind(marker)
    if pos < 0:
        return []
    refs: list[tuple[str, str]] = []
    for line in text[pos + len(marker) :].splitlines():
        if not line.startswith("  - "):
            if refs and line.strip():
                break
            continue
        rest = line[4:].strip()
        doc_id = rest.split("  ", 1)[0].strip()
        via = ""
        via_idx = rest.rfind("(via ")
        if via_idx >= 0 and rest.endswith(")"):
            via = rest[via_idx + 5 : -1].strip()
        if doc_id:
            refs.append((doc_id, via))
            if len(refs) >= limit:
                break
    return refs


def fetch_show_batch(
    finch_bin: str, doc_ids: list[str], env: dict[str, str]
) -> dict[str, str]:
    results: dict[str, str] = {}
    for start in range(0, len(doc_ids), 20):
        chunk = doc_ids[start : start + 20]
        proc = subprocess.run(
            [finch_bin, "show", "--", *chunk],
            capture_output=True,
            text=True,
            timeout=60,
            check=False,
            env=env,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            results.update(parse_batched_show(proc.stdout, chunk))
    return results


def hydrate_documents(
    bin_dir: Path,
    docs_a: list[str],
    docs_b: list[str],
    max_total_chars: int,
) -> list[tuple[str, str, str]]:
    finch_bin = str(bin_dir / "finch")
    env = {k: v for k, v in os.environ.items() if k not in ("FINCH_MAX_CALLS", "FINCH_CALL_COUNTER")}
    uniq_a = list(dict.fromkeys(docs_a))
    uniq_b = list(dict.fromkeys(docs_b))
    set_a, set_b = set(uniq_a), set(uniq_b)
    has_two = bool(uniq_b)
    prioritized: list[tuple[str, str]] = []
    for doc_id in uniq_a:
        if doc_id in set_b:
            prioritized.append((doc_id, "Cited by both passes"))
    for doc_id in uniq_a:
        if doc_id not in set_b:
            prioritized.append((doc_id, "Cited by pass 1 only" if has_two else ""))
    for doc_id in uniq_b:
        if doc_id not in set_a:
            prioritized.append((doc_id, "Cited by pass 2 only"))
    prioritized = prioritized[:SYNTH_MAX_DOCS]
    if not prioritized:
        return []
    primary_ids = [doc_id for doc_id, _ in prioritized]
    results = fetch_show_batch(finch_bin, primary_ids, env)
    seen_ids = set(primary_ids)
    linked_entries: list[tuple[str, str]] = []
    for doc_id in primary_ids[:6]:
        if len(linked_entries) >= 3:
            break
        text = results.get(doc_id)
        if not text:
            continue
        for target_id, via in extract_referenced_doc_ids(text, limit=2):
            if len(linked_entries) >= 3:
                break
            if target_id not in seen_ids:
                seen_ids.add(target_id)
                label = f"Referenced by {doc_id} via {via}" if via else f"Referenced by {doc_id}"
                linked_entries.append((target_id, label))
    if linked_entries:
        results.update(fetch_show_batch(finch_bin, [d for d, _ in linked_entries], env))
    ordered: list[tuple[str, str, str]] = []
    used_chars = 0
    for doc_id, badge in prioritized + linked_entries:
        text = results.get(doc_id)
        if text is None:
            continue
        if used_chars + len(text) > max_total_chars and ordered:
            break
        ordered.append((doc_id, badge, text))
        used_chars += len(text)
    return ordered


def build_synthesis_prompt(
    question: str,
    cand_a: tuple[str, list[str]],
    cand_b: tuple[str, list[str]] | None,
    hydrated: list[tuple[str, str, str]],
) -> str:
    parts = [
        f"## Question\n{question}",
        f"## Candidate A\nCited IDs: {', '.join(cand_a[1]) or '(none)'}\nAnswer:\n{cand_a[0]}",
    ]
    if cand_b is not None:
        parts.append(
            f"## Candidate B\nCited IDs: {', '.join(cand_b[1]) or '(none)'}\nAnswer:\n{cand_b[0]}"
        )
    doc_blocks = [
        f"### Document: {doc_id} [{badge}]\n{text}" if badge else f"### Document: {doc_id}\n{text}"
        for doc_id, badge, text in hydrated
    ]
    parts.append("## Hydrated Documents\n" + "\n\n".join(doc_blocks))
    return "\n\n".join(parts)


def run_one(
    item: dict[str, Any],
    args: argparse.Namespace,
    system_prompt: str,
    bin_dir: Path,
    stop_event: threading.Event | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    t0 = time.time()
    qid = item["question_id"]
    ans_a, docs_a, env_a, att_a, calls_a = invoke_agent_call(
        qid,
        item["question"],
        args.model,
        args,
        system_prompt,
        bin_dir,
        stop_event,
        allow_tools=True,
    )
    if not args.verify:
        elapsed = round(time.time() - t0, 2)
        answer_row = {"question_id": qid, "answer": ans_a, "document_ids": docs_a}
        trace_row = {
            "question_id": qid,
            "question_type": item["question_type"],
            "backend": args.backend,
            "model": args.model,
            "effort": args.effort,
            "verify": False,
            "attempts": att_a,
            "calls_a": calls_a,
            "elapsed_s": elapsed,
            "num_turns": env_a.get("num_turns"),
            "usage": env_a.get("usage"),
            "total_cost_usd": env_a.get("total_cost_usd"),
            "document_ids": docs_a,
            "answer": ans_a,
        }
        return answer_row, trace_row

    low_a = ans_a.lower()
    hedged_a = any(marker in low_a for marker in HEDGE_MARKERS)
    if args.verify_mode == "synth-multidoc":
        needs_pass2 = args.always_pass2 or not docs_a or hedged_a
    else:
        needs_pass2 = (
            args.always_pass2
            or not docs_a
            or calls_a >= VERIFY_PASS2_MIN_CALLS
            or hedged_a
        )
    cand_b: tuple[str, list[str]] | None = None
    env_b: dict[str, Any] = {}
    calls_b = 0
    if needs_pass2:
        pass2_system = f"{PASS2_PREAMBLE}\n\n{system_prompt}"
        if docs_a:
            pass2_q = (
                f"{item['question']}\n\n"
                "Verification search notes (check whether a more directly matching, authoritative, "
                "or linked primary document exists; if a pass-1 candidate is a lookalike decoy "
                "missing a required qualifier, re-run finch context or finch find with "
                "--exclude on those IDs plus --alt rewrites):\n"
                f"- Already cited IDs from pass 1: {', '.join(docs_a[:30])}"
            )
        else:
            pass2_q = (
                f"{item['question']}\n\n"
                "Pass 1 found no supporting documents. Rewrite your search queries with alternate "
                "terms, acronyms, broader keywords, finch find --semantic, and finch grep."
            )
        try:
            ans_b, docs_b, env_b, _, calls_b = invoke_agent_call(
                qid,
                pass2_q,
                args.model,
                args,
                pass2_system,
                bin_dir,
                stop_event,
                allow_tools=True,
            )
            cand_b = (ans_b, docs_b)
        except Exception:
            cand_b = None

    docs_b = cand_b[1] if cand_b is not None else []
    union_ids = list(dict.fromkeys(docs_a + docs_b))
    run_synth = bool(union_ids) and (
        args.verify_mode == "full"
        or cand_b is not None
        or len(union_ids) >= SYNTH_MULTIDOC_MIN_DOCS
    )
    max_total_chars = (
        SYNTH_MAX_TOTAL_CHARS_CLAUDE if args.backend == "claude" else SYNTH_MAX_TOTAL_CHARS_AGY
    )
    hydrated = hydrate_documents(bin_dir, docs_a, docs_b, max_total_chars) if run_synth else []
    final_ans, final_docs = ans_a, docs_a
    env_s: dict[str, Any] = {}
    if hydrated:
        synth_model = args.synth_model or args.model
        synth_prompt = build_synthesis_prompt(item["question"], (ans_a, docs_a), cand_b, hydrated)
        try:
            s_ans, s_docs, env_s, _, _ = invoke_agent_call(
                qid,
                synth_prompt,
                synth_model,
                args,
                SYNTH_SYSTEM,
                bin_dir,
                stop_event,
                allow_tools=False,
            )
            hydrated_set = {doc_id for doc_id, _, _ in hydrated}
            filtered_docs = [doc_id for doc_id in s_docs if doc_id in hydrated_set]
            final_ans = s_ans
            final_docs = filtered_docs
        except Exception:
            if not docs_a and cand_b is not None and cand_b[1]:
                final_ans, final_docs = cand_b
    elif cand_b is not None and cand_b[1]:
        final_ans, final_docs = cand_b

    elapsed = round(time.time() - t0, 2)
    answer_row = {"question_id": qid, "answer": final_ans, "document_ids": final_docs}
    trace_row = {
        "question_id": qid,
        "question_type": item["question_type"],
        "backend": args.backend,
        "model": args.model,
        "synth_model": args.synth_model or args.model,
        "effort": args.effort,
        "verify": True,
        "verify_mode": args.verify_mode,
        "ran_pass2": needs_pass2,
        "ran_synth": bool(hydrated),
        "attempts": att_a,
        "calls_a": calls_a,
        "calls_b": calls_b,
        "elapsed_s": elapsed,
        "num_turns": env_a.get("num_turns"),
        "pass1_docs": docs_a,
        "pass2_docs": docs_b,
        "hydrated_docs": [doc_id for doc_id, _, _ in hydrated],
        "pass1_usage": env_a.get("usage"),
        "pass2_usage": env_b.get("usage"),
        "synth_usage": env_s.get("usage"),
        "document_ids": final_docs,
        "answer": final_ans,
    }
    return answer_row, trace_row


def main() -> int:
    args = parse_args()
    system_prompt = args.prompt_file.read_text(encoding="utf-8")
    ssh_host: str | None = None
    if args.local_finch is None:
        if args.ssh_host:
            ssh_host = args.ssh_host
        elif args.ec2_instance:
            ssh_host = resolve_ec2_ip(args.ec2_instance)
        else:
            raise SystemExit("Pass --local-finch, --ssh-host, or --ec2-instance (or set FINCH_EC2_INSTANCE).")

    items = load_questions(args)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    answers_path = args.out_dir / "answers.jsonl"
    traces_path = args.out_dir / "traces.jsonl"
    done = load_completed_ids(answers_path)
    pending = [item for item in items if item["question_id"] not in done]
    print(
        f"total={len(items)} completed={len(done)} pending={len(pending)} "
        f"model={args.model} effort={args.effort} workers={args.workers}",
        flush=True,
    )
    if not pending:
        return 0

    lock = threading.Lock()
    stop_event = threading.Event()
    failures: list[str] = []
    finished = 0
    managed_ctl: Path | None = None
    if ssh_host is not None and not args.ssh_control_path:
        ctl = Path(f"/tmp/erag-ssh-{os.getpid()}.sock")
        ctl_cmd = ["ssh", "-MNf", "-S", str(ctl)]
        if args.ssh_reverse_port:
            ctl_cmd.extend(["-R", f"{args.ssh_reverse_port}:127.0.0.1:{args.ssh_reverse_port}"])
        if args.ssh_key is not None:
            ctl_cmd.extend(["-i", str(args.ssh_key)])
        ctl_cmd.extend([
            "-o",
            "StrictHostKeyChecking=no",
            "-o",
            "BatchMode=yes",
            "-o",
            "ConnectTimeout=15",
            "-o",
            "ServerAliveInterval=15",
            "-o",
            "ServerAliveCountMax=3",
            f"{args.ssh_user}@{ssh_host}",
        ])
        if subprocess.run(ctl_cmd, check=False, capture_output=True).returncode == 0 and ctl.exists():
            args.ssh_control_path = str(ctl)
            managed_ctl = ctl
    try:
        with tempfile.TemporaryDirectory(prefix="erag-finch-bin-") as tmp_bin:
            bin_dir = Path(tmp_bin)
            build_finch_shim(bin_dir, args, ssh_host)
            with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
                futs = {
                    pool.submit(run_one, item, args, system_prompt, bin_dir, stop_event): item
                    for item in pending
                }
                for fut in concurrent.futures.as_completed(futs):
                    item = futs[fut]
                    try:
                        answer_row, trace_row = fut.result()
                    except Exception as exc:
                        with lock:
                            failures.append(str(exc))
                            print(f"ERROR {exc}", file=sys.stderr, flush=True)
                        continue
                    with lock:
                        with answers_path.open("a", encoding="utf-8") as ah:
                            ah.write(json.dumps(answer_row, ensure_ascii=False) + "\n")
                        with traces_path.open("a", encoding="utf-8") as th:
                            th.write(json.dumps(trace_row, ensure_ascii=False) + "\n")
                        finished += 1
                        print(
                            f"[{finished}/{len(pending)}] {item['question_id']} ({item['question_type']}) "
                            f"turns={trace_row.get('num_turns')} docs={len(answer_row['document_ids'])} "
                            f"elapsed={trace_row['elapsed_s']}s",
                            flush=True,
                        )
    finally:
        if managed_ctl is not None:
            subprocess.run(
                ["ssh", "-S", str(managed_ctl), "-O", "exit", f"{args.ssh_user}@{ssh_host}"],
                check=False,
                capture_output=True,
            )
    if failures:
        print(f"completed with {len(failures)} failures", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
