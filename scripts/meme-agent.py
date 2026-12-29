#!/usr/bin/env python3
"""Answer MEME with a Codex agent, using the saved packets of a source run.

usage: meme-agent.py setup <source-run> <new-run> <view|raw|both|search> [first-episodes]
       meme-agent.py reader <view|raw|both|search> [claude-model]   (a bench reader command: JSON on stdin and stdout)

view answers from the packet with the official prompt. raw searches the sessions before the question.
both reads the packet first and searches the sessions only for what the packet does not answer.
search does the same but must search unless the packet states a value or a forget.
"""
import json
import glob
import os
import shlex
import shutil
import ssl
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BENCH_DATA_DIR = Path(os.environ.get("FINCH_BENCH_DATA_DIR", ROOT / "target/keep/bench-data"))
DATASET = Path(os.environ.get("MEME_DATASET", BENCH_DATA_DIR / "MEME/MEME-public/dataset/meme_filler32k.json"))
MARK = "@@SESSIONS "
STEPS = 16
OUTPUT_CHARS = 60_000
try:
    import certifi
    SSL = ssl.create_default_context(cafile=certifi.where())
except ImportError:
    SSL = ssl.create_default_context()
ANSWER = """If the information is not available, say you don't have that information.
Answer with ONLY the value. Do not explain or add context."""
OFFICIAL = """Answer the user's question based ONLY on the context provided below.
If the information is not in the context, say you don't have that information.
Answer with ONLY the value. Do not explain or add context.

Context:
{context}

Question: {question}"""
SESSIONS = """The session_*.md files in this directory are the user's past conversations in date order.
Search and read them with rg and cat. The user's facts can change, so use the latest statement.
Do not report a fact that the user asked you to forget. Use only what the files state or imply."""
RAW = SESSIONS + "\n\n" + ANSWER + "\n\nQuestion: {question}"
BOTH = """The memory below is the current state that a memory system tracks for this user. Read it first.
It is the authority on what is true now and on what is forgotten. If it answers the question, answer from it
without opening other files. If it does not, search the conversations for the missing part. Do not bring back
a value that the memory replaced or forgot.

""" + SESSIONS + "\n\n" + ANSWER + "\n\nMemory:\n{context}\n\nQuestion: {question}"
SEARCH = """The memory below is the current state that a memory system tracks for this user. Read it first.
If it states a supported value that answers the question, answer from it without opening other files.
If it marks the fact as forgotten or deleted, say you don't have that information and do not search.
In every other case, such as an unsupported fact, a missing fact or a list that can be incomplete, search the
conversations before you answer. Do not say that you don't have the information before you search.
Do not bring back a value that the memory replaced.

""" + SESSIONS + "\n\n" + ANSWER + "\n\nMemory:\n{context}\n\nQuestion: {question}"
PROMPTS = {"view": OFFICIAL, "raw": RAW, "both": BOTH, "search": SEARCH}


def setup(source: str, target: str, arm: str, first: int) -> None:
    src, dst = ROOT / "target/bench-runs" / source, ROOT / "target/bench-runs" / target
    by_id = {e["episode_id"]: e for e in json.load(open(DATASET))[:first]}
    dst.mkdir(parents=True)
    for name in ("config.json", "dataset_manifest.json", "manifest.json", "stages", "packing", "retrieval", "reports"):
        path = src / name
        if path.is_dir():
            shutil.copytree(path, dst / name)
        elif path.exists():
            shutil.copy2(path, dst / name)
    packed, rows = dst / "packing/packed_contexts.jsonl", []
    for line in open(packed):
        row = json.loads(line)
        _, episode_part, block, _ = row["case_id"].split(":")
        episode = by_id.get(episode_part.removeprefix("episode_"))
        if row["mode"] != "vector" or episode is None:
            continue
        sessions = dst / "sessions" / f"{episode['episode_id']}_{block}"
        if not sessions.exists():
            sessions.mkdir(parents=True)
            for index, session in enumerate(episode["sessions"][: episode[block]["position_after_session"] + 1]):
                turns = "\n".join(f'{t["role"]}: {t["content"]}' for t in session["conversation"])
                (sessions / f"session_{index + 1:03d}.md").write_text(f"Date: {session.get('timestamp', '')}\n\n{turns}\n")
        if arm != "view":
            row["context"]["body"] = f"{MARK}{sessions}\n{row['context']['body'] if arm != 'raw' else ''}"
        rows.append(row)
    with open(packed, "w") as out:
        out.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
    print(f"{arm}: {len(rows)} cases")


def run_command(line: str, cwd: str) -> str:
    """Runs one read-only command in cwd, without a shell."""
    try:
        words = shlex.split(line)
    except ValueError as error:
        return f"error: {error}"
    if not words or words[0] not in {"rg", "cat", "ls", "head", "tail", "wc"}:
        return "error: use rg, cat, ls, head, tail or wc"
    if any(w.startswith(("/", "--pre")) or ".." in w.split("/") for w in words[1:]):
        return "error: stay in this directory"
    args = [m for w in words[1:] for m in (sorted(glob.glob(w, root_dir=cwd)) if "session_" in w and "*" in w else [w]) or [w]]
    if words[0] == "rg" and not any(a.startswith("session_") or a == "." for a in args):
        args.append(".")
    out = subprocess.run([words[0], *args], cwd=cwd, capture_output=True, text=True, stdin=subprocess.DEVNULL, timeout=60)
    text = out.stdout or out.stderr or "(no output)"
    return text if len(text) <= OUTPUT_CHARS else text[:OUTPUT_CHARS] + f"\n... output cut at {OUTPUT_CHARS} characters. Search with narrower terms."


def post(key: str, body: dict) -> dict:
    data = json.dumps(body).encode()
    wait = 5
    for _ in range(8):
        req = urllib.request.Request("https://api.anthropic.com/v1/messages", data, {
            "x-api-key": key, "anthropic-version": "2023-06-01", "content-type": "application/json",
            "anthropic-beta": "context-management-2025-06-27,server-side-fallback-2026-07-01"})
        try:
            with urllib.request.urlopen(req, timeout=600, context=SSL) as response:
                return json.load(response)
        except urllib.error.HTTPError as error:
            if error.code != 429 and error.code < 500:
                raise SystemExit(f"API error {error.code}: {error.read().decode()[:500]}")
        except OSError:
            pass
        time.sleep(wait)
        wait = min(wait * 2, 120)
    raise SystemExit("API retries ran out")


def claude(model: str, prompt: str, cwd: str | None) -> int:
    key = next(l.split("=", 1)[1].strip() for l in open(Path.home() / ".config/finch/anthropic.env") if l.startswith("ANTHROPIC_API_KEY="))
    body = {"model": model, "max_tokens": 16000, "output_config": {"effort": "medium"}, "cache_control": {"type": "ephemeral"},
            "fallbacks": "default", "messages": [{"role": "user", "content": prompt}]}
    if cwd:
        body["tools"] = [{"name": "run", "description": "Runs one read-only command in the conversations directory: rg, cat, ls, head, tail or wc. There is no shell, so pipes do not work.",
                          "input_schema": {"type": "object", "properties": {"command": {"type": "string"}}, "required": ["command"]}}]
        body["context_management"] = {"edits": [{"type": "clear_tool_uses_20250919", "trigger": {"type": "input_tokens", "value": 60000},
                                                 "keep": {"type": "tool_uses", "value": 8}, "clear_at_least": {"type": "input_tokens", "value": 20000}}]}
    usage, trace, answer = {}, [], ""
    for step in range(STEPS + 3):
        response = post(key, body)
        for name, value in (response.get("usage") or {}).items():
            if isinstance(value, int):
                usage[name] = usage.get(name, 0) + value
        content = response.get("content") or []
        uses = [b for b in content if b.get("type") == "tool_use"]
        if not uses:
            answer = "".join(b.get("text", "") for b in content if b.get("type") == "text").strip()
            break
        body["messages"].append({"role": "assistant", "content": content})
        results = []
        for use in uses:
            text = run_command(str(use["input"].get("command", "")), cwd)
            trace.append([use["input"].get("command", "")[:300], len(text)])
            results.append({"type": "tool_result", "tool_use_id": use["id"], "content": text})
        if step + 1 >= STEPS:
            results.append({"type": "text", "text": "You reached the step limit. Answer now with the best answer the files support."})
        body["messages"].append({"role": "user", "content": results})
    if not answer:
        print("no answer", file=sys.stderr)
        return 1
    print(json.dumps({"evidence_notes": [], "answer": answer, "citations": [], "confidence": "medium", "_openai_model": model,
                      "_openai_usage": usage, "_commands": len(trace), "_trace": trace}, ensure_ascii=False))
    return 0


def reader(arm: str, model: str | None) -> int:
    request = json.load(sys.stdin)
    context, cwd = request.get("context", ""), None
    if MARK in context:
        head, _, context = context[context.index(MARK) + len(MARK):].partition("\n")
        cwd = head.strip()
    prompt = PROMPTS[arm].format(context=context, question=request.get("question", ""))
    if model:
        return claude(model, prompt, cwd)
    env = {k: v for k, v in os.environ.items() if k != "OPENAI_API_KEY"}
    with tempfile.TemporaryDirectory() as empty:
        for attempt in range(3):
            run = subprocess.run(
                ["codex", "exec", "--json", "--skip-git-repo-check", "--ephemeral", "-s", "read-only", "-C", cwd or empty,
                 "-m", "gpt-6.1-sol", "-c", 'model_reasoning_effort="medium"', "-c", 'service_tier="priority"',
                 "-c", 'forced_login_method="chatgpt"', prompt],
                env=env, capture_output=True, text=True, stdin=subprocess.DEVNULL)
            answer, usage, commands, trace = "", {}, 0, []
            for line in run.stdout.splitlines():
                try:
                    event = json.loads(line)
                except ValueError:
                    continue
                item = event.get("item") or {}
                if event.get("type") == "item.completed" and item.get("type") == "agent_message":
                    answer = item.get("text", "")
                if event.get("type") == "item.completed" and item.get("type") == "command_execution":
                    commands += 1
                    trace.append([item.get("command", "")[:300], len(item.get("aggregated_output") or "")])
                if event.get("type") == "turn.completed":
                    usage = event.get("usage") or usage
            if answer.strip():
                print(json.dumps({"evidence_notes": [], "answer": answer.strip(), "citations": [], "confidence": "medium",
                                  "_openai_model": "gpt-6.1-sol", "_openai_usage": usage, "_commands": commands, "_trace": trace,
                                  "_meme_answer_protocol": f"codex-{arm}"}, ensure_ascii=False))
                return 0
    print(run.stderr[-2000:], file=sys.stderr)
    return 1


if __name__ == "__main__":
    if sys.argv[1] == "setup":
        setup(sys.argv[2], sys.argv[3], sys.argv[4], int(sys.argv[5]) if len(sys.argv) > 5 else 100)
    else:
        raise SystemExit(reader(sys.argv[2], sys.argv[3] if len(sys.argv) > 3 else None))
