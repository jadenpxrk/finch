#!/usr/bin/env python3
"""Claude backend for the finch-memory extractor, state selector, and reader.
Same stdin/stdout contract and prompts/schemas as the OpenAI backend. By default it uses claude -p
--json-schema structured output on the signed-in Claude subscription; --api calls the Messages API
with an API key."""
import argparse, json, os, subprocess, sys, tempfile, time, urllib.error, urllib.request

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import finch_memory_openai_command as openai_cmd
from finch_memory_http import ssl_context
from finch_memory_codex_command import (
    coerce_to_schema, drop_enum_invalid, drop_incomplete_records, empty_response_for,
)


def is_refusal(stdout: str, envelope: object) -> bool:
    if isinstance(envelope, dict) and envelope.get("stop_reason") == "refusal":
        return True
    return any(
        marker in stdout
        for marker in (
            "real-time-cyber-safeguards",
            "https://www.anthropic.com/legal/aup",
            "can't help with this",
        )
    )


def call_claude(model, effort, system, user, schema, timeout_s):
    env = {k: v for k, v in os.environ.items() if not k.startswith("CLAUDECODE")}
    env.pop("ANTHROPIC_API_KEY", None)
    cmd = [
        "claude", "-p",
        "--model", model,
        "--effort", effort,
        "--no-session-persistence",
        "--output-format", "json",
        "--tools", "",
        "--strict-mcp-config",
        "--setting-sources", "",
        "--system-prompt", system,
        "--json-schema", json.dumps(schema),
    ]
    last_err = None
    with tempfile.TemporaryDirectory() as td:
        for attempt in range(6):
            try:
                proc = subprocess.run(cmd, input=user, capture_output=True, text=True,
                                      timeout=timeout_s, env=env, cwd=td)
            except subprocess.TimeoutExpired:
                last_err = "timeout"
                continue
            try:
                envelope = json.loads(proc.stdout)
            except json.JSONDecodeError:
                envelope = None
            if is_refusal(proc.stdout, envelope):
                print("claude refused the request (safeguard/AUP); returning an empty response", file=sys.stderr)
                return {**empty_response_for(schema), "_claude_refused": True}, None
            if proc.returncode != 0 or not isinstance(envelope, dict) or envelope.get("is_error"):
                last_err = f"exit {proc.returncode}: stderr={proc.stderr[-400:]!r} stdout={proc.stdout[-400:]!r}"
                time.sleep(30 * (attempt + 1))
                continue
            parsed = envelope.get("structured_output")
            if not isinstance(parsed, dict):
                last_err = f"no structured output: {str(envelope.get('result'))[:200]}"
                continue
            return finish(parsed, schema, envelope.get("usage", {})), None
    print(f"claude command failed: {last_err}", file=sys.stderr)
    return None, last_err


def call_api(model, effort, system, user, schema, timeout_s):
    """Calls the Messages API with ANTHROPIC_API_KEY or ~/.config/finch/anthropic.env, billed as API usage."""
    key = os.environ.get("ANTHROPIC_API_KEY", "").strip() or next(
        l.split("=", 1)[1].strip() for l in open(os.path.expanduser("~/.config/finch/anthropic.env"))
        if l.startswith("ANTHROPIC_API_KEY="))
    sys_prompt = f"{system}\n\nAlways finish by calling the emit tool with the JSON response."
    body = json.dumps({"model": model, "max_tokens": 32000, "system": sys_prompt,
                       "cache_control": {"type": "ephemeral"},
                       "messages": [{"role": "user", "content": user}], "output_config": {"effort": effort},
                       "tools": [{"name": "emit", "description": "Emit the response.", "input_schema": schema}]}).encode()
    request = urllib.request.Request("https://api.anthropic.com/v1/messages", body, {
        "x-api-key": key, "anthropic-version": "2023-06-01", "content-type": "application/json"})
    last_err, wait = None, 5
    for attempt in range(8):
        try:
            with urllib.request.urlopen(request, timeout=timeout_s, context=ssl_context()) as response:
                envelope = json.load(response)
        except urllib.error.HTTPError as error:
            last_err = f"API error {error.code}: {error.read().decode()[:400]}"
            if error.code != 429 and error.code < 500:
                break
        except OSError as error:
            last_err = str(error)
        else:
            if envelope.get("stop_reason") == "refusal":
                print("claude refused the request; returning an empty response", file=sys.stderr)
                return {**empty_response_for(schema), "_claude_refused": True}, None
            parsed = next((b.get("input") for b in envelope.get("content") or [] if b.get("type") == "tool_use"), None)
            if not isinstance(parsed, dict):
                text = "\n".join(b.get("text", "") for b in envelope.get("content") or [] if b.get("type") == "text").strip()
                if "{" in text and "}" in text:
                    try:
                        parsed = json.loads(text[text.index("{") : text.rindex("}") + 1])
                    except json.JSONDecodeError:
                        parsed = None
            if isinstance(parsed, dict):
                return finish(parsed, schema, envelope.get("usage", {})), None
            last_err = f"no structured output (stop {envelope.get('stop_reason')})"
        time.sleep(wait)
        wait = min(wait * 2, 120)
    print(f"claude command failed: {last_err}", file=sys.stderr)
    return None, last_err


def finish(parsed, schema, usage):
    coerce_to_schema(parsed, schema)
    for key, sub in (schema.get("properties") or {}).items():
        kind = sub.get("type")
        kinds = kind if isinstance(kind, list) else [kind]
        if "array" in kinds and not isinstance(parsed.get(key), list):
            parsed[key] = []
    dropped = drop_enum_invalid(parsed, schema)
    if dropped:
        parsed["_claude_dropped_enum_invalid"] = dropped
    incomplete = drop_incomplete_records(parsed)
    if incomplete:
        parsed["_claude_dropped_incomplete"] = incomplete
    parsed["_claude_usage"] = usage
    return parsed


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("purpose", choices=["extractor", "reader", "state-selector"])
    parser.add_argument("--model", default="claude-opus-5-5")
    parser.add_argument("--effort", default="medium")
    parser.add_argument("--timeout", type=int, default=900)
    parser.add_argument("--api", action="store_true", help="call the Messages API with an API key instead of the claude CLI")
    args = parser.parse_args()
    request = json.load(sys.stdin)
    schema = openai_cmd.schema_for(args.purpose, request)
    parsed, _ = (call_api if args.api else call_claude)(
        args.model,
        args.effort,
        openai_cmd.system_prompt(args.purpose, request),
        openai_cmd.user_prompt(args.purpose, request),
        schema,
        args.timeout,
    )
    if parsed is None:
        return 1
    parsed["_claude_model"] = args.model
    if args.purpose == "reader":
        parsed["_finch_reader_protocol"] = "grounded-emission-v1"
    if args.purpose == "extractor":
        phase = openai_cmd.extractor_phase(request)
        parsed[phase.pass_counter] = 1
        if phase is openai_cmd.JOINT_EXTRACTION and request.get("known_slots") is not None:
            parsed["supports_slot_binding"] = False
    print(json.dumps(parsed, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
