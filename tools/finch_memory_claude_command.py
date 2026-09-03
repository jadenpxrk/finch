#!/usr/bin/env python3
"""Claude Code (`claude -p`) backend for finch-memory-bench external commands.

Same stdin request / stdout JSON contract as finch_memory_openai_command.py and the same
prompts and schemas; only the model call differs. Uses the logged-in Claude Code account
(no API key). Intended for the extractor-quality experiment: is extraction quality
bounded by the model or by the harness?
"""
import argparse
import json
import os
import subprocess
import sys
import tempfile
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import finch_memory_openai_command as openai_cmd  # noqa: E402


def call_claude(model: str, effort: str, system: str, user: str, schema: dict, timeout_s: int):
    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as handle:
        json.dump(schema, handle)
        schema_path = handle.name
    cmd = [
        "claude", "-p",
        "--model", model,
        "--effort", effort,
        "--output-format", "json",
        "--json-schema", open(schema_path).read(),
        "--system-prompt", system,
        "--no-session-persistence",
        "--disable-slash-commands",
        "--tools", "",
    ]
    env = {k: v for k, v in os.environ.items() if not k.startswith("CLAUDECODE")}
    last_err = None
    for attempt in range(6):
        try:
            proc = subprocess.run(cmd, input=user, capture_output=True, text=True, timeout=timeout_s, env=env)
        except subprocess.TimeoutExpired:
            last_err = "timeout"
            continue
        if proc.returncode != 0:
            last_err = f"exit {proc.returncode}: stderr={proc.stderr[-400:]!r} stdout={proc.stdout[-400:]!r}"
            time.sleep(15 * (attempt + 1))
            continue
        try:
            raw = json.loads(proc.stdout)
        except json.JSONDecodeError:
            last_err = f"non-json stdout: {proc.stdout[-300:]}"
            continue
        if raw.get("is_error"):
            last_err = f"is_error: {str(raw.get('result'))[-300:]}"
            time.sleep(15 * (attempt + 1))
            continue
        parsed = raw.get("structured_output")
        if parsed is None:
            try:
                parsed = json.loads(raw.get("result") or "")
            except json.JSONDecodeError:
                last_err = "no structured_output"
                continue
        os.unlink(schema_path)
        return parsed, raw
    os.unlink(schema_path)
    print(f"claude command failed: {last_err}", file=sys.stderr)
    return None, last_err


def empty_response_for(schema: dict) -> dict:
    """Minimal object satisfying the response schema: a no-op record batch. Used only when the
    backend deterministically refuses a batch (e.g. a safety filter on filler content), so the
    run continues with that batch contributing nothing instead of aborting."""
    out = {}
    for key in schema.get("required", []):
        prop = (schema.get("properties") or {}).get(key) or {}
        kind = prop.get("type")
        if isinstance(kind, list):
            kind = next((k for k in kind if k != "null"), "null")
        out[key] = {"array": [], "object": {}, "string": "", "boolean": False,
                    "number": 0, "integer": 0}.get(kind)
    return out


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("purpose", choices=["extractor", "state-selector", "reader"])
    parser.add_argument("--model", default="opus")
    parser.add_argument("--effort", default="medium")
    parser.add_argument("--timeout", type=int, default=900)
    args = parser.parse_args()
    request = json.load(sys.stdin)
    schema = openai_cmd.schema_for(args.purpose, request)
    parsed, raw = call_claude(
        args.model,
        args.effort,
        openai_cmd.system_prompt(args.purpose, request),
        openai_cmd.user_prompt(args.purpose, request),
        schema,
        args.timeout,
    )
    if parsed is None:
        # Empty-batch fallback is ONLY for deterministic content refusals (safety filters):
        # those never succeed on retry, and an empty batch is the honest outcome. Transient or
        # quota failures must fail hard so the run stops cleanly and resumes from cache later —
        # falling back there would silently corrupt the run with missing extractions.
        refusal = any(
            marker in str(raw).lower()
            for marker in ("cyber", "safeguard", "policy", "filter", "refus")
        )
        if args.purpose == "extractor" and refusal:
            fallback = empty_response_for(schema)
            fallback["_claude_error_fallback"] = str(raw)[:200]
            print(json.dumps(fallback, ensure_ascii=False))
            return 0
        return 1
    usage = raw.get("usage") or {}
    parsed["_claude_usage"] = {
        "input_tokens": usage.get("input_tokens"),
        "cache_read_input_tokens": usage.get("cache_read_input_tokens"),
        "cache_creation_input_tokens": usage.get("cache_creation_input_tokens"),
        "output_tokens": usage.get("output_tokens"),
        "total_cost_usd": raw.get("total_cost_usd"),
        "duration_api_ms": raw.get("duration_api_ms"),
    }
    models = list((raw.get("modelUsage") or {}).keys())
    parsed["_claude_model"] = ",".join(models) if models else args.model
    if args.purpose == "reader":
        parsed["_finch_reader_protocol"] = "grounded-emission-v1"
    if args.purpose == "extractor":
        phase = request.get("phase")
        flags = {
            "bind_slots": "_slot_binder_passes",
            "extract_identity_records": "_identity_extractor_passes",
            "repair_lifecycle_state": "_lifecycle_repair_passes",
            "verify_lifecycle_repair": "_lifecycle_repair_verifier_passes",
            "recover_lifecycle_repair_grounding": "_lifecycle_repair_grounded_recovery_passes",
            "confirm_lifecycle_repair_slot": "_lifecycle_repair_slot_confirmation_passes",
            "resolve_correction_targets": "_correction_target_resolver_passes",
            "repair_dependency_rules": "_dependency_rule_repair_passes",
            "verify_dependency_rule_repair": "_dependency_rule_repair_verifier_passes",
        }
        if phase in flags:
            parsed[flags[phase]] = 1
        else:
            parsed["_extractor_passes"] = 1
            if request.get("known_slots") is not None:
                parsed["supports_slot_binding"] = False
    print(json.dumps(parsed, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
