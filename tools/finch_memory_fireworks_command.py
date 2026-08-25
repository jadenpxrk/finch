#!/usr/bin/env python3
"""Fireworks (OpenAI-compatible) backend for the finch-memory extractor.

Same stdin request / stdout JSON contract and the same prompts/schemas as
finch_memory_openai_command.py; only the endpoint/model differ. Structured
output is requested via response_format json_object plus the schema in the
prompt, validated locally with retries."""
import argparse
import json
import os
import sys
import time
import urllib.request

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import finch_memory_openai_command as openai_cmd  # noqa: E402


def call_fireworks(key, model, system, user, schema, max_tokens=24576):
    payload = {
        "model": model,
        "max_tokens": max_tokens,
        "temperature": 0,
        "response_format": {"type": "json_object", "schema": schema},
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
    }
    last = None
    for attempt in range(5):
        req = urllib.request.Request(
            "https://api.fireworks.ai/inference/v1/chat/completions",
            data=json.dumps(payload).encode(),
            headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=600, context=openai_cmd.ssl_context()) as resp:
                raw = json.load(resp)
        except Exception as exc:  # noqa: BLE001
            last = f"request failed: {exc}"
            time.sleep(5 * (attempt + 1))
            continue
        text = (raw.get("choices") or [{}])[0].get("message", {}).get("content")
        try:
            return json.loads(text), raw
        except (TypeError, json.JSONDecodeError) as exc:
            last = f"invalid json: {exc}: {str(text)[:200]}"
    print(f"fireworks command failed: {last}", file=sys.stderr)
    return None, None


def main() -> int:
    openai_cmd.load_dotenv()
    parser = argparse.ArgumentParser()
    parser.add_argument("purpose", choices=["extractor"])
    parser.add_argument("--model", default="accounts/fireworks/models/deepseek-v4-flash-0731")
    args = parser.parse_args()
    key = os.getenv("FIREWORKS_API_KEY")
    if not key:
        print("FIREWORKS_API_KEY is required", file=sys.stderr)
        return 2
    request = json.load(sys.stdin)
    schema = openai_cmd.schema_for(args.purpose, request)
    parsed, raw = call_fireworks(
        key,
        args.model,
        openai_cmd.system_prompt(args.purpose, request),
        openai_cmd.user_prompt(args.purpose, request),
        schema,
    )
    if parsed is None:
        # deterministic refusal/parse dead-end: contribute nothing rather than kill the run
        import finch_memory_claude_command as claude_cmd
        parsed = claude_cmd.empty_response_for(schema)
        parsed["_fireworks_error_fallback"] = 1
    usage = (raw or {}).get("usage") or {}
    parsed["_fireworks_usage"] = usage
    parsed["_fireworks_model"] = args.model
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
