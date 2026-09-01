#!/usr/bin/env python3
"""Cursor CLI (cursor-agent) backend for the finch-memory extractor.
Same stdin/stdout contract and prompts/schemas as the other backends."""
import argparse, json, os, re, subprocess, sys, time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import finch_memory_openai_command as openai_cmd  # noqa: E402
import finch_memory_claude_command as claude_cmd  # noqa: E402

WORKDIR = os.path.expanduser("~/.cache/finch-cursor-extractor")

REQUIRED_FIELDS = {
    "claims": ("text", "claim_kind", "polarity", "source_event_ids"),
    "rules": ("trigger_subject", "trigger_predicate", "target_subject",
              "target_predicate", "action", "source_event_ids"),
    "corrections": ("operation", "target_type", "source_event_ids"),
}


def drop_incomplete_records(parsed):
    """Records missing required fields are dropped (counted), never fabricated."""
    dropped = 0
    for kind, required in REQUIRED_FIELDS.items():
        rows = parsed.get(kind)
        if not isinstance(rows, list):
            parsed[kind] = []
            continue
        kept = [r for r in rows if isinstance(r, dict) and all(r.get(f) is not None for f in required)]
        dropped += len(rows) - len(kept)
        parsed[kind] = kept
    return dropped


def call_cursor(model, system, user, schema, timeout_s):
    os.makedirs(WORKDIR, exist_ok=True)
    prompt = system + "\n\n" + user + (
        "\n\nReturn ONLY one JSON object conforming exactly to this JSON schema "
        "(every listed required field present on every record; arrays may be empty; "
        "no markdown fences, no commentary):\n" + json.dumps(schema))
    last = None
    for attempt in range(3):
        try:
            p = subprocess.run(
                ["cursor-agent", "-p", "--trust", "--mode", "ask",
                 "--output-format", "text", "--model", model],
                input=prompt,
                capture_output=True, text=True, timeout=timeout_s, cwd=WORKDIR)
        except subprocess.TimeoutExpired:
            last = "timeout"; continue
        out = re.sub(r"^```(json)?|```$", "", p.stdout.strip(), flags=re.M).strip()
        m = re.search(r"\{.*\}", out, re.S)
        if p.returncode != 0 or not m:
            last = f"rc {p.returncode}: {out[:150]} {p.stderr[-150:]}"
            time.sleep(10 * (attempt + 1)); continue
        try:
            parsed = json.loads(m.group(0))
            dropped = drop_incomplete_records(parsed)
            if dropped:
                parsed["_cursor_dropped_incomplete"] = dropped
            return parsed
        except json.JSONDecodeError as exc:
            last = f"bad json: {exc}"
    print(f"cursor command failed: {last}", file=sys.stderr)
    return None

def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("purpose", choices=["extractor"])
    parser.add_argument("--model", default="cursor-grok-4.6-high")
    parser.add_argument("--timeout", type=int, default=900)
    args = parser.parse_args()
    request = json.load(sys.stdin)
    schema = openai_cmd.schema_for(args.purpose, request)
    parsed = call_cursor(args.model,
                         openai_cmd.system_prompt(args.purpose, request),
                         openai_cmd.user_prompt(args.purpose, request),
                         schema,
                         args.timeout)
    if parsed is None:
        parsed = claude_cmd.empty_response_for(schema)
        parsed["_cursor_error_fallback"] = 1
    parsed["_cursor_model"] = args.model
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
