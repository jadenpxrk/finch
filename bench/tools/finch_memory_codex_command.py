#!/usr/bin/env python3
"""Codex CLI backend for the finch-memory extractor and reader.
Same stdin/stdout contract and prompts/schemas as the other backends;
uses codex exec --output-schema structured output. Codex exec has no
system-prompt flag, so the system prompt is prepended to the user prompt."""
import argparse, json, os, subprocess, sys, tempfile, time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import finch_memory_openai_command as openai_cmd


def coerce_to_schema(value, schema):
    """Walk the JSON schema and coerce scalars in place: booleans/numbers arriving where
    strings belong become strings, string booleans become booleans, whole floats become
    ints. Anything uncoercible is left for the record-level validator to drop."""
    if not isinstance(schema, dict):
        return value
    stype = schema.get("type")
    types = stype if isinstance(stype, list) else [stype]
    if isinstance(value, dict) and "object" in types:
        props = schema.get("properties") or {}
        for key, sub in props.items():
            if key in value:
                value[key] = coerce_to_schema(value[key], sub)
        return value
    if isinstance(value, list) and "array" in types:
        item = schema.get("items") or {}
        for i, element in enumerate(value):
            value[i] = coerce_to_schema(element, item)
        return value
    if value is None:
        return value
    if "string" in types and isinstance(value, (bool, int, float)):
        return str(value).lower() if isinstance(value, bool) else str(value)
    if "boolean" in types and isinstance(value, str) and value.lower() in ("true", "false"):
        return value.lower() == "true"
    if "integer" in types and isinstance(value, float) and value.is_integer():
        return int(value)
    if "number" in types and isinstance(value, int) and "integer" not in types:
        return float(value)
    return value


def drop_enum_invalid(parsed, schema):
    """Drop array elements containing a string value outside its schema enum
    (e.g. claim_kind: "attribute"). Returns count of dropped records."""
    def violates(value, sub):
        if not isinstance(sub, dict):
            return False
        enum = sub.get("enum")
        if enum is not None and value is not None and value not in enum:
            return True
        if isinstance(value, dict):
            props = sub.get("properties") or {}
            return any(k in value and violates(value[k], p) for k, p in props.items())
        if isinstance(value, list):
            item = sub.get("items") or {}
            return any(violates(v, item) for v in value)
        return False

    dropped = 0
    if not isinstance(parsed, dict) or not isinstance(schema, dict):
        return dropped
    props = schema.get("properties") or {}
    for key, sub in props.items():
        stype = sub.get("type")
        types = stype if isinstance(stype, list) else [stype]
        if "array" not in types or not isinstance(parsed.get(key), list):
            continue
        item = sub.get("items") or {}
        kept = [v for v in parsed[key] if not violates(v, item)]
        dropped += len(parsed[key]) - len(kept)
        parsed[key] = kept
    return dropped


FIELD_TYPES = {
    "claims": {"id":str,"text":str,"subject":str,"predicate":str,"object_value":str,
               "claim_kind":str,"polarity":str,"derived":bool,"activation":str,
               "source_event_ids":list,"valid_from_ms":int,"valid_to_ms":int,"confidence":float},
    "rules": {"id":str,"trigger_claim_id":str,"trigger_subject":str,"trigger_predicate":str,
              "target_claim_id":str,"target_subject":str,"target_predicate":str,
              "target_match":str,"activation":str,"action":str,"value_template":str,
              "value":str,"source_event_ids":list,"valid_from_ms":int,"confidence":float},
    "corrections": {"id":str,"operation":str,"target_type":str,"target_ids":list,
                    "target_selector":str,"target_subject":str,"target_predicate":str,
                    "new_value":str,"source_event_ids":list,"effective_at_ms":int,"reason":str},
    "entities": {"id":str,"entity_type":str,"canonical_name":str,"aliases":list,
                 "source_event_ids":list,"confidence":float},
    "slot_aliases": {"id":str,"alias_subject":str,"alias_predicate":str,"source_claim_id":str,
                     "target_claim_id":str,"target_slot_id":str,"source_event_ids":list,
                     "valid_from_ms":int,"valid_to_ms":int},
}


def coerce_field(value, want):
    if value is None or isinstance(value, want):
        return value, True
    if want is str and isinstance(value, (int, float, bool)):
        return (str(value).lower() if isinstance(value, bool) else str(value)), True
    if want is bool and isinstance(value, str) and value.lower() in ("true", "false"):
        return value.lower() == "true", True
    if want is int and isinstance(value, float) and value.is_integer():
        return int(value), True
    if want is float and isinstance(value, int):
        return float(value), True
    return value, False


REQUIRED_FIELDS = {
    "entities": ("entity_type", "canonical_name", "source_event_ids"),
    "slot_aliases": ("alias_subject", "alias_predicate", "source_event_ids"),
    "claims": ("text", "claim_kind", "polarity", "source_event_ids"),
    "rules": ("trigger_subject", "trigger_predicate", "target_subject",
              "target_predicate", "action", "source_event_ids"),
    "corrections": ("operation", "target_type", "source_event_ids"),
}


def drop_incomplete_records(parsed):
    """Records missing required fields are dropped (counted), never fabricated."""
    dropped = 0
    for kind, required in REQUIRED_FIELDS.items():
        if kind not in parsed:
            continue
        rows = parsed.get(kind)
        if not isinstance(rows, list):
            parsed[kind] = []
            continue
        kept = []
        types = FIELD_TYPES.get(kind, {})
        for r in rows:
            if not isinstance(r, dict) or any(r.get(f) is None for f in required):
                dropped += 1
                continue
            ok = True
            for field, want in types.items():
                if field in r:
                    r[field], valid = coerce_field(r[field], want)
                    ok = ok and valid
            if ok:
                kept.append(r)
            else:
                dropped += 1
        parsed[kind] = kept
    for key in ("supports_slot_binding", "supports_identity_extraction"):
        v = parsed.get(key)
        if isinstance(v, str):
            parsed[key] = v.lower() == "true"
    return dropped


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


def call_codex(model, effort, system, user, schema, timeout_s):
    prompt = f"<system-instructions>\n{system}\n</system-instructions>\n\n{user}"
    env = {k: v for k, v in os.environ.items() if not k.startswith(("CLAUDECODE",))}
    last_err = None
    with tempfile.TemporaryDirectory() as td:
        schema_path = os.path.join(td, "schema.json")
        out_path = os.path.join(td, "out.txt")
        with open(schema_path, "w") as f:
            json.dump(schema, f)
        cmd = [
            "codex", "exec",
            "-m", model,
            "-c", f"model_reasoning_effort={effort}",
            "--ephemeral",
            "--ignore-user-config",
            "--skip-git-repo-check",
            "-s", "read-only",
            "-C", td,
            "--output-schema", schema_path,
            "-o", out_path,
            "--color", "never",
            "-",
        ]
        for attempt in range(6):
            try:
                proc = subprocess.run(cmd, input=prompt, capture_output=True,
                                      text=True, timeout=timeout_s, env=env)
            except subprocess.TimeoutExpired:
                last_err = "timeout"
                continue
            if proc.returncode != 0:
                last_err = f"exit {proc.returncode}: stderr={proc.stderr[-400:]!r} stdout={proc.stdout[-400:]!r}"
                time.sleep(10 * (attempt + 1))
                continue
            try:
                with open(out_path) as f:
                    parsed = json.load(f)
            except (OSError, json.JSONDecodeError):
                last_err = f"non-json last message: {proc.stdout[-300:]}"
                time.sleep(10 * (attempt + 1))
                continue
            if not isinstance(parsed, dict):
                last_err = f"non-object response: {str(parsed)[:200]}"
                continue
            coerce_to_schema(parsed, schema)
            for key, sub in (schema.get("properties") or {}).items():
                kind = sub.get("type")
                kinds = kind if isinstance(kind, list) else [kind]
                if "array" in kinds and not isinstance(parsed.get(key), list):
                    parsed[key] = []
            dropped = drop_enum_invalid(parsed, schema)
            if dropped:
                parsed["_codex_dropped_enum_invalid"] = dropped
            incomplete = drop_incomplete_records(parsed)
            if incomplete:
                parsed["_codex_dropped_incomplete"] = incomplete
            return parsed, None
    print(f"codex command failed: {last_err}", file=sys.stderr)
    return None, last_err


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("purpose", choices=["extractor", "reader", "state-selector"])
    parser.add_argument("--model", default="gpt-5.6-luna")
    parser.add_argument("--effort", default="medium")
    parser.add_argument("--timeout", type=int, default=900)
    args = parser.parse_args()
    request = json.load(sys.stdin)
    schema = openai_cmd.schema_for(args.purpose, request)
    parsed, err = call_codex(
        args.model,
        args.effort,
        openai_cmd.system_prompt(args.purpose, request),
        openai_cmd.user_prompt(args.purpose, request),
        schema,
        args.timeout,
    )
    if parsed is None:
        return 1
    parsed["_codex_model"] = args.model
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
