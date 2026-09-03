#!/usr/bin/env python3
"""Cursor CLI (cursor-agent) backend for the finch-memory extractor and reader.
Same stdin/stdout contract and prompts/schemas as the other backends."""
import argparse, json, os, re, subprocess, sys, time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import finch_memory_openai_command as openai_cmd  # noqa: E402
import finch_memory_claude_command as claude_cmd  # noqa: E402

WORKDIR = os.path.expanduser("~/.cache/finch-cursor-extractor")

# field -> expected python type for every record kind; unknown fields pass through.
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
    # top-level booleans sometimes arrive as strings
    for key in ("supports_slot_binding", "supports_identity_extraction"):
        v = parsed.get(key)
        if isinstance(v, str):
            parsed[key] = v.lower() == "true"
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
            coerce_to_schema(parsed, schema)
            for _k, _sub in ((schema.get("properties") or {}).items()):
                _t = _sub.get("type"); _ts = _t if isinstance(_t, list) else [_t]
                if "array" in _ts and not isinstance(parsed.get(_k), list):
                    parsed[_k] = []
            enum_dropped = drop_enum_invalid(parsed, schema)
            if enum_dropped:
                parsed["_cursor_dropped_enum_invalid"] = enum_dropped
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
    parser.add_argument("purpose", choices=["extractor", "reader"])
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
