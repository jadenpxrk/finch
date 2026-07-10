#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import ssl
import sys
import time
import urllib.error
import urllib.request


DEFAULT_OPENAI_MODEL = "gpt-4.1-mini"
DEFAULT_MEME_ANSWER_MODEL = "gpt-4.1-mini"


def main() -> int:
    load_dotenv()
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "purpose", choices=["reader", "judge", "rerank", "extractor", "state-selector"]
    )
    parser.add_argument("--model", default=None)
    args = parser.parse_args()
    request = json.load(sys.stdin)
    model = selected_model(args.purpose, args.model, request)
    if model.startswith("gpt-5.4-nano"):
        if os.getenv("FINCH_MEMORY_ALLOW_NANO") != "1":
            print("gpt-5.4-nano requires FINCH_MEMORY_ALLOW_NANO=1", file=sys.stderr)
            return 2
    elif not (
        model.startswith("gpt-5.4-mini")
        or model.startswith("gpt-4.1-mini")
    ):
        print("model must be gpt-5.4-mini or gpt-4.1-mini", file=sys.stderr)
        return 2

    key = os.getenv("OPENAI_API_KEY")
    if not key:
        print("OPENAI_API_KEY is required", file=sys.stderr)
        return 2

    schema = schema_for(args.purpose, request)
    parsed, raw = structured_response(
        key,
        model,
        args.purpose,
        schema,
        system_prompt(args.purpose, request),
        user_prompt(args.purpose, request),
    )
    if parsed is None:
        return 1
    raws = [raw]
    if args.purpose == "extractor" and parsed.get("rules"):
        ensure_local_binding_ids(parsed)
        binding, binding_raw = structured_response(
            key,
            model,
            args.purpose,
            rule_binding_schema(),
            (
                "Bind each explicit dependency rule to canonical claim or slot references. "
                "Use only the visible events, candidate extraction, and prior canonical slots. "
                "Resolve meaning across languages and naming variants, but never infer a dependency or invent an ID. "
                "The candidate rule already defines direction: its trigger is the upstream state whose change causes an effect, and its target is the downstream dependent state. Never reverse those roles because of sentence order. "
                "Bind trigger to the state matching the candidate trigger fields and target to the state matching the candidate target fields. "
                "A claim that merely describes the dependency relationship is not itself an endpoint state. "
                "For each missing trigger or target, select exactly one same-response claim_index or one exact prior slot_id. "
                "Use null references when no supplied claim or slot has the same meaning. "
                "Return one binding for every candidate rule and only JSON matching the schema."
            ),
            "\n\n".join(
                [
                    "Visible events:\n"
                    + json.dumps(request.get("events", []), ensure_ascii=False),
                    "Prior canonical slots:\n"
                    + json.dumps(request.get("known_slots", []), ensure_ascii=False),
                    "Candidate extraction:\n"
                    + json.dumps(indexed_binding_candidates(parsed), ensure_ascii=False),
                ]
            ),
            schema_name="finch_memory_rule_binding",
        )
        if binding is None:
            return 1
        apply_rule_bindings(parsed, binding, request.get("known_slots", []))
        raws.append(binding_raw)

    usage = aggregate_usage(raws)
    if usage:
        parsed["_openai_usage"] = usage
    models = [raw.get("model") for raw in raws if raw.get("model")]
    if models:
        parsed["_openai_model"] = models[-1]
    if args.purpose == "extractor":
        parsed["_extractor_passes"] = len(raws)
    print(json.dumps(parsed, ensure_ascii=False))
    return 0


def structured_response(
    key: str,
    model: str,
    purpose: str,
    schema: dict,
    system: str,
    user: str,
    schema_name: str | None = None,
):
    payload = {
        "model": model,
        "input": [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
        "text": {
            "format": {
                "type": "json_schema",
                "name": schema_name or f"finch_memory_{purpose}",
                "strict": True,
                "schema": schema,
            }
        },
    }
    body = json.dumps(payload).encode("utf-8")
    http_request = urllib.request.Request(
        "https://api.openai.com/v1/responses",
        data=body,
        headers={
            "Authorization": f"Bearer {key}",
            "Content-Type": "application/json",
        },
        method="POST",
    )
    raw = post_with_retries(http_request)
    if raw is None:
        return None, None

    text = extract_text(raw)
    if text is None:
        print("OpenAI response did not contain output text", file=sys.stderr)
        return None, raw
    return json.loads(text), raw


def aggregate_usage(raws: list[dict]) -> dict:
    usage: dict[str, int] = {}
    for raw in raws:
        for key, value in (raw.get("usage") or {}).items():
            if isinstance(value, int):
                usage[key] = usage.get(key, 0) + value
    return usage


def ensure_local_binding_ids(extraction: dict) -> None:
    for index, claim in enumerate(extraction.get("claims", [])):
        if not claim.get("id"):
            claim["id"] = f"local_claim_{index}"
    for index, rule in enumerate(extraction.get("rules", [])):
        if not rule.get("id"):
            rule["id"] = f"local_rule_{index}"


def indexed_binding_candidates(extraction: dict) -> dict:
    claims = []
    for index, claim in enumerate(extraction.get("claims", [])):
        claims.append(
            {
                "claim_index": index,
                "claim_id": claim.get("id"),
                "text": claim.get("text"),
                "activation": claim.get("activation"),
                "subject": claim.get("subject"),
                "predicate": claim.get("predicate"),
                "slot_id": claim.get("slot_id"),
                "object_value": claim.get("object_value"),
                "claim_kind": claim.get("claim_kind"),
                "source_event_ids": claim.get("source_event_ids", []),
            }
        )
    rules = []
    for index, rule in enumerate(extraction.get("rules", [])):
        candidate = dict(rule)
        candidate["rule_index"] = index
        rules.append(candidate)
    return {"claims": claims, "rules": rules}


def apply_rule_bindings(extraction: dict, response: dict, known_slots: list[dict]) -> None:
    bindings = {}
    duplicate_indexes = set()
    for binding in response.get("bindings", []):
        index = binding.get("rule_index")
        if not isinstance(index, int) or index < 0:
            continue
        if index in bindings:
            duplicate_indexes.add(index)
        else:
            bindings[index] = binding

    claims = extraction.get("claims", [])
    claim_id_counts: dict[str, int] = {}
    for claim in claims:
        claim_id = claim.get("id")
        if isinstance(claim_id, str) and claim_id:
            claim_id_counts[claim_id] = claim_id_counts.get(claim_id, 0) + 1
    known_slot_ids = {
        slot.get("slot_id")
        for slot in known_slots
        if isinstance(slot.get("slot_id"), str) and slot.get("slot_id")
    }
    for index, rule in enumerate(extraction.get("rules", [])):
        if index in duplicate_indexes:
            continue
        binding = bindings.get(index)
        if binding is None:
            continue
        for side in ("trigger", "target"):
            claim_id = rule.get(f"{side}_claim_id")
            slot_id = rule.get(f"{side}_slot_id")
            existing_claim_is_valid = (
                isinstance(claim_id, str) and claim_id_counts.get(claim_id) == 1
            )
            existing_slot_is_valid = (
                isinstance(slot_id, str) and slot_id in known_slot_ids
            )
            if existing_claim_is_valid or existing_slot_is_valid:
                continue
            rule[f"{side}_claim_id"] = None
            rule[f"{side}_slot_id"] = None
            apply_binding_side(rule, side, binding, claims)


def apply_binding_side(rule: dict, side: str, binding: dict, claims: list[dict]) -> None:
    claim_index = binding.get(f"{side}_claim_index")
    slot_id = binding.get(f"{side}_slot_id")
    has_claim = isinstance(claim_index, int) and 0 <= claim_index < len(claims)
    has_slot = isinstance(slot_id, str) and bool(slot_id.strip())
    if has_claim == has_slot:
        return
    if has_claim:
        claim = claims[claim_index]
        rule[f"{side}_claim_id"] = claim.get("id")
        if claim.get("slot_id"):
            rule[f"{side}_slot_id"] = claim["slot_id"]
    else:
        rule[f"{side}_slot_id"] = slot_id


def selected_model(purpose: str, explicit_model: str | None, request: dict) -> str:
    if explicit_model:
        return explicit_model
    if purpose == "reader" and request.get("benchmark") == "meme":
        return os.getenv("FINCH_MEMORY_MEME_ANSWER_MODEL", DEFAULT_MEME_ANSWER_MODEL)
    return os.getenv("FINCH_MEMORY_OPENAI_MODEL", DEFAULT_OPENAI_MODEL)


def post_with_retries(http_request):
    for attempt in range(3):
        try:
            with urllib.request.urlopen(
                http_request, timeout=300, context=ssl_context()
            ) as response:
                return json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as err:
            message = err.read().decode("utf-8", errors="replace")
            if err.code == 429 and attempt < 2:
                retry_after = err.headers.get("Retry-After")
                try:
                    delay = float(retry_after) if retry_after else 2 * (attempt + 1)
                except ValueError:
                    delay = 2 * (attempt + 1)
                time.sleep(max(delay, 1))
                continue
            if err.code < 500 or attempt == 2:
                print(message, file=sys.stderr)
                return None
        except (ConnectionError, TimeoutError, urllib.error.URLError) as err:
            if attempt == 2:
                print(str(err), file=sys.stderr)
                return None
        time.sleep(2 * (attempt + 1))
    return None


def ssl_context():
    try:
        import certifi

        return ssl.create_default_context(cafile=certifi.where())
    except Exception:
        return ssl.create_default_context()


def load_dotenv(path: str = ".env") -> None:
    if not os.path.exists(path):
        return
    with open(path, encoding="utf-8") as file:
        for raw_line in file:
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, value = line.split("=", 1)
            key = key.strip()
            value = value.strip().strip("\"'")
            if key and key not in os.environ:
                os.environ[key] = value


def system_prompt(purpose: str, request: dict | None = None) -> str:
    request = request or {}
    if purpose == "reader":
        return (
            "Answer using only the provided memory context. "
            "First write concise evidence notes tied to allowed memory IDs. "
            "Then answer using those notes and the context. "
            "If the context is insufficient, say so. "
            "Return support state and source IDs consistent with the supplied memory projection. "
            "Return only JSON matching the schema."
        )
    if purpose == "rerank":
        return (
            "Rerank memory candidates for answering the question. "
            "Use only the provided candidate text. "
            "Prefer candidates that directly support the answer over merely related candidates. "
            "Return only JSON matching the schema."
        )
    if purpose == "state-selector":
        return (
            "Select the current memory slots needed to answer the question. "
            "Use only the supplied question, time, and state catalog. "
            "Match meaning across languages and naming variants. "
            "Use state descriptions and dependency links to resolve terse or drifted slot names. "
            "Select the directly requested target slot and any linked trigger slots needed to resolve it. "
            "Copy only exact opaque slot_id values from the catalog. "
            "Return only JSON matching the schema."
        )
    if purpose == "extractor":
        return (
            "Extract durable memory facts from visible events only. "
            "Extract provenance-backed entities and aliases only when the visible events support that identity. "
            "Create typed, source-anchored claims with stable subject and predicate slots. "
            "Represent state as subject=the stable entity being described, predicate=its attribute or relation, and object_value=the asserted value. "
            "Do not invert an attribute assertion into value-as-subject with a Boolean object. "
            "Use the supplied prior entity and slot registry to preserve identity and slot continuity across sessions. "
            "Reuse an existing canonical entity name and predicate when the new event updates that same concept; do not force a match when identity or slot meaning is ambiguous. "
            "When an existing slot is an unambiguous semantic match, copy its opaque slot_id into the corresponding claim, rule, or correction reference. "
            "Give every claim used by a same-response dependency rule a local id, and bind the rule with trigger_claim_id and target_claim_id. "
            "Claims represent values asserted true at their valid time. Never treat a conditional, hypothetical, or future consequent as current. "
            "Mark such a claim conditional and represent the conditional effect as a dependency rule. "
            "Use relationship claims for set/list memberships, one object per claim. "
            "Emit dependency rules only when explicitly stated in the text. "
            "Do not infer hidden dependencies or world knowledge. "
            "Use dependency rules (not only constraint claims) when text states dependency or reassessment conditions. "
            "When a conditional explicitly supplies the consequent value, emit derive_value with that literal in value; do not emit the consequent as an active claim before the trigger changes. "
            "When the consequent refers to the trigger's new value rather than a fixed literal, use value_template {value} and leave value empty. "
            "The current dependent value is not a replacement mapping; if no post-trigger value is explicitly stated, use mark_unsupported. "
            "Set derived=false and source_rule_ids=[] on every extracted claim; Finch core exclusively materializes derived and unsupported state. "
            "Use valid_from_ms from the source event time when possible. "
            "For explicit deletions, retractions, or stale/unsupported changes, create corrections. "
            "Do not infer benchmark answers, tasks, labels, or evaluation criteria. "
            "Return only JSON matching the schema."
        )
    return (
        "Judge whether the model answer satisfies the evaluation request. "
        "Use only the provided reference/evaluation text. "
        "Return only JSON matching the schema."
    )


def user_prompt(purpose: str, request: dict) -> str:
    if purpose == "reader":
        return "\n\n".join(
            [
                f"Question:\n{request.get('question', '')}",
                f"Memory context:\n{request.get('context', '')}",
                "Allowed citation memory IDs:\n"
                + json.dumps(request.get("memory_ids", []), ensure_ascii=False),
                "Return evidence_notes with memory_id values from the allowed list. "
                "Citations must be memory IDs used for the final answer. "
                "The support object must use only source IDs from the supplied support contract.\n"
                + json.dumps(request.get("support", {}), ensure_ascii=False),
            ]
        )
    if purpose == "rerank":
        candidates = request.get("candidates", [])
        rendered = []
        for candidate in candidates:
            rendered.append(
                "\n".join(
                    [
                        f"id: {candidate.get('id', '')}",
                        f"source_id: {candidate.get('source_id', '')}",
                        f"span_index: {candidate.get('span_index', '')}",
                        f"text: {candidate.get('text', '')}",
                    ]
                )
            )
        return "\n\n".join(
            [
                f"Question:\n{request.get('question', '')}",
                "Candidates:\n" + "\n\n---\n\n".join(rendered),
                "Return ordered_ids containing candidate IDs from most useful to least useful.",
            ]
        )
    if purpose == "state-selector":
        return "\n\n".join(
            [
                f"Question:\n{request.get('question', '')}",
                f"Question time (ms):\n{request.get('question_time_ms', '')}",
                "Current state catalog:\n"
                + json.dumps(request.get("slots", []), ensure_ascii=False),
                "Return at most eight selected_slot_ids. Use an empty array when no slot is relevant.",
            ]
        )
    if purpose == "extractor":
        events = request.get("events", [])
        known_entities = request.get("known_entities", [])
        known_slots = request.get("known_slots", [])
        rendered = []
        for event in events:
            rendered.append(
                "\n".join(
                    [
                        f"event_id: {event.get('event_id', '')}",
                        f"session_id: {event.get('session_id', '')}",
                        f"actor: {event.get('actor', '')}",
                        f"event_time_ms: {event.get('event_time_ms', '')}",
                        f"text: {event.get('text', '')}",
                    ]
                )
            )
        return "\n\n".join(
            [
                "Prior canonical entity registry:\n"
                + json.dumps(known_entities, ensure_ascii=False),
                "Prior canonical slot registry:\n"
                + json.dumps(known_slots, ensure_ascii=False),
                "Events:\n" + "\n\n---\n\n".join(rendered),
                (
                    "Extract atomic facts, preferences, relationships, constraints, events, "
                    "and task states that may be useful later. "
                    "Set claim activation to active only for values asserted true now or at the event's valid time. "
                    "Set activation to conditional for hypothetical or future consequents, and do not use those claims as current state. "
                    "Encode every state assertion as a stable entity subject, an attribute/relation predicate, and its asserted object_value. "
                    "A named value is not the subject merely because it fills a role; do not encode ordinary attribute values as Boolean claims. "
                    "For changing values, use the same subject and predicate slot and the new object_value. "
                    "For list or membership facts, emit one relationship claim per member with the same "
                    "subject and predicate and a distinct object_value. "
                    "Extract entity identity before claims. Include aliases only when the events explicitly establish "
                    "that they denote the same entity; keep ambiguous mentions separate. "
                    "When a prior registry entry unambiguously identifies the same entity or slot, use its canonical_name "
                    "as subject and its existing predicate exactly, and copy the matching slot_id. Treat registry IDs as opaque references, not subject text. "
                    "When a visible event updates a known slot, preserve that slot's subject and predicate and place only the new value in object_value. "
                    "Emit one claim for one asserted fact; do not duplicate a fact under translated or alternate slot names. "
                    "For an explicit dependency, identify the structured trigger slot and target slot from its meaning "
                    "in the source language. Use derive_value when the text explicitly supplies a value mapping or literal consequent, "
                    "placing a fixed stated consequent in value. If the dependent should take the trigger's new value, use value_template {value} "
                    "and leave value empty; a role phrase that refers to the new trigger value is not itself the literal result. "
                    "Never copy the current target value into value merely because the target depends on the trigger. "
                    "When trigger or target claims are emitted in this response, give those claims ids and set trigger_claim_id or "
                    "target_claim_id so the rule reuses their exact slots. Leave a claim reference null only when that slot has no same-response claim. "
                    "A rule bound to a specific target claim must use exact_slot; any_active_slot_for_subject is only for a rule that explicitly invalidates every active slot of the target entity. "
                    "Use mark_unsupported when the text explicitly makes target validity depend on the trigger but "
                    "does not supply a replacement. Use any_active_slot_for_subject only when the dependency applies "
                    "to the whole target entity rather than one exact slot. Omit implicit, contextual, speculative, "
                    "or world-knowledge dependencies. Every entity, rule, and correction must include source_event_ids. "
                    "A correction to prior memory must identify target_subject and target_predicate; target_ids are "
                    "only for claims emitted in this same response. Use target_selector only when the visible text "
                    "cannot identify a structured slot. A replace correction must include new_value."
                ),
            ]
        )

    if request.get("benchmark") == "memora":
        return "\n\n".join(
            [
                f"Question:\n{request.get('question', '')}",
                f"Model answer:\n{request.get('model_answer', '')}",
                f"Evaluation question:\n{request.get('evaluation_question', '')}",
                f"Expected yes/no answer:\n{request.get('expected_answer', '')}",
                f"Evaluation type:\n{request.get('evaluation_type', '')}",
            ]
        )
    if request.get("benchmark") == "meme":
        raise SystemExit(
            "MEME local judging is disabled; export Finch answers and use the official MEME evaluator"
        )
    return longmemeval_judge_prompt(request)


def reader_schema() -> dict:
    return {
        "type": "object",
        "additionalProperties": False,
        "properties": {
            "evidence_notes": {
                "type": "array",
                "items": {
                    "type": "object",
                    "additionalProperties": False,
                    "properties": {
                        "memory_id": {"type": "string"},
                        "note": {"type": "string"},
                    },
                    "required": ["memory_id", "note"],
                },
            },
            "answer": {"type": "string"},
            "citations": {"type": "array", "items": {"type": "string"}},
            "confidence": {"type": "string", "enum": ["low", "medium", "high"]},
            "support": {
                "type": "object",
                "additionalProperties": False,
                "properties": {
                    "state": {
                        "type": "string",
                        "enum": ["supported", "unsupported", "deleted", "no_evidence"],
                    },
                    "source_claim_ids": {"type": "array", "items": {"type": "string"}},
                    "source_span_ids": {"type": "array", "items": {"type": "string"}},
                },
                "required": ["state", "source_claim_ids", "source_span_ids"],
            },
        },
        "required": ["evidence_notes", "answer", "citations", "confidence", "support"],
    }


def schema_for(purpose: str, request: dict | None = None) -> dict:
    if purpose == "reader":
        return reader_schema()
    if purpose == "rerank":
        return rerank_schema()
    if purpose == "state-selector":
        return state_selector_schema()
    if purpose == "extractor":
        return extractor_schema()
    return judge_schema()


def rerank_schema() -> dict:
    return {
        "type": "object",
        "additionalProperties": False,
        "properties": {
            "ordered_ids": {"type": "array", "items": {"type": "string"}},
        },
        "required": ["ordered_ids"],
    }


def state_selector_schema() -> dict:
    return {
        "type": "object",
        "additionalProperties": False,
        "properties": {
            "selected_slot_ids": {
                "type": "array",
                "maxItems": 8,
                "items": {"type": "string"},
            }
        },
        "required": ["selected_slot_ids"],
    }


def extractor_schema() -> dict:
    entity = {
        "type": "object",
        "additionalProperties": False,
        "properties": {
            "id": {"type": ["string", "null"]},
            "entity_type": {"type": "string"},
            "canonical_name": {"type": "string"},
            "aliases": {"type": "array", "items": {"type": "string"}},
            "source_event_ids": {
                "type": "array",
                "minItems": 1,
                "items": {"type": "string"},
            },
            "confidence": {"type": ["number", "null"]},
        },
        "required": [
            "id",
            "entity_type",
            "canonical_name",
            "aliases",
            "source_event_ids",
            "confidence",
        ],
    }
    claim = {
        "type": "object",
        "additionalProperties": False,
        "properties": {
            "id": {"type": ["string", "null"]},
            "text": {"type": "string"},
            "activation": {"type": "string", "enum": ["active", "conditional"]},
            "subject": {
                "type": ["string", "null"],
                "description": "Stable entity whose state is being described; never the attribute value merely filling a role.",
            },
            "predicate": {
                "type": ["string", "null"],
                "description": "Stable attribute or relation slot on the subject.",
            },
            "slot_id": {"type": ["string", "null"]},
            "object_value": {
                "type": ["string", "null"],
                "description": "Value asserted for the subject and predicate; use a Boolean only for an explicitly Boolean state.",
            },
            "claim_kind": {
                "type": "string",
                "enum": [
                    "preference",
                    "fact",
                    "event",
                    "relationship",
                    "constraint",
                    "task_state",
                    "other",
                ],
            },
            "polarity": {
                "type": "string",
                "enum": ["affirmative", "negative", "uncertain"],
            },
            "derived": {"type": "boolean"},
            "source_event_ids": {
                "type": "array",
                "minItems": 1,
                "items": {"type": "string"},
            },
            "source_rule_ids": {
                "type": "array",
                "items": {"type": "string"},
            },
            "valid_from_ms": {"type": ["integer", "null"]},
            "valid_to_ms": {"type": ["integer", "null"]},
            "confidence": {"type": ["number", "null"]},
        },
        "required": [
            "id",
            "text",
            "activation",
            "subject",
            "predicate",
            "slot_id",
            "object_value",
            "claim_kind",
            "polarity",
            "derived",
            "source_event_ids",
            "source_rule_ids",
            "valid_from_ms",
            "valid_to_ms",
            "confidence",
        ],
    }
    rule = {
        "type": "object",
        "additionalProperties": False,
        "properties": {
            "id": {"type": ["string", "null"]},
            "trigger_claim_id": {"type": ["string", "null"]},
            "trigger_subject": {"type": "string"},
            "trigger_predicate": {"type": "string"},
            "trigger_slot_id": {"type": ["string", "null"]},
            "target_subject": {"type": "string"},
            "target_predicate": {"type": "string"},
            "target_slot_id": {"type": ["string", "null"]},
            "target_claim_id": {"type": ["string", "null"]},
            "target_match": {
                "type": "string",
                "enum": ["exact_slot", "any_active_slot_for_subject"],
            },
            "action": {"type": "string", "enum": ["derive_value", "mark_unsupported"]},
            "value_template": {"type": ["string", "null"]},
            "value": {"type": ["string", "null"]},
            "source_event_ids": {
                "type": "array",
                "minItems": 1,
                "items": {"type": "string"},
            },
            "valid_from_ms": {"type": ["integer", "null"]},
            "confidence": {"type": ["number", "null"]},
        },
        "required": [
            "id",
            "trigger_claim_id",
            "trigger_subject",
            "trigger_predicate",
            "trigger_slot_id",
            "target_subject",
            "target_predicate",
            "target_slot_id",
            "target_claim_id",
            "target_match",
            "action",
            "value_template",
            "value",
            "source_event_ids",
            "valid_from_ms",
            "confidence",
        ],
    }
    correction = {
        "type": "object",
        "additionalProperties": False,
        "properties": {
            "id": {"type": ["string", "null"]},
            "operation": {
                "type": "string",
                "enum": ["retract", "replace", "tombstone", "restore", "forget", "mark_stale"],
            },
            "target_type": {"type": "string", "enum": ["claim", "span"]},
            "target_ids": {"type": "array", "items": {"type": "string"}},
            "target_selector": {"type": ["string", "null"]},
            "target_subject": {"type": ["string", "null"]},
            "target_predicate": {"type": ["string", "null"]},
            "target_slot_id": {"type": ["string", "null"]},
            "new_value": {"type": ["string", "null"]},
            "source_event_ids": {
                "type": "array",
                "minItems": 1,
                "items": {"type": "string"},
            },
            "effective_at_ms": {"type": ["integer", "null"]},
            "reason": {"type": ["string", "null"]},
        },
        "required": [
            "id",
            "operation",
            "target_type",
            "target_ids",
            "target_selector",
            "target_subject",
            "target_predicate",
            "target_slot_id",
            "new_value",
            "source_event_ids",
            "effective_at_ms",
            "reason",
        ],
    }
    return {
        "type": "object",
        "additionalProperties": False,
        "properties": {
            "entities": {"type": "array", "items": entity},
            "claims": {"type": "array", "items": claim},
            "rules": {"type": "array", "items": rule},
            "corrections": {"type": "array", "items": correction},
        },
        "required": ["entities", "claims", "rules", "corrections"],
    }


def rule_binding_schema() -> dict:
    return {
        "type": "object",
        "additionalProperties": False,
        "properties": {
            "bindings": {
                "type": "array",
                "items": {
                    "type": "object",
                    "additionalProperties": False,
                    "properties": {
                        "rule_index": {"type": "integer", "minimum": 0},
                        "trigger_claim_index": {"type": ["integer", "null"]},
                        "trigger_slot_id": {"type": ["string", "null"]},
                        "target_claim_index": {"type": ["integer", "null"]},
                        "target_slot_id": {"type": ["string", "null"]},
                    },
                    "required": [
                        "rule_index",
                        "trigger_claim_index",
                        "trigger_slot_id",
                        "target_claim_index",
                        "target_slot_id",
                    ],
                },
            }
        },
        "required": ["bindings"],
    }


def longmemeval_judge_prompt(request: dict) -> str:
    question = request.get("question", "")
    answer = request.get("reference_answer", "")
    response = request.get("model_answer", "")
    case_id = request.get("case_id", "")
    task = request.get("question_type", "")
    if "_abs" in case_id:
        return (
            "I will give you an unanswerable question, an explanation, and a response from a model. "
            "Please answer yes if the model correctly identifies the question as unanswerable. "
            "The model could say that the information is incomplete, or some other information is given but the asked information is not.\n\n"
            f"Question: {question}\n\nExplanation: {answer}\n\nModel Response: {response}\n\n"
            "Does the model correctly identify the question as unanswerable? Answer yes or no only."
        )
    if task == "temporal-reasoning":
        return (
            "I will give you a question, a correct answer, and a response from a model. "
            "Please answer yes if the response contains the correct answer. Otherwise, answer no. "
            "If the response is equivalent to the correct answer or contains all the intermediate steps to get the correct answer, you should also answer yes. "
            "If the response only contains a subset of the information required by the answer, answer no. "
            "In addition, do not penalize off-by-one errors for the number of days. "
            "If the question asks for the number of days/weeks/months, etc., and the model makes off-by-one errors, the model's response is still correct.\n\n"
            f"Question: {question}\n\nCorrect Answer: {answer}\n\nModel Response: {response}\n\n"
            "Is the model response correct? Answer yes or no only."
        )
    if task == "knowledge-update":
        return (
            "I will give you a question, a correct answer, and a response from a model. "
            "Please answer yes if the response contains the correct answer. Otherwise, answer no. "
            "If the response contains some previous information along with an updated answer, the response should be considered as correct as long as the updated answer is the required answer.\n\n"
            f"Question: {question}\n\nCorrect Answer: {answer}\n\nModel Response: {response}\n\n"
            "Is the model response correct? Answer yes or no only."
        )
    if task == "single-session-preference":
        return (
            "I will give you a question, a rubric for desired personalized response, and a response from a model. "
            "Please answer yes if the response satisfies the desired response. Otherwise, answer no. "
            "The model does not need to reflect all the points in the rubric. "
            "The response is correct as long as it recalls and utilizes the user's personal information correctly.\n\n"
            f"Question: {question}\n\nRubric: {answer}\n\nModel Response: {response}\n\n"
            "Is the model response correct? Answer yes or no only."
        )
    return (
        "I will give you a question, a correct answer, and a response from a model. "
        "Please answer yes if the response contains the correct answer. Otherwise, answer no. "
        "If the response is equivalent to the correct answer or contains all the intermediate steps to get the correct answer, you should also answer yes. "
        "If the response only contains a subset of the information required by the answer, answer no.\n\n"
        f"Question: {question}\n\nCorrect Answer: {answer}\n\nModel Response: {response}\n\n"
        "Is the model response correct? Answer yes or no only."
    )


def judge_schema() -> dict:
    return {
        "type": "object",
        "additionalProperties": False,
        "properties": {"answer": {"type": "string", "enum": ["yes", "no"]}},
        "required": ["answer"],
    }


def extract_text(value):
    if isinstance(value, dict):
        output_text = value.get("output_text")
        if isinstance(output_text, str):
            return output_text
        for item in value.get("output", []):
            text = extract_text(item)
            if text is not None:
                return text
        for item in value.get("content", []):
            text = extract_text(item)
            if text is not None:
                return text
        text = value.get("text")
        if isinstance(text, str):
            return text
    return None


if __name__ == "__main__":
    raise SystemExit(main())
