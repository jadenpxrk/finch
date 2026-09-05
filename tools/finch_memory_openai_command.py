#!/usr/bin/env python3
"""Generic OpenAI-backed command for Finch memory-side and scoring-side LLM calls.

Reads one JSON request on stdin and prints one JSON response on stdout.

Environment:
  OPENAI_API_KEY                        required.
  FINCH_MEMORY_OPENAI_MODEL             model used when --model is absent.
  FINCH_MEMORY_OPENAI_REASONING_EFFORT  reasoning effort for gpt-5 models; default "medium".
"""

from __future__ import annotations

import argparse
import json
import os
import ssl
import sys
import time
import urllib.error
import urllib.request
from typing import NamedTuple


DEFAULT_OPENAI_MODEL = "gpt-4.1-mini"


def main() -> int:
    load_dotenv()
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "purpose",
        choices=["reader", "judge", "rerank", "extractor", "state-selector", "triage"],
    )
    parser.add_argument("--model", default=None)
    args = parser.parse_args()
    request = json.load(sys.stdin)
    model = selected_model(args.model)
    # Finch's internal extractor/selector model is pinned: a larger selector model scored worse
    # (MemoryStress 105/300 vs 116/300 with gpt-4.1-mini, 2026-08-22) and breaks cache identity.
    # Memory-side models stay pinned; the judge is scoring-side and uses gpt-4o.
    allowed = (
        ("gpt-4o",)
        if args.purpose == "judge"
        else ("gpt-4.1-mini", "gpt-4o", "gpt-5.6-luna")
        if args.purpose == "reader"
        else ("gpt-4.1-mini", "gpt-5.6-luna")
    )
    if not model.startswith(allowed):
        print(f"model must be one of {allowed} for {args.purpose}", file=sys.stderr)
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
        effort="low" if args.purpose == "triage" else None,
    )
    if parsed is None:
        return 1
    if args.purpose == "extractor":
        apply_ontology_post_validation(request, parsed)
    usage = aggregate_usage([raw])
    if usage:
        parsed["_openai_usage"] = usage
    models = [raw.get("model")] if raw.get("model") else []
    if models:
        parsed["_openai_model"] = models[-1]
    if args.purpose == "reader":
        parsed["_finch_reader_protocol"] = "grounded-emission-v1"
    if args.purpose == "extractor":
        if request.get("phase") == "bind_slots":
            parsed["_slot_binder_passes"] = 1
        elif request.get("phase") == "extract_identity_records":
            parsed["_identity_extractor_passes"] = 1
        elif request.get("phase") == "repair_lifecycle_state":
            parsed["_lifecycle_repair_passes"] = 1
        elif request.get("phase") == "verify_lifecycle_repair":
            parsed["_lifecycle_repair_verifier_passes"] = 1
        elif request.get("phase") == "recover_lifecycle_repair_grounding":
            parsed["_lifecycle_repair_grounded_recovery_passes"] = 1
        elif request.get("phase") == "confirm_lifecycle_repair_slot":
            parsed["_lifecycle_repair_slot_confirmation_passes"] = 1
        elif request.get("phase") == "resolve_correction_targets":
            parsed["_correction_target_resolver_passes"] = 1
        elif request.get("phase") == "repair_dependency_rules":
            parsed["_dependency_rule_repair_passes"] = 1
        elif request.get("phase") == "verify_dependency_rule_repair":
            parsed["_dependency_rule_repair_verifier_passes"] = 1
        else:
            parsed["_extractor_passes"] = 1
            # Catalog-aware extraction reuses known surfaces itself; the slot binder pass is off.
            if request.get("known_slots") is not None:
                parsed["supports_slot_binding"] = False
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
    effort: str | None = None,
):
    payload = {
        "model": model,
        **reasoning_options(model, effort),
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


def reasoning_options(model: str, effort: str | None = None) -> dict:
    if not model.startswith("gpt-5"):
        return {}
    effort = effort or os.getenv("FINCH_MEMORY_OPENAI_REASONING_EFFORT", "medium")
    # Reasoning tokens count against the output cap; too low silently truncates schema arrays.
    return {"reasoning": {"effort": effort}, "max_output_tokens": 32000}


def selected_model(explicit_model: str | None) -> str:
    """Explicit --model, else the generic Finch model. No purpose or request branch."""
    if explicit_model:
        return explicit_model
    return os.getenv("FINCH_MEMORY_OPENAI_MODEL", DEFAULT_OPENAI_MODEL)


def post_with_retries(http_request):
    for attempt in range(3):
        try:
            with urllib.request.urlopen(
                http_request, timeout=900, context=ssl_context()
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
            "Follow the supplied structured support contract. "
            "When it supports an answer, emit one or more claims whose text exactly forms the final answer, and ground every claim in a verbatim quote from an allowed raw span. "
            "When it does not support an answer, emit disposition refuse, no claims, an empty answer, and no citations. "
            "Do not infer support from stale raw evidence that conflicts with unsupported or deleted state. "
            "When the question involves dates, durations, or ordering, compute the arithmetic step by step from the timestamps in the context before answering; timestamps and valid_from/valid_to dates are grounding evidence for derived date answers. "
            "When the question asks for a suggestion, recommendation, or preference-based choice, an answer inferred from preferences stated in the context is supported: ground it in the quoted preference and answer rather than refusing. "
            "This protocol is language independent; reason from the supplied structure and source text rather than matching words or phrases. "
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
            "Select the canonical memory slots needed to answer the question and the read view required for each slot. "
            "Use only the supplied question, time, and state catalog. "
            "Match meaning across languages and naming variants. "
            "Use state descriptions and dependency links to resolve terse or drifted slot names. "
            "Mark directly requested output slots as answer targets. "
            "Mark other selected slots as supporting when they provide dependency or state context; Finch also expands dependency closure. "
            "Use current for present supported state, timeline for an ordered change history, and set for complete active membership. "
            "Do not select timeline merely because a slot has changed before. "
            "Copy only exact opaque slot_id values from the catalog. "
            "Return only JSON matching the schema."
        )
    if purpose == "triage":
        return (
            "Decide whether the supplied text asserts, changes, or removes a durable fact about a "
            "person, project, vendor, policy, or task. "
            "Answer yes for such an assertion, including an explicit removal, replacement, or correction of one. "
            "Answer no for chatter, greetings, acknowledgements, scheduling noise, and questions that assert nothing. "
            "Judge only the supplied text, across languages and scripts, without world knowledge. "
            "Return only JSON matching the schema."
        )
    if purpose == "extractor":
        if request.get("phase") == "bind_slots":
            return (
                "Bind extracted memory slot endpoints to an existing canonical slot catalog. "
                "Match semantic identity across languages and naming variants using the supplied canonical entity, evidence-backed aliases, temporal state, and dependency neighbors. "
                "Treat state values and dependency neighbors as disambiguating context, never as new facts. "
                "Copy exact opaque slot_id values from the catalog. "
                "Return null when no slot is equivalent or when the match is ambiguous. "
                "Do not create facts, infer values, merge candidates, or rewrite any endpoint. "
                "Return one binding for every supplied candidate and only JSON matching the schema."
            )
        if request.get("phase") == "resolve_correction_targets":
            return (
                "Identify which stored memory slot an explicit destructive correction changes. "
                "Use only the supplied correction, its own evidence events, and its own slot candidates. "
                "Source wording and stored slot names often differ; match meaning across languages and naming variants "
                "using the supplied canonical entity, evidence-backed aliases, and current temporal state. "
                "Choose a slot only when the correction removes, replaces, restores, or invalidates the state that slot holds. "
                "Reject a slot that merely shares a subject, organization, topic, or a related but different attribute. "
                "Copy an exact opaque slot_id from that same candidate's slot_candidates; never use another candidate's slot. "
                "Return null when no supplied slot is the correction's target or when more than one could be. "
                "Do not create slots or facts, infer values, or rewrite the correction, its operation, its value, or its evidence. "
                "Return one resolution for every supplied candidate and only JSON matching the schema."
            )
        if request.get("phase") == "repair_lifecycle_state":
            return (
                "Recover missed state changes from the supplied events only. "
                "A prior extraction pass captured each supplied event either not at all or only in part. "
                "Describe every recovered change with the subject, attribute, and value surfaces the event itself uses; a later step binds those surfaces to the stored state slot they identify. "
                "Emit a claim only when a supplied event states a new or updated value for a durable subject attribute. "
                "Emit a correction only when a supplied event explicitly removes, replaces, restores, or invalidates previously stored state, and name the subject and attribute it changes. "
                "Copy subject, predicate, and value surfaces from the event's own wording and script; never translate, normalize, guess, or use world knowledge. "
                "Ground every record in the supplied events and cite the event_id it came from. "
                "Do not emit slot identifiers, entities, aliases, dependency rules, answers, or evaluation fields. "
                "Return empty arrays when no supplied event changes durable state. "
                "Return only JSON matching the schema."
            )
        if request.get("phase") == "verify_lifecycle_repair":
            return (
                "Verify proposed lifecycle records against their supplied evidence and the exact repair slot they were bound to. "
                "Accept only when the evidence event explicitly states a change, removal, restoration, or replacement for that exact attribute or relation. "
                "Reject candidates that merely concern the same subject, organization, domain, or a related but different attribute. "
                "Reject candidates that change the state mode, such as planned versus actual, membership versus feature, or component versus provider. "
                "Do not infer, translate values, use world knowledge, or repair the candidate. "
                "Evaluate every candidate independently across languages and scripts. "
                "Return one decision for every supplied candidate and only JSON matching the schema."
            )
        if request.get("phase") == "recover_lifecycle_repair_grounding":
            return (
                "Reconsider lifecycle candidates rejected by an earlier verifier using exact source grounding. "
                "For each candidate, classify the relationship between the changed evidence attribute and the attribute "
                "described by repair_slot.current_state_text as same_attribute, cause_or_input, or unrelated_or_ambiguous. "
                "For same_attribute, copy one exact non-empty excerpt from current_state_text that identifies the stored attribute "
                "and one exact non-empty excerpt from an evidence event that identifies the changed attribute. "
                "Treat the full current_state_text and full evidence event text as authoritative; candidate record subject and predicate fields "
                "may be grammatical fragments and must not override what those source sentences state. "
                "A direct replacement, removal, restoration, or resolution of the stored state qualifies even when the two texts use "
                "different languages, a broader category versus a specific member, or different surface names. "
                "Each excerpt must name the attribute itself, not merely its value, cause, input, component, provider, or surrounding context. "
                "If the stored text says attribute P has value A because of or through Q, evidence that only changes Q does not change P "
                "unless the visible evidence explicitly states that P also changed. "
                "The excerpts may use different languages or scripts but must each be copied verbatim from their own supplied text. "
                "Reject related but different attributes, shared subjects or topics, and generic change statements that do not name the stored attribute. "
                "Use cause_or_input when evidence changes a provider, component, cause, or input mentioned by the stored state "
                "without explicitly changing the stored attribute itself. Use unrelated_or_ambiguous otherwise. "
                "Do not infer values, translate text, use world knowledge, or repair a candidate. "
                "Return one decision for every supplied candidate and only JSON matching the schema."
            )
        if request.get("phase") == "confirm_lifecycle_repair_slot":
            return (
                "Confirm whether the supplied evidence changes the exact stored memory slot each candidate was bound to. "
                "Reason from the stored slot outward: read its subject, attribute, current_state_text, and current_value first, "
                "then ask whether that candidate's evidence states a new value, removal, restoration, or replacement for that same stored attribute or relation. "
                "When current_state_text and current_value clearly describe an attribute but the canonical subject or attribute label is indirect, awkward, or names the prior value, the state text and value are the authoritative slot description for this decision. "
                "Do not reject solely because the evidence subject differs from the canonical subject label or because its wording does not literally match the predicate. "
                "If the stored state text says that attribute P currently has value A and the evidence explicitly changes attribute P to B, that is a change to the same slot. "
                "Accept only when the evidence changes that same semantic attribute or relation. "
                "Reject when the evidence changes a different attribute, relation, or state mode of the same subject. "
                "Reject when the evidence and the slot merely share an entity, organization, topic, or domain. "
                "Reject when the evidence carries a change signal but never states which stored attribute changed. "
                "Do not infer, translate values, use world knowledge, or repair the candidate. "
                "Judge each candidate only against its own repair slot and its own evidence, independently across languages and scripts. "
                "Return one decision for every supplied candidate and only JSON matching the schema."
            )
        if request.get("phase") == "repair_dependency_rules":
            return (
                "Recover explicit dependency rules omitted by a prior joint extraction pass. "
                "Use only the supplied visible events, extracted claims, and canonical slots. "
                "Emit a rule only when an event explicitly states that one supplied state slot controls, determines, invalidates, or requires reassessment of another supplied state slot. "
                "Reference each endpoint by an exact supplied claim_id or slot_id. "
                "Use exact_slot target matching only. "
                "Use derive_value only when the event explicitly specifies how to derive the target value; otherwise use on_change mark_unsupported. "
                "Do not infer hidden dependencies, causal relationships, aliases, or world knowledge. "
                "Do not repeat an existing rule. "
                "Ground every rule in the event_id that explicitly states it. "
                "Return an empty rules array when no explicit dependency is present. "
                "Return only JSON matching the schema."
            )
        if request.get("phase") == "verify_dependency_rule_repair":
            return (
                "Verify proposed dependency rules against their visible evidence and supplied endpoint records. "
                "Accept only when the evidence explicitly states the proposed directional dependency between the exact trigger and target attributes. "
                "For derive_value, also require explicit support for the proposed fixed value or value transfer. "
                "For mark_unsupported, require explicit support that a trigger change makes the target require reassessment or lose support. "
                "Reject topical association, temporal co-occurrence, inferred causality, reversed direction, or related but different attributes. "
                "Do not repair candidates, translate values, or use world knowledge. "
                "Evaluate every candidate independently across languages and scripts. "
                "Return one decision for every supplied candidate and only JSON matching the schema."
            )
        if request.get("phase") == "extract_identity_records":
            return (
                "Extract durable entity identity and explicit slot aliases from visible events only. "
                "Use the supplied claim endpoints only as identifiers for state slots already extracted from those events. "
                "Create entity aliases only when the visible events explicitly establish that the names refer to the same entity. "
                "Create slot aliases only when the visible events explicitly establish that two supplied claim endpoints identify the same state slot. "
                "Never infer identity from topical similarity, shared values, naming resemblance, or world knowledge. "
                "Do not create claims, rules, corrections, or new state values. "
                "Return only JSON matching the schema."
            )
        return (
            "Extract durable memory facts from visible events only. Durable facts stated by the assistant (recommendations made, information provided, commitments) are memory too: capture them as claims whose subject names the assistant or the recommended item, grounded in the assistant turn. "
            "Create typed, source-anchored claims with stable subject and predicate slots. "
            "Known slots may be supplied as existing subject/predicate surfaces of this memory: when a fact concerns an attribute that a known slot already represents for the same entity, reuse that slot's subject and predicate exactly instead of inventing a new surface; create a new surface only for an attribute no known slot represents. "
            "Identify every durable claim, explicit dependency rule, and lifecycle correction supported by the events. "
            "Complete state-record discovery independently of entity or alias extraction. "
            "Use relationship claims for set/list memberships, one object per claim. "
            "Emit dependency rules only when explicitly stated in the text. "
            "Do not infer hidden dependencies or world knowledge. "
            "Use dependency rules (not only constraint claims) when text states dependency or reassessment conditions. "
            "A dependency does not mean the target equals the trigger. Never copy the trigger value into the target unless the text explicitly says the target takes that value. "
            "When the target merely depends on or is determined by the trigger, use an on_change mark_unsupported rule from the real changing state slot. "
            "Do not emit or bind synthetic claims whose slot describes the dependency relationship itself; the dependency rule is the durable record. "
            "Represent an explicitly stated fixed outcome after a change as an on_change derive_value rule with value, not as an active current claim. "
            "Every conditional claim must have a corresponding rule whose trigger is the condition clause and whose target and fixed value come from the conditional outcome; otherwise omit the conditional claim. "
            "Leave trigger_claim_id null when the condition's current value is not asserted in the same events, and use the real condition attribute as the trigger predicate. "
            "Never bind the same claim as both trigger and target. "
            "Classify every rule as continuous_projection when it defines the target from the "
            "current trigger state, or on_change when it applies only after a trigger transition. "
            "mark_unsupported rules must use on_change. "
            "Use valid_from_ms from the source event time when possible. "
            "For explicit deletions, retractions, or stale/unsupported changes, create corrections. "
            "Treat lifecycle extraction as a required coverage pass: an explicit removal, replacement, restoration, or loss of support must not be represented only as a new or negative claim. "
            "Do not infer benchmark answers, tasks, labels, or evaluation criteria. "
            + (f"{ONTOLOGY_INSTRUCTIONS} " if request.get("ontology") else "")
            + "Return only JSON matching the schema."
        )
    return (
        "Judge whether the model answer satisfies the evaluation request. "
        "Use only the provided reference/evaluation text. "
        "Return only JSON matching the schema."
    )


def rendered_events(request: dict) -> list[str]:
    rendered = []
    for event in request.get("events", []):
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
    return rendered


def user_prompt(purpose: str, request: dict) -> str:
    if purpose == "triage":
        return "\n\n".join(
            [
                f"Source:\n{request.get('source') or 'unknown'}",
                f"Text:\n{request.get('text', '')}",
            ]
        )
    if purpose == "reader":
        return "\n\n".join(
            [
                f"Question:\n{request.get('question', '')}",
                f"Memory context:\n{request.get('context', '')}",
                "Structured support contract:\n"
                + json.dumps(request.get("support_contract", {}), ensure_ascii=False),
                "Allowed citation memory IDs:\n"
                + json.dumps(request.get("memory_ids", []), ensure_ascii=False),
                "For disposition answer, set answer to the claim texts joined by a newline in their emitted order, and set citations to exactly the distinct span_id values used by claim evidence. "
                "For disposition refuse, return no claims, an empty answer, and no citations. "
                "Evidence quotes must occur verbatim in the cited raw span.",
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
                (
                    "Return at most eight selections. Mark a slot answer_target only when its value, members, or timeline directly form part of the requested answer. "
                    "Mark dependency ancestors or other useful context as supporting. Multiple answer_target slots are allowed only when the requested answer genuinely requires multiple slots. "
                    "Use an empty array when no slot is relevant."
                ),
            ]
        )
    if purpose == "extractor":
        if request.get("phase") == "bind_slots":
            return "\n\n".join(
                [
                    "Extracted slot endpoints:\n"
                    + json.dumps(request.get("candidates", []), ensure_ascii=False),
                    "Known canonical slots:\n"
                    + json.dumps(request.get("known_slots", []), ensure_ascii=False),
                    (
                        "Return each candidate_id exactly once. Set slot_id to an exact catalog ID only when the endpoint describes the same entity attribute or relationship. "
                        "Aliases, current temporal state, and dependency neighbors may disambiguate identity but cannot justify a loose topical match. "
                        "Use null for unmatched or ambiguous candidates."
                    ),
                ]
            )
        if request.get("phase") == "resolve_correction_targets":
            return "\n\n".join(
                [
                    "Unresolved correction candidates:\n"
                    + json.dumps(request.get("candidates", []), ensure_ascii=False),
                    (
                        "For each candidate_id, set slot_id to the exact slot_id from that candidate's own "
                        "slot_candidates whose stored state the correction changes, judged only from that "
                        "candidate's evidence_events and the supplied slot surfaces, aliases, and temporal state. "
                        "Use null when no supplied slot is that stored state or when more than one could be. "
                        "Never copy a slot_id from another candidate, invent an id, or change any correction field."
                    ),
                ]
            )
        if request.get("phase") == "repair_lifecycle_state":
            return "\n\n".join(
                [
                    "Events:\n" + "\n\n---\n\n".join(rendered_events(request)),
                    (
                        "Return a claim only when one of these events states a new or updated value for a durable subject attribute, "
                        "using the subject and predicate surfaces that event uses and source_event_ids naming only events from this request. "
                        "Return a correction only when one of these events explicitly deletes, replaces, restores, or invalidates previously stored state, "
                        "naming the changed subject and attribute with that event's own surfaces. "
                        "Use empty arrays when no event changes durable state."
                    ),
                ]
            )
        if request.get("phase") == "verify_lifecycle_repair":
            return "\n\n".join(
                [
                    "Lifecycle candidates:\n"
                    + json.dumps(request.get("candidates", []), ensure_ascii=False),
                    (
                        "For each candidate_id, set accepted=true only when its evidence_events explicitly "
                        "change the exact repair_slot attribute represented by the proposed record. "
                        "A shared subject or related topic is insufficient."
                    ),
                ]
            )
        if request.get("phase") == "recover_lifecycle_repair_grounding":
            return "\n\n".join(
                [
                    "Rejected bound lifecycle candidates:\n"
                    + json.dumps(request.get("candidates", []), ensure_ascii=False),
                    (
                        "For each candidate_id, set relationship=same_attribute only if evidence_events explicitly change the same "
                        "attribute or relation described by repair_slot.current_state_text. For that relationship, copy "
                        "stored_attribute_quote exactly from current_state_text and evidence_attribute_quote exactly "
                        "from one evidence event text. Both excerpts must name that attribute itself; a cause, input, "
                        "component, provider, value, or shared context is not the stored attribute. Use cause_or_input "
                        "for that dependency-only relationship and unrelated_or_ambiguous otherwise. For either non-match, "
                        "return empty strings for both quote fields. Use the full stored-state and evidence sentences "
                        "rather than malformed or fragmentary candidate record labels when deciding."
                    ),
                ]
            )
        if request.get("phase") == "confirm_lifecycle_repair_slot":
            return "\n\n".join(
                [
                    "Bound repair slot candidates:\n"
                    + json.dumps(request.get("candidates", []), ensure_ascii=False),
                    (
                        "For each candidate_id, start from that candidate's own repair_slot subject, "
                        "predicate, current_state_text, and current_value. Use the current state text "
                        "and value as the authoritative slot description when the canonical labels are "
                        "indirect, conflict with the state text, or name the prior value. Do not reject "
                        "solely because the evidence subject or wording differs from those labels. Then "
                        "set accepted=true only when that "
                        "candidate's evidence_events explicitly change, remove, restore, or replace the "
                        "same stored attribute or relation that slot holds. "
                        "A generic change signal, a shared entity, or a related but different attribute is insufficient."
                    ),
                ]
            )
        if request.get("phase") == "repair_dependency_rules":
            return "\n\n".join(
                [
                    "Events:\n" + "\n\n---\n\n".join(rendered_events(request)),
                    "Claims extracted from these events:\n"
                    + json.dumps(request.get("extracted_claims", []), ensure_ascii=False),
                    "Existing canonical slots:\n"
                    + json.dumps(request.get("known_slots", []), ensure_ascii=False),
                    "Rules already extracted:\n"
                    + json.dumps(request.get("existing_rules", []), ensure_ascii=False),
                    (
                        "Return only additional explicit dependency rules. Each endpoint must copy an exact claim_id or slot_id from the supplied catalogs. "
                        "Use an empty array when the events do not explicitly state a new dependency."
                    ),
                ]
            )
        if request.get("phase") == "verify_dependency_rule_repair":
            return "\n\n".join(
                [
                    "Dependency rule candidates:\n"
                    + json.dumps(request.get("candidates", []), ensure_ascii=False),
                    (
                        "For each candidate_id, set accepted=true only when its evidence_events explicitly support the exact directional rule and action between the supplied endpoints."
                    ),
                ]
            )
        if request.get("phase") == "extract_identity_records":
            events = request.get("events", [])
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
                    "Events:\n" + "\n\n---\n\n".join(rendered),
                    "Extracted claim endpoints:\n"
                    + json.dumps(request.get("claim_endpoints", []), ensure_ascii=False),
                    (
                        "Return provenance-backed entities and aliases only. "
                        "Alias surfaces must appear in the visible events. "
                        "A slot alias must reference two supplied claim IDs whose endpoints the events explicitly identify as the same state. "
                        "Use an empty array when identity is not explicit."
                    ),
                ]
            )
        events = request.get("events", [])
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
        known_slots = request.get("known_slots") or []
        known_block = (
            "Known slots (existing subject / predicate surfaces; reuse exactly when the same attribute of the same entity is stated):\n"
            + "\n".join(f"- {slot.get('subject', '')} / {slot.get('predicate', '')}" for slot in known_slots)
            if known_slots
            else "Known slots: none"
        )
        ontology = request.get("ontology")
        schema_block = (
            [
                "Ontology (entity type: predicate:value_type (= aliases)):\n"
                + ontology_table(ontology),
                ONTOLOGY_INSTRUCTIONS,
            ]
            if ontology
            else []
        )
        return "\n\n".join(
            [
                "Events:\n" + "\n\n---\n\n".join(rendered),
                known_block,
                *schema_block,
                (
                    "Extract atomic facts, preferences, relationships, constraints, events, "
                    "and task states that may be useful later. "
                    "For changing values, use the same subject and predicate slot and the new object_value. "
                    "Set claim activation to conditional for values that apply only after a future condition; otherwise set it to active. "
                    "For each conditional claim, emit a matching on_change rule; conditional claims without rules are unusable and must be omitted. "
                    "For list or membership facts, emit one relationship claim per member with the same "
                    "subject and predicate and a distinct object_value. "
                    "For every dependency explicitly stated in the source language, emit a rule using the semantic trigger and target slots expressed by that text. "
                    "When this response contains a claim for a rule endpoint, set trigger_claim_id or target_claim_id to that claim's id so the endpoint uses the exact same structured slot. "
                    "Set activation to continuous_projection only when the rule continuously defines the target from current trigger state. Set it to on_change only when the rule applies after a trigger transition. "
                    "Use derive_value only when the stated rule determines the replacement value. Use value_template '{value}' when the target takes the trigger's current value, or value for an explicitly fixed result. "
                    "Use mark_unsupported when the stated dependency invalidates the target after a trigger change but does not determine a replacement. "
                    "Use any_active_slot_for_subject only when the stated dependency applies to every active slot of the target subject; otherwise use exact_slot. "
                    "Omit dependencies that are implicit, contextual, speculative, or based on world knowledge. "
                    "Every rule must include source_event_ids. "
                    "For an explicit deletion, retraction, replacement, restoration, or stale-state statement, emit a correction with source_event_ids. "
                    "Identify the previously stored target by structured subject and predicate so it can bind to an existing canonical slot. "
                    "Do not emit the removed or stale value as a new active claim merely because the change statement repeats it."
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


def reader_schema(request: dict | None = None) -> dict:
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
            "emission": {
                "type": "object",
                "additionalProperties": False,
                "properties": {
                    "disposition": {"type": "string", "enum": ["answer", "refuse"]},
                    "claims": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "additionalProperties": False,
                            "properties": {
                                "text": {"type": "string"},
                                "slot_id": {"type": ["string", "null"]},
                                "evidence": {
                                    "type": "array",
                                    "items": {
                                        "type": "object",
                                        "additionalProperties": False,
                                        "properties": {
                                            "span_id": {"type": "string"},
                                            "quote": {"type": "string"},
                                        },
                                        "required": ["span_id", "quote"],
                                    },
                                },
                            },
                            "required": ["text", "slot_id", "evidence"],
                        },
                    },
                },
                "required": ["disposition", "claims"],
            },
        },
        "required": ["evidence_notes", "answer", "citations", "confidence", "emission"],
    }


def schema_for(purpose: str, request: dict | None = None) -> dict:
    if purpose == "reader":
        return reader_schema(request)
    if purpose == "rerank":
        return rerank_schema()
    if purpose == "state-selector":
        return state_selector_schema()
    if purpose == "extractor":
        if (request or {}).get("phase") == "bind_slots":
            return slot_binder_schema()
        if (request or {}).get("phase") == "extract_identity_records":
            return identity_extractor_schema()
        if (request or {}).get("phase") == "resolve_correction_targets":
            return correction_target_resolver_schema()
        if (request or {}).get("phase") == "repair_lifecycle_state":
            return lifecycle_repair_schema()
        if (request or {}).get("phase") == "verify_lifecycle_repair":
            return repair_decision_schema()
        if (request or {}).get("phase") == "recover_lifecycle_repair_grounding":
            return lifecycle_repair_grounded_recovery_schema()
        if (request or {}).get("phase") == "confirm_lifecycle_repair_slot":
            return lifecycle_repair_slot_confirmation_schema()
        if (request or {}).get("phase") == "repair_dependency_rules":
            return dependency_rule_repair_schema()
        if (request or {}).get("phase") == "verify_dependency_rule_repair":
            return dependency_rule_repair_verifier_schema()
        return extractor_schema(request)
    if purpose == "triage":
        return triage_schema()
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
            "selections": {
                "type": "array",
                "maxItems": 8,
                "items": {
                    "type": "object",
                    "additionalProperties": False,
                    "properties": {
                        "slot_id": {"type": "string"},
                        "view": {
                            "type": "string",
                            "enum": ["current", "timeline", "set"],
                        },
                        "role": {
                            "type": "string",
                            "enum": ["answer_target", "supporting"],
                        },
                    },
                    "required": ["slot_id", "view", "role"],
                },
            }
        },
        "required": ["selections"],
    }


def slot_binder_schema() -> dict:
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
                        "candidate_id": {"type": "string"},
                        "slot_id": {"type": ["string", "null"]},
                    },
                    "required": ["candidate_id", "slot_id"],
                },
            }
        },
        "required": ["bindings"],
    }


def correction_target_resolver_schema() -> dict:
    """Candidate id plus one opaque slot id or null; Rust enforces catalog membership."""
    return {
        "type": "object",
        "additionalProperties": False,
        "properties": {
            "resolutions": {
                "type": "array",
                "items": {
                    "type": "object",
                    "additionalProperties": False,
                    "properties": {
                        "candidate_id": {"type": "string"},
                        "slot_id": {"type": ["string", "null"]},
                    },
                    "required": ["candidate_id", "slot_id"],
                },
            }
        },
        "required": ["resolutions"],
    }


def apply_ontology_post_validation(request: dict, parsed: dict) -> None:
    """Enforce the installed schema on an ontology-constrained extraction response, in place.

    No-op without an ontology and outside the joint extraction phase, so untyped runs and the
    repair phases keep the model's response verbatim.
    """
    ontology = request.get("ontology")
    if not ontology or request.get("phase", "extract_records") != "extract_records":
        return
    by_type = ontology_index(ontology).predicates_by_type
    any_surface: dict[str, str] = {}
    for type_key in sorted(by_type):
        for surface, canonical in by_type[type_key].items():
            any_surface.setdefault(surface, canonical)

    kept_claims = []
    dropped_claims = 0
    for claim in parsed.get("claims") or []:
        surface = claim.get("predicate")
        if surface:
            type_key = surface_key(claim.get("entity_type") or "")
            if claim.get("entity_type"):
                canonical = by_type.get(type_key, {}).get(surface_key(surface))
                if canonical is None:
                    dropped_claims += 1
                    continue
            else:
                canonical = any_surface.get(surface_key(surface))
            if canonical is not None:
                claim["predicate"] = canonical
        kept_claims.append(claim)
    if "claims" in parsed:
        parsed["claims"] = kept_claims
    if dropped_claims:
        parsed["_dropped_claims"] = dropped_claims

    claim_ids = {claim["id"] for claim in kept_claims if claim.get("id")}
    catalog = {
        (surface_key(slot.get("subject") or ""), surface_key(slot.get("predicate") or ""))
        for slot in request.get("known_slots") or []
    }
    kept_rules = []
    dropped_rules = []
    for rule in parsed.get("rules") or []:
        trigger_id = rule.get("trigger_claim_id")
        # The catalog holds canonical predicates; a rule endpoint written with a schema alias has
        # to be canonicalized before the lookup or it is dropped for naming the same slot.
        trigger_predicate = canonical_surface(any_surface, rule.get("trigger_predicate"))
        target_predicate = canonical_surface(any_surface, rule.get("target_predicate"))
        endpoint = (
            surface_key(rule.get("trigger_subject") or ""),
            surface_key(trigger_predicate or ""),
        )
        if (trigger_id in claim_ids if trigger_id else False) or endpoint in catalog:
            if trigger_predicate is not None:
                rule["trigger_predicate"] = trigger_predicate
            if target_predicate is not None:
                rule["target_predicate"] = target_predicate
            kept_rules.append(rule)
        else:
            dropped_rules.append(rule)
    if "rules" in parsed:
        parsed["rules"] = kept_rules
    if dropped_rules:
        parsed["_dropped_rules"] = len(dropped_rules)
        parsed["_dropped_rule_records"] = dropped_rules


CLAIM_KINDS = [
    "preference",
    "fact",
    "event",
    "relationship",
    "constraint",
    "task_state",
    "other",
]


class OntologyIndex(NamedTuple):
    """One walk of the schema: type names, every predicate surface, and the per-type map."""

    entity_types: list[str]
    predicate_surfaces: list[str]
    predicates_by_type: dict[str, dict[str, str]]


def ontology_index(ontology: dict) -> OntologyIndex:
    names: set[str] = set()
    surfaces: set[str] = set()
    by_type: dict[str, dict[str, str]] = {}
    for entity_type in ontology.get("entity_types") or []:
        name = str(entity_type.get("name", ""))
        if name:
            names.add(name)
        # An unnamed type still contributes surfaces, but gets no per-type entry.
        type_surfaces = by_type.setdefault(surface_key(name), {}) if name else {}
        for predicate in entity_type.get("predicates") or []:
            canonical = str(predicate.get("name", ""))
            if not canonical:
                continue
            surfaces.add(canonical)
            type_surfaces[surface_key(canonical)] = canonical
            for alias in predicate.get("aliases") or []:
                if not alias:
                    continue
                surfaces.add(str(alias))
                type_surfaces[surface_key(str(alias))] = canonical
    return OntologyIndex(sorted(names), sorted(surfaces), by_type)


def canonical_surface(any_surface: dict[str, str], value) -> str | None:
    """The schema's canonical predicate for a surface, or the surface unchanged when off-schema."""
    if not value:
        return None
    return any_surface.get(surface_key(value), value)


def surface_key(value: str) -> str:
    return " ".join(str(value).split()).casefold()


def ontology_table(ontology: dict) -> str:
    lines = []
    for entity_type in sorted(
        ontology.get("entity_types") or [], key=lambda entry: str(entry.get("name", ""))
    ):
        rendered = []
        for predicate in sorted(
            entity_type.get("predicates") or [], key=lambda entry: str(entry.get("name", ""))
        ):
            aliases = sorted(str(alias) for alias in predicate.get("aliases") or [] if alias)
            alias_text = f" (= {', '.join(aliases)})" if aliases else ""
            rendered.append(
                f"{predicate.get('name', '')}:{predicate.get('value_type', 'scalar')}{alias_text}"
            )
        lines.append(f"- {entity_type.get('name', '')}: " + "; ".join(rendered))
    return "\n".join(lines)


ONTOLOGY_INSTRUCTIONS = (
    "Use only the entity types and predicates in the supplied schema. "
    "Set entity_type to the schema type of the claim subject, or null when no type fits. "
    "Set predicate to a schema predicate or alias; when the fact is real but no schema predicate "
    "covers it, leave predicate null and put the attribute surface in open_predicate. "
    "Exactly one of predicate and open_predicate is set on each claim. "
    "State a rule only when the text itself states the dependency and both endpoints are claims in "
    "this batch or slots in the known-slot catalog."
)


def extractor_schema(request: dict | None = None) -> dict:
    ontology = (request or {}).get("ontology")
    claim = {
        "type": "object",
        "additionalProperties": False,
        "properties": {
            "id": {"type": ["string", "null"]},
            "text": {"type": "string"},
            "subject": {"type": ["string", "null"]},
            "predicate": {"type": ["string", "null"]},
            "object_value": {"type": ["string", "null"]},
            "claim_kind": {
                "type": "string",
                "enum": CLAIM_KINDS if ontology is None else CLAIM_KINDS[:-1],
            },
            "polarity": {
                "type": "string",
                "enum": ["affirmative", "negative", "uncertain"],
            },
            "derived": {"type": "boolean"},
            "activation": {
                "type": "string",
                "enum": ["active", "conditional"],
            },
            "source_event_ids": {
                "type": "array",
                "minItems": 1,
                "items": {"type": "string"},
            },
            "valid_from_ms": {"type": ["integer", "null"]},
            "valid_to_ms": {"type": ["integer", "null"]},
            "confidence": {"type": ["number", "null"]},
        },
        "required": [
            "id",
            "text",
            "subject",
            "predicate",
            "object_value",
            "claim_kind",
            "polarity",
            "derived",
            "activation",
            "source_event_ids",
            "valid_from_ms",
            "valid_to_ms",
            "confidence",
        ],
    }
    if ontology is not None:
        entity_types, predicates, _ = ontology_index(ontology)
        claim["properties"]["entity_type"] = {
            "type": ["string", "null"],
            "enum": [*entity_types, None],
        }
        claim["properties"]["predicate"] = {
            "type": ["string", "null"],
            "enum": [*predicates, None],
        }
        # A fact the schema does not cover; the store tags it ontology:open instead of losing it.
        claim["properties"]["open_predicate"] = {"type": ["string", "null"]}
        claim["required"] = [*claim["required"], "entity_type", "open_predicate"]
    rule = {
        "type": "object",
        "additionalProperties": False,
        "properties": {
            "id": {"type": ["string", "null"]},
            "trigger_claim_id": {"type": ["string", "null"]},
            "trigger_subject": {"type": "string"},
            "trigger_predicate": {"type": "string"},
            "target_claim_id": {"type": ["string", "null"]},
            "target_subject": {"type": "string"},
            "target_predicate": {"type": "string"},
            "target_match": {
                "type": "string",
                "enum": ["exact_slot", "any_active_slot_for_subject"],
            },
            "activation": {
                "type": "string",
                "enum": ["continuous_projection", "on_change"],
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
            "target_claim_id",
            "target_subject",
            "target_predicate",
            "target_match",
            "activation",
            "action",
            "value_template",
            "value",
            "source_event_ids",
            "valid_from_ms",
            "confidence",
        ],
    }
    if ontology is not None:
        for endpoint in ("trigger_predicate", "target_predicate"):
            rule["properties"][endpoint] = {"type": "string", "enum": predicates}
        rule["properties"]["target_match"] = {"type": "string", "enum": ["exact_slot"]}
        rule["properties"]["activation"] = {"type": "string", "enum": ["on_change"]}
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
            "supports_slot_binding": {"type": "boolean", "enum": [True]},
            "supports_identity_extraction": {"type": "boolean", "enum": [True]},
            "claims": {"type": "array", "items": claim},
            "rules": {"type": "array", "items": rule},
            "corrections": {"type": "array", "items": correction},
        },
        "required": [
            "supports_slot_binding",
            "supports_identity_extraction",
            "claims",
            "rules",
            "corrections",
        ],
    }


def lifecycle_repair_schema() -> dict:
    """Source-surface repair records. Canonical slot identity is bound afterwards, not chosen here."""
    claim = {
        "type": "object",
        "additionalProperties": False,
        "properties": {
            "id": {"type": ["string", "null"]},
            "text": {"type": "string"},
            "subject": {"type": "string"},
            "predicate": {"type": "string"},
            "object_value": {"type": ["string", "null"]},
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
            "source_event_ids": {
                "type": "array",
                "minItems": 1,
                "items": {"type": "string"},
            },
            "valid_from_ms": {"type": ["integer", "null"]},
            "valid_to_ms": {"type": ["integer", "null"]},
            "confidence": {"type": ["number", "null"]},
        },
        "required": [
            "id",
            "text",
            "subject",
            "predicate",
            "object_value",
            "claim_kind",
            "polarity",
            "source_event_ids",
            "valid_from_ms",
            "valid_to_ms",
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
                "enum": [
                    "retract",
                    "replace",
                    "tombstone",
                    "restore",
                    "forget",
                    "mark_stale",
                ],
            },
            "target_type": {"type": "string", "enum": ["claim", "span"]},
            "target_ids": {"type": "array", "items": {"type": "string"}},
            "target_subject": {"type": "string"},
            "target_predicate": {"type": "string"},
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
            "target_subject",
            "target_predicate",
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
            "claims": {"type": "array", "items": claim},
            "corrections": {"type": "array", "items": correction},
        },
        "required": ["claims", "corrections"],
    }


def repair_decision_schema() -> dict:
    """One accept decision per supplied candidate, nothing else."""
    return {
        "type": "object",
        "additionalProperties": False,
        "properties": {
            "decisions": {
                "type": "array",
                "items": {
                    "type": "object",
                    "additionalProperties": False,
                    "properties": {
                        "candidate_id": {"type": "string"},
                        "accepted": {"type": "boolean"},
                    },
                    "required": ["candidate_id", "accepted"],
                },
            }
        },
        "required": ["decisions"],
    }


def lifecycle_repair_slot_confirmation_schema() -> dict:
    """Slot-centered lifecycle decision; each request carries one candidate."""
    return repair_decision_schema()


def lifecycle_repair_grounded_recovery_schema() -> dict:
    """A decision plus exact stored-state and evidence excerpts for accepted recovery."""
    return {
        "type": "object",
        "additionalProperties": False,
        "properties": {
            "decisions": {
                "type": "array",
                "items": {
                    "type": "object",
                    "additionalProperties": False,
                    "properties": {
                        "candidate_id": {"type": "string"},
                        "relationship": {
                            "type": "string",
                            "enum": [
                                "same_attribute",
                                "cause_or_input",
                                "unrelated_or_ambiguous",
                            ],
                        },
                        "stored_attribute_quote": {"type": "string"},
                        "evidence_attribute_quote": {"type": "string"},
                    },
                    "required": [
                        "candidate_id",
                        "relationship",
                        "stored_attribute_quote",
                        "evidence_attribute_quote",
                    ],
                },
            }
        },
        "required": ["decisions"],
    }


def dependency_rule_repair_schema() -> dict:
    rule = {
        "type": "object",
        "additionalProperties": False,
        "properties": {
            "id": {"type": ["string", "null"]},
            "trigger_claim_id": {"type": ["string", "null"]},
            "trigger_slot_id": {"type": ["string", "null"]},
            "trigger_subject": {"type": "string"},
            "trigger_predicate": {"type": "string"},
            "target_claim_id": {"type": ["string", "null"]},
            "target_slot_id": {"type": ["string", "null"]},
            "target_subject": {"type": "string"},
            "target_predicate": {"type": "string"},
            "target_match": {"type": "string", "enum": ["exact_slot"]},
            "activation": {
                "type": "string",
                "enum": ["continuous_projection", "on_change"],
            },
            "action": {
                "type": "string",
                "enum": ["derive_value", "mark_unsupported"],
            },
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
            "trigger_slot_id",
            "trigger_subject",
            "trigger_predicate",
            "target_claim_id",
            "target_slot_id",
            "target_subject",
            "target_predicate",
            "target_match",
            "activation",
            "action",
            "value_template",
            "value",
            "source_event_ids",
            "valid_from_ms",
            "confidence",
        ],
    }
    return {
        "type": "object",
        "additionalProperties": False,
        "properties": {"rules": {"type": "array", "items": rule}},
        "required": ["rules"],
    }


def dependency_rule_repair_verifier_schema() -> dict:
    return repair_decision_schema()


def identity_extractor_schema() -> dict:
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
    slot_alias = {
        "type": "object",
        "additionalProperties": False,
        "properties": {
            "id": {"type": ["string", "null"]},
            "alias_subject": {"type": "string"},
            "alias_predicate": {"type": "string"},
            "source_claim_id": {"type": ["string", "null"]},
            "target_claim_id": {"type": ["string", "null"]},
            "target_slot_id": {"type": ["string", "null"]},
            "source_event_ids": {
                "type": "array",
                "minItems": 1,
                "items": {"type": "string"},
            },
            "valid_from_ms": {"type": ["integer", "null"]},
            "valid_to_ms": {"type": ["integer", "null"]},
        },
        "required": [
            "id",
            "alias_subject",
            "alias_predicate",
            "source_claim_id",
            "target_claim_id",
            "target_slot_id",
            "source_event_ids",
            "valid_from_ms",
            "valid_to_ms",
        ],
    }
    return {
        "type": "object",
        "additionalProperties": False,
        "properties": {
            "entities": {"type": "array", "items": entity},
            "slot_aliases": {"type": "array", "items": slot_alias},
        },
        "required": ["entities", "slot_aliases"],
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


def triage_schema() -> dict:
    return {
        "type": "object",
        "additionalProperties": False,
        "properties": {
            "state_bearing": {"type": "boolean"},
            "reason": {"type": "string"},
        },
        "required": ["state_bearing", "reason"],
    }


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
