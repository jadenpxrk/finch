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


DEFAULT_OPENAI_MODEL = "gpt-5.4-mini"
DEFAULT_MEME_ANSWER_MODEL = "gpt-4.1-mini"


def main() -> int:
    load_dotenv()
    parser = argparse.ArgumentParser()
    parser.add_argument("purpose", choices=["reader", "judge", "rerank", "extractor"])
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

    schema = schema_for(args.purpose)
    payload = {
        "model": model,
        "input": [
            {"role": "system", "content": system_prompt(args.purpose)},
            {"role": "user", "content": user_prompt(args.purpose, request)},
        ],
        "text": {
            "format": {
                "type": "json_schema",
                "name": f"finch_memory_{args.purpose}",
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
        return 1

    text = extract_text(raw)
    if text is None:
        print("OpenAI response did not contain output text", file=sys.stderr)
        return 1
    parsed = json.loads(text)
    if raw.get("usage") is not None:
        parsed["_openai_usage"] = raw["usage"]
    if raw.get("model") is not None:
        parsed["_openai_model"] = raw["model"]
    print(json.dumps(parsed, ensure_ascii=False))
    return 0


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
                http_request, timeout=120, context=ssl_context()
            ) as response:
                return json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as err:
            message = err.read().decode("utf-8", errors="replace")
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


def system_prompt(purpose: str) -> str:
    if purpose == "reader":
        return (
            "Answer using only the provided memory context. "
            "First write concise evidence notes tied to allowed memory IDs. "
            "Then answer using those notes and the context. "
            "If the context is insufficient, say so. "
            "Return only JSON matching the schema."
        )
    if purpose == "rerank":
        return (
            "Rerank memory candidates for answering the question. "
            "Use only the provided candidate text. "
            "Prefer candidates that directly support the answer over merely related candidates. "
            "Return only JSON matching the schema."
        )
    if purpose == "extractor":
        return (
            "Extract durable memory facts from visible events only. "
            "Create typed, source-anchored claims with stable subject and predicate slots. "
            "Use relationship claims for set/list memberships, one object per claim. "
            "Emit dependency rules only when explicitly stated in the text. "
            "Do not infer hidden dependencies or world knowledge. "
            "Use dependency rules (not only constraint claims) when text states dependency or reassessment conditions. "
            "When an explicit rule and later visible change determine a dependent current value, "
            "emit that value as a derived claim with all source_event_ids. "
            "When an upstream change makes a dependent value unsupported and no explicit replacement exists, "
            "emit an uncertain claim or correction for that slot. "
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
                "Citations must be memory IDs used for the final answer.",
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
    if purpose == "extractor":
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
                (
                    "Extract atomic facts, preferences, relationships, constraints, events, "
                    "and task states that may be useful later. "
                    "For changing values, use the same subject and predicate slot and the new object_value. "
                    "For list or membership facts, emit one relationship claim per member with the same "
                    "subject and predicate and a distinct object_value. "
                    "For dependency statements, emit rules only when explicitly stated.\n\n"
                    "Dependency mapping cues:\n"
                    "1) when X changes, Y follows X -> derive_value\n"
                    "2) when X changes, Y must be reconfirmed -> mark_unsupported\n"
                    "3) Y depends on X -> mark_unsupported unless a replacement value is explicitly specified\n"
                    "4) Y is assigned by / mirrors / follows X -> derive_value only when the text explicitly maps values\n\n"
                    "For a cue like \"Y depends on X\", emit a dependency rule even when no replacement value is provided. "
                    "Use conservative slots from visible text:\n"
                    "- choose trigger_subject from the dependency source noun phrase (example: \"deployment region\" -> deployment_region)\n"
                    "- choose trigger_predicate from the explicit dependency source slot\n"
                    "- choose target_subject from the dependent value noun phrase (example: \"tool config\" -> tool_config)\n"
                    "- choose target_predicate from the explicit dependent slot\n"
                    "- use target_match='any_active_slot_for_subject' only when the text says the whole dependent subject must be reconfirmed, not just one exact slot\n\n"
                    "Use neutral examples only:\n"
                    "project owner/reviewer:\n"
                    "'Project owner is Dana' and 'reviewer follows owner' -> rule with action derive_value and value_template '{value}'.\n"
                    "vendor/billing_contact:\n"
                    "'If the vendor changes, billing contact must be reconfirmed' -> rule with action mark_unsupported.\n"
                    "'The tool config depends on the deployment region' -> trigger_subject=deployment_region, trigger_predicate=region; "
                    "target_subject=tool_config, target_predicate=config; action=mark_unsupported.\n"
                    "team/member:\n"
                    "'team members follows team roster' -> derive_value only if value assignment is explicit.\n"
                    "tool/config:\n"
                    "'tool config follows selected config' -> derive_value only when explicit.\n\n"
                    "If a dependency is implicit, contextual, or speculative, omit the rule. "
                    "Every rule must include source_event_ids. "
                    "If an upstream change leaves a dependent value unsupported and no explicit replacement exists, "
                    "emit an uncertain claim for that slot or a correction."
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
        },
        "required": ["evidence_notes", "answer", "citations", "confidence"],
    }


def schema_for(purpose: str) -> dict:
    if purpose == "reader":
        return reader_schema()
    if purpose == "rerank":
        return rerank_schema()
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


def extractor_schema() -> dict:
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
            "source_event_ids",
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
            "trigger_subject": {"type": "string"},
            "trigger_predicate": {"type": "string"},
            "target_subject": {"type": "string"},
            "target_predicate": {"type": "string"},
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
            "trigger_subject",
            "trigger_predicate",
            "target_subject",
            "target_predicate",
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
            "effective_at_ms": {"type": ["integer", "null"]},
            "reason": {"type": ["string", "null"]},
        },
        "required": [
            "id",
            "operation",
            "target_type",
            "target_ids",
            "target_selector",
            "effective_at_ms",
            "reason",
        ],
    }
    return {
        "type": "object",
        "additionalProperties": False,
        "properties": {
            "claims": {"type": "array", "items": claim},
            "rules": {"type": "array", "items": rule},
            "corrections": {"type": "array", "items": correction},
        },
        "required": ["claims", "rules", "corrections"],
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
