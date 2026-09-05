#!/usr/bin/env python3
"""Fake extractor: turns `FACT <subject> | <type> | <predicate> | <value>` lines into claims.

Only the `extract_records` phase is answered; the response disables the identity and slot-binder
follow-up phases, so this one script covers every call the pipeline makes.
"""
import json
import sys

request = json.load(sys.stdin)
claims = []
for event in request.get("events", []):
    for line_no, line in enumerate(event.get("text", "").splitlines()):
        line = line.strip()
        if not line.startswith("FACT "):
            continue
        parts = [part.strip() for part in line[len("FACT ") :].split("|")]
        if len(parts) != 4:
            continue
        subject, entity_type, predicate, value = parts
        claims.append(
            {
                "id": f"{event['event_id']}:{line_no}",
                "text": f"{subject} {predicate} is {value}",
                "subject": subject,
                "entity_type": entity_type,
                "predicate": predicate,
                "object_value": value,
                "claim_kind": "fact",
                "polarity": "affirmative",
                "activation": "active",
                "source_event_ids": [event["event_id"]],
                "valid_from_ms": event.get("event_time_ms"),
            }
        )

print(
    json.dumps(
        {
            "supports_slot_binding": False,
            "supports_identity_extraction": False,
            "entities": [],
            "claims": claims,
            "rules": [],
            "corrections": [],
            "slot_aliases": [],
            "_openai_usage": {"cost_usd": 0.001},
        }
    )
)
