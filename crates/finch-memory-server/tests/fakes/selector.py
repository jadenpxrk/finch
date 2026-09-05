#!/usr/bin/env python3
"""Fake state selector: every slot whose subject or predicate is named in the question."""
import json
import sys

request = json.load(sys.stdin)
question = request.get("question", "").lower()
selections = []
for slot in request.get("slots", []):
    subject = (slot.get("subject") or "").lower()
    predicate = (slot.get("predicate") or "").lower()
    if subject and subject in question and predicate and predicate in question:
        selections.append({"slot_id": slot["slot_id"], "view": "current", "role": "answer_target"})
for slot in request.get("slots", []):
    subject = (slot.get("subject") or "").lower()
    if subject and subject in question and not any(
        selection["slot_id"] == slot["slot_id"] for selection in selections
    ):
        selections.append({"slot_id": slot["slot_id"], "view": "current", "role": "supporting"})
print(json.dumps({"selections": selections}))
