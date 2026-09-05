#!/usr/bin/env python3
"""Fake reader: refuses unless the support contract names a supported slot.

On `answer` it echoes the packed context so the test can assert the value that was projected.
"""
import json
import sys

request = json.load(sys.stdin)
contract = request.get("support_contract") or {}
supported = [slot for slot in (contract.get("slots") or []) if slot.get("state") == "supported"]
if supported:
    answer = request.get("context", "")
    disposition = "answer"
else:
    answer = "I don't know."
    disposition = "refuse"
print(
    json.dumps(
        {
            "answer": answer,
            "citations": [],
            "confidence": "medium",
            "emission": {"disposition": disposition, "claims": []},
        }
    )
)
