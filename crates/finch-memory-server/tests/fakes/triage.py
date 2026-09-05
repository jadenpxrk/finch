#!/usr/bin/env python3
"""Fake triage: anything whose text starts with `CHATTER` is not state bearing."""
import json
import sys

request = json.load(sys.stdin)
text = request.get("text", "")
print(json.dumps({"state_bearing": not text.lstrip().startswith("CHATTER"), "reason": "fake"}))
