#!/usr/bin/env python3
"""Schema-hardening checks for the Codex reader/extractor backend. No model calls."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import finch_memory_claude_command as claude_command
import finch_memory_codex_command as command

SCHEMA = {
    "type": "object",
    "required": ["claims", "note", "done"],
    "properties": {
        "claims": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "text": {"type": "string"},
                    "claim_kind": {"type": "string", "enum": ["fact", "preference"]},
                    "polarity": {"type": "string"},
                    "derived": {"type": "boolean"},
                    "valid_from_ms": {"type": ["integer", "null"]},
                    "confidence": {"type": "number"},
                    "source_event_ids": {"type": "array", "items": {"type": "string"}},
                },
            },
        },
        "note": {"type": ["string", "null"]},
        "done": {"type": "boolean"},
    },
}


def claim(**overrides) -> dict:
    row = {
        "text": "Bram moved the sourdough class to Thursdays.",
        "claim_kind": "fact",
        "polarity": "affirmative",
        "source_event_ids": ["e1"],
    }
    row.update(overrides)
    return row


class SchemaHardening(unittest.TestCase):
    def test_coerce_to_schema_fixes_scalar_types(self):
        parsed = {"claims": [claim(derived="True", valid_from_ms=5.0, confidence=1)], "note": 7}
        command.coerce_to_schema(parsed, SCHEMA)
        row = parsed["claims"][0]
        self.assertIs(row["derived"], True)
        self.assertEqual(row["valid_from_ms"], 5)
        self.assertIsInstance(row["valid_from_ms"], int)
        self.assertIsInstance(row["confidence"], float)
        self.assertEqual(parsed["note"], "7")

    def test_drop_enum_invalid_removes_only_violating_records(self):
        parsed = {"claims": [claim(), claim(claim_kind="attribute")]}
        self.assertEqual(command.drop_enum_invalid(parsed, SCHEMA), 1)
        self.assertEqual([row["claim_kind"] for row in parsed["claims"]], ["fact"])

    def test_drop_incomplete_records_never_fabricates_fields(self):
        parsed = {
            "claims": [claim(), claim(polarity=None), claim(confidence="high")],
            "rules": "not a list",
            "supports_slot_binding": "false",
        }
        self.assertEqual(command.drop_incomplete_records(parsed), 2)
        self.assertEqual(len(parsed["claims"]), 1)
        self.assertEqual(parsed["rules"], [])
        self.assertIs(parsed["supports_slot_binding"], False)

    def test_empty_response_fills_required_keys_with_empty_values(self):
        self.assertEqual(
            command.empty_response_for(SCHEMA), {"claims": [], "note": "", "done": False}
        )

    def test_claude_refusal_detects_aup_safeguards_and_stop_reason(self):
        self.assertTrue(
            claude_command.is_refusal(
                "Haiku 5.5 can't help with this.\nLearn more: https://www.anthropic.com/legal/aup\nDetails: `[bio]`",
                None,
            )
        )
        self.assertTrue(claude_command.is_refusal("real-time-cyber-safeguards", None))
        self.assertTrue(claude_command.is_refusal("", {"stop_reason": "refusal"}))
        self.assertFalse(claude_command.is_refusal('{"result":"ok"}', {"stop_reason": "end_turn"}))


if __name__ == "__main__":
    unittest.main()
