#!/usr/bin/env python3
"""Deterministic prompt checks for the official MEME answer reader. No model calls."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import finch_memory_meme_answer_official as reader  # noqa: E402


def slot(
    slot_id: str,
    state: str,
    view: str = "current",
    subject: str = "project",
    predicate: str = "owner",
) -> dict[str, Any]:
    return {
        "slot_id": slot_id,
        "subject": subject,
        "predicate": predicate,
        "view": view,
        "state": state,
        "source_claim_ids": ["claim_1"],
        "source_span_ids": ["span_1"],
    }


def request(slots: list[dict[str, Any]], aggregate: str = "supported") -> dict[str, Any]:
    return {
        "question": "question text",
        "context": "### ResolvedAnswerState slot_a\ncurrent_value: value_a\n",
        "support_contract": {
            "state": aggregate,
            "source_claim_ids": ["claim_1"],
            "source_span_ids": ["span_1"],
            "slots": slots,
        },
    }


class SupportedTargets(unittest.TestCase):
    def test_supported_current_target_is_state_authoritative(self):
        prompt = reader.build_prompt(request([slot("slot_a", "supported")]))
        self.assertIn(
            "- slot_id: slot_a; slot: project / owner; read_view: current; "
            "support_state: supported",
            prompt,
        )
        self.assertIn("authoritative for each listed slot", prompt)
        self.assertIn("may supply additional, directly stated details", prompt)
        self.assertIn("never override a listed current value", prompt)
        self.assertIn(
            "supported with read_view current: answer from that slot's current_value", prompt
        )
        self.assertIn("from its members when the entry has members and no current_value", prompt)
        self.assertIn("question text", prompt)
        self.assertIn("### ResolvedAnswerState slot_a", prompt)

    def test_set_and_timeline_views_reach_the_prompt(self):
        prompt = reader.build_prompt(
            request(
                [
                    slot("slot_members", "supported", view="set"),
                    slot("slot_history", "supported", view="timeline"),
                ]
            )
        )
        self.assertIn("- slot_id: slot_members; slot: project / owner; read_view: set", prompt)
        self.assertIn(
            "- slot_id: slot_history; slot: project / owner; read_view: timeline", prompt
        )
        self.assertIn("supported with read_view set: answer from that slot's members", prompt)
        self.assertIn("supported with read_view timeline", prompt)

    def test_concise_answer_behavior_is_preserved(self):
        prompt = reader.build_prompt(request([slot("slot_a", "supported")]))
        self.assertIn("Answer with ONLY the value. Do not explain or add context.", prompt)
        self.assertNotIn("citation", prompt.lower())
        self.assertNotIn("step by step", prompt.lower())


class FailClosedTargets(unittest.TestCase):
    def test_lifecycle_states_render_per_slot_without_aggregate_collapse(self):
        slots = [
            slot("slot_ok", "supported"),
            slot("slot_gone", "deleted"),
            slot("slot_stale", "unsupported"),
            slot("slot_absent", "no_evidence"),
        ]
        contract = request(slots, aggregate="deleted")["support_contract"]
        rendered = reader.render_support_contract(contract)
        lines = rendered.splitlines()
        self.assertEqual(len(lines), len(slots))
        self.assertTrue(all(line.startswith("- slot_id: ") for line in lines))
        for state in ["supported", "deleted", "unsupported", "no_evidence"]:
            self.assertIn(f"support_state: {state}", rendered)

    def test_unsupported_deleted_and_no_evidence_instruct_refusal(self):
        prompt = reader.build_prompt(
            request([slot("slot_gone", "deleted"), slot("slot_absent", "no_evidence")])
        )
        self.assertIn(
            "unsupported, deleted, or no_evidence: that slot has no current value", prompt
        )
        self.assertIn("do not answer it from an older value", prompt)
        self.assertIn("say you don't have that information", prompt.lower())

class GenericContracts(unittest.TestCase):
    def test_prompt_without_answer_targets_answers_from_context(self):
        empty_slots = reader.build_prompt(
            {
                "question": "question text",
                "context": "### Memory span_1\nraw span text\n",
                "support_contract": {"state": "supported", "slots": []},
            }
        )
        self.assertIn("Answer-target state:\n- none", empty_slots)
        self.assertIn("When no answer-target\nslot is listed, answer from the context.", empty_slots)
        self.assertIn("### Memory span_1", empty_slots)
        missing_contract = reader.build_prompt({"question": "q", "context": "c"})
        self.assertIn("Answer-target state:\n- none", missing_contract)

    def test_slot_fields_are_copied_verbatim_in_any_language(self):
        rendered = reader.render_support_contract(
            {"slots": [slot("slot_es", "unsupported", subject="proveedor", predicate="contacto")]}
        )
        self.assertEqual(
            rendered,
            "- slot_id: slot_es; slot: proveedor / contacto; read_view: current; "
            "support_state: unsupported",
        )

    def test_missing_slot_fields_render_without_inventing_state(self):
        rendered = reader.render_support_contract(
            {"slots": [{"slot_id": "slot_bare", "view": "current", "state": "no_evidence"}]}
        )
        self.assertEqual(
            rendered,
            "- slot_id: slot_bare; slot:  / ; read_view: current; support_state: no_evidence",
        )

    def test_context_and_question_are_inserted_verbatim(self):
        prompt = reader.build_prompt(
            {"question": "who owns {x}?", "context": "body {y}", "support_contract": {}}
        )
        self.assertIn("who owns {x}?", prompt)
        self.assertIn("body {y}", prompt)

    def test_official_protocol_marker_is_unchanged(self):
        self.assertEqual(reader.MEME_ANSWER_PROTOCOL, "official-unified-v1")


if __name__ == "__main__":
    unittest.main()
