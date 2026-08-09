#!/usr/bin/env python3
"""Deterministic prompt checks for the official MEME answer reader. No model calls."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import finch_memory_meme_answer_official as reader  # noqa: E402


SUPPORT_STATES = ["supported", "unsupported", "deleted", "no_evidence"]
READ_VIEWS = ["current", "set", "timeline"]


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


class UniformPrompt(unittest.TestCase):
    def test_prompt_is_identical_for_every_support_state(self):
        baseline = reader.build_prompt(request([slot("slot_a", "supported")]))
        for state in SUPPORT_STATES:
            for view in READ_VIEWS:
                self.assertEqual(
                    reader.build_prompt(
                        request([slot("slot_a", state, view=view)], aggregate=state)
                    ),
                    baseline,
                    f"support state {state}/{view} selected a different prompt",
                )

    def test_prompt_is_identical_for_mixed_and_absent_contracts(self):
        baseline = reader.build_prompt(request([slot("slot_a", "supported")]))
        mixed = reader.build_prompt(
            request(
                [
                    slot("slot_ok", "supported"),
                    slot("slot_gone", "deleted"),
                    slot("slot_stale", "unsupported"),
                    slot("slot_absent", "no_evidence"),
                ],
                aggregate="deleted",
            )
        )
        empty_slots = reader.build_prompt(request([]))
        missing_contract = reader.build_prompt(
            {
                "question": "question text",
                "context": "### ResolvedAnswerState slot_a\ncurrent_value: value_a\n",
            }
        )
        self.assertEqual(mixed, baseline)
        self.assertEqual(empty_slots, baseline)
        self.assertEqual(missing_contract, baseline)

    def test_prompt_is_the_original_unified_prompt(self):
        prompt = reader.build_prompt(request([slot("slot_gone", "deleted")]))
        self.assertEqual(
            prompt,
            "Answer the user's question based ONLY on the context provided below.\n"
            "If the information is not in the context, say you don't have that "
            "information.\n"
            "Answer with ONLY the value. Do not explain or add context.\n"
            "\n"
            "Context:\n"
            "### ResolvedAnswerState slot_a\ncurrent_value: value_a\n\n"
            "\n"
            "Question: question text",
        )
        self.assertNotIn("citation", prompt.lower())
        self.assertNotIn("step by step", prompt.lower())

    def test_no_second_prompt_or_state_branch_remains(self):
        self.assertEqual(
            [name for name in dir(reader) if name.endswith("_ANSWER_PROMPT")],
            ["UNIFIED_ANSWER_PROMPT"],
            "the official reader must expose exactly one answer prompt",
        )
        self.assertFalse(hasattr(reader, "NEGATIVE_STATE_ANSWER_PROMPT"))
        self.assertFalse(hasattr(reader, "NEGATIVE_SUPPORT_STATES"))
        self.assertFalse(hasattr(reader, "render_support_contract"))


class RequestFieldsInPrompt(unittest.TestCase):
    def test_only_context_and_question_reach_the_prompt(self):
        prompt = reader.build_prompt(
            {
                "question": "¿quién es el responsable?",
                "context": "### Memory span_1\n担当者は山田です。\n",
                "support_contract": {
                    "state": "deleted",
                    "slots": [
                        slot("slot_es", "deleted", subject="proveedor", predicate="contacto")
                    ],
                },
                "memory_ids": ["span_1"],
                "system": "system text",
                "response_schema": {"answer": "string"},
            }
        )
        self.assertIn("¿quién es el responsable?", prompt)
        self.assertIn("担当者は山田です。", prompt)
        for absent in [
            "slot_es",
            "proveedor",
            "contacto",
            "support_state",
            "Answer-target state:",
            "read_view",
            "system text",
            "response_schema",
            "memory_ids",
        ]:
            self.assertNotIn(absent, prompt, f"prompt leaked {absent}")

    def test_context_and_question_are_inserted_verbatim(self):
        prompt = reader.build_prompt(
            {
                "question": "who owns {x}?",
                "context": "body {y}",
                "support_contract": {"slots": [slot("slot_x", "unsupported")]},
            }
        )
        self.assertIn("who owns {x}?", prompt)
        self.assertIn("body {y}", prompt)

    def test_hidden_scoring_fields_never_reach_the_prompt(self):
        prompt = reader.build_prompt(
            {
                "question": "question text",
                "context": "### Memory span_1\nvisible span text\n",
                "answer": "secret_answer",
                "task_type": "secret_task_type",
                "case_id": "secret_case_id",
                "entity_values": ["secret_entity_value"],
                "evidence_session_indices": [7],
                "eval_questions": [{"id": "secret_eval"}],
                "gold_event_ids": ["secret_gold_event"],
                "metadata": {"secret_metadata": True},
            }
        )
        for secret in [
            "secret_answer",
            "secret_task_type",
            "secret_case_id",
            "secret_entity_value",
            "secret_eval",
            "secret_gold_event",
            "secret_metadata",
            "entity_values",
            "evidence_session_indices",
            "task_type",
            "gold_event_ids",
        ]:
            self.assertNotIn(secret, prompt, f"prompt leaked {secret}")


class OfficialProtocol(unittest.TestCase):
    def test_official_protocol_marker_is_unchanged(self):
        self.assertEqual(reader.MEME_ANSWER_PROTOCOL, "official-unified-v1")

    def test_answer_model_is_still_mandated_by_this_script(self):
        self.assertEqual(reader.DEFAULT_MEME_ANSWER_MODEL, "gpt-4.1-mini")


if __name__ == "__main__":
    unittest.main()
