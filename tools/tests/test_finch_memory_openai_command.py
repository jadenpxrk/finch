#!/usr/bin/env python3
"""Deterministic prompt and model-selection checks for the generic Finch command.

No model calls.
"""

from __future__ import annotations

import os
import sys
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import finch_memory_openai_command as command  # noqa: E402


class ModelSelection(unittest.TestCase):
    def test_explicit_model_wins(self):
        with mock.patch.dict(os.environ, {"FINCH_MEMORY_OPENAI_MODEL": "gpt-5.4-mini"}):
            self.assertEqual(command.selected_model("gpt-4.1-mini"), "gpt-4.1-mini")

    def test_generic_environment_model_is_used_without_an_explicit_model(self):
        with mock.patch.dict(os.environ, {"FINCH_MEMORY_OPENAI_MODEL": "gpt-5.4-mini"}):
            self.assertEqual(command.selected_model(None), "gpt-5.4-mini")

    def test_default_model_is_used_without_environment_or_argument(self):
        with mock.patch.dict(os.environ, {}, clear=True):
            self.assertEqual(command.selected_model(None), command.DEFAULT_OPENAI_MODEL)

    def test_no_benchmark_name_branch_selects_the_model(self):
        self.assertEqual(
            command.selected_model.__code__.co_varnames[
                : command.selected_model.__code__.co_argcount
            ],
            ("explicit_model",),
            "model selection must not read the purpose or the request",
        )
        self.assertFalse(hasattr(command, "DEFAULT_MEME_ANSWER_MODEL"))
        source = Path(command.__file__).read_text(encoding="utf-8")
        self.assertNotIn("FINCH_MEMORY_MEME_ANSWER_MODEL", source)


def lifecycle_repair_request() -> dict:
    """Invented multilingual product request. No benchmark values or task labels."""
    return {
        "phase": "repair_lifecycle_state",
        "events": [
            {
                "event_id": "evento_parcial",
                "session_id": "sesión_1",
                "actor": "user",
                "text": "倉庫の担当責任者は山田に変わりました。",
                "event_time_ms": 30,
            }
        ],
    }


class LifecycleRepairPrompt(unittest.TestCase):
    def test_repair_prompt_carries_the_visible_events_only(self):
        prompt = command.user_prompt("extractor", lifecycle_repair_request())
        self.assertIn("evento_parcial", prompt)
        self.assertIn("倉庫の担当責任者は山田に変わりました。", prompt)
        self.assertNotIn("slot_id", prompt)
        self.assertNotIn("Allowed event_id to slot_id pairs", prompt)
        self.assertNotIn("Repairable dependency trigger slots", prompt)

    def test_repair_system_prompt_describes_partial_capture_and_source_surfaces(self):
        system = command.system_prompt("extractor", lifecycle_repair_request())
        self.assertIn("only in part", system)
        self.assertIn("surfaces the event itself uses", system)
        self.assertIn("Do not emit slot identifiers", system)
        self.assertNotIn("event_slot_candidates", system)

    def test_repair_schema_stays_claims_and_corrections_only(self):
        schema = command.schema_for("extractor", lifecycle_repair_request())
        self.assertEqual(sorted(schema["properties"]), ["claims", "corrections"])

    def test_repair_schema_has_no_model_selectable_slot_identity(self):
        schema = command.schema_for("extractor", lifecycle_repair_request())
        claim = schema["properties"]["claims"]["items"]
        correction = schema["properties"]["corrections"]["items"]
        self.assertNotIn("slot_id", claim["properties"])
        self.assertNotIn("target_slot_id", correction["properties"])
        for surface in ("subject", "predicate"):
            self.assertEqual(claim["properties"][surface], {"type": "string"})
            self.assertIn(surface, claim["required"])
        for surface in ("target_subject", "target_predicate"):
            self.assertEqual(correction["properties"][surface], {"type": "string"})
            self.assertIn(surface, correction["required"])

    def test_binding_phase_is_the_only_slot_selecting_extractor_phase(self):
        binder = {
            "phase": "bind_slots",
            "candidates": [
                {
                    "candidate_id": "claim:0",
                    "endpoint_kind": "claim",
                    "subject": "倉庫",
                    "predicate": "担当責任者",
                }
            ],
            "known_slots": [
                {
                    "slot_id": "slot_responsable",
                    "subject": "almacén",
                    "predicate": "persona responsable",
                }
            ],
        }
        schema = command.schema_for("extractor", binder)
        self.assertEqual(sorted(schema["properties"]), ["bindings"])
        self.assertIn("slot_responsable", command.user_prompt("extractor", binder))

    def test_verifier_prompt_names_the_exact_repair_slot(self):
        request = {
            "phase": "verify_lifecycle_repair",
            "candidates": [
                {
                    "candidate_id": "claim:0",
                    "record_type": "claim",
                    "record": {"slot_id": "slot_responsable"},
                    "repair_slot": {"slot_id": "slot_responsable"},
                    "evidence_events": [{"event_id": "evento_parcial"}],
                }
            ],
        }
        self.assertIn("repair_slot", command.user_prompt("extractor", request))
        self.assertIn("repair slot", command.system_prompt("extractor", request))


if __name__ == "__main__":
    unittest.main()
