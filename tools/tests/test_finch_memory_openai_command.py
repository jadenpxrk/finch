#!/usr/bin/env python3
"""Deterministic prompt and model-selection checks for the generic Finch command.

No model calls.
"""

from __future__ import annotations

import io
import json
import os
import sys
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import finch_memory_openai_command as command  # noqa: E402


class ModelSelection(unittest.TestCase):
    def test_explicit_model_wins(self):
        with mock.patch.dict(os.environ, {"FINCH_MEMORY_OPENAI_MODEL": "gpt-4.1-mini-2025-04-14"}):
            self.assertEqual(command.selected_model("gpt-4.1-mini"), "gpt-4.1-mini")

    def test_generic_environment_model_is_used_without_an_explicit_model(self):
        with mock.patch.dict(os.environ, {"FINCH_MEMORY_OPENAI_MODEL": "gpt-4.1-mini-2025-04-14"}):
            self.assertEqual(command.selected_model(None), "gpt-4.1-mini-2025-04-14")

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

    def test_binding_phase_selects_slots_for_extracted_claims_and_rules(self):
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


def slot_confirmation_request() -> dict:
    """Invented multilingual product request. No benchmark values or task labels."""
    return {
        "phase": "confirm_lifecycle_repair_slot",
        "candidates": [
            {
                "candidate_id": "claim:0",
                "record_type": "claim",
                "repair_slot": {
                    "slot_id": "slot_responsable",
                    "subject": "almacén",
                    "predicate": "persona responsable",
                    "current_value": "Suárez",
                    "current_state_text": "La persona responsable del almacén es Suárez.",
                },
                "record": {
                    "subject": "倉庫",
                    "predicate": "担当責任者",
                    "object_value": "山田",
                },
                "evidence_events": [
                    {
                        "event_id": "evento_parcial",
                        "session_id": "sesión_1",
                        "actor": "user",
                        "text": "倉庫の担当責任者は山田に変わりました。",
                        "event_time_ms": 30,
                    }
                ],
            }
        ],
    }


class LifecycleRepairSlotConfirmationPrompt(unittest.TestCase):
    def test_schema_exposes_one_accept_decision_per_candidate(self):
        schema = command.schema_for("extractor", slot_confirmation_request())
        self.assertEqual(sorted(schema["properties"]), ["decisions"])
        decision = schema["properties"]["decisions"]["items"]
        self.assertEqual(sorted(decision["properties"]), ["accepted", "candidate_id"])
        self.assertEqual(sorted(decision["required"]), ["accepted", "candidate_id"])
        self.assertFalse(decision["additionalProperties"])
        self.assertEqual(decision["properties"]["accepted"]["type"], "boolean")

    def test_prompt_carries_the_bound_slot_state_and_its_own_evidence(self):
        prompt = command.user_prompt("extractor", slot_confirmation_request())
        system_prompt = command.system_prompt("extractor", slot_confirmation_request())
        self.assertIn("claim:0", prompt)
        self.assertIn("repair_slot", prompt)
        self.assertIn("current_state_text", prompt)
        self.assertIn("La persona responsable del almacén es Suárez.", prompt)
        self.assertIn("倉庫の担当責任者は山田に変わりました。", prompt)
        self.assertIn("own repair_slot", prompt)
        self.assertIn("current_state_text", system_prompt)
        self.assertIn("authoritative slot description", system_prompt)

    def test_system_prompt_reasons_from_the_stored_slot_outward(self):
        system = command.system_prompt("extractor", slot_confirmation_request())
        self.assertIn("stored slot outward", system)
        self.assertIn("same stored attribute or relation", system)
        self.assertIn("different attribute", system)
        self.assertIn("Return one decision for every supplied candidate", system)

    def test_candidate_verification_and_slot_confirmation_are_distinct_gates(self):
        candidate_request = dict(slot_confirmation_request())
        candidate_request["phase"] = "verify_lifecycle_repair"
        self.assertEqual(
            command.schema_for("extractor", candidate_request),
            command.schema_for("extractor", slot_confirmation_request()),
        )
        candidate_system = command.system_prompt("extractor", candidate_request)
        slot_system = command.system_prompt("extractor", slot_confirmation_request())
        self.assertIn("exact repair slot", candidate_system)
        self.assertIn("stored slot outward", slot_system)
        self.assertNotEqual(candidate_system, slot_system)

    def test_grounded_recovery_requires_exact_quote_fields(self):
        request = dict(slot_confirmation_request())
        request["phase"] = "recover_lifecycle_repair_grounding"
        schema = command.schema_for("extractor", request)
        decision = schema["properties"]["decisions"]["items"]
        self.assertEqual(
            sorted(decision["required"]),
            [
                "candidate_id",
                "evidence_attribute_quote",
                "relationship",
                "stored_attribute_quote",
            ],
        )
        self.assertEqual(
            decision["properties"]["relationship"]["enum"],
            ["same_attribute", "cause_or_input", "unrelated_or_ambiguous"],
        )
        prompt = command.user_prompt("extractor", request)
        system = command.system_prompt("extractor", request)
        self.assertIn("current_state_text", prompt)
        self.assertIn("exact", system)
        self.assertIn("different languages or scripts", system)


def correction_target_request() -> dict:
    """Invented multilingual product request. No benchmark values or task labels."""
    return {
        "phase": "resolve_correction_targets",
        "candidates": [
            {
                "candidate_id": "correction:0",
                "correction": {
                    "operation": "tombstone",
                    "target_subject": "ユーザー",
                    "target_predicate": "勤務先",
                },
                "evidence_events": [
                    {
                        "event_id": "evento_borrado",
                        "session_id": "sesión_2",
                        "actor": "user",
                        "text": "勤務先の記録は削除してください。",
                        "event_time_ms": 40,
                    }
                ],
                "slot_candidates": [
                    {
                        "slot_id": "slot_empleador",
                        "subject": "usuaria",
                        "predicate": "empleador",
                        "entity_aliases": [],
                        "slot_aliases": [],
                        "temporal_state": [],
                    }
                ],
            }
        ],
    }


class CorrectionTargetResolverPrompt(unittest.TestCase):
    def test_schema_exposes_only_a_candidate_id_and_a_supplied_slot_id(self):
        schema = command.schema_for("extractor", correction_target_request())
        self.assertEqual(sorted(schema["properties"]), ["resolutions"])
        resolution = schema["properties"]["resolutions"]["items"]
        self.assertEqual(sorted(resolution["properties"]), ["candidate_id", "slot_id"])
        self.assertEqual(sorted(resolution["required"]), ["candidate_id", "slot_id"])
        self.assertFalse(resolution["additionalProperties"])
        for rewrite_field in (
            "operation",
            "target_subject",
            "target_predicate",
            "target_selector",
            "new_value",
            "reason",
            "source_event_ids",
        ):
            self.assertNotIn(rewrite_field, resolution["properties"])

    def test_schema_leaves_catalog_enforcement_to_finch(self):
        schema = command.schema_for("extractor", correction_target_request())
        resolution = schema["properties"]["resolutions"]["items"]
        self.assertNotIn("enum", resolution["properties"]["candidate_id"])
        self.assertNotIn("enum", resolution["properties"]["slot_id"])
        self.assertEqual(
            resolution["properties"]["slot_id"]["type"], ["string", "null"]
        )

    def test_prompt_carries_the_candidate_evidence_and_its_own_catalog(self):
        prompt = command.user_prompt("extractor", correction_target_request())
        self.assertIn("correction:0", prompt)
        self.assertIn("勤務先の記録は削除してください。", prompt)
        self.assertIn("slot_empleador", prompt)
        self.assertIn("slot_candidates", prompt)

    def test_system_prompt_forbids_rewrites_and_foreign_slots(self):
        system = command.system_prompt("extractor", correction_target_request())
        self.assertIn("never use another candidate's slot", system)
        self.assertIn("rewrite the correction", system)
        self.assertIn("Return null", system)


def sample_ontology() -> dict:
    """Invented schema. No benchmark predicates."""
    return {
        "entity_types": [
            {
                "name": "vendor",
                "predicates": [
                    {"name": "price", "value_type": "money", "aliases": ["cost", "rate"]},
                    {"name": "contact", "value_type": "scalar", "aliases": []},
                ],
            },
            {
                "name": "person",
                "predicates": [{"name": "team", "value_type": "scalar", "aliases": []}],
            },
        ],
        "structural_rules": [],
        "promote_open_after": 3,
    }


def ontology_extraction_request() -> dict:
    return {
        "phase": "extract_records",
        "events": [
            {
                "event_id": "evt_1",
                "session_id": "ses_1",
                "actor": "user",
                "text": "Nordwind hat den Preis erhöht.",
                "event_time_ms": 10,
            }
        ],
        "known_slots": [{"subject": "Nordwind", "predicate": "price"}],
        "ontology": sample_ontology(),
    }


class ExtractorSchemaContract(unittest.TestCase):
    def test_schema_without_an_ontology_is_byte_identical_to_the_stored_baseline(self):
        baseline = json.loads(
            (Path(__file__).resolve().parent / "extractor_schema_baseline.json").read_text(
                encoding="utf-8"
            )
        )
        self.assertEqual(
            command.schema_for("extractor", {"phase": "extract_records", "events": []}),
            baseline,
        )

    def test_ontology_schema_constrains_claims_and_rules(self):
        schema = command.schema_for("extractor", ontology_extraction_request())
        claim = schema["properties"]["claims"]["items"]["properties"]
        rule = schema["properties"]["rules"]["items"]["properties"]
        self.assertNotIn("other", claim["claim_kind"]["enum"])
        self.assertEqual(claim["entity_type"]["enum"], ["person", "vendor", None])
        self.assertEqual(
            claim["predicate"]["enum"], ["contact", "cost", "price", "rate", "team", None]
        )
        self.assertEqual(claim["open_predicate"]["type"], ["string", "null"])
        self.assertIn("entity_type", schema["properties"]["claims"]["items"]["required"])
        self.assertIn("open_predicate", schema["properties"]["claims"]["items"]["required"])
        self.assertEqual(
            rule["trigger_predicate"]["enum"], ["contact", "cost", "price", "rate", "team"]
        )
        self.assertEqual(rule["target_predicate"]["enum"], rule["trigger_predicate"]["enum"])
        self.assertEqual(rule["target_match"]["enum"], ["exact_slot"])
        self.assertEqual(rule["activation"]["enum"], ["on_change"])

    def test_ontology_prompts_carry_the_schema_table_and_its_rules(self):
        request = ontology_extraction_request()
        system = command.system_prompt("extractor", request)
        user = command.user_prompt("extractor", request)
        self.assertIn("open_predicate", system)
        self.assertIn("- vendor: contact:scalar; price:money (= cost, rate)", user)
        self.assertIn("Use only the entity types and predicates", user)


class OntologyPostValidation(unittest.TestCase):
    def response(self) -> dict:
        return {
            "claims": [
                {"id": "c1", "entity_type": "vendor", "predicate": "cost"},
                {"id": "c2", "entity_type": "vendor", "predicate": "team"},
            ],
            "rules": [
                {
                    "id": "r_catalog",
                    "trigger_claim_id": None,
                    "trigger_subject": "Nordwind",
                    "trigger_predicate": "price",
                },
                {
                    "id": "r_claim",
                    "trigger_claim_id": "c1",
                    "trigger_subject": "Nordwind",
                    "trigger_predicate": "price",
                },
                {
                    "id": "r_unbound",
                    "trigger_claim_id": "c_missing",
                    "trigger_subject": "Südwind",
                    "trigger_predicate": "contact",
                },
            ],
        }

    def test_aliases_map_and_out_of_type_claims_and_unbound_rules_drop(self):
        parsed = self.response()
        command.apply_ontology_post_validation(ontology_extraction_request(), parsed)
        self.assertEqual([claim["id"] for claim in parsed["claims"]], ["c1"])
        self.assertEqual(parsed["claims"][0]["predicate"], "price")
        self.assertEqual(parsed["_dropped_claims"], 1)
        self.assertEqual([rule["id"] for rule in parsed["rules"]], ["r_catalog", "r_claim"])
        self.assertEqual(parsed["_dropped_rules"], 1)
        self.assertEqual(parsed["_dropped_rule_records"][0]["id"], "r_unbound")

    def test_an_aliased_rule_endpoint_is_canonicalized_not_dropped(self):
        parsed = {
            "claims": [],
            "rules": [
                {
                    "id": "r_alias",
                    "trigger_claim_id": None,
                    "trigger_subject": "Nordwind",
                    "trigger_predicate": "cost",
                    "target_subject": "Nordwind",
                    "target_predicate": "rate",
                }
            ],
        }
        command.apply_ontology_post_validation(ontology_extraction_request(), parsed)
        self.assertEqual([rule["id"] for rule in parsed["rules"]], ["r_alias"])
        self.assertEqual(parsed["rules"][0]["trigger_predicate"], "price")
        self.assertEqual(parsed["rules"][0]["target_predicate"], "price")
        self.assertNotIn("_dropped_rules", parsed)

    def test_a_repair_phase_response_is_left_alone(self):
        parsed = self.response()
        untouched = json.loads(json.dumps(parsed))
        request = ontology_extraction_request()
        request["phase"] = "repair_dependency_rules"
        command.apply_ontology_post_validation(request, parsed)
        self.assertEqual(parsed, untouched)

    def test_a_request_without_an_ontology_is_left_alone(self):
        parsed = self.response()
        untouched = json.loads(json.dumps(parsed))
        command.apply_ontology_post_validation({"phase": "extract_records"}, parsed)
        self.assertEqual(parsed, untouched)


class TriagePurpose(unittest.TestCase):
    def run_main(self, argv: list[str], request: dict):
        captured: dict = {}

        def fake_structured_response(key, model, purpose, schema, system, user, *args, **kwargs):
            captured.update(
                model=model, purpose=purpose, schema=schema, system=system, user=user, kwargs=kwargs
            )
            return {"state_bearing": True, "reason": "states a durable role"}, {"model": model}

        with mock.patch.object(sys, "argv", argv), mock.patch.object(
            command, "structured_response", fake_structured_response
        ), mock.patch.object(sys, "stdin", io.StringIO(json.dumps(request))), mock.patch.dict(
            os.environ, {"OPENAI_API_KEY": "test-key"}
        ), mock.patch(
            "sys.stdout", new_callable=io.StringIO
        ) as stdout:
            code = command.main()
        return code, stdout.getvalue(), captured

    def test_triage_returns_a_state_bearing_decision(self):
        code, output, captured = self.run_main(
            ["cmd", "triage", "--model", "gpt-4.1-mini"],
            {"text": "Rina leitet jetzt das Lagerteam.", "source": "chat"},
        )
        self.assertEqual(code, 0)
        self.assertTrue(json.loads(output)["state_bearing"])
        self.assertEqual(captured["schema"], command.triage_schema())
        self.assertIn("durable fact", captured["system"])
        self.assertIn("Rina leitet jetzt das Lagerteam.", captured["user"])
        self.assertEqual(captured["kwargs"]["effort"], "low")

    def test_triage_rejects_a_model_outside_the_allowlist(self):
        code, _, captured = self.run_main(
            ["cmd", "triage", "--model", "gpt-4o"], {"text": "hi", "source": None}
        )
        self.assertEqual(code, 2)
        self.assertEqual(captured, {})


class ReasoningEffort(unittest.TestCase):
    def test_default_effort_is_medium(self):
        with mock.patch.dict(os.environ, {}, clear=True):
            self.assertEqual(
                command.reasoning_options("gpt-5.6-luna")["reasoning"]["effort"], "medium"
            )

    def test_environment_overrides_the_default_effort(self):
        with mock.patch.dict(os.environ, {"FINCH_MEMORY_OPENAI_REASONING_EFFORT": "high"}):
            self.assertEqual(
                command.reasoning_options("gpt-5.6-luna")["reasoning"]["effort"], "high"
            )

    def test_an_explicit_effort_ignores_the_environment(self):
        with mock.patch.dict(os.environ, {"FINCH_MEMORY_OPENAI_REASONING_EFFORT": "high"}):
            self.assertEqual(
                command.reasoning_options("gpt-5.6-luna", "low")["reasoning"]["effort"], "low"
            )

    def test_non_reasoning_models_carry_no_reasoning_options(self):
        self.assertEqual(command.reasoning_options("gpt-4.1-mini"), {})


if __name__ == "__main__":
    unittest.main()
