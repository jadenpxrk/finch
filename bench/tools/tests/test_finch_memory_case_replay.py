#!/usr/bin/env python3
"""Index and lookup checks for the case replay resolver, on small fixture runs. No model calls."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import finch_memory_case_replay as replay

CASE = "ds:ep1:before:0"
LATER = "ds:ep1:after:0"


def event(event_id, time_ms, text):
    return {"event_id": event_id, "session_id": "s", "actor": "user", "text": text, "event_time_ms": time_ms}


E1 = event("event_0000_0000", 1, "I moved to Lisbon.")
E2 = event("event_0001_0000", 2, "My cat is called Miso.")
E3 = event("event_0002_0000", 3, "Miso is now called Tofu.")


def claim(index, subject, predicate, event_id):
    return {"id": f"claim_{index}", "subject": subject, "predicate": predicate, "source_event_ids": [event_id]}


RESPONSE_A = {"claims": [claim(1, "user", "city", E1["event_id"])]}
RESPONSE_B = {"claims": [claim(1, "cat", "name", E2["event_id"])], "corrections": [{"target_subject": "cat", "target_predicate": "name", "operation": "replace"}]}
RESPONSE_C = {"claims": [claim(1, "cat", "name", E3["event_id"])]}


class Run:
    def __init__(self, root):
        self.root = Path(root)
        (self.root / "caches" / "llm").mkdir(parents=True)

    def cache(self, key, purpose, request, response, created_at_ms=0, error=None):
        doc = {"cache_key": key, "purpose": purpose, "request": request, "response": response, "created_at_ms": created_at_ms, "error": error}
        (self.root / "caches" / "llm" / f"{key}.json").write_text(json.dumps(doc))

    def jsonl(self, relative, rows):
        path = self.root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("".join(json.dumps(row) + "\n" for row in rows))


def identity_request(events, response):
    return {"phase": "extract_identity_records", "events": events, "claim_endpoints": replay.claim_endpoints(response)}


def binder_request(response, known_slots):
    candidates = [
        {"candidate_id": cid, "endpoint_kind": "claim", "subject": s, "predicate": p}
        for cid, s, p in replay.binding_candidates(response)
    ]
    return {"phase": "bind_slots", "candidates": candidates, "known_slots": known_slots}


def selector_request(question, slot_ids):
    return {"question": question, "question_time_ms": 10, "slots": [{"slot_id": s} for s in slot_ids]}


def fixture_run(root):
    run = Run(root)
    run.cache("ex_b", "extractor", {"phase": "extract_records", "events": [E2]}, RESPONSE_B, created_at_ms=1)
    run.cache("ex_a", "extractor", {"phase": "extract_records", "events": [E1]}, RESPONSE_A, created_at_ms=2)
    run.cache("ex_c", "extractor", {"phase": "extract_records", "events": [E3]}, RESPONSE_C, created_at_ms=3)
    run.cache("ex_unused", "extractor", {"phase": "extract_records", "events": [E1, E2]}, {"claims": []})
    run.cache("id_a", "identity-extractor", identity_request([E1], RESPONSE_A), {"entities": ["a"]})
    run.cache("id_b", "identity-extractor", identity_request([E2], RESPONSE_B), {"entities": ["b"]})
    run.cache("id_b_stale", "identity-extractor", identity_request([E2], RESPONSE_A), {"entities": ["stale"]})
    run.cache("bind_b", "slot-binder", binder_request(RESPONSE_B, ["slot_x"]), {"bindings": ["b"]})
    run.cache(
        "fix_b",
        "correction-target-resolver",
        {"phase": "resolve_correction_targets", "candidates": [{"candidate_id": "correction:0", "correction": {"operation": "replace"}, "evidence_events": [E2], "slot_candidates": [{"slot_id": "slot_x"}]}]},
        {"resolutions": []},
    )
    run.cache("failed", "identity-extractor", identity_request([E3], RESPONSE_C), None, error="timeout")
    run.cache("sel_case", "state_selector", selector_request("Where do I live?", ["slot_a", "slot_x"]), {"selections": [{"slot_id": "slot_a"}]})
    run.cache("sel_later", "state_selector", selector_request("Where do I live?", ["slot_b", "slot_x"]), {"selections": [{"slot_id": "slot_b"}]})
    run.cache("sel_two_1", "state_selector", selector_request("What is my cat called?", ["slot_c"]), {"selections": [{"slot_id": "slot_c"}]})
    run.cache("sel_two_2", "state_selector", selector_request("What is my cat called?", ["slot_c"]), {"selections": []})
    run.cache("reader_v", "reader", {"context": "v"}, {"answer": "Lisbon"})
    run.cache("reader_k", "reader", {"context": "k"}, {"answer": "Porto"})
    run.jsonl(
        "ingest/extractions.jsonl",
        [
            {"case_id": CASE, "cache_key": "ex_b"},
            {"case_id": CASE, "cache_key": "ex_a"},
            {"case_id": CASE, "cache_key": "ex_a"},
            {"case_id": LATER, "cache_key": "ex_c"},
        ],
    )
    run.jsonl(
        "packing/packed_contexts.jsonl",
        [
            {"case_id": CASE, "mode": "vector", "budget_tokens": 10, "question": "Where do I live?", "question_time_ms": 10, "slot_rankings": {"fused_top": ["slot_a"]}, "context": {"body": "Lisbon"}},
            {"case_id": CASE, "mode": "keyword", "budget_tokens": 10, "question": "Where do I live?", "question_time_ms": 10, "slot_rankings": {"fused_top": ["slot_a"]}, "context": {"body": "Lisbon"}},
            {"case_id": LATER, "mode": "vector", "budget_tokens": 10, "question": "Where do I live?", "question_time_ms": 10, "slot_rankings": {"fused_top": ["slot_b"]}, "context": {"body": "Porto"}},
            {"case_id": "ds:ep2:before:0", "mode": "vector", "budget_tokens": 10, "question": "What is my cat called?", "question_time_ms": 10, "slot_rankings": {"fused_top": ["slot_c"]}, "context": {"body": "Tofu"}},
        ],
    )
    run.jsonl(
        "answers/reader_outputs.jsonl",
        [{"case_id": CASE, "mode": "vector", "cache_key": "reader_v"}, {"case_id": CASE, "mode": "keyword", "cache_key": "reader_k"}],
    )
    run.jsonl(
        "retrieval/retrieval_rows.jsonl",
        [{"case_id": CASE, "task_type": "Ret"}, {"case_id": LATER, "task_type": "Upd"}, {"case_id": "ds:ep2:before:0", "task_type": "Upd"}],
    )
    return run


def names(index, case_id, phase, ordinal):
    return [Path(p).stem for p in index["calls"].get(replay.call_key(case_id, phase, ordinal), [])]


def env(case_id, phase, ordinal):
    return {"FINCH_BENCH_CASE_ID": case_id, "FINCH_BENCH_PHASE": phase, "FINCH_BENCH_CALL_ORDINAL": str(ordinal)}


class IndexTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.run = fixture_run(self.tmp.name)
        self.index = replay.build_index(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def test_extractor_calls_follow_event_order_within_a_case(self):
        self.assertEqual(names(self.index, CASE, "extractor", 0), ["ex_a"])
        self.assertEqual(names(self.index, CASE, "extractor", 1), ["ex_b"])
        self.assertEqual(names(self.index, LATER, "extractor", 0), ["ex_c"])
        self.assertEqual(names(self.index, CASE, "extractor", 2), [])

    def test_follow_up_calls_link_to_the_batch_they_were_built_from(self):
        self.assertEqual(names(self.index, CASE, "identity-extractor", 0), ["id_a"])
        self.assertEqual(names(self.index, CASE, "identity-extractor", 1), ["id_b"])
        self.assertEqual(names(self.index, CASE, "slot-binder", 0), ["bind_b"])
        self.assertEqual(names(self.index, CASE, "correction-target-resolver", 0), ["fix_b"])
        self.assertEqual(names(self.index, LATER, "identity-extractor", 0), [])

    def test_selector_cases_that_share_a_question_split_by_catalog(self):
        self.assertEqual(names(self.index, CASE, "state_selector", 0), ["sel_case"])
        self.assertEqual(names(self.index, LATER, "state_selector", 0), ["sel_later"])
        self.assertEqual(names(self.index, "ds:ep2:before:0", "state_selector", 0), ["sel_two_1", "sel_two_2"])

    def test_reader_calls_follow_answer_row_order(self):
        self.assertEqual(names(self.index, CASE, "reader", 0), ["reader_v"])
        self.assertEqual(names(self.index, CASE, "reader", 1), ["reader_k"])


class ResolveTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        fixture_run(self.tmp.name)
        self.index = replay.build_index(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def test_answers_with_the_cached_response_when_only_the_catalog_changed(self):
        request = {"phase": "extract_records", "events": [E2], "known_slots": [{"subject": "cat", "predicate": "name"}]}
        self.assertEqual(replay.resolve(self.index, request, env(CASE, "extractor", 1)), RESPONSE_B)
        request = binder_request(RESPONSE_B, ["slot_y", "slot_z"])
        self.assertEqual(replay.resolve(self.index, request, env(CASE, "slot-binder", 0)), {"bindings": ["b"]})
        request = selector_request("Where do I live?", ["slot_q"])
        self.assertEqual(
            replay.resolve(self.index, request, env(CASE, "state_selector", 0)),
            {"selections": [{"slot_id": "slot_a"}]},
        )

    def test_missing_call_fails(self):
        with self.assertRaisesRegex(replay.ReplayError, "no cached extractor call 5"):
            replay.resolve(self.index, {"events": [E1]}, env(CASE, "extractor", 5))

    def test_ambiguous_call_fails(self):
        with self.assertRaisesRegex(replay.ReplayError, "2 different cached responses"):
            replay.resolve(self.index, selector_request("What is my cat called?", []), env("ds:ep2:before:0", "state_selector", 0))

    def test_shared_position_resolves_to_the_exactly_matching_request(self):
        key = replay.call_key("ds:ep3:after:0", "state_selector", "0")
        paths = []
        for name, slots, answer in (("a", ["slot_a"], "A"), ("b", ["slot_b"], "B")):
            path = Path(self.tmp.name) / f"shared_{name}.json"
            path.write_text(json.dumps({"request": selector_request("Q?", slots), "response": {"pick": answer}}))
            paths.append(str(path))
        index = {"calls": {key: paths}}
        call = env("ds:ep3:after:0", "state_selector", 0)
        self.assertEqual(replay.resolve(index, selector_request("Q?", ["slot_b"]), call), {"pick": "B"})
        self.assertEqual(replay.resolve(index, selector_request("Q?", ["slot_b", "slot_c"]), call), {"pick": "B"})
        with self.assertRaisesRegex(replay.ReplayError, "2 different cached responses"):
            replay.resolve(index, selector_request("Q?", ["slot_c"]), call)

    def test_changed_question_fails(self):
        with self.assertRaisesRegex(replay.ReplayError, "asks something different"):
            replay.resolve(self.index, {"events": [E1]}, env(CASE, "extractor", 1))

    def test_unnamed_call_fails(self):
        with self.assertRaisesRegex(replay.ReplayError, "FINCH_BENCH_CALL_ORDINAL not set"):
            replay.resolve(self.index, {"events": [E1]}, {"FINCH_BENCH_CASE_ID": CASE, "FINCH_BENCH_PHASE": "extractor"})

    def test_answer_command_exits_non_zero_on_a_missing_call(self):
        index_path = Path(self.tmp.name) / "index.json"
        index_path.write_text(json.dumps(self.index))
        import io
        import os
        from unittest import mock

        with mock.patch.dict(os.environ, env(CASE, "extractor", 9)), mock.patch("sys.stdin", io.StringIO("{}")):
            self.assertEqual(replay.main(["resolver", "answer", str(index_path)]), 3)


class CompareAndArgsTest(unittest.TestCase):
    def test_compare_counts_identical_changed_and_missing_per_task_type(self):
        with tempfile.TemporaryDirectory() as source, tempfile.TemporaryDirectory() as new:
            fixture_run(source)
            run = Run(new)
            run.jsonl(
                "packing/packed_contexts.jsonl",
                [
                    {"case_id": CASE, "mode": "vector", "budget_tokens": 10, "context": {"body": "Lisbon"}},
                    {"case_id": CASE, "mode": "keyword", "budget_tokens": 10, "context": {"body": "Lisbon"}},
                    {"case_id": LATER, "mode": "vector", "budget_tokens": 10, "context": {"body": "Faro"}},
                ],
            )
            report = replay.compare(source, new)
        self.assertEqual(report["total"], {"identical": 2, "changed": 1, "missing": 1})
        self.assertEqual(report["by_task_type"]["Ret"]["identical"], 2)
        self.assertEqual(report["by_task_type"]["Upd"]["changed_case_ids"], [LATER])
        self.assertEqual(report["by_task_type"]["Upd"]["missing"], 1)

    def test_prepare_args_use_the_resolver_for_every_model_command(self):
        with tempfile.TemporaryDirectory() as source:
            config = {
                "benchmark": "meme", "input_path": "/data/x.json", "embedding_dim": 256, "budgets": [4096],
                "k": 5, "scan_limit": 1000, "embedding_cache_path": "/e.jsonl", "write_policy": "raw-only",
                "limit": None, "extractor_command": "paid", "state_selector_command": "paid", "lifecycle_repair": False,
            }
            Path(source, "config.json").write_text(json.dumps(config))
            args = replay.prepare_args(source, "resolve")
            self.assertNotIn("paid", args)
            self.assertEqual(args[args.index("--extractor-command") + 1], "resolve")
            self.assertEqual(args[args.index("--state-selector-command") + 1], "resolve")
            self.assertNotIn("--limit", args)
            Path(source, "config.json").write_text(json.dumps({**config, "rerank_command": "paid"}))
            with self.assertRaisesRegex(replay.ReplayError, "rerank_command"):
                replay.prepare_args(source, "resolve")


if __name__ == "__main__":
    unittest.main()
