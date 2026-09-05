#!/usr/bin/env python3
"""End-to-end checks for the official MemoryStress scorer. No network."""

from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import finch_memorystress_official as tool  # noqa: E402

HARNESS_DIR = Path(__file__).resolve().parents[2] / "target/bench-data/memorystress/memorystress"

QUESTIONS = [
    {
        "question_id": "Q001",
        "question": "Which language was chosen?",
        "answer": "Python",
        "answer_detail": "Chosen in session S0083.",
        "question_type": "single_mention_recall",
        "phase_asked": 1,
        "age_sessions": 18,
        "cold_start": False,
        "target_fact_ids": ["F098"],
    },
    {
        "question_id": "Q002",
        "question": "Where does the user live now?",
        "answer": "Berlin",
        "answer_detail": "Moved in phase 3.",
        "question_type": "contradiction_resolution",
        "phase_asked": 3,
        "age_sessions": 400,
        "cold_start": True,
        "target_fact_ids": ["F200"],
    },
]

PACKED = [
    {"case_id": "Q001", "mode": "vector", "question": "Which language was chosen?",
     "context": {"body": "### CurrentState\nvalue: Python\n"}},
    {"case_id": "Q002", "mode": "vector", "question": "Where does the user live now?",
     "context": {"body": "### CurrentState\nvalue: Berlin\n"}},
    {"case_id": "Q001", "mode": "lexical", "question": "Which language was chosen?",
     "context": {"body": "wrong mode\n"}},
]


def write_fixture(root: Path) -> tuple[Path, Path]:
    dataset = root / "dataset.json"
    dataset.write_text(json.dumps({"questions": QUESTIONS}), encoding="utf-8")
    run_dir = root / "run"
    (run_dir / "packing").mkdir(parents=True)
    (run_dir / "packing" / "packed_contexts.jsonl").write_text(
        "\n".join(json.dumps(row) for row in PACKED) + "\n", encoding="utf-8"
    )
    return dataset, run_dir


def args(**kwargs):
    defaults = {
        "harness_dir": str(HARNESS_DIR),
        "model": "gpt-4o",
        "mode": "vector",
        "workers": 1,
        "resume": False,
        "allow_missing": False,
    }
    defaults.update(kwargs)
    return type("Args", (), defaults)()


class Fixture(unittest.TestCase):
    def setUp(self):
        self._tmp = TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.dataset, self.run_dir = write_fixture(self.root)
        self.out_dir = self.root / "out"
        tool.load_harness(HARNESS_DIR)
        self._real_call_llm = tool.call_llm
        self._real_grade = tool.grade_answer
        self.addCleanup(self._restore)
        self.addCleanup(self._tmp.cleanup)

    def _restore(self):
        tool.call_llm = self._real_call_llm
        tool.grade_answer = self._real_grade

    def read(self, name: str) -> list[dict]:
        return tool.read_jsonl(self.out_dir / name)


class Prompt(Fixture):
    def test_prompt_hides_gold_fields(self):
        prompt = tool.build_prompt(PACKED[0]["context"]["body"], QUESTIONS[0]["question"])
        self.assertIn("### CurrentState", prompt)
        self.assertIn("Which language was chosen?", prompt)
        for leak in ("Python", "Chosen in session S0083.", "single_mention_recall", "F098"):
            self.assertNotIn(leak, prompt.replace(PACKED[0]["context"]["body"], ""))

    def test_answer_prompts_carry_no_gold_fields(self):
        seen = []

        def fake(messages, model, max_tokens, api_key=None):
            seen.append(messages[0]["content"])
            return "some answer"

        tool.call_llm = fake
        tool.cmd_answer(args(run_dir=self.run_dir, dataset=self.dataset, out_dir=self.out_dir))
        self.assertEqual(len(seen), 2)
        for prompt in seen:
            for leak in ("answer_detail", "Moved in phase 3.", "contradiction_resolution", "F200"):
                self.assertNotIn(leak, prompt)


class AnswerAndGrade(Fixture):
    def test_answer_grade_end_to_end(self):
        tool.call_llm = lambda messages, model, max_tokens, api_key=None: (
            "Python" if "language" in messages[0]["content"] else "Munich"
        )
        graded_inputs = []

        def fake_grade(question, hypothesis, model="gpt-4o", api_key=None):
            graded_inputs.append((question, hypothesis))
            return question["answer"].lower() in hypothesis.lower(), 12

        tool.grade_answer = fake_grade

        common = dict(run_dir=self.run_dir, dataset=self.dataset, out_dir=self.out_dir)
        self.assertEqual(tool.cmd_answer(args(**common)), 0)
        answers = self.read("answers.jsonl")
        self.assertEqual([r["question_id"] for r in answers], ["Q001", "Q002"])
        self.assertEqual(answers[0]["answer"], "Python")
        self.assertEqual(answers[0]["correct_answer"], "Python")
        self.assertTrue(answers[0]["tokens_used"] > 0)

        self.assertEqual(tool.cmd_grade(args(out_dir=self.out_dir)), 0)
        graded = self.read("graded.jsonl")
        self.assertEqual([r["correct"] for r in graded], [True, False])
        self.assertEqual(graded_inputs[1][0]["question_type"], "contradiction_resolution")
        self.assertEqual(graded_inputs[1][0]["answer_detail"], "Moved in phase 3.")

    def test_missing_packed_row_is_an_error(self):
        tool.call_llm = lambda **kwargs: "x"
        code = tool.cmd_answer(
            args(run_dir=self.run_dir, dataset=self.dataset, out_dir=self.out_dir, mode="graph")
        )
        self.assertEqual(code, 1)
        self.assertFalse((self.out_dir / "answers.jsonl").exists())

    def test_allow_missing_skips(self):
        tool.call_llm = lambda **kwargs: "x"
        code = tool.cmd_answer(
            args(run_dir=self.run_dir, dataset=self.dataset, out_dir=self.out_dir,
                 mode="lexical", allow_missing=True)
        )
        self.assertEqual(code, 0)
        self.assertEqual([r["question_id"] for r in self.read("answers.jsonl")], ["Q001"])


class Resume(Fixture):
    def test_resume_skips_done_ids(self):
        calls = []

        def fake(messages, model, max_tokens, api_key=None):
            calls.append(messages[0]["content"])
            return "answer"

        tool.call_llm = fake
        common = dict(run_dir=self.run_dir, dataset=self.dataset, out_dir=self.out_dir)
        tool.cmd_answer(args(**common))
        self.assertEqual(len(calls), 2)
        tool.cmd_answer(args(resume=True, **common))
        self.assertEqual(len(calls), 2)
        self.assertEqual(len(self.read("answers.jsonl")), 2)

        graded = []
        tool.grade_answer = lambda q, h, model="gpt-4o", api_key=None: (graded.append(q), (True, 1))[1]
        tool.cmd_grade(args(out_dir=self.out_dir))
        self.assertEqual(len(graded), 2)
        tool.cmd_grade(args(out_dir=self.out_dir, resume=True))
        self.assertEqual(len(graded), 2)
        self.assertEqual(len(self.read("graded.jsonl")), 2)


class Report(Fixture):
    def test_report_totals(self):
        self.out_dir.mkdir(parents=True)
        rows = [
            {"question_id": "Q001", "question_type": "single_mention_recall", "phase_asked": 1,
             "age_sessions": 18, "cold_start": False, "answer": "Python", "correct": True},
            {"question_id": "Q002", "question_type": "contradiction_resolution", "phase_asked": 3,
             "age_sessions": 400, "cold_start": True, "answer": "Munich", "correct": False},
        ]
        (self.out_dir / "graded.jsonl").write_text(
            "\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8"
        )
        self.assertEqual(tool.cmd_report(args(out_dir=self.out_dir, dataset=self.dataset)), 0)

        metrics = json.loads((self.out_dir / "metrics.json").read_text(encoding="utf-8"))
        self.assertEqual(metrics["total_questions"], 2)
        self.assertEqual(metrics["total_correct"], 1)
        self.assertEqual(metrics["overall_accuracy"], 0.5)
        self.assertEqual(metrics["contradiction_total"], 1)
        self.assertEqual(metrics["contradiction_accuracy"], 0.0)
        self.assertEqual(metrics["cold_start_total"], 1)
        self.assertEqual(metrics["per_type"]["single_mention_recall"]["correct"], 1)
        self.assertEqual(metrics["recall_at_age"]["0-100"], 1.0)
        self.assertEqual(metrics["recall_at_age"]["100-500"], 0.0)

        summary = (self.out_dir / "summary.md").read_text(encoding="utf-8")
        self.assertIn("1/2 (50.0%)", summary)
        self.assertIn("Cost efficiency is omitted", summary)
        self.assertTrue((self.out_dir / "degradation_curve.json").exists())


if __name__ == "__main__":
    unittest.main()
