#!/usr/bin/env python3
"""Score a Finch MemoryStress run with the benchmark's own protocol.

Answers each question from Finch's packed context using the benchmark's own
RAG prompt and LLM client, grades with `memorystress.grader.grade_answer`, and
reports through `memorystress.metrics.MetricsEngine` / `report.generate_report`.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

DEFAULT_HARNESS_DIR = "target/bench-data/memorystress/memorystress"
DEFAULT_MODEL = "gpt-4o"

# Bound to the harness package by load_harness(); tests may pre-bind fakes.
call_llm = None
grade_answer = None
RAG_PROMPT = None
GradedQuestion = None
MetricsEngine = None
generate_report = None

_HARNESS_IMPORTS = {
    "call_llm": ("memorystress.llm", "call_llm"),
    "grade_answer": ("memorystress.grader", "grade_answer"),
    "RAG_PROMPT": ("memorystress.adapters.raw_context_adapter", "_RAG_PROMPT"),
    "GradedQuestion": ("memorystress.metrics", "GradedQuestion"),
    "MetricsEngine": ("memorystress.metrics", "MetricsEngine"),
    "generate_report": ("memorystress.report", "generate_report"),
}


def load_harness(harness_dir: str | Path) -> None:
    """Bind the harness symbols that are not already bound."""
    import importlib

    missing = [name for name in _HARNESS_IMPORTS if globals()[name] is None]
    if not missing:
        return
    path = str(Path(harness_dir).resolve())
    if path not in sys.path:
        sys.path.insert(0, path)
    for name in missing:
        module, attr = _HARNESS_IMPORTS[name]
        globals()[name] = getattr(importlib.import_module(module), attr)


def build_prompt(context_body: str, question: str) -> str:
    """The benchmark's own RAG prompt with Finch's packed context as the log block."""
    return RAG_PROMPT.format(sessions=context_body, question=question)


def load_questions(dataset: str | Path) -> list[dict[str, Any]]:
    data = json.loads(Path(dataset).read_text(encoding="utf-8"))
    return data["questions"] if isinstance(data, dict) else data


def load_packed(run_dir: str | Path, mode: str) -> dict[str, dict[str, Any]]:
    path = Path(run_dir) / "packing" / "packed_contexts.jsonl"
    packed: dict[str, dict[str, Any]] = {}
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            if mode and row.get("mode") != mode:
                continue
            packed[row["case_id"]] = row
    return packed


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    rows = []
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


class JsonlWriter:
    def __init__(self, path: Path, append: bool):
        path.parent.mkdir(parents=True, exist_ok=True)
        self._handle = open(path, "a" if append else "w", encoding="utf-8")
        self._lock = threading.Lock()

    def write(self, row: dict[str, Any]) -> None:
        with self._lock:
            self._handle.write(json.dumps(row, ensure_ascii=False) + "\n")
            self._handle.flush()

    def close(self) -> None:
        self._handle.close()


def _map(fn, items: list, workers: int) -> None:
    if workers <= 1:
        for item in items:
            fn(item)
        return
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for _ in pool.map(fn, items):
            pass


def cmd_answer(args: argparse.Namespace) -> int:
    load_harness(args.harness_dir)
    questions = load_questions(args.dataset)
    packed = load_packed(args.run_dir, args.mode)
    out_dir = Path(args.out_dir)
    answers_path = out_dir / "answers.jsonl"

    done = {row["question_id"] for row in read_jsonl(answers_path)} if args.resume else set()
    missing = [q["question_id"] for q in questions if q["question_id"] not in packed]
    if missing and not args.allow_missing:
        print(
            f"{len(missing)} question(s) have no packed context in mode "
            f"{args.mode!r} (first: {missing[:5]}); pass --allow-missing to skip",
            file=sys.stderr,
        )
        return 1

    pending = [
        q for q in questions
        if q["question_id"] not in done and q["question_id"] in packed
    ]
    writer = JsonlWriter(answers_path, append=args.resume)

    def answer_one(question: dict[str, Any]) -> None:
        body = packed[question["question_id"]]["context"]["body"]
        prompt = build_prompt(body, question["question"])
        try:
            text = call_llm(
                messages=[{"role": "user", "content": prompt}],
                model=args.model,
                max_tokens=512,
                api_key=os.environ.get("OPENAI_API_KEY"),
            )
        except Exception as err:  # match the harness adapter: a failure is a wrong answer
            text = f"[ERROR: {err}]"
        writer.write({
            "question_id": question["question_id"],
            "question": question["question"],
            "question_type": question.get("question_type", "fact_recall"),
            "phase_asked": question.get("phase_asked", 0),
            "age_sessions": question.get("age_sessions", 0),
            "cold_start": bool(question.get("cold_start", False)),
            "answer": text,
            "correct_answer": question.get("answer", ""),
            "answer_detail": question.get("answer_detail", ""),
            "tokens_used": len(prompt) // 4 + len(text) // 4,
        })

    try:
        _map(answer_one, pending, args.workers)
    finally:
        writer.close()
    print(f"answered {len(pending)} (skipped {len(done)} done, {len(missing)} missing) -> {answers_path}")
    return 0


def cmd_grade(args: argparse.Namespace) -> int:
    load_harness(args.harness_dir)
    out_dir = Path(args.out_dir)
    graded_path = out_dir / "graded.jsonl"
    answers = read_jsonl(out_dir / "answers.jsonl")
    done = {row["question_id"] for row in read_jsonl(graded_path)} if args.resume else set()
    pending = [row for row in answers if row["question_id"] not in done]
    writer = JsonlWriter(graded_path, append=args.resume)

    def grade_one(row: dict[str, Any]) -> None:
        correct, _tokens = grade_answer(
            {
                "question": row.get("question", ""),
                "answer": row.get("correct_answer", ""),
                "answer_detail": row.get("answer_detail", ""),
                "question_type": row.get("question_type", "fact_recall"),
            },
            row.get("answer", ""),
            model=args.model,
            api_key=os.environ.get("OPENAI_API_KEY"),
        )
        writer.write({**row, "correct": bool(correct)})

    try:
        _map(grade_one, pending, args.workers)
    finally:
        writer.close()
    print(f"graded {len(pending)} (skipped {len(done)} done) -> {graded_path}")
    return 0


def cmd_report(args: argparse.Namespace) -> int:
    load_harness(args.harness_dir)
    out_dir = Path(args.out_dir)
    graded_rows = read_jsonl(out_dir / "graded.jsonl")
    graded = [
        GradedQuestion(
            question_id=row["question_id"],
            question_type=row.get("question_type", "fact_recall"),
            phase_asked=row.get("phase_asked", 0),
            age_sessions=row.get("age_sessions", 0),
            correct=bool(row.get("correct")),
            hypothesis=row.get("answer", ""),
            cold_start=bool(row.get("cold_start", False)),
        )
        for row in graded_rows
    ]
    metrics = MetricsEngine().compute(graded)
    summary_path = generate_report(
        metrics,
        cost_tracker=None,
        adapter_name="finch",
        model=args.model,
        output_dir=out_dir,
    )
    dataset_total = len(load_questions(args.dataset))
    with open(summary_path, "a", encoding="utf-8") as handle:
        handle.write(
            "\n## Notes\n\n"
            f"- Graded {metrics.total_questions} of {dataset_total} dataset questions.\n"
            "- Cost efficiency is omitted: the Finch run is scored from pre-packed "
            "contexts, so no `CostTracker` covers ingest, and a stub (`None`) was "
            "passed to `generate_report`.\n"
        )

    print(
        f"overall {metrics.total_correct}/{dataset_total} "
        f"({metrics.total_correct / dataset_total:.1%})"
        if dataset_total
        else f"overall {metrics.total_correct}/0"
    )
    print(f"{'question_type':<26} {'correct':>7} {'total':>6} {'accuracy':>9}")
    for qtype in sorted(metrics.per_type):
        info = metrics.per_type[qtype]
        print(f"{qtype:<26} {info['correct']:>7} {info['total']:>6} {info['accuracy']:>8.1%}")
    print(f"wrote {out_dir / 'metrics.json'} and {summary_path}")
    return 0


def cmd_run(args: argparse.Namespace) -> int:
    return cmd_answer(args) or cmd_grade(args) or cmd_report(args)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Score a Finch MemoryStress run with the benchmark's own answer/grade/report protocol."
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    def common(sub: argparse.ArgumentParser) -> None:
        sub.add_argument("--out-dir", required=True)
        sub.add_argument("--harness-dir", default=DEFAULT_HARNESS_DIR)
        sub.add_argument("--model", default=DEFAULT_MODEL)

    def answering(sub: argparse.ArgumentParser) -> None:
        sub.add_argument("--run-dir", required=True)
        sub.add_argument("--dataset", required=True)
        sub.add_argument("--mode", default="vector")
        sub.add_argument("--allow-missing", action="store_true")

    answer = subparsers.add_parser("answer", help="answer packed contexts with the benchmark RAG prompt")
    common(answer)
    answering(answer)
    answer.add_argument("--workers", type=int, default=8)
    answer.add_argument("--resume", action="store_true")
    answer.set_defaults(func=cmd_answer)

    grade = subparsers.add_parser("grade", help="grade answers.jsonl with the benchmark grader")
    common(grade)
    grade.add_argument("--workers", type=int, default=8)
    grade.add_argument("--resume", action="store_true")
    grade.set_defaults(func=cmd_grade)

    report = subparsers.add_parser("report", help="compute metrics and write summary.md")
    common(report)
    report.add_argument("--dataset", required=True)
    report.set_defaults(func=cmd_report)

    run = subparsers.add_parser("run", help="answer, then grade, then report")
    common(run)
    answering(run)
    run.add_argument("--workers", type=int, default=8)
    run.add_argument("--resume", action="store_true")
    run.set_defaults(func=cmd_run)

    return parser


def load_dotenv(path: str = ".env") -> None:
    if not os.path.exists(path):
        return
    with open(path, encoding="utf-8") as file:
        for raw_line in file:
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, value = line.split("=", 1)
            key = key.strip()
            value = value.strip().strip("\"'")
            if key and key not in os.environ:
                os.environ[key] = value


def main(argv: list[str] | None = None) -> int:
    load_dotenv()
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
