#!/usr/bin/env python3
import argparse
import json
import sys
import tempfile
from pathlib import Path


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("run_dirs", nargs="*", type=Path)
    parser.add_argument("--retrieval-run-dir", type=Path)
    parser.add_argument("--limit", type=int, default=20)
    parser.add_argument("--include-labels", action="store_true")
    parser.add_argument("--summary", action="store_true")
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        self_test()
        return 0
    if not args.run_dirs:
        parser.error("run_dir is required unless --self-test is used")
    if args.retrieval_run_dir is not None and len(args.run_dirs) != 1:
        parser.error("--retrieval-run-dir can only be used with one run_dir")

    if args.summary:
        for run_dir in args.run_dirs:
            retrieval_dir = args.retrieval_run_dir or run_dir
            for row in summarize_failures(run_dir, retrieval_dir):
                print(json.dumps(row, ensure_ascii=False))
        return 0
    if len(args.run_dirs) != 1:
        parser.error("detailed inspection accepts exactly one run_dir")
    run_dir = args.run_dirs[0]
    retrieval_dir = args.retrieval_run_dir or run_dir
    for row in inspect_failures(run_dir, retrieval_dir, args.limit, args.include_labels):
        print(json.dumps(row, ensure_ascii=False))
    return 0


def inspect_failures(run_dir: Path, retrieval_dir: Path, limit: int, include_labels: bool = False):
    contexts = {row_key(row): row for row in read_jsonl(run_dir / "packing/packed_contexts.jsonl")}
    answers = {row_key(row): row for row in read_jsonl(run_dir / "answers/reader_outputs.jsonl")}
    retrieval = {
        row_key(row): row for row in read_jsonl(retrieval_dir / "retrieval/retrieval_rows.jsonl")
    }

    emitted = 0
    for judgment in read_jsonl(run_dir / "judgments/judge_outputs.jsonl"):
        if judgment.get("correct") is True:
            continue
        key = row_key(judgment)
        retrieval_row = retrieval.get(key)
        if not retrieval_row or retrieval_row.get("retrieval", {}).get("recall_at_k", 0.0) <= 0.0:
            continue
        context = contexts.get(key)
        answer = answers.get(key)
        if not context or not answer:
            continue
        yield failure_row(judgment, retrieval_row, context, answer, include_labels)
        emitted += 1
        if limit and emitted >= limit:
            return


def failure_row(judgment, retrieval_row, context, answer, include_labels: bool):
    packed = context.get("context", {})
    row = {
        "benchmark": judgment.get("benchmark"),
        "mode": judgment.get("mode"),
        "budget_tokens": judgment.get("budget_tokens"),
        "question": context.get("question"),
        "context": packed.get("body"),
        "memory_ids": [item.get("id") for item in packed.get("included", [])],
        "model_answer": answer.get("answer"),
        "citations": answer.get("citations", []),
        "invalid_citations": answer.get("invalid_citations", []),
        "judgment": {
            "judge_answer": judgment.get("judge_answer"),
            "correct": judgment.get("correct"),
        },
        "retrieval": {
            "metrics": without_gold_keys(retrieval_row.get("retrieval", {})),
            "context_metrics": retrieval_row.get("context"),
        },
    }
    if include_labels:
        row["case_id"] = judgment.get("case_id")
        row["task_type"] = judgment.get("task_type")
        row["judgment"]["eval_question_id"] = judgment.get("eval_question_id")
        row["judgment"]["evaluation_type"] = judgment.get("evaluation_type")
        row["retrieval"]["evidence_span_count"] = retrieval_row.get("gold_span_count")
    return row


def summarize_failures(run_dir: Path, retrieval_dir: Path):
    answers = {row_key(row): row for row in read_jsonl(run_dir / "answers/reader_outputs.jsonl")}
    retrieval = {
        row_key(row): row for row in read_jsonl(retrieval_dir / "retrieval/retrieval_rows.jsonl")
    }
    buckets = {}
    for judgment in read_jsonl(run_dir / "judgments/judge_outputs.jsonl"):
        bucket_key = (
            judgment.get("benchmark"),
            judgment.get("mode"),
            judgment.get("budget_tokens"),
        )
        bucket = buckets.setdefault(
            bucket_key,
            {
                "benchmark": judgment.get("benchmark"),
                "mode": judgment.get("mode"),
                "budget_tokens": judgment.get("budget_tokens"),
                "rows": 0,
                "correct": 0,
                "wrong": 0,
                "wrong_with_recall": 0,
                "wrong_without_recall": 0,
                "wrong_with_invalid_citation": 0,
                "wrong_with_stale_context": 0,
                "wrong_with_truncated_context": 0,
                "_wrong_positive_context_sum": 0.0,
                "_wrong_negative_pass_sum": 0.0,
            },
        )
        bucket["rows"] += 1
        if judgment.get("correct") is True:
            bucket["correct"] += 1
            continue

        bucket["wrong"] += 1
        key = row_key(judgment)
        retrieval_row = retrieval.get(key, {})
        retrieval_metrics = retrieval_row.get("retrieval", {})
        context_metrics = retrieval_row.get("context", {})
        answer = answers.get(key, {})
        if retrieval_metrics.get("recall_at_k", 0.0) > 0.0:
            bucket["wrong_with_recall"] += 1
        else:
            bucket["wrong_without_recall"] += 1
        if answer.get("invalid_citations"):
            bucket["wrong_with_invalid_citation"] += 1
        if context_metrics.get("stale_context_hit_count", 0) > 0:
            bucket["wrong_with_stale_context"] += 1
        if context_metrics.get("truncated") is True:
            bucket["wrong_with_truncated_context"] += 1
        bucket["_wrong_positive_context_sum"] += float(
            context_metrics.get("positive_context_recall") or 0.0
        )
        bucket["_wrong_negative_pass_sum"] += float(
            context_metrics.get("negative_context_pass_rate") or 0.0
        )

    for bucket in sorted(buckets.values(), key=lambda row: (str(row["mode"]), row["budget_tokens"] or 0)):
        wrong = bucket["wrong"] or 1
        bucket["wrong_avg_positive_context_recall"] = (
            bucket.pop("_wrong_positive_context_sum") / wrong
        )
        bucket["wrong_avg_negative_context_pass_rate"] = (
            bucket.pop("_wrong_negative_pass_sum") / wrong
        )
        yield bucket


def row_key(row):
    return (
        row.get("benchmark"),
        row.get("case_id"),
        row.get("mode"),
        row.get("budget_tokens"),
    )


def read_jsonl(path: Path):
    if not path.exists():
        return []
    with path.open(encoding="utf-8") as file:
        return [json.loads(line) for line in file if line.strip()]


def without_gold_keys(data):
    return {key: value for key, value in data.items() if "gold" not in key}


def write_jsonl(path: Path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as file:
        for row in rows:
            file.write(json.dumps(row) + "\n")


def self_test():
    with tempfile.TemporaryDirectory() as tmp:
        run = Path(tmp)
        other = run / "other"
        key = {
            "benchmark": "demo",
            "case_id": "case_1",
            "mode": "hybrid",
            "budget_tokens": 64,
            "task_type": "demo_task",
        }
        write_jsonl(
            run / "retrieval/retrieval_rows.jsonl",
            [
                {
                    **key,
                    "gold_span_count": 1,
                    "retrieval": {"recall_at_k": 1.0},
                    "context": {"packed_tokens": 8},
                }
            ],
        )
        write_jsonl(
            run / "packing/packed_contexts.jsonl",
            [{**key, "question": "What changed?", "context": {"body": "ctx", "included": [{"id": "m1"}]}}],
        )
        write_jsonl(run / "answers/reader_outputs.jsonl", [{**key, "answer": "model", "citations": ["m1"]}])
        write_jsonl(
            run / "judgments/judge_outputs.jsonl",
            [{**key, "correct": False, "expected_answer": "SECRET", "judge_answer": "no"}],
        )
        rows = list(inspect_failures(run, run, 20))
        assert len(rows) == 1
        text = json.dumps(rows[0])
        assert "SECRET" not in text
        assert "gold" not in text.lower()
        assert "case_id" not in rows[0]
        assert "task_type" not in rows[0]
        assert "eval_question_id" not in rows[0]["judgment"]
        assert "evaluation_type" not in rows[0]["judgment"]
        assert rows[0]["context"] == "ctx"
        rows = list(inspect_failures(run, run, 20, include_labels=True))
        assert rows[0]["case_id"] == "case_1"
        summary = list(summarize_failures(run, run))
        assert len(summary) == 1
        assert summary[0]["benchmark"] == "demo"
        assert summary[0]["mode"] == "hybrid"
        assert summary[0]["rows"] == 1
        assert summary[0]["wrong_with_recall"] == 1
        text = json.dumps(summary[0])
        assert "SECRET" not in text
        assert "ctx" not in text
        assert "case_id" not in text
        assert "task_type" not in text
        assert "question" not in text
        assert "model" not in text
        write_jsonl(
            other / "retrieval/retrieval_rows.jsonl",
            [
                {
                    **key,
                    "benchmark": "demo2",
                    "gold_span_count": 1,
                    "retrieval": {"recall_at_k": 0.0},
                    "context": {"packed_tokens": 8},
                }
            ],
        )
        write_jsonl(other / "answers/reader_outputs.jsonl", [{**key, "benchmark": "demo2", "answer": "SECRET2"}])
        write_jsonl(
            other / "judgments/judge_outputs.jsonl",
            [{**key, "benchmark": "demo2", "correct": False, "expected_answer": "SECRET2"}],
        )
        combined = []
        for run_dir in (run, other):
            combined.extend(summarize_failures(run_dir, run_dir))
        assert len(combined) == 2
        text = json.dumps(combined)
        assert "SECRET2" not in text
        assert "case_id" not in text
        assert "task_type" not in text
        assert "question" not in text


if __name__ == "__main__":
    raise SystemExit(main())
