#!/usr/bin/env python3
"""Export Finch MEME answers for the official MEME evaluator."""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import re
import subprocess
import sys
import tempfile
import time
from collections import Counter, defaultdict
from pathlib import Path
from types import SimpleNamespace
from typing import Any


DEFAULT_MEME_PUBLIC_DIR = Path("target/bench-data/MEME/MEME-public")
DEFAULT_MEME_ANSWER_MODEL = "gpt-4.1-mini"
DEFAULT_MEME_ANSWER_PROTOCOL = "official-unified-v1"
FORBIDDEN_READER_KEYS = {
    "answer",
    "expected_answer",
    "rubric",
    "gold",
    "gold_answer",
    "has_answer",
    "answer_session_ids",
    "memory_evidence",
    "forgetting_evidence",
    "evaluation_type",
    "task_type",
    "entity_values",
    "evidence_session_indices",
    "question_id",
    "task_label",
}
CASE_ID_RE = re.compile(r"^(?P<split>.*):episode_(?P<episode>[^:]+):(?P<block>before_questions|after_questions):(?P<index>\d+)$")
STATE_RULE_MARKERS = (
    "state-rule",
    "state_rule",
    "state capture",
    "statecapture",
)
PRE_FLIGHT_ERROR = (
    "official MEME preflight refused: state-rule run has no extractor artifacts; "
    "rerun prepare with --extractor-command ..."
)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Export Finch MEME reader outputs to the official MEME agent-output format."
    )
    sub = parser.add_subparsers(dest="command", required=True)

    export = sub.add_parser("export", help="write official MEME agent output JSON files")
    export.add_argument("--run-dir", required=True, type=Path)
    export.add_argument("--out-dir", required=True, type=Path)
    export.add_argument("--meme-public-dir", type=Path, default=default_meme_public_dir())
    export.add_argument("--setting", default="filler32k", choices=["filler32k", "filler128k", "nofiller"])
    export.add_argument("--mode", required=True)
    export.add_argument("--budget-tokens", type=int, default=None)
    export.add_argument("--agent-model", default=None)
    export.add_argument("--agent-type", default=None)
    export.add_argument("--max-episodes", type=int, default=None)
    export.add_argument("--max-questions-per-block", type=int, default=None)
    export.add_argument("--allow-missing", action="store_true")
    export.add_argument("--skip-reader-leak-check", action="store_true")
    export.add_argument(
        "--diagnostic-non-headline",
        action="store_true",
        help="allow smoke/non-default export and mark manifest as non-headline",
    )

    check = sub.add_parser("check-reader-requests", help="fail if saved Finch reader requests contain scoring fields")
    check.add_argument("--run-dir", required=True, type=Path)

    preflight = sub.add_parser("preflight", help="validate official MEME run for state-rule capture prerequisites")
    preflight.add_argument("--run-dir", required=True, type=Path)

    summary = sub.add_parser("summarize", help="summarize official MEME judge JSON outputs")
    summary.add_argument("--judge-dir", required=True, type=Path)
    summary.add_argument("--out", type=Path, default=None)

    judge = sub.add_parser("judge", help="run official MEME judge prompts via Claude CLI subscription")
    judge.add_argument("--agent-dir", required=True, type=Path)
    judge.add_argument("--out-dir", required=True, type=Path)
    judge.add_argument("--meme-public-dir", type=Path, default=default_meme_public_dir())
    judge.add_argument("--model", required=True)
    judge.add_argument("--effort", default="medium")
    judge.add_argument("--claude-bin", default="claude")
    judge.add_argument("--workers", type=int, default=4)
    judge.add_argument("--check-workers", type=int, default=4)
    judge.add_argument("--timeout-seconds", type=int, default=180)

    args = parser.parse_args()
    if args.command == "export":
        export_outputs(args)
    elif args.command == "check-reader-requests":
        check_reader_requests(args.run_dir)
    elif args.command == "preflight":
        preflight_official_run(args.run_dir)
    elif args.command == "summarize":
        summarize_judge_outputs(args.judge_dir, args.out)
    elif args.command == "judge":
        run_claude_cli_judge(args)
    return 0


def default_meme_public_dir() -> Path:
    return Path(os.environ.get("MEME_PUBLIC_DIR", DEFAULT_MEME_PUBLIC_DIR))


def iter_jsonl(path: Path):
    with path.open() as fh:
        for line_no, line in enumerate(fh, start=1):
            if line.strip():
                try:
                    yield line_no, json.loads(line)
                except json.JSONDecodeError as exc:
                    raise SystemExit(f"{path}:{line_no}: invalid JSON: {exc}") from exc


def read_json(path: Path) -> Any:
    try:
        with path.open() as fh:
            return json.load(fh)
    except FileNotFoundError as exc:
        raise SystemExit(f"missing file: {path}") from exc


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as fh:
        json.dump(value, fh, indent=2, ensure_ascii=False)
        fh.write("\n")


def check_reader_requests(run_dir: Path) -> None:
    path = run_dir / "answers" / "reader_requests.jsonl"
    violations: list[tuple[int, str]] = []
    rows = 0
    for line_no, row in iter_jsonl(path):
        rows += 1
        request = row.get("request", row)
        for key_path in forbidden_key_paths(request):
            violations.append((line_no, key_path))
            if len(violations) >= 20:
                break
        if len(violations) >= 20:
            break
    if violations:
        details = "\n".join(f"  line {line}: {path}" for line, path in violations)
        raise SystemExit(f"reader request leak check failed for {path}:\n{details}")
    print(f"reader request leak check passed: {rows} requests, no forbidden scoring keys")


def forbidden_key_paths(value: Any, prefix: str = "") -> list[str]:
    if isinstance(value, dict):
        out: list[str] = []
        for key, child in value.items():
            if key == "response_schema":
                continue
            path = f"{prefix}.{key}" if prefix else key
            if key in FORBIDDEN_READER_KEYS:
                out.append(path)
            out.extend(forbidden_key_paths(child, path))
        return out
    if isinstance(value, list):
        out = []
        for index, child in enumerate(value):
            path = f"{prefix}[{index}]"
            out.extend(forbidden_key_paths(child, path))
        return out
    return []


def export_outputs(args: argparse.Namespace) -> None:
    if not args.skip_reader_leak_check:
        check_reader_requests(args.run_dir)
    contract = validate_export_contract(args)

    answers = load_selected_rows(args.run_dir / "answers" / "reader_outputs.jsonl", args.mode, args.budget_tokens)
    contexts = load_selected_rows(args.run_dir / "packing" / "packed_contexts.jsonl", args.mode, args.budget_tokens)
    if not answers:
        raise SystemExit("no matching Finch reader outputs found")

    budget = args.budget_tokens
    if budget is None:
        budgets = sorted({row["budget_tokens"] for row in answers.values()})
        if len(budgets) != 1:
            raise SystemExit(f"--budget-tokens is required; found budgets {budgets}")
        budget = budgets[0]

    answer_models = answer_model_counts(answers.values())
    answer_protocols = answer_protocol_counts(answers.values())
    if not args.diagnostic_non_headline:
        validate_default_answer_models(answer_models)
        validate_default_answer_protocols(answer_protocols)
    agent_model = args.agent_model or infer_agent_model(answer_models)
    if (
        args.agent_model is not None
        and not args.diagnostic_non_headline
        and not args.agent_model.startswith(DEFAULT_MEME_ANSWER_MODEL)
    ):
        raise SystemExit(
            f"official MEME headline exports must use answer model "
            f"{DEFAULT_MEME_ANSWER_MODEL}; got --agent-model {args.agent_model!r}"
        )
    agent_type = args.agent_type or f"finch_{args.mode}"
    exported, missing = export_episode_files(args, answers, contexts, agent_type, agent_model, budget)

    if missing and not args.allow_missing:
        sample = "\n".join(f"  {item}" for item in missing[:20])
        raise SystemExit(
            f"missing {len(missing)} Finch answers for official MEME export:\n{sample}\n"
            "Use --allow-missing only for smoke slices."
        )

    manifest = {
        "source": "finch-memory",
        "source_run_dir": str(args.run_dir),
        "meme_public_dir": str(args.meme_public_dir),
        "setting": args.setting,
        "mode": args.mode,
        "budget_tokens": budget,
        "agent_type": agent_type,
        "agent_model": agent_model,
        "source_answer_models": dict(answer_models),
        "default_meme_answer_model": DEFAULT_MEME_ANSWER_MODEL,
        "source_answer_protocols": dict(answer_protocols),
        "default_meme_answer_protocol": DEFAULT_MEME_ANSWER_PROTOCOL,
        "headline_eligible": contract["headline_eligible"],
        "headline_contract": contract,
        "exported_files": [str(path) for path in exported],
        "missing_answers": missing,
    }
    write_json(args.out_dir / "finch_meme_official_export_manifest.json", manifest)
    print(f"exported {len(exported)} official MEME agent files to {args.out_dir}")
    if missing:
        print(f"warning: {len(missing)} questions were missing and omitted")


def export_episode_files(
    args: argparse.Namespace,
    answers: dict[tuple[str, int, str, int], dict[str, Any]],
    contexts: dict[tuple[str, int, str, int], dict[str, Any]],
    agent_type: str,
    agent_model: str,
    budget: int,
) -> tuple[list[Path], list[str]]:
    exported: list[Path] = []
    missing: list[str] = []
    for episode_path in official_episode_paths(args.meme_public_dir, args.setting):
        episode = read_json(episode_path)
        domain_prefix = domain_prefix_for_episode(episode)
        episode_num = int(episode["episode_id"])
        before, before_missing = exported_block(
            episode,
            domain_prefix,
            episode_num,
            "before_questions",
            answers,
            contexts,
            args.max_questions_per_block,
        )
        after, after_missing = exported_block(
            episode,
            domain_prefix,
            episode_num,
            "after_questions",
            answers,
            contexts,
            args.max_questions_per_block,
        )
        missing.extend(before_missing)
        missing.extend(after_missing)
        if not before and not after:
            continue
        output = official_agent_output(
            episode=episode,
            before_answers=before,
            after_answers=after,
            agent_type=agent_type,
            agent_model=agent_model,
            mode=args.mode,
            budget_tokens=budget,
            run_dir=args.run_dir,
        )
        model_tag = agent_model.replace("/", "-")
        out_path = args.out_dir / (
            f"agent_{domain_prefix}_{episode_num:03d}_{agent_type}_{model_tag}.json"
        )
        write_json(out_path, output)
        exported.append(out_path)
        if args.max_episodes is not None and len(exported) >= args.max_episodes:
            break
    return exported, missing


def load_selected_rows(path: Path, mode: str, budget_tokens: int | None) -> dict[tuple[str, int, str, int], dict[str, Any]]:
    rows: dict[tuple[str, int, str, int], dict[str, Any]] = {}
    for _, row in iter_jsonl(path):
        if row.get("benchmark") != "meme":
            continue
        if row.get("mode") != mode:
            continue
        if budget_tokens is not None and row.get("budget_tokens") != budget_tokens:
            continue
        key = key_from_case_id(row.get("case_id", ""))
        if key is not None:
            rows[key] = row
    return rows


def key_from_case_id(case_id: str) -> tuple[str, int, str, int] | None:
    match = CASE_ID_RE.match(case_id)
    if not match:
        return None
    split = match.group("split")
    episode_token = match.group("episode")
    domain_prefix: str | None = None
    number_token = episode_token
    if episode_token.startswith("pl_") or episode_token.startswith("sw_"):
        domain_prefix, number_token = episode_token.split("_", 1)
    elif split.endswith("_pl") or "_pl_" in split:
        domain_prefix = "pl"
    elif split.endswith("_sw") or "_sw_" in split:
        domain_prefix = "sw"
    if domain_prefix is None:
        return None
    try:
        episode_num = int(number_token)
        question_index = int(match.group("index"))
    except ValueError:
        return None
    return (domain_prefix, episode_num, match.group("block"), question_index)


def answer_model_counts(rows) -> Counter:
    models = Counter()
    for row in rows:
        raw = row.get("raw_response")
        if isinstance(raw, dict):
            model = raw.get("_openai_model")
            if isinstance(model, str) and model:
                models[model] += 1
                continue
        models["unknown"] += 1
    return models


def answer_protocol_counts(rows) -> Counter:
    protocols = Counter()
    for row in rows:
        raw = row.get("raw_response")
        if isinstance(raw, dict) and isinstance(raw.get("_meme_answer_protocol"), str):
            protocols[raw["_meme_answer_protocol"]] += 1
        else:
            protocols["unknown"] += 1
    return protocols


def validate_default_answer_models(models: Counter) -> None:
    bad = {
        model: count
        for model, count in models.items()
        if not model.startswith(DEFAULT_MEME_ANSWER_MODEL)
    }
    if bad:
        details = ", ".join(f"{model}: {count}" for model, count in sorted(bad.items()))
        raise SystemExit(
            f"official MEME headline exports must use answer model "
            f"{DEFAULT_MEME_ANSWER_MODEL}; non-default source answers: {details}. "
        )


def validate_default_answer_protocols(protocols: Counter) -> None:
    bad = {
        protocol: count
        for protocol, count in protocols.items()
        if protocol != DEFAULT_MEME_ANSWER_PROTOCOL
    }
    if bad:
        details = ", ".join(
            f"{protocol}: {count}" for protocol, count in sorted(bad.items())
        )
        raise SystemExit(
            f"official MEME headline exports must use answer protocol "
            f"{DEFAULT_MEME_ANSWER_PROTOCOL}; non-default source answers: {details}. "
        )


def validate_export_contract(args: argparse.Namespace) -> dict[str, Any]:
    config = read_json(args.run_dir / "config.json")
    validate_state_rule_extraction_artifacts_or_fail(args.run_dir, config)
    violations = headline_contract_violations(args, config)
    if violations and not args.diagnostic_non_headline:
        details = "\n".join(f"  - {item}" for item in violations)
        raise SystemExit(
            "official MEME headline export contract failed:\n"
            f"{details}\n"
            "Use --diagnostic-non-headline only for smoke/non-headline exports."
        )
    return {
        "headline_eligible": not args.diagnostic_non_headline,
        "diagnostic_non_headline": args.diagnostic_non_headline,
        "violations": violations,
    }


def validate_state_rule_extraction_artifacts_or_fail(run_dir: Path, config: dict[str, Any]) -> None:
    if not source_run_uses_state_rule_capture(run_dir, config):
        return

    retrieve_profile = ""
    retrieve_stage = run_dir / "stages" / "retrieve.json"
    if retrieve_stage.exists():
        details = read_json(retrieve_stage).get("details", {})
        if isinstance(details, dict):
            profile = details.get("extractor_profile")
            if isinstance(profile, str):
                retrieve_profile = profile

    extractor_command = config.get("extractor_command")
    if not extractor_command and not retrieve_profile:
        raise SystemExit(PRE_FLIGHT_ERROR)

    extraction_path = run_dir / "ingest" / "extractions.jsonl"
    if not extraction_path.exists():
        raise SystemExit(PRE_FLIGHT_ERROR)

    with extraction_path.open() as fh:
        extraction_rows = [line for line in fh if line.strip()]
    if not extraction_rows:
        raise SystemExit(PRE_FLIGHT_ERROR)

    if not has_state_rule_artifact_marker(run_dir / "ingest" / "extractions.jsonl", run_dir / "packing" / "packed_contexts.jsonl"):
        raise SystemExit(PRE_FLIGHT_ERROR)


def has_state_rule_artifact_marker(extractions_path: Path, packed_context_path: Path) -> bool:
    for _, row in iter_jsonl(extractions_path):
        generated = row.get("generated_record_type")
        if isinstance(generated, str) and generated in {"rule", "derived_claim"}:
            return True
    if packed_context_path.exists():
        for _, row in iter_jsonl(packed_context_path):
            body = str(row.get("context", {}).get("body", ""))
            if any(token in body for token in ("DerivedState", "UnsupportedState", "SetState", "CurrentState", "TombstoneState")):
                return True
    return False


def source_run_uses_state_rule_capture(run_dir: Path, config: dict[str, Any]) -> bool:
    if has_state_rule_marker(run_dir.name.lower()):
        return True
    if has_state_rule_marker(config.get("run_mechanism", "")):
        return True
    if has_state_rule_marker(config.get("mechanism", "")):
        return True

    manifest = run_dir / "manifest.json"
    if manifest.exists():
        try:
            manifest_json = read_json(manifest)
            if has_state_rule_marker(json.dumps(manifest_json)):
                return True
        except SystemExit:
            pass
    return False


def has_state_rule_marker(value: Any) -> bool:
    if not isinstance(value, str):
        return False
    text = value.lower()
    return any(marker in text for marker in STATE_RULE_MARKERS)


def preflight_official_run(run_dir: Path) -> None:
    validate_state_rule_extraction_artifacts_or_fail(run_dir, read_json(run_dir / "config.json"))
    print(f"official MEME preflight passed: {run_dir}")


def headline_contract_violations(args: argparse.Namespace, config: dict[str, Any]) -> list[str]:
    violations: list[str] = []
    if config.get("benchmark") != "meme":
        return violations
    if args.setting != "filler32k":
        violations.append(f"setting must be filler32k, got {args.setting!r}")
    if args.mode != "vector":
        violations.append(f"mode must be vector, got {args.mode!r}")
    if config.get("k") != 5:
        violations.append(f"source run k must be 5, got {config.get('k')!r}")
    if config.get("limit") is not None:
        violations.append(f"source run must be full 100 episodes, got limit={config.get('limit')!r}")
    if args.max_episodes is not None:
        violations.append("--max-episodes makes a smoke export, not a headline export")
    if args.max_questions_per_block is not None:
        violations.append("--max-questions-per-block makes a smoke export, not a headline export")
    if args.allow_missing:
        violations.append("--allow-missing makes an incomplete export, not a headline export")
    embedding_profile = config.get("embedding_profile")
    if embedding_profile != "imported-jsonl-v1":
        violations.append(f"embedding_profile must be imported-jsonl-v1, got {embedding_profile!r}")
    cache_path = config.get("embedding_cache_path")
    cache_model = detectable_embedding_cache_model(Path(cache_path)) if isinstance(cache_path, str) else None
    if cache_model is not None and cache_model != "text-embedding-3-small":
        violations.append(f"embedding cache model must be text-embedding-3-small, got {cache_model!r}")
    return violations


def detectable_embedding_cache_model(path: Path) -> str | None:
    try:
        with path.open() as fh:
            for line in fh:
                if not line.strip():
                    continue
                row = json.loads(line)
                for key in ("embedding_model", "model", "cache_model"):
                    model = row.get(key)
                    if isinstance(model, str) and model:
                        return model
    except (FileNotFoundError, OSError, json.JSONDecodeError):
        return None
    return None


def infer_agent_model(models: Counter) -> str:
    if len(models) == 1:
        return next(iter(models))
    if not models:
        return DEFAULT_MEME_ANSWER_MODEL
    details = ", ".join(f"{model}: {count}" for model, count in sorted(models.items()))
    raise SystemExit(f"--agent-model is required for mixed source answer models: {details}")


def official_episode_paths(meme_public_dir: Path, setting: str) -> list[Path]:
    paths: list[Path] = []
    for suffix in ["pl", "sw"]:
        directory = meme_public_dir / "code" / "data" / f"{setting}_{suffix}"
        paths.extend(sorted(directory.glob("episode_*.json")))
    if not paths:
        raise SystemExit(
            f"no official MEME episode files found under {meme_public_dir}/code/data/{setting}_pl|sw"
        )
    return paths


def domain_prefix_for_episode(episode: dict[str, Any]) -> str:
    domain = episode.get("domain")
    if domain == "personal_life":
        return "pl"
    if domain == "software_project":
        return "sw"
    raise SystemExit(f"unsupported MEME domain: {domain}")


def exported_block(
    episode: dict[str, Any],
    domain_prefix: str,
    episode_num: int,
    block_name: str,
    answers: dict[tuple[str, int, str, int], dict[str, Any]],
    contexts: dict[tuple[str, int, str, int], dict[str, Any]],
    max_questions: int | None,
) -> tuple[list[dict[str, Any]], list[str]]:
    block = episode.get(block_name, {})
    questions = block.get("questions", [])
    if max_questions is not None:
        questions = questions[:max_questions]
    exported = []
    missing = []
    for index, question in enumerate(questions):
        key = (domain_prefix, episode_num, block_name, index)
        answer = answers.get(key)
        if answer is None:
            missing.append(f"{domain_prefix}_{episode_num:03d}:{block_name}:{index}")
            continue
        context = contexts.get(key, {})
        row = dict(question)
        row["agent_answer"] = answer.get("answer", "")
        row["retrieved_context"] = retrieved_context_payload(context)
        row["answer_time_sec"] = round(float(answer.get("latency_ms", 0)) / 1000.0, 2)
        exported.append(row)
    return exported, missing


def retrieved_context_payload(context: dict[str, Any]) -> dict[str, Any]:
    compiled = context.get("context") if isinstance(context, dict) else None
    if not isinstance(compiled, dict):
        return {}
    return {
        "body": compiled.get("body", ""),
        "memory_ids": [
            item.get("id")
            for item in compiled.get("included", [])
            if isinstance(item, dict) and item.get("id")
        ],
    }


def official_agent_output(
    *,
    episode: dict[str, Any],
    before_answers: list[dict[str, Any]],
    after_answers: list[dict[str, Any]],
    agent_type: str,
    agent_model: str,
    mode: str,
    budget_tokens: int,
    run_dir: Path,
) -> dict[str, Any]:
    usage = aggregate_answer_usage(before_answers + after_answers)
    return {
        "episode_id": episode["episode_id"],
        "domain": episode["domain"],
        "root": episode.get("root", ""),
        "total_sessions_fed": episode.get("after_questions", {}).get("position_after_session", 0) + 1,
        "token_usage": usage,
        "memory_snapshots": {},
        "ingest_logs": [],
        "before_answers": before_answers,
        "after_answers": after_answers,
        "gold_facts": [],
        "config": {
            "agent_type": agent_type,
            "agent_model": agent_model,
            "mode": mode,
            "budget_tokens": budget_tokens,
            "source_run_dir": str(run_dir),
        },
        "budget": {"note": "Finch budget accounting is in the source run directory."},
    }


def aggregate_answer_usage(_answers: list[dict[str, Any]]) -> dict[str, int]:
    return {"input_tokens": 0, "output_tokens": 0}


def summarize_judge_outputs(judge_dir: Path, out_path: Path | None) -> None:
    files = sorted(judge_dir.glob("eval_*.json"))
    if not files:
        raise SystemExit(f"no official MEME judge JSON files found in {judge_dir}")
    task_counts: dict[str, Counter] = defaultdict(Counter)
    pass_types: dict[str, Counter] = defaultdict(Counter)
    total = Counter()
    usage = Counter()
    for path in files:
        result = read_json(path)
        judge_usage = result.get("judge_usage", {})
        usage["calls"] += int(judge_usage.get("calls", 0))
        usage["input_tokens"] += int(judge_usage.get("input_tokens", 0))
        usage["output_tokens"] += int(judge_usage.get("output_tokens", 0))
        for row in result.get("after_answers", []):
            task = task_base(row.get("task_type", ""))
            task_counts[task]["total"] += 1
            total["total"] += 1
            if row.get("u_pass"):
                task_counts[task]["pass"] += 1
                total["pass"] += 1
            if row.get("pass_type"):
                pass_types[task][row["pass_type"]] += 1
    summary = {
        "official_meme_evaluator": True,
        "judge_dir": str(judge_dir),
        "episodes": len(files),
        "overall": ratio_summary(total["pass"], total["total"]),
        "by_task": {
            task: {
                **ratio_summary(counts["pass"], counts["total"]),
                **({"pass_types": dict(pass_types[task])} if pass_types.get(task) else {}),
            }
            for task, counts in sorted(task_counts.items())
        },
        "judge_usage": dict(usage),
    }
    if out_path:
        write_json(out_path, summary)
    print_summary(summary)


def task_base(task_type: str) -> str:
    return task_type.split(" (", 1)[0]


def ratio_summary(passed: int, total: int) -> dict[str, Any]:
    return {
        "pass": passed,
        "total": total,
        "accuracy": (passed / total) if total else None,
    }


def print_summary(summary: dict[str, Any]) -> None:
    overall = summary["overall"]
    print(
        f"Official MEME overall: {overall['pass']}/{overall['total']} "
        f"= {format_accuracy(overall['accuracy'])}"
    )
    for task in ["Cas", "Abs", "Del", "Agg", "Tr", "ER"]:
        if task not in summary["by_task"]:
            continue
        row = summary["by_task"][task]
        name = {
            "Cas": "Cascade",
            "Abs": "Absence",
            "Del": "Deletion",
            "Agg": "Aggregation",
            "Tr": "Tracking",
            "ER": "Exact Recall",
        }.get(task, task)
        extra = ""
        if "pass_types" in row:
            extra = " " + json.dumps(row["pass_types"], sort_keys=True)
        print(
            f"  {name}: {row['pass']}/{row['total']} "
            f"= {format_accuracy(row['accuracy'])}{extra}"
        )
    usage = summary.get("judge_usage", {})
    print(
        "Judge usage: "
        f"{usage.get('calls', 0)} calls, "
        f"{usage.get('input_tokens', 0)} input tokens, "
        f"{usage.get('output_tokens', 0)} output tokens"
    )


def format_accuracy(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.4f}"


class ClaudeCliCompletions:
    def __init__(self, claude_bin: str, model: str, effort: str, timeout_seconds: int) -> None:
        self.claude_bin = claude_bin
        self.model = model
        self.effort = "high" if effort in ("xhigh", "max") else effort
        self.timeout_seconds = timeout_seconds

    def create(self, *, model: str, messages: list[dict[str, Any]], **kwargs: Any) -> Any:
        prompt = "\n\n".join(str(m.get("content", "")) for m in messages)
        env = {k: v for k, v in os.environ.items() if not k.startswith("CLAUDECODE")}
        env.pop("ANTHROPIC_API_KEY", None)
        cmd = [
            self.claude_bin,
            "-p",
            "--model",
            self.model,
            "--effort",
            self.effort,
            "--no-session-persistence",
            "--output-format",
            "json",
            "--system-prompt",
            "",
            "--tools",
            "",
            "--strict-mcp-config",
            "--setting-sources",
            "",
        ]
        last_err = None
        with tempfile.TemporaryDirectory(prefix="finch-meme-claude-judge-") as workdir:
            for attempt in range(5):
                try:
                    proc = subprocess.run(
                        cmd,
                        input=prompt,
                        text=True,
                        capture_output=True,
                        timeout=self.timeout_seconds,
                        check=False,
                        env=env,
                        cwd=workdir,
                    )
                except subprocess.TimeoutExpired:
                    last_err = f"claude judge timed out after {self.timeout_seconds}s"
                    continue
                try:
                    envelope = json.loads(proc.stdout)
                except json.JSONDecodeError:
                    envelope = None
                if (
                    proc.returncode == 0
                    and isinstance(envelope, dict)
                    and not envelope.get("is_error")
                    and isinstance(envelope.get("result"), str)
                    and envelope["result"].strip()
                ):
                    text = envelope["result"].strip()
                    if "{" in text and "}" in text:
                        text = text[text.index("{") : text.rindex("}") + 1]
                    usage = envelope.get("usage") or {}
                    return SimpleNamespace(
                        choices=[SimpleNamespace(message=SimpleNamespace(content=text))],
                        usage=SimpleNamespace(
                            prompt_tokens=int(usage.get("input_tokens") or 0),
                            completion_tokens=int(usage.get("output_tokens") or 0),
                        ),
                    )
                last_err = f"exit={proc.returncode} err={proc.stderr[-200:]!r} out={proc.stdout[-200:]!r}"
                time.sleep(min(10 * (attempt + 1), 30))
        raise RuntimeError(last_err or "claude judge failed")


def run_claude_cli_judge(args: argparse.Namespace) -> None:
    code_dir = (args.meme_public_dir / "code").resolve()
    if not (code_dir / "eval" / "judge.py").is_file():
        raise SystemExit(f"MEME eval/judge.py not found under {code_dir}")
    sys.path.insert(0, str(code_dir))
    from eval.judge import LLMJudge, judge_episode

    args.out_dir.mkdir(parents=True, exist_ok=True)
    files = sorted(
        p
        for p in args.agent_dir.iterdir()
        if p.name.startswith(("agent_", "golden_")) and p.suffix == ".json"
    )
    if not files:
        raise SystemExit(f"no agent output files found in {args.agent_dir}")

    judge_model_tag = args.model.replace("/", "-")

    def judge_one(fp: Path) -> dict[str, Any]:
        agent_output = json.loads(fp.read_text(encoding="utf-8"))
        ep_id = agent_output["episode_id"]
        domain = agent_output.get("domain", "unknown")
        domain_prefix = {"personal_life": "pl", "software_project": "sw"}.get(domain, domain)
        agent_cfg = agent_output.get("config", {})
        agent_type = agent_cfg.get("agent_type", "unknown")
        agent_model_tag = agent_cfg.get("agent_model", "unknown").replace("/", "-")
        out_path = args.out_dir / f"eval_{domain_prefix}_{ep_id:03d}_{agent_type}_{agent_model_tag}_{judge_model_tag}.json"
        if out_path.is_file():
            return json.loads(out_path.read_text(encoding="utf-8"))
        client = SimpleNamespace(
            chat=SimpleNamespace(
                completions=ClaudeCliCompletions(
                    args.claude_bin, args.model, args.effort, args.timeout_seconds
                )
            )
        )
        judge = LLMJudge(client, model=args.model)
        t0 = time.time()
        result = judge_episode(agent_output, judge, max_workers=args.check_workers)
        result["judge_config"] = {"judge_model": args.model, "judge_backend": "claude-cli"}
        result["judge_usage"] = {
            "calls": judge.total_calls,
            "input_tokens": judge.total_input_tokens,
            "output_tokens": judge.total_output_tokens,
        }
        tmp = out_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
        tmp.replace(out_path)
        totals = result["totals"]
        print(
            f"  Ep{ep_id:3d} ({time.time() - t0:.0f}s) | "
            f"before {totals['before_pass']}/{totals['before_total']}  "
            f"after {totals['after_pass']}/{totals['after_total']}",
            flush=True,
        )
        return result

    print(
        f"Judging {len(files)} MEME episodes via Claude CLI ({args.model}, effort={args.effort}, "
        f"workers={args.workers}, check_workers={args.check_workers})",
        flush=True,
    )
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
        futs = [pool.submit(judge_one, fp) for fp in files]
        for fut in concurrent.futures.as_completed(futs):
            fut.result()


if __name__ == "__main__":
    sys.exit(main())
