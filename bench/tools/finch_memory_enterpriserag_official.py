#!/usr/bin/env python3
from __future__ import annotations

import argparse
import importlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Iterator

DEFAULT_CODEX_MODEL = "gpt-5.4"
DEFAULT_CODEX_REASONING = "medium"
DEFAULT_CODEX_TIMEOUT_SECONDS = 600


def main() -> int:
    parser = argparse.ArgumentParser()
    subparsers = parser.add_subparsers(dest="command", required=True)
    export = subparsers.add_parser("export")
    export.add_argument("--run-dir", type=Path, required=True)
    export.add_argument("--out", type=Path, required=True)
    export.add_argument("--diagnostic-limit", type=int)
    judge = subparsers.add_parser(
        "judge",
        help="run the official EnterpriseRAG evaluator with a CLI LLM backend",
    )
    judge.add_argument("--benchmark-dir", type=Path, required=True)
    judge.add_argument("--answers", type=Path, required=True)
    judge.add_argument("--results", type=Path, required=True)
    judge.add_argument("--questions", type=Path)
    judge.add_argument("--updated-questions", type=Path)
    judge.add_argument("--model", default=DEFAULT_CODEX_MODEL)
    judge.add_argument(
        "--reasoning",
        choices=("low", "medium", "high", "xhigh", "max"),
        default=DEFAULT_CODEX_REASONING,
    )
    judge.add_argument("--parallelism", type=int, default=1)
    judge.add_argument("--question-id")
    judge.add_argument("--limit", type=int)
    judge.add_argument("--resume", action="store_true")
    judge.add_argument("--no-correction", action="store_true")
    judge.add_argument("--skip-citation-stripping", action="store_true")
    judge.add_argument("--codex-bin", default="codex")
    judge.add_argument("--backend", choices=("codex", "cursor", "openai", "claude"), default="codex")
    judge.add_argument("--service-tier", help="OpenAI backend only, for example flex")
    judge.add_argument("--cursor-bin", default="cursor-agent")
    judge.add_argument("--claude-bin", default="claude")
    judge.add_argument(
        "--timeout-seconds", type=int, default=DEFAULT_CODEX_TIMEOUT_SECONDS
    )
    args = parser.parse_args()
    if args.command == "export":
        export_answers(args.run_dir, args.out, args.diagnostic_limit)
    elif args.command == "judge":
        run_official_judge(args)
    return 0


def export_answers(run_dir: Path, output: Path, diagnostic_limit: int | None) -> None:
    source = run_dir / "answers" / "reader_outputs.jsonl"
    rows = []
    with source.open(encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            if not line.strip():
                continue
            row = json.loads(line)
            if row.get("benchmark") != "enterpriserag":
                raise SystemExit(f"{source}:{line_number}: expected enterpriserag row")
            raw = row.get("raw_response") or {}
            if raw.get("_finch_answer_protocol") != "enterpriserag-official-v1":
                raise SystemExit(
                    f"{source}:{line_number}: official answer protocol missing"
                )
            document_ids = raw.get("document_ids")
            if not isinstance(document_ids, list) or not all(
                isinstance(value, str) for value in document_ids
            ):
                raise SystemExit(f"{source}:{line_number}: document_ids missing")
            rows.append(
                {
                    "question_id": row.get("case_id"),
                    "answer": row.get("answer", ""),
                    "document_ids": document_ids,
                }
            )
    expected_rows = diagnostic_limit or 500
    if len(rows) != expected_rows:
        raise SystemExit(
            f"EnterpriseRAG export requires {expected_rows} answers, found {len(rows)}"
        )
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8") as file:
        for row in rows:
            file.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")))
            file.write("\n")
    print(f"wrote {len(rows)} official EnterpriseRAG answers to {output}")


class ClaudeLLM:
    def __init__(
        self,
        claude_bin: str,
        model: str,
        reasoning: str,
        timeout_seconds: int,
        usage_path: Path | None = None,
    ) -> None:
        self.claude_bin = claude_bin
        self.model = model
        self.effort = "high" if reasoning in ("xhigh", "max") else reasoning
        self.timeout_seconds = timeout_seconds
        self.usage_path = usage_path

    def generate(self, messages: list[object]) -> Iterator[str]:
        prompt = messages_to_prompt(messages)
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
            "--tools",
            "",
            "--strict-mcp-config",
            "--setting-sources",
            "",
        ]
        last_err = None
        with tempfile.TemporaryDirectory(prefix="finch-enterpriserag-claude-judge-") as workdir:
            for attempt in range(5):
                try:
                    completed = subprocess.run(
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
                    last_err = f"Claude judge timed out after {self.timeout_seconds}s"
                    continue
                try:
                    envelope = json.loads(completed.stdout)
                except json.JSONDecodeError:
                    envelope = None
                if (
                    completed.returncode == 0
                    and isinstance(envelope, dict)
                    and not envelope.get("is_error")
                    and isinstance(envelope.get("result"), str)
                    and envelope["result"].strip()
                ):
                    if self.usage_path is not None:
                        with self.usage_path.open("a", encoding="utf-8") as output:
                            output.write(
                                json.dumps(
                                    {
                                        "model": self.model,
                                        "usage": envelope.get("usage") or {},
                                    }
                                )
                                + "\n"
                            )
                    yield envelope["result"].strip()
                    return
                last_err = f"Claude judge exit={completed.returncode} err={completed.stderr[-200:]!r}"
        raise RuntimeError(last_err or "Claude judge failed")


class CodexLLM:
    def __init__(
        self,
        codex_bin: str,
        model: str,
        reasoning: str,
        timeout_seconds: int,
    ) -> None:
        self.codex_bin = codex_bin
        self.model = model
        self.reasoning = reasoning
        self.timeout_seconds = timeout_seconds

    def generate(self, messages: list[object]) -> Iterator[str]:
        prompt = messages_to_prompt(messages)
        with tempfile.TemporaryDirectory(
            prefix="finch-enterpriserag-judge-"
        ) as workdir:
            command = [
                self.codex_bin,
                "exec",
                "--json",
                "--ephemeral",
                "--sandbox",
                "read-only",
                "--skip-git-repo-check",
                "--ignore-user-config",
                "--ignore-rules",
                "--color",
                "never",
                "-C",
                workdir,
                "-m",
                self.model,
                "-c",
                f'model_reasoning_effort="{self.reasoning}"',
                "-",
            ]
            try:
                completed = subprocess.run(
                    command,
                    input=prompt,
                    text=True,
                    capture_output=True,
                    timeout=self.timeout_seconds,
                    check=False,
                )
            except subprocess.TimeoutExpired as error:
                raise RuntimeError(
                    f"Codex judge timed out after {self.timeout_seconds} seconds"
                ) from error
        if completed.returncode != 0:
            detail = last_nonempty_line(completed.stderr)
            suffix = f": {detail}" if detail else ""
            raise RuntimeError(
                f"Codex judge exited with status {completed.returncode}{suffix}"
            )
        response = codex_response_from_events(completed.stdout)
        if not response:
            raise RuntimeError("Codex judge returned an empty response")
        yield response


class CursorJudgeError(RuntimeError):
    """An adapter-generated error whose message contains no CLI output."""


class CursorLLM:
    def __init__(
        self,
        cursor_bin: str,
        model: str,
        reasoning: str,
        timeout_seconds: int,
        usage_path: Path | None = None,
    ) -> None:
        self.cursor_bin = cursor_bin
        self.model = f"{model}-{reasoning}"
        self.timeout_seconds = timeout_seconds
        self.usage_path = usage_path

    def generate(self, messages: list[object]) -> Iterator[str]:
        try:
            yield from self._generate(messages)
        except Exception as error:
            print(f"Cursor judge request failed ({type(error).__name__})", file=sys.stderr, flush=True)
            if self.usage_path is not None:
                with self.usage_path.open("a", encoding="utf-8") as output:
                    output.write(json.dumps({
                        "requested_model": self.model,
                        "error_type": type(error).__name__,
                        "reason": str(error) if isinstance(error, CursorJudgeError) else None,
                    }) + "\n")
            raise

    def _generate(self, messages: list[object]) -> Iterator[str]:
        with tempfile.TemporaryDirectory(prefix="finch-enterpriserag-judge-") as workdir:
            config_dir = Path(workdir) / ".cursor"
            config_dir.mkdir()
            (config_dir / "cli.json").write_text(json.dumps({
                "permissions": {
                    "allow": [],
                    "deny": ["Shell(*)", "Read(**)", "Read(/**)", "Write(**)",
                             "Write(/**)", "WebFetch(*)", "Mcp(*:*)"],
                },
            }), encoding="utf-8")
            try:
                completed = subprocess.run(
                    [self.cursor_bin, "--print", "--trust", "--mode", "ask",
                     "--sandbox", "enabled", "--output-format", "stream-json",
                     "--model", self.model, "--workspace", workdir],
                    input=messages_to_prompt(messages),
                    text=True,
                    capture_output=True,
                    timeout=self.timeout_seconds,
                    check=False,
                    cwd=workdir,
                )
            except subprocess.TimeoutExpired as error:
                raise CursorJudgeError("Cursor judge timed out") from error
        if completed.returncode != 0:
            raise CursorJudgeError(f"Cursor judge exited with status {completed.returncode}")
        result = None
        reported_model = None
        for line in completed.stdout.splitlines():
            if not line.strip():
                continue
            try:
                event = json.loads(line)
            except json.JSONDecodeError as error:
                raise CursorJudgeError("Cursor judge emitted invalid JSON events") from error
            if event.get("type") == "tool_call" or any(
                part.get("type") == "tool_use"
                for part in (event.get("message") or {}).get("content", [])
                if isinstance(part, dict)
            ):
                raise CursorJudgeError("Cursor judge attempted a forbidden tool action")
            if event.get("type") == "system" and event.get("subtype") == "init":
                reported_model = event.get("model")
            if event.get("type") == "result":
                result = event
        if self.usage_path is not None and result is not None:
            with self.usage_path.open("a", encoding="utf-8") as output:
                output.write(json.dumps({
                    "requested_model": self.model,
                    "reported_model": reported_model,
                    "usage": result.get("usage", {}),
                }) + "\n")
        if result is None or result.get("is_error") or result.get("subtype") != "success":
            raise CursorJudgeError("Cursor judge returned no successful result")
        response = result.get("result")
        if not isinstance(response, str) or not response.strip():
            raise CursorJudgeError("Cursor judge returned an empty response")
        yield response.strip()


def messages_to_prompt(messages: list[object]) -> str:
    normalized = []
    for message in messages:
        if isinstance(message, dict):
            role = message.get("role", "user")
            content = message.get("content", "")
        else:
            role = getattr(message, "role", "user")
            content = getattr(message, "content", "")
        normalized.append((str(role), str(content)))
    if len(normalized) == 1 and normalized[0][0] == "user":
        return normalized[0][1]
    return "\n\n".join(
        f"<{role}>\n{content}\n</{role}>" for role, content in normalized
    )


def audit_evaluator_failures(evaluator) -> list[str]:
    failures = []

    def wrap(name):
        original = getattr(evaluator, name)

        def evaluate(*args, **kwargs):
            try:
                result = original(*args, **kwargs)
                if name == "evaluate_answer_correctness" and result[0] is None:
                    raise RuntimeError("Correctness evaluation exhausted retries")
                return result
            except Exception:
                failures.append(name)
                print(f"Judge evaluation exhausted retries: {name}", file=sys.stderr, flush=True)
                raise

        setattr(evaluator, name, evaluate)

    for name in ("validate_single_fact", "evaluate_answer_correctness"):
        wrap(name)
    return failures


def last_nonempty_line(text: str) -> str:
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    return lines[-1][:500] if lines else ""


def codex_response_from_events(output: str) -> str:
    messages = []
    for line in output.splitlines():
        if not line.strip():
            continue
        try:
            event = json.loads(line)
        except json.JSONDecodeError as error:
            raise RuntimeError("Codex judge emitted invalid JSON events") from error
        if event.get("type") != "item.completed":
            continue
        item = event.get("item") or {}
        item_type = item.get("type")
        if item_type == "agent_message":
            messages.append(str(item.get("text", "")))
        elif item_type not in {"reasoning", "error"}:
            raise RuntimeError(
                f"Codex judge attempted a forbidden tool action: {item_type}"
            )
    return messages[-1].strip() if messages else ""


def run_official_judge(args: argparse.Namespace) -> None:
    benchmark_dir = args.benchmark_dir.resolve()
    answers = args.answers.resolve()
    results = args.results.resolve()
    questions = (args.questions or benchmark_dir / "questions.jsonl").resolve()
    updated_questions = (
        args.updated_questions or results.parent / "questions_updated.jsonl"
    ).resolve()
    validate_judge_inputs(args, benchmark_dir, answers, questions)
    results.parent.mkdir(parents=True, exist_ok=True)
    if args.backend == "openai":
        cli_bin = None
        install_openai_backend(benchmark_dir, args.model, args.reasoning, args.service_tier)
    else:
        cli_bin = logged_in_cli_bin(args)
        install_cli_backend(
            benchmark_dir=benchmark_dir,
            cli_bin=cli_bin,
            model=args.model,
            reasoning=args.reasoning,
            timeout_seconds=args.timeout_seconds,
            backend=args.backend,
            usage_path=results.parent / "judge_usage.jsonl",
        )
    run_official_evaluator(
        args,
        benchmark_dir,
        official_evaluator_args(args, answers, questions, results, updated_questions),
    )

    manifest = {
        "evaluator": "EnterpriseRAG-Bench metrics_based_eval",
        "evaluator_commit": git_revision(benchmark_dir),
        "backend": {
            "codex": "codex-exec",
            "cursor": "cursor-cli",
            "openai": "openai-api",
            "claude": "claude-cli",
        }[args.backend],
        "tool_actions": "rejected" if cli_bin else "none",
        f"{args.backend}_version": command_version(cli_bin) if cli_bin else openai_version(),
        "model": args.model,
        "reasoning": args.reasoning,
        "parallelism": args.parallelism,
        "answers": str(answers),
        "questions": str(questions),
        "results": str(results),
        "correction_flow": not args.no_correction,
        "citation_stripping": not args.skip_citation_stripping,
    }
    manifest_path = results.parent / f"{args.backend}_judge_manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(f"wrote {args.backend} judge manifest to {manifest_path}")


def validate_judge_inputs(
    args: argparse.Namespace, benchmark_dir: Path, answers: Path, questions: Path
) -> None:
    evaluator = (
        benchmark_dir
        / "src"
        / "scripts"
        / "answer_evaluation"
        / "metrics_based_eval.py"
    )
    if not evaluator.is_file():
        raise SystemExit(f"official EnterpriseRAG evaluator not found at {evaluator}")
    if not answers.is_file():
        raise SystemExit(f"EnterpriseRAG answers file not found: {answers}")
    if not questions.is_file():
        raise SystemExit(f"EnterpriseRAG questions file not found: {questions}")
    if args.parallelism < 1:
        raise SystemExit("--parallelism must be at least 1")
    if args.timeout_seconds < 1:
        raise SystemExit("--timeout-seconds must be at least 1")


def logged_in_cli_bin(args: argparse.Namespace) -> str:
    requested_bin = {
        "codex": args.codex_bin,
        "cursor": args.cursor_bin,
        "claude": args.claude_bin,
    }[args.backend]
    cli_bin = shutil.which(requested_bin)
    if cli_bin is None:
        raise SystemExit(f"Judge executable not found: {requested_bin}")
    if args.backend == "claude":
        return cli_bin
    login = subprocess.run(
        [cli_bin, "login", "status"] if args.backend == "codex" else [cli_bin, "status"],
        text=True,
        capture_output=True,
        check=False,
    )
    if login.returncode != 0:
        raise SystemExit(f"{args.backend} is not logged in; run `{requested_bin} login` first")
    return cli_bin


def official_evaluator_args(
    args: argparse.Namespace,
    answers: Path,
    questions: Path,
    results: Path,
    updated_questions: Path,
) -> list[str]:
    official_args = [
        "metrics_based_eval",
        "--answers-file",
        str(answers),
        "--questions-file",
        str(questions),
        "--results-file",
        str(results),
        "--updated-questions-file",
        str(updated_questions),
        "--parallelism",
        str(args.parallelism),
    ]
    if args.question_id:
        official_args.extend(("--question-id", args.question_id))
    if args.limit is not None:
        official_args.extend(("--limit", str(args.limit)))
    if args.resume:
        official_args.append("--resume")
    if args.no_correction:
        official_args.append("--no-correction")
    if args.skip_citation_stripping:
        official_args.append("--skip-citation-stripping")
    return official_args


def run_official_evaluator(
    args: argparse.Namespace, benchmark_dir: Path, official_args: list[str]
) -> None:
    previous_argv = sys.argv
    previous_cwd = Path.cwd()
    try:
        os.chdir(benchmark_dir)
        sys.argv = official_args
        metrics_based_eval = importlib.import_module(
            "src.scripts.answer_evaluation.metrics_based_eval"
        )
        failures = audit_evaluator_failures(metrics_based_eval) if args.backend in ("cursor", "openai", "claude") else []
        metrics_based_eval.main()
        if failures:
            raise SystemExit("Official judge rejected: evaluation calls exhausted retries")
    finally:
        sys.argv = previous_argv
        os.chdir(previous_cwd)


def install_cli_backend(
    benchmark_dir: Path,
    cli_bin: str,
    model: str,
    reasoning: str,
    timeout_seconds: int,
    backend: str,
    usage_path: Path,
) -> None:
    benchmark_path = str(benchmark_dir)
    if benchmark_path not in sys.path:
        sys.path.insert(0, benchmark_path)
    src_llm = importlib.import_module("src.llm")
    src_llm_factory = importlib.import_module("src.llm.factory")

    def get_cli_llm(*_args, **_kwargs) -> CodexLLM | CursorLLM | ClaudeLLM:
        if backend == "cursor":
            return CursorLLM(cli_bin, model, reasoning, timeout_seconds, usage_path)
        if backend == "claude":
            return ClaudeLLM(cli_bin, model, reasoning, timeout_seconds, usage_path)
        return CodexLLM(
            codex_bin=cli_bin,
            model=model,
            reasoning=reasoning,
            timeout_seconds=timeout_seconds,
        )

    setattr(src_llm, "get_llm", get_cli_llm)
    setattr(src_llm, "get_cheap_llm", get_cli_llm)
    setattr(src_llm_factory, "get_llm", get_cli_llm)
    setattr(src_llm_factory, "get_cheap_llm", get_cli_llm)


def install_openai_backend(
    benchmark_dir: Path, model: str, reasoning: str, service_tier: str | None = None
) -> None:
    """Point the official evaluator at the OpenAI API with one model and one reasoning effort."""
    benchmark_path = str(benchmark_dir)
    if benchmark_path not in sys.path:
        sys.path.insert(0, benchmark_path)
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from finch_memory_http import load_dotenv

    load_dotenv()
    os.environ["LLM_PROVIDER"] = "openai"
    os.environ.setdefault("LLM_API_KEY", os.environ.get("OPENAI_API_KEY", ""))
    os.environ["LLM_MODEL_NAME"] = model
    os.environ["CHEAP_LLM_MODEL_NAME"] = model
    src_llm = importlib.import_module("src.llm")
    src_llm_factory = importlib.import_module("src.llm.factory")
    original_get_llm = src_llm_factory.get_llm
    original_get_cheap_llm = src_llm_factory.get_cheap_llm

    def get_llm(*args, **kwargs):
        kwargs["reasoning_level"] = reasoning
        kwargs["model"] = model
        return original_get_llm(*args, **kwargs)

    def get_cheap_llm(*args, **kwargs):
        kwargs["reasoning_level"] = reasoning
        kwargs["model"] = model
        return original_get_cheap_llm(*args, **kwargs)

    for module in (src_llm, src_llm_factory):
        setattr(module, "get_llm", get_llm)
        setattr(module, "get_cheap_llm", get_cheap_llm)
    if service_tier:
        responses = importlib.import_module("openai.resources.responses").Responses
        create = responses.create

        def create_with_tier(self, *args, **kwargs):
            kwargs.setdefault("service_tier", service_tier)
            return create(self, *args, **kwargs)

        responses.create = create_with_tier


def openai_version() -> str | None:
    try:
        return importlib.import_module("openai").__version__
    except Exception:
        return None


def git_revision(path: Path) -> str | None:
    completed = subprocess.run(
        ["git", "-C", str(path), "rev-parse", "HEAD"],
        text=True,
        capture_output=True,
        check=False,
    )
    return (completed.stdout.strip() or None) if completed.returncode == 0 else None


def command_version(command: str) -> str | None:
    completed = subprocess.run(
        [command, "--version"], text=True, capture_output=True, check=False
    )
    return (completed.stdout.strip() or None) if completed.returncode == 0 else None


if __name__ == "__main__":
    raise SystemExit(main())
