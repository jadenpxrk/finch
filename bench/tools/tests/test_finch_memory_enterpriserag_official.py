import importlib.util
import json
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest import mock

SCRIPT = Path(__file__).parents[1] / "finch_memory_enterpriserag_official.py"
SPEC = importlib.util.spec_from_file_location("enterpriserag_official", SCRIPT)
enterpriserag = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(enterpriserag)


class Message:
    def __init__(self, role, content):
        self.role = role
        self.content = content


class EnterpriseRagOfficialTests(unittest.TestCase):
    def test_evaluator_audit_preserves_valid_negative_judgments(self):
        evaluator = mock.Mock(
            validate_single_fact=mock.Mock(return_value=False),
            evaluate_answer_correctness=mock.Mock(return_value=(False, "Unsupported")),
        )
        failures = enterpriserag.audit_evaluator_failures(evaluator)
        self.assertFalse(evaluator.validate_single_fact("answer", "fact"))
        self.assertEqual(evaluator.evaluate_answer_correctness("question", "gold", "answer"), (False, "Unsupported"))
        self.assertEqual(failures, [])

    def test_evaluator_audit_detects_exhausted_retries_despite_swallowed_errors(self):
        evaluator = mock.Mock(
            validate_single_fact=mock.Mock(side_effect=RuntimeError("secret backend detail")),
            evaluate_answer_correctness=mock.Mock(return_value=(None, "")),
        )
        failures = enterpriserag.audit_evaluator_failures(evaluator)
        with mock.patch.object(enterpriserag.sys, "stderr") as stderr:
            for call in (evaluator.validate_single_fact, evaluator.evaluate_answer_correctness):
                try:
                    call()
                except Exception:
                    pass
        self.assertEqual(failures, ["validate_single_fact", "evaluate_answer_correctness"])
        self.assertIn("Judge evaluation exhausted retries", str(stderr.write.call_args_list))
        self.assertNotIn("secret", str(stderr.write.call_args_list))

    @mock.patch.object(enterpriserag.subprocess, "run")
    def test_cursor_passes_prompt_verbatim_denies_tools_and_records_only_usage(self, run):
        def complete(command, **kwargs):
            workspace = Path(kwargs["cwd"])
            permissions = json.loads((workspace / ".cursor/cli.json").read_text())["permissions"]
            self.assertEqual(permissions["allow"], [])
            for denied in ["Shell(*)", "Read(/**)", "Write(/**)", "WebFetch(*)", "Mcp(*:*)"]:
                self.assertIn(denied, permissions["deny"])
            self.assertEqual(command[command.index("--mode") + 1], "ask")
            self.assertEqual(command[command.index("--sandbox") + 1], "enabled")
            self.assertEqual(command[command.index("--model") + 1], "gpt-5.4-medium")
            self.assertEqual(kwargs["input"], "official prompt verbatim")
            self.assertEqual(kwargs["timeout"], 123)
            return subprocess.CompletedProcess(command, 0, "\n".join([
                json.dumps({"type": "system", "subtype": "init", "model": "GPT-5.4 272K Medium"}),
                json.dumps({"type": "result", "subtype": "success", "is_error": False,
                            "result": '{"aligned":"yes"}', "usage": {"inputTokens": 100}}),
            ]), "")

        run.side_effect = complete
        with tempfile.TemporaryDirectory() as directory:
            usage_path = Path(directory) / "usage.jsonl"
            llm = enterpriserag.CursorLLM("cursor-agent", "gpt-5.4", "medium", 123, usage_path)
            self.assertEqual(list(llm.generate([Message("user", "official prompt verbatim")])),
                             ['{"aligned":"yes"}'])
            usage = json.loads(usage_path.read_text())
            self.assertEqual(usage["usage"]["inputTokens"], 100)
            self.assertNotIn("official prompt", usage_path.read_text())
            self.assertNotIn("aligned", usage_path.read_text())

    @mock.patch.object(enterpriserag.subprocess, "run")
    def test_cursor_rejects_tool_calls_even_with_a_successful_final_result(self, run):
        result = {"type": "result", "subtype": "success", "is_error": False, "result": "yes"}
        for action in [
            {"type": "tool_call", "subtype": "started"},
            {"type": "assistant", "message": {"content": [{"type": "tool_use"}]}},
        ]:
            with self.subTest(action=action):
                run.return_value = subprocess.CompletedProcess([], 0, json.dumps(action) + "\n" + json.dumps(result), "")
                with self.assertRaisesRegex(RuntimeError, "forbidden tool action"):
                    list(enterpriserag.CursorLLM("cursor-agent", "gpt-5.4", "medium", 123).generate([]))

    @mock.patch.object(enterpriserag.subprocess, "run")
    def test_cursor_rejects_failed_or_incomplete_results(self, run):
        for returncode, output in [
            (1, '{"type":"result","subtype":"success","result":"partial"}'),
            (0, '{"type":"assistant","message":{"content":[{"type":"text","text":"partial"}]}}'),
            (0, '{"type":"result","subtype":"success","is_error":true,"result":"partial"}'),
            (0, '{"type":"result","subtype":"success","result":""}'),
            (0, 'not json'),
        ]:
            with self.subTest(returncode=returncode, output=output):
                run.return_value = subprocess.CompletedProcess([], returncode, output, "")
                with self.assertRaises(RuntimeError):
                    list(enterpriserag.CursorLLM("cursor-agent", "gpt-5.4", "medium", 123).generate([]))

    @mock.patch.object(enterpriserag.subprocess, "run")
    def test_cursor_records_failures_even_when_the_evaluator_swallows_them(self, run):
        for failure in (subprocess.TimeoutExpired("secret command", 123), OSError("secret detail"), RuntimeError("secret detail")):
            with self.subTest(failure=type(failure).__name__), tempfile.TemporaryDirectory() as directory:
                usage_path = Path(directory) / "usage.jsonl"
                run.side_effect = failure
                with mock.patch.object(enterpriserag.sys, "stderr") as stderr:
                    try:
                        list(enterpriserag.CursorLLM("cursor-agent", "gpt-5.4", "medium", 123, usage_path).generate([]))
                    except Exception:
                        pass
                record = json.loads(usage_path.read_text())
                self.assertIn("error_type", record)
                if isinstance(failure, subprocess.TimeoutExpired):
                    self.assertEqual(record["reason"], "Cursor judge timed out")
                else:
                    self.assertIsNone(record["reason"])
                self.assertNotIn("secret", usage_path.read_text())
                self.assertIn("Cursor judge request failed", str(stderr.write.call_args_list))
                self.assertNotIn("secret", str(stderr.write.call_args_list))

    def test_single_user_prompt_is_passed_to_codex_verbatim(self):
        prompt = "Judge this answer and return JSON only."
        self.assertEqual(
            enterpriserag.messages_to_prompt([Message("user", prompt)]), prompt
        )

    def test_multiple_roles_are_preserved(self):
        self.assertEqual(
            enterpriserag.messages_to_prompt(
                [Message("system", "rules"), Message("user", "question")]
            ),
            "<system>\nrules\n</system>\n\n<user>\nquestion\n</user>",
        )

    @mock.patch.object(enterpriserag.subprocess, "run")
    def test_codex_backend_is_ephemeral_read_only_and_uses_requested_model(self, run):
        run.return_value = subprocess.CompletedProcess(
            args=[],
            returncode=0,
            stdout=(
                '{"type":"thread.started","thread_id":"thread-1"}\n'
                '{"type":"item.completed","item":{"type":"agent_message",'
                '"text":"{\\"aligned\\":\\"yes\\"}"}}\n'
                '{"type":"turn.completed","usage":{"input_tokens":1}}\n'
            ),
            stderr="",
        )
        llm = enterpriserag.CodexLLM(
            codex_bin="codex",
            model="gpt-5.4",
            reasoning="medium",
            timeout_seconds=123,
        )

        self.assertEqual(
            list(llm.generate([Message("user", "official prompt")])),
            ['{"aligned":"yes"}'],
        )
        command = run.call_args.args[0]
        self.assertIn("--json", command)
        self.assertIn("--ephemeral", command)
        self.assertIn("read-only", command)
        self.assertIn("--ignore-rules", command)
        self.assertEqual(command[command.index("-m") + 1], "gpt-5.4")
        self.assertIn('model_reasoning_effort="medium"', command)
        self.assertEqual(run.call_args.kwargs["input"], "official prompt")
        self.assertEqual(run.call_args.kwargs["timeout"], 123)

    @mock.patch.object(enterpriserag.subprocess, "run")
    def test_codex_backend_does_not_return_failed_cli_output(self, run):
        run.return_value = subprocess.CompletedProcess(
            args=[], returncode=1, stdout="partial", stderr="authentication failed\n"
        )
        llm = enterpriserag.CodexLLM("codex", "gpt-5.4", "medium", 123)

        with self.assertRaisesRegex(RuntimeError, "authentication failed"):
            list(llm.generate([Message("user", "prompt")]))

    @mock.patch.object(enterpriserag.subprocess, "run")
    def test_codex_backend_rejects_tool_actions(self, run):
        run.return_value = subprocess.CompletedProcess(
            args=[],
            returncode=0,
            stdout=(
                '{"type":"item.completed","item":'
                '{"type":"command_execution","command":"ls"}}\n'
                '{"type":"item.completed","item":{"type":"agent_message",'
                '"text":"{\\"aligned\\":\\"yes\\"}"}}\n'
            ),
            stderr="",
        )
        llm = enterpriserag.CodexLLM("codex", "gpt-5.4", "medium", 123)

        with self.assertRaisesRegex(RuntimeError, "forbidden tool action"):
            list(llm.generate([Message("user", "prompt")]))


if __name__ == "__main__":
    unittest.main()
