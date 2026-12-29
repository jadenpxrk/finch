import json
import os
import stat
import sys
import tempfile
import unittest
from argparse import Namespace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import run_beam_finch_ask as beam
import run_finch_ask_eval as erag


class ResumeBehaviorTests(unittest.TestCase):
    def _write_fake_finch(self, path: Path, mode_file: Path) -> None:
        path.write_text(
            "#!/usr/bin/env python3\n"
            "import json, sys\n"
            f"mode = open({str(mode_file)!r}).read().strip()\n"
            "q = sys.argv[-1]\n"
            "if mode == 'billing_fail':\n"
            "    if q == 'Q1':\n"
            "        print(json.dumps({'answer': 'A1', 'document_ids': ['d1'], 'tool_calls': 1, 'usage': {'input_tokens': 10}}))\n"
            "        raise SystemExit(0)\n"
            "    if q == 'Q2':\n"
            "        print(json.dumps({'answer': 'fallback', 'document_ids': ['d2'], 'tool_calls': 1, 'synth_error': 'HTTP 400: credit balance is too low'}))\n"
            "        raise SystemExit(0)\n"
            "    sys.stderr.write('HTTP 400: Your credit balance is too low to access the Anthropic API')\n"
            "    raise SystemExit(1)\n"
            "print(json.dumps({'answer': f'OK-{q}', 'document_ids': ['d'], 'tool_calls': 2, 'usage': {'input_tokens': 5}}))\n",
            encoding="utf-8",
        )
        path.chmod(path.stat().st_mode | stat.S_IXUSR)

    def test_beam_answer_pauses_on_billing_and_resumes_cleanly(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            beam_dir = root / "beam"
            pq_dir = beam_dir / "chats" / "100K" / "1" / "probing_questions"
            pq_dir.mkdir(parents=True)
            pq = {cat: [] for cat in beam.CATEGORIES}
            pq["information_extraction"] = [
                {"question": "Q1", "rubric": ["r1"]},
                {"question": "Q2", "rubric": ["r2"]},
                {"question": "Q3", "rubric": ["r3"]},
            ]
            (pq_dir / "probing_questions.json").write_text(json.dumps(pq), encoding="utf-8")

            out_dir = root / "out"
            out_dir.mkdir()
            mode_file = root / "mode.txt"
            mode_file.write_text("billing_fail", encoding="utf-8")
            fake_bin = root / "fake_finch.py"
            self._write_fake_finch(fake_bin, mode_file)

            args = Namespace(
                beam_dir=beam_dir,
                tier="100K",
                out_dir=out_dir,
                start=0,
                end=None,
                finch_bin=fake_bin,
                postgres_url="postgres://unused",
                embed_script=root / "embed.py",
                embed_model="m",
                rerank_script=None,
                rerank_model="m",
                rerank_effort="low",
                model="haiku",
                effort="high",
                steps=5,
                verify=True,
                synth_model="sonnet",
                workers=1,
                result_filename="res.json",
            )

            rc1 = beam.cmd_answer(args)
            self.assertEqual(rc1, 2)
            trace_lines_1 = [
                json.loads(line)
                for line in (out_dir / "traces.jsonl").read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
            self.assertEqual([r["q_index"] for r in trace_lines_1], [0, 1])
            res1 = json.loads((out_dir / "results" / "100K" / "1" / "res.json").read_text(encoding="utf-8"))
            self.assertEqual([r["llm_response"] for r in res1["information_extraction"]], ["A1", "", ""])

            with (out_dir / "traces.jsonl").open("a", encoding="utf-8") as fh:
                fh.write('{"chat_id": "1", "truncated": ')

            mode_file.write_text("ok", encoding="utf-8")
            rc2 = beam.cmd_answer(args)
            self.assertEqual(rc2, 0)
            res2 = json.loads((out_dir / "results" / "100K" / "1" / "res.json").read_text(encoding="utf-8"))
            self.assertEqual(
                [r["llm_response"] for r in res2["information_extraction"]],
                ["A1", "OK-Q2", "OK-Q3"],
            )

    def test_fatal_error_detection_avoids_rate_limit_false_positives(self) -> None:
        self.assertTrue(beam.is_fatal_api_error("Your credit balance is too low"))
        self.assertTrue(beam.is_fatal_api_error("HTTP 401 Unauthorized"))
        self.assertTrue(erag.is_fatal_api_error("insufficient_quota"))
        self.assertFalse(beam.is_fatal_api_error("HTTP 429 Too Many Requests"))
        self.assertFalse(erag.is_fatal_api_error("HTTP 503 overloaded"))


if __name__ == "__main__":
    unittest.main()
