#!/usr/bin/env python3
"""Answer and grade a MemoryStress run's packed contexts.

usage: memorystress-eval.py <run-dir> [dataset.json]

gpt-4o answers every question with one prompt, adapted from the benchmark's own raw-context
adapter. The prompt never sees a question type or other label. gpt-4o then grades each answer
with the benchmark's type-aware grading prompts (memorystress/grader.py, copied here).
"""
from __future__ import annotations

import collections
import json
import os
import sys
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BENCH_DATA_DIR = Path(os.environ.get("FINCH_BENCH_DATA_DIR", ROOT / "target/keep/bench-data"))
DATA = BENCH_DATA_DIR / "MemoryStress/data/memorystress_v1.json"
MODEL = "gpt-4o"

ANSWER_PROMPT = """\
Below is memory context from past sessions. \
Answer the question based on this context. If the answer cannot be determined, say so.

When the same fact appears with different values, use the most recent value.

Memory context:

{context}

Question: {question}
Answer:"""

_BASE = """\
I will give you a question, a correct answer, and a response from a model. \
Please answer yes if the response contains the correct answer. Otherwise, answer no. \
If the response is equivalent to the correct answer or contains all the intermediate \
steps to get the correct answer, you should also answer yes. If the response only \
contains a subset of the information required by the answer, answer no.

Question: {question}
Correct Answer: {answer}
Model Response: {hypothesis}

Is the model response correct? Answer yes or no only."""

GRADE_PROMPTS = {
    "default": _BASE,
    "contradiction_resolution": """\
I will give you a question, a correct answer, and a response from a model. \
The correct answer reflects ALL updates to a fact, including any reverts. \
The most recent value is the ground truth.

Please answer yes if the response contains the correct (most recent) answer. \
If the response gives an outdated value or mixes old and new values incorrectly, \
answer no. If the response identifies the update history AND gives the correct \
current value, answer yes.

Question: {question}
Correct Answer: {answer}
Model Response: {hypothesis}

Is the model response correct? Answer yes or no only.""",
    "temporal_ordering": """\
I will give you a question, a correct answer, and a response from a model. \
Please answer yes if the response contains the correct answer. Otherwise, answer no. \
Do not penalize off-by-one errors for the number of days. If the question \
asks for the number of days/weeks/months, and the model makes off-by-one errors \
(e.g., predicting 19 days when the answer is 18), the model's response is still correct.

Question: {question}
Correct Answer: {answer}
Model Response: {hypothesis}

Is the model response correct? Answer yes or no only.""",
    "cross_agent_recall": """\
I will give you a question, a correct answer, and a response from a model. \
Please answer yes if the response contains the correct answer. Otherwise, answer no. \
The question asks about information from a different agent's sessions. The model \
should be able to recall cross-agent information if the memory system supports it.

Question: {question}
Correct Answer: {answer}
Model Response: {hypothesis}

Is the model response correct? Answer yes or no only.""",
    "cold_start_recall": """\
I will give you a question, a correct answer, and a response from a model. \
Please answer yes if the response contains the correct answer. Otherwise, answer no. \
The model was started fresh (cold start) but has access to an existing memory store. \
It should still be able to answer from persisted memories.

Question: {question}
Correct Answer: {answer}
Model Response: {hypothesis}

Is the model response correct? Answer yes or no only.""",
}


def chat(prompt: str, max_tokens: int) -> tuple[str, dict]:
    body = json.dumps({
        "model": MODEL,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 0,
    }).encode()
    request = urllib.request.Request(
        "https://api.openai.com/v1/chat/completions",
        data=body,
        headers={"Authorization": f"Bearer {os.environ['OPENAI_API_KEY']}", "Content-Type": "application/json"},
    )
    for attempt in range(6):
        try:
            with urllib.request.urlopen(request, timeout=120) as response:
                payload = json.loads(response.read())
            return payload["choices"][0]["message"]["content"].strip(), payload.get("usage", {})
        except Exception as error:
            if attempt == 5:
                raise
            print(f"retry {attempt + 1}: {error}", file=sys.stderr)
            import time
            time.sleep(2 ** attempt)
    raise AssertionError("unreachable")


def evaluate(question: dict, context: str) -> dict:
    hypothesis, answer_usage = chat(ANSWER_PROMPT.format(context=context, question=question["question"]), 512)
    truth = question["answer"]
    if question.get("answer_detail"):
        truth += f" (Context: {question['answer_detail']})"
    template = GRADE_PROMPTS.get(question["question_type"], GRADE_PROMPTS["default"])
    verdict, grade_usage = chat(template.format(question=question["question"], answer=truth, hypothesis=hypothesis), 10)
    return {
        "question_id": question["question_id"],
        "question_type": question["question_type"],
        "phase_asked": question["phase_asked"],
        "hypothesis": hypothesis,
        "correct": "yes" in verdict.lower(),
        "usage": [answer_usage, grade_usage],
    }


def main() -> int:
    run = Path(sys.argv[1])
    data = Path(sys.argv[2]) if len(sys.argv) > 2 else DATA
    questions = {q["question_id"]: q for q in json.load(open(data))["questions"]}
    contexts = {}
    for line in open(run / "packing" / "packed_contexts.jsonl"):
        row = json.loads(line)
        if row["mode"] == "vector":
            contexts[row["case_id"]] = row["context"]["body"]
    missing = sorted(set(questions) - set(contexts))
    if missing:
        print(f"missing packed contexts: {len(missing)}, first {missing[:5]}", file=sys.stderr)
        return 1
    with ThreadPoolExecutor(8) as pool:
        results = list(pool.map(lambda qid: evaluate(questions[qid], contexts[qid]), sorted(questions)))
    out = run / "memorystress-eval.jsonl"
    with open(out, "w") as f:
        for row in results:
            f.write(json.dumps(row) + "\n")
    correct = sum(r["correct"] for r in results)
    print(f"MemoryStress: {correct}/{len(results)} = {correct / len(results):.1%}")
    for key in ("question_type", "phase_asked"):
        groups = collections.defaultdict(list)
        for r in results:
            groups[r[key]].append(r["correct"])
        for name, hits in sorted(groups.items()):
            print(f"  {key} {name}: {sum(hits)}/{len(hits)}")
    tokens_in = sum(u.get("prompt_tokens", 0) for r in results for u in r["usage"])
    tokens_out = sum(u.get("completion_tokens", 0) for r in results for u in r["usage"])
    print(f"gpt-4o tokens: in {tokens_in:,} out {tokens_out:,} (${tokens_in * 2.5e-6 + tokens_out * 10e-6:.2f})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
