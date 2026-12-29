#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Any

from finch_memory_http import load_dotenv, text_chat_completion as chat_completion


DEFAULT_MEME_ANSWER_MODEL = "gpt-4.1-mini"
MEME_ANSWER_PROTOCOL = "official-unified-v1"
UNIFIED_ANSWER_PROMPT = """Answer the user's question based ONLY on the context provided below.

RULES:
1. Blocks headed "### ResolvedAnswerState" are authoritative maintained state. Trust them over raw conversation excerpts.
2. If the relevant state block shows support_state deleted or unsupported, or answer_disposition refuse, say you don't have that information.
3. If the state block has a current_value and authoritative_current_value is true, answer with exactly that value.
4. If the question asks to list or count things, use the members list and any SlotHistory/SetState blocks; enumerate every distinct item and, for counts, state the total.
5. If raw excerpts conflict with each other, prefer the most recent; if they conflict with an authoritative state block, prefer the state block.
6. If the information is not in the context, say you don't have that information.
Answer with ONLY the value. Do not explain or add context.

Context:
{context}

Question: {question}"""


def main() -> int:
    load_dotenv()
    parser = argparse.ArgumentParser(
        description="Answer Finch MEME packed contexts with a DIAGNOSTIC tuned answer prompt (non-official)."
    )
    parser.add_argument("--model", default=os.getenv("FINCH_MEMORY_MEME_ANSWER_MODEL", DEFAULT_MEME_ANSWER_MODEL))
    args = parser.parse_args()
    if not args.model.startswith(DEFAULT_MEME_ANSWER_MODEL):
        print(f"MEME official answers must use {DEFAULT_MEME_ANSWER_MODEL}", file=sys.stderr)
        return 2
    key = os.getenv("OPENAI_API_KEY")
    if not key:
        print("OPENAI_API_KEY is required", file=sys.stderr)
        return 2

    request = json.load(sys.stdin)
    prompt = build_prompt(request)
    raw = chat_completion(key, args.model, prompt)
    answer = raw["choices"][0]["message"]["content"].strip()
    print(json.dumps({
        "evidence_notes": [],
        "answer": answer,
        "citations": [],
        "confidence": "medium",
        "_openai_model": raw.get("model", args.model),
        "_openai_usage": raw.get("usage"),
        "_meme_answer_protocol": MEME_ANSWER_PROTOCOL,
    }, ensure_ascii=False))
    return 0


def build_prompt(request: dict[str, Any]) -> str:
    """Render the one official unified prompt. No branch may select another prompt."""
    return UNIFIED_ANSWER_PROMPT.format(
        context=request.get("context", ""),
        question=request.get("question", ""),
    )


if __name__ == "__main__":
    raise SystemExit(main())
