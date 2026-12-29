# Benchmarks

These numbers come from Finch runs through the benchmark harness in `bench/` and `scripts/` (datasets and run outputs stay outside Git). Each run used the benchmark's own official evaluator. No product code reads a benchmark name, question id, label, or gold answer, and this repository contains no cached benchmark replays.

## MEME

MEME tests whether an agent's memory keeps up with facts that change. Each of its 100 episodes is a conversation with 32k tokens of filler text, followed by questions across six task types.

Finch extracted, selected, and answered with `claude-sonnet-5-5` using the official answer prompt, and judged with the official MEME evaluator (`claude-opus-5-5`).

| Task | `claude-sonnet-5-5` | What it checks |
|---|---:|---|
| All | 593 / 694 (85.45%) | |
| Exact recall | 100 / 100 | Recalls a stated entity fact verbatim |
| Deletion | 100 / 100 | Drops a fact the user retracted |
| Absence | 114 / 130 | Recognizes a fact was never stated |
| Tracking | 96 / 100 | Reports the current value after updates |
| Cascade | 135 / 164 | Propagates a changed fact to dependent facts |
| Aggregation | 48 / 100 | Combines several remembered items into one answer |

## EnterpriseRAG-Bench

EnterpriseRAG-Bench tests retrieval and answering across 500 questions over a 512k-document enterprise corpus. Every run below was judged by the official EnterpriseRAG-Bench evaluator using `claude-opus-5-6`.

| Run | Scope | Combined | Correct | Completeness | Recall |
|---|---|---:|---:|---:|---:|
| `finch ask --verify` (`claude-haiku-5-5`, with rerank) | All 500 | 91.17 | 93.20% | 93.37% | 94.41% |
| `finch` CLI + Confluence extraction (`gemini-4-neon-high` via `agy`, no rerank) | All 500 | 88.81 | 89.60% | 91.02% | 91.16% |
| `finch ask --verify` + Confluence extraction (`claude-haiku-5-5`, with rerank) | First 265 (`basic` + `semantic`) | 91.53 | 93.21% | 92.72% | 94.91% |
| `finch` CLI + Confluence extraction (`claude-sonnet-5-6`, no rerank) | Remaining 235 | 89.43 | 93.19% | 91.65% | 94.95% |
| Combined 265 Haiku + 235 Sonnet (Confluence extraction) | All 500 | 90.54 | 93.20% | 92.22% | 94.92% |

Re-running the 34 Haiku misses from the baseline all-500 run with `claude-opus-5-6` driving the `finch` CLI (with rerank) solved 26 of the 34 misses (76.47% correct, 90.56% recall), projecting 96.19 combined (98.40% correct, 96.86% completeness, 97.38% recall) across all 500 questions assuming the 466 Haiku passes hold.

Re-running the 34 misses from the combined Confluence-extracted run with `claude-opus-5-6` driving the `finch` CLI (no rerank) also solved 26 of 34 (76.47% correct, 84.76% completeness, 92.35% recall), projecting 95.56 combined (98.40% correct, 96.31% completeness, 98.71% recall) across all 500 questions assuming the 466 first-pass answers hold.

## BEAM

BEAM tests long-horizon conversational memory across 10 reasoning categories at 10M tokens (10 conversations, 200 questions).

Each chat was consolidated with `finch consolidate --group day --extract` using `claude-haiku-5-5`, then answered by `finch ask --verify` (search, rerank, and synthesis all on `claude-haiku-5-5`). The official BEAM evaluator judged the answers with `claude-opus-5-6`.

| Category | 10M (`claude-haiku-5-5`) |
|---|---:|
| Overall | 66.29% |
| Knowledge update | 87.50% |
| Instruction following | 83.75% |
| Abstention | 82.50% |
| Preference following | 80.00% |
| Information extraction | 75.00% |
| Temporal reasoning | 67.50% |
| Contradiction resolution | 61.25% |
| Summarization | 55.12% |
| Event ordering | 45.79% |
| Multi-session reasoning | 24.50% |
