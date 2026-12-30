# Benchmarks

These numbers come from Finch runs through the benchmark harness in `bench/` and `scripts/` (datasets and run outputs stay outside Git). Each run used the benchmark's own official evaluator. No product code reads a benchmark name, question id, label, or gold answer, and this repository contains no cached benchmark replays.

## MEME

MEME tests whether an agent's memory keeps up with facts that change. Each of its 100 episodes is a conversation with 32k tokens of filler text, followed by questions across six task types.

Finch extracted, selected, and answered with `claude-sonnet-5-5` or `claude-haiku-5-5` using the official answer prompt, and was judged with the official MEME `gpt-4o` evaluator.

| Task | `claude-sonnet-5-5` (`gpt-4o` judge) | `claude-haiku-5-5` (`gpt-4o` judge) | What it checks |
|---|---:|---:|---|
| All | 581 / 694 (83.72%) | 573 / 694 (82.56%) | |
| Exact recall | 100 / 100 | 98 / 100 | Recalls a stated entity fact verbatim |
| Deletion | 98 / 100 | 89 / 100 | Drops a fact the user retracted |
| Absence | 114 / 130 | 112 / 130 | Recognizes a fact was never stated |
| Tracking | 85 / 100 | 88 / 100 | Reports the current value after updates |
| Cascade | 135 / 164 | 131 / 164 | Propagates a changed fact to dependent facts |
| Aggregation | 49 / 100 | 55 / 100 | Combines several remembered items into one answer |

## EnterpriseRAG-Bench

EnterpriseRAG-Bench tests retrieval and answering across 500 questions over a 512k-document enterprise corpus. Every run below covered all 500 questions end-to-end and was judged by the official EnterpriseRAG-Bench evaluator using `claude-opus-5-6`.

| Run | Combined | Correct | Completeness | Recall | Avg invalid extra |
|---|---:|---:|---:|---:|---:|
| `finch` CLI + local FP16 `BAAI/bge-reranker-v2-m3` (`claude-opus-5-6`, high effort) | 95.29 | 96.80% | 96.60% | 97.86% | 0.82 |
| `finch ask --verify` (`claude-haiku-5-5`, with rerank) | 91.17 | 93.20% | 93.37% | 94.41% | 1.50 |
| `finch` CLI + Confluence extraction (`gemini-4-neon-high` via `agy`, no rerank) | 88.81 | 89.60% | 91.02% | 91.16% | 0.80 |

Per-category breakdown for the full 500-question `claude-opus-5-6` + local `BAAI/bge-reranker-v2-m3` run:

| Category | Questions | Combined | Correct | Completeness | Recall |
|---|---:|---:|---:|---:|---:|
| `basic` | 175 | 99.24 | 99.43% | 99.24% | 99.43% |
| `semantic` | 125 | 95.16 | 96.00% | 95.96% | 96.80% |
| `intra_document_reasoning` | 40 | 99.64 | 100.00% | 99.64% | 100.00% |
| `project_related` | 40 | 76.53 | 87.50% | 85.63% | 94.08% |
| `constrained` | 30 | 95.85 | 96.67% | 98.91% | 100.00% |
| `conflicting_info` | 20 | 99.29 | 100.00% | 99.29% | 92.50% |
| `completeness` | 20 | 79.66 | 85.00% | 84.66% | 94.15% |
| `miscellaneous` | 20 | 100.00 | 100.00% | 100.00% | 100.00% |
| `high_level` | 10 | 88.00 | 90.00% | 88.00% | N/A |
| `info_not_found` | 20 | 100.00 | 100.00% | 100.00% | N/A |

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
