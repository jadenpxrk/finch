# Benchmarks

These numbers come from Finch runs through an external benchmark harness outside this repository. Each run used the benchmark's own official evaluator. No product code reads a benchmark name, question id, label, or gold answer, and this repository contains no cached benchmark replays.

## MEME

MEME tests whether an agent's memory keeps up with facts that change. Each of its 100 episodes is a conversation with 32k tokens of filler text, followed by questions across six task types.

Finch extracted and selected with `gpt-6-luna`, answered with `gpt-6-luna`, `deepseek-v4p1-flash-1214`, or `gpt-4.1-mini` using the official answer prompt, and judged with the official MEME evaluator (`gpt-4o`).

| Task | `gpt-6-luna` | `deepseek-v4p1-flash-1214` | `gpt-4.1-mini` | What it checks |
|---|---:|---:|---:|---|
| All | 598 / 694 (86.2%) | 569 / 694 (82.0%) | 554 / 694 (79.8%) | |
| Exact recall | 100 / 100 | 100 / 100 | 99 / 100 | Recalls a stated entity fact verbatim |
| Deletion | 96 / 100 | 95 / 100 | 94 / 100 | Drops a fact the user retracted |
| Absence | 108 / 130 | 109 / 130 | 102 / 130 | Recognizes a fact was never stated |
| Tracking | 89 / 100 | 85 / 100 | 88 / 100 | Reports the current value after updates |
| Cascade | 139 / 164 | 139 / 164 | 140 / 164 | Propagates a changed fact to dependent facts |
| Aggregation | 66 / 100 | 41 / 100 | 31 / 100 | Combines several remembered items into one answer |

## EnterpriseRAG-Bench

EnterpriseRAG-Bench tests retrieval and answering across 500 questions over a 512k-document enterprise corpus. Every run below was judged by the official EnterpriseRAG-Bench evaluator using `claude-opus-5-5`.

| Run | Scope | Combined | Correct | Completeness | Recall |
|---|---|---:|---:|---:|---:|
| `finch ask --verify` (`claude-haiku-5-5`) | All 500 | 91.21 | 92.2% | 93.4% | 93.74% |
| `finch ask --verify` (`deepseek-v4p1-flash-1214`) | Stratified 50 | 89.30 | 90.0% | 94.63% | 95.74% |
| `finch ask --verify` (`claude-haiku-5-5`, same slice) | Stratified 50 | 89.64 | 90.0% | 93.47% | 93.62% |

Re-running the 39 Haiku misses with `claude-opus-5-5` driving the `finch` CLI solved 28 of the 39 misses, projecting 96.48 combined (97.8% correct, 96.56% recall) across all 500 questions assuming the 461 Haiku passes hold.

## BEAM

BEAM tests long-horizon conversational memory across 10 reasoning categories at 100K tokens (20 conversations, 400 questions) and 10M tokens (10 conversations, 200 questions).

`finch ask --verify` searched and reranked with `claude-haiku-5-5` and synthesized final answers with `claude-sonnet-5-5`. The official BEAM evaluator judged the answers with `claude-opus-5-5`.

| Category | 100K | 10M |
|---|---:|---:|
| Overall | 74.93% | 65.56% |
| Preference following | 95.62% | 70.00% |
| Contradiction resolution | 89.06% | 68.12% |
| Information extraction | 86.30% | 77.50% |
| Abstention | 85.00% | 67.50% |
| Instruction following | 79.38% | 85.00% |
| Temporal reasoning | 76.25% | 67.50% |
| Summarization | 69.13% | 61.46% |
| Multi-session reasoning | 67.51% | 29.17% |
| Knowledge update | 62.50% | 82.50% |
| Event ordering | 38.54% | 46.82% |
