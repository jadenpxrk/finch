# Finch

Finch is a memory layer for language-model agents, written in Rust. It does these things:

- It stores conversation episodes and the claims extracted from them in Postgres with pgvector.
- It records when each claim held and when each correction or replacement of it happened.
- It packs the current claims and their source text into a context for a model to answer
  from.

## Layout

| Path | What it is |
|---|---|
| `crates/finch-types` | Value and error types |
| `crates/finch-memory` | The memory layer, stored in Postgres with pgvector |
| `crates/finch-cli` | The `finch` command for agent search over documents |
| `crates/finch-mcp` | Isolated stdio MCP server wrapping `finch` search tools and optional fact writes |
| `finch-py`, `finch-node` | Python and Node.js bindings |

## Postgres

Finch keeps its stores in Postgres with the pgvector extension. Start a server:

```bash
docker run -d --name finch-pg --shm-size=1g -p 55432:5432 -e POSTGRES_USER=finch \
  -e POSTGRES_PASSWORD=finch -e POSTGRES_DB=finch pgvector/pgvector:pg17
```

Run the tests against that server:

```bash
FINCH_MEMORY_TEST_POSTGRES_URL=postgres://finch:finch@localhost:55432/finch cargo test --workspace
```

## Python

```bash
cd finch-py
python -m maturin develop --release
```

```python
import finch

memory = finch.FinchMemory.create(
    url="postgres://finch:finch@localhost:55432/finch",
    name="notes",
    embedding_dim=4,
)
memory.ingest_episode({"scope": {"space": "team"}, "text": "Payments go through Stripe."})

result = memory.search({"scope": {"space": "team"}, "query": "payments", "mode": "keyword"})
print(result["hits"][0])
```

The Python API follows the Rust one. Its definitions are in `finch-py/python/finch/memory.py`.

## Documentation

Run `cargo doc --no-deps` for the Rust API reference. `docs/agent-search.md` gives the agent
prompt and operational notes for `finch`.

## Benchmarks

These numbers come from Finch runs through a benchmark harness that is not part of this
repository. Each run used the benchmark's own evaluator. No product code reads a benchmark
name, question id, label, or gold answer.

### MEME

MEME tests whether an agent's memory keeps up with facts that change. Each of its 100 episodes
is a conversation with 32k tokens of filler text, followed by questions in six task types.
Finch extracted and selected with `gpt-6-luna`, answered with `gpt-6-luna`,
`deepseek-v4p1-flash-1214`, or `gpt-4.1-mini` using the official answer prompt, and judged with
the official MEME evaluator (`gpt-4o`).

| Task | `gpt-6-luna` | `deepseek-v4p1-flash-1214` | `gpt-4.1-mini` | What the task checks |
|---|---:|---:|---:|---|
| All | 586 / 694 (84.4%) | 564 / 694 (81.3%) | 536 / 694 (77.2%) | |
| Exact recall | 100 / 100 | 100 / 100 | 99 / 100 | The agent recalls a stated entity fact verbatim. |
| Deletion | 94 / 100 | 93 / 100 | 94 / 100 | The agent drops a fact the user retracted. |
| Absence | 109 / 130 | 110 / 130 | 98 / 130 | The agent says a fact was never stated. |
| Tracking | 90 / 100 | 84 / 100 | 85 / 100 | The agent reports the current value after many updates. |
| Cascade | 141 / 164 | 141 / 164 | 140 / 164 | A changed fact updates the facts that depend on it. |
| Aggregation | 52 / 100 | 36 / 100 | 20 / 100 | The agent combines several remembered items into one answer. |

### EnterpriseRAG-Bench

EnterpriseRAG-Bench tests retrieval and answering across 500 questions over a 512k-document
enterprise corpus. The official EnterpriseRAG-Bench evaluator judged every run below with
`claude-opus-5-5`.

| Run | Scope | Combined | Correct | Completeness | Recall |
|---|---|---:|---:|---:|---:|
| `finch ask --verify` (`claude-haiku-5-5`) | All 500 | 91.21 | 92.2% | 93.4% | 93.74% |
| `finch ask --verify` (`deepseek-v4p1-flash-1214`) | Stratified 50 | 89.30 | 90.0% | 94.63% | 95.74% |
| `finch ask --verify` (`claude-haiku-5-5`, same slice) | Stratified 50 | 89.64 | 90.0% | 93.47% | 93.62% |

Re-running the 39 Haiku misses with `claude-opus-5-5` driving the `finch` CLI (after pool
diversification, metadata headers, and `grep --count`) solved 26 of the 39 misses, projecting
96.11 combined (97.4% correct, 96.34% recall) across the 500 questions assuming the 461 Haiku
passes hold.

### BEAM

BEAM tests long-horizon conversational memory across 10 reasoning categories at 100K tokens
(20 conversations, 400 questions) and 10M tokens (10 conversations, 200 questions).
`finch ask --verify` searched and reranked with `claude-haiku-5-5` and synthesized final answers
with `claude-sonnet-5-5`. The official BEAM evaluator judged the answers with `claude-opus-5-5`.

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

## Related

[finch-db](https://github.com/jadenpxrk/finch-db) is an in-process vector database in Rust.

## Status

The memory tests run against a Postgres server with pgvector. All tests use synthetic data.
The repository contains no cached benchmark replays.

The project has not had a public release.

## License

AGPL-3.0-only. See `LICENSE`.
