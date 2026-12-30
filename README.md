# Finch

Finch is a memory and document search engine for language-model agents, written in Rust and backed by Postgres with pgvector.

It covers two workflows:

- Structured temporal memory (`finch-memory`, Python, and Node.js): stores conversation episodes, extracted claims, corrections, validity windows, and dependency rules, then packs current facts and their source text into context for a model.
- Document search (`finch` CLI and `finch-mcp`): indexes local text files for hybrid keyword and vector search, chronological timelines, built-in agent Q&A (`finch ask`), and MCP tool integration.

## Quick start

Start Postgres with pgvector:

```bash
docker run -d --name finch-pg --shm-size=1g -p 55432:5432 \
  -e POSTGRES_USER=finch -e POSTGRES_PASSWORD=finch -e POSTGRES_DB=finch \
  pgvector/pgvector:pg17
```

### Search documents from the CLI

```bash
cargo build --release -p finch-cli
export FINCH_POSTGRES_URL=postgres://finch:finch@localhost:55432/finch

./target/release/finch add ./notes
./target/release/finch context "how does billing work"
```

See [docs/cli.md](docs/cli.md) for indexing, incremental sync, structured facts, local embeddings, and `finch ask`. See [docs/mcp.md](docs/mcp.md) to expose Finch as an MCP server.

### Use the memory store from Python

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

The Python API mirrors the Rust API (`finch-py/python/finch/memory.py`). Node.js bindings live in `finch-node`.

## Repository layout

| Path | Description |
|---|---|
| `crates/finch-types` | Shared value, query, and error types |
| `crates/finch-memory` | Temporal memory store and lexical source index |
| `crates/finch-cli` | `finch` CLI for indexing, search, facts, and `finch ask` |
| `crates/finch-mcp` | Isolated stdio MCP server wrapping `finch` |
| `finch-py`, `finch-node` | Python and Node.js bindings |
| `bench/`, `scripts/` | Benchmark harness (`finch-memory-bench`), adapters, and runner scripts |

## Documentation

- [CLI and document search](docs/cli.md): indexing, syncing, `finch ask`, structured facts, and local embeddings
- [MCP server](docs/mcp.md): running `finch-mcp` with Claude Code or other MCP clients
- [Benchmarks](docs/benchmarks.md): full MEME, EnterpriseRAG-Bench, and BEAM breakdowns
- Rust API reference: run `cargo doc --workspace --no-deps`

## Benchmarks

Headline scores from runs through `bench/` and `scripts/` using each benchmark's official evaluator. See [docs/benchmarks.md](docs/benchmarks.md) for per-task breakdowns, models, and run notes.

| Benchmark | Setup | Score |
|---|---|---|
| MEME (694 questions, 100 episodes) | `claude-sonnet-5-5`, official `gpt-4o` judge | 83.72% (581 / 694) |
| MEME (694 questions, 100 episodes) | `claude-haiku-5-5`, official `gpt-4o` judge | 82.56% (573 / 694) |
| EnterpriseRAG-Bench (500 questions, 512k docs) | `finch` CLI + local `bge-reranker-v2-m3` (`claude-opus-5-6`) | 95.29 combined (96.80% correct, 97.86% recall) |
| EnterpriseRAG-Bench (500 questions, 512k docs) | `finch ask --verify` (`claude-haiku-5-5`) | 91.17 combined (93.20% correct, 94.41% recall) |
| BEAM (10M tokens, 200 questions) | `finch consolidate` + `finch ask --verify` (`claude-haiku-5-5`) | 66.29% |

## Running tests

All tests use synthetic data and run against Postgres with pgvector:

```bash
FINCH_MEMORY_TEST_POSTGRES_URL=postgres://finch:finch@localhost:55432/finch cargo test --workspace
```

## Related

- [finch-db](https://github.com/jadenpxrk/finch-db): an in-process vector database in Rust.

## Status and license

Finch has not had a public release yet. Licensed under AGPL-3.0-only (see [LICENSE](LICENSE)).
