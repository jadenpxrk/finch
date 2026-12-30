# CLI and document search

The `finch` CLI indexes local folders of text documents into Postgres and a local keyword index, then exposes focused search, reading, and structured memory commands for agents and humans.

Run `finch` with no arguments to print every command, flag, and environment variable. Run `finch prompt` to print the system instructions used by `finch ask` (defined in `crates/finch-cli/src/ask.rs`).

## Indexing and syncing documents

Index a folder of text files:

```bash
export FINCH_POSTGRES_URL=postgres://finch:finch@localhost:55432/finch
finch add ./docs
```

Files can include optional `name: value` headers at the top, followed by a blank line:

```text
id: billing/stripe-migration
title: Stripe Migration Plan
date: 2026-04-12
summary: Moves EU card processing to Stripe by Q3.

Body text starts here.
```

Supported headers are `id:`, `title:`, `date:`, and `summary:` (or `abstract:`). Headers are excluded from the indexed body text. When omitted:

- `id` defaults to the relative file path.
- `title` defaults to the first line.
- `date` defaults to the first `YYYY-MM-DD` found in the filename or the first 20 lines.
- `summary` defaults to a single-line digest of opening text, headings, and dated lines stored in the local index.

### Incremental updates

Pass `--sync` to update an existing index incrementally:

```bash
finch add --sync ./docs
```

Unchanged documents skip Postgres writes and embeddings, removed or renamed files are erased from Postgres, and a no-op sync skips both Postgres and index rewrites. `--sync` cannot be combined with `--index-only`.

### Sandboxed agents

Put `finch` on the agent's `PATH` and allow network access to Postgres. In Codex, set `sandbox_workspace_write.network_access=true` or run outside the sandbox.

## Searching and asking

Common read commands:

- `finch context "QUESTION" [--alt "QUERY"]... [--exclude ID]...`: returns the best matching passages with compact document metadata headers (short scalar fields first), plus matching resolved facts from `finch-memory` when extracted or manual facts exist. Repeat `--alt` to fuse alternate phrasings into the candidate pool before reranking, and `--exclude` to omit already-checked document IDs. Start here when answering a question.
- `finch find "QUERY" [--exclude ID]...`: lists matching documents with id, date, folder, title, and best matching line (`--exact` for keywords only, `--semantic` for vector search only, `--exclude` to omit specific IDs).
- `finch list [DIR]`: lists folders with counts, or documents inside `DIR`. Add `--timeline` to scan documents chronologically (oldest first, default limit 100) with stored summaries directly from the local index without connecting to Postgres; add `--group day|week|month` to aggregate long timelines into dated buckets.
- `finch show ID [ID2 ...]`: prints one or more documents with metadata and outbound links in a single batched fetch (supports `--grep` and `--lines A-B`).
- `finch links ID` and `finch similar ID`: follow references, backlinks, shared metadata, and similar documents.
- `finch grep REGEX` and `finch check ID "TEXT"`: exact regex scans (with `--count` for exhaustive folder totals) and line lookups.

### Built-in agent loop

`finch ask "QUESTION"` runs an in-process agent loop over the search commands above:

```bash
finch ask "Which service owns webhook retries?" --verify
```

It supports Anthropic, Gemini or Vertex AI, Fireworks, and OpenAI-compatible endpoints. The default limit is 20 steps; pass `--model`, `--synth-model`, `--effort`, `--steps`, `--verify`, or `--json` to customize a run.

## Extraction and structured facts

### Automatic extraction on ingest

Pass `--extract` (or `--extract-source PREFIX` / `--extract-model M`) to `finch add` to extract durable claims and corrections into `finch-memory` in chronological order with document and span provenance:

```bash
finch add --sync --extract ./docs
```

Finch runs `FINCH_EXTRACT_COMMAND` when set (unless `--extract-model` is passed), and otherwise falls back to the built-in LLM extractor (`FINCH_EXTRACT_MODEL`, `FINCH_ASK_MODEL`, or `--extract-model`). When you later edit or delete documents with `finch add --sync`, extracted records for changed or removed documents are cascade-erased automatically while manual `finch remember` facts stay intact.

### Standalone extraction and consolidation

Run `finch extract` to extract durable claims and corrections from already-ingested documents in parallel waves while preserving existing spans and embeddings:

```bash
finch extract --source confluence --model claude-haiku-5-5 --workers 16
```

`finch extract` skips documents that are already extracted unless `--force` is passed, and supports `--source`, `--after`, `--before`, `--model`, `--workers`, and `--limit`.

Run `finch consolidate` to build chronological parent rollup summaries under `rollups/` (incrementally updating Postgres and the keyword index):

```bash
finch consolidate --group day --model claude-haiku-5-5 --workers 8 --extract
```

`finch consolidate` supports `--source`, `--after`, `--before`, `--group day|week|month`, `--model`, `--workers`, `--extract` (also extracts structured facts from each rollup), and `--force`.

### Manual facts and queries

Use `finch remember`, `finch resolve`, and `finch facts` to record and query dated facts, multi-valued sets, replacements, retractions, and version histories:

```bash
finch remember --subject billing --predicate vendor Stripe --date 2026-04-12
finch resolve --subject billing --predicate vendor --replace Adyen --date 2026-06-01
finch facts --subject billing --history
```

`finch facts` supports `--subject`, `--predicate`, `--value`, `--after`, `--before`, `--at`, `--sort date|oldest`, `--active`, and `--history`.

## Local embeddings and reranking

To run hybrid (vector plus keyword) search locally without external API calls, set `FINCH_EMBED_COMMAND` to a script that:

1. Reads a JSON array of strings from stdin.
2. Calls your local embedding server, such as Ollama (`http://127.0.0.1:11434/api/embed`).
3. Writes a JSON array of float vectors to stdout.

Finch sets `FINCH_EMBED_KIND=document` when indexing documents or claims and `FINCH_EMBED_KIND=query` when embedding search queries, so asymmetric embedding models can prepend task prefixes when needed. When indexing spans, Finch prepends a compact document header (folder, date, title, and short metadata fields) to the embedding text while storing the verbatim span text in Postgres.

To rerank `finch context` candidates locally with a cross-encoder instead of an external API, run a local HTTP reranker (such as `scripts/local-rerank-server.py`) and set `FINCH_RERANK_URL`:

```bash
export FINCH_RERANK_URL=http://127.0.0.1:8787/rerank
```

`FINCH_RERANK_URL` posts `{"query": "...", "documents": [...]}` and accepts `[float, ...]`, `{"scores": [...]}`, or `{"results": [{"index": i, "relevance_score": s}, ...]}` responses. Set `FINCH_RERANK_API_KEY` when your HTTP rerank endpoint expects a Bearer token.
