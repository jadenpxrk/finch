# Agent search over documents

Run `finch` with no arguments for commands, flags, and environment variables. Run `finch prompt` for
the agent system instructions used by `finch ask` (one source of truth in `crates/finch-cli/src/ask.rs`).

## Operational notes

- Put `finch` on the agent `PATH` and allow network access to Postgres. In Codex, set
  `sandbox_workspace_write.network_access=true` or run outside the sandbox.
- For `finch add`, optional `name: value` headers (`id:`, `title:`, `date:`) at the top of a file,
  followed by a blank line, set document metadata and are excluded from body text. Without headers,
  the id is the relative path, the title is the first line, and the date is the first `YYYY-MM-DD`
  in the file name or first 20 lines.
- Pass `--sync` to `finch add DIR` for incremental updates against an existing index: unchanged
  documents skip Postgres writes and embeddings, removed or renamed documents are erased from
  Postgres, and a no-op sync skips both Postgres and index rewrites. `--sync` cannot be combined
  with `--index-only`.
- Pass `--extract` (or `--extract-source PREFIX` / `--extract-model M`) to `finch add DIR` to
  extract structured claims and corrections from added, updated, or unextracted matching documents
  into `finch-memory` (in chronological order, with document and span provenance). Uses
  `FINCH_EXTRACT_COMMAND` when set (unless `--extract-model` is passed), or falls back to the
  built-in LLM extractor over the configured provider (`FINCH_EXTRACT_MODEL`, `FINCH_ASK_MODEL`,
  or `--extract-model`). Subsequent edits or deletions via `finch add --sync` automatically
  cascade-erase extracted records for changed or removed documents while preserving manual
  `finch remember` facts.
- `finch ask "QUESTION"` runs the built-in agent loop (Anthropic, Gemini/Vertex, Fireworks, or any
  OpenAI-compatible endpoint) over the search commands in the same process (default 20 steps; pass
  `--model`, `--synth-model`, `--effort`, `--steps`, `--verify`, and `--json` to customize).

- `finch remember`, `finch resolve`, and `finch facts` store and query resolved dated facts,
  multi-valued sets, retractions, replacements, and version timelines directly in `finch-memory`.

## MCP server

`finch-mcp` (`crates/finch-mcp`) is an isolated stdio MCP server that exposes the nine read-only
search tools (`finch_context`, `finch_find`, `finch_list`, `finch_show`, `finch_links`,
`finch_similar`, `finch_grep`, `finch_check`, `finch_facts`) by invoking `finch` (or a wrapper
script set via `FINCH_MCP_BIN` or `--bin PATH`). Pass `--allow-writes` (or set
`FINCH_MCP_ALLOW_WRITES=1`) to also expose `finch_remember` and `finch_resolve`.

```bash
cargo build --release -p finch-mcp
claude mcp add finch -- /path/to/finch-mcp
```

To point it at a wrapper script (for example a workspace-specific script that exports
`FINCH_POSTGRES_URL` and `FINCH_INDEX`), pass `--bin`:

```bash
claude mcp add finch -- /path/to/finch-mcp --bin /path/to/wrapper
```
