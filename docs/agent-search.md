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
- `finch ask "QUESTION"` runs the built-in agent loop (Anthropic or Gemini/Vertex) over the search
  commands in the same process (default 20 steps; pass `--model`, `--synth-model`, `--effort`,
  `--steps`, `--verify`, and `--json` to customize).
