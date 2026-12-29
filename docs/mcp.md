# MCP server

`finch-mcp` (`crates/finch-mcp`) is a lightweight stdio MCP server that exposes Finch's document search and structured fact commands to MCP clients such as Claude Code.

## Build and register

Build the release binary and register it with your client:

```bash
cargo build --release -p finch-mcp
claude mcp add finch -- /path/to/finch-mcp
```

By default, `finch-mcp` runs `finch` from `PATH` and inherits all `FINCH_*` environment variables.

## Pointing at a workspace wrapper

If you keep separate Finch stores per workspace, point `finch-mcp` at a small wrapper script that exports `FINCH_POSTGRES_URL`, `FINCH_STORE`, and `FINCH_INDEX`, then runs `finch "$@"`:

```bash
claude mcp add finch -- /path/to/finch-mcp --bin /path/to/my-finch-wrapper
```

You can also set `FINCH_MCP_BIN=/path/to/my-finch-wrapper` instead of passing `--bin`.

## Available tools

By default, `finch-mcp` exposes nine read-only tools:

| Tool | Backing command | Purpose |
|---|---|---|
| `finch_context` | `finch context` | Best matching passages with metadata headers |
| `finch_find` | `finch find` | Ranked document list by keyword and/or meaning |
| `finch_list` | `finch list` | Browse folders, document counts, or timelines |
| `finch_show` | `finch show` | Read a document, matching paragraphs, or line ranges |
| `finch_links` | `finch links` | Follow outbound references, backlinks, and siblings |
| `finch_similar` | `finch similar` | Find similar documents across sources |
| `finch_grep` | `finch grep` | Exact regex matches and folder counts |
| `finch_check` | `finch check` | Check exact or closest lines inside one document |
| `finch_facts` | `finch facts` | Query resolved structured facts and history |

## Enabling memory writes

Pass `--allow-writes` (or set `FINCH_MCP_ALLOW_WRITES=1`) to also expose the two write tools:

- `finch_remember` (`finch remember`): record a durable fact.
- `finch_resolve` (`finch resolve`): replace, retract, mark stale, or forget a stored fact.

```bash
claude mcp add finch -- /path/to/finch-mcp --allow-writes
```
