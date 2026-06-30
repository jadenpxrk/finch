# Finch Architecture (Overview)

This document is a **what/how** overview of Finch’s architecture: how the codebase is decomposed, how data moves through the system, and what the key runtime/persistence invariants are.

For deeper **why/tradeoff** writeups, see `docs/architecture-case-study.md`.

---

## Big picture

Finch is a **library-first** vector database:

- The top-level API is `finch_db::Collection` (`crates/finch-db/src/collection.rs`).
- A “database” is a **directory on disk** (the collection path).
- Finch supports:
  - dense + sparse vector recall (FLAT / IVF / HNSW families),
  - SQL-ish scalar filters (with an inverted-index accelerator),
  - durability and crash recovery (WAL + manifest/versioning),
  - Python and Node bindings (no separate server required).

At runtime a collection is the combination of:

- a **mutable writing segment** (in-memory forward store + in-memory vector search for recent writes),
- zero or more **persisted segments** (immutable forward stores + on-disk vector indexes),
- a **primary-key → doc_id** mapping (fjall LSM-tree),
- a **delete bitmap** (Roaring bitmap snapshot files),
- a **manifest** describing the current version (schema + segment set + suffix pointers).

---

## Workspace layout (Rust + bindings)

Finch is a Cargo workspace (`finch/Cargo.toml`) with a deliberate dependency direction:

- `crates/finch-types`: public types and validation (schema, query params, errors/status, config).
- `crates/finch-proto`: protobuf-based encoding/decoding for persisted metadata (manifests).
- `crates/finch-storage`: forward-store and Arrow/Parquet glue (Arrow IPC + optional mmap).
- `crates/finch-core`: vector index algorithms and quantization (FLAT / IVF / HNSW, dense/sparse).
- `crates/finch-db`: database semantics (collections, segments, WAL, versioning, SQL-ish engine, index lifecycle).
- `finch-py`: Python bindings (pyo3) exposing a stable surface around `finch-db`.
- `finch-node`: Node.js bindings (napi) exposing a stable surface around `finch-db`.

Rule of thumb:

- `finch-core` knows how to *build/search an index* given `StorageReader/Writer` and typed params.
- `finch-db` knows *when* to build/rebuild indexes and how to make that durable and query-correct.

---

## Core domain concepts

### Doc, pk, and doc_id

`finch-types` defines `Doc` and `CollectionSchema`.

- `pk` (primary key) is the stable external identifier.
- `doc_id` is Finch’s internal global identifier used for:
  - segment membership,
  - deletes/tombstones,
  - persisted index keys.

Finch intentionally treats `doc_id` as an internal execution key; user-visible projections are controlled by query options and system/virtual columns (see “System columns” below and `docs/architecture-case-study.md` §6.42).

### System/virtual columns

Finch exposes a small set of built-in “system columns” that can be referenced at the query/filter boundary, even though they are not user-defined schema fields (`crates/finch-types/src/system_columns.rs`):

- `_finch_uid_`: primary key (string)
- `_finch_g_doc_id_`: global doc id (uint64)
- `_finch_row_id_`: segment-local row id (uint64)
- `_finch_score`: vector score/distance (float32; produced by recall, output-only)

Architecturally, these are handled as **virtual columns**: they are evaluated/injected at query time rather than stored as user fields. The full semantics and binding implications are documented in `docs/architecture-case-study.md` (§6.42–§6.44).

### Segments (writing vs persisted)

Segments are the unit of persistence/immutability.

- Writing segment (`crates/finch-db/src/segment/writing.rs`)
  - Accepts inserts/updates/deletes.
  - Stores a forward store in memory (`finch-storage`), plus in-memory indexes for fast recall of recent writes.
  - Produces a `WrittenSegmentMeta` when dumped.

- Persisted segment (`crates/finch-db/src/segment/persisted.rs`)
  - Immutable.
  - Forward store is opened as `MmapForwardStore` (mmap or buffered depending on options).
  - Vector indexes are loaded per vector field as `VectorIndex` (HNSW/IVF/FLAT/…).
  - Scalar filter acceleration uses read-only inverted indexes (fjall).

### Forward store

The “forward store” is the columnar storage for all document fields (scalar and vector payload columns).

- Implemented in `crates/finch-storage/src/forward.rs`.
- Persisted segments are stored as Arrow IPC by default (optionally Parquet).
- Persisted forward stores are opened through `MmapForwardStore`, which:
  - for Arrow IPC: uses `mmap` when enabled for near zero-copy reads of record-batch buffers,
  - for Parquet: can use either a bounded row-group cache (`Buffered`) or an eager full-file read (`Eager`) depending on `CollectionOptions.forward_storage`.

Vector payloads live in deterministic Arrow IPC columns:

- dense numeric vectors: `__vec__{field}` stored as `LargeBinary` containing **little-endian f32** payload bytes (Finch normalizes fp16/fp64/int* dense vectors to canonical f32-on-write before persistence)
- sparse: `__svec__{field}`
- binary: `__bvec32__{field}` / `__bvec64__{field}`

Two internal “identity” columns are always present in the persisted forward store schema:

- `__doc_id__` (u64, non-null)
- `__pk__` (utf8, non-null)

Key invariant: `__doc_id__` must be strictly increasing within a record batch, and record batches/row-groups must be ordered and non-overlapping. Finch relies on this for fast doc-id lookups and stable row-id derivation (e.g. `_finch_row_id_` can be computed as a row index via `row_index_of_doc_id`).

### Indexes

There are two distinct “index” families:

1) **Vector recall indexes** (`crates/finch-core`, built/managed by `crates/finch-db/src/index/builder.rs`)
   - FLAT / IVF / HNSW (dense), plus sparse variants.
   - Persisted on disk under `seg_{id}/idx_{field}/...` as algorithm-specific segment files (e.g. `HNSW_*`).

2) **Inverted indexes for scalar filtering** (`crates/finch-db/src/invert.rs`)
   - Per-field fjall keyspaces under `seg_{id}/{field}_invert`.
   - Ordered key encoding is used to support efficient prefix/range scans when enabled.

#### Vector index persistence model

Vector indexes in `finch-core` are persisted as **named segments** (one file per segment) using the `StorageReader/StorageWriter` abstraction. Concretely, `finch-db` builds these under `seg_{id}/idx_{vector_field}/` and loads them through `FileStorageReader` which can `mmap` the segment files for read sharing across processes (`crates/finch-db/src/index/builder.rs`, `crates/finch-db/src/segment/persisted.rs`).

Examples of persisted segment names (non-exhaustive; see each algorithm module):

- Dense HNSW (`crates/finch-core/src/algorithm/hnsw/mod.rs`): `HNSW_KEYS`, `HNSW_VECTORS`, `HNSW_L0_NEIGHBORS`, `HNSW_UPPER_NEIGHBORS`, `HNSW_LEVELS`, `HNSW_META`
- Sparse HNSW (`crates/finch-core/src/algorithm/hnsw_sparse/mod.rs`): `HNSW_SPARSE_KEYS`, `HNSW_SPARSE_VECTORS`, `HNSW_SPARSE_OFFSETS`, `HNSW_SPARSE_L0`, `HNSW_SPARSE_UPPER`, `HNSW_SPARSE_LEVELS`, `HNSW_SPARSE_META`
- IVF (`crates/finch-core/src/algorithm/ivf/mod.rs`): `IVF_CENTROIDS`, `IVF_LISTS`, `IVF_VECTORS`, `IVF_KEYS`, `IVF_META` (and optional composite segments like `IVF_L1_CENTROIDS`, `IVF_L1_OFFSETS`)
- Flat: a `META` segment disambiguates dense vs binary flat storage kinds when loading (`IndexMeta.storage_kind`)

### Versioning and crash safety

Finch uses two layers for durability:

- **WAL** (`crates/finch-db/src/wal.rs`): appends JSON-encoded `WalEntry` records to a binary record file (legacy JSONL supported).
  - Replay is conservative: it **stops at the first malformed/truncated record**.
- **Manifest-based versioning** (`crates/finch-db/src/version.rs`):
  - A manifest is written to `manifest.tmp`, fsynced, then atomically renamed to `manifest.{id}`.
  - The collection directory is synced after rename for durability.
  - Only the newest manifest is kept (rolling behavior).

Additionally:

- Deletes are persisted via a **roaring bitmap snapshot** (`crates/finch-db/src/delete_store.rs`, `delete_{suffix}.bitmap`).
- Primary key mapping is in fjall, and Finch can create **snapshot directories** to get a point-in-time copy (`crates/finch-db/src/id_map.rs`, `id_map_{suffix}`).

The manifest records suffix pointers (id-map suffix and delete-bitmap suffix) so recovery can reopen the correct snapshots.

Implementation detail: manifests are encoded with protobuf via `finch-proto` and can also decode legacy JSON manifests for backward compatibility (`crates/finch-proto/src/manifest.rs`).

Finch uses the same “write temp → fsync → rename → sync dir” pattern in other persistence layers as well (e.g. vector index segment writes via `finch-storage`’s `FileStorage` and forward-store dumps to Arrow/Parquet).

### Manifest commit protocol

Storage-changing paths follow the same small commit shape:

1. **Prepare disk artifacts first.**
   Build the next writing segment, rewritten segment directories, forward stores, id-map/delete snapshots, and index files before the manifest points at them.
2. **Commit the manifest.**
   `VersionManager::flush` writes and atomically publishes the new manifest.
3. **Publish in-memory state.**
   After the manifest commit succeeds, Finch swaps in the new writing segment, persisted segment list, and loaded index handles.
4. **Clean up old files best-effort.**
   Old segment/index/WAL/snapshot files are removed only after the manifest no longer needs them.

This protocol is implemented by `Collection::commit_manifest_with_prepared`
(`crates/finch-db/src/collection/commit.rs`) and used by flush, column DDL,
index DDL, and optimize. It is deliberately not a general transaction layer:
crashes before manifest commit leave ignored prepared files; crashes after
manifest commit leave ignored old files. Reopen trusts the manifest.

---

## On-disk layout (collection directory)

The collection path is a directory with a predictable layout (names are referenced in `crates/finch-db/src/collection.rs` and `crates/finch-db/src/version.rs`):

```text
<collection>/
  LOCK                       # process-level file lock (shared read / exclusive write)
  manifest.<n>               # current manifest (rolling)
  delete_<suffix>.bitmap     # delete bitmap snapshots
  id_map/                    # fjall pk->doc_id mapping (legacy suffix 0)
  id_map_<suffix>/           # newer fjall snapshots
  wal_<writing_seg_id>.log   # write-ahead log for the active writing segment
  seg_<id>/
    forward.arrow|forward.parquet
                              # forward store for this persisted segment
    <field>_invert/          # optional per-field inverted index (fjall)
    idx_<vector_field>/      # optional per-field vector index directory (algorithm-specific segments)
      ...                    # e.g. HNSW_KEYS, HNSW_META, IVF_*, etc.
```

The exact set of files under `idx_<vector_field>/` is owned by the algorithm implementation in `finch-core`.

---

## Write path (insert / upsert / update / delete)

At a high level (`crates/finch-db/src/collection.rs`):

1) Validate and normalize inputs against `CollectionSchema`.
2) Allocate/resolve `doc_id` and update the `id_map` (pk → current doc_id).
3) Append a WAL record for the mutation.
4) Apply the mutation to the writing segment (forward store + in-memory structures).
5) For replacements (update/upsert), tombstone the prior doc_id in the delete bitmap.

### What’s in the writing segment (and why it matters)

The writing segment is not just a buffer for persistence; it is also queryable:

- Forward store: `MemoryForwardStore` (append-only, schema-shaped, holds scalar + vector payloads).
- Inverted indexes: for fields with `IndexParams::Invert`, Finch opens writable fjall instances under the writing segment directory (`seg_{writing_id}/{field}_invert`) so filter acceleration works even before flush.
- In-memory vector recall: Finch maintains per-vector-field in-memory “flat” indexes so recent writes participate in recall immediately:
  - dense vectors: store f32 vectors and (optionally) quantized bytes (so approximate search can be refined exactly),
  - binary vectors: store u32/u64 word rows and use Hamming distance,
  - sparse vectors: store sparse vectors and compute inner-product over sparse representations.

This is why a collection can answer queries before any persisted segments exist.

When the writing segment is flushed:

- the writing segment dumps to a new `seg_<id>/forward.arrow` (or `forward.parquet`),
- the delete bitmap may be snapshotted (advancing `delete_suffix`),
- the id_map is checkpointed (advancing `id_map_suffix`),
- the manifest is updated atomically to include the new persisted segment and updated suffix pointers,
- the WAL is rotated to a fresh file for the next writing segment.

Two subtle but important ordering constraints in the flush path:

- delete bitmap and id_map checkpoints are updated **before** the manifest is committed, so after a crash the manifest’s suffix pointers can be reopened without divergence.
- invert indexes are writable only in the writing segment; Finch explicitly drops those writable handles before opening the same on-disk paths read-only for the newly persisted segment (fjall database locks).
- read-only opens inspect the active WAL and fail with a recovery-required error if entries are pending; callers must open read-write once to replay WAL state.

### Write path diagram

```mermaid
sequenceDiagram
  participant Client
  participant Collection as finch-db: Collection
  participant WAL as WAL
  participant IdMap as fjall id_map
  participant WS as WritingSegment (mem)
  participant Delete as delete bitmap
  participant Disk as seg_N + manifest

  Client->>Collection: insert/upsert/update/delete
  Collection->>IdMap: pk -> doc_id mapping
  Collection->>WAL: append(WalEntry)
  Collection->>WS: apply mutation
  Collection->>Delete: mark tombstones (if needed)

  Client->>Collection: flush/optimize
  Collection->>Disk: dump writing segment -> seg_N/forward.*
  Collection->>Disk: snapshot delete bitmap (delete_suffix)
  Collection->>Disk: checkpoint id_map (id_map_suffix)
  Collection->>Disk: write manifest.tmp -> rename manifest.N -> sync dir
  Collection->>WAL: switch_to(wal_next.log)
```

---

## Read path (vector query / filter-only / SQL)

Finch supports two query fronts:

- `Collection::query(VectorQuery)` for structured vector search requests.
- `Collection::query_sql(sql)` for a small SQL-ish dialect (projection + filter + vector literal forms).

Regardless of entrypoint, the engine normalizes into a small set of operations:

1) Parse + validate filter expression (`crates/finch-db/src/sqlengine/parser.rs`).
2) Build a candidate-set strategy:
   - persisted segments can use **invert-index prefilter** (bitmap allowlist) and/or forward scan,
   - vector recall can use a vector index if available, otherwise brute force.
3) Execute per-segment:
   - persisted segments: vector-index search or brute force over forward store doc_ids,
   - writing segment: in-memory search over recent docs.
4) Merge and post-process:
   - optional refinement for approximate indexes (pull bigger candidate sets per segment),
   - optional radius post-filter,
   - projection (output fields, system/virtual columns, optional vector inclusion).

### Vector recall execution (dense, sparse, binary)

Finch treats “vector recall” as per-segment top-k retrieval plus a global merge:

- **Dense numeric vectors** (fp32/fp16/int8/int4 families)
  - Indexed path: HNSW / IVF / FLAT searchers in `finch-core`.
  - Linear path: brute-force distance over vectors read from the forward store.
  - Quantization: when an index stores quantized vectors (e.g. fp16/int8/int4), recall distances may be approximate. If `QueryParams.use_refiner=true`, Finch expands the candidate set (via `refiner_k` or a derived default) and recomputes **exact** distances from f32 vectors fetched from storage, then reranks.

- **Sparse vectors** (fp32/fp16 sparse)
  - Indexed path: sparse FLAT or sparse HNSW.
  - Persisted encoding: sparse vectors are stored in the forward store as serialized bytes so persisted segments can build/query sparse indexes after flush/reopen.
  - Searchers are intentionally mmap-friendly: sparse HNSW computes inner products directly over encoded bytes for candidates (no “decode all vectors on load” step).

- **Binary vectors** (`VectorBinary32` / `VectorBinary64`)
  - Metric is Hamming distance.
  - Indexed path is flat binary search (the on-disk “flat” index includes a `META` segment indicating whether it is dense f32 vs binary32 vs binary64).

Per-query knobs are carried in `finch-types::QueryParams`:

- `ef` (HNSW) and `n_probe` (IVF) override index-time defaults.
- `bf_pks` requests “brute force by keys”: resolve those PKs to doc_ids and compute exact distances only over that candidate set.
- `radius` applies as a post-filter on the distance/score used for ranking (lower is better).
- `is_linear` forces brute force even if an index exists.

### Filter pipeline (dialect → AST → exact semantics)

Finch treats its filter syntax as a **dialect** with a stable error surface. The pipeline is:

1) **Dialect shaping / rejection**: pre-scan the input to reject constructs Finch does not support (e.g. backticks, `==`, invalid `IN ()`, function-call forms of `contain_any(...)`). This prevents `sqlparser` from accepting richer SQL and changing which errors users see.
2) **Parse**: Finch uses `sqlparser` (MySQL dialect) to parse `WHERE` expressions into an AST, then converts it to Finch’s `FilterExpr` tree.
3) **Schema-aware normalization** (`crates/finch-db/src/sqlengine/normalize.rs`): coerce numeric literals into the field’s exact storage type (avoid `f64` precision loss for integers and width-mismatch surprises for floats).
4) **Validation + rewrites** (`crates/finch-db/src/sqlengine/parser.rs`): validate operator/field compatibility and apply analyzer-style simplifications (e.g. fold `field = v OR field = w` into `IN (v, w)`).
5) **Execution** (`crates/finch-db/src/sqlengine/executor.rs`): evaluate with SQL-ish three-valued logic (missing/NULL → `Unknown`, which is treated as non-matching at the top level).

### SQL SELECT surface (separate from filter parsing)

Finch’s `query_sql` path uses a small Rust-native `SELECT` parser (`crates/finch-db/src/sqlengine/query.rs`) rather than delegating fully to `sqlparser`. One key reason: Finch supports vector literals/matrix literals as part of SQL queries and needs schema-aware extraction of a single “vector condition” (which must not appear under `OR`).

### Filter semantics

Finch’s filter executor (`crates/finch-db/src/sqlengine/executor.rs`) uses SQL-ish three-valued logic:

- predicates on missing/NULL evaluate to `Unknown`,
- top-level `Unknown` is treated as non-matching,
- `NOT Unknown` stays `Unknown`.

This matters for correctness and for invert-index prefiltering, where “exact” vs “allowlist-only” plans are tracked.

### Inverted-index prefilter planning (persisted and writing segments)

Both persisted and writing segments can turn a `FilterExpr` into an **allowlist bitmap** using inverted-index lookups when possible. The planner tracks:

- `allowlist: Option<RoaringTreemap>`: candidate doc_ids
- `exact: bool`: whether the entire expression was translated to invert lookups (so no forward fetch/executor evaluation is required)

Two knobs in `GlobalConfigData` control when Finch chooses an allowlist strategy:

- `invert_to_forward_scan_ratio`: for wide range predicates, Finch can skip generating enormous allowlists and fall back to forward scans.
- `brute_force_by_keys_ratio`: when an allowlist is *small* (relative to a segment’s doc_count), Finch can do an exact brute-force scan over just those keys instead of running a vector index (useful for binary vectors and some exact-filter cases).

### Read path diagram

```mermaid
flowchart TD
  Q[Client query] --> P[Parse + validate filter]
  P --> S[Snapshot version + delete bitmap]
  S --> E{Vector payload present?}
  E -->|No| F[Filter-only scan/prefilter]
  E -->|Yes| V[Vector recall per segment]
  V --> M[Merge top-k across segments]
  F --> M
  M --> R[Projection + system columns]
  R --> O[Docs]
```

---

## Concurrency and locking model

Finch is designed for multi-threaded query execution, but it also enforces coarse-grained safety around destructive operations:

- Collection directory lock: `LOCK` file (shared for read-only opens, exclusive for read-write opens).
- A `write_lock` mutex gates operations like `flush()` and `optimize()` to keep version transitions simple.
- Query/optimize parallelism uses Finch-owned Rayon thread pools (`crates/finch-db/src/config.rs`), not Rayon's global pool:
  - `query_pool()` for query fanout,
  - `optimize_pool()` for compaction/index build work.

Guideline for callers/bindings:

- initialize Finch global config once early so the thread pools are created with intended sizes (`docs/global-config.md`).

---

## Storage modes (mmap vs memory)

Finch has two layers of “mmap vs heap” configuration:

- Forward store (`CollectionOptions.forward_storage`)
  - Arrow IPC: `Mmap` uses mmap; `Memory/BufferPool` use heap-backed reads.
  - Parquet: `Memory` eagerly loads the file; other modes use a bounded row-group cache.

- Vector index files (`CollectionOptions.index_storage`)
  - `Mmap` uses mmap for index segment files.
  - `Memory` reads index segments into heap-backed byte buffers.
  - `BufferPool` is currently unsupported for vector index files.

If neither override is set, Finch uses legacy behavior where `enable_mmap` is fixed at collection creation time and persisted in the manifest; `open()` can still override behavior by setting the storage overrides explicitly.

## Segment lifecycle: flush, index build, optimize

### Flush (writing → persisted)

When the writing segment is flushed (`Collection::flush()` and internal flush paths):

- Finch dumps the in-memory forward store to `seg_<id>/forward.arrow` (or `forward.parquet`).
- The persisted segment is opened back as an immutable `PersistedSegment` using `MmapForwardStore`.
- The manifest is advanced to include:
  - the new persisted segment id and stats,
  - updated delete bitmap suffix,
  - updated id_map checkpoint suffix,
  - the next writing segment id.

Index building is not implicit for every flush: persisted segments can exist “forward-only” (no vector index files) until:

- the collection schema has vector fields with index params, and
- `create_index(...)` or `optimize(...)` builds the index directories for those fields.

Flush uses the manifest commit protocol above: the next writing segment and
required checkpoints are prepared before the manifest advances; only after the
manifest commit succeeds does Finch swap the active writing segment, publish the
new persisted segment, and rotate the WAL.

### Index DDL (create/drop index)

Index DDL is schema metadata plus segment artifacts:

- `create_index(...)` flushes the writing segment, builds index files for all
  persisted segments, opens the resulting handles, then commits schema/segment
  metadata. Loaded index handles are published only after the manifest commit.
- Vector indexes record per-segment `indexed_vector_fields` metadata only after
  the built index was loaded successfully.
- Inverted indexes are per-scalar-field fjall directories. The active writing
  segment is recreated with the updated schema after the manifest commit so new
  writes use the right writable invert indexes.
- `drop_index(...)` commits the schema metadata first, then removes in-memory
  handles and old index directories as best-effort cleanup. If the manifest
  commit fails, the old index remains valid.

### Column DDL (add/alter/drop column)

Column DDL has narrower semantics than a full SQL engine:

- `add_column_with_expression` and `alter_column` support basic numeric-scalar
  backfills over persisted segments.
- Persisted segment rewrites are copy-on-write: Finch writes new `seg_<id>`
  directories and required index artifacts before committing the manifest.
- After commit, Finch swaps the persisted segment list and removes old segment
  directories best-effort.
- `drop_column` is metadata-first and then cleans field index directories
  best-effort, because old forward stores can be safely ignored by schema.

### Optimize (compaction + index completion)

`Collection::optimize(OptimizeOptions)` is Finch’s compaction and “make persisted state match schema” operation:

- flushes the current writing segment first,
- can build missing vector indexes for existing persisted segments (fast path when no deletes/merges are needed),
- can compact/merge segments, dropping deleted docs and rebuilding forward stores and indexes in a streaming fashion,
- can optionally aim for a target output segment size and/or a maximum segment budget.

Optimize also uses the same manifest commit protocol. Missing-index fast paths
build and load vector indexes before commit, but publish in-memory handles after
the manifest records that the segment is indexed. Compaction writes replacement
segments before commit and removes old segment directories after commit.

The optimize path is also where Finch enforces that **delete tombstones do not endlessly force rebuild**: it computes delete ratios against docs that are actually present in segments (not against all tombstones ever recorded).

---

## Observability (query profiling)

`Collection::query_profiled(...)` returns both results and a `QueryProfile` (`crates/finch-db/src/profile.rs`) with coarse timing buckets:

- prepare / resolve_id / filter_only / search / refine / materialize / total
- segments_searched / candidate_count / result_count

## Extending Finch (where to change what)

Common extension points:

- New vector index algorithm:
  - implement builder/searcher in `crates/finch-core`,
  - add build/load wiring in `crates/finch-db/src/index/builder.rs`,
  - update schema/index param types in `crates/finch-types`.

- New filter operator / SQL-ish syntax:
  - parser/AST changes in `crates/finch-db/src/sqlengine/parser.rs` and `crates/finch-db/src/sqlengine/query.rs`,
  - executor semantics in `crates/finch-db/src/sqlengine/executor.rs`,
  - (optional) invert-index encoding/lookups in `crates/finch-db/src/invert.rs`.

- New persisted metadata:
  - manifest changes in `crates/finch-proto` + `crates/finch-db/src/version.rs`,
  - include crash-safety behavior and backward-compat decode rules (see case study doc).

---

## Suggested reading order

If you want to “trace the system” in code:

1) `crates/finch-db/src/collection.rs` and `crates/finch-db/src/collection/*.rs` (top-level API split by lifecycle/write/query/DDL/optimize).
2) `crates/finch-db/src/collection/commit.rs`, `crates/finch-db/src/version.rs`, and `crates/finch-db/src/wal.rs` (commit ordering and durability).
3) `crates/finch-db/src/segment/{writing,persisted}.rs` (segment responsibilities).
4) `crates/finch-db/src/sqlengine/{parser,executor}.rs` (filter semantics).
5) `crates/finch-db/src/index/builder.rs` + `crates/finch-core/src/algorithm/*` (index algorithms and persistence).
