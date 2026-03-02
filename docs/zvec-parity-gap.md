# Finch vs Zvec: Parity Gap Checklist

This repo contains two sibling projects:

- `zvec/`: upstream Zvec (C++), including public headers under `src/include/zvec/*`.
- `finch/`: Finch (Rust), a reimplementation targeting Zvec's in-process vector DB behavior.

This document is a pragmatic checklist of what *Zvec has* that is either missing or only partially implemented in Finch today.

It is intentionally scoped to "ship a full reimplementation" (behavior + major performance/durability knobs), not "match every internal C++ abstraction one-for-one".

## What Finch Already Matches (High Level)

At the `Collection` API level, Finch already exposes essentially the same surface as Zvec:

- Lifecycle: `create_and_open`, `open`, `destroy`, `flush`, `stats`, `schema`, `options`
  - Zvec: `src/include/zvec/db/collection.h`
  - Finch: `crates/finch-db/src/collection.rs` (`impl Collection`)
- DML: `insert`, `upsert`, `update`, `delete`, `delete_by_filter`
- DQL: `query`, `group_by_query`, `fetch`
- DDL: `create_index`, `drop_index`, `add_column` (including expression), `drop_column`, `alter_column`

Finch also has:

- Dense + sparse vectors
- Hybrid search (vector query + SQL-ish scalar filter)
- Quantization knobs (`FP16`, `INT8`, `INT4`)
- Inverted index for scalar filters (plus LIKE/CONTAIN/IS NULL support)
- WAL + crash recovery tests

## Major Missing/Partial Areas

### 1) Forward Store File Formats (IPC-only today)

Zvec supports multiple forward-store formats (IPC and Parquet) and a dedicated buffer-pool reader for large Parquet datasets.

- Zvec has:
  - Parquet writer/reader plumbing:
    - `zvec/src/db/index/storage/parquet_writer.h`
    - `zvec/src/db/index/storage/parquet_writer.cc`
    - `zvec/src/db/index/storage/bufferpool_forward_store.h`
    - `zvec/src/db/index/storage/bufferpool_forward_store.cc`
  - FileFormat enum includes Parquet:
    - `zvec/src/include/zvec/db/type.h` (`FileFormat { IPC, PARQUET }`)
- Finch has:
  - Arrow IPC forward store only:
    - `finch/crates/finch-storage/src/forward.rs` (writes `forward.arrow`)
  - No Parquet usage in Rust code (workspace depends on `parquet`, but it is not used).

What’s missing for parity:

- Add a Parquet-backed forward store implementation to `finch-storage`.
- Add a "buffer pool" style reader (or an equivalent) for large Parquet datasets:
  - Zvec uses Arrow's compute + dataset plumbing in C++; in Rust you'd likely implement this via `parquet` + `arrow` with row-group pruning and projected column reads.
- Make the persisted segment layout/configurable so a collection can use IPC or Parquet consistently (and reopen correctly).

Why this matters:

- Zvec’s Parquet + bufferpool path is a major part of its "billions of vectors" story; Finch currently persists forward data as IPC and mmaps it.

### 2) Mixed Reducer (Native Multi-Vector/Hybrid Reduction)

Zvec has a dedicated "mixed reducer" module in C++ core which is part of its query-time reduction pipeline.

- Zvec: `zvec/src/core/mixed_reducer/*`
- Finch: no Rust equivalent in `crates/finch-core`.

What’s missing for parity:

- A Rust "mixed reducer" module capable of:
  - combining multiple vector query result streams efficiently
  - producing final ranked lists under a well-defined policy

Note:

- Finch currently achieves multi-vector behavior primarily via the Python-side `QueryExecutor` / rerankers (see `finch/finch-py/python/finch/executor/query_executor.py`), which is good for Python parity but not the same as having a native core reducer.

### 3) Index Framework Features Beyond the DB-Facing API

Zvec’s *DB API* exposes only HNSW/IVF/Flat + basic quantize types. Under the hood, the core interface supports a richer pipeline.

- Zvec core interface supports:
  - additional quantizer types (PQ, AQ, QuickADC) and preprocessors (PCA, OPQ)
    - `zvec/src/include/zvec/core/interface/index_param.h`
  - index `StorageOptions` (MMAP/memory/bufferpool), huge page flags, context pooling, etc.
- Finch core implements:
  - Flat / HNSW / IVF (dense), FlatSparse / HnswSparse (sparse)
  - quantizers: FP16/INT8/INT4 and some converters/reformers
    - `finch/crates/finch-core/src/lib.rs`
    - `finch/crates/finch-core/src/quantizer/*`

What’s missing for parity (depending on goals):

- If you want "behavioral parity only": you can likely skip PQ/AQ/OPQ/PCA for now because they are not part of Zvec’s *db-level* user-facing params.
- If you want "engine parity" (closer to Proxima/Zvec internals/perf):
  - Add PQ/AQ style quantization, optional preprocessors, and a pipeline-friendly index interface (train/build/merge/search) more like Zvec’s core interface.

### 4) Index Merge/Compaction Efficiency

Zvec’s core `Index` interface includes merge operations (merge multiple indexes into one).

- Zvec: `zvec/src/include/zvec/core/interface/index.h` (`Index::Merge(...)`)
- Finch: optimize/compaction exists, but the common path is "rebuild from forward store" rather than "merge index structures".

What’s missing for parity:

- At least for Flat/IVF/HNSW, implement index-structure merge where feasible to reduce optimize time and IO amplification.

### 5) Storage Options for Index + Forward Data (MMAP vs memory vs bufferpool)

Zvec exposes storage-mode choices at the core interface level (mmap/memory/bufferpool), and forwards those into open/search behavior.

- Zvec: `zvec/src/include/zvec/core/interface/index_param.h` (`StorageOptions`)
- Finch: persisted index loading uses mmap (via `FileStorageReader` in `crates/finch-db/src/segment/persisted.rs`), forward store supports mmap via `MmapForwardStore`.

What’s missing for parity:

- A coherent, end-to-end storage mode configuration:
  - forward store: mmap vs (buffered) file IO vs Parquet bufferpool
  - index store: mmap vs heap-loaded
  - and expose those knobs consistently via `CollectionOptions` or global config.

### 6) Profiling/Tracing Feature Parity

Zvec has explicit profiling utilities in DB code.

- Zvec: `zvec/src/db/common/profiler.h`
- Finch: uses `tracing`, but does not appear to have equivalent per-query latency/profiler constructs at the same granularity.

What’s missing for parity:

- A user-visible (or at least debug-visible) profiling story:
  - query stages: filter planning, candidate generation, scoring, refiner rerank, output materialization
  - compaction/index build stages

## Smaller API/Behavior Gaps Worth Checking

These are the kinds of edge behaviors that often cause "it’s not really Zvec" issues even when the main APIs exist.

- Rust-native API parity:
  - Zvec’s query objects are closer to "sum type per index" (`HnswQueryParams`, `IVFQueryParams`, etc.); Finch’s Rust API uses a single `QueryParams`.
  - Zvec’s Python `VectorQuery` supports `id=` (query-by-doc-id). Finch’s *Python* supports this, but Finch’s *Rust* `finch_types::VectorQuery` does not have `id` as a first-class option.
- Result shape parity:
  - ensure `include_vector`, `include_doc_id`, `output_fields` semantics match Zvec across all vector/scalar types.
- Storage layout/versioning:
  - ensure Finch manifest/versioning stays compatible with Zvec’s operational semantics (segment IDs, delete snapshots, WAL switching).

## Suggested Next Steps (If You Want an Execution Plan)

1. Decide parity target: "API + semantics" vs "engine-level performance parity".
2. If engine parity matters: prioritize Parquet + bufferpool forward store first (it will shape IO patterns everywhere).
3. Implement a native mixed reducer (so Rust/Node consumers can do multi-vector/hybrid workflows without relying on Python-side orchestration).
4. Only then consider PQ/OPQ/PCA class features, and index-merge optimizations, based on benchmark gaps.

