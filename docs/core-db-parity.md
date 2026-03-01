# Core DB + Indexing Parity Plan (reference -> finch)

Scope for this track: collection lifecycle, schema/index semantics, segment/version behavior, query/filter behavior, and index build/search behavior.

See `reference-parity-backlog.md` for a “what’s left” checklist that turns the remaining partial items into an execution queue.

## Baseline

- reference core algorithm files: 117
- finch core algorithm files: 7
- reference db files: 177
- finch db files: 15

These counts are directional and only used to estimate remaining port surface.

## Phase Checklist

- [x] Align segment default and validation thresholds:
  - `max_doc_count_per_segment` default = `10_000_000`
  - reject values below `1_000`
- [x] SQL engine parity:
  - [x] `IN` / `NOT IN` filter semantics
  - [x] reference-style OR rewrite (`=`/`!=` chains -> `IN` / `NOT IN`)
  - [x] `LIKE` wildcard semantics (`%`, `_`)
  - [x] `CONTAIN_ANY` / `CONTAIN_ALL` filter semantics
    - [x] empty-list rewrite parity (`contain_any()` / `contain_all()` and NOT variants)
  - [x] `IS NULL` / `IS NOT NULL` semantics + invert-index pushdown (missing treated as null)
  - [x] reference optimizer ratio-rule parity for inverted range prefilters:
    - computed against segment `doc_count` (not sparse doc_id span)
    - does not apply to `array_length(field) <op> N` (function-call LHS)
  - [x] reference-style “brute-force-by-keys” heuristic for tiny inverted allowlists is computed against segment `doc_count` (not sparse doc_id span).
  - [x] filter-only queries (no vector field) for scalar-only collections
  - [x] filter validation for unknown fields and literal type mismatch
  - [x] max filter term count (4096) guard
  - [x] reference-style SQL `SELECT` execution (Finch extension):
    - `Collection::query_sql("SELECT ...")` parses reference’s SELECT subset and routes to the same query/filter engine.
    - Supports `_reference_uid_`, `_reference_row_id_`, `_reference_g_doc_id_`, `_reference_score` projection and ORDER BY.
    - Matrix literals are accepted in vector conditions:
      - `[[...]]` is treated as a single vector literal.
      - Multi-row matrices (e.g. `[[a...],[b...]]`) are flattened into one query vector by concatenating rows (row-major).
  - [x] parser/analyzer/planner behavior parity for remaining WHERE/filter edge cases
    - [x] reject general unary `NOT` (only `NOT IN` / `NOT CONTAIN_*`)
    - [x] allow keyword field names in filters (`and`, `or`, `select`, ...) via identifier-quoting normalization
    - [x] reject reference-unsupported operators like `<>` (require `!=`)
    - [x] reject reference-unsupported operators like `==` (require `=`)
    - [x] reject `.` (dot) in field identifiers (even if quoted)
    - [x] reject `CONTAIN_*` function calls (reference requires infix `field CONTAIN_ANY (...)`)
  - [x] null semantics and advanced expression coverage
    - [x] per-field NULL/nonnull inverted-index markers (exact prefiltering)
    - [x] remaining null propagation edge cases (exhaustive 3-valued logic truth-table + missing/NULL/present behavior)
- [x] Segment/version parity:
  - [x] manifest and segment metadata behavior parity under flush/rotate/reopen
  - [x] compaction/optimize semantics and version transitions
- [x] Index lifecycle parity:
  - [x] create/drop/rebuild behavior across FLAT/HNSW/IVF/sparse
  - [x] runtime query params honored (`ef`, `n_probe`, refiner)
  - [x] explicit fallback parity tests (indexed vs brute-force)
- [x] Output semantics parity:
  - include vector/doc id and output field-selection behavior
- [x] Group-by parity:
  - [x] reference-style group-by validation (requires vector query; group-by field must be a non-array scalar forward field)
  - [x] group-by semantics match reference runtime: `group_topk` = number of groups, `group_count` = docs per group; NULL keys are ignored; system columns can be group keys
- [x] Robustness parity:
  - [x] WAL crash recovery + replay correctness (versioned `wal_{writing_segment_id}.log`)
  - [x] WAL replay validated under subprocess abrupt-exit (kill/restart-style)
  - [x] legacy `wal.log` migration + replay
  - [x] delete replay synchronizes `delete_suffix` in manifest
  - [x] directory fsync coverage for all segment/id-map snapshot paths
  - [x] best-effort directory fsync after segment removal in optimize
  - [x] collection path validation (reference `COLLECTION_PATH_REGEX`)
  - [x] open() corruption detection (missing forward/manifest/delete-snapshot files fail fast)
  - [x] open() fails when the latest manifest is corrupt (even if an older manifest exists)
- [x] Coverage parity:
  - compatibility tests added per behavior area (Rust integration tests + Python parity tests)

## Current Snapshot (2026-03-01)

- [x] Critical HNSW correctness parity:
  - upper-level neighbor slot alignment by node id
  - builder-side per-distance vector clone removal
- [x] Collection/process lock parity for benchmark workflows:
  - read-only collection opens use shared lock
  - optimize no longer reuses active writing segment id
  - read-only open no longer acquires invert-index write handles
- [x] Runtime scale parity (code-level envelope):
  - query hot paths avoid global-lock contention (`writing_segment` is `RwLock`, persisted segments are `RwLock`)
  - delete bitmap access is copy-on-write (no per-query full bitmap clone)
  - Finch uses dedicated Rayon query/optimize pools (no global Rayon pool dependency), so configured thread counts are honored regardless of other crates initializing Rayon first
  - note: absolute throughput remains hardware/config dependent and is not a strict “spec” target
- [x] Initial side-by-side behavior parity harness (VectorDBBench):
  - `VectorDBBench/tests/test_finch_reference_parity.py`
  - validates `NonFilter`, `NumGE`, and `StrEqual` query parity on identical synthetic data
  - validates a larger SQL-expression filter subset via `filter_kind=Expr` (e.g. `LIKE`, escaping, `IN`/`NOT IN`) on deterministic label variants
  - validates reopen parity and incremental-load-after-reopen parity
  - run with: `python3 -m unittest tests.test_finch_reference_parity -q` (from `VectorDBBench/`)
  - note: run in subprocess mode when `FINCH_PYTHON` + `REFERENCE_PYTHON` are set (recommended to avoid import-path ambiguity).

- [x] VectorDBBench Finch-only conformance harness:
  - `VectorDBBench/tests/test_finch_reference_conformance.py`
  - run with: `python3 -m unittest tests.test_finch_reference_conformance -q` (from `VectorDBBench/`)

- [x] Optimize/forward-store scalability parity (high impact for VectorDBBench):
  - [x] Persisted forward store now uses zero-copy Arrow IPC decoding backed by `mmap` (no per-process buffer copies).
  - [x] `optimize()` compaction now streams through input segments instead of materializing all docs in memory.
  - [x] `optimize()` respects `schema.max_doc_count_per_segment` when generating output segments (reference parity).
  - [x] Delete-store parity: optimize keeps delete-store tombstones (reference behavior), and only rebuilds (drops deleted docs) when delete ratio exceeds threshold.
  - [x] Persisted index builds now stream Arrow batches (`scan_rows`) instead of materializing `all_doc_ids()` + full docs in memory.

## Definition Of Done (Port Completion)

Port is considered complete only when all items below are green:

- [x] API behavior parity:
  - CRUD/query/filter semantics match reference behavior on compatibility suite
  - index DDL lifecycle (`create/drop/rebuild`) parity across dense/sparse families
- [x] Durability/recovery parity:
  - [x] WAL replay and crash recovery behavior parity under kill/restart tests
  - manifest/id_map/delete snapshot transitions validated across flush/optimize/reopen
- [x] Query/runtime parity:
  - runtime params (`ef`, `n_probe`, etc.) honored consistently
  - fallback behavior (indexed vs brute-force) parity with explicit tests
- [x] Performance parity envelope (code-level):
  - no known global-lock saturation points in query hot paths
  - no per-query full delete-bitmap cloning (copy-on-write snapshots)
  - high-concurrency queries have a regression test (deadlock-free)
- [x] Coverage parity:
  - Rust + Python compatibility suites are integrated in CI; VectorDBBench **conformance** runs in CI against a pinned upstream revision, while Finch-vs-reference **parity** remains opt-in via `workflow_dispatch` (requires an installable upstream `reference` and runs in two-interpreter subprocess mode).

## Execution Order (Strict)

1. Behavior compatibility tests (API + filter + lifecycle)  
2. Durability/crash tests (WAL/manifest/id_map/delete snapshots)  
3. Runtime query/index parity tests (params + fallbacks)  
4. Performance pass on server hardware with matched benchmark configs  
5. CI hardening (must-pass parity gates)

Each stage must end with:

- explicit tests added,
- minimal implementation changes to pass,
- no regression in previously green stages.

## Working Rule

For every parity item:

1. add a compatibility test (or golden test)
2. implement the smallest behavior change to pass it
3. run focused tests, then widen test scope
