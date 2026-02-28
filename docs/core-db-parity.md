# Core DB + Indexing Parity Plan (zvec -> finch)

Scope for this track: collection lifecycle, schema/index semantics, segment/version behavior, query/filter behavior, and index build/search behavior.

## Baseline

- zvec core algorithm files: 117
- finch core algorithm files: 7
- zvec db files: 177
- finch db files: 15

These counts are directional and only used to estimate remaining port surface.

## Phase Checklist

- [x] Align segment default and validation thresholds:
  - `max_doc_count_per_segment` default = `10_000_000`
  - reject values below `1_000`
- [~] SQL engine parity:
  - [x] `IN` / `NOT IN` filter semantics
  - [x] zvec-style OR rewrite (`=`/`!=` chains -> `IN` / `NOT IN`)
  - [x] `LIKE` wildcard semantics (`%`, `_`)
  - [x] `CONTAIN_ANY` / `CONTAIN_ALL` filter semantics
    - [x] empty-list rewrite parity (`contain_any()` / `contain_all()` and NOT variants)
  - [x] `IS NULL` / `IS NOT NULL` semantics + invert-index pushdown (missing treated as null)
  - [x] filter-only queries (no vector field) for scalar-only collections
  - [x] filter validation for unknown fields and literal type mismatch
  - [x] max filter term count (4096) guard
  - [x] zvec-style SQL `SELECT` execution (Finch extension):
    - `Collection::query_sql("SELECT ...")` parses zvec’s SELECT subset and routes to the same query/filter engine.
    - Supports `_zvec_uid_`, `_zvec_row_id_`, `_zvec_g_doc_id_`, `_zvec_score` projection and ORDER BY.
    - Matrix literals are accepted in vector conditions:
      - `[[...]]` is treated as a single vector literal.
      - Multi-row matrices (e.g. `[[a...],[b...]]`) are flattened into one query vector by concatenating rows (row-major).
  - [~] parser/analyzer/planner behavior parity for remaining WHERE/filter edge cases
    - [x] reject general unary `NOT` (only `NOT IN` / `NOT CONTAIN_*`)
    - [x] allow keyword field names in filters (`and`, `or`, `select`, ...) via identifier-quoting normalization
    - [x] reject zvec-unsupported operators like `<>` (require `!=`)
    - [x] reject zvec-unsupported operators like `==` (require `=`)
    - [x] reject `.` (dot) in field identifiers (even if quoted)
    - [x] reject `CONTAIN_*` function calls (zvec requires infix `field CONTAIN_ANY (...)`)
  - [~] null semantics and advanced expression coverage
    - [x] per-field NULL/nonnull inverted-index markers (exact prefiltering)
    - [~] remaining null propagation edge cases (TBD)
- [~] Segment/version parity:
  - [x] manifest and segment metadata behavior parity under flush/rotate/reopen
  - [~] compaction/optimize semantics and version transitions
- [x] Index lifecycle parity:
  - [x] create/drop/rebuild behavior across FLAT/HNSW/IVF/sparse
  - [x] runtime query params honored (`ef`, `n_probe`, refiner)
  - [x] explicit fallback parity tests (indexed vs brute-force)
- [x] Output semantics parity:
  - include vector/doc id and output field-selection behavior
- [~] Group-by parity:
  - [x] zvec-style group-by validation (requires vector query; group-by field must be a non-array scalar forward field)
  - [x] group-by semantics match zvec runtime: `group_topk` = number of groups, `group_count` = docs per group; NULL keys are ignored; system columns can be group keys
- [x] Robustness parity:
  - [x] WAL crash recovery + replay correctness (versioned `wal_{writing_segment_id}.log`)
  - [x] WAL replay validated under subprocess abrupt-exit (kill/restart-style)
  - [x] legacy `wal.log` migration + replay
  - [x] delete replay synchronizes `delete_suffix` in manifest
  - [x] directory fsync coverage for all segment/id-map snapshot paths
  - [x] best-effort directory fsync after segment removal in optimize
  - [x] collection path validation (zvec `COLLECTION_PATH_REGEX`)
  - [x] open() corruption detection (missing forward/manifest files fail fast)
  - [x] open() tolerates corrupt latest manifest when previous exists (crash window)
- [x] Coverage parity:
  - compatibility tests added per behavior area (Rust integration tests + Python parity tests)

## Current Snapshot (2026-02-25)

- [x] Critical HNSW correctness parity:
  - upper-level neighbor slot alignment by node id
  - builder-side per-distance vector clone removal
- [x] Collection/process lock parity for benchmark workflows:
  - read-only collection opens use shared lock
  - optimize no longer reuses active writing segment id
  - read-only open no longer acquires invert-index write handles
- [~] Runtime scale parity:
  - small-scale recall/ndcg parity is now stable in benchmark runs
  - high-concurrency behavior still saturates heavily on laptop-class hardware
- [x] Initial side-by-side behavior parity harness (VectorDBBench):
  - `VectorDBBench/tests/test_finch_zvec_parity.py`
  - validates `NonFilter`, `NumGE`, and `StrEqual` query parity on identical synthetic data
  - validates reopen parity and incremental-load-after-reopen parity
  - run with: `python3 -m unittest tests.test_finch_zvec_parity -q` (from `VectorDBBench/`)
  - note: Finch ships a `zvec` compatibility shim (so `import zvec` may resolve to Finch). The parity test will:
    - run in-process when it detects an upstream `zvec` install, or
    - run in subprocess mode when `FINCH_PYTHON` + `ZVEC_PYTHON` are set, or
    - skip when neither is available.

- [x] VectorDBBench Finch-only conformance harness:
  - `VectorDBBench/tests/test_finch_zvec_conformance.py`
  - run with: `python3 -m unittest tests.test_finch_zvec_conformance -q` (from `VectorDBBench/`)

- [~] Optimize/forward-store scalability parity (high impact for VectorDBBench):
  - [x] Persisted forward store now uses zero-copy Arrow IPC decoding backed by `mmap` (no per-process buffer copies).
  - [x] `optimize()` compaction now streams through input segments instead of materializing all docs in memory.
  - [x] `optimize()` respects `schema.max_doc_count_per_segment` when generating output segments (zvec parity).
  - [x] Delete-store parity: optimize keeps delete-store tombstones (zvec behavior), and only rebuilds (drops deleted docs) when delete ratio exceeds threshold.
  - [x] Persisted index builds now stream Arrow batches (`scan_rows`) instead of materializing `all_doc_ids()` + full docs in memory.

## Definition Of Done (Port Completion)

Port is considered complete only when all items below are green:

- [ ] API behavior parity:
  - CRUD/query/filter semantics match zvec behavior on compatibility suite
  - index DDL lifecycle (`create/drop/rebuild`) parity across dense/sparse families
- [~] Durability/recovery parity:
  - [x] WAL replay and crash recovery behavior parity under kill/restart tests
  - manifest/id_map/delete snapshot transitions validated across flush/optimize/reopen
- [ ] Query/runtime parity:
  - runtime params (`ef`, `n_probe`, etc.) honored consistently
  - fallback behavior (indexed vs brute-force) parity with explicit tests
- [ ] Performance parity envelope:
  - measured on comparable server hardware (not laptop), with matched configs
  - target: same-order-of-magnitude QPS and latency under 1M/10M benchmark cases
- [~] Coverage parity:
  - Rust + Python compatibility suites are integrated in CI; VectorDBBench parity requires an upstream `zvec` install and is currently an opt-in local/CI job.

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
