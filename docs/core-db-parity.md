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
- [ ] SQL engine parity:
  - [x] `IN` / `NOT IN` filter semantics
  - [x] `LIKE` wildcard semantics (`%`, `_`) + negation handling
  - [x] `CONTAIN_ANY` / `CONTAIN_ALL` filter semantics
  - [x] filter validation for unknown fields and literal type mismatch
  - [ ] parser/analyzer/planner behavior parity for remaining WHERE/filter edge cases
  - [ ] null semantics and advanced expression coverage
- [ ] Segment/version parity:
  - manifest and segment metadata behavior parity under flush/rotate/reopen
  - compaction/optimize semantics and version transitions
- [ ] Index lifecycle parity:
  - [ ] create/drop/rebuild behavior across FLAT/HNSW/IVF/sparse
  - [x] runtime query params honored (`ef`, `n_probe`, refiner)
  - [ ] explicit fallback parity tests (indexed vs brute-force)
- [x] Output semantics parity:
  - include vector/doc id and output field-selection behavior
- [ ] Robustness parity:
  - [x] WAL crash recovery + replay correctness (versioned `wal_{writing_segment_id}.log`)
  - [x] legacy `wal.log` migration + replay
  - [x] delete replay synchronizes `delete_suffix` in manifest
  - [ ] directory fsync coverage for all segment/id-map snapshot paths
- [ ] Coverage parity:
  - add compatibility tests by behavior area before each port step

## Current Snapshot (2026-02-23)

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
  - run with: `python3 -m pytest tests/test_finch_zvec_parity.py -q` (from `VectorDBBench/`)

## Definition Of Done (Port Completion)

Port is considered complete only when all items below are green:

- [ ] API behavior parity:
  - CRUD/query/filter semantics match zvec behavior on compatibility suite
  - index DDL lifecycle (`create/drop/rebuild`) parity across dense/sparse families
- [ ] Durability/recovery parity:
  - WAL replay and crash recovery behavior parity under kill/restart tests
  - manifest/id_map/delete snapshot transitions validated across flush/optimize/reopen
- [ ] Query/runtime parity:
  - runtime params (`ef`, `n_probe`, etc.) honored consistently
  - fallback behavior (indexed vs brute-force) parity with explicit tests
- [ ] Performance parity envelope:
  - measured on comparable server hardware (not laptop), with matched configs
  - target: same-order-of-magnitude QPS and latency under 1M/10M benchmark cases
- [ ] Coverage parity:
  - compatibility suite for all above areas integrated in CI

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
