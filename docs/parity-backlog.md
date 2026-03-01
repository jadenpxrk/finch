# Reference ↔ Finch Parity Backlog

This document is the “what’s left” checklist for getting Finch to *strictly* match reference’s externally observable behavior.

It is intentionally scoped to:
- API semantics (Rust + Python + Node bindings where applicable)
- SQL-ish filter dialect semantics + planner/executor behavior
- durability/recovery behavior + on-disk invariants
- index lifecycle semantics (create/drop/rebuild, params honored)
- performance follow-ups *only where they block parity targets*

For the authoritative in-repo parity plan and historical notes, also see:
- `core-db-parity.md`
- `parity-fix-tracker.md`
- `architecture-case-study.md`
- `sqlengine-test-port.md` (mapping of reference sqlengine tests → Finch coverage)

## What’s still open (high level)

### 1) SQL/filter edge-case parity (semantics)

Status in `core-db-parity.md`: now marked complete (externally observable semantics).

Work to finish:
- [x] Add/port reference cases for remaining WHERE/filter “weird” edge cases (parser/analyzer/planner).
  - Status is tracked in `sqlengine-test-port.md`. Remaining reference assertions are largely internal-only
    planner/tree-shape checks (not directly portable without adding a planner-debug surface).
- [x] Align invert→forward ratio heuristic with reference `ratio_rule` for range lookups:
  - use segment `doc_count` (not doc_id span)
  - exclude function-call LHS like `array_length(field) <op> N`
- [x] Align “brute-force-by-keys” thresholding with reference-style behavior (threshold computed from segment `doc_count`, not doc_id span).
- [x] Remove the “TBD” by enumerating and testing the remaining NULL-propagation cases.
  - Goal: no ambiguity — every NULL/missing interaction has a test that matches reference.
- [x] Accept unquoted identifiers that start with digits and/or contain `-` in both filters and SQL (reference `REGULAR_ID` parity).
  - [x] Port additional `simple_rewriter_test.cc` rewrite/simplification edge cases (parenthesized OR merges, empty string literals, mixed contain-empty + EQ-or rewrites).

### 2) Segment/version parity (compaction/optimize transitions)

Status in `core-db-parity.md`: now marked complete for the enumerated crash-window + reopen cases.

Work to finish:
- [x] Add crash-window + reopen tests specifically around optimize/compaction version transitions:
  - [x] latest-manifest corruption behavior (reference fails on corrupt max-id manifest)
  - [x] delete bitmap suffix changes (missing snapshot fails fast on open)
  - [x] id_map snapshot rotations (active checkpoint is not deleted)
  - [x] manifest suffix changes (rolling `manifest.N` behavior + tmp-file crash window)
- [x] Confirm optimize semantics match reference for:
  - [x] delete-ratio rebuild threshold behavior
  - [x] tombstone retention vs rebuild compaction
  - [x] segment id allocation + directory removal behavior

### 3) Runtime scale / performance parity envelope

Status in `core-db-parity.md`: now marked complete for the code-level parity envelope (threading/locking behavior).

Work to finish (non-exhaustive):
- [x] High-concurrency query saturation: identify/relieve the dominant bottlenecks (lock contention, memory bandwidth, thread pool sizing).
  - Addressed the dominant lock contention point (`writing_segment`) and added a high-concurrency regression test.
  - Finch now uses dedicated Rayon **query**/**optimize** pools (no global Rayon pool dependency), so configured thread counts are honored regardless of other crates initializing Rayon first.
- [x] Sparse HNSW performance follow-ups (from `architecture-case-study.md`):
  - [x] mmap-backed sparse vector views (compute dot directly over encoded bytes)
  - [x] sparse vector canonicalization (sort + dedup) on write/query
  - [x] faster visited-set acceleration (`VisitedList` stamp array)
  - [x] pruning heuristic alignment with reference’s sparse HNSW behavior/limits

### 4) CI parity gates

Status in `core-db-parity.md`: parity vs upstream reference remains opt-in.

Work to finish:
- [x] Decide CI policy for upstream reference parity: keep as opt-in (manual `workflow_dispatch`) with two-interpreter subprocess mode when an installable reference is provided.
- [x] Expand VectorDBBench parity coverage beyond the current small filter subset.
  - [x] Add an opt-in subprocess parity suite that creates a custom collection with nullable scalar + nullable array fields and validates `IS NULL`, `CONTAIN_*`, and `array_length()` semantics.
  - [x] Extend the opt-in suite to cover incremental insert + optimize + reopen parity for the same custom schema.

## Concrete “next” queue (recommended execution order)

No known open reference parity deltas remain in-repo at this point. Keep this section as a future “next queue” if new upstream reference behaviors are introduced.

## Notes (2026-03-01)

- `finch-py/src/stats.rs` defines a `CollectionStats` Python constructor (`CollectionStats()`), matching upstream reference’s Python binding surface.
- `finch-py/src/types.rs` keeps `Status` objects truthy regardless of code; upstream tests use `assert bool(result)` as a “not None” check even for `NOT_FOUND`/`ALREADY_EXISTS`.
- `finch-py/python/finch/typing/__init__.py` provides reference-style `Status.*` factory helpers (`NotFound`, `Unavailable`, `NotSupported`, etc.), mapped to the closest Finch status codes where Finch doesn’t have an exact match.
- `finch-py/python/finch/model/param/vector_query.py` aligns `VectorQuery._validate()` with upstream reference: placeholder queries like `VectorQuery(field_name="v")` are allowed at validate time (they may still fail later during build if no `id`/`vector` exists).
- `finch-py/python/finch/model/convert.py` accepts the upstream positional signature for `convert_to_cpp_doc(doc, collection_schema)` (Finch previously used a keyword-only arg).
- Python readonly mutation errors now match upstream reference’s expectations across interpreters:
  - `FieldSchema`/`VectorSchema` mutation attempts raise `AttributeError("can't set attribute")` (instead of `FrozenInstanceError("cannot assign to field ...")`).
  - Pybind11-exposed param/option objects (`InvertIndexParam`, `CollectionOption`, `QueryParam`, etc.) raise `AttributeError("can't set attribute")` (instead of the pybind11 default `"... is not writable"` wording).
- Finch’s unittest suite includes “reference parity” tests derived from upstream reference’s Python suite, but they run against `import finch` only (no `reference` import shim).
- Finch extension modules now match upstream reference’s error handling/messages for common failure modes:
  - `finch-py/python/finch/extension/openai_function.py` (API error vs unexpected error; invalid response parsing)
  - `finch-py/python/finch/extension/sentence_transformer_function.py` (model loading failures + ModelScope import guidance)
  - `finch-py/python/finch/extension/bm25_embedding_function.py` (dashtext import/build failures)
  - `finch-py/python/finch/extension/qwen_embedding_function.py` (Qwen sparse embedding response validation + positive-weight filtering; error messages aligned to upstream reference tests)
  - `finch-py/python/finch/extension/sentence_transformer_embedding_function.py` (DefaultLocalDenseEmbedding wraps inference failures as `RuntimeError("Failed to generate embedding: ...")`; DefaultLocalSparseEmbedding filters positive weights only and wraps inference failures as `RuntimeError("Failed to generate sparse embedding: ...")`)
  - `finch-py/python/finch/extension/sentence_transformer_rerank_function.py` (DefaultLocalReRanker loads CrossEncoder with upstream-style errors and wraps inference failures as `RuntimeError("Failed to compute rerank scores: ...")`)
