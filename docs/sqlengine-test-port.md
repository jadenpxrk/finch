# reference `tests/db/sqlengine/*` Port Status (to Finch)

This doc exists to make the remaining “SQL/filter edge-case parity” work concrete.

Source-of-truth reference test suite (local workspace copy):

- `/Users/jaehyeongpark/Programming/finch/reference/tests/db/sqlengine`

Finch scope for parity is **externally observable behavior** (query results, validation errors, output projection).
Some reference tests validate **internal** structures (e.g. analyzer parse-tree shapes). Those are listed, but may be
“not directly portable” if Finch does not expose an equivalent internal representation.

## Ported (behavior covered in Finch)

### `simple_rewriter_test.cc`

- Covered by unit tests in:
  - `crates/finch-db/src/sqlengine/parser.rs` (tests around `rewrite_for_reference_parity()`)

### `sqlengine_test.cc`

- This file is primarily a smoke test that `SQLEngine::execute()` succeeds against a mock segment across
  forward/invert/vector/multi-segment/group-by variants.
- Covered by Finch’s broader integration test coverage of:
  - filter-only execution
  - vector query execution
  - multi-segment merges
  - group-by validation + semantics

### `contain_test.cc`

- Covered by integration tests in:
  - `crates/finch-db/tests/integration_test.rs` (`CONTAIN_*` semantics, empty-list semantics, list-size bounds)
- Covered by VectorDBBench opt-in parity expansions:
  - `VectorDBBench/tests/test_finch_reference_parity.py` + `_parity_subprocess_runner.py` (nullable arrays + `CONTAIN_*`)

### `like_test.cc`

- Covered by unit/integration tests in:
  - `crates/finch-db/src/sqlengine/executor.rs` (LIKE escape + wildcard semantics)
  - `crates/finch-db/tests/integration_test.rs` (LIKE behavior in filter-only and invert-index contexts)
- Notes:
  - reference’s “extended wildcard” behavior (prefix/suffix via invert index) is covered by Finch’s invert index tests and
    `enable_extended_wildcard` reopening tests.

### `forward_recall_test.cc` / `invert_recall_test.cc`

Recall-base dataset semantics (filter-only query behavior over a deterministic synthetic schema) are covered by:

- `crates/finch-db/tests/integration_test.rs`:
  - `test_filter_only_query_recall_base_scalar_semantics_match_reference`
  - output projection / `include_vector` / `include_doc_id` compatibility tests

### `vector_recall_test.cc`

- Covered by integration tests in:
  - `crates/finch-db/tests/integration_test.rs` (explicit “VectorRecallTest.*” parity cases, including hybrid
    invert/forward filters and sparse recall order/score expectations)

### `query_info_test.cc` (external semantics)

Externally observable aspects are covered by:

- filter parsing/validation tests in:
  - `crates/finch-db/src/sqlengine/parser.rs`
  - `crates/finch-db/tests/integration_test.rs`
- specifically:
  - double-quoted string literal acceptance
  - `IN` / `NOT IN` list validation + type mismatch errors
  - `CONTAIN_*` list-size limit (= 32) error messages
  - `array_length()` argument validation and error messages
  - “OR ancestor” restrictions around vector-condition splitting (Finch query SQL path)

### `optimizer_test.cc` (external semantics)

reference’s optimizer tests largely validate **internal planner transformations** (moving invert-cond subtrees to forward-cond).
Finch does not implement a `QueryInfo`/planner tree with the same observable surface; instead, it enforces the same
behavior at execution time via:

- inverted-index prefilter planning (`invert_prefilter_plan`)
- ratio heuristics (invert→forward) + tiny-allowlist bf-by-keys heuristics

Those behaviors are covered by:

- `crates/finch-db/src/segment/persisted.rs` unit tests (ratio-rule + bf-by-keys thresholds)
- `crates/finch-db/tests/integration_test.rs` (hybrid queries + reopen + recall-base suites)

## Still open / not directly ported

### `query_info_test.cc` (internal parse-tree shape)

The reference tests assert analyzer tree shapes like:

- `filter_cond()` root is an `and` with `left=nullptr` (vector condition placeholder)
- exact `QueryNode` operator names and list-node `text()` encodings

Finch does not expose an equivalent internal structure; parity is enforced via:

- filter parsing → `FilterExpr` (public, stable)
- execution + output results
- error messages for invalid inputs

If needed, we can add **behavioral** tests that mirror the same user-visible outcomes without asserting internal trees.
