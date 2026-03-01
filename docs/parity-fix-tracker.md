# Finch Parity Fix Tracker (One At A Time)

Goal: close the highest-impact reference vs finch parity gaps in strict sequence.

## Rules

- Only one item can be `IN PROGRESS`.
- Do not start the next item until the current item has code + tests.
- Keep each item to minimal, behavior-focused changes.

## Queue

1. [x] HNSW builder clone cleanup (`P1`)
   - Scope:
     - Remove remaining neighbor cloning in HNSW builder backlink path.
     - Focus on `get_neighbors()` clone usage during insert/build.
   - Expected impact:
     - Lower build-time allocation pressure.
     - Better construction throughput.
   - Touch points:
     - `crates/finch-core/src/algorithm/hnsw/mod.rs`
   - Validation:
     - `cargo test -p finch-core hnsw -- --nocapture` (pass)

2. [x] Multiprocess memory blow-up reduction (`P1`)
   - Scope:
     - Reduce per-process duplicated index memory during concurrent search.
     - Prefer mmap/zero-copy loading for searcher paths where possible.
   - Expected impact:
     - Avoid laptop OOM/force-quit under higher concurrency.
     - Better stability for VectorDBBench mp runner.
   - Touch points:
     - `crates/finch-core/src/algorithm/hnsw/mod.rs`
     - `crates/finch-core/src/algorithm/flat/mod.rs`
     - `crates/finch-core/src/algorithm/ivf/mod.rs`
     - `crates/finch-db/src/segment/persisted.rs`
   - Implementation notes:
     - Introduced a zero-copy segment API (`SegmentBytes`/`SegmentArray<T>`) and updated dense searchers (FLAT/IVF/HNSW) to borrow from mmap when possible.
     - Persisted `FileStorageReader` now mmaps segment files (shared OS pages across VectorDBBench mp processes) instead of reading into per-process `Vec<u8>`.
   - Validation:
     - `cargo test -p finch-core --tests -- --nocapture` (pass)
     - `cargo test -p finch-db --tests -- --nocapture` (pass)

3. [x] Quantize + IVF `use_soar` wiring (`P2`)
   - Scope:
     - Ensure index/search paths actually honor quantize params.
     - Implement or clearly gate `use_soar` behavior in IVF.
   - Expected impact:
     - Remove inert config knobs.
     - Improve behavioral parity with reference parameter surface.
   - Touch points:
     - `crates/finch-core/src/algorithm/*`
     - `crates/finch-db/src/index/builder.rs`
     - `crates/finch-types/src/index_params.rs`
   - Implementation notes:
     - Dense vector indexes (FLAT/HNSW/IVF) now persist vectors as either raw f32 or quantized bytes depending on `quantize`, and search paths compute distances against quantized vectors (no silent no-op).
     - IVF `use_soar` now packs keys/vectors in list-major order and uses list offsets as ranges (no per-element index indirection needed at query time).
   - Validation:
     - `cargo test -p finch-core --tests -- --nocapture` (pass)
     - `cargo test -p finch-db --tests -- --nocapture` (pass)

4. [x] Query-param parity extension (`P2`)
   - Scope:
     - Add missing query-time parity options (notably refiner-related path).
     - Wire from bindings -> types -> execution path.
   - Expected impact:
     - Closer feature/API parity with reference runtime query controls.
   - Touch points:
     - `crates/finch-types/src/query.rs`
      - `finch-py/src/schema.rs`
      - `crates/finch-db/src/collection.rs`
      - `finch-node/src/doc.rs`
      - `VectorDBBench/vectordb_bench/backend/clients/finch/config.py`
      - `VectorDBBench/vectordb_bench/backend/clients/finch/finch.py`
   - Implementation notes:
     - Added `use_refiner` + `refiner_k` to runtime `QueryParams` and plumbed through Python/Node bindings.
     - Implemented a refiner pass in `Collection::query()` that recomputes exact distances using stored vectors and reranks a bounded candidate set (chunked fetch to limit peak memory).
   - Validation:
     - `cargo test -p finch-db --tests -- --nocapture` (pass)
     - `cargo check -p finch-py` (pass)

5. [x] Bench QPS fast path (skip full doc fetch) (`P1`)
   - Scope:
     - Avoid extracting full Arrow docs (all scalar + vector fields) during VectorDBBench search.
     - Add a pk-only projection path and make the bench client request no fields.
   - Expected impact:
     - Large QPS improvement (bench currently pays a per-query Arrow decode cost just to read `pk`).
   - Touch points:
     - `crates/finch-storage/src/forward.rs`
     - `crates/finch-db/src/collection.rs`
     - `VectorDBBench/vectordb_bench/backend/clients/finch/finch.py`
   - Validation:
     - `cargo test -p finch-db --tests -- --nocapture` (pass)

6. [x] Bench config/bindings parity (IVF `use_soar`, invert range-opt, HNSW aliases) (`P2`)
   - Scope:
     - Expose IVF `use_soar` in Python bindings and VectorDBBench config/client.
     - Expose invert-index `enable_range_optimization` knob in Python bindings and match reference bench schema defaults.
     - Accept reference-style HNSW config names (`M`, `ef_search`) as aliases in finch bench config.
   - Expected impact:
     - Allows running equivalent configs across reference and finch without silent knob drops.
     - Reduces confusing “reference config works, finch ignores it” situations.
   - Touch points:
     - `finch/finch-py/src/schema.rs`
     - `VectorDBBench/vectordb_bench/backend/clients/finch/config.py`
     - `VectorDBBench/vectordb_bench/backend/clients/finch/finch.py`
   - Validation:
     - `python -c "import finch; finch.IvfIndexParam(n_list=0,n_iters=10,use_soar=True)"` (imports)
     - `python -m unittest tests.test_finch_reference_parity -q`

7. [x] HNSW search perf: remove per-query `HashSet` visited (`P1`)
   - Scope:
     - Replace `HashSet` visited tracking in HNSW builder/searcher beam-search with a thread-local stamp array (`VisitedList`).
   - Expected impact:
     - Significant QPS improvement (hashing was dominating on high-dim queries).
     - Lower per-query allocations.
   - Touch points:
     - `crates/finch-core/src/algorithm/hnsw/mod.rs`
   - Validation:
     - `cargo test -p finch-core hnsw -- --nocapture` (pass)

8. [x] WAL durability parity: versioned WAL files + fsync knobs (`P1`)
   - Scope:
     - Version WAL by writing-segment id (avoid replaying stale WAL after flush).
     - Add WAL flush/fsync cadence knobs to global config and bindings.
     - Add migration support for legacy `wal.log`.
   - Expected impact:
     - Fix potential duplicate replay after crash between manifest flush and WAL truncation.
     - Make durability/throughput tradeoffs explicit and configurable.
   - Touch points:
     - `crates/finch-db/src/collection.rs`
     - `crates/finch-types/src/config.rs`
     - `finch-py/src/lib.rs`
     - `finch-node/src/collection.rs`
     - `finch-node/index.d.ts`
   - Validation:
     - `cargo test -p finch-db --tests -- --nocapture` (pass)

8. [x] Query-param parity: `radius`, `is_linear`, refiner `scale_factor` (`P2`)
   - Static analysis notes (reference):
     - `QueryParams` includes `radius`, `is_linear`, and `is_using_refiner` (plus per-index fields). See `reference/src/include/reference/db/query_params.h`.
     - Engine query-param conversion forwards `radius`/`is_linear` and refiner params. See `reference/src/db/index/column/vector_column/engine_helper.hpp`.
   - Static analysis notes (finch):
     - `finch_types::QueryParams` currently only exposes `{ef, n_probe, use_refiner, refiner_k}`. See `crates/finch-types/src/query.rs`.
   - Scope:
     - Add `radius: Option<f32>` and `is_linear: Option<bool>` to `finch_types::QueryParams`.
     - Add `refiner_scale_factor: Option<f32>` (reference uses scale-factor for IVF/FLAT refiner; finch currently uses `refiner_k`).
     - Binding parity: expose these in `finch-py` and `finch-node`.
     - Execution parity:
       - `radius`: post-filter refined distances (or approximate if no refiner) to `dist <= radius`.
       - `is_linear`: force FLAT scan path even when an index exists.
       - `refiner_scale_factor`: when refiner is enabled and `refiner_k` is not set, map `refiner_k = ceil(topk * refiner_scale_factor)`; apply for IVF/FLAT (reference notes HNSW has no scale_factor). See `reference/src/db/index/column/vector_column/combined_vector_column_indexer.cc`.
   - Validation:
     - Integration: `crates/finch-db/tests/integration_test.rs` covers radius filtering + linear override.
     - Unit: `crates/finch-types/src/query.rs` covers `effective_refiner_k()` scale-factor mapping.
   - Implementation notes:
     - Implemented in finch (types + bindings + execution path); see items 4 and 13 for wiring and defaults.
   - Validation:
     - `cargo test -p finch-db --tests -- --nocapture` (pass)

9. [x] Schema/index-param validation parity (quantize + metric constraints) (`P2`)
   - Static analysis notes (reference):
     - Dense/sparse vector types and quantize types are validated; IVF+IP has extra constraints. See `reference/src/db/index/common/schema.cc`.
   - Static analysis notes (finch):
     - `CollectionSchema::validate()` checks mostly structural constraints, not index-param compatibility. See `crates/finch-types/src/schema.rs`.
   - Scope:
     - Validate quantize type compatibility per vector data type.
     - Validate metric constraints for sparse vectors and IVF+IP (if applicable in finch types).
     - Match reference error behavior for invalid schemas.
   - Validation:
     - Add tests in `crates/finch-types` and/or `crates/finch-db` mirroring reference schema tests.
   - Implementation notes:
     - Added reference-style collection/field name validation (ASCII `[a-zA-Z0-9_-]` with length bounds) and dense dim bounds `(0,20000]`.
     - Enforced reference-like supported vector data types:
       - Dense: `VectorFp32|VectorFp16|VectorInt8`
       - Sparse: `SparseFp32|SparseFp16`
     - Enforced index/metric constraints:
       - Sparse vectors: only `FlatSparse|HnswSparse`, metric must be `InnerProduct`.
       - Dense vectors: only `Flat|Hnsw|Ivf`.
       - Scalars: only `Invert`.
       - IVF + IP: only `VectorFp32|VectorFp16`.
     - Quantize compatibility:
       - Dense `VectorFp32`: allows `Fp16|Int4|Int8` (reference parity).
       - Sparse quantize: supported for `SparseFp32 -> Fp16` (see item 26).
   - Touch points:
     - `crates/finch-types/src/schema.rs`
   - Validation:
     - `cargo test -p finch-types --tests -- --nocapture` (pass)
     - `cargo test -p finch-db --tests -- --nocapture` (pass)

10. [x] HNSW builder memory layout parity (avoid `Vec<Vec<...>>` blow-up) (`P1`)
   - Static analysis notes (finch):
     - `HnswBuilder` stores vectors as `Vec<Vec<f32>>` and neighbor lists as nested `Vec<Vec<u32>>`, which is allocator-heavy and can OOM/crash on 1M-scale workloads. See `crates/finch-core/src/algorithm/hnsw/mod.rs`.
   - Scope:
     - Store builder vectors in a single contiguous `Vec<f32>` (row-major) or quantized bytes (depending on params).
     - Store `l0_neighbors` as a flat `Vec<u32>` (count × 2m).
     - Store upper neighbors in a compact representation aligned with on-disk format to avoid nested allocations.
   - Expected impact:
     - Much lower peak RSS and allocator pressure during build.
     - Unblocks 1M-scale runs on developer machines and narrows perf gap to reference.
   - Validation:
     - `cargo test -p finch-core hnsw -- --nocapture`
     - Add a stress-ish unit test that inserts e.g. 200k small-dim vectors without pathological allocation growth (best-effort).
   - Implementation notes:
     - Dense `HnswBuilder` now stores:
       - vectors as a flat row-major `Vec<f32>` (no per-node `Vec` allocation)
       - l0 neighbors as a flat `Vec<u32>` (count × 2m)
       - upper neighbors as `{offsets: Vec<u32>, neighbors: Vec<u32>}` per level (offsets aligned to node_id; absent nodes use `u32::MAX`)
     - On-disk upper-neighbor encoding remains sparse: nodes without a slot at a given level serialize with `nb_count=0`.
   - Touch points:
     - `crates/finch-core/src/algorithm/hnsw/mod.rs`
   - Validation:
     - `cargo test -p finch-core hnsw -- --nocapture` (pass)
     - `cargo test -p finch-db --tests -- --nocapture` (pass)

11. [x] HNSW neighbor selection heuristic parity (`P2`)
   - Static analysis notes (finch):
     - `select_neighbors()` is currently `take(m)` (no diversification heuristic). See `crates/finch-core/src/algorithm/hnsw/mod.rs`.
   - Scope:
     - Implement the standard HNSW heuristic neighbor selection (diversified graph) for both build and backlink pruning.
     - Keep `m0 = 2m` behavior for level 0.
   - Expected impact:
     - Better recall/latency tradeoffs on large datasets.
     - More stable behavior across distributions (closer to mature engines like reference/Proxima).
   - Validation:
     - Add recall regression tests on a medium synthetic dataset (not just tiny unit tests).
   - Implementation notes:
     - Implemented the standard HNSW diversification heuristic:
       - Candidates are processed in increasing distance-to-query order.
       - A candidate `c` is accepted iff for all already-selected `s`, `dist(c,s) >= dist(c,query)`.
     - Applied in both:
       - `select_neighbors()` during insertion
       - backlink pruning in `add_backlink()` when a neighbor list is full
   - Touch points:
     - `crates/finch-core/src/algorithm/hnsw/mod.rs`
   - Validation:
     - `cargo test -p finch-core hnsw -- --nocapture` (pass)
     - `cargo test -p finch-db --tests -- --nocapture` (pass)

12. [x] IVF search efficiency parity (`P2`)
   - Static analysis notes (finch):
     - Centroid selection sorts all `n_list` distances each query. See `crates/finch-core/src/algorithm/ivf/mod.rs`.
   - Scope:
     - Use partial selection (`select_nth_unstable_by`) or a small heap to pick `n_probe` without full sort.
     - Consider `metric.batch_distance()` for centroid distance computation.
   - Validation:
     - Unit test: centroid selection returns same set as full sort.
   - Implementation notes:
     - Replaced full sort with `select_nth_unstable_by` partition + sort of the `k=n_probe` prefix (`topk_by_distance`).
   - Touch points:
     - `crates/finch-core/src/algorithm/ivf/mod.rs`
   - Validation:
     - `cargo test -p finch-core ivf -- --nocapture` (pass)
     - `cargo test -p finch-db --tests -- --nocapture` (pass)

13. [x] Default values parity (HNSW/IVF params + query params) (`P2`)
   - Static analysis notes (reference):
     - Defaults are defined in `reference/src/include/reference/core/interface/constants.h`:
       - HNSW: `m=50`, `ef_construction=500`, `ef_search=300`
       - IVF: `nprobe=10` (query default)
       - Refiner: `scale_factor=10` (Flat/IVF query params)
   - Static analysis notes (finch):
     - `HnswIndexParams::new()` defaults to `m=16`, `ef_construction=200`. See `crates/finch-types/src/index_params.rs`.
     - `QueryParams` defaults to `None` (no explicit ef/n_probe), which can diverge from reference defaults. See `crates/finch-types/src/query.rs`.
   - Scope:
     - Align finch defaults to reference where reasonable (or explicitly document intentional deltas).
   - Validation:
     - Tests that omit explicit params should behave equivalently across reference/finch compatibility suite.
   - Implementation notes:
     - Updated finch defaults:
       - `HnswIndexParams::new()` now defaults to `m=50`, `ef_construction=500` (reference parity).
       - `HnswSearcher` now defaults to `ef_search=300` (previously reused `ef_construction`).
       - `IVF n_probe` default in persisted search path is now `10` (was `64`).
       - `HnswSparse` ef default in persisted search path is now `300` (was `64`).
     - Refiner default scale-factor already matches reference behavior via `QueryParams::effective_refiner_k()` fallback = `topk*10`.
   - Touch points:
     - `crates/finch-types/src/index_params.rs`
     - `crates/finch-core/src/algorithm/hnsw/mod.rs`
     - `crates/finch-db/src/segment/persisted.rs`
   - Validation:
     - `cargo test -p finch-types --tests -- --nocapture` (pass)
     - `cargo test -p finch-core --tests -- --nocapture` (pass)
     - `cargo test -p finch-db --tests -- --nocapture` (pass)

14. [x] Invert-index on-disk path alignment (`P2`)
   - Static analysis notes (finch):
     - `WritingSegment::new_with_invert()` created RocksDB dirs at `base/seg_{id}_{field}_invert`, but `dump()` reported invert paths as `base/seg_{id}/{field}_invert`. This mismatch means invert indexes were never actually persisted in the segment directory layout, and could also contribute to confusing lock file paths (e.g. `/.../seg_5_id_invert/LOCK`).
   - Scope:
     - Align invert RocksDB directory layout with `dump()` metadata: `seg_{id}/{field}_invert`.
   - Touch points:
     - `crates/finch-db/src/segment/writing.rs`
   - Validation:
     - `cargo test -p finch-db --tests -- --nocapture` (pass)

15. [x] reference `bf_pks` query restriction parity (`P3`)
   - Static analysis notes (reference):
     - Internal vector-column query params support `bf_pks` (segment-level brute-force PK restriction). See `reference/src/db/index/column/vector_column/vector_column_params.h`.
   - Static analysis notes (finch):
     - finch query path has no equivalent for “restrict brute-force to a PK list”.
   - Scope:
     - Add an optional query param to restrict candidate doc_ids by PK list and run a restricted brute-force over those docs (even if an index exists).
     - Start with dense vectors + single list (match reference’s current “size > 1 not supported” behavior).
   - Validation:
     - Add a unit/integration test that sets `bf_pks` and confirms only those PKs can appear in results.
   - Touch points:
     - `crates/finch-types/src/query.rs`
     - `crates/finch-db/src/collection.rs`
     - `finch-py/src/schema.rs`
     - `finch-py/src/doc.rs`
     - `finch-node/src/doc.rs`
     - `finch-node/index.d.ts`
   - Validation:
     - `cargo test -p finch-db --tests -- --nocapture` (pass)
     - `cargo check -p finch-py` (pass)
     - `cargo check -p finch-node` (pass)

16. [x] VectorQuery validation parity (topk/output fields/dim bounds) (`P3`)
   - Static analysis notes (reference):
     - Validates `topk <= kMaxQueryTopk` and `output_fields.len <= kMaxOutputFieldSize`. See `reference/src/db/index/common/doc.cc`.
     - Validates dense query vector dimension matches schema dimension and dense-vector data type. See `reference/src/db/index/common/doc.cc`.
     - Sparse query indices size is bounded by `kSparseMaxDimSize`. See `reference/src/db/common/constants.h` + `reference/src/db/index/common/doc.cc`.
   - Static analysis notes (finch):
     - Query validation is minimal; some invalid queries fail later or behave inconsistently.
   - Scope:
     - Enforce reference-like query bounds:
       - `topk <= 1024`
       - `output_fields.len <= 1024` when set
       - Dense query vector length must equal schema dimension
       - Sparse indices length bounded (best-effort parity with `kSparseMaxDimSize=4096`)
   - Validation:
     - Add tests for invalid topk, invalid output_fields size, and dimension mismatch.
   - Touch points:
     - `crates/finch-db/src/collection.rs`
     - `crates/finch-db/tests/integration_test.rs`
   - Validation:
     - `cargo test -p finch-db --tests -- --nocapture` (pass)

17. [x] Doc validation parity (pk regex + required fields) (`P3`)
   - Static analysis notes (reference):
     - Validates PK presence + regex, field existence vs schema, and non-nullable field presence. See `reference/src/db/index/common/doc.cc`.
   - Static analysis notes (finch):
     - Insert/upsert/update paths do not validate doc PK format or required schema fields up front.
   - Scope:
     - Validate PK non-empty and allowed characters/length (reference `DOC_PK_REGEX` parity).
     - On `insert`/`upsert`: enforce that non-nullable fields exist and are not null.
     - Reject docs that contain unknown fields not in schema.
   - Implementation notes:
     - Added `Doc::validate(schema, is_update)` and enforce it in `Collection::{insert,upsert,update}` as per-doc statuses.
     - Note: in Rust tests, `vec![1.0, ...]` can infer `Vec<f64>` and fails `VectorFp32` validation; tests now use `1.0f32` literals.
   - Validation:
     - `cargo test -p finch-db --tests -- --nocapture` (pass)

18. [x] Mmap forward-store doc_id lookup without `HashMap` (`P1`)
   - Static analysis notes (finch):
     - `MmapForwardStore` built a `HashMap<doc_id, (batch,row)>` for every persisted segment open.
     - Under VectorDBBench multi-process search, that map gets duplicated per process and can dominate RSS for large segments.
   - Scope:
     - Replace the `HashMap` with a batch-range index plus per-batch row lookup (fast guess + binary search).
   - Expected impact:
     - Lower per-process memory for read-only opens (better laptop stability).
     - Faster open time for large segments (less work at init).
   - Touch points:
     - `crates/finch-storage/src/forward.rs`
   - Validation:
     - `cargo test -p finch-storage --tests -- --nocapture` (pass)
     - `cargo test -p finch-db --tests -- --nocapture` (pass)

19. [x] Refiner exact-distance compute without full doc extraction (`P1`)
   - Static analysis notes (reference):
     - Vector query/refiner operates at the vector-index layer; it does not require decoding full forward docs for rerank.
     - See `reference/src/db/index/column/vector_column/combined_vector_column_indexer.cc` (refiner uses a reference indexer) and `engine_helper.hpp` (engine query params include refiner).
   - Static analysis notes (finch):
     - Finch refiner path fetched full Arrow docs and re-parsed vector columns into `Vec<f32>` just to compute exact distances.
   - Scope:
     - Add a forward-store helper to compute exact distances directly from the `__vec__{field}` Arrow column bytes.
     - Use it in `Collection::query()` refiner path for persisted segments.
   - Expected impact:
     - Lower CPU and allocation pressure for refiner-enabled queries.
     - Less memory churn under VectorDBBench at higher candidate sizes.
   - Touch points:
     - `crates/finch-storage/src/forward.rs`
     - `crates/finch-db/src/segment/persisted.rs`
     - `crates/finch-db/src/collection.rs`
   - Validation:
     - `cargo test -p finch-db --tests -- --nocapture` (pass)

20. [x] Score semantics parity (IP returns similarity, not negative distance) (`P2`)
   - Static analysis notes (reference):
     - Search results are sorted by metric semantics: L2/COSINE smaller is better, IP larger is better. See `reference/src/db/index/column/vector_column/combined_vector_column_indexer.cc`.
   - Static analysis notes (finch):
     - Finch internal indexes use a "distance-like" score where smaller is always better (IP is stored as `-dot`).
     - That was leaking to the public `Doc.score` field.
   - Scope:
     - Keep internal distance-like scores for ranking, but convert at the output boundary:
       - `InnerProduct`: `public_score = -dist` (dot similarity)
       - others: `public_score = dist`
   - Touch points:
     - `crates/finch-db/src/collection.rs`
   - Validation:
     - `cargo test -p finch-db --tests -- --nocapture` (pass)

21. [x] Forward store IPC batching parity (`kMaxRecordBatchNumRows=4096`) (`P1`)
   - Static analysis notes (reference):
     - Arrow record batches are bounded (`kMaxRecordBatchNumRows=4096`). See `reference/src/db/common/constants.h`.
   - Static analysis notes (finch):
     - Finch wrote a single huge Arrow IPC record batch per segment flush, which spikes memory on large loads (1M-scale) and makes open/decode less incremental.
   - Scope:
     - Write Arrow IPC forward store as multiple record batches of <=4096 rows.
   - Touch points:
     - `crates/finch-storage/src/forward.rs`
   - Validation:
     - `cargo test -p finch-storage --tests -- --nocapture` (pass)
     - `cargo test -p finch-db --tests -- --nocapture` (pass)

22. [x] Write batch size limit parity (`kMaxWriteBatchSize=1024`) (`P3`)
   - Static analysis notes (reference):
     - Collection write paths reject batches larger than `kMaxWriteBatchSize` (1024). See `reference/src/db/collection.cc` and `reference/src/db/common/constants.h`.
   - Static analysis notes (finch):
     - Finch accepted arbitrarily large `insert/upsert/update` batches.
   - Scope:
     - Reject `docs.len() > 1024` for `insert/upsert/update` (fail the call).
   - Touch points:
     - `crates/finch-db/src/collection.rs`
     - `crates/finch-db/tests/integration_test.rs`
   - Validation:
     - `cargo test -p finch-db --tests -- --nocapture` (pass)

23. [x] SQL analyzer parity: `CONTAIN_*` restrictions + list size bound (`MAX_ARRAY_FIELD_LEN=32`) (`P2`)
   - Static analysis notes (reference):
     - `contain_any`/`contain_all` are only valid for array-typed fields, and array-typed fields only support `contain_*`.
     - RHS must be a list, list length must be <=32 (`MAX_ARRAY_FIELD_LEN`).
     - See `reference/src/db/sqlengine/analyzer/query_node_walker.cc`.
   - Static analysis notes (finch):
     - Finch supports `CONTAIN_ANY/ALL`, but does not enforce the 32-element bound and may accept incompatible field/op combinations.
   - Scope:
     - Add list length guard and stricter op/type validation for `contain_*`.
   - Touch points:
     - `crates/finch-db/src/sqlengine/*`
     - `crates/finch-db/tests/integration_test.rs`
   - Validation:
     - Add a test that `contain_any` with 33 list items is rejected.
   - Implementation notes:
     - Enforced `values.len() <= 32` for `ContainAny/ContainAll`.
     - Reject `Compare`/`IN` against array-typed fields (array fields only support `contain_*`).
   - Validation:
     - `cargo test -p finch-db --tests -- --nocapture` (pass)

24. [x] Invert-index filter pushdown (avoid per-candidate doc fetch) (`P1`)
   - Static analysis notes (reference):
     - Filter planning routes predicates to inverted index when available, reducing per-candidate forward decoding.
   - Static analysis notes (finch):
     - Vector search filter path uses `DocFilterEvaluator` which fetches docs from Arrow during candidate evaluation; invert index is not used to prefilter candidates.
   - Scope:
     - For simple predicates (`=`, `IN`, numeric ranges when range optimization enabled), compute a candidate bitmap from invert index and pass it as a cheap filter to vector indexes.
   - Touch points:
     - `crates/finch-db/src/invert.rs`
     - `crates/finch-db/src/collection.rs`
     - `crates/finch-db/src/segment/persisted.rs`
   - Validation:
     - Add a targeted perf-ish regression test (counts doc-fetch calls) or correctness tests ensuring the candidate set matches invert results.
   - Implementation notes:
     - Persisted segments now open invert indexes read-only and plan a conservative allowlist bitmap for `=` / `IN` (AND/OR supported when safe).
     - When the filter is fully pushdownable, search uses an allowlist-only filter (no per-candidate forward-store fetch).
     - Added unit tests covering string equality encoding and prefilter AND/OR semantics.

25. [x] Composite IVF (L1/L2 sub-index composition) parity (`P3`)
   - Static analysis notes (reference):
     - IVF index params can include nested L1/L2 index params (e.g. SCANN preset). See `reference/src/include/reference/core/interface/index_param_builders.h`.
   - Static analysis notes (finch):
     - Finch IVF is single-stage + optional refiner; no nested index composition surface.
   - Scope:
     - Decide on a minimal finch representation (or explicitly mark "won't match") and implement enough to run SCANN-like configs.
   - Implementation notes:
     - Added `IvfIndexParams.l1_index: Option<Box<IndexParams>>` surface to represent nested L1.
     - Implemented a 2-level IVF layout when `l1_index=IVF` and `use_soar=true`:
       - Outer IVF partitions as before.
       - Within each outer cell, vectors are reordered by an inner kmeans partition; inner centroids + per-cell offsets are persisted.
       - Query probes a subset of inner cells per outer cell and scans only those candidates.
     - Schema validation now enforces composite IVF constraints (SOAR required, 1-level depth, metric/quantize match).
   - Validation:
     - Added finch-core unit test that builds/loads/searches a composite IVF index.

26. [x] Sparse quantization parity (`SparseFp32 -> Fp16`) (`P3`)
   - Static analysis notes (reference):
     - reference allows sparse fp32 vectors quantized to fp16.
   - Static analysis notes (finch):
     - finch schema validation currently rejects sparse quantization to avoid accepting an inert knob.
   - Scope:
     - Implement sparse fp16 storage + distance compute (or remove the knob entirely from finch surface).
   - Implementation notes:
     - Persist sparse vectors into the Arrow forward store as `__svec__{field}` so persisted segments can rebuild/query sparse indexes after flush/reopen.
     - Implement fp16 encoding for sparse index storage (FlatSparse/HnswSparse) and support querying against fp16-stored vectors.
     - Align sparse index score semantics with finch/reference internals (distance-like = negative inner product).
     - Relax schema validation to allow `SparseFp32` with `quantize=Fp16`.
   - Validation:
     - Added integration test: sparse FLAT fp16 index survives flush + reopen.

27. [x] Index lifecycle parity tests (create/drop/rebuild + fallbacks) (`P2`)
   - Static analysis notes (reference):
     - DDL behavior around indexed vs brute-force fallbacks is tested and stable.
   - Static analysis notes (finch):
     - Some DDL semantics exist, but coverage is spotty for dense/sparse families and fallback paths.
   - Scope:
     - Add explicit tests around:
       - `create_index` rebuild semantics
       - `drop_index` persistence across reopen
       - force-linear `is_linear` override vs index presence
   - Implementation notes:
     - Added integration tests covering:
       - `create_index` no-op vs rebuild behavior (type change requires `rebuild=true`)
       - `drop_index` persistence across reopen + on-disk index dir removal
       - `QueryParams.is_linear=true` continues to work even when an index exists
   - Validation:
     - `cargo test -p finch-db --tests` (pass)

28. [x] `MetricType::MipsL2` parity (localized spherical injection) (`P1`)
   - Problem:
     - Finch previously treated `MipsL2` as plain L2 in multiple code paths (core metric, HNSW distance branches, quantized distance, and brute-force/refiner fallbacks).
     - This breaks parity with reference, which defines `MIPSL2` via *localized spherical injection* distance (not Euclidean).
   - reference reference:
     - `src/ailego/math/mips_euclidean_distance_matrix.h` (`ComputeSphericalInjection`, `e2 == 0.0` branch)
     - `src/core/metric/mips_euclidean_metric.cc` (`Injection::kLocalizedSpherical` uses `e2=0.0f`)
   - Implementation notes:
     - Implemented the reference distance formula everywhere a dense distance is computed:
       - `dist = 2 - 2 * ip(a,b) / max(||a||^2, ||b||^2)`
     - Updated quantized distance callers (Flat/HNSW/IVF) to pass a precomputed `query_sq_norm` for Cosine/MipsL2 so we don’t pay an extra O(dim) pass per candidate.
   - Touch points:
     - `crates/finch-core/src/metric/mod.rs`
     - `crates/finch-core/src/simd/mod.rs`
     - `crates/finch-core/src/simd/scalar.rs`
     - `crates/finch-core/src/quantizer/mod.rs`
     - `crates/finch-core/src/algorithm/flat/mod.rs`
     - `crates/finch-core/src/algorithm/hnsw/mod.rs`
     - `crates/finch-core/src/algorithm/ivf/mod.rs`
     - `crates/finch-storage/src/forward.rs`
     - `crates/finch-db/src/segment/persisted.rs`
     - `crates/finch-db/tests/integration_test.rs`
     - `crates/finch-storage/src/forward.rs` (tests)
   - Validation:
     - `cargo test --workspace --all-targets` (pass)

## Status

- Current: `DONE`
- Next item to execute: `NONE`

## Indexing Static Analysis Snapshot (2026-02-23)

This is a code-based parity diff summary (no runtime measurement assumptions):

- reference delegates dense indexing/search to Proxima (core_interface) via builders + query-param conversion:
  - `reference/src/db/index/column/vector_column/engine_helper.hpp`
- finch implements FLAT/HNSW/IVF in Rust and persists them in its own segment format:
  - `crates/finch-core/src/algorithm/*`
  - `crates/finch-db/src/index/builder.rs`

Main *behavior-surface* gaps identified:

- (Resolved) Query knobs (`radius`, `is_linear`, refiner `scale_factor`) added to finch types/bindings and execution path.
- (Resolved) Schema validation around quantization + metric/data-type constraints added.
- (Resolved) Default values aligned (HNSW `m`/`ef_construction`/`ef_search`, IVF `nprobe`).

Main *engineering/perf* gaps identified (likely contributors to “finch much worse than reference”):

- (Resolved) HNSW builder no longer uses nested `Vec<Vec<_>>` layouts for dense vectors/neighbors.
- (Resolved) IVF centroid selection avoids full sort per query.
- (Resolved) HNSW neighbor selection heuristic implemented (diversified graph).

Additional (lower-priority) parity gaps worth tracking:

- (Resolved) reference query path supports per-query brute-force pk restrictions (`bf_pks`) as part of the internal query params plumbing. Finch implements `QueryParams.bf_pks` for dense queries and validates it with integration tests.
- Proxima IVF index params include optional L1/L2 sub-index composition (`WithL1Index`, `WithL2Index`). See `reference/src/include/reference/core/interface/index_param_builders.h`. Finch has a single-stage IVF + optional refiner; no composite index param surface yet.
