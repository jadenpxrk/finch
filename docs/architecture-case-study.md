# Finch Architecture Case Study (reference → Rust)

Finch’s goal is strict behavioral parity with reference (API semantics, query/filter semantics, durability/recovery behavior, and index lifecycle), while being Rust-native end-to-end (no “build a C++ core then bind to it” bottleneck).

This document is a living case study of the *architectural decisions* made while reimplementing reference in Rust, including the tradeoffs, invariants, and where Finch intentionally diverges internally while preserving externally observable behavior.

## 1) Non‑Negotiables (Project Constraints)

1. **Behavioral parity beats internal similarity.**  
   We port *semantics*, not the exact implementation. When the internals diverge, Finch must still match reference behavior at the API boundary and in persistence/recovery edge cases.

2. **Durability is a product feature, not a best-effort.**  
   Finch treats crash recovery and on-disk invariants as first-class. WAL/manifest/id-map/delete-store interactions are validated under kill/restart tests.

3. **No “temporary” shortcuts in core paths.**  
   If a design decision introduces ambiguous invariants, hidden global state, or hard-to-debug corruption windows, it is rejected even if it’s “fast” to implement.

4. **Rust-native performance envelope.**  
   The objective is to avoid the upstream “compile C++ core” friction and still land in the same order-of-magnitude performance envelope as reference on comparable hardware.

## 2) Repository-Level Decomposition

Finch is a multi-crate Rust workspace. The split is intentional:

- **`crates/finch-types`**: public types (schema, query params, errors/status), validation rules, and compatibility knobs.
- **`crates/finch-proto`**: manifest and metadata encoding/decoding (protobuf + JSON fallback).
- **`crates/finch-storage`**: forward store and storage abstractions (Arrow IPC, mmap-backed readers).
- **`crates/finch-core`**: index algorithms (FLAT/HNSW/IVF, sparse indexes, quantization).
- **`crates/finch-db`**: the database layer (collection lifecycle, segments, WAL, versioning, SQL-ish filter engine, index lifecycle).
- **Bindings**: `finch-py` and `finch-node` expose parity-friendly surfaces.

This decomposition mirrors reference’s “core algorithm vs DB semantics vs bindings” split, but in a Rust idiom that enforces clear dependency direction (types → core/storage → db → bindings).

## 3) Persistent Storage Model (reference semantics, Rust representation)

### 3.1 Segment model

Finch follows the same high-level storage model as reference:

- A **collection** is a directory containing schema metadata, a manifest/version history, and segment directories.
- A **segment** is the unit of persistence/immutability. A “writing segment” is mutable in memory; persisted segments are read-only and reopened via memory mapping.

Key decision: Finch encodes segment forward stores as Arrow IPC and uses `mmap` in read-only paths to avoid per-process copies and to reduce multi-process memory blow-ups (important for benchmark runners and concurrent readers).

### 3.2 Manifests and versions

Finch persists a manifest describing segment membership and schema/index state. Version transitions are designed to be:

- **monotonic** (you never “half-commit” a version),
- **crash-safe** (durable checkpoints + recovery logic tolerate the crash window where “latest” may be corrupt),
- **auditable** (manifest history is not a black box).

### 3.3 WAL and crash recovery

Finch uses a write-ahead log to ensure insert/update/delete durability and replays WAL on open. Several “reference-style” behaviors are intentionally preserved:

- crash recovery is validated by subprocess kill/restart tests,
- WAL file versioning and migration behavior is explicit,
- delete suffix / delete bitmap snapshots remain consistent across flush/optimize/reopen.

## 4) Query Model: Vector search + filter planner

Finch implements a reference-compatible filter dialect and pushdown behavior:

- `IN`/`NOT IN`, `LIKE` with `%`/`_`, `CONTAIN_ANY`/`CONTAIN_ALL`,
- `IS NULL` / `IS NOT NULL` semantics with “missing treated as NULL” for pushdown,
- bounded term counts and strict operator validation for reference parity.

Architectural choice: treat filter planning/execution as a **separate engine** that produces a doc-id candidate set (or bitmap) which can be used by vector indexes, brute force, or forward-store scanning without entangling query correctness with any single index implementation.

## 5) Vector Indexes: Dense and Sparse

### 5.1 Dense families (FLAT / IVF / HNSW)

Finch-core provides:

- **FLAT**: brute-force distance with optional quantized storage.
- **IVF**: centroid partitioning + probing with parity knobs (`n_probe`, `n_list`, optional SOAR layout). (Finch-core may experiment with additional IVF compositions internally, but finch-db’s schema surface remains reference-compatible.)
- **HNSW**: multi-level proximity graph with reference-like defaults and runtime knobs (`ef`), plus memory-layout decisions to reduce build/search overhead.

Key recurring decision: the on-disk layout is designed so that persisted segments can be loaded with `mmap` and borrowed slices (`SegmentBytes`/`SegmentArray<T>`) where alignment allows, minimizing per-process copies.

### 5.2 Sparse vectors (FlatSparse / HnswSparse)

Sparse vectors are stored as variable-length payloads (`count + indices + values`) plus an offsets table. Quantization is intentionally narrow (reference parity): `SparseFp32 → Fp16` is supported, other sparse quantizers are rejected.

## 6) Case Study: Completing Sparse HNSW (Correctness + Persistence)

### 6.1 Problem statement

reference ships a real sparse HNSW implementation (streamer/searcher, multi-level graph, mmap search tests). Finch previously had a sparse HNSW builder/searcher, but:

1. **Upper levels were not persisted**, so a reopened index effectively degraded to “L0-only”.
2. **Upper neighbor storage was not aligned by node id**, which can silently corrupt neighbor lookup semantics during construction.
3. **Search ignored upper levels**, preventing the greedy descent phase that makes HNSW efficient and effective.

Even if sparse HNSW was rarely exercised in small unit tests, this is a correctness issue: it produces an index whose on-disk representation cannot support the algorithm it claims to implement.

### 6.2 Design goals

- Persist the full sparse HNSW graph (levels + upper neighbors) in a format that supports mmap and matches the dense HNSW “segment file” approach.
- Ensure upper-level neighbor slots are aligned by node id (the same invariant used by dense HNSW).
- Preserve backward compatibility for existing sparse indexes on disk (older indexes may not have upper-neighbor segments).

### 6.3 Implementation summary

Changes were made in `crates/finch-core/src/algorithm/hnsw_sparse/mod.rs`:

- **Builder representation** now mirrors the dense HNSW builder:
  - L0 neighbors are stored as a flat `count × (2*m)` array.
  - Upper neighbors are stored per level as `{offsets, neighbors}`, where `offsets[node_id]` is either `u32::MAX` (absent) or points into `neighbors`.
- **Persistence** now writes:
  - `HNSW_SPARSE_LEVELS` (level per node),
  - `HNSW_SPARSE_UPPER` (upper-neighbor blocks per level, aligned by node id).
  Existing segments (`HNSW_SPARSE_KEYS`, `HNSW_SPARSE_VECTORS`, `HNSW_SPARSE_OFFSETS`, `HNSW_SPARSE_L0`, `HNSW_SPARSE_META`) remain compatible.
- **Loader behavior**:
  - validates schema parameters (`m`, `ef_construction`, `scaling_factor`, `quantize`) against the caller’s params,
  - treats missing `LEVELS`/`UPPER` segments as an *older index format* (backward compatibility),
  - enforces consistency when an upper-neighbor segment exists (meta `max_level` must match the segment’s declared level count).
- **Searcher behavior**:
  - restores full HNSW search flow: greedy descent across levels then beam search at level 0,
  - keeps upper neighbors in `SegmentBytes` so mmap-backed readers can share OS pages.

### 6.4 Why this structure (vs “just store Vec<Vec<...>>”)?

- Node-id alignment is an invariant that prevents “shifted indexing” bugs during both build and search.
- Flat/offset-based neighbor storage allows:
  - stable on-disk encoding,
  - cheap slicing at query time,
  - straightforward mmap usage (borrowed `u32` slices when alignment permits).
- Backward compatibility is explicit and testable: missing segments are treated as “older format”, not silently interpreted as empty graphs.

## 7) How We Validate Parity

Finch follows a strict loop for each parity gap:

1. add a test that encodes the behavioral requirement,
2. implement the smallest correct change,
3. run focused tests, then widen to workspace tests and (optionally) VectorDBBench parity.

Relevant test layers:

- `crates/finch-core` unit tests for algorithm correctness and on-disk dump/load round-trips.
- `crates/finch-db` integration tests for lifecycle, durability, filter semantics, and indexed-vs-bruteforce fallbacks.
- `VectorDBBench/tests/test_finch_reference_parity.py` for side-by-side comparisons when upstream reference is available.
- A Finch-only VectorDBBench conformance suite (`tests/test_finch_reference_conformance.py`) that runs in CI against a pinned VectorDBBench revision for reproducibility.

## 8) Known Follow-Ups (Performance, not semantics)

Sparse HNSW is now structurally correct and persistent, but reference’s sparse HNSW is highly optimized (chunking, bloom-filter visitation, mmap search paths). Finch’s sparse HNSW searcher is mmap-friendly: it keeps vectors in their encoded on-disk form and computes dot products directly over the encoded bytes (no “decode all vectors on load” memory blow-up), but still has additional performance headroom vs reference.

Planned performance follow-ups (once semantic parity is locked):

- (Done) mmap-backed sparse vector views (compute dot directly over encoded bytes),
- visited-set acceleration (stamp arrays or probabilistic visitation filters),
- more faithful sparse HNSW pruning heuristics (matching reference’s neighbor pruning/limits).

## 6.5) Case Study: “Public API Parity” vs “Internal Knobs”

reference’s public Python API intentionally exposes a *small* set of stable parameters. For example:

- `HnswIndexParam` includes `{metric_type, m, ef_construction, quantize_type}` but **not** `scaling_factor`.
- `IVFIndexParam` includes `{metric_type, n_list, n_iters, use_soar, quantize_type}` but not composite/experimental sub-index wiring.
- `FlatIndexParam` includes `{metric_type, quantize_type}` but not layout choices like column-major storage.

Finch’s Rust core may still need internal tuning knobs for experimentation and performance work, but the compatibility layer must remain strict:

- Finch’s Python-facing `HnswIndexParam` now matches reference’s surface and derives `scaling_factor = m` internally (mirroring reference’s default).
- Finch’s Python-facing `IVFIndexParam` no longer accepts `l1_index` (kept as an internal-only Rust capability).
- Finch’s Python-facing `FlatIndexParam` no longer advertises `column_major`.

Design rule: **compatibility APIs should not “leak” experimental/internal configuration**, even if Finch can implement it. Otherwise, user code becomes Finch-specific and stops being a true reference drop-in.

## 6.6) Case Study: Schema‑Aware Filter Literal Normalization (Exact Numeric Semantics)

### Problem statement

reference’s SQL engine normalizes numeric literals during analysis (see `SearchCondCheckWalker::check_and_convert_value_type`): numeric literals are validated and converted into the field’s exact storage representation before execution (e.g. `Uint64` comparisons are done as `uint64`, not as `double`).

Finch originally evaluated numeric predicates by converting values to `f64` in the filter executor. That is unsafe:

- **Precision loss for large integers**: any integer larger than `2^53` cannot be represented exactly as `f64`, which can cause false matches for `=` / `IN` and incorrect ordering for `<` / `>`.
- **Float32 equality drift**: comparing a stored `f32` against an `f64` literal without casting the literal to `f32` can make `field = 0.1` unexpectedly fail (because `0.1f32` widened to `f64` is not equal to `0.1f64`).

These are correctness issues, not “edge cases”: they can surface in production with uint64 IDs, timestamps, counters, and many real-world floats.

### Decision

Finch now performs a **schema-aware normalization pass** on parsed filter expressions before execution:

- All numeric literals in `Compare` / `IN` / `CONTAIN_*` are coerced into the schema’s exact `Value` variant for that field (or element type for array fields).
- The executor performs **exact integer comparisons** (no float conversion) and compares floats in the field’s width (e.g. `f32` vs `f32`).

This matches reference’s “convert during analysis, execute with exact types” behavior while keeping Finch’s parser convenient (wide literals) and the executor fast and exact.

### Validation

Added a regression test that uses values around `2^53` and asserts that `Uint64` equality does **not** accidentally match adjacent values due to `f64` rounding (`crates/finch-db/tests/integration_test.rs`).

## 6.7) Case Study: DDL Arithmetic Expressions (AddColumn) — Grammar and Tokenization Parity

### Problem statement

reference supports “SQL-like” arithmetic expressions for `AddColumn(expression=...)`, but that expression language is **not** the same as the WHERE/filter dialect. It is a small arithmetic grammar (numbers, identifiers, `+ - * /`, parentheses, unary `+/-`, scientific notation).

Finch implements this in Rust (`crates/finch-db/src/ddl_expr.rs`) to avoid depending on Arrow’s C++ SQL expression parser, but the **details matter**:

- Tokenization must handle **no-whitespace expressions** (`1+2*3`, `id*2`) correctly.
- Scientific notation must treat `+`/`-` as part of the literal **only after** an exponent marker (`1e-3`), otherwise `1+2` can be mis-tokenized as an invalid number.
- reference’s expression parser requires numeric literals to start with a digit, so `.5` is rejected (even though many languages accept it).
- Identifiers in reference’s DDL parser are restricted to `[A-Za-z_][A-Za-z0-9_]*` (notably, `-` is not part of an identifier, and is instead parsed as subtraction).

### Decision

Finch’s DDL expression tokenizer/parser was tightened to match these behavioral edges:

- numeric scanning now implements `\d+(\.\d+)?([eE][+-]?\d+)?` and does **not** swallow operator `+/-`,
- unary `+` is supported,
- leading-dot numerics are rejected,
- identifier continuation disallows `-` so dashed field names cannot be referenced directly in DDL expressions (matching reference’s observed behavior).

This is a deliberate “parity over convenience” tradeoff: a more permissive grammar would make Finch diverge from reference in ways that are hard to debug when porting production configs.

## 6.8) Case Study: Invert Index Float/Double Prefiltering (Ordered Encoding + Finite-Only Normalization)

### Problem statement

reference’s inverted indexer supports numeric equality and range searches across integer and floating-point types (see the reference inverted-column tests for sequential/cyclic `FLOAT`/`DOUBLE`). Finch’s RocksDB-backed invert index already persisted float keys in an order-preserving encoding, but Finch intentionally disabled float literal normalization for prefilter planning (to avoid NaN/Inf edge cases).

That “safety skip” left a gap:

- float predicates (`weight >= 1.5`, `score < 0.1`) could not participate in invert-index allowlist prefiltering even when an inverted index existed,
- behavior stayed correct via forward evaluation, but the index’s capabilities were partially inert compared to reference.

### Decision

Finch now enables float normalization for inverted-index lookups with a strict rule:

- **finite-only**: only finite float literals are normalized for invert lookups; NaN/±Inf cause the planner to skip prefiltering and fall back to forward evaluation.

This matches the practical contract exercised by reference’s tests (finite numeric ranges) while keeping Finch’s behavior explicit and predictable for non-finite values.

### Ordered encoding invariant

To make RocksDB range scans meaningful, float keys are encoded into bytes that preserve numeric ordering under lexicographic comparison:

- integer types use sign-bit flips (two’s-complement order normalization),
- float types use the standard IEEE-754 “flip sign bit / invert negatives” transform so that lexicographic ordering matches numeric ordering for finite values.

### Validation

Added unit tests that:

- verify float32 range queries correctly order negative values (so `x < 0` returns only negative docs),
- verify `normalize_value` accepts float literals and enables equality/range lookups.

## 6.9) Case Study: GlobalConfig Initialization (Idempotent No-Op, No Revalidation)

### Problem statement

reference’s `GlobalConfig::Initialize` uses an atomic “first one wins” guard:

- the first call validates and installs the config, initializes logging, and initializes global resources,
- subsequent calls return `OK` immediately and do **not** re-validate the provided config.

This behavior matters for parity because the Python binding can call `init(...)` more than once in a process (or libraries can defensively call init during import). In reference, that is harmless.

Finch originally treated `initialize_global_config(...)` as “set once” and returned `AlreadyExists` on the second call. That is reasonable in a Rust library, but it is observably different from reference.

### Decision

Finch’s `finch-db::initialize_global_config` now matches reference:

- **idempotent**: repeated calls become a no-op and return `Ok(())`,
- **no revalidation**: once initialized, invalid configs provided in later calls do not produce errors (because nothing is applied).

In the presence of concurrent initialization attempts, the “losing” thread also returns success after detecting that another thread initialized the config first.

### Validation

Added a unit test that initializes the config and then calls initialization again with an intentionally invalid config, asserting that the second call is a no-op (`crates/finch-db/src/config.rs`).

## 6.10) Case Study: Memory Limit Defaults + Validation (cgroup-first, cross-platform fallback)

### Problem statement

reference’s default global config derives `memory_limit_bytes` from the runtime environment:

- prefer the container/cgroup memory limit when running under cgroups,
- otherwise fall back to machine physical memory,
- then apply `DEFAULT_MEMORY_LIMIT_RATIO` (0.8).

reference also validates `memory_limit_bytes` strictly:

- it must be **at least** `MIN_MEMORY_LIMIT_BYTES` (100MB),
- it must be **no greater than** the detected memory limit (cgroup or physical).

Finch previously treated `memory_limit_bytes=0` as “unlimited” and, on macOS (where `/sys` and `/proc` are absent), could end up with a default of 0. That is a behavioral mismatch: reference defaults to a positive memory budget and rejects 0 as invalid.

### Decision

Finch now mirrors reference:

- `finch-types` performs best-effort memory limit detection with **cgroup-first** behavior and a **cross-platform fallback** (POSIX `sysconf` on Unix, `GlobalMemoryStatusEx` on Windows),
- `finch-db` validation requires `memory_limit_bytes >= 100MB` and rejects values larger than the detected limit (when the limit can be detected).

Even though Finch’s current memory limit is an advisory budget (not a hard allocator cap), we keep reference’s validation semantics because they are externally observable and part of the compatibility contract.

### Validation

This change is exercised transitively by all tests that call `finch.init()` (Python) or `initialize_global_config(GlobalConfigData::default())` (Rust). The default config is now valid on macOS and Linux without relying on `/proc`.

## 6.11) Case Study: Invert Index Float Equality (Canonicalizing -0.0)

### Problem statement

Finch’s inverted index stores numeric terms in RocksDB using an order-preserving byte encoding so that range scans can be implemented via lexicographic iteration. For floats, this requires encoding IEEE-754 bits in a way that preserves numeric ordering.

One subtle correctness trap is **negative zero**:

- in IEEE-754, `-0.0` and `+0.0` have different bit patterns,
- but under normal float equality semantics (and reference’s behavior), `-0.0 == +0.0`.

If the inverted index encodes floats purely by bits, `field = 0.0` can fail to match documents that stored `-0.0`, because the equality lookup becomes a byte-key lookup.

### Decision

Finch canonicalizes negative zero to positive zero when:

- encoding float values into RocksDB keys, and
- normalizing float filter literals for invert-index prefiltering.

This keeps the ordered encoding invariant *and* preserves the expected equality semantics.

### Validation

Added a regression test that inserts both `-0.0f32` and `+0.0f32` and asserts that equality lookups for either literal match both docs (`crates/finch-db/src/invert.rs`).

## 6.12) Case Study: Invert Index “Multi-Search” Semantics (CONTAIN_* / NOT_CONTAIN_* / NE)

### Problem statement

reference’s inverted column indexer exposes higher-level set operations beyond simple equality:

- `NE` (“not equal”) returns all **non-null** docs except those matching the value,
- `CONTAIN_ANY` / `CONTAIN_ALL` for array fields,
- `NOT_CONTAIN_ANY` / `NOT_CONTAIN_ALL`, with specific semantics for empty lists.

Finch already supported these operators at the SQL/filter layer, but Finch’s RocksDB-backed `InvertIndex` originally only exposed `lookup_eq(...)` plus a few range/prefix helpers. That left a gap: it was harder to directly validate reference’s column-indexer behavior, and it limited future planner optimizations that could safely delegate these operations to the inverted index.

There was also a subtle internal mismatch: Finch disabled “range optimization” whenever the indexed value type was `BOOL`. That is correct for term ranges (booleans are not range-ordered in reference), but it accidentally disabled **array-length** range lookups for `ARRAY_BOOL`, which reference explicitly tests and supports.

### Decision

Finch’s `InvertIndex` now provides reference-style set operations as explicit primitives:

- `lookup_ne(...)` is defined as `is_not_null - lookup_eq(...)` (NULL never matches `!=`),
- `lookup_contain_any(...)` / `lookup_contain_all(...)` union/intersect the per-element `lookup_eq(...)` results,
- `lookup_not_contain_any(...)` / `lookup_not_contain_all(...)` are implemented as complements against `is_not_null`,
- empty-list semantics match reference’s observed behavior (`contain_any ()` is false; `contain_all ()` is `is not null`; `NOT CONTAIN_ALL ()` is false; `NOT CONTAIN_ANY ()` is `is not null`).

Internally, Finch now separates “range optimization” into two flags:

- **term range optimization** (disabled for `BOOL` terms),
- **array-length range optimization** (enabled for array fields when requested).

This keeps the safety property (“don’t pretend booleans have a total order for value ranges”) while preserving reference’s required array-length functionality.

### Validation

Ported the reference inverted-column indexer tests into Finch as direct parity tests over the RocksDB-backed `InvertIndex` (sequential numbers, cyclic numbers across integer/float types, string prefix/suffix, array numbers, and bool/bool-array semantics). See `crates/finch-db/tests/inverted_column_indexer_parity_test.rs`.

## 6.13) Case Study: WAL Replay Corruption Semantics (Stop at First Error)

### Problem statement

reference’s WAL implementation is record-framed. If a record is corrupted or truncated, the reader cannot safely re-synchronize, so reference’s tests assert a conservative behavior: WAL replay stops at the first malformed record and ignores everything after it (`wal_file_test.cc` covers first/middle/last corruption cases).

Finch initially stored WAL entries as JSON-lines (`WalEntry` per line). A naive implementation can “skip malformed lines and keep going”, but that is **not** equivalent to reference and is not the safest crash-recovery posture:

- a malformed line is often the result of a crash mid-write (truncated last line),
- continuing after a malformed line can apply operations that reference would not apply,
- it also changes the observable recovery behavior under partial corruption.

### Decision

Finch now uses a **reference-like record-framed WAL file** for new WALs:

- 64-byte header (versioned),
- per-record framing: `[u32 length][u32 crc32c][payload bytes]`,
- `next()` stops at the first corruption/truncation (no attempt to re-sync).

The payload is Finch’s `WalEntry` serialized as JSON bytes. This keeps the on-disk WAL debuggable while gaining reference’s corruption detection and record framing guarantees. For backward compatibility, Finch still supports replaying legacy JSONL WAL files.

On replay semantics, Finch matches reference’s conservative behavior:

- **stop at first parse error** during replay,
- treat missing WAL as empty (no recovery work),
- keep replay logic in a dedicated `wal` module so invariants can be tested in isolation.

This choice is intentionally conservative: it trades potential recovery of later records for deterministic behavior and parity with reference’s corruption model.

### Validation

Ported reference’s WAL file invariants into Finch:

- `crates/finch-db/src/wal/record_file.rs` includes a reference-style framed WAL record file implementation plus tests covering:
  - general append/reopen/read,
  - multi-threaded append,
  - empty/binary/4MB record boundary cases,
  - first/middle/last corruption, length corruption, and CRC corruption.
- `crates/finch-db/src/wal.rs` adds replay tests for both legacy JSONL corruption and binary truncation behavior.

## 6.14) Case Study: Status Formatting and Defaults (reference-ish Error Surface)

### Problem statement

reference’s `Status` type is a small but important part of its observable surface:

- default-constructed status is `OK`,
- errors carry a `code` + `message`,
- stream formatting prints a stable default message for the code (e.g. “Invalid argument”) alongside the user message.

Even when Finch is Rust-native internally, the error surface leaks into logs, Python exception messages, and test assertions. Small formatting differences are a recurring source of “looks harmless but breaks parity” issues.

### Decision

Finch’s `Status` is kept as a simple `{code, message}` value type, but is made more reference-ish:

- provide a stable `default_message(StatusCode)` mapping,
- `Display` prints `OK` for success, otherwise `Status(<default>, <message>)`,
- equality matches reference’s rule (`OK` equals `OK`; non-OK compares both code and message),
- add reference-style factory method names (`Status::OK()`, `Status::InvalidArgument(...)`, etc.) without removing existing Rust-idiomatic constructors.

### Validation

Added Rust parity tests that mirror reference’s `status_test.cc` expectations (`crates/finch-types/tests/status_parity_test.rs`).

## 6.15) Case Study: Inner-Product Scores (Distance Internals, Similarity Public Surface)

### Problem statement

Most ANN implementations (including Finch-core’s searchers) internally rank by a **distance-like** value where “smaller is better”. For inner product (IP), that typically means using `distance = -dot(query, doc)`.

reference’s public API, however, treats IP as a **similarity score** (larger is better) and exposes that as `Doc.score` in query results. If Finch leaks the internal representation (negative dot) to callers, it breaks parity and is extremely confusing at the user boundary (a “better match” would have a “more negative” score).

Quantization adds another wrinkle: if an index stores quantized vectors, the raw index distance is an approximation. reference exposes a “fetch vector / revert” capability in its internal results so callers can recover exact vectors and (optionally) rerank.

### Decision

Finch keeps distance-like ranking internally, but enforces parity at the public boundary:

- core searchers return `dist` where “smaller is better”,
- `Collection::query(...)` converts to public `Doc.score` at the final output boundary:
  - IP: `score = -dist` (dot product similarity),
  - others: `score = dist` (distance).

For quantized indexes, Finch provides a Rust-native refiner path (`QueryParams.use_refiner`) that recomputes exact distances from the forward store on a candidate set before final sorting, restoring stable public scores without needing a “reverted vector list” in the external API surface.

### Validation

- Added a dedicated IP score sanity test (`crates/finch-db/tests/integration_test.rs`).
- Added a broader port of reference’s `vector_column_indexer_test.cc` semantics that asserts:
  - IP scores are returned as dot similarities,
  - PK upsert replaces the prior vector version,
  - `include_vector=true` round-trips vectors,
  - behavior holds across FLAT/HNSW/IVF and quantize modes, with refiner enabled for quantized indexes (`crates/finch-db/tests/integration_test.rs`).

## 6.16) Case Study: `doc_id` Semantics (0-based IDs, upsert versioning, and output controls)

### Problem statement

Finch’s observable surface includes a `Doc.doc_id` field that can be optionally included in query results via `include_doc_id`.

A naive parity assumption is that `doc_id` is always positive and can be used as a sentinel (e.g. “0 means missing”). That is **not** a safe assumption for reference parity: reference’s collection/segment writing path starts at `min_doc_id = 0`, so `doc_id = 0` is a valid first document id.

If Finch tests (or callers) treat `doc_id > 0` as an invariant, they will fail on a perfectly correct reference-ish system.

### Decision

Finch treats `doc_id` exactly as reference does:

- `doc_id` is an internal, monotonically increasing identifier that can be **0-based**.
- `upsert` / `update` semantics are “versioned”: a new version gets a **new doc_id**, and the previous version’s doc_id is tombstoned via the delete store.
- metadata encoding/decoding must not treat `min_doc_id == 0` as “missing” (0 is a valid range boundary in reference).

For output controls, Finch preserves the current ergonomics:

- if `include_doc_id=false`, Finch sets `Doc.doc_id = 0` in the returned object;
- if `include_doc_id=true`, Finch returns the authoritative internal `doc_id` (which may be 0 for the first inserted document).

This keeps the public API simple while staying correct: “0 means omitted” is only meaningful when the caller explicitly asked to omit `doc_id`.

### Validation

The reference-style vector indexer parity test was updated to validate `doc_id` propagation without assuming positivity:

- capture the pre-upsert `doc_id` via `Collection::fetch`,
- assert that upsert allocates a **new** `doc_id`,
- assert that query results’ `doc_id` values match the authoritative `fetch` values (`crates/finch-db/tests/integration_test.rs`).

## 6.17) Case Study: FP16 Vectors (Round-on-write normalization for fp32 inputs)

### Problem statement

reference’s `VECTOR_FP16` / `SPARSE_VECTOR_FP16` fields are stored and searched as fp16 payloads. In practice, many public APIs (notably Python) accept fp32 inputs and then cast them to fp16 for storage/search.

Finch already quantized **query** vectors for fp16 fields (treat the query as fp16 by rounding each element to fp16), but it previously did **not** normalize **stored** vectors when the caller provided fp32 payloads for an fp16 field. That created an asymmetric representation:

- query vector was fp16-rounded,
- stored vector remained “full” fp32 (even though the field type is fp16).

This can change scores and ranking in subtle ways (especially for values that are not exactly representable in fp16), violating reference’s expected “fp16 field behaves like fp16 everywhere” semantics.

### Decision

Finch now enforces fp16 semantics at the write boundary:

- for `VectorFp16`, both `VecF16` and `VecF32` inputs are normalized to a `VecF32` whose values are **rounded to fp16 then widened back to fp32**,
- for `SparseFp16`, both `SparseF16` and `SparseF32` inputs are normalized similarly (values rounded to fp16 then widened back to fp32).

Internally Finch still stores vectors as `VecF32`/`SparseF32` for algorithm simplicity, but the *numeric payload* is fp16-rounded. This preserves parity without immediately forcing a forward-store on-disk format change (Finch’s Arrow IPC forward store currently stores dense/sparse payloads as f32 bytes).

### Validation

Added an integration test that inserts fp32 payloads into fp16 fields and asserts that both in-memory fetch and persisted reopen return fp16-rounded values (`crates/finch-db/tests/integration_test.rs`).

## 6.18) Case Study: Integer Vector Field Normalization (VectorInt8; deterministic cast for fp32 inputs)

### Problem statement

reference’s DB schema supports `VECTOR_INT8` as an integer dense vector type. Some higher-level language surfaces may still pass fp32 vectors (e.g. lists of Python floats) and rely on the database layer to cast them into the declared dtype’s semantics.

Finch accepts `Vec<f32>` query/doc payloads for ergonomic interop, but a field declared “integer vector” must not silently store fractional values.

### Decision

Finch normalizes fp32 payloads for `VectorInt8` fields at the write boundary:

- values are truncated toward zero,
- values outside the integer range saturate to the min/max,
- NaN becomes 0.

Internally, Finch continues to store dense vectors as `VecF32` for indexing/search simplicity, but the numeric payload is now a deterministic integer cast. This matches the “declared type defines stored semantics” rule and avoids caller-dependent behavior.

### Validation

Added an integration test that inserts fp32 payloads into integer vector fields and asserts the normalized values are preserved across flush/reopen (`crates/finch-db/tests/integration_test.rs`).

## 6.19) Case Study: Vector Dtypes vs API Representation (Canonical f32 vectors)

### Problem statement

reference’s internal storage/indexers operate on typed vector payloads (`VECTOR_FP16`, `VECTOR_FP32`, `VECTOR_INT8`, etc.). However, many public-facing integration points (especially across language bindings) naturally converge on `float32` as the “least surprising” in-memory representation for:

- search queries (distance functions are typically implemented over floats),
- result decoding (users expect numeric lists, not opaque byte buffers),
- interop across vector dtypes (a single query API for dense vectors).

If Finch exposed dense vectors as dtype-specific containers at the Rust surface (e.g. `Vec<i8>` for `VectorInt8`), it would make query/result handling more complex and would push dtype casting decisions into every caller/binding.

### Decision

Finch uses a **canonical `VecF32` representation** for dense vectors at the DB/API boundary:

- all dense vector fields are stored in `Doc.fields` as `Value::VecF32` (after write normalization according to the declared field dtype),
- dense queries accept `Vec<f32>` and apply dtype-specific normalization where needed (e.g. fp16 rounding, integer casting) to preserve reference semantics,
- reference DB schema does **not** accept binary dense vector dtypes (`VECTOR_BINARY32/64`) today, so Finch’s DB layer rejects them as well. (Finch-core can still implement binary/Hamming internally without exposing it at the DB boundary.)

This design is deliberately “Rust-native but parity-focused”: the **semantics** of each declared dtype are enforced (round/cast/validate), while the **in-memory representation** is kept uniform for ergonomics and binding simplicity.

### Validation

Finch ports reference’s vector column indexer behavior as integration tests that assert:

- fp16 fields accept fp32 inputs but behave like fp16 on both write and query,
- int8 fields round-trip through `include_vector=true` with integer semantics,
- sparse fields round-trip via `include_vector=true` and return IP similarity scores.

See the `vector_column_indexer_style_*` tests in `crates/finch-db/tests/integration_test.rs`.

## 6.20) Case Study: Forward Store Doc-ID Ordering (mmap locate without hash maps)

### Problem statement

Finch’s persisted forward store is Arrow IPC (`forward.arrow`) and is reopened via `mmap` for multi-process workloads. To keep memory usage predictable (especially under VectorDBBench’s multi-process runner), Finch intentionally avoids building an in-memory `HashMap<doc_id, (batch,row)>` when opening a segment.

Instead, `MmapForwardStore` locates rows by:

1. selecting the record batch using a `(min_doc_id, max_doc_id)` range table (`O(log batches)`),
2. locating the row within the batch via a fast guess + binary search (`O(log rows)` worst-case).

This strategy is only correct if `__doc_id__` is strictly increasing within each record batch and batches are ordered/non-overlapping.

### Decision

Finch treats sorted doc IDs as a *forward-store invariant* and validates it at open time:

- `__doc_id__` must contain no NULLs,
- `__doc_id__` must be strictly increasing within a record batch,
- record batches must be ordered and non-overlapping (`prev_max < next_min`).

If any invariant is violated, `MmapForwardStore::open()` fails fast with an I/O error. This makes forward-store corruption or writer-order bugs immediately obvious instead of manifesting as silent mis-fetches later.

This is a robustness choice in service of a larger architectural constraint: **shared OS pages + low per-process heap** are non-negotiable for Rust-native parity at scale.

### Validation

Added a unit test that constructs an Arrow IPC file with out-of-order `__doc_id__` values and asserts `MmapForwardStore::open()` rejects it (`crates/finch-storage/src/forward.rs`).

## 6.21) Case Study: Query-Time Dtype Normalization (Integer vectors behave as integers)

### Problem statement

Finch intentionally presents a single dense-vector query API (`Vec<f32>`) even when the underlying field dtype is `VectorInt8`. This is ergonomic for bindings, but it introduces a correctness trap:

- if Finch applies dtype normalization only on **writes**, then integer fields can still be queried with fractional floats, producing scores that reference could never produce (reference’s query bytes for `VECTOR_INT8` are integer payloads).

That breaks the “declared schema dtype defines semantics” rule and creates hard-to-debug inconsistencies between “what was stored” and “how it was searched”.

### Decision

Finch now applies the same integer casting semantics at query time as it does at write time:

- truncate toward zero,
- saturate to the integer min/max,
- NaN becomes 0,

This makes integer vector searches deterministic and reference-ish even when the caller supplies fp32 query payloads.

### Validation

Added an integration test that queries an `VectorInt8` field with fractional floats and asserts the score reflects integer truncation rather than floating-point dot product (`crates/finch-db/tests/integration_test.rs`).

## 6.22) Case Study: Schema Validation Parity (Supported vector dtypes + “vector fields is empty”)

### What reference actually allows (DB layer)

reference defines many vector `DataType` enum values, but the **DB schema validator** intentionally supports only a subset (see `reference/src/db/index/common/schema.cc`):

- dense vectors: `VECTOR_FP32`, `VECTOR_FP16`, `VECTOR_INT8`
- sparse vectors: `SPARSE_VECTOR_FP32`, `SPARSE_VECTOR_FP16`

Additionally, reference requires that a collection has **at least one vector field** (`CollectionSchema::validate()` returns `"schema validate failed: vector fields is empty"` when `vector_fields()` is empty). Filter-only workloads still use the same collection abstraction; they simply issue queries with an “empty vector query” (no field name, empty vector payload).

### Finch decision

Finch’s initial Rust schema layer was more permissive (it allowed `VectorFp64`, `VectorInt16`, `VectorInt4`, and binary dense vectors, and it allowed scalar-only collections). That created observable divergence from reference and let tests accidentally rely on unsupported schemas.

Finch now mirrors reference’s DB-layer schema constraints:

- schema validation rejects unsupported dense vector dtypes (including binary/int16/int4/fp64),
- schema validation rejects scalar-only collections with the same error condition as reference,
- filter-only integration tests include a small nullable `dummy_vec: VectorFp32(dim=1)` field so the collection schema matches reference while query semantics remain filter-only (via `VectorQuery::new("", vec![], …)`).

### Validation

- `crates/finch-types/src/schema.rs` unit tests assert the reference-style constraints.
- `crates/finch-db/tests/integration_test.rs` includes `test_schema_rejects_*_like_reference` and continues to validate filter-only query semantics against persisted segments.

## 6.23) Case Study: Python `set_vector` / `get_vector` Parity (Reject unsupported dense dtypes)

### Problem statement

reference’s Python binding (`VectorQuery.set_vector`) accepts only a narrow set of dense vector dtypes for ndarray input: fp32, fp64, fp16, and int8. For any other dense vector dtype, it raises a `TypeError` with a stable error message prefix (see `reference/src/binding/python/model/param/python_param.cc`).

Finch’s Rust core defines a larger `DataType` enum (matching reference’s proto ids, plus internal extensions), and Finch-core can implement additional vector families (e.g. binary/Hamming). If Finch’s Python binding “helpfully” accepted extra dense dtypes in `set_vector/get_vector`, user code could start depending on Finch-only behavior and drift away from being a reference drop-in.

### Decision

Finch’s Python binding now mirrors reference’s dense-vector setter/getter surface:

- `set_vector` supports dense: `VECTOR_FP16`, `VECTOR_FP32`, `VECTOR_FP64`, `VECTOR_INT8`
- `set_vector` supports sparse: `SPARSE_VECTOR_FP16`, `SPARSE_VECTOR_FP32` (dict input)
- any other vector dtype passed to `set_vector/get_vector` fails fast with a reference-style `TypeError` (`"Unsupported dense vector type for ndarray input: …"` / `"Unsupported dense vector type for get_vector: …"`).

This keeps compatibility surfaces strict even if Finch-core grows broader internal capabilities.

### Validation

Extended `finch-py/python/tests/test_reference_query_executor_parity.py` to assert `set_vector` rejects `VECTOR_INT16` and `VECTOR_BINARY32` with the expected error message prefix.

## 6.24) Case Study: Output Field Wildcards (`output_fields = ["*"]`)

### Problem statement

reference treats output field selection as part of its SQL-ish “SELECT” construction:

- `output_fields = null` means `SELECT *` (all scalar fields),
- `output_fields = []` means “SELECT nothing” (return PK-only unless `include_vector`/`include_doc_id` force more),
- `output_fields` may contain `"*"` as an explicit **asterisk token** (wildcard), even when mixed with explicit field names (see `reference/src/db/sqlengine/parser/sql_info_helper.cc`).

Finch originally modeled output selection as a strict list of scalar field names:

- `None` => all scalar fields,
- `Some(vec![])` => no scalar fields,
- `Some([...])` => retain only those names.

That model accidentally treated `"*"` as a **literal field name**, producing empty outputs for `output_fields=["*"]` even though reference would treat it as a wildcard.

### Decision

Finch now normalizes `output_fields` at the DB boundary:

- if `output_fields` contains `"*"`, Finch treats it as wildcard and rewrites `output_fields = None`,
- `output_fields = []` retains its “select nothing” semantics.

This keeps Finch’s internal representation simple (tri-state) while matching reference’s observable behavior for wildcard selection.

### Validation

Extended `crates/finch-db/tests/integration_test.rs` (`test_query_output_semantics_match_compat_suite`) to assert:

- `output_fields=["*"]` returns the same scalar fields as the default query,
- mixed `["label", "*"]` also behaves like wildcard,
- the same behavior holds for filter-only queries (i.e. **no query-vector payload**; `field_name` may be empty or non-empty).

## 6.25) Case Study: HNSW `scaling_factor` as a Derived Parameter (Manifest Decode)

### Problem statement

Finch-core’s HNSW implementation persists (and validates on open) an internal `scaling_factor` parameter that controls level probability scaling. reference’s schema and protobuf manifest do **not** include this concept; they only persist:

- `m`
- `ef_construction`
- `{metric, quantize}`

Finch’s manifest codec originally decoded HNSW index params with a fixed `scaling_factor = 50`, regardless of `m`. This is dangerous:

- it can cause **reopen-time mismatches** between the stored index metadata and the decoded schema params (the searcher validates params against index metadata),
- it silently changes index construction/search behavior across restart if `m != 50`.

### Decision

Treat `scaling_factor` as a **derived, non-wire parameter** for reference parity:

- protobuf decode recomputes `scaling_factor = m` (or a conservative fallback when `m=0`),
- protobuf encode continues to omit `scaling_factor` to preserve reference-compatible wire format.

This keeps Finch’s on-disk manifest compatible with reference while ensuring Finch-core’s persisted index metadata remains reopenable and stable.

### Validation

Added a unit test in `crates/finch-proto/src/manifest.rs` that encodes/decodes a schema with `HNSW(m=16)` and asserts the decoded `scaling_factor` equals `m` (not a fixed constant).

## 6.26) Case Study: Reject Finch-Only Index Knobs at the DB Schema Boundary

### Problem statement

Finch-core contains a few “extra” knobs that do not exist in reference’s DB schema or protobuf manifest:

- HNSW `scaling_factor` (Finch internal; reference persists only `m` and `ef_construction`),
- FLAT `column_major` (Finch internal layout toggle; not present in reference),
- IVF `l1_index` / composite IVF (Finch internal composition; not present in reference).

These knobs are dangerous if they leak into finch-db’s schema surface:

1. **Non-durable configuration**: reference-compatible protobuf manifests cannot encode these fields, so a persisted collection would silently lose the configuration on reopen.
2. **Reopen-time validation failures**: Finch-core validates “params vs index metadata” on open. If the index was built with a Finch-only knob and that knob is dropped by manifest encoding/decoding, the index can fail to reopen.
3. **Compatibility drift**: allowing Finch-only schema config encourages application code that cannot be ported back to reference.

### Decision

Finch treats these as **internal-only** capabilities:

- `HNSW scaling_factor` is derived (must equal `m` in finch-db schemas),
- `FLAT column_major` is rejected,
- `IVF l1_index` / composite IVF is rejected.

This keeps Finch’s DB schema strictly within reference’s compatibility envelope and prevents “works until you restart” failure modes.

### Validation

Added unit tests in `crates/finch-types/src/schema.rs` asserting schema validation rejects:

- HNSW scaling_factor overrides,
- FLAT column-major layouts,
- composite IVF.

## 6.27) Case Study: Output Field Validation + Scalar-Only Selection Model

### Problem statement

reference validates `output_fields` during analysis (`QueryAnalyzer::analyze`):

- any selected field name must exist in the schema, otherwise it errors with a message containing `"not defined in schema"`,
- `output_fields` controls the *select list*, but vector inclusion is governed independently by `include_vector`:
  - when `include_vector=true`, reference adds all vector fields to the select list even if `output_fields=[]` (see `QueryAnalyzer::create_queryinfo_from_sqlinfo`).

Finch previously diverged in two ways:

1. It **silently ignored unknown output field names**, because it only filtered returned docs by `retain(|k| output_fields.contains(k))`.
2. It treated `output_fields` as a **global field allowlist**, which meant `output_fields=[]` would drop vectors even when `include_vector=true`. That contradicts reference behavior.

### Decision

Finch now matches reference’s observable behavior:

- `output_fields` entries are validated against the schema (unknown names error with `"not defined in schema"`),
- `output_fields` selects **scalar** fields only,
- vector inclusion is controlled solely by `include_vector` (vectors are not filtered by `output_fields`).

This preserves the tri-state API (`None` / `[]` / explicit list) while aligning the semantics to reference’s analyzer model.

### Validation

- Extended `crates/finch-db/tests/integration_test.rs` to assert:
  - `output_fields=[]` + `include_vector=true` returns vectors but no scalars,
  - selecting any non-existent output field errors with `"not defined in schema"` (including when `"*"` is present).

## 6.28) Case Study: Group-By Query Validation (reference Analyzer Parity)

### Problem statement

reference validates `GROUP BY` during analysis:

- group-by requires a vector query (`"group by should has vector query"`),
- the group-by field must be a non-array scalar forward field and must exist in schema (otherwise errors contain `"not defined in schema"` or `"group by fields should not be array data type"`).

Finch’s initial Rust implementation grouped results opportunistically (it would accept filter-only grouping and array fields), which is convenient but diverges from reference’s semantics and error surface.

### Decision

Finch now enforces reference-style group-by validation in `Collection::group_by_query`:

- reject filter-only group-by (no base vector field),
- reject missing fields,
- reject array fields,
- treat vector fields as “not defined in schema” (matching reference’s use of `get_forward_field`).

### Validation

Added `test_group_by_validation_matches_reference` to `crates/finch-db/tests/integration_test.rs`.

## 6.28.1) Case Study: Group-By Result Semantics + System Columns (reference Runtime Parity)

### Problem statement

reference’s public `GroupByVectorQuery` API is slightly counterintuitive:

- `group_topk_` controls **how many groups** are returned (the “top groups”),
- `group_count_` controls **how many docs per group** are returned.

This is observable in reference’s SQL engine runtime (`SQLEngineImpl::fill_group_by_result`), which:

- appends each row into its group until `group_docs.size() < group_count`,
- then truncates the *number of groups* to `group_topk`.

Finch originally implemented the more “obvious” meaning (`group_count = groups`, `group_topk = docs per group`), but that diverges from reference behavior and leads to mismatched paging and result-shaping.

Separately, reference’s group-by implementation has two more user-visible behaviors:

1. **NULL group keys are ignored** (no “NULL group” is produced).
2. System columns like `_reference_uid_`, `_reference_row_id_`, and `_reference_g_doc_id_` behave like forward fields in analyzer-driven code paths, so grouping by them should be supported.

Finally, reference’s analyzer ensures the group-by field is fetched even when it is not explicitly selected, while the returned docs still honor the user’s `output_fields` projection.

### Decision

Finch’s `Collection::group_by_query` now matches reference’s observable semantics:

- Interpret `GroupByVectorQuery.group_topk` as **max groups** (top groups),
- interpret `GroupByVectorQuery.group_count` as **max docs per group**,
- ignore NULL/missing group keys (skip those docs for grouping),
- allow grouping by `_reference_uid_`, `_reference_row_id_`, `_reference_g_doc_id_` by deriving values from `Doc.pk` / `Doc.doc_id` / segment-local row-id,
- ensure the group-by field is fetched as an internal dependency even if the user doesn’t select it, then strip it back out of returned docs when necessary (so projection remains correct).

### Validation

- Updated `test_group_by_query` to assert the reference meaning of `group_topk` vs `group_count` and to cover “NULL key is ignored”.
- Added `test_group_by_system_column_does_not_leak_doc_id_by_default` to ensure grouping by `_reference_g_doc_id_` works while still honoring `include_doc_id=false`.

## 6.29) Case Study: `array_length(...)` Error-Surface Parity + Dialect “Syntax Error” Shaping

### Problem statement

reference’s SQL engine has two relevant behaviors that are *observable* at the API boundary:

1. `array_length(field) <op> <int>` is validated by the analyzer with specific messages:
   - unknown argument: `"array_length argument not found in schema"`
   - non-array argument: `"array_length only support array"`
   - non-integer RHS: `"array_length right side only support integer"`
2. The reference filter grammar is intentionally narrow: operators like `LIKE`, `IN`, and `IS NULL` only accept a **field identifier** on the left-hand side. Inputs like `array_length(tags) like '%'` fail as a `"syntax error"` before they become a semantic validation error.

Finch uses `sqlparser` for convenience and correctness, but `sqlparser` accepts a richer SQL AST than reference. Without an explicit “dialect shaping” layer, Finch would:

- report different errors (e.g. `"expected field identifier"`),
- report them at different phases (semantic vs parse),
- and leak Rust enum debug strings for types.

### Decision

Finch treats the filter input language as a **reference dialect**, not “generic SQL”:

- For `LIKE`, `IN`, `IS NULL`, and `IS NOT NULL`, Finch now rejects non-identifier LHS expressions with the reference-style `"syntax error"` message.
- `array_length(...)` validation errors are special-cased to match reference’s analyzer messages and precedence.
- `array_length(...)` comparisons require a true integer literal (reference distinguishes integer tokens from floats, so `1.0` is rejected even though it is “integer-valued”).
- Malformed `array_length(...)` calls (wrong arity / non-identifier argument) are rejected with dedicated reference-style messages (instead of generic “comparison must involve a field name” errors).
- Finch-types adds `DataType::as_reference_str()` so error strings can render reference’s `DataTypeCodeBook::AsString` names (`STRING`, `ARRAY_FLOAT`, `SPARSE_VECTOR_FP32`, …) when a “got <type>” suffix is required.

This is a deliberate constraint: the goal is not “accept more SQL”, but “accept exactly what reference accepts and fail like reference fails”.

### Validation

Added `test_query_array_length_validation_error_messages_match_reference` to `crates/finch-db/tests/integration_test.rs`.

## 6.30) Case Study: `BOOL IN (...)` Support + SQL-ish Three-Valued Logic Parity

### Problem statement

reference’s analyzer allows `IN` / `NOT IN` lists for `BOOL` fields (its list-value typing explicitly includes `bool`). Finch previously rejected `BOOL IN (...)` during filter validation, which created an observable semantic mismatch:

- Finch errored on valid reference queries like `flag IN (true, false)`.
- Application code that worked on reference could not be ported to Finch without rewriting filters.

This is particularly tricky because `IN` / `NOT IN` interacts with NULL semantics: in SQL-style three-valued logic, `NULL IN (...)` and `NULL NOT IN (...)` both evaluate to `UNKNOWN` (and therefore do not pass a WHERE clause).

### Decision

Finch treats `IN` / `NOT IN` as a first-class reference dialect feature for scalar fields **including `BOOL`**, and uses SQL-ish truth tables for NULL/missing values:

- `flag IN (true,false)` behaves like `flag IS NOT NULL` (matches only non-NULL rows),
- `flag NOT IN (true,false)` matches nothing (NULL/missing stays `UNKNOWN` and is filtered out).

We also updated Finch’s bool-operator error to match reference’s analyzer string (`"bool type only support EQ and NQ"`) when callers attempt non-`=`/`!=` comparisons on bool fields.

### Validation

Added `test_query_bool_in_list_is_supported_like_reference` to `crates/finch-db/tests/integration_test.rs`.

## 6.31) Case Study: BINARY Literals in Filters (`'...'` → bytes) + Schema-Aware Coercion

### Problem statement

reference supports `BINARY` and `ARRAY_BINARY` fields in schemas and allows filter literals to be written using SQL string syntax (e.g. `blob = 'abc'`, `blobs contain_any ('x')`). In the analyzer, these are parsed as *string tokens* and then interpreted as raw bytes for binary-typed fields.

Finch previously could not match this behavior for two reasons:

1. The filter parser represents SQL quoted strings as `Value::String`, but stored binary fields are `Value::Bytes` / `Value::ArrayBinary`.
2. The filter executor did not implement `Bytes` comparisons, so even a coerced literal would not evaluate correctly.

This created a silent correctness hole: binary filters were accepted (or rejected inconsistently) but could not actually match stored documents.

### Decision

Finch treats SQL string literals as the canonical textual representation for binary literals in the reference dialect and performs **schema-aware coercion** during the filter normalization pass:

- When a field is `BINARY` (or `BYTES` internally), `Value::String(s)` literals are coerced to `Value::Bytes(s.into_bytes())`.
- When a field is `ARRAY_BINARY`, list element literals are similarly coerced (via element-type normalization).
- Finch intentionally does **not** allow `BINARY IN ('a','b')` because reference’s list-value typing excludes `BINARY` (list values are only supported for string/numeric/bool).
- The executor compares `Value::Bytes` lexicographically for ordering ops and by equality for `=` / `!=` (reference-like behavior; the dialect does not introduce a special binary literal syntax).

Key architectural choice: this logic lives in `normalize_filter_expr_literals(...)` rather than the parser:

- the parser stays schema-agnostic and focused on the reference SQL *shape*,
- normalization becomes the single schema-aware point for literal coercion (numeric widths, bool, bytes), keeping later execution/pushdown paths consistent.

### Validation

Added `test_query_binary_and_array_binary_filters_accept_string_literals_like_reference` to `crates/finch-db/tests/integration_test.rs`.

## 6.32) Case Study: BINARY/ARRAY_BINARY Doc Writes (String Inputs) + Canonical Bytes Storage

### Problem statement

reference’s public doc API sets `BINARY` and `ARRAY_BINARY` fields using `std::string` / `std::vector<std::string>` (byte strings). That means many real-world callers will naturally provide *string-shaped* values for binary fields.

Finch originally treated binary fields as “bytes-only” internally (`Value::Bytes` / `Value::ArrayBinary`) and two issues fell out of that:

1. **Doc validation rejected string-shaped binary values**, so inserts/updates that are valid in reference failed in Finch.
2. **Forward-store Arrow schema mapping omitted `DataType::Binary`**, which could cause record-batch/schema mismatches once binary columns were actually written.

### Decision

Finch preserves reference’s *API affordance* (string-shaped inputs) while keeping a single canonical internal storage form (bytes):

- During DML (`insert` / `upsert` / `update`), Finch canonicalizes:
  - `Binary|Bytes`: `Value::String(s)` → `Value::Bytes(s.into_bytes())`
  - `ArrayBinary`: `Value::ArrayString([...])` → `Value::ArrayBinary([... as bytes ...])`
- This canonicalization happens **before** `Doc::validate(...)`, so validation stays strict about on-disk types while still accepting reference-style inputs.
- The Arrow forward-store schema mapping treats `DataType::Binary` exactly like `DataType::Bytes` (`ArrowDataType::Binary`) so persistence/reopen is stable.

Architectural invariant: after DML normalization, every binary field stored in Finch is bytes-typed; only the external input may be string-typed.

### Validation

Added `test_binary_fields_accept_string_values_on_write_and_round_trip` to `crates/finch-db/tests/integration_test.rs`, covering:

- insert + query (writing segment),
- flush + query,
- reopen + query.

## 6.33) Case Study: Relation-Expression Grammar Shaping (Field/Func LHS, Const/Func RHS)

### Problem statement

reference’s SQL-ish filter language is intentionally *not* “general SQL”. In particular, its analyzer requires relation expressions (e.g. `=`, `!=`, `<`, `>=`) to have a narrow shape:

- **Left-hand side** must be a **single field identifier** or a **supported function call** (today: `array_length(field)`).
- **Right-hand side** must be a **constant literal** (or a function in the limited contexts reference supports, e.g. vector feature functions).

This makes several “normal SQL” forms invalid in reference, including:

- reversed comparisons: `1 = rank`
- field-vs-field comparisons: `rank = other_field`
- expression trees on the RHS: `rank = rank + 1`

Finch uses `sqlparser`, which happily produces ASTs for these expressions. Without an explicit “dialect shaping” step, Finch would accept inputs that reference rejects or would fail later with different (and more confusing) error messages.

### Decision

Finch enforces reference’s relation-expression shape during filter parsing (before schema-aware normalization and execution):

- reference’s grammar only allows `identifier <op> value_expr` and `function_call <op> value_expr` where `value_expr` is a constant or function call — so many “normal SQL” forms are **syntax errors** (`rank = name`, `rank = rank + 1`, `1 = rank`).
- Finch mirrors this by rejecting non-grammar AST shapes with a stable `"syntax error"` (rather than attempting to interpret them and producing mismatched semantic errors).
- Unsupported functions in relation expressions still fail with reference’s analyzer message:
  `"Function is not supported. <name>"` (e.g. `abs(rank) = 1`).

Dialect nuance (token-level parity): reference’s filter grammar has **no arithmetic operators** and relies on tokenization to represent signed numbers:

- `INTEGER`/`FLOAT` tokens may include a leading `-` *only when contiguous* (so `-1` is valid, but `- 1` is a **syntax error**).
- `+` is not part of numeric tokens; the only valid `+` is inside an exponent (`1e+3`). Any other `+` yields a **syntax error**.
- Parentheses are only allowed around whole subexpressions (e.g. `(rank = 1) AND (name = 'a')`), not around the identifier/value inside a relation expression (`rank = (1)` is a **syntax error**).

Finch enforces these lexer-level constraints in `reject_reference_unsupported_syntax(...)` before running `sqlparser`, because `sqlparser` would otherwise parse these as unary operators and change the observable error surface.

Architectural intent: keep the filter engine’s accepted language and its error surface **stable and reference-compatible**, even though the underlying Rust parser could accept “more SQL”.

### Validation

Added `test_query_relation_expr_shape_validation_matches_reference` to `crates/finch-db/tests/integration_test.rs`.

## 6.34) Case Study: Scientific-Notation Float Literals (`1e3`, `1e+3`) — Token Classification Parity

### Problem statement

reference’s filter lexer distinguishes integer and float literals at the **token** level:

- `INTEGER`: optional leading `-` + digits
- `FLOAT`: decimal and/or scientific notation (`e`/`E` with optional `+/-`), with optional `D`/`F` suffix

This means literals like `1e3` and `1e+3` are unambiguously **floats** in reference, even though they contain no decimal point. Finch originally classified “no dot” numerics as integers, which caused two observable mismatches:

- `score = 1e3` failed to parse/convert correctly (treated as an invalid integer),
- integer-typed fields did not reject `1e3` in the same way as reference’s “float token vs int field” mismatch checks.

### Decision

Finch now classifies numeric literals using reference-like lexical cues during filter parsing:

- any number containing `e`/`E` or ending with `D`/`F` is parsed as a float (`Value::F64`),
- pure digit strings remain integer-like and are parsed as `i64/u64` as before,
- schema-aware normalization still performs the final coercion to the field’s exact stored width (e.g. `f64 → f32`, `i64 → u32`) to preserve exact comparison semantics.

This preserves reference’s “token decides the kind of literal” behavior while keeping Finch’s executor type-safe and exact.

### Validation

Added `test_query_filter_scientific_notation_float_literals_are_supported_like_reference` to `crates/finch-db/tests/integration_test.rs`.

## 6.35) Case Study: NULL Literals + Empty `IN ()` Lists — Grammar-First Error Surface

### Problem statement

reference’s filter language is defined by an explicit ANTLR grammar (`SQLParser.g4`), and that grammar intentionally excludes some “SQL-ish” constructs:

- `NULL` is **not** a generic constant in relation expressions; it only appears via `IS NULL` / `IS NOT NULL`.
- `IN` requires a **non-empty** `in_value_expr_list`; `field IN ()` is a **syntax error**.

Because Finch uses `sqlparser`, these constructs can otherwise slip through as ASTs:

- `rank = NULL` parses as `Compare(Identifier, Null)`,
- `rank IN ()` parses as `InList` with an empty list.

If Finch accepts these and errors later during schema validation (or worse, executes them with SQL-ish semantics), the observable behavior diverges from reference in both **acceptance** and **error messages**.

### Decision

Finch treats these as **grammar-level** constraints and rejects them with a stable `"syntax error"` before schema-aware normalization/execution:

- `NULL` literals in `=`/`!=`/`IN`/`CONTAIN_*` are rejected during literal conversion (`convert_value`).
- Empty `IN ()` lists are rejected both:
  - in the pre-parser dialect shaper (`reject_reference_unsupported_syntax`) so we don’t depend on `sqlparser`’s handling of empty lists, and
  - during expression conversion (`convert_expr`) as a secondary guardrail.

This keeps the dialect contract “tight” and makes Finch’s errors match reference’s “invalid filter: syntax error …” behavior at the point where user input is malformed.

### Validation

Added `test_query_filter_null_literal_and_empty_in_list_are_syntax_errors_like_reference` to `crates/finch-db/tests/integration_test.rs`.

## 6.36) Case Study: “SQL-ish” Constructs — Prefer Stable `syntax error` Over SQLParser Leakage

### Problem statement

reference’s filter surface is intentionally small: it is defined by an ANTLR lexer+parser pair, and most “normal SQL” constructs never make it past parsing. Finch uses `sqlparser` under the hood, which means two parity hazards:

1. `sqlparser` can successfully parse expressions that reference would reject as grammar errors (e.g. `BETWEEN`, `NOT LIKE`, `||`, backtick-quoted identifiers, `==`).
2. When `sqlparser` *does* reject input, its error text is dialect-specific and not aligned with reference’s “syntax error […]” surface.

If Finch exposes these `sqlparser`-specific errors (or bespoke “unsupported operator/expression” messages), it becomes observably different from reference for invalid filters.

### Decision

Finch treats these cases as **grammar-level** failures and consistently returns a stable `"syntax error"`:

- Any `sqlparser` parse failure inside `parse_filter` is mapped to `"syntax error"` (rather than `SQL parse error: ...`).
- AST shapes/operators that are outside the reference filter grammar (e.g. `NOT LIKE`, `BETWEEN`, `||`, compound identifiers) are converted to `"syntax error"` during expression conversion.
- Token-level dialect shims that previously returned explanatory messages for backticks / `==` / `<>` now return `"syntax error"` to match reference’s rejection model.

This keeps Finch’s filter dialect contract tight and makes invalid-filter behavior predictable and reference-like, even though Finch’s implementation is not ANTLR-based.

### Validation

Updated `test_filter_only_query_like_semantics_match_reference` and added `test_query_filter_unsupported_sql_constructs_are_syntax_errors_like_reference` to `crates/finch-db/tests/integration_test.rs`.

## 6.37) Case Study: Filter Parse Failures — reference-style `Invalid filter:` Wrapper

### Problem statement

In reference, a query request containing a filter string goes through a dedicated “request parse” stage. If the filter fails to parse, reference returns an `InvalidArgument` status that **wraps** the parser error with a stable prefix:

- `Invalid filter: <lexer/syntax/parse error ...>`

Finch previously returned the raw parser message (e.g. `"syntax error"`) directly from `parse_filter`, which made the user-visible error surface differ from reference for malformed filters.

### Decision

Finch keeps `parse_filter` focused on converting the filter string into a `FilterExpr`, but wraps parse failures at the **request boundary** (the equivalent of reference’s request parse step):

- `Collection::query` and `Collection::delete_by_filter` map any `parse_filter` error to `Invalid filter: <message>`.

This matches reference’s error layering: the filter parser remains a reusable component, while request handling decides how parser failures are surfaced to callers.

### Validation

Added `test_query_invalid_filter_parse_errors_are_wrapped_like_reference` to `crates/finch-db/tests/integration_test.rs`.

## 6.38) Case Study: String Literal Escaping — Reject SQL Standard Quote-Doubling

### Problem statement

reference’s filter lexer defines string literals as:

- `SQUOTA_STRING: '\'' (~('\'' | '\\') | '\\'. )* '\'';`
- `DQUOTA_STRING: '"' (~('"' | '\\') | '\\'. )* '"';`

This means reference supports **backslash escapes** inside both single- and double-quoted strings (e.g. `\'`, `\"`), but it does **not** support SQL-standard quote-doubling (e.g. `'it''s'`, `"a""b"`).

Because Finch uses `sqlparser` internally, SQL-standard quote-doubling would otherwise be accepted and interpreted as an escaped quote, diverging from reference’s “lexer rejects this” behavior.

### Decision

Finch treats quote-doubling as a **lexer-level** incompatibility with the reference dialect and rejects it early in `reject_reference_unsupported_syntax`:

- `''` inside `'...'` → `syntax error`
- `""` inside `"..."` → `syntax error`

This keeps Finch aligned with reference’s lexical contract and prevents subtle mismatches where a filter parses successfully in Finch but fails in reference.

### Validation

Added `test_parse_string_sql_standard_quote_doubling_is_rejected_like_reference` to `crates/finch-db/src/sqlengine/parser.rs` and `test_query_invalid_filter_sql_standard_quote_doubling_is_rejected_like_reference` to `crates/finch-db/tests/integration_test.rs`.

## 6.39) Case Study: Comments Are Lexer Tokens — Dialect Shaping Must Ignore Them

### Problem statement

reference’s filter lexer supports both:

- `-- single line comments` (to newline or EOF)
- `/* block comments */` (non-nested)

and places them on a dedicated lexer channel so they are effectively **ignored** by parsing and analysis.

Finch’s reference-dialect shaper (`reject_reference_unsupported_syntax`) performs a pre-parse scan to reject constructs that reference would not accept (e.g. `==`, backticks). Without explicitly modeling comments, this scan can incorrectly reject valid filters when those constructs appear *only inside comments*.

Example that should be accepted (the `==` is in a comment):

- `age = 1 -- this contains == but is ignored`

### Decision

Finch treats comments as **lexer-level constructs** and adds explicit comment modes to the pre-parser scan:

- Enter `LineComment` mode on `--` and ignore everything until `\n`/`\r`/EOF.
- Enter `BlockComment` mode on `/*` and ignore everything until the next `*/`.

All dialect checks (`==`, backticks, `<>`, unsupported CONTAIN_* function-call spellings, etc.) are disabled while in comment mode. This mirrors reference’s “comments are not part of the grammar” behavior and prevents false negatives introduced by Finch’s dialect shaper.

### Validation

Added comment coverage in:

- `crates/finch-db/src/sqlengine/parser.rs` (`test_parse_filter_ignores_single_line_comments_like_reference`, `test_parse_filter_ignores_block_comments_like_reference`)
- `crates/finch-db/tests/integration_test.rs` (`test_query_filter_comments_are_ignored_like_reference`)

## 6.40) Case Study: Unterminated Quotes / Block Comments — Don’t Rely on SQLParser for reference Lexer Errors

### Problem statement

reference’s filter syntax is backed by an explicit lexer. Some inputs fail *lexing* (not parsing), for example:

- unterminated strings: `name = 'unterminated`
- unterminated block comments: `age = 1 /* unterminated`

When Finch delegates parsing to `sqlparser`, the exact failure mode and message can vary by `sqlparser` version and dialect settings. If Finch relies on `sqlparser` to detect these, the reference-compatibility surface becomes brittle.

### Decision

Finch treats unterminated string/comment constructs as **lexer-level dialect constraints** and rejects them in the pre-parser shaper (`reject_reference_unsupported_syntax`) with a stable `syntax error`:

- EOF inside `'...'` or `"..."` → `syntax error`
- EOF inside `/* ... */` → `syntax error`

This matches the spirit of reference’s `lexer error [...]`/`syntax error [...]` split (the input is invalid before AST construction) while keeping Finch’s user-visible error stable and independent of `sqlparser` implementation details.

### Validation

Added `test_parse_filter_unterminated_strings_and_comments_are_rejected_like_reference` to `crates/finch-db/src/sqlengine/parser.rs`.

## 6.41) Case Study: Full reference SQL `SELECT` — Why Finch Uses a Custom Parser (Not `sqlparser`)

### Problem statement

reference’s SQL surface is not “general SQL”. It is a narrow, reference-specific subset driven by an ANTLR lexer/parser:

- `SELECT ... FROM ... WHERE ... ORDER BY ... LIMIT ...`
- a `VECTOR` token (`[1,2,3]`) and `matrix` form (`[[...],[...]]`) exist in the grammar
- comments are lexed and ignored
- a vector condition has an **explicit semantic constraint**: it must not have an `OR` ancestor

`sqlparser` can parse some of this, but:

- it does **not** understand reference’s `VECTOR` / matrix literals as first-class tokens
- it does not match reference’s tokenization choices (keyword-vs-identifier handling, C-style string escapes, etc.)
- its error messages and accepted syntax vary by version/dialect, which is the opposite of what we want for long-lived parity

### Decision

Finch implements a small Rust-native tokenizer + recursive-descent parser for the **reference SQL subset** in:

- `crates/finch-db/src/sqlengine/query.rs`

Key properties:

- **Stable failure mode:** lex/parse errors surface as a stable `syntax error`.
- **Grammar fidelity:** matches reference’s `SQLLexer.g4` / `SQLParser.g4` shape for `SELECT`.
- **Keyword-as-identifier parity:** reference’s `regular_id` permits certain keywords (e.g. `OR`, `SELECT`, `WHERE`, `LIMIT`) to appear in identifier positions. Finch models this the same way: the lexer still recognizes keywords, but the parser can accept them as identifiers depending on context and preserves the *original* source spelling for schema matching.
- **Vector-condition rule (schema-aware):** Finch performs vector-condition extraction at SQL execution time (in `Collection::query_sql`) so it can consult the collection schema:
  - only **vector fields** may bind to reference `VECTOR` / matrix literals
  - vector fields only support `=` (all other operators are rejected with the same “vector only supports EQ” constraint)
  - a vector condition must not have an `OR` ancestor
  - the SQL vector literal is interpreted according to the **declared vector dtype**:
    - dense numeric vectors: parsed as `Vec<f32>` (with reference `VECTOR` token numeric rules)
    - binary vectors: parsed as unsigned integer lanes (`Vec<u32>` / `Vec<u64>`)
    - sparse vectors: `[...]` / `[[...], ...]` is treated as a dense value list and converted to a sparse query payload with indices `0..N-1`
  - the scalar remainder is rendered back into a reference-style filter string and executed via the existing filter engine

  This design intentionally prevents accidental “leaking” of vector literals into the scalar filter parser (which does not accept reference `VECTOR` tokens) and produces reference-style semantic errors for common misuse like `label = [1,2,3]` or `emb != [1,2,3]`.
- **LIMIT parity:** reference’s lexer accepts signed integers for `LIMIT`, and reference’s analyzer treats `LIMIT <= 0` as “unset” (falling back to `DEFAULT_TOPN`). Finch matches this behavior by parsing signed limits and deferring the “<= 0 defaults” rule to execution.

Execution reuses Finch’s existing filter engine for the scalar remainder (so we don’t fork semantics).

Vector literal behavior (reference grammar fidelity):

- Matrix query vectors are accepted as a convenience syntax and are treated as a **single** query vector by concatenating the inner vectors (row-major): `field = [[...],[...]]` behaves like `field = [...]` with all numbers joined in order.
- Vector literal lexing matches reference’s `VECTOR` token shape: numbers must be of the form `-?\d+`, `-?\d*\.\d+`, or `-?\.\d+`. In particular, `1.` is rejected (digits are required after `.`).

### Validation

Added unit tests in `crates/finch-db/src/sqlengine/query.rs` and end-to-end coverage in `crates/finch-db/tests/integration_test.rs` (including schema-aware vector-condition validation and vector-literal lexing constraints).

## 6.42) Case Study: System/Internal Columns — `_reference_uid_`, `_reference_row_id_`, `_reference_g_doc_id_`, `_reference_score`

### Problem statement

reference treats a few “system columns” as always-present metadata that can be referenced in filters and queries:

- `_reference_uid_` (primary key)
- `_reference_row_id_` (segment-local row id)
- `_reference_g_doc_id_` (global doc id)
- `_reference_score` (vector distance/similarity score; produced by vector recall)

Finch stores primary key and global doc id as dedicated fields on `Doc` (`pk`, `doc_id`) and does not persist a `_reference_row_id_` column.

### Decision

Finch models reference system columns as **virtual columns** at the query/filter boundary:

1) **Schema reservation**
   - `finch-types` rejects user-defined fields named:
     - `_reference_uid_`, `_reference_row_id_`, `_reference_g_doc_id_`, `_reference_score`
     - any `__*` column (reserved for Arrow IPC storage like `__doc_id__`, `__pk__`, and vector payload columns)
   - Finch also reserves reference’s **SQL-engine internal** column names (planner record-batch columns) to prevent schema collisions:
     - `_reference_vector`, `_reference_sindices`, `_reference_svalues`, `_reference_is_valid`, `_reference_group_id`

2) **Filter semantics**
   - `crates/finch-db/src/sqlengine/parser.rs` validation/normalization treats the system columns as typed fields:
     - `_reference_uid_` → `STRING`
     - `_reference_row_id_`, `_reference_g_doc_id_` → `UINT64`
   - `crates/finch-db/src/sqlengine/executor.rs` evaluates them without needing them in `doc.fields`.
   - `_reference_row_id_` is computed as a **segment-local row index** (0-based), matching reference’s segment storage semantics:
     - **persisted segments:** computed as the row ordinal within the Arrow IPC forward store by locating `doc_id` in the `__doc_id__` column and converting `(batch,row)` → `row_index` (via `MmapForwardStore::row_index_of_doc_id`).
     - **writing segment:** computed as append-order `doc_id - writing.min_doc_id`.

     This distinction matters after **rebuild compaction** (optimize with a high delete ratio): global doc IDs are preserved but can become *sparse* inside the rebuilt segment, so `doc_id - min_doc_id` would no longer match reference’s dense row-id semantics.

3) **SQL projection**
   - `Collection::query_sql()` injects requested system columns into `doc.fields` *after* running the base query, so projection rules don’t accidentally drop them.
   - `Collection::query()` supports selecting `_reference_*` system columns via `VectorQuery.output_fields` as well, using the same post-projection injection strategy.
   - `_reference_score` is treated as an **output-only virtual column** backed by `Doc.score`. Finch intentionally does **not** treat `_reference_score` as a typed/filterable column in the WHERE filter engine, because filter evaluation happens before final score materialization (and allowing it would create surprising “always 0.0” behaviors in filter-only paths).

### Validation

Added end-to-end tests in `crates/finch-db/tests/integration_test.rs`:

- reserved-name rejection
- `_reference_*` system columns in filter-only queries
- `_reference_*` projection via SQL `SELECT`
 - `_reference_row_id_` remains dense after optimize rebuild compaction

## 6.43) Case Study: Filter-Only Query Detection — `field_name` vs Query-Vector Payload

### Problem statement

Finch originally treated “filter-only” vs “vector recall” as a function of `VectorQuery.field_name`:

- `field_name == ""` → filter-only
- otherwise → vector search

reference’s behavior is more permissive: a request is treated as vector search only when a **query-vector payload** is present. In reference, `VectorQuery::validate(schema=null)` returns OK for queries without vectors (even if `field_name` is set), and returns an error only when a query-vector payload exists but the vector field schema is missing.

This matters for robustness and parity: callers can accidentally set `field_name` while intending a filter-only query, and Finch should not fail with “dimension is invalid” in that case.

### Decision

Finch determines whether a request is a vector query using the presence of any query-vector payload:

- dense: `query_vector` / `query_vector_u32` / `query_vector_u64`
- sparse: `sparse_indices` / `sparse_values`

If **no** payload is present, Finch executes the query as filter-only and ignores `field_name` for recall selection. If a payload is present but `field_name` is empty, Finch returns the reference-style “vector_field not defined” validation error.

For group-by queries, Finch tightens validation further: group-by now requires both a non-empty `field_name` **and** a query-vector payload, so an empty-vector request cannot silently degrade into a filter-only scan.

### Validation

Added `test_query_empty_query_vector_is_treated_as_filter_only_like_reference` in `crates/finch-db/tests/integration_test.rs` and extended `test_group_by_validation_matches_reference`.

## 6.44) Case Study: Bindings and “Virtual Columns” — Don’t Drop `_reference_*` at the Last Mile

### Problem statement

Finch models several reference “system/internal columns” as *virtual* at the DB boundary (e.g. `_reference_uid_`, `_reference_row_id_`, `_reference_g_doc_id_`, `_reference_score`). Internally, Finch computes/injects them during query execution rather than storing them as user schema fields.

The Python wrapper layer (`finch-py/python/finch/model/convert.py`) originally enforced a strict reference-style rule:

- any column not present in the user schema is dropped when converting core docs → Python `Doc`

That is reasonable for reference parity in the general case, but it accidentally defeats the purpose of virtual columns: even if the Rust core returns `_reference_*` fields (because the user explicitly requested them via `output_fields` or SQL), the Python conversion would silently discard them.

### Decision

1) **Keep schema-based dropping as the default** for normal query results, but **whitelist `_reference_*` virtual columns** so that explicitly requested system columns are preserved in Python `Doc.fields`.

2) For SQL SELECT (`Collection.query_sql(...)`), introduce a separate conversion path (`convert_to_py_doc_sql`) that preserves **all projected scalar fields**, including aliases and virtual columns, while still classifying known vector fields into `Doc.vectors`.

This preserves reference-like ergonomics for the common query API while keeping Finch’s SQL projection semantics correct and unsurprising.

### Validation

Added `finch-py/python/tests/test_sql_query_and_system_columns.py` to assert:

- requested `_reference_*` fields survive Python conversion
- SQL aliases and `_reference_score` survive SQL conversion

### Node.js note: 64-bit integer JSON encoding

Node’s `DocObject.fields` is JSON, and JavaScript cannot represent all `u64`
values exactly as numbers. Finch therefore encodes `u64` scalars (including
system columns like `_reference_g_doc_id_` / `_reference_row_id_`) as **decimal strings**
in Node results. This matches the existing `queryVectorU64` and `VecU64`
conventions in the Node binding and avoids silent precision loss.

For inserts/updates from Node, Finch performs **schema-aware decoding** of
incoming JSON into typed `Value` variants (e.g. `Uint64` fields accept decimal
strings). This mirrors the reference/Python `set_any(field_schema, value)` approach:
typed conversion happens at the binding boundary, not “best-effort” inside the
DB.

Validated by `cargo test -p finch-node` unit test:

- `finch-node/src/doc.rs` (`test_docobject_preserves_system_u64_columns_as_strings`)
- `finch-node/src/doc.rs` (`test_docobject_to_doc_converts_uint64_from_decimal_string`)

## 9) “Index of the Indexes”: reference ↔ Finch mapping

This table is a quick mental map for “where a concept lives”:

- reference dense FLAT / IVF / HNSW → `finch/crates/finch-core/src/algorithm/{flat,ivf,hnsw}`
- reference sparse FLAT / sparse HNSW → `finch/crates/finch-core/src/algorithm/{flat_sparse,hnsw_sparse}`
- reference schema validation → `finch/crates/finch-types/src/schema.rs`
- reference query params → `finch/crates/finch-types/src/query.rs` (plus binding shims)
- reference manifest/versioning → `finch/crates/finch-db/src/version.rs` + `finch/crates/finch-proto/src/manifest.rs`
- reference WAL/recovery → `finch/crates/finch-db/src/collection.rs` + `finch/crates/finch-db/tests/crash_recovery_test.rs`
- reference filter engine → `finch/crates/finch-db/src/sqlengine/*` + `finch/crates/finch-db/src/invert.rs`

If you’re debugging a parity issue, start from the public behavior in `finch-db` (collection/query semantics), then drop into `finch-core` only for the algorithm/data-layout component.

### 9.1) Parity Test Index (reference tests → Finch tests)

This section is a “filenames-first” cross-index so you can jump from a reference behavior test to the closest Finch equivalent.

**Collection lifecycle**

- reference `reference/tests/db/collection_test.cc` → Finch `finch/crates/finch-db/tests/integration_test.rs` (create/open, CRUD, index DDL, optimize, query validation, column ops).

**SQL engine / filter semantics**

- reference `reference/tests/db/sqlengine/query_info_test.cc` → Finch `finch/crates/finch-db/tests/integration_test.rs` (`test_query_output_semantics_match_compat_suite` + `test_query_array_length_validation_error_messages_match_reference`).
- reference `reference/tests/db/sqlengine/like_test.cc` → Finch `finch/crates/finch-db/tests/integration_test.rs` (`test_filter_only_query_like_semantics_match_reference`) + `finch/crates/finch-db/src/sqlengine/executor.rs` unit test (LIKE escaping).
- reference `reference/tests/db/sqlengine/contain_test.cc` → Finch `finch/crates/finch-db/tests/integration_test.rs` (`test_filter_only_query_contain_all_semantics_match_reference`, `test_query_with_contain_any_and_contain_all_filters`).
- reference `reference/tests/db/sqlengine/simple_rewriter_test.cc` → Finch `finch/crates/finch-db/tests/integration_test.rs` (`test_query_eq_or_rewrites_to_in_and_ne_or_rewrites_to_not_in_like_reference`) + `finch/crates/finch-db/src/sqlengine/parser.rs` rewrite unit tests.
- reference `reference/tests/db/sqlengine/optimizer_test.cc` → Finch `finch/crates/finch-db/src/segment/persisted.rs` unit tests (invert prefilter planning) + `finch/crates/finch-db/tests/integration_test.rs` pushdown coverage.
- reference `reference/tests/db/sqlengine/forward_recall_test.cc` / `invert_recall_test.cc` → Finch `finch/crates/finch-db/tests/integration_test.rs` (`test_filter_only_query_forward_and_invert_recall_semantics_match_reference`, plus invert-index range/prefix/suffix tests).
- reference `reference/tests/db/sqlengine/vector_recall_test.cc` → Finch `finch/crates/finch-db/tests/integration_test.rs` (`test_vector_query_recall_base_dense_semantics_match_reference`, `test_vector_query_recall_base_sparse_semantics_match_reference`).

**Inverted column indexer**

- reference `reference/tests/db/index/column/inverted_column/inverted_column_indexer_sequential_numbers_test.cc` → Finch `finch/crates/finch-db/tests/inverted_column_indexer_parity_test.rs` (null markers + EQ/range).
- reference `reference/tests/db/index/column/inverted_column/inverted_column_indexer_cyclic_numbers_test.cc` → Finch `finch/crates/finch-db/tests/inverted_column_indexer_parity_test.rs` (repeated values + range boundaries, with/without NULLs; int/uint/float/double coverage).
- reference `reference/tests/db/index/column/inverted_column/inverted_column_indexer_array_numbers_test.cc` → Finch `finch/crates/finch-db/tests/inverted_column_indexer_parity_test.rs` (CONTAIN_* / NOT_CONTAIN_* + array-length comparisons, with NULLs).
- reference `reference/tests/db/index/column/inverted_column/inverted_column_indexer_bool_test.cc` → Finch `finch/crates/finch-db/tests/inverted_column_indexer_parity_test.rs` (BOOL + ARRAY_BOOL semantics, including array-length comparisons).
- reference `reference/tests/db/index/column/inverted_column/inverted_column_indexer_string_test.cc` → Finch `finch/crates/finch-db/tests/inverted_column_indexer_parity_test.rs` (prefix/suffix/range with `enable_extended_wildcard`).

**Schema & doc validation**

- reference `reference/tests/db/index/common/schema_test.cc` → Finch `finch/crates/finch-types/src/schema.rs` unit tests + `finch/crates/finch-db/tests/integration_test.rs` schema validation coverage.
- reference `reference/tests/db/index/common/doc_test.cc` → Finch `finch/crates/finch-types/src/doc.rs` validation + `finch/crates/finch-db/tests/integration_test.rs` (`test_doc_validation_rejects_bad_pk_and_missing_required_fields`).
- reference `reference/tests/db/index/common/query_params_test.cc` → Finch `finch/crates/finch-types/src/query.rs` unit tests + binding tests (below).

**WAL / manifests / recovery**

- reference `reference/tests/db/index/storage/wal_file_test.cc` → Finch `finch/crates/finch-db/src/wal/record_file.rs` reference-style framed WAL tests + `finch/crates/finch-db/src/wal.rs` replay tests + `finch/crates/finch-db/tests/crash_recovery_test.rs` (kill/restart recovery).
- reference `reference/tests/db/index/common/version_manager_test.cc` → Finch `finch/crates/finch-db/src/version.rs` unit tests.

**Storage layer (Arrow IPC + mmap)**

- reference `reference/tests/db/index/storage/arrow_ipc_writer_test.cc` / `mmap_store_test.cc` → Finch `finch/crates/finch-storage/src/forward.rs` unit test(s) (chunking + mmap lookup).

**Python surface parity**

- reference `reference/python/tests/test_params.py` → Finch `finch/finch-py/python/tests/test_reference_param_parity.py`.
- reference `reference/python/tests/test_schema.py` / `test_doc.py` → Finch `finch/finch-py/python/tests/*` (schema/doc behaviors that are enforced at the binding boundary) plus Rust integration tests for persistence/lifecycle semantics.

**Config / status**

- reference `reference/tests/db/common/config_test.cc` → Finch `finch/crates/finch-db/src/config.rs` unit test (initialization idempotency) + `finch/finch-py/python/tests/test_reference_db_config_parity_subset.py` (binding-level validation surface).
- reference `reference/tests/db/common/status_test.cc` → Finch `finch/crates/finch-types/tests/status_parity_test.rs` (default status, factories, comparison, display).

**Vector indexer semantics (score + include vector)**

- reference `reference/tests/db/index/column/vector_column_indexer_test.cc` → Finch `finch/crates/finch-db/tests/integration_test.rs` (`test_vector_column_indexer_style_scores_and_include_vector_across_indexes_like_reference`).

## 10) Case Study: `MetricType::MipsL2` — Localized Spherical Injection (Not Plain L2)

### Problem statement

reference’s `MetricType::MIPSL2` is **not** Euclidean (L2) distance. It is implemented as *Mips SphericalInjection Squared Euclidean Distance* with **localized spherical injection** (`e2 == 0.0`), computed from the inner product and the vectors’ squared norms:

- `dist = 2 - 2 * ip(a,b) / max(||a||^2, ||b||^2)`

If Finch treats `MipsL2` as plain L2 (squared Euclidean), the ranking and scores diverge from reference even on tiny examples, and those divergences cascade through:

- ANN indexes (FLAT/HNSW/IVF),
- quantized distance paths,
- brute-force fallback and refiner reranking.

### Decision

Finch implements the reference formula everywhere dense distances are computed, and treats the result as a **distance-like score** where **smaller is better** (same ordering direction as L2/Cosine).

Important boundary rule (parity): only `InnerProduct` is converted at the public API boundary (distance-like negative dot → positive similarity). `MipsL2` remains a distance and is not inverted.

### Where it is wired

- Core metric (`finch-core`):
  - `MipsL2Metric` calls the localized spherical injection distance.
  - HNSW builder/searcher had explicit `MetricType` branches and now handles `MipsL2` explicitly (not via L2 fallthrough).
- Quantized vectors:
  - `distance_to_quantized` implements the same formula by accumulating `dot` and `||x||^2`, and uses a caller-provided `query_sq_norm` to avoid an extra O(dim) pass per candidate.
- Persisted storage brute-force/refiner:
  - Arrow IPC forward-store distance computation implements the same formula when the metric is `MipsL2`.

### Validation

Finch adds explicit tests that lock the formula and the end-to-end query ordering for both non-quantized and fp16-quantized FLAT indexes.
