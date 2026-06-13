# Finch Optimization Backlog

Remaining optimization ideas from a five-agent audit of the workspace. Items already shipped are listed at the bottom for context.

Findings cite `file:line` from the state of the repo when the audit ran. Verify before acting — line numbers drift.

Effort tiers: **S** = under an hour, **M** = a half-day to a day, **L** = multi-day refactor.

---

## Cross-cutting themes

These are patterns that surfaced independently in multiple audits. Treat them as a checklist when touching any of the cited files.

### `.clone()` on shared read paths
Several hot paths clone owned data where an `Arc<T>` (read-shared) or `Cow<'a, T>` (cross-crate boundary) would suffice:

- `persisted_segments.read().clone()` and `(*version).clone()` during `optimize()` — `finch-db/src/collection.rs:5205, 5301`. Materializes the full `Vec<PersistedSegment>` and `Version` for read-only compaction scans. Wrap the inner `Vec` in `Arc` and only clone when actually mutating the manifest.
- `PyDoc { inner: (*doc).clone() }` on every query result in `finch-py/src/collection.rs:104,113,120,139`. Each result is currently dereferenced from `Arc<Doc>` and deep-cloned. Restructuring `PyDoc` to hold the `Arc<Doc>` directly would skip the clone in the common case.
- `Vec<Status>` repeated clone in `repeat_status` — `finch-py/src/collection.rs:40-46`. On bulk-insert error, the same `Status` is cloned N times. Build once and reuse, or surface a single status with a count.
- `name.to_string()` per field in doc construction — `finch-py/src/doc.rs:196`. Field names are highly repeated; intern with `Arc<str>` or use `Cow<str>` keys.
- Manifest field-name clones in prost↔domain conversions — `finch-proto/src/convert.rs:17-37, 345-361` and `finch-proto/src/manifest.rs:172, 244`. Manifest load/save isn't per-query, but it's per-DDL. `Cow<'a, [String]>` or `SmallVec` would shave a measurable chunk off cold-start cost on collections with many segments.

### Schema field lookup is linear
`finch-types/src/schema.rs:128-159` — `get_field`, `vector_fields`, `scalar_fields`, etc. iterate `self.fields` 6+ times in successive validation calls. Build a `HashMap<&str, usize>` cache at schema construction; invalidate on `add_field`/`alter_field`. **Effort: M.**

### `String` for short-lived identifiers
- `SessionId = String` (`finch-types/src/agent.rs:5`) → `Arc<str>`. UUIDs are immutable and threaded through every agent path; eliminating per-call allocation is high-leverage. **Effort: M** (cascades through callers, but most use it via clone).
- `ToolDefinition` fields (`finch-types/src/agent.rs:97-101`) → `Arc<str>` or `&'static str` for compile-time tool names.
- `Status.message` (`finch-types/src/status.rs:26`) → `Cow<'static, str>` for the validation-error case. Most validation messages are compile-time literals; user-input errors stay owned. **Effort: M** (call sites need to pick the right ownership).

---

## Quick wins not yet done (S)

| # | Where | What | Why |
|---|-------|------|-----|
| 1 | `finch-py/src/doc.rs:710-768` | Add numpy zero-copy input for query vectors via `PyReadonlyArray1<f32>::as_slice()` | Currently does `value.call_method0("tolist")?` then `extract::<Vec<f64>>()`. That's two full copies on the GIL. Estimated 50-70% speedup on large-dim queries. Requires the `numpy` crate; PyO3 0.22 already integrates it cleanly. **Effort: M** (gets bumped here because it needs a crate dep, not because the diff is hard) |
| 2 | `finch-py/src/doc.rs:527-538` | `PyDict::new_bound(py)` allocated per sparse-vector result row | Switch to list-of-tuples encoding for sparse vectors, or pool a single dict and reuse |
| 3 | `finch-node/src/doc.rs:578-640` | `serde_json::json!(v.into_iter().map(...).collect())` for u64/VecU64 results | Build `serde_json::Value::Array` directly, skip the intermediate `Vec` |
| 4 | `finch-node/src/doc.rs:31-43` | All Node results round-tripped through generic JSON | At minimum, batch the result conversion. See item under "Larger refactors" for the proper fix |

---

## Medium-effort, high-value (M)

### SIMD coverage gaps in distance metrics
Two metrics don't have SIMD fast paths and fall back to scalar:

- **MIPS-L2** (`finch-core/src/simd/mod.rs:138-141`). `mips_l2_f32` and `mips_l2_batch_f32` are scalar-only. The existing AVX2/AVX-512/NEON L2 and IP implementations use the same 4-independent-accumulator pattern; reuse it. Estimate 3-5× on hosts with the relevant ISA.
- **`normalize_l2` / `l2_norm`** (`finch-core/src/metric/mod.rs:114-127`). Cosine inserts pay this on every record. Same accumulator pattern works. Estimate 2-3× on cosine-heavy ingestion.

The crate already declares a `simd = []` feature in `finch-core/Cargo.toml:19` but nothing gates on it — see "Build hygiene" below.

### Parquet row-group cache holds `std::sync::Mutex` across file I/O
`finch-storage/src/forward.rs:857, 1685-1696` — `ParquetRowGroupCacheLru` serializes concurrent readers on cold loads because the lock is held during the I/O, not just the cache read/write. Switch to `parking_lot::RwLock` and decouple loading from the cache update (load outside the lock; consider double-checked insertion).

### WAL group-commit knob hidden for binary WAL
`finch-db/src/wal.rs:125-131` — `fsync_every_docs` is wired through to the legacy JSONL writer but not the binary path, which delegates to `WalRecordFileWriter::flush_fsync()` without exposure. Surface the knob in `CollectionOptions` so heavy-write workloads can amortize fsyncs.

### Delete-bitmap scanning in compaction
`finch-db/src/collection.rs:67-93, 5252` — `count_deleted_docs_in_segment` falls back to a full forward-store scan on non-contiguous doc-id ranges. Use Parquet row-group min/max statistics to skip empty groups before scanning.

### HNSW BinaryHeap allocation pressure in beam search
`finch-core/src/algorithm/hnsw/mod.rs:120-121, 174-175, 1024-1025` — beam search uses `BinaryHeap` with `reserve(ef + 8)` heuristics; growth still allocates inside the hot loop. Replace with a bounded priority structure (fixed-size heap, conditional branch on size < K). Estimate ~5% latency on memory-bound large-`ef` searches.

### `Document.fields: HashMap<String, Value>`
`finch-types/src/doc.rs:200` — every inserted field allocates the key. For typical 5-10 field documents, a `SmallVec`-backed map or interned-key map would cut per-document overhead measurably during bulk insert.

### `QueryParams` allocates always-empty optionals
`finch-types/src/query.rs:22, 111` — `Option<Vec<String>>` for `bf_pks` and `output_fields` allocates even when None-equivalent. Either thread a lifetime, or accept that this is per-query and well below the noise floor; tag it for measurement before acting.

---

## Larger refactors worth scoping (L)

### Manifest delta-log instead of full rewrite
`finch-db/src/version.rs:83-119` — every `flush()` encodes the entire `Version` (schema + all segment metadata) and writes a new file. On heavy segment churn this dominates write amplification. Sketch:

- New `VersionLog` that appends delta entries (segment add/remove/update).
- Periodic compaction back to a full snapshot.
- Crash recovery replays the log on top of the latest snapshot.

Substantial work — design the delta schema first, then replay logic, then plumb it through.

### HNSW upper-level offsets are dense but mostly sparse
`finch-core/src/algorithm/hnsw/mod.rs:307-313` — `offsets: Vec<u32>` is allocated per node per level. Most upper-level entries are `u32::MAX`. At 1M nodes × 10 levels × 4 bytes that's 40MB of mostly-empty memory. Use a sparse representation (`HashMap<u32, u32>` or bitvec + secondary `Vec`) for upper levels; keep L0 dense. Estimate 50-70% memory savings on upper levels and faster iteration (early-skip on sparse). Refactor touches several search/insert paths.

### Numpy `ndarray` output for finch-py vector results
Currently every vector field comes back as a Python list. Adding `include_vector_as_ndarray=True` to query options and returning `numpy.ndarray` would cut a copy when results feed straight into ML pipelines.

### Native typed result objects for finch-node
`finch-node/src/doc.rs:31-43` — every result is shoved through `serde_json::Value`. Define explicit `#[napi]` result types (`QueryResult { pk: String, score: f32, fields: ... }`) so napi-rs marshals natively. Better runtime perf and gets you proper TypeScript types as a bonus.

### IVF batch quantization with SIMD horizontal min/max
`finch-core/src/quantizer/mod.rs` — single-vector min/max is now fused (done), but batch quantization still computes per-vector. Adding SIMD horizontal min/max reductions (VMINPS + HMIN on AVX2, equivalent on NEON) would give 2-3× on million-vector dumps.

### Quantized accumulator unpacking
`finch-core/src/quantizer/mod.rs:176-200+` — `accumulate_quantized` is closure-based and not vectorized. Per-dimension bounds checks. Inline + add SIMD unpacking (SSSE3 `pshufb` for Int4, AVX2 equivalent for Int8). Estimate 1.5-2× on quantized HNSW queries.

---

## Build, deps, and CI hygiene

| # | Where | What | Effort |
|---|-------|------|--------|
| 1 | `finch-core/Cargo.toml:17-19` | The `simd = []` feature is declared but never gated. Either implement runtime CPU-dispatch behind it or remove. Without gating, `target-cpu=native` is the only path to AVX-512/AVX2/NEON, and that's not portable in published wheels | M |
| 2 | `.cargo/config.toml:2` | `target-cpu=native` is set for x86_64. Fine for local benchmarks; should NOT be used for published wheels (CI is already correct here, but worth documenting) | S |
| 3 | `.github/workflows/ci.yml` | No clippy job. Add one with `-D warnings` for crates where appropriate | S |
| 4 | (new) `deny.toml` | No supply-chain / license scanning. Add `cargo-deny` job | S |
| 5 | `.github/workflows/ci.yml:21` | `cargo test` runs in debug. Adding `--release` for the perf-sensitive crates catches release-only bugs (cost: ~3-5 min CI time) | S |
| 6 | `crates/finch-core/benches/` | No criterion micro-benchmarks. Macro-level VectorDBBench is good but doesn't catch micro-regressions in distance/quantizer/HNSW hot paths | M |
| 7 | `Cargo.lock` | Minor duplicate versions (`getrandom`, `hashbrown`, `linux-raw-sys`) from indirect deps. Not worth tail-chasing unless a specific dep update consolidates them | — |

**Note on profile flags**: do *not* add `panic = "abort"` to `[profile.release]`. PyO3 and napi-rs both need unwinding to convert Rust panics into Python/JS exceptions; abort would terminate the host process. `strip = "debuginfo"` is already in.

---

## SochDB convergence: actionable engine work

The `docs/sochdb-convergence-plan.md` document is mostly product strategy, not engineering. The one concrete engine note (lines 92-101: "scalar-only collection schemas as a blocker") is **partially already true**: `finch-types`'s schema validation already accepts scalar-only schemas (verified in `finch-memory/src/lib.rs` tests — `scalar_only_memory_schemas_validate` passes). The gap is that vector-search APIs fail at runtime instead of being rejected at schema-definition time.

**Actionable slice**: in `CollectionSchema::validate()`, reject collections whose schema contains no vector fields *if and only if* a vector-search API is later attached. Or: add a typed check at the `vector_search()` registration site that errors cleanly. This unblocks scalar-only memory/audit/trace collections (the precondition for the `finch-memory` work the plan calls for). **Effort: S.**

Beyond that, the plan's items are scope-of-work, not optimizations.

---

## Already shipped (for context)

The following landed in the same pass that produced this doc; do not re-do them:

- Python DML (`insert`, `upsert`, `update`, `delete`, `delete_by_filter`) wraps Rust calls in `py.allow_threads` — `finch-py/src/collection.rs:58-96`
- HashMap capacity hints in `RrfReducer::fuse` and `WeightedReducer::fuse` — `finch-core/src/mixed_reducer.rs:28,86`
- Single-pass min/max in Int8/Int4 quantizer branches — `finch-core/src/quantizer/mod.rs:56,71`
- HNSW backlink-pruning: replaced `Range<usize>` + `.clone()` with `slot_start`/`slot_end` usize locals — `finch-core/src/algorithm/hnsw/mod.rs:657-705`
- `strip = "debuginfo"` added to `[profile.release]` — `Cargo.toml:87`

## Findings disproven by the audits

The storage audit flagged `delete_bitmap.clone()` in parallel segment search as a deep-copy. It isn't — `DeleteStore::bitmap()` returns `Arc<RoaringTreemap>` (`finch-db/src/delete_store.rs:93`), so `.clone()` is a ref-count bump. No action needed.
