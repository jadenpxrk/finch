//! Collection: the top-level database object

use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, OnceLock};
use std::fs;

use parking_lot::{Mutex, RwLock};
use rayon::prelude::*;
use fs4::FileExt;

use finch_types::{
    AddColumnOptions, AlterColumnOptions, CollectionOptions, CollectionSchema, CollectionStats,
    CreateIndexOptions, DataType, Doc, FieldSchema, FlatIndexParams, GroupByVectorQuery, GroupResult,
    FileFormat, IndexParams, MetricType, Operator, OptimizeOptions, QuantizeType, Status, StorageType, Value,
    VectorFieldStats, VectorQuery, ZResult, MAX_DOC_COUNT_PER_SEGMENT,
};

use crate::id_map::IdMap;
use crate::delete_store::DeleteStore;
use crate::segment::writing::WritingSegment;
use crate::segment::persisted::PersistedSegment;
use crate::segment::WrittenSegmentMeta;
use crate::segment::writing::InvertIndexMeta;
use crate::version::{PersistedSegmentVersion, Version, VersionManager};
use crate::index::IndexBuilder;
use crate::sqlengine::parser::{
    FilterExpr, enforce_max_filter_terms, parse_filter, rewrite_expressions, validate_filter_expr,
};
use crate::sqlengine::executor::DocFilterEvaluator;
use crate::sqlengine::query::{
    CmpOp, LogicExpr, RelExpr, SelectItem as SqlSelectItem, SqlSelect, ValueExpr,
    VectorLiteral as SqlVectorLiteral,
};
use crate::ddl_expr::{bind_expression, parse_expression, BoundExpr};
use finch_storage::{ForwardStoreOpenOptions, MmapForwardStore, ParquetReadMode};
use crate::wal::{Wal, WalEntry, WalOp};
use finch_types::system_columns::is_system_column;
use finch_types::{SYS_GLOBAL_DOC_ID, SYS_LOCAL_ROW_ID, SYS_SCORE, SYS_USER_ID};
use finch_core::mixed_reducer::{RrfReducer, WeightedReducer};
use crate::profile::QueryProfile;

// only rebuild (drop deleted docs) during optimize when the
// delete ratio is large enough.
const COMPACT_DELETE_RATIO_THRESHOLD: f64 = 0.3;

// Large monolithic HNSW graphs lose recall at ordinary ef values. Keep the public HNSW
// parameters unchanged, but optimize default dense-HNSW collections into searchable segments.
const HNSW_AUTO_MAX_DOCS_PER_SEGMENT: u64 = 175_000;

fn bitmap_count_in_range_inclusive(bm: &roaring::RoaringTreemap, min: u64, max: u64) -> u64 {
    if min > max {
        return 0;
    }
    let hi = bm.rank(max);
    let lo = if min == 0 { 0 } else { bm.rank(min - 1) };
    hi.saturating_sub(lo)
}

fn is_contiguous_range(doc_count: u64, min_doc_id: u64, max_doc_id: u64) -> bool {
    if doc_count == 0 {
        return true;
    }
    if min_doc_id > max_doc_id {
        return false;
    }
    doc_count == max_doc_id.saturating_sub(min_doc_id).saturating_add(1)
}

fn count_deleted_docs_in_segment(
    meta: &PersistedSegmentVersion,
    seg: &PersistedSegment,
    delete_bitmap: &roaring::RoaringTreemap,
) -> ZResult<u64> {
    if delete_bitmap.is_empty() || meta.doc_count == 0 || meta.min_doc_id > meta.max_doc_id {
        return Ok(0);
    }

    if is_contiguous_range(meta.doc_count, meta.min_doc_id, meta.max_doc_id) {
        return Ok(bitmap_count_in_range_inclusive(
            delete_bitmap,
            meta.min_doc_id,
            meta.max_doc_id,
        ));
    }

    let forward = seg.forward_store.read();
    let mut deleted: u64 = 0;
    forward.scan_rows(|doc_id, _batch, _row| {
        if delete_bitmap.contains(doc_id) {
            deleted = deleted.saturating_add(1);
        }
        Ok(())
    })?;
    Ok(deleted)
}

fn ensure_orphan_segment_dir_removed(
    base_path: &Path,
    seg_id: u32,
    reserved_segment_ids: &HashSet<u32>,
) -> ZResult<()> {
    if reserved_segment_ids.contains(&seg_id) {
        return Err(Status::internal(format!(
            "refusing to remove reserved segment directory seg_{}",
            seg_id
        )));
    }

    let seg_path = base_path.join(format!("seg_{}", seg_id));
    if !seg_path.exists() {
        return Ok(());
    }

    std::fs::remove_dir_all(&seg_path).map_err(|e| {
        Status::io_error(format!(
            "failed to remove existing orphan segment directory {}: {}",
            seg_path.display(),
            e
        ))
    })?;
    let _ = fs::File::open(base_path).and_then(|d| d.sync_all());
    Ok(())
}

fn wal_path_for_writing_segment(collection_path: &Path, writing_segment_id: u32) -> PathBuf {
    collection_path.join(format!("wal_{}.log", writing_segment_id))
}

fn legacy_wal_path(collection_path: &Path) -> PathBuf {
    collection_path.join("wal.log")
}

fn effective_forward_file_format(options: &CollectionOptions) -> FileFormat {
    options.forward_file_format.unwrap_or(FileFormat::ArrowIpc)
}

fn effective_index_enable_mmap(options: &CollectionOptions) -> ZResult<bool> {
    match options.index_storage {
        None | Some(StorageType::None) => Ok(options.enable_mmap),
        Some(StorageType::Mmap) => Ok(true),
        Some(StorageType::Memory) => Ok(false),
        Some(StorageType::BufferPool) => Err(Status::invalid_argument(
            "index_storage=buffer_pool is not supported for vector indexes yet",
        )),
    }
}

fn effective_forward_store_open_options(options: &CollectionOptions) -> ForwardStoreOpenOptions {
    let mut enable_mmap = options.enable_mmap;
    let mut parquet_read_mode = ParquetReadMode::Buffered;

    match options.forward_storage {
        None | Some(StorageType::None) => {}
        Some(StorageType::Mmap) => {
            enable_mmap = true;
        }
        Some(StorageType::Memory) => {
            enable_mmap = false;
            parquet_read_mode = ParquetReadMode::Eager;
        }
        Some(StorageType::BufferPool) => {
            enable_mmap = false;
            parquet_read_mode = ParquetReadMode::Buffered;
        }
    }

    ForwardStoreOpenOptions {
        enable_mmap,
        parquet_read_mode,
        lazy_ipc: options.read_only,
    }
}

fn is_parquet_file(path: &Path) -> bool {
    use std::io::Read;
    let Ok(mut f) = std::fs::File::open(path) else { return false; };
    let mut hdr = [0u8; 4];
    let Ok(n) = f.read(&mut hdr) else { return false; };
    n == 4 && &hdr == b"PAR1"
}

fn forward_path_for_segment(seg_path: &Path, preferred: FileFormat) -> PathBuf {
    let parquet = seg_path.join("forward.parquet");
    let arrow = seg_path.join("forward.arrow");

    match preferred {
        FileFormat::Parquet => {
            if parquet.exists() {
                parquet
            } else if arrow.exists() {
                arrow
            } else {
                parquet
            }
        }
        _ => {
            if arrow.exists() {
                arrow
            } else if parquet.exists() {
                parquet
            } else {
                arrow
            }
        }
    }
}

/// validate collection path characters to reject unexpected inputs early.
///
/// Collection path regex:
/// `^(?:[a-zA-Z]:[/\\])?/?(?:[a-zA-Z0-9_.\\-]+[/\\])*[a-zA-Z0-9_.\\-]+$`
fn validate_collection_path(path: &Path) -> ZResult<()> {
    let raw = path
        .to_str()
        .ok_or_else(|| Status::invalid_argument("collection path must be valid UTF-8"))?;
    let normalized;
    let s = if raw.contains('\\') {
        normalized = raw.replace('\\', "/");
        normalized.as_str()
    } else {
        raw
    };
    if s.is_empty() {
        return Err(Status::invalid_argument("collection path cannot be empty"));
    }

    let mut trimmed = if s.starts_with('/') { &s[1..] } else { s };
    #[cfg(windows)]
    {
        let bytes = trimmed.as_bytes();
        if bytes.len() >= 3
            && bytes[0].is_ascii_alphabetic()
            && bytes[1] == b':'
            && bytes[2] == b'/'
        {
            trimmed = &trimmed[3..];
        }
    }
    if trimmed.is_empty() {
        return Err(Status::invalid_argument(
            "collection path must contain at least one path component",
        ));
    }

    for part in trimmed.split('/') {
        if part.is_empty() {
            return Err(Status::invalid_argument(
                "collection path cannot contain empty components",
            ));
        }
        if !part
            .as_bytes()
            .iter()
            .copied()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'.' | b'-'))
        {
            return Err(Status::invalid_argument(format!(
                "collection path contains invalid characters: {:?}",
                path
            )));
        }
    }

    Ok(())
}

fn parse_vector_literal_f32(lit: &str) -> ZResult<Vec<f32>> {
    fn is_finch_vector_number_token(t: &str) -> bool {
        // VECTOR token is built from:
        // - MINUS_SIGN
        // - UNSIGNED_INTEGER_FRAGMENT ([0-9]+)
        // - FLOAT_FRAGMENT (UNSIGNED_INTEGER* '.'? UNSIGNED_INTEGER+)
        //
        // This means:
        // - no '+' sign
        // - no exponent
        // - '.' must have digits after it (disallow `1.` / `-.`)
        // - either digits, or digits '.' digits, or '.' digits, with optional leading '-'
        let t = t.trim();
        if t.is_empty() {
            return false;
        }
        if t.starts_with('+') {
            return false;
        }
        if t.bytes().any(|b| matches!(b, b'e' | b'E' | b'd' | b'D' | b'f' | b'F')) {
            return false;
        }

        let t = t.strip_prefix('-').unwrap_or(t);
        if t.is_empty() {
            return false;
        }
        let dot_count = t.bytes().filter(|b| *b == b'.').count();
        if dot_count > 1 {
            return false;
        }
        if dot_count == 0 {
            return t.bytes().all(|b| b.is_ascii_digit());
        }
        let (left, right) = t.split_once('.').unwrap_or(("", ""));
        if right.is_empty() {
            return false;
        }
        if !right.bytes().all(|b| b.is_ascii_digit()) {
            return false;
        }
        if !left.is_empty() && !left.bytes().all(|b| b.is_ascii_digit()) {
            return false;
        }
        true
    }

    let s = lit.trim();
    if !s.starts_with('[') || !s.ends_with(']') {
        return Err(Status::invalid_argument("vector format error"));
    }
    let inner = &s[1..s.len().saturating_sub(1)];
    let inner = inner.trim();
    if inner.is_empty() {
        return Err(Status::invalid_argument("vector format error"));
    }
    let mut out: Vec<f32> = Vec::new();
    for part in inner.split(',') {
        let t = part.trim();
        if t.is_empty() {
            return Err(Status::invalid_argument("vector format error"));
        }
        if !is_finch_vector_number_token(t) {
            return Err(Status::invalid_argument("vector format error"));
        }
        let v: f32 = t.parse().map_err(|_| Status::invalid_argument("vector format error"))?;
        out.push(v);
    }
    Ok(out)
}

fn parse_vector_literal_u32(lit: &str) -> ZResult<Vec<u32>> {
    let s = lit.trim();
    if !s.starts_with('[') || !s.ends_with(']') {
        return Err(Status::invalid_argument("vector format error"));
    }
    let inner = &s[1..s.len().saturating_sub(1)];
    let inner = inner.trim();
    if inner.is_empty() {
        return Err(Status::invalid_argument("vector format error"));
    }
    let mut out: Vec<u32> = Vec::new();
    for part in inner.split(',') {
        let t = part.trim();
        if t.is_empty() {
            return Err(Status::invalid_argument("vector format error"));
        }
        // VECTOR disallows '+', exponent, and requires digits.
        // For u32 payloads, additionally disallow '-' and '.'.
        if t.starts_with('+') || t.starts_with('-') {
            return Err(Status::invalid_argument("vector format error"));
        }
        if t.bytes().any(|b| matches!(b, b'.' | b'e' | b'E' | b'd' | b'D' | b'f' | b'F')) {
            return Err(Status::invalid_argument("vector format error"));
        }
        if !t.bytes().all(|b| b.is_ascii_digit()) {
            return Err(Status::invalid_argument("vector format error"));
        }
        let v: u32 = t.parse().map_err(|_| Status::invalid_argument("vector format error"))?;
        out.push(v);
    }
    Ok(out)
}

fn parse_vector_literal_u64(lit: &str) -> ZResult<Vec<u64>> {
    let s = lit.trim();
    if !s.starts_with('[') || !s.ends_with(']') {
        return Err(Status::invalid_argument("vector format error"));
    }
    let inner = &s[1..s.len().saturating_sub(1)];
    let inner = inner.trim();
    if inner.is_empty() {
        return Err(Status::invalid_argument("vector format error"));
    }
    let mut out: Vec<u64> = Vec::new();
    for part in inner.split(',') {
        let t = part.trim();
        if t.is_empty() {
            return Err(Status::invalid_argument("vector format error"));
        }
        if t.starts_with('+') || t.starts_with('-') {
            return Err(Status::invalid_argument("vector format error"));
        }
        if t.bytes().any(|b| matches!(b, b'.' | b'e' | b'E' | b'd' | b'D' | b'f' | b'F')) {
            return Err(Status::invalid_argument("vector format error"));
        }
        if !t.bytes().all(|b| b.is_ascii_digit()) {
            return Err(Status::invalid_argument("vector format error"));
        }
        let v: u64 = t.parse().map_err(|_| Status::invalid_argument("vector format error"))?;
        out.push(v);
    }
    Ok(out)
}

// ── Collection ────────────────────────────────────────────────────────────────

pub struct Collection {
    pub path: PathBuf,
    version_manager: VersionManager,
    writing_segment: RwLock<WritingSegment>,
    persisted_segments: RwLock<Vec<Arc<PersistedSegment>>>,
    id_map: Arc<IdMap>,
    delete_store: RwLock<DeleteStore>,
    write_lock: Mutex<()>,
    doc_id_allocator: AtomicU64,
    options: CollectionOptions,
    wal: Mutex<Option<Wal>>,
    /// Held open to maintain process-level lock on the collection dir
    _lock_file: fs::File,
}

impl Collection {
    /// Create a new collection at `path` (must not exist)
    pub fn create_and_open(
        path: &Path,
        schema: CollectionSchema,
        options: CollectionOptions,
    ) -> ZResult<Arc<Self>> {
        crate::config::ensure_rayon_initialized();
        validate_collection_path(path)?;
        if options.read_only {
            return Err(Status::invalid_argument("cannot create a collection in read-only mode"));
        }
        schema.validate()?;
        let schema = assign_default_index_params(schema);

        if path.exists() {
            return Err(Status::already_exists(format!("collection already exists at {:?}", path)));
        }
        fs::create_dir_all(path).map_err(|e| Status::io_error(e.to_string()))?;
        // Best-effort durability: ensure the newly-created collection
        // directory entry is flushed to its parent directory.
        if let Some(parent) = path.parent() {
            let _ = fs::File::open(parent).and_then(|d| d.sync_all());
        }

        let lock_file = acquire_file_lock(path, false)?;

        let id_map_path = path.join("id_map");
        let id_map = Arc::new(IdMap::open(&id_map_path)?);

        let delete_store = DeleteStore::new(path, 0);
        // Flush an initial empty delete bitmap to disk (suffix 0) so the file
        // always exists before the manifest is written.
        delete_store.snapshot_current()?;
        let version_manager = VersionManager::create(path, schema.clone(), options.enable_mmap)?;

        let writing_segment = make_writing_segment(0, &schema, path, false)?;
        let cfg = crate::config::global_config();
        let wal = Wal::open(
            wal_path_for_writing_segment(path, 0),
            cfg.wal_flush_every_docs,
            cfg.wal_fsync_every_docs,
        )?;

        Ok(Arc::new(Collection {
            path: path.to_path_buf(),
            version_manager,
            writing_segment: RwLock::new(writing_segment),
            persisted_segments: RwLock::new(Vec::new()),
            id_map,
            delete_store: RwLock::new(delete_store),
            write_lock: Mutex::new(()),
            doc_id_allocator: AtomicU64::new(0),
            options,
            wal: Mutex::new(Some(wal)),
            _lock_file: lock_file,
        }))
    }

    /// Open an existing collection at `path`
    pub fn open(path: &Path, options: CollectionOptions) -> ZResult<Arc<Self>> {
        crate::config::ensure_rayon_initialized();
        validate_collection_path(path)?;
        if !path.exists() {
            return Err(Status::not_found(format!("collection not found at {:?}", path)));
        }

        // allow switching `read_only` at open time, but `enable_mmap`
        // is determined at collection creation time and persisted in the manifest.
        let lock_file = acquire_file_lock(path, options.read_only)?;

        let version_manager = VersionManager::load(path)?;
        let version = version_manager.current();
        let mut options = options;
        // Backward compatibility: if neither storage override is provided, keep
        // the legacy behavior where `enable_mmap` is fixed at creation time.
        if options.index_storage.is_none() && options.forward_storage.is_none() {
            options.enable_mmap = version.enable_mmap;
        }
        let forward_opts = effective_forward_store_open_options(&options);
        let index_enable_mmap = effective_index_enable_mmap(&options)?;

        // Use the versioned id_map path recorded in the manifest.  Suffix 0
        // always maps to the legacy "id_map" directory for backward compat.
        let id_map_path = id_map_path_for_suffix(path, version.id_map_suffix);
        let id_map_missing = !id_map_path.exists();
        if id_map_missing && options.read_only {
            return Err(Status::io_error(format!(
                "id_map directory missing at {:?}",
                id_map_path
            )));
        }
        let id_map = Arc::new(if options.read_only {
            IdMap::open_read_only(&id_map_path)?
        } else {
            IdMap::open(&id_map_path)?
        });

        let mut delete_store = DeleteStore::load(path, version.delete_suffix)?;

        // Load persisted segments
        let mut persisted_segments = Vec::new();
        let mut max_doc_id: Option<u64> = None;

        for seg_version in &version.persisted_segments {
            let seg_path = path.join(format!("seg_{}", seg_version.segment_id));
            let forward_path =
                forward_path_for_segment(&seg_path, effective_forward_file_format(&options));

            if !forward_path.exists() {
                return Err(Status::io_error(format!(
                    "segment {} forward store missing at {:?}",
                    seg_version.segment_id, forward_path
                )));
            }

            use crate::segment::writing::WrittenSegmentMeta;
            // Persisted segments don't currently record invert paths in the manifest.
            // The on-disk layout is deterministic: `seg_{id}/{field}_invert`.
            let mut invert_paths: HashMap<String, InvertIndexMeta> = HashMap::new();
            for field in version.schema.inverted_index_fields() {
                let Some(IndexParams::Invert(params)) = field.index_params.as_ref() else {
                    continue;
                };
                let p = seg_path.join(format!("{}_invert", field.name));
                if !p.exists() {
                    return Err(Status::io_error(format!(
                        "segment {} invert index missing for field {} at {:?}",
                        seg_version.segment_id, field.name, p
                    )));
                }
                invert_paths.insert(
                    field.name.clone(),
                    InvertIndexMeta {
                        path: p,
                        data_type: field.data_type,
                        params: params.clone(),
                    },
                );
            }
            let meta = WrittenSegmentMeta {
                segment_id: seg_version.segment_id,
                min_doc_id: seg_version.min_doc_id,
                max_doc_id: seg_version.max_doc_id,
                doc_count: seg_version.doc_count,
                forward_path,
                invert_paths,
            };

            let seg = if options.read_only {
                PersistedSegment::open_forward_only_with_forward_store_options(&meta, forward_opts)?
            } else {
                PersistedSegment::open_with_forward_store_options(&meta, forward_opts)?
            };
            max_doc_id = Some(max_doc_id.map_or(seg_version.max_doc_id, |cur| cur.max(seg_version.max_doc_id)));

            // Reload vector indexes
            for field_name in &seg_version.indexed_vector_fields {
                if let Some(field) = version.schema.get_field(field_name) {
                    if let Some(index_params) = &field.index_params {
                        let index_path = seg_path.join(format!("idx_{}", field_name));
                        if !index_path.exists() {
                            return Err(Status::io_error(format!(
                                "segment {} vector index missing for {} at {:?}",
                                seg_version.segment_id, field_name, index_path
                            )));
                        }
	                        let idx = IndexBuilder::load_index(
	                            field_name,
	                            index_params,
	                            &index_path,
	                            index_enable_mmap,
	                        )?;
	                        seg.add_vector_index(field_name.clone(), idx);
	                    }
	                }
	            }

            persisted_segments.push(Arc::new(seg));
        }

        // Create writing segment. For read-only opens, keep it in-memory only
        // (no invert-index redb handles) to avoid writer locks.
        let writing_seg_id = version.writing_segment_id.unwrap_or(version.next_segment_id);
        let mut writing_segment = make_writing_segment(writing_seg_id, &version.schema, path, options.read_only)?;
        let mut next_doc_id = max_doc_id.map(|v| v.saturating_add(1)).unwrap_or(0);

        if !options.read_only {
            let mut wal_path = wal_path_for_writing_segment(path, writing_seg_id);
            let legacy = legacy_wal_path(path);

            // Backward compat migration: older Finch used a single `wal.log`.
            if !wal_path.exists() && legacy.exists() {
                if let Err(e) = fs::rename(&legacy, &wal_path) {
                    tracing::warn!(
                        "could not migrate legacy wal.log to {:?}: {}; replaying legacy file instead",
                        wal_path,
                        e
                    );
                    wal_path = legacy;
                }
            }

            // Replay WAL for crash recovery in read-write mode.
            let wal_entries = Wal::replay(&wal_path)?;
            if id_map_missing
                && wal_entries.is_empty()
                && !version.persisted_segments.is_empty()
            {
                return Err(Status::io_error(format!(
                    "id_map directory missing at {:?} and WAL is empty; cannot recover",
                    id_map_path
                )));
            }
            if !wal_entries.is_empty() {
                tracing::info!("replaying {} WAL entries", wal_entries.len());
            }
            let mut had_wal_deletes = false;
            for entry in wal_entries {
                match entry.op {
                    WalOp::Insert | WalOp::Upsert | WalOp::Update => {
                        // Avoid duplicate recovery if a stale WAL (e.g. legacy wal.log)
                        // still contains records that have already been flushed to
                        // persisted segments.
                        if let Some(max_persisted) = max_doc_id {
                            if entry.doc_id <= max_persisted {
                                continue;
                            }
                        }
                        if let Some(mut doc) = entry.doc {
                            doc.doc_id = entry.doc_id;
                            let _ = writing_segment.insert(entry.doc_id, doc);
                            // Rebuild id_map from WAL in case the on-disk mapping is missing
                            // or the crash happened after WAL append but before id_map insert.
                            id_map.insert(&entry.pk, entry.doc_id)?;
                            next_doc_id = next_doc_id.max(entry.doc_id + 1);
                        }
                        if let Some(prev) = entry.prev_doc_id {
                            delete_store.mark_deleted(prev);
                            had_wal_deletes = true;
                        }
                    }
                    WalOp::Delete => {
                        // Re-apply delete: the on-disk bitmap may be from before the
                        // crash, so replay any deletes that arrived after the last
                        // bitmap snapshot.
                        delete_store.mark_deleted(entry.doc_id);
                        id_map.delete(&entry.pk)?;
                        had_wal_deletes = true;
                    }
                }
            }

            // If WAL replay applied deletes, flush the updated bitmap and sync the
            // manifest's delete_suffix so they never diverge after a crash.
            if had_wal_deletes {
                match delete_store.snapshot() {
                    Ok(new_suffix) => {
                        let old_suffix = delete_store.path_suffix.saturating_sub(1);
                        let mut updated = (*version_manager.current()).clone();
                        updated.delete_suffix = new_suffix;
                        if let Err(e) = version_manager.flush(&updated) {
                            tracing::warn!("could not update manifest delete_suffix after WAL replay: {}", e);
                        } else if old_suffix != new_suffix {
                            let _ = std::fs::remove_file(path.join(format!("delete_{}.bitmap", old_suffix)));
                            let _ = fs::File::open(path).and_then(|d| d.sync_all());
                        }
                    }
                    Err(e) => {
                        tracing::warn!("could not flush delete bitmap after WAL replay: {}", e);
                    }
                }
            }
        }

        let wal = if options.read_only {
            None
        } else {
            let cfg = crate::config::global_config();
            Some(Wal::open(
                wal_path_for_writing_segment(path, writing_seg_id),
                cfg.wal_flush_every_docs,
                cfg.wal_fsync_every_docs,
            )?)
        };

        Ok(Arc::new(Collection {
            path: path.to_path_buf(),
            version_manager,
            writing_segment: RwLock::new(writing_segment),
            persisted_segments: RwLock::new(persisted_segments),
            id_map,
            delete_store: RwLock::new(delete_store),
            write_lock: Mutex::new(()),
            doc_id_allocator: AtomicU64::new(next_doc_id),
            options,
            wal: Mutex::new(wal),
            _lock_file: lock_file,
        }))
    }

    fn cur_version(&self) -> Arc<Version> {
        self.version_manager.current()
    }

    fn allocate_doc_id(&self) -> u64 {
        self.doc_id_allocator.fetch_add(1, Ordering::Relaxed)
    }

    fn check_not_readonly(&self) -> ZResult<()> {
        if self.options.read_only {
            Err(Status::permission_denied("collection is read-only"))
        } else {
            Ok(())
        }
    }

    fn wal_append(&self, entry: &WalEntry) -> ZResult<()> {
        let mut guard = self.wal.lock();
        let Some(wal) = guard.as_mut() else {
            return Ok(());
        };
        wal.append(entry)
    }

    // ── DML ───────────────────────────────────────────────────────────────────

    fn normalize_sparse_f32_pairs(indices: Vec<u32>, values: Vec<f32>) -> (Vec<u32>, Vec<f32>) {
        if indices.len() != values.len() || indices.len() <= 1 {
            return (indices, values);
        }

        // Fast path: already strictly increasing.
        let mut strictly_increasing = true;
        for i in 1..indices.len() {
            if indices[i - 1] >= indices[i] {
                strictly_increasing = false;
                break;
            }
        }
        if strictly_increasing {
            return (indices, values);
        }

        // Canonicalize: sort by index, then merge duplicates by summing values.
        let mut pairs: Vec<(u32, f32)> = indices.into_iter().zip(values).collect();
        pairs.sort_unstable_by_key(|(i, _)| *i);

        let mut out_i: Vec<u32> = Vec::with_capacity(pairs.len());
        let mut out_v: Vec<f32> = Vec::with_capacity(pairs.len());
        for (idx, val) in pairs {
            if out_i.last().copied() == Some(idx) {
                if let Some(last) = out_v.last_mut() {
                    *last += val;
                }
            } else {
                out_i.push(idx);
                out_v.push(val);
            }
        }
        (out_i, out_v)
    }

    fn normalize_dense_vectors_for_write(schema: &CollectionSchema, doc: &mut Doc) {
        for field in schema.vector_fields() {
            let Some(v) = doc.fields.remove(&field.name) else { continue; };
            if v.is_null() {
                doc.fields.insert(field.name.clone(), v);
                continue;
            }
            match field.data_type {
                DataType::VectorFp16 => match v {
                    Value::VecF16(items) => {
                        let out: Vec<f32> = items.into_iter().map(|x| x.to_f32()).collect();
                        doc.fields.insert(field.name.clone(), Value::VecF32(out));
                    }
                    Value::VecF32(items) => {
                        // VECTOR_FP16 stores fp16 values; round on write even if the
                        // caller provides fp32 payloads (Python often does and is cast to fp16).
                        let out: Vec<f32> = items
                            .into_iter()
                            .map(|x| half::f16::from_f32(x).to_f32())
                            .collect();
                        doc.fields.insert(field.name.clone(), Value::VecF32(out));
                    }
                    other => {
                        doc.fields.insert(field.name.clone(), other);
                    }
                },
                DataType::VectorFp64 => match v {
                    Value::VecF64(items) => {
                        let out: Vec<f32> = items.into_iter().map(|x| x as f32).collect();
                        doc.fields.insert(field.name.clone(), Value::VecF32(out));
                    }
                    other => {
                        doc.fields.insert(field.name.clone(), other);
                    }
                },
                DataType::VectorInt8 => match v {
                    Value::VecI8(items) => {
                        let out: Vec<f32> = items.into_iter().map(|x| x as f32).collect();
                        doc.fields.insert(field.name.clone(), Value::VecF32(out));
                    }
                    Value::VecF32(items) => {
                        // integer vector fields store integer payloads. If callers
                        // provide fp32 values (common in loosely typed APIs), normalize them by
                        // truncation + saturation to the integer range.
                        let out: Vec<f32> = items
                            .into_iter()
                            .map(|x| {
                                let v = if x.is_nan() {
                                    0i8
                                } else if x >= i8::MAX as f32 {
                                    i8::MAX
                                } else if x <= i8::MIN as f32 {
                                    i8::MIN
                                } else {
                                    x.trunc() as i8
                                };
                                v as f32
                            })
                            .collect();
                        doc.fields.insert(field.name.clone(), Value::VecF32(out));
                    }
                    other => {
                        doc.fields.insert(field.name.clone(), other);
                    }
                },
                DataType::VectorInt16 => match v {
                    Value::VecI16(items) => {
                        let out: Vec<f32> = items.into_iter().map(|x| x as f32).collect();
                        doc.fields.insert(field.name.clone(), Value::VecF32(out));
                    }
                    Value::VecF32(items) => {
                        let out: Vec<f32> = items
                            .into_iter()
                            .map(|x| {
                                let v = if x.is_nan() {
                                    0i16
                                } else if x >= i16::MAX as f32 {
                                    i16::MAX
                                } else if x <= i16::MIN as f32 {
                                    i16::MIN
                                } else {
                                    x.trunc() as i16
                                };
                                v as f32
                            })
                            .collect();
                        doc.fields.insert(field.name.clone(), Value::VecF32(out));
                    }
                    other => {
                        doc.fields.insert(field.name.clone(), other);
                    }
                },
                DataType::VectorInt4 => match v {
                    Value::VecI8(items) => {
                        let out: Vec<f32> = items.into_iter().map(|x| x as f32).collect();
                        doc.fields.insert(field.name.clone(), Value::VecF32(out));
                    }
                    Value::VecF32(items) => {
                        let out: Vec<f32> = items
                            .into_iter()
                            .map(|x| {
                                let v = if x.is_nan() {
                                    0i8
                                } else if x >= i8::MAX as f32 {
                                    i8::MAX
                                } else if x <= i8::MIN as f32 {
                                    i8::MIN
                                } else {
                                    x.trunc() as i8
                                };
                                v as f32
                            })
                            .collect();
                        doc.fields.insert(field.name.clone(), Value::VecF32(out));
                    }
                    other => {
                        doc.fields.insert(field.name.clone(), other);
                    }
                },
                DataType::SparseFp16 | DataType::SparseFp32 => match v {
                    Value::SparseF16 { indices, values } => {
                        let out_vals: Vec<f32> = values.into_iter().map(|x| x.to_f32()).collect();
                        let (indices, out_vals) = Self::normalize_sparse_f32_pairs(indices, out_vals);
                        doc.fields.insert(
                            field.name.clone(),
                            Value::SparseF32 {
                                indices,
                                values: out_vals,
                            },
                        );
                    }
                    Value::SparseF32 { indices, values } => {
                        if field.data_type == DataType::SparseFp16 {
                            // SPARSE_VECTOR_FP16 stores fp16 values; round on write
                            // even if the caller provides fp32 payloads.
                            let out_vals: Vec<f32> = values
                                .into_iter()
                                .map(|x| half::f16::from_f32(x).to_f32())
                                .collect();
                            let (indices, out_vals) = Self::normalize_sparse_f32_pairs(indices, out_vals);
                            doc.fields.insert(
                                field.name.clone(),
                                Value::SparseF32 {
                                    indices,
                                    values: out_vals,
                                },
                            );
                        } else {
                            let (indices, values) = Self::normalize_sparse_f32_pairs(indices, values);
                            doc.fields.insert(
                                field.name.clone(),
                                Value::SparseF32 { indices, values },
                            );
                        }
                    }
                    other => {
                        doc.fields.insert(field.name.clone(), other);
                    }
                },
                _ => {
                    doc.fields.insert(field.name.clone(), v);
                }
            }
        }
    }

    fn normalize_binary_fields_for_write(schema: &CollectionSchema, doc: &mut Doc) {
        for field in &schema.fields {
            match field.data_type {
                DataType::Binary | DataType::Bytes => {
                    let Some(v) = doc.fields.get(&field.name).cloned() else { continue; };
                    if let Value::String(s) = v {
                        doc.fields
                            .insert(field.name.clone(), Value::Bytes(s.into_bytes()));
                    }
                }
                DataType::ArrayBinary => {
                    let Some(v) = doc.fields.get(&field.name).cloned() else { continue; };
                    if let Value::ArrayString(items) = v {
                        let out: Vec<Vec<u8>> =
                            items.into_iter().map(|s| s.into_bytes()).collect();
                        doc.fields.insert(field.name.clone(), Value::ArrayBinary(out));
                    }
                }
                _ => {}
            }
        }
    }

    pub fn insert(&self, docs: Vec<Doc>) -> ZResult<Vec<Status>> {
        self.check_not_readonly()?;
        if docs.len() > 1024 {
            return Err(Status::invalid_argument("Too many docs"));
        }
        let _guard = self.write_lock.lock();
        let version = self.cur_version();

        let mut results = Vec::with_capacity(docs.len());

        for mut doc in docs {
            Self::normalize_binary_fields_for_write(&version.schema, &mut doc);
            if let Err(s) = doc.validate(&version.schema, false) {
                results.push(s);
                continue;
            }
            Self::normalize_dense_vectors_for_write(&version.schema, &mut doc);
            if let Ok(Some(_)) = self.id_map.get(&doc.pk) {
                results.push(Status::already_exists(format!("pk '{}' already exists", doc.pk)));
                continue;
            }

            let doc_id = self.allocate_doc_id();
            doc.doc_id = doc_id;
            doc.op = Operator::Insert;

            // Write-ahead log before mutating state
            let wal_entry = WalEntry {
                op: WalOp::Insert,
                doc_id,
                prev_doc_id: None,
                pk: doc.pk.clone(),
                doc: Some(doc.clone()),
            };
            if let Err(s) = self.wal_append(&wal_entry) {
                results.push(s);
                continue;
            }

            self.id_map.insert(&doc.pk, doc_id)?;

            let mut writing = self.writing_segment.write();
            writing.insert(doc_id, doc)?;

            if self.should_rotate_writing(&writing, version.schema.max_doc_count_per_segment) {
                drop(writing);
                self.rotate_segment()?;
            }

            results.push(Status::OK());
        }

        Ok(results)
    }

    pub fn upsert(&self, docs: Vec<Doc>) -> ZResult<Vec<Status>> {
        self.check_not_readonly()?;
        if docs.len() > 1024 {
            return Err(Status::invalid_argument("Too many docs"));
        }
        let _guard = self.write_lock.lock();
        let version = self.cur_version();
        let max_docs_per_segment = version.schema.max_doc_count_per_segment;

        let mut results = Vec::with_capacity(docs.len());

        for mut doc in docs {
            Self::normalize_binary_fields_for_write(&version.schema, &mut doc);
            if let Err(s) = doc.validate(&version.schema, false) {
                results.push(s);
                continue;
            }
            Self::normalize_dense_vectors_for_write(&version.schema, &mut doc);
            let existing_id = self.id_map.get(&doc.pk)?;
            let (doc_id, prev_doc_id) = if let Some(old_id) = existing_id {
                (self.allocate_doc_id(), Some(old_id))
            } else {
                (self.allocate_doc_id(), None)
            };
            doc.doc_id = doc_id;
            doc.op = Operator::Upsert;

            let wal_entry = WalEntry {
                op: WalOp::Upsert,
                doc_id,
                prev_doc_id,
                pk: doc.pk.clone(),
                doc: Some(doc.clone()),
            };
            if let Err(s) = self.wal_append(&wal_entry) {
                results.push(s);
                continue;
            }

            if let Some(old_id) = prev_doc_id {
                self.delete_store.write().mark_deleted(old_id);
            }
            self.id_map.insert(&doc.pk, doc_id)?;

            let mut writing = self.writing_segment.write();
            writing.insert(doc_id, doc)?;
            if self.should_rotate_writing(&writing, max_docs_per_segment) {
                drop(writing);
                self.rotate_segment()?;
            }

            results.push(Status::OK());
        }

        Ok(results)
    }

    pub fn update(&self, docs: Vec<Doc>) -> ZResult<Vec<Status>> {
        self.check_not_readonly()?;
        if docs.len() > 1024 {
            return Err(Status::invalid_argument("Too many docs"));
        }
        let _guard = self.write_lock.lock();
        let version = self.cur_version();
        let max_docs_per_segment = version.schema.max_doc_count_per_segment;

        let mut results = Vec::with_capacity(docs.len());

        for mut doc in docs {
            Self::normalize_binary_fields_for_write(&version.schema, &mut doc);
            if let Err(s) = doc.validate(&version.schema, true) {
                results.push(s);
                continue;
            }
            let old_doc_id = match self.id_map.get(&doc.pk)? {
                None => {
                    results.push(Status::not_found(format!("pk '{}' not found", doc.pk)));
                    continue;
                }
                Some(id) => id,
            };
            let delete_bitmap = self.delete_store.read().bitmap();
            if delete_bitmap.contains(old_doc_id) {
                results.push(Status::not_found(format!("pk '{}' not found", doc.pk)));
                continue;
            }

            // Fetch existing doc and merge patch fields.
            let old_doc = self
                .fetch_by_ids(&[old_doc_id])?
                .remove(&old_doc_id)
                .ok_or_else(|| Status::internal("update failed: existing doc not found"))?;

            let mut merged = old_doc;
            for (k, v) in doc.fields.iter() {
                merged.fields.insert(k.clone(), v.clone());
            }

            let new_doc_id = self.allocate_doc_id();
            merged.doc_id = new_doc_id;
            merged.op = Operator::Update;
            Self::normalize_dense_vectors_for_write(&version.schema, &mut merged);

            let wal_entry = WalEntry {
                op: WalOp::Update,
                doc_id: new_doc_id,
                prev_doc_id: Some(old_doc_id),
                pk: doc.pk.clone(),
                doc: Some(merged.clone()),
            };
            if let Err(s) = self.wal_append(&wal_entry) {
                results.push(s);
                continue;
            }

            // Apply tombstone + PK remap before writing the new doc, keeping a
            // consistent lock order with query paths (delete_store → writing_segment).
            self.delete_store.write().mark_deleted(old_doc_id);
            self.id_map.insert(&doc.pk, new_doc_id)?;
            let mut writing = self.writing_segment.write();
            writing.insert(new_doc_id, merged)?;
            if self.should_rotate_writing(&writing, max_docs_per_segment) {
                drop(writing);
                self.rotate_segment()?;
            }

            results.push(Status::OK());
        }

        Ok(results)
    }

    pub fn delete(&self, pks: Vec<String>) -> ZResult<Vec<Status>> {
        self.check_not_readonly()?;
        let _guard = self.write_lock.lock();

        let pk_refs: Vec<&str> = pks.iter().map(|s| s.as_str()).collect();
        let doc_ids = self.id_map.multi_get(&pk_refs)?;

        let mut results = Vec::with_capacity(pks.len());
        let mut delete_store = self.delete_store.write();

        for (pk, maybe_id) in pks.iter().zip(doc_ids.iter()) {
            match maybe_id {
                None => {
                    results.push(Status::not_found(format!("pk '{}' not found", pk)));
                }
                Some(doc_id) => {
                    let wal_entry = WalEntry {
                        op: WalOp::Delete,
                        doc_id: *doc_id,
                        prev_doc_id: None,
                        pk: pk.clone(),
                        doc: None,
                    };
                    if let Err(s) = self.wal_append(&wal_entry) {
                        results.push(s);
                        continue;
                    }
                    delete_store.mark_deleted(*doc_id);
                    self.id_map.delete(pk)?;
                    results.push(Status::OK());
                }
            }
        }

        // Persist the updated delete bitmap and advance version delete_suffix.
        let new_suffix = delete_store.snapshot()?;
        drop(delete_store);
        let version = self.cur_version();
        let old_suffix = version.delete_suffix;
        let mut new_version = (*version).clone();
        new_version.delete_suffix = new_suffix;
        self.version_manager.flush(&new_version)?;
        if old_suffix != new_suffix {
            let _ = std::fs::remove_file(self.path.join(format!("delete_{}.bitmap", old_suffix)));
            let _ = fs::File::open(&self.path).and_then(|d| d.sync_all());
        }

        Ok(results)
    }

    pub fn delete_by_filter(&self, filter_str: &str) -> ZResult<Status> {
        self.check_not_readonly()?;
        let version = self.cur_version();
        // parse failures are surfaced as `Invalid filter: <parser error>`.
        let filter = parse_filter(filter_str)
            .map_err(|e| Status::invalid_argument(format!("Invalid filter: {}", e.message)))?;
        validate_filter_expr(&filter, &version.schema)?;
        let filter = rewrite_expressions(filter);
        enforce_max_filter_terms(&filter)?;
        let filter = crate::sqlengine::normalize_filter_expr_literals(filter, &version.schema)?;
        let _guard = self.write_lock.lock();
        let mut delete_store = self.delete_store.write();
        let delete_bitmap = delete_store.bitmap();

        // Compute deletions first, then append WAL, then mutate state. This
        // avoids applying deletes that can't be made durable.
        let mut to_delete: HashMap<u64, String> = HashMap::new();
        let mut writing_doc_ids = roaring::RoaringTreemap::new();

        // Scan writing segment.
        {
            let writing = self.writing_segment.read();
            let matched = writing.scan_filter(&filter, delete_bitmap.as_ref());
            for (doc_id, doc) in matched {
                writing_doc_ids.insert(doc_id);
                to_delete.insert(doc_id, doc.pk.clone());
            }
        }

        // Scan persisted segments.
        {
            let segs = self.persisted_segments.read();
            for seg in segs.iter() {
                let ids = seg.scan_filter_ids_limit(Some(&filter), delete_bitmap.as_ref(), usize::MAX)?;
                if ids.is_empty() {
                    continue;
                }
                let pks = seg.forward_store.read().get_pks_by_doc_ids(&ids)?;
                for (doc_id, maybe_pk) in ids.iter().zip(pks.iter()) {
                    if delete_bitmap.contains(*doc_id) {
                        continue;
                    }
                    // If a doc_id exists in the writing segment, that version
                    // is considered authoritative for filter evaluation.
                    if writing_doc_ids.contains(*doc_id) {
                        continue;
                    }
                    let Some(pk) = maybe_pk else { continue; };
                    to_delete.entry(*doc_id).or_insert_with(|| pk.clone());
                }
            }
        }

        let mut to_delete: Vec<(u64, String)> = to_delete.into_iter().collect();
        to_delete.sort_by_key(|(doc_id, _)| *doc_id);

        // Append WAL for all deletions.
        for (doc_id, pk) in &to_delete {
            let wal_entry = WalEntry {
                op: WalOp::Delete,
                doc_id: *doc_id,
                prev_doc_id: None,
                pk: pk.clone(),
                doc: None,
            };
            self.wal_append(&wal_entry)?;
        }

        // Apply deletions.
        for (doc_id, pk) in &to_delete {
            delete_store.mark_deleted(*doc_id);
            self.id_map.delete(pk)?;
        }

        // Persist the updated delete bitmap and advance version delete_suffix.
        let new_suffix = delete_store.snapshot()?;
        drop(delete_store);
        let version = self.cur_version();
        let old_suffix = version.delete_suffix;
        let mut new_version = (*version).clone();
        new_version.delete_suffix = new_suffix;
        self.version_manager.flush(&new_version)?;
        if old_suffix != new_suffix {
            let _ = std::fs::remove_file(self.path.join(format!("delete_{}.bitmap", old_suffix)));
            let _ = fs::File::open(&self.path).and_then(|d| d.sync_all());
        }

        Ok(Status::OK())
    }

    // ── DQL ───────────────────────────────────────────────────────────────────

    /// Execute a SQL SELECT statement against this collection.
    ///
    /// Supported syntax:
    /// `SELECT <fields|*> FROM <table> [WHERE <expr>] [ORDER BY ...] [LIMIT n]`
    ///
    /// Notes:
    /// - `ORDER BY` is applied to the returned result set (after vector recall, if any).
    /// - Vector search is supported via a single vector condition in WHERE:
    ///   `<vector_field> = [1,2,3]` (or `[[1,2,3]]`), which must not be under an `OR` ancestor.
    ///   Multi-row matrix literals (e.g. `[[...],[...]]`) are interpreted as a single
    ///   flattened query vector by concatenating the inner vectors (row-major).
    pub fn query_sql(&self, sql: &str) -> ZResult<Vec<Arc<Doc>>> {
        const DEFAULT_TOPN: usize = 20;

        let select = SqlSelect::parse(sql)?;
        let version = self.cur_version();

        // This SQL surface is executed *against a single collection*. Enforce
        // table name matching to avoid silently querying the wrong collection.
        if select.table != version.schema.name {
            return Err(Status::invalid_argument(format!(
                "table not found: {}",
                select.table
            )));
        }

        let topk = match select.limit {
            Some(n) if n > 0 => n as usize,
            _ => DEFAULT_TOPN,
        };

        // ── WHERE: split vector condition vs scalar filter ──────────────────
        fn split_vector_condition_with_schema(
            expr: LogicExpr,
            schema: &CollectionSchema,
        ) -> ZResult<(Option<crate::sqlengine::query::VectorCond>, Option<LogicExpr>)> {
            fn field_is_vector(schema: &CollectionSchema, field: &str) -> bool {
                schema
                    .get_field(field)
                    .is_some_and(|fs| fs.data_type.is_vector())
            }

            fn field_exists(schema: &CollectionSchema, field: &str) -> bool {
                schema.get_field(field).is_some()
            }

            fn is_vector_lit(v: &ValueExpr) -> bool {
                matches!(v, ValueExpr::VectorLiteral(_) | ValueExpr::MatrixLiteral(_))
            }

            fn invalid_more_than_one(first: &str, second: &str) -> Status {
                // SearchCondCheckWalker::relation_expr_check(...)
                // "more than one vector search is not supported."
                Status::invalid_argument(format!(
                    "more than one vector search is not supported. {first} {second}"
                ))
            }

            fn remove(
                expr: LogicExpr,
                schema: &CollectionSchema,
                or_ancestor: bool,
                first_vector_text: &mut Option<String>,
            ) -> ZResult<(Option<crate::sqlengine::query::VectorCond>, Option<LogicExpr>)> {
                match expr {
                    LogicExpr::Or(a, b) => {
                        // Children are under an OR ancestor.
                        let (va, ra) = remove(*a, schema, true, first_vector_text)?;
                        let (vb, rb) = remove(*b, schema, true, first_vector_text)?;
                        // Any vector condition under OR is invalid.
                        if va.is_some() || vb.is_some() {
                            return Err(Status::invalid_argument(
                                "vector condition must NOT be OR ancestor.",
                            ));
                        }
                        let rem = match (ra, rb) {
                            (None, None) => None,
                            (Some(x), None) | (None, Some(x)) => Some(x),
                            (Some(x), Some(y)) => Some(LogicExpr::Or(Box::new(x), Box::new(y))),
                        };
                        Ok((None, rem))
                    }
                    LogicExpr::And(a, b) => {
                        let (va, ra) = remove(*a, schema, or_ancestor, first_vector_text)?;
                        let (vb, rb) = remove(*b, schema, or_ancestor, first_vector_text)?;

                        if let (Some(v1), Some(v2)) = (va.as_ref(), vb.as_ref()) {
                            return Err(invalid_more_than_one(
                                first_vector_text
                                    .as_deref()
                                    .unwrap_or(v1.field.as_str()),
                                v2.field.as_str(),
                            ));
                        }
                        let v = va.or(vb);
                        let rem = match (ra, rb) {
                            (None, None) => None,
                            (Some(x), None) | (None, Some(x)) => Some(x),
                            (Some(x), Some(y)) => Some(LogicExpr::And(Box::new(x), Box::new(y))),
                        };
                        Ok((v, rem))
                    }
                    LogicExpr::Rel(rel) => {
                        let rel_text = rel.to_filter_string();
                        match &rel {
                            RelExpr::Compare { lhs, op, rhs } => {
                                // vector conditions are recognized by vector-field
                                // schema + '='. Reject misuse early so we never forward a VECTOR
                                // literal into the scalar filter parser (which can't parse it).
                                if let ValueExpr::Ident(field) = lhs {
                                    if field_is_vector(schema, field.as_str()) {
                                        if or_ancestor {
                                            return Err(Status::invalid_argument(
                                                "vector condition must NOT be OR ancestor.",
                                            ));
                                        }
                                        if *op != CmpOp::Eq {
                                            return Err(Status::invalid_argument(format!(
                                                "vector field only support EQ. {}",
                                                rel_text
                                            )));
                                        }
                                        match rhs {
                                            ValueExpr::VectorLiteral(v) => {
                                                first_vector_text
                                                    .get_or_insert_with(|| rel_text.clone());
                                                return Ok((
                                                    Some(crate::sqlengine::query::VectorCond {
                                                        field: field.clone(),
                                                        literal:
                                                            crate::sqlengine::query::VectorLiteral::Vector(
                                                                v.clone(),
                                                            ),
                                                    }),
                                                    None,
                                                ));
                                            }
                                            ValueExpr::MatrixLiteral(rows) => {
                                                first_vector_text
                                                    .get_or_insert_with(|| rel_text.clone());
                                                return Ok((
                                                    Some(crate::sqlengine::query::VectorCond {
                                                        field: field.clone(),
                                                        literal:
                                                            crate::sqlengine::query::VectorLiteral::Matrix(
                                                                rows.clone(),
                                                            ),
                                                    }),
                                                    None,
                                                ));
                                            }
                                            _ => {
                                                return Err(Status::invalid_argument(
                                                    "invalid vector value node.",
                                                ));
                                            }
                                        }
                                    }

                                    // Non-vector field compared to VECTOR/MATRIX literal:
                                    if is_vector_lit(rhs) {
                                        if field_exists(schema, field.as_str()) {
                                            return Err(Status::invalid_argument(format!(
                                                "field type and value type not match in relation expr. {}",
                                                rel_text
                                            )));
                                        }
                                        return Err(Status::invalid_argument(format!(
                                            "vector vector not supported for schema free field in relation expr: {}",
                                            rel_text
                                        )));
                                    }
                                } else if is_vector_lit(rhs) {
                                    // Should never happen (lhs must be ID or function call).
                                    return Err(Status::invalid_argument(format!(
                                        "left side in relation expr must be single field name or function call. {}",
                                        rel_text
                                    )));
                                }
                            }
                            RelExpr::Like { field, pattern } => {
                                // LIKE only supports string patterns. If someone
                                // writes .name LIKE [1,2]., returns an error during LIKE
                                // phrase check.
                                if is_vector_lit(pattern) {
                                    return Err(Status::invalid_argument(
                                        "like phrase only support string now.",
                                    ));
                                }
                                // Also reject LIKE on vector fields (vector only supports EQ).
                                if let ValueExpr::Ident(name) = field {
                                    if field_is_vector(schema, name.as_str()) {
                                        if or_ancestor {
                                            return Err(Status::invalid_argument(
                                                "vector condition must NOT be OR ancestor.",
                                            ));
                                        }
                                        return Err(Status::invalid_argument(format!(
                                            "vector field only support EQ. {}",
                                            rel_text
                                        )));
                                    }
                                }
                            }
                            RelExpr::InList { field, .. }
                            | RelExpr::Contain { field, .. }
                            | RelExpr::IsNull { field, .. } => {
                                // vector fields only support EQ.
                                if let ValueExpr::Ident(name) = field {
                                    if field_is_vector(schema, name.as_str()) {
                                        if or_ancestor {
                                            return Err(Status::invalid_argument(
                                                "vector condition must NOT be OR ancestor.",
                                            ));
                                        }
                                        return Err(Status::invalid_argument(format!(
                                            "vector field only support EQ. {}",
                                            rel_text
                                        )));
                                    }
                                }
                            }
                        }

                        Ok((None, Some(LogicExpr::Rel(rel))))
                    }
                }
            }

            let mut first_vector_text: Option<String> = None;
            remove(expr, schema, false, &mut first_vector_text)
        }

        let (vector_cond, scalar_expr) = match select.where_expr {
            None => (None, None),
            Some(expr) => split_vector_condition_with_schema(expr, &version.schema)?,
        };
        let filter = scalar_expr
            .as_ref()
            .map(|e| e.to_filter_string())
            .and_then(|s| {
                let trimmed = s.trim();
                if trimmed.is_empty() {
                    None
                } else {
                    Some(trimmed.to_string())
                }
            });

        // ── ORDER BY (validation + fetch requirements) ─────────────────────
        #[derive(Clone, Copy, Debug, PartialEq, Eq)]
        enum OrderBySystem {
            Uid,
            RowId,
            GlobalDocId,
            Score,
        }

        #[derive(Clone, Debug)]
        enum OrderByField {
            System(OrderBySystem),
            Scalar { name: String, dt: DataType },
        }

        let mut order_by: Vec<(OrderByField, bool)> = Vec::new(); // (field, desc)
        let mut order_by_scalar_fetch: Vec<String> = Vec::new();
        let mut needs_row_id_base = false;
        let mut needs_doc_id_for_order_by = false;
        for item in &select.order_by {
            let field = item.field.as_str();
            let (f, dt_opt) = match field {
                SYS_USER_ID => (OrderByField::System(OrderBySystem::Uid), None),
                SYS_LOCAL_ROW_ID => {
                    needs_row_id_base = true;
                    needs_doc_id_for_order_by = true;
                    (OrderByField::System(OrderBySystem::RowId), None)
                }
                SYS_GLOBAL_DOC_ID => {
                    needs_doc_id_for_order_by = true;
                    (OrderByField::System(OrderBySystem::GlobalDocId), None)
                }
                SYS_SCORE => (OrderByField::System(OrderBySystem::Score), None),
                _ => {
                    let fs = version
                        .schema
                        .get_field(field)
                        .ok_or_else(|| Status::invalid_argument(format!("{field} not defined in schema")))?;
                    if fs.data_type.is_vector() {
                        // ORDER BY fields are validated using `get_forward_field`,
                        // so vector fields are treated as "not defined in schema".
                        return Err(Status::invalid_argument(format!("{field} not defined in schema")));
                    }
                    if fs.data_type.is_array() {
                        // QueryAnalyzer order-by validation.
                        return Err(Status::invalid_argument(
                            "order by fields should not be array data type",
                        ));
                    }
                    (
                        OrderByField::Scalar {
                            name: field.to_string(),
                            dt: fs.data_type,
                        },
                        Some(field.to_string()),
                    )
                }
            };
            if let Some(n) = dt_opt {
                order_by_scalar_fetch.push(n);
            }
            order_by.push((f, item.desc));
        }
        order_by_scalar_fetch.sort();
        order_by_scalar_fetch.dedup();

        // ── SELECT list → output controls / projection ─────────────────────
        let mut saw_asterisk = false;
        let mut scalar_sources: Vec<String> = Vec::new();
        let mut vector_sources: Vec<String> = Vec::new();
        let mut scalar_selects: Vec<(String, String)> = Vec::new(); // (source, output)
        let mut vector_selects: Vec<(String, String)> = Vec::new(); // (source, output)
        let mut scalar_keep_sources: std::collections::HashSet<String> = std::collections::HashSet::new();
        let mut vector_keep_sources: std::collections::HashSet<String> = std::collections::HashSet::new();

        let mut uid_outputs: Vec<String> = Vec::new();
        let mut row_id_outputs: Vec<String> = Vec::new();
        let mut global_doc_id_outputs: Vec<String> = Vec::new();
        let mut score_outputs: Vec<String> = Vec::new();

        for item in &select.selected {
            match item {
                SqlSelectItem::Asterisk => {
                    saw_asterisk = true;
                }
                SqlSelectItem::Field { name, alias } => {
                    let out_name = alias.clone().unwrap_or_else(|| name.clone());
                    match name.as_str() {
                        SYS_USER_ID => uid_outputs.push(out_name),
                        SYS_LOCAL_ROW_ID => row_id_outputs.push(out_name),
                        SYS_GLOBAL_DOC_ID => global_doc_id_outputs.push(out_name),
                        SYS_SCORE => score_outputs.push(out_name),
                        _ => {
                            let fs = version
                                .schema
                                .get_field(name)
                                .ok_or_else(|| {
                                    Status::invalid_argument(format!("{name} not defined in schema"))
                                })?;
                            if fs.data_type.is_vector() {
                                vector_sources.push(name.clone());
                                vector_selects.push((name.clone(), out_name.clone()));
                                if out_name == *name {
                                    vector_keep_sources.insert(name.clone());
                                }
                            } else {
                                scalar_sources.push(name.clone());
                                scalar_selects.push((name.clone(), out_name.clone()));
                                if out_name == *name {
                                    scalar_keep_sources.insert(name.clone());
                                }
                            }
                        }
                    }
                }
            }
        }

        scalar_sources.sort();
        scalar_sources.dedup();
        vector_sources.sort();
        vector_sources.dedup();

        // Ensure ORDER BY scalar fields are fetched even if not selected.
        for f in &order_by_scalar_fetch {
            if !scalar_sources.iter().any(|s| s == f) {
                scalar_sources.push(f.clone());
            }
        }
        scalar_sources.sort();
        scalar_sources.dedup();

        let include_vector = !vector_sources.is_empty();
        // SQL execution uses `doc_id` internally for system columns and ordering,
        // but only exposes it on the returned `Doc` when `_finch_g_doc_id_` is
        // selected.
        let expose_doc_id_member = !global_doc_id_outputs.is_empty();
        let include_doc_id = expose_doc_id_member
            || !row_id_outputs.is_empty()
            || needs_row_id_base
            || needs_doc_id_for_order_by;

        let output_fields: Option<Vec<String>> = if saw_asterisk {
            None
        } else if scalar_sources.is_empty() {
            Some(Vec::new())
        } else {
            Some(scalar_sources.clone())
        };

        // ── Vector condition (optional) ────────────────────────────────────
	        let mut query = VectorQuery {
	            topk,
	            field_name: String::new(),
	            id: None,
	            query_vector: Vec::new(),
	            query_vector_u32: Vec::new(),
	            query_vector_u64: Vec::new(),
	            sparse_indices: Vec::new(),
	            sparse_values: Vec::new(),
            filter,
            include_vector,
            include_doc_id,
            output_fields,
            query_params: finch_types::QueryParams::default(),
        };

        if let Some(vc) = vector_cond {
            let vector_fs = version.schema.get_field(vc.field.as_str()).ok_or_else(|| {
                Status::invalid_argument(format!("vector field not found: {}", vc.field))
            })?;
            if !vector_fs.data_type.is_vector() {
                return Err(Status::invalid_argument(format!(
                    "vector field not found: {}",
                    vc.field
                )));
            }

            match vc.literal {
                SqlVectorLiteral::Vector(v) => {
                    query.field_name = vc.field;
                    match vector_fs.data_type {
                        DataType::VectorBinary32 => {
                            query.query_vector_u32 = parse_vector_literal_u32(v.as_str())?;
                        }
                        DataType::VectorBinary64 => {
                            query.query_vector_u64 = parse_vector_literal_u64(v.as_str())?;
                        }
                        dt if dt.is_sparse() => {
                            let values = parse_vector_literal_f32(v.as_str())?;
                            query.sparse_indices = (0..values.len() as u32).collect();
                            query.sparse_values = values;
                        }
                        _ => {
                            query.query_vector = parse_vector_literal_f32(v.as_str())?;
                        }
                    }
                }
                SqlVectorLiteral::Matrix(rows) => {
                    query.field_name = vc.field;
                    match vector_fs.data_type {
                        DataType::VectorBinary32 => {
                            let mut v: Vec<u32> = Vec::new();
                            for r in &rows {
                                v.extend(parse_vector_literal_u32(r.as_str())?);
                            }
                            query.query_vector_u32 = v;
                        }
                        DataType::VectorBinary64 => {
                            let mut v: Vec<u64> = Vec::new();
                            for r in &rows {
                                v.extend(parse_vector_literal_u64(r.as_str())?);
                            }
                            query.query_vector_u64 = v;
                        }
                        dt if dt.is_sparse() => {
                            let mut values: Vec<f32> = Vec::new();
                            for r in &rows {
                                values.extend(parse_vector_literal_f32(r.as_str())?);
                            }
                            query.sparse_indices = (0..values.len() as u32).collect();
                            query.sparse_values = values;
                        }
                        _ => {
                            let mut v: Vec<f32> = Vec::new();
                            for r in &rows {
                                v.extend(parse_vector_literal_f32(r.as_str())?);
                            }
                            query.query_vector = v;
                        }
                    }
                }
            }
        }

        let mut docs = self.query(query)?;

        let needs_projection = include_vector
            || !uid_outputs.is_empty()
            || !row_id_outputs.is_empty()
            || !global_doc_id_outputs.is_empty()
            || !score_outputs.is_empty()
            || !order_by.is_empty()
            || scalar_selects.iter().any(|(s, o)| s != o)
            || vector_selects.iter().any(|(s, o)| s != o);

        // Apply SQL-only output shaping:
        // - apply aliases (and duplicate source columns when requested)
        // - select specific vector fields (VectorQuery's include_vector returns all vectors)
        // - project system columns into `doc.fields` only when explicitly selected
        if needs_projection {
            #[derive(Clone, Debug)]
            enum OrderKey {
                Null,
                Bool(bool),
                I64(i64),
                U64(u64),
                F64(f64),
                String(String),
                Bytes(Vec<u8>),
            }

            fn cmp_key(a: &OrderKey, b: &OrderKey, desc: bool) -> std::cmp::Ordering {
                use std::cmp::Ordering;
                // Stable, deterministic ordering:
                // - NULL always sorts last (regardless of ASC/DESC).
                let a_null = matches!(a, OrderKey::Null);
                let b_null = matches!(b, OrderKey::Null);
                if a_null && b_null {
                    return Ordering::Equal;
                }
                if a_null {
                    return Ordering::Greater;
                }
                if b_null {
                    return Ordering::Less;
                }

                let ord = match (a, b) {
                    (OrderKey::Bool(x), OrderKey::Bool(y)) => x.cmp(y),
                    (OrderKey::I64(x), OrderKey::I64(y)) => x.cmp(y),
                    (OrderKey::U64(x), OrderKey::U64(y)) => x.cmp(y),
                    (OrderKey::F64(x), OrderKey::F64(y)) => x
                        .partial_cmp(y)
                        .unwrap_or_else(|| if x.is_nan() && y.is_nan() { Ordering::Equal } else if x.is_nan() { Ordering::Greater } else { Ordering::Less }),
                    (OrderKey::String(x), OrderKey::String(y)) => x.cmp(y),
                    (OrderKey::Bytes(x), OrderKey::Bytes(y)) => x.cmp(y),
                    // Mismatched types should not occur if schema validation is correct.
                    // Define an arbitrary but stable order anyway.
                    _ => {
                        fn rank(k: &OrderKey) -> u8 {
                            match k {
                                OrderKey::Null => 0,
                                OrderKey::Bool(_) => 1,
                                OrderKey::I64(_) => 2,
                                OrderKey::U64(_) => 3,
                                OrderKey::F64(_) => 4,
                                OrderKey::String(_) => 5,
                                OrderKey::Bytes(_) => 6,
                            }
                        }
                        rank(a).cmp(&rank(b))
                    }
                };
                if desc { ord.reverse() } else { ord }
            }

            // Precompute segment ranges for `_finch_row_id_` derivation:
            // - persisted segments: segment-local row index within the forward store
            // - writing segment: doc_id - writing_min_doc_id (append-order row index)
            let mut persisted_ranges: Vec<(u64, u64, Arc<PersistedSegment>)> = {
                let segs = self.persisted_segments.read();
                segs.iter()
                    .map(|s| (s.min_doc_id, s.max_doc_id, s.clone()))
                    .collect()
            };
            persisted_ranges.sort_by_key(|(min, _, _)| *min);
            let (writing_min, writing_max) = {
                let w = self.writing_segment.read();
                (
                    w.min_doc_id.load(Ordering::Relaxed),
                    w.max_doc_id.load(Ordering::Relaxed),
                )
            };
            let row_id_for_doc_id = |id: u64| -> Option<u64> {
                // Binary-search by max doc_id (ranges are ordered, non-overlapping).
                let mut lo = 0usize;
                let mut hi = persisted_ranges.len();
                while lo < hi {
                    let mid = (lo + hi) / 2;
                    let (_min, max, _seg) = &persisted_ranges[mid];
                    if *max < id {
                        lo = mid + 1;
                    } else {
                        hi = mid;
                    }
                }
                if lo < persisted_ranges.len() {
                    let (min, max, seg) = &persisted_ranges[lo];
                    if id >= *min && id <= *max {
                        return seg.forward_store.read().row_index_of_doc_id(id);
                    }
                }
                if writing_min != u64::MAX && id >= writing_min && id <= writing_max {
                    return Some(id.saturating_sub(writing_min));
                }
                None
            };

            let vector_source_set: std::collections::HashSet<&str> =
                vector_sources.iter().map(|s| s.as_str()).collect();

            let mut out: Vec<(Vec<OrderKey>, Arc<Doc>)> = Vec::with_capacity(docs.len());
            for doc in docs.drain(..) {
                let mut d = (*doc).clone();
                let order_keys: Vec<OrderKey> = if order_by.is_empty() {
                    Vec::new()
                } else {
                    let mut keys: Vec<OrderKey> = Vec::with_capacity(order_by.len());
                    for (field, _desc) in &order_by {
                        let k = match field {
                            OrderByField::System(sys) => match sys {
                                OrderBySystem::Uid => OrderKey::String(d.pk.clone()),
                                OrderBySystem::GlobalDocId => OrderKey::U64(d.doc_id),
                                OrderBySystem::Score => OrderKey::F64(d.score as f64),
                                OrderBySystem::RowId => {
                                    let row_id = row_id_for_doc_id(d.doc_id).ok_or_else(|| {
                                        Status::internal(format!(
                                            "failed to resolve segment for doc_id={}",
                                            d.doc_id
                                        ))
                                    })?;
                                    OrderKey::U64(row_id)
                                }
                            },
                            OrderByField::Scalar { name, dt } => {
                                let Some(v) = d.fields.get(name) else {
                                    keys.push(OrderKey::Null);
                                    continue;
                                };
                                if v.is_null() {
                                    keys.push(OrderKey::Null);
                                    continue;
                                }
                                let key = match *dt {
                                    DataType::Bool => match v {
                                        Value::Bool(x) => OrderKey::Bool(*x),
                                        _ => OrderKey::Null,
                                    },
                                    DataType::Int8 => match v {
                                        Value::I8(x) => OrderKey::I64(*x as i64),
                                        _ => OrderKey::Null,
                                    },
                                    DataType::Int16 => match v {
                                        Value::I16(x) => OrderKey::I64(*x as i64),
                                        _ => OrderKey::Null,
                                    },
                                    DataType::Int32 => match v {
                                        Value::I32(x) => OrderKey::I64(*x as i64),
                                        _ => OrderKey::Null,
                                    },
                                    DataType::Int64 => match v {
                                        Value::I64(x) => OrderKey::I64(*x),
                                        _ => OrderKey::Null,
                                    },
                                    DataType::Uint8 => match v {
                                        Value::U8(x) => OrderKey::U64(*x as u64),
                                        _ => OrderKey::Null,
                                    },
                                    DataType::Uint16 => match v {
                                        Value::U16(x) => OrderKey::U64(*x as u64),
                                        _ => OrderKey::Null,
                                    },
                                    DataType::Uint32 => match v {
                                        Value::U32(x) => OrderKey::U64(*x as u64),
                                        _ => OrderKey::Null,
                                    },
                                    DataType::Uint64 => match v {
                                        Value::U64(x) => OrderKey::U64(*x),
                                        _ => OrderKey::Null,
                                    },
                                    DataType::Float16 => match v {
                                        Value::F16(x) => OrderKey::F64(x.to_f32() as f64),
                                        _ => OrderKey::Null,
                                    },
                                    DataType::Float32 => match v {
                                        Value::F32(x) => OrderKey::F64(*x as f64),
                                        _ => OrderKey::Null,
                                    },
                                    DataType::Float64 => match v {
                                        Value::F64(x) => OrderKey::F64(*x),
                                        _ => OrderKey::Null,
                                    },
                                    DataType::String => match v {
                                        Value::String(s) => OrderKey::String(s.clone()),
                                        _ => OrderKey::Null,
                                    },
                                    DataType::Bytes | DataType::Binary => match v {
                                        Value::Bytes(b) => OrderKey::Bytes(b.clone()),
                                        _ => OrderKey::Null,
                                    },
                                    _ => OrderKey::Null,
                                };
                                key
                            }
                        };
                        keys.push(k);
                    }
                    keys
                };

                // Vector projection first (so alias copies read from canonical source keys).
                if include_vector {
                    d.fields.retain(|k, v| !v.is_vector() || vector_source_set.contains(k.as_str()));
                    for (src, out_name) in &vector_selects {
                        if let Some(v) = d.fields.get(src).cloned() {
                            d.fields.insert(out_name.clone(), v);
                        }
                    }
                    for src in &vector_sources {
                        if !vector_keep_sources.contains(src) {
                            d.fields.remove(src);
                        }
                    }
                }

                // Scalar aliases / duplication.
                for (src, out_name) in &scalar_selects {
                    if let Some(v) = d.fields.get(src).cloned() {
                        d.fields.insert(out_name.clone(), v);
                    }
                }
                if !saw_asterisk {
                    for src in &scalar_sources {
                        if !scalar_keep_sources.contains(src) {
                            d.fields.remove(src);
                        }
                    }
                }

                // System columns (virtual).
                for out_name in &uid_outputs {
                    d.fields
                        .insert(out_name.clone(), Value::String(d.pk.clone()));
                }
                for out_name in &global_doc_id_outputs {
                    d.fields.insert(out_name.clone(), Value::U64(d.doc_id));
                }
                for out_name in &score_outputs {
                    d.fields.insert(out_name.clone(), Value::F32(d.score));
                }
                if !row_id_outputs.is_empty() {
                    let row_id = row_id_for_doc_id(d.doc_id).ok_or_else(|| {
                        Status::internal(format!(
                            "failed to resolve segment for doc_id={}",
                            d.doc_id
                        ))
                    })?;
                    for out_name in &row_id_outputs {
                        d.fields.insert(out_name.clone(), Value::U64(row_id));
                    }
                }

                if !expose_doc_id_member {
                    d.doc_id = 0;
                }

                out.push((order_keys, Arc::new(d)));
            }

            if !order_by.is_empty() {
                out.sort_by(|(ka, da), (kb, db)| {
                    use std::cmp::Ordering;
                    for (i, (_f, desc)) in order_by.iter().enumerate() {
                        let a = ka.get(i).unwrap_or(&OrderKey::Null);
                        let b = kb.get(i).unwrap_or(&OrderKey::Null);
                        let ord = cmp_key(a, b, *desc);
                        if ord != Ordering::Equal {
                            return ord;
                        }
                    }
                    da.pk.cmp(&db.pk)
                });
            }

            return Ok(out.into_iter().map(|(_, d)| d).collect());
        }

        Ok(docs)
    }

	    pub fn query(&self, query: VectorQuery) -> ZResult<Vec<Arc<Doc>>> {
	        self.query_impl(query, None)
	    }

	    pub fn query_int_ids(&self, query: VectorQuery) -> ZResult<Vec<i64>> {
	        if let Some(ids) = self.try_query_int_ids_fast(&query)? {
	            return Ok(ids);
	        }

	        let mut query = query;
	        query.include_vector = false;
	        query.include_doc_id = false;
	        query.output_fields = Some(Vec::new());
	        self.query(query)?
	            .into_iter()
	            .map(|doc| {
	                doc.pk.parse::<i64>().map_err(|e| {
	                    Status::invalid_argument(format!("query result pk is not an integer: {}", e))
	                })
	            })
	            .collect()
	    }

	    pub fn query_profiled(&self, query: VectorQuery) -> ZResult<(Vec<Arc<Doc>>, QueryProfile)> {
	        let start = std::time::Instant::now();
	        let mut profile = QueryProfile::default();
	        let docs = self.query_impl(query, Some(&mut profile))?;
	        profile.total = start.elapsed();
	        profile.result_count = docs.len();
	        Ok((docs, profile))
	    }

	    fn try_query_int_ids_fast(&self, query: &VectorQuery) -> ZResult<Option<Vec<i64>>> {
	        const MAX_QUERY_TOPK: usize = 1024;

	        if query.topk > MAX_QUERY_TOPK {
	            return Err(Status::invalid_argument(format!(
	                "query validate failed: topk[{}] is too large, max is {}",
	                query.topk, MAX_QUERY_TOPK
	            )));
	        }
	        if query.id.is_some()
	            || query.query_vector.is_empty()
	            || !query.query_vector_u32.is_empty()
	            || !query.query_vector_u64.is_empty()
	            || !query.sparse_indices.is_empty()
	            || !query.sparse_values.is_empty()
	            || query.filter.as_deref().is_some_and(|f| !f.trim().is_empty())
	            || query.query_params.bf_pks.is_some()
	            || query.query_params.effective_is_linear()
	            || query.query_params.use_refiner
	            || query.query_params.effective_radius().is_some()
	        {
	            return Ok(None);
	        }

	        let version = self.cur_version();
	        let field = query.field_name.trim();
	        if field.is_empty() {
	            return Err(Status::invalid_argument(format!(
	                "query validate failed: vector_field[{}] not defined in the collection schema",
	                query.field_name
	            )));
	        }

	        let field_schema = version.schema.get_field(field).ok_or_else(|| {
	            Status::invalid_argument(format!(
	                "query validate failed: vector_field[{}] not defined in the collection schema",
	                field
	            ))
	        })?;
	        if field_schema.data_type != DataType::VectorFp32 {
	            return Ok(None);
	        }
	        let dim = field_schema.dimension.unwrap_or(0);
	        if dim == 0 || query.query_vector.len() != dim {
	            return Err(Status::invalid_argument(
	                "query validate failed: dimension is invalid",
	            ));
	        }

	        let metric = field_schema
	            .index_params
	            .as_ref()
	            .and_then(|p| p.metric())
	            .unwrap_or(finch_types::MetricType::InnerProduct);
	        let ef_or_nprobe = query.query_params.ef.or(query.query_params.n_probe);
	        let delete_bitmap = self.delete_store.read().bitmap();
	        let topk = query.topk;
	        let mut all_results: Vec<(u64, f32)> = Vec::new();

	        {
	            let segs = self.persisted_segments.read();
	            all_results.reserve(topk.saturating_mul(segs.len().saturating_add(1)));

	            let search_segment = |seg: &Arc<PersistedSegment>| {
	                seg.search_vectors(
	                    field,
	                    &query.query_vector,
	                    topk,
	                    ef_or_nprobe,
	                    false,
	                    delete_bitmap.clone(),
	                    None,
	                    metric,
	                )
	            };

	            let segment_results: Vec<ZResult<Vec<(u64, f32)>>> = if segs.len() <= 1 {
	                segs.iter().map(search_segment).collect()
	            } else if query.query_params.concurrency.is_none() {
	                static FAST_QUERY_SEGMENT_POOL: OnceLock<rayon::ThreadPool> = OnceLock::new();
	                let query_pool = FAST_QUERY_SEGMENT_POOL.get_or_init(|| {
	                    rayon::ThreadPoolBuilder::new()
	                        .num_threads(2)
	                        .build()
	                        .expect("failed to build finch fast query segment pool")
	                });
	                query_pool.install(|| segs.par_iter().map(search_segment).collect())
	            } else {
	                let maybe_query_pool = Self::build_thread_pool(query.query_params.concurrency)?;
	                let query_pool = maybe_query_pool
	                    .as_ref()
	                    .unwrap_or_else(|| crate::config::query_pool());
	                query_pool.install(|| segs.par_iter().map(search_segment).collect())
	            };
	            for res in segment_results {
	                all_results.extend(res?);
	            }
	        }

	        {
	            let writing = self.writing_segment.read();
	            all_results.extend(writing.search_dense_vectors(
	                field,
	                &query.query_vector,
	                topk,
	                delete_bitmap.as_ref(),
	                None,
	            )?);
	        }

	        all_results.sort_by(|a, b| a.1.partial_cmp(&b.1).unwrap_or(std::cmp::Ordering::Equal));
	        all_results.truncate(topk);
	        let doc_ids: Vec<u64> = all_results.iter().map(|(id, _)| *id).collect();
	        self.fetch_i64_pks_by_ids_ordered(&doc_ids).map(Some)
	    }

	    fn query_impl(
	        &self,
	        query: VectorQuery,
	        mut profile: Option<&mut QueryProfile>,
	    ) -> ZResult<Vec<Arc<Doc>>> {
	        use crate::segment::persisted::compute_distance;
	        use crate::segment::persisted::{compute_hamming_u32, compute_hamming_u64};
	        use finch_core::algorithm::flat_sparse::SparseVector;
	        use half::f16;

	        const MAX_QUERY_TOPK: usize = 1024;
	        const MAX_OUTPUT_FIELDS: usize = 1024;
	        const MAX_SPARSE_DIM: usize = 4096;

	        let mut query = query;
	        let prepare_start = std::time::Instant::now();

        // system columns can be selected even though they are not part of the
        // user-defined schema.
        let wants_uid = query
            .output_fields
            .as_ref()
            .is_some_and(|v| v.iter().any(|f| f == SYS_USER_ID));
        let wants_row_id = query
            .output_fields
            .as_ref()
            .is_some_and(|v| v.iter().any(|f| f == SYS_LOCAL_ROW_ID));
        let wants_global_doc_id = query
            .output_fields
            .as_ref()
            .is_some_and(|v| v.iter().any(|f| f == SYS_GLOBAL_DOC_ID));
        let wants_score = query
            .output_fields
            .as_ref()
            .is_some_and(|v| v.iter().any(|f| f == SYS_SCORE));
        let original_include_doc_id = query.include_doc_id;
        let expose_doc_id_member = original_include_doc_id || wants_global_doc_id;
        if wants_row_id || wants_global_doc_id {
            // Keep doc_id available internally for system column injection; we
            // may still hide it on the returned Doc depending on
            // `expose_doc_id_member`.
            query.include_doc_id = true;
        }

        if query.topk > MAX_QUERY_TOPK {
            return Err(Status::invalid_argument(format!(
                "query validate failed: topk[{}] is too large, max is {}",
                query.topk, MAX_QUERY_TOPK
            )));
        }
        if let Some(fields) = query.output_fields.as_ref() {
            if fields.len() > MAX_OUTPUT_FIELDS {
                return Err(Status::invalid_argument(format!(
                    "query validate failed: output_fields is too large, max is {}",
                    MAX_OUTPUT_FIELDS
                )));
            }
        }

        let version = self.cur_version();

        // output_fields are validated against the schema and may
        // include "*" (asterisk). Asterisk means "select all scalar fields";
        // vector fields are controlled independently by `include_vector`.
        if let Some(fields) = query.output_fields.as_ref() {
            for f in fields.iter().filter(|f| f.as_str() != "*") {
                if is_system_column(f.as_str()) || f.as_str() == SYS_SCORE {
                    continue;
                }
                if !version.schema.has_field(f) {
                    return Err(Status::invalid_argument(format!("{f} not defined in schema")));
                }
            }
            if fields.iter().any(|f| f == "*") {
                query.output_fields = None;
            }
        }

        // parse failures are surfaced as `Invalid filter: <parser error>`.
        let filter_expr = query
            .filter
            .as_deref()
            .map(|filter| {
                parse_filter(filter)
                    .map_err(|e| Status::invalid_argument(format!("Invalid filter: {}", e.message)))
            })
            .transpose()?;
        if let Some(expr) = filter_expr.as_ref() {
            validate_filter_expr(expr, &version.schema)?;
        }
        let filter_expr = filter_expr.map(rewrite_expressions);
        if let Some(expr) = filter_expr.as_ref() {
            enforce_max_filter_terms(expr)?;
        }
	        let filter_expr = filter_expr
	            .map(|expr| crate::sqlengine::normalize_filter_expr_literals(expr, &version.schema))
	            .transpose()?;
	        let delete_bitmap = self.delete_store.read().bitmap();

	        if let Some(p) = profile.as_deref_mut() {
	            p.prepare = prepare_start.elapsed();
	            // Vector queries always consider the writing segment plus any persisted segments.
	            p.segments_searched = self.persisted_segments.read().len().saturating_add(1);
	        }

	        let topk = query.topk;
	        let field = query.field_name.trim();

	        // Resolve "query by id" into an explicit query-vector payload.
	        if let Some(pk) = query.id.clone() {
	            let resolve_start = std::time::Instant::now();
	            let has_payload = !query.query_vector.is_empty()
	                || !query.query_vector_u32.is_empty()
	                || !query.query_vector_u64.is_empty()
	                || !query.sparse_indices.is_empty()
	                || !query.sparse_values.is_empty();
	            if has_payload {
	                return Err(Status::invalid_argument("Cannot provide both id and vector"));
	            }
	            if field.is_empty() {
	                return Err(Status::invalid_argument(
	                    "query validate failed: vector_field[] not defined in the collection schema",
	                ));
	            }

	            let doc = self
	                .fetch(vec![pk.clone()])?
	                .remove(&pk)
	                .ok_or_else(|| Status::invalid_argument("query validate failed: id not found"))?;

	            let field_schema = version.schema.get_field(field).ok_or_else(|| {
	                Status::invalid_argument(format!(
	                    "query validate failed: vector_field[{}] not defined in the collection schema",
	                    field
	                ))
	            })?;
	            if !field_schema.data_type.is_vector() {
	                return Err(Status::invalid_argument(
	                    "query validate failed: field is not vector",
	                ));
	            }

	            match field_schema.data_type {
	                DataType::VectorBinary32 => {
	                    let v = doc.get_vec_u32(field).ok_or_else(|| {
	                        Status::invalid_argument("query validate failed: id doc missing vector value")
	                    })?;
	                    query.query_vector_u32 = v.to_vec();
	                }
	                DataType::VectorBinary64 => {
	                    let v = doc.get_vec_u64(field).ok_or_else(|| {
	                        Status::invalid_argument("query validate failed: id doc missing vector value")
	                    })?;
	                    query.query_vector_u64 = v.to_vec();
	                }
	                DataType::SparseFp16 | DataType::SparseFp32 => {
	                    let (idx, val) = doc.get_sparse_f32(field).ok_or_else(|| {
	                        Status::invalid_argument("query validate failed: id doc missing vector value")
	                    })?;
	                    query.sparse_indices = idx.to_vec();
	                    query.sparse_values = val.to_vec();
	                }
	                _ => {
	                    let v = doc.get_vec_f32(field).ok_or_else(|| {
	                        Status::invalid_argument("query validate failed: id doc missing vector value")
	                    })?;
	                    query.query_vector = v.to_vec();
	                }
	            }

	            if let Some(p) = profile.as_deref_mut() {
	                p.resolve_id = resolve_start.elapsed();
	            }
	        }

	        let has_query_vector_payload = !query.query_vector.is_empty()
	            || !query.query_vector_u32.is_empty()
	            || !query.query_vector_u64.is_empty()
	            || !query.sparse_indices.is_empty()
            || !query.sparse_values.is_empty();

	        // treat the query as filter-only unless it includes an
	        // actual query-vector payload.
	        // behavior, which allows field_name to be set while query_vector is empty.
	        if !has_query_vector_payload {
	            if let Some(p) = profile.as_deref_mut() {
	                let t = std::time::Instant::now();
	                let out = self.query_filter_only(
	                    &version.schema,
	                    query,
	                    filter_expr.as_ref(),
	                    delete_bitmap.as_ref(),
	                )?;
	                p.filter_only = t.elapsed();
	                p.result_count = out.len();
	                return Ok(out);
	            }
	            return self.query_filter_only(
	                &version.schema,
	                query,
	                filter_expr.as_ref(),
	                delete_bitmap.as_ref(),
	            );
	        }
        if field.is_empty() {
            return Err(Status::invalid_argument(format!(
                "query validate failed: vector_field[{}] not defined in the collection schema",
                query.field_name
            )));
        }

        let ef_or_nprobe = query.query_params.ef.or(query.query_params.n_probe);
        let bf_pks = query.query_params.bf_pks.clone();
        let use_refiner_requested = query.query_params.use_refiner && bf_pks.is_none();
        let is_linear = query.query_params.effective_is_linear();
        let radius = query.query_params.effective_radius();
        let refiner_k = query.query_params.effective_refiner_k(topk);

        // Determine field metric and whether this is a sparse query.
        let field_schema = version.schema.get_field(field).ok_or_else(|| {
            Status::invalid_argument(format!(
                "query validate failed: vector_field[{}] not defined in the collection schema",
                field
            ))
        })?;
        if !field_schema.data_type.is_vector() {
            return Err(Status::invalid_argument(
                "query validate failed: field is not vector",
            ));
        }

        let is_sparse = field_schema.data_type.is_sparse();
        let is_binary32 = field_schema.data_type == DataType::VectorBinary32;
        let is_binary64 = field_schema.data_type == DataType::VectorBinary64;
        let is_binary = is_binary32 || is_binary64;

        // Binary vectors are queried with Hamming distance.
        if is_binary {
            let configured = field_schema
                .index_params
                .as_ref()
                .and_then(|p| p.metric())
                .unwrap_or(MetricType::Hamming);
            if configured != MetricType::Hamming && configured != MetricType::Undefined {
                return Err(Status::invalid_argument(
                    "query validate failed: binary vectors only support Hamming metric",
                ));
            }
        }

        let metric = if is_binary {
            MetricType::Hamming
        } else {
            field_schema
                .index_params
                .as_ref()
                .and_then(|p| p.metric())
                // when no index params exist (e.g. after drop_index),
                // default to inner-product scoring.
                .unwrap_or(finch_types::MetricType::InnerProduct)
        };

        // Refinement is only meaningful for indexed dense f32-family vectors.
	        let use_refiner = use_refiner_requested && !is_binary && !is_sparse;

	        let mut segment_topk = if use_refiner {
            // Pull a larger candidate set per segment before global refine.
            refiner_k as usize
        } else {
            topk
        };
        if radius.is_some() {
            // Radius is a post-filter; expand the candidate set to avoid
            // trivially returning < topk results when some of the top-k are
            // outside the radius.
            segment_topk = segment_topk.max(((topk as u32).saturating_mul(10)).min(10_000) as usize);
        }

	        let mut all_results: Vec<(u64, f32)> = Vec::new();
	        let search_start = std::time::Instant::now();
        let maybe_query_pool = Self::build_thread_pool(query.query_params.concurrency)?;
        let query_pool = maybe_query_pool
            .as_ref()
            .unwrap_or_else(|| crate::config::query_pool());

        if is_sparse {
            if query.sparse_indices.len() != query.sparse_values.len() {
                return Err(Status::invalid_argument(
                    "query validate failed: sparse indices/values length mismatch",
                ));
            }
            if query.sparse_indices.len() > MAX_SPARSE_DIM {
                return Err(Status::invalid_argument(
                    "query validate failed: sparse indices size is too large",
                ));
            }
        } else {
            let dim = field_schema.dimension.unwrap_or(0);
            if dim == 0 {
                return Err(Status::invalid_argument(
                    "query validate failed: dimension is invalid",
                ));
            }
            if is_binary32 {
                if query.query_vector_u32.len() != dim {
                    return Err(Status::invalid_argument(
                        "query validate failed: dimension is invalid",
                    ));
                }
            } else if is_binary64 {
                if query.query_vector_u64.len() != dim {
                    return Err(Status::invalid_argument(
                        "query validate failed: dimension is invalid",
                    ));
                }
            } else if query.query_vector.len() != dim {
                return Err(Status::invalid_argument(
                    "query validate failed: dimension is invalid",
                ));
            }
        }

        // fp16 vector fields treat the query vector as fp16.
        if field_schema.data_type == DataType::VectorFp16 {
            for x in &mut query.query_vector {
                *x = f16::from_f32(*x).to_f32();
            }
        } else if field_schema.data_type == DataType::SparseFp16 {
            for x in &mut query.sparse_values {
                *x = f16::from_f32(*x).to_f32();
            }
        } else if matches!(
            field_schema.data_type,
            DataType::VectorInt8 | DataType::VectorInt16 | DataType::VectorInt4
        ) {
            // integer vector fields behave as integer payloads. Finch's public query
            // surface uses `Vec<f32>` for dense vectors, so normalize to the declared dtype.
            let cast_i8 = |x: f32| -> i8 {
                if x.is_nan() {
                    0
                } else if x >= i8::MAX as f32 {
                    i8::MAX
                } else if x <= i8::MIN as f32 {
                    i8::MIN
                } else {
                    x.trunc() as i8
                }
            };
            let cast_i16 = |x: f32| -> i16 {
                if x.is_nan() {
                    0
                } else if x >= i16::MAX as f32 {
                    i16::MAX
                } else if x <= i16::MIN as f32 {
                    i16::MIN
                } else {
                    x.trunc() as i16
                }
            };

            match field_schema.data_type {
                DataType::VectorInt8 => {
                    for x in &mut query.query_vector {
                        *x = cast_i8(*x) as f32;
                    }
                }
                DataType::VectorInt16 => {
                    for x in &mut query.query_vector {
                        *x = cast_i16(*x) as f32;
                    }
                }
                DataType::VectorInt4 => {
                    for x in &mut query.query_vector {
                        let v = cast_i8(*x);
                        let v = v.clamp(-8, 7);
                        *x = v as f32;
                    }
                }
                _ => {}
            }
        }

        if is_sparse {
            let (idx, vals) = Self::normalize_sparse_f32_pairs(
                std::mem::take(&mut query.sparse_indices),
                std::mem::take(&mut query.sparse_values),
            );
            query.sparse_indices = idx;
            query.sparse_values = vals;
        }

        if let Some(pks) = bf_pks.as_ref() {
            if is_sparse {
                return Err(Status::invalid_argument("bf_pks is only supported for dense vector queries"));
            }
            if pks.len() > 1_000_000 {
                return Err(Status::invalid_argument("bf_pks is too large"));
            }

            // Resolve PKs -> doc_ids (skip unknown + deleted), then brute-force
            // only over that restricted candidate set.
            let mut ids: Vec<u64> = Vec::with_capacity(pks.len());
            for pk in pks {
                if let Ok(Some(id)) = self.id_map.get(pk) {
                    if !delete_bitmap.contains(id) {
                        ids.push(id);
                    }
                }
            }
            ids.sort_unstable();
            ids.dedup();

            if !ids.is_empty() {
                let docs = self.fetch_by_ids(&ids)?;
                let mut persisted_ranges: Vec<(u64, u64, Arc<PersistedSegment>)> = {
                    let segs = self.persisted_segments.read();
                    segs.iter()
                        .map(|s| (s.min_doc_id, s.max_doc_id, s.clone()))
                        .collect()
                };
                persisted_ranges.sort_by_key(|(min, _, _)| *min);
                let (writing_min, writing_max) = {
                    let w = self.writing_segment.read();
                    (
                        w.min_doc_id.load(Ordering::Relaxed),
                        w.max_doc_id.load(Ordering::Relaxed),
                    )
                };
                let row_id_for_doc_id = |id: u64| -> Option<u64> {
                    let mut lo = 0usize;
                    let mut hi = persisted_ranges.len();
                    while lo < hi {
                        let mid = (lo + hi) / 2;
                        let (_min, max, _seg) = &persisted_ranges[mid];
                        if *max < id {
                            lo = mid + 1;
                        } else {
                            hi = mid;
                        }
                    }
                    if lo < persisted_ranges.len() {
                        let (min, max, seg) = &persisted_ranges[lo];
                        if id >= *min && id <= *max {
                            return seg.forward_store.read().row_index_of_doc_id(id);
                        }
                    }
                    if writing_min != u64::MAX && id >= writing_min && id <= writing_max {
                        return Some(id.saturating_sub(writing_min));
                    }
                    None
                };
                for id in ids {
                    let Some(doc) = docs.get(&id) else { continue; };
                    if let Some(expr) = &filter_expr {
                        let row_id = row_id_for_doc_id(id);
                        if !DocFilterEvaluator::passes(expr, doc, Some(delete_bitmap.as_ref()), row_id) {
                            continue;
                        }
                    }
                    if is_binary32 {
                        if let Some(vec) = doc.get_vec_u32(field) {
                            let dist = compute_hamming_u32(vec, &query.query_vector_u32);
                            all_results.push((id, dist));
                        }
                    } else if is_binary64 {
                        if let Some(vec) = doc.get_vec_u64(field) {
                            let dist = compute_hamming_u64(vec, &query.query_vector_u64);
                            all_results.push((id, dist));
                        }
                    } else if let Some(vec) = doc.get_vec_f32(field) {
                        let dist = compute_distance(vec, &query.query_vector, metric);
                        all_results.push((id, dist));
                    }
                }
            }
        } else
        if is_sparse {
            // ── Sparse query path ────────────────────────────────────────────
            let q_sparse = SparseVector::new(
                query.sparse_indices.clone(),
                query.sparse_values.clone(),
            );

            // Persisted segments
            {
                let segs = self.persisted_segments.read();
                let q_sparse_ref = &q_sparse;
                let segment_results: Vec<ZResult<Vec<(u64, f32)>>> = query_pool.install(|| {
                    segs.par_iter()
                        .map(|seg| {
                            seg.search_sparse_vectors(
                                field,
                                q_sparse_ref,
                                segment_topk,
                                ef_or_nprobe,
                                is_linear,
                                delete_bitmap.clone(),
                                filter_expr.as_ref(),
                            )
                        })
                        .collect()
                });
                for res in segment_results {
                    all_results.extend(res?);
                }
            }

            // Writing segment (in-memory flat stores)
            {
                let writing = self.writing_segment.read();
                all_results.extend(writing.search_sparse_vectors(
                    field,
                    &q_sparse,
                    segment_topk,
                    delete_bitmap.as_ref(),
                    filter_expr.as_ref(),
                )?);
            }
        } else {
            // ── Dense query path ─────────────────────────────────────────────
            if is_binary32 {
                let q_vec = &query.query_vector_u32;

                // Persisted segments
                {
                    let segs = self.persisted_segments.read();
                    let segment_results: Vec<ZResult<Vec<(u64, f32)>>> = query_pool.install(|| {
                        segs.par_iter()
                            .map(|seg| {
                                seg.search_binary_vectors_u32(
                                    field,
                                    q_vec,
                                    segment_topk,
                                    is_linear,
                                    delete_bitmap.clone(),
                                    filter_expr.as_ref(),
                                )
                            })
                            .collect()
                    });
                    for res in segment_results {
                        all_results.extend(res?);
                    }
                }

                // Writing segment (in-memory flat stores)
                {
                    let writing = self.writing_segment.read();
                    all_results.extend(writing.search_binary_u32(
                        field,
                        q_vec,
                        segment_topk,
                        delete_bitmap.as_ref(),
                        filter_expr.as_ref(),
                    )?);
                }
            } else if is_binary64 {
                let q_vec = &query.query_vector_u64;

                // Persisted segments
                {
                    let segs = self.persisted_segments.read();
                    let segment_results: Vec<ZResult<Vec<(u64, f32)>>> = query_pool.install(|| {
                        segs.par_iter()
                            .map(|seg| {
                                seg.search_binary_vectors_u64(
                                    field,
                                    q_vec,
                                    segment_topk,
                                    is_linear,
                                    delete_bitmap.clone(),
                                    filter_expr.as_ref(),
                                )
                            })
                            .collect()
                    });
                    for res in segment_results {
                        all_results.extend(res?);
                    }
                }

                // Writing segment (in-memory flat stores)
                {
                    let writing = self.writing_segment.read();
                    all_results.extend(writing.search_binary_u64(
                        field,
                        q_vec,
                        segment_topk,
                        delete_bitmap.as_ref(),
                        filter_expr.as_ref(),
                    )?);
                }
            } else {
                let q_vec = &query.query_vector;

                // Persisted segments
                {
                    let segs = self.persisted_segments.read();
                    let segment_results: Vec<ZResult<Vec<(u64, f32)>>> = if segs.len() <= 1 {
                        segs.iter()
                            .map(|seg| {
                                seg.search_vectors(
                                    field,
                                    q_vec,
                                    segment_topk,
                                    ef_or_nprobe,
                                    is_linear,
                                    delete_bitmap.clone(),
                                    filter_expr.as_ref(),
                                    metric,
                                )
                            })
                            .collect()
                    } else {
                        query_pool.install(|| {
                            segs.par_iter()
                                .map(|seg| {
                                    seg.search_vectors(
                                        field,
                                        q_vec,
                                        segment_topk,
                                        ef_or_nprobe,
                                        is_linear,
                                        delete_bitmap.clone(),
                                        filter_expr.as_ref(),
                                        metric,
                                    )
                                })
                                .collect()
                        })
                    };
                    for res in segment_results {
                        all_results.extend(res?);
                    }
                }

                // Writing segment (in-memory flat stores)
                {
                    let writing = self.writing_segment.read();
                    all_results.extend(writing.search_dense_vectors(
                        field,
                        q_vec,
                        segment_topk,
                        delete_bitmap.as_ref(),
                        filter_expr.as_ref(),
                    )?);
                }
            }
        }

	        // Global topk merge
	        all_results.sort_by(|a, b| a.1.partial_cmp(&b.1).unwrap_or(std::cmp::Ordering::Equal));
	        if use_refiner && !all_results.is_empty() {
	            let refine_start = std::time::Instant::now();
	            // Refiner: rerank a candidate prefix by exact distances from stored vectors.
            //
            // We avoid fetching full docs from Arrow; persisted segments compute exact
            // distances directly from the vector column bytes.
            all_results.truncate(refiner_k as usize);
            let candidate_ids: Vec<u64> = all_results.iter().map(|(id, _)| *id).collect();

            let mut refined: std::collections::HashMap<u64, f32> =
                std::collections::HashMap::with_capacity(candidate_ids.len());

            // Persisted segments
            {
                let segs = self.persisted_segments.read();
                for seg in segs.iter() {
                    let ids: Vec<u64> = candidate_ids
                        .iter()
                        .cloned()
                        .filter(|&id| id >= seg.min_doc_id && id <= seg.max_doc_id)
                        .collect();
                    if ids.is_empty() {
                        continue;
                    }
                    let dists = seg.compute_dense_distances_by_doc_ids(field, &query.query_vector, metric, &ids)?;
                    for (id, d) in ids.into_iter().zip(dists.into_iter()) {
                        if let Some(d) = d {
                            refined.insert(id, d);
                        }
                    }
                }
            }

            // Writing segment (in-memory docs)
            {
                let writing = self.writing_segment.read();
                for &id in &candidate_ids {
                    if refined.contains_key(&id) {
                        continue;
                    }
                    if let Some(doc) = writing.get_doc(id) {
                        if let Some(v) = doc.get_vec_f32(field) {
                            refined.insert(id, compute_distance(v, &query.query_vector, metric));
                        }
                    }
                }
            }

	            for (id, dist) in &mut all_results {
	                if let Some(d) = refined.get(id) {
	                    *dist = *d;
	                }
	            }
	            all_results.sort_by(|a, b| a.1.partial_cmp(&b.1).unwrap_or(std::cmp::Ordering::Equal));

	            if let Some(p) = profile.as_deref_mut() {
	                p.refine = refine_start.elapsed();
	            }
	        }

	        if let Some(r) = radius {
	            all_results.retain(|(_, d)| *d <= r);
	        }
	        let candidate_count = all_results.len();
	        all_results.truncate(topk);

	        if let Some(p) = profile.as_deref_mut() {
	            p.search = search_start.elapsed();
	            p.candidate_count = candidate_count;
	        }

        // Internal searchers use a "distance-like" score where smaller is better.
        // inner-product scores are returned as positive similarity
        // (larger is better), so convert at the final output boundary.
        fn public_score(dist: f32, metric: MetricType) -> f32 {
            match metric {
                MetricType::InnerProduct => -dist,
                _ => dist,
            }
        }

	        let wants_pk_only = query.output_fields.as_ref().is_some_and(|v| v.is_empty())
	            && !query.include_vector
	            && !query.include_doc_id;

	        let materialize_start = std::time::Instant::now();
	        let mut output: Vec<Doc> = Vec::with_capacity(all_results.len());
        if wants_pk_only {
            let doc_ids: Vec<u64> = all_results.iter().map(|(id, _)| *id).collect();
            let pks = self.fetch_pks_by_ids(&doc_ids)?;
            for (doc_id, score) in &all_results {
                if let Some(pk) = pks.get(doc_id) {
                    let mut doc = Doc::new(pk.clone());
                    doc.score = public_score(*score, metric);
                    output.push(doc);
                }
            }
        } else {
            // Fetch field values
            let doc_ids: Vec<u64> = all_results.iter().map(|(id, _)| *id).collect();
            let mut fetched_docs = self.fetch_by_ids(&doc_ids)?;

            for (doc_id, score) in &all_results {
                if let Some(mut doc) = fetched_docs.remove(doc_id) {
                    doc.score = public_score(*score, metric);
                    output.push(doc);
                }
            }
        }

        // ── Apply query output controls ──────────────────────────────────────
        if !query.include_doc_id {
            for doc in &mut output { doc.doc_id = 0; }
        }
        if !query.include_vector {
            for doc in &mut output {
                doc.fields.retain(|_, v| !v.is_vector());
            }
        }
        if let Some(output_fields) = query.output_fields.as_ref() {
            for doc in &mut output {
                // output_fields selects scalar fields; vectors are
                // included iff `include_vector=true` and are not filtered by
                // output_fields.
                if output_fields.is_empty() {
                    doc.fields.retain(|_, v| v.is_vector());
                } else {
                    doc.fields
                        .retain(|k, v| v.is_vector() || output_fields.contains(k));
                }
            }
        }

        // ── Virtual system columns (selected via output_fields) ─────────────
        if wants_uid || wants_row_id || wants_global_doc_id {
            // Precompute segment ranges for `_finch_row_id_` derivation.
            let mut persisted_ranges: Vec<(u64, u64, Arc<PersistedSegment>)> = {
                let segs = self.persisted_segments.read();
                segs.iter()
                    .map(|s| (s.min_doc_id, s.max_doc_id, s.clone()))
                    .collect()
            };
            persisted_ranges.sort_by_key(|(min, _, _)| *min);
            let (writing_min, writing_max) = {
                let w = self.writing_segment.read();
                (
                    w.min_doc_id.load(Ordering::Relaxed),
                    w.max_doc_id.load(Ordering::Relaxed),
                )
            };
            let row_id_for_doc_id = |id: u64| -> Option<u64> {
                let mut lo = 0usize;
                let mut hi = persisted_ranges.len();
                while lo < hi {
                    let mid = (lo + hi) / 2;
                    let (_min, max, _seg) = &persisted_ranges[mid];
                    if *max < id {
                        lo = mid + 1;
                    } else {
                        hi = mid;
                    }
                }
                if lo < persisted_ranges.len() {
                    let (min, max, seg) = &persisted_ranges[lo];
                    if id >= *min && id <= *max {
                        return seg.forward_store.read().row_index_of_doc_id(id);
                    }
                }
                if writing_min != u64::MAX && id >= writing_min && id <= writing_max {
                    return Some(id.saturating_sub(writing_min));
                }
                None
            };

            for doc in &mut output {
                if wants_uid {
                    doc.fields
                        .insert(SYS_USER_ID.to_string(), Value::String(doc.pk.clone()));
                }
                if wants_global_doc_id {
                    doc.fields
                        .insert(SYS_GLOBAL_DOC_ID.to_string(), Value::U64(doc.doc_id));
                }
                if wants_row_id {
                    let row_id = row_id_for_doc_id(doc.doc_id).ok_or_else(|| {
                        Status::internal(format!(
                            "failed to resolve segment for doc_id={}",
                            doc.doc_id
                        ))
                    })?;
                    doc.fields
                        .insert(SYS_LOCAL_ROW_ID.to_string(), Value::U64(row_id));
                }
                if !expose_doc_id_member {
                    doc.doc_id = 0;
                }
            }
        }

	        if wants_score {
	            for doc in &mut output {
	                doc.fields
	                    .insert(SYS_SCORE.to_string(), Value::F32(doc.score));
	            }
	        }

	        if let Some(p) = profile.as_deref_mut() {
	            p.materialize = materialize_start.elapsed();
	        }

	        Ok(output.into_iter().map(Arc::new).collect())
	    }

    /// Execute multiple vector queries and fuse results using Reciprocal Rank Fusion (RRF).
    ///
    /// This is a native alternative to the Python-side QueryExecutor+Reranker flow and is
    /// primarily intended for Rust/Node callers.
    pub fn query_multi_rrf(
        &self,
        queries: Vec<VectorQuery>,
        topk: usize,
        rank_constant: u32,
    ) -> ZResult<Vec<Arc<Doc>>> {
        if queries.is_empty() {
            return Err(Status::invalid_argument("No query to execute"));
        }

        let base_filter = queries[0].filter.clone();
        let mut base_output_fields = queries[0].output_fields.clone();
        let base_include_vector = queries[0].include_vector;
        let base_include_doc_id = queries[0].include_doc_id;

        // Normalize `*` to None (select all scalars).
        if let Some(fields) = base_output_fields.as_ref() {
            if fields.iter().any(|f| f.as_str() == "*") {
                base_output_fields = None;
            }
        }

        // Enforce "shared context" fields match across subqueries.
        for q in &queries {
            if q.filter != base_filter {
                return Err(Status::invalid_argument(
                    "multi query requires identical filter across VectorQuery items",
                ));
            }
            // These controls define output shape; we keep them consistent.
            if q.include_vector != base_include_vector || q.include_doc_id != base_include_doc_id {
                return Err(Status::invalid_argument(
                    "multi query requires identical include_vector/include_doc_id across VectorQuery items",
                ));
            }
            let mut of = q.output_fields.clone();
            if let Some(fields) = of.as_ref() {
                if fields.iter().any(|f| f.as_str() == "*") {
                    of = None;
                }
            }
            if of != base_output_fields {
                return Err(Status::invalid_argument(
                    "multi query requires identical output_fields across VectorQuery items",
                ));
            }
        }

        // Stage 1: run each vector query in "pk-only" mode to avoid fetching full docs.
        let mut lists: Vec<Vec<String>> = Vec::with_capacity(queries.len());
        for mut q in queries {
            q.topk = q.topk.max(topk);
            q.include_vector = false;
            q.include_doc_id = false;
            q.output_fields = Some(Vec::new());
            let docs = self.query(q)?;
            lists.push(docs.into_iter().map(|d| d.pk.clone()).collect());
        }

        // Stage 2: fuse ranked pk lists.
        let fused = RrfReducer { rank_constant }.fuse(&lists);
        let fused = fused.into_iter().take(topk).collect::<Vec<_>>();

        self.materialize_fused_docs(
            fused,
            base_include_vector,
            base_include_doc_id,
            base_output_fields,
        )
    }

    /// Execute multiple vector queries and fuse results using a normalized weighted sum.
    pub fn query_multi_weighted(
        &self,
        queries: Vec<VectorQuery>,
        topk: usize,
        metric: MetricType,
        weights: HashMap<String, f32>,
    ) -> ZResult<Vec<Arc<Doc>>> {
        if queries.is_empty() {
            return Err(Status::invalid_argument("No query to execute"));
        }

        let base_filter = queries[0].filter.clone();
        let mut base_output_fields = queries[0].output_fields.clone();
        let base_include_vector = queries[0].include_vector;
        let base_include_doc_id = queries[0].include_doc_id;

        if let Some(fields) = base_output_fields.as_ref() {
            if fields.iter().any(|f| f.as_str() == "*") {
                base_output_fields = None;
            }
        }

        for q in &queries {
            if q.filter != base_filter {
                return Err(Status::invalid_argument(
                    "multi query requires identical filter across VectorQuery items",
                ));
            }
            if q.include_vector != base_include_vector || q.include_doc_id != base_include_doc_id {
                return Err(Status::invalid_argument(
                    "multi query requires identical include_vector/include_doc_id across VectorQuery items",
                ));
            }
            let mut of = q.output_fields.clone();
            if let Some(fields) = of.as_ref() {
                if fields.iter().any(|f| f.as_str() == "*") {
                    of = None;
                }
            }
            if of != base_output_fields {
                return Err(Status::invalid_argument(
                    "multi query requires identical output_fields across VectorQuery items",
                ));
            }
        }

        let reducer = WeightedReducer { metric, weights };

        // Stage 1: run each vector query in pk-only mode, capturing per-query scores.
        let mut scored_lists: Vec<(String, Vec<(String, f32)>)> = Vec::with_capacity(queries.len());
        for mut q in queries {
            let name = q.field_name.clone();
            q.topk = q.topk.max(topk);
            q.include_vector = false;
            q.include_doc_id = false;
            q.output_fields = Some(Vec::new());
            let docs = self.query(q)?;
            scored_lists.push((
                name,
                docs.into_iter().map(|d| (d.pk.clone(), d.score)).collect(),
            ));
        }

        let fused = reducer.fuse(&scored_lists);
        let fused = fused.into_iter().take(topk).collect::<Vec<_>>();

        self.materialize_fused_docs(
            fused,
            base_include_vector,
            base_include_doc_id,
            base_output_fields,
        )
    }

    fn materialize_fused_docs(
        &self,
        fused: Vec<(String, f32)>,
        include_vector: bool,
        include_doc_id: bool,
        output_fields: Option<Vec<String>>,
    ) -> ZResult<Vec<Arc<Doc>>> {
        let wants_pk_only = output_fields.as_ref().is_some_and(|v| v.is_empty())
            && !include_vector
            && !include_doc_id;

        // For system columns, we follow the same rules as `query()`:
        // - They can appear in `output_fields` even though they're not in schema.
        // - Some require doc_id/row_id lookups.
        let wants_uid = output_fields
            .as_ref()
            .is_some_and(|v| v.iter().any(|f| f == SYS_USER_ID));
        let wants_row_id = output_fields
            .as_ref()
            .is_some_and(|v| v.iter().any(|f| f == SYS_LOCAL_ROW_ID));
        let wants_global_doc_id = output_fields
            .as_ref()
            .is_some_and(|v| v.iter().any(|f| f == SYS_GLOBAL_DOC_ID));
        let wants_score = output_fields
            .as_ref()
            .is_some_and(|v| v.iter().any(|f| f == SYS_SCORE));

        let expose_doc_id_member = include_doc_id || wants_global_doc_id;

        if wants_pk_only {
            let mut out: Vec<Arc<Doc>> = Vec::with_capacity(fused.len());
            for (pk, score) in fused {
                let mut d = Doc::new(pk);
                d.score = score;
                out.push(Arc::new(d));
            }
            return Ok(out);
        }

        let pks: Vec<String> = fused.iter().map(|(pk, _)| pk.clone()).collect();
        let fetched = self.fetch(pks)?;

        // Precompute row-id mapping as needed.
        let (persisted_ranges, writing_min, writing_max) = if wants_row_id {
            let mut persisted_ranges: Vec<(u64, u64, Arc<crate::segment::persisted::PersistedSegment>)> = {
                let segs = self.persisted_segments.read();
                segs.iter()
                    .map(|s| (s.min_doc_id, s.max_doc_id, s.clone()))
                    .collect()
            };
            persisted_ranges.sort_by_key(|(min, _, _)| *min);
            let (writing_min, writing_max) = {
                let w = self.writing_segment.read();
                (
                    w.min_doc_id.load(Ordering::Relaxed),
                    w.max_doc_id.load(Ordering::Relaxed),
                )
            };
            (Some(persisted_ranges), writing_min, writing_max)
        } else {
            (None, u64::MAX, 0)
        };

        let row_id_for_doc_id = |id: u64| -> Option<u64> {
            let Some(ranges) = persisted_ranges.as_ref() else { return None; };
            // Binary search by max.
            let mut lo = 0usize;
            let mut hi = ranges.len();
            while lo < hi {
                let mid = (lo + hi) / 2;
                let (_min, max, _seg) = &ranges[mid];
                if *max < id {
                    lo = mid + 1;
                } else {
                    hi = mid;
                }
            }
            if lo < ranges.len() {
                let (min, max, seg) = &ranges[lo];
                if id >= *min && id <= *max {
                    return seg.forward_store.read().row_index_of_doc_id(id);
                }
            }
            if writing_min != u64::MAX && id >= writing_min && id <= writing_max {
                return Some(id.saturating_sub(writing_min));
            }
            None
        };

        let mut out: Vec<Arc<Doc>> = Vec::with_capacity(fused.len());
        for (pk, score) in fused {
            let Some(doc_arc) = fetched.get(&pk) else { continue; };
            let mut d = (**doc_arc).clone();
            d.score = score;

            // Vector projection.
            if !include_vector {
                d.fields.retain(|_, v| !v.is_vector());
            }

            // Scalar projection.
            if let Some(fields) = output_fields.as_ref() {
                if fields.is_empty() {
                    // Keep vectors iff include_vector; scalars removed.
                    d.fields.retain(|_, v| v.is_vector());
                } else {
                    // Keep only requested scalar fields; vectors kept iff include_vector.
                    let allow: std::collections::HashSet<&str> =
                        fields.iter().map(|s| s.as_str()).collect();
                    d.fields.retain(|k, v| v.is_vector() || allow.contains(k.as_str()));
                }
            }

            // System columns.
            if wants_uid {
                d.fields
                    .insert(SYS_USER_ID.to_string(), Value::String(d.pk.clone()));
            }
            if wants_global_doc_id {
                d.fields.insert(SYS_GLOBAL_DOC_ID.to_string(), Value::U64(d.doc_id));
            }
            if wants_score {
                d.fields.insert(SYS_SCORE.to_string(), Value::F32(d.score));
            }
            if wants_row_id {
                let row_id = row_id_for_doc_id(d.doc_id).ok_or_else(|| {
                    Status::internal(format!("failed to resolve segment for doc_id={}", d.doc_id))
                })?;
                d.fields.insert(SYS_LOCAL_ROW_ID.to_string(), Value::U64(row_id));
            }

            if !expose_doc_id_member {
                d.doc_id = 0;
            }

            out.push(Arc::new(d));
        }
        Ok(out)
    }

    fn query_filter_only(
        &self,
        schema: &CollectionSchema,
        query: VectorQuery,
        filter_expr: Option<&FilterExpr>,
        delete_bitmap: &roaring::RoaringTreemap,
    ) -> ZResult<Vec<Arc<Doc>>> {
        // validate output_fields against schema for filter-only
        // queries too (SQL analyzer behavior).
        let mut query = query;

        let wants_uid = query
            .output_fields
            .as_ref()
            .is_some_and(|v| v.iter().any(|f| f == SYS_USER_ID));
        let wants_row_id = query
            .output_fields
            .as_ref()
            .is_some_and(|v| v.iter().any(|f| f == SYS_LOCAL_ROW_ID));
        let wants_global_doc_id = query
            .output_fields
            .as_ref()
            .is_some_and(|v| v.iter().any(|f| f == SYS_GLOBAL_DOC_ID));
        let wants_score = query
            .output_fields
            .as_ref()
            .is_some_and(|v| v.iter().any(|f| f == SYS_SCORE));
        let original_include_doc_id = query.include_doc_id;
        let expose_doc_id_member = original_include_doc_id || wants_global_doc_id;
        if wants_row_id || wants_global_doc_id {
            query.include_doc_id = true;
        }

        if let Some(fields) = query.output_fields.as_ref() {
            for f in fields.iter().filter(|f| f.as_str() != "*") {
                if is_system_column(f.as_str()) || f.as_str() == SYS_SCORE {
                    continue;
                }
                if !schema.has_field(f) {
                    return Err(Status::invalid_argument(format!("{f} not defined in schema")));
                }
            }
            if fields.iter().any(|f| f == "*") {
                query.output_fields = None;
            }
        }

        if !query.query_vector.is_empty()
            || !query.query_vector_u32.is_empty()
            || !query.query_vector_u64.is_empty()
            || !query.sparse_indices.is_empty()
            || !query.sparse_values.is_empty()
        {
            return Err(Status::invalid_argument(
                "query validate failed: filter-only query must not include query vectors",
            ));
        }

        if query.topk == 0 {
            return Ok(Vec::new());
        }

        let mut matched_ids: Vec<u64> = Vec::new();

        // Scan persisted segments first (older doc_ids), then the writing segment.
        {
            let segs = self.persisted_segments.read();
            for seg in segs.iter() {
                if matched_ids.len() >= query.topk {
                    break;
                }
                let remain = query.topk - matched_ids.len();
                let mut ids = seg.scan_filter_ids_limit(filter_expr, delete_bitmap, remain)?;
                matched_ids.append(&mut ids);
            }
        }

        if matched_ids.len() < query.topk {
            let writing = self.writing_segment.read();
            let limit = query.topk - matched_ids.len();
            let mut ids = writing.scan_filter_ids_limit(filter_expr, delete_bitmap, limit);
            matched_ids.append(&mut ids);
        }

        matched_ids.sort_unstable();
        matched_ids.dedup();
        matched_ids.truncate(query.topk);

        let wants_pk_only = query.output_fields.as_ref().is_some_and(|v| v.is_empty())
            && !query.include_vector
            && !query.include_doc_id;

        let mut output: Vec<Doc> = Vec::with_capacity(matched_ids.len());
        if wants_pk_only {
            let pks = self.fetch_pks_by_ids(&matched_ids)?;
            for doc_id in &matched_ids {
                if let Some(pk) = pks.get(doc_id) {
                    let mut doc = Doc::new(pk.clone());
                    doc.doc_id = *doc_id;
                    doc.score = 0.0;
                    output.push(doc);
                }
            }
        } else {
            let mut fetched_docs = self.fetch_by_ids(&matched_ids)?;
            for doc_id in &matched_ids {
                if let Some(mut doc) = fetched_docs.remove(doc_id) {
                    doc.score = 0.0;
                    output.push(doc);
                }
            }
        }

        // ── Apply output controls ──────────────────────────────────────────
        if !query.include_doc_id {
            for doc in &mut output {
                doc.doc_id = 0;
            }
        }
        if !query.include_vector {
            for doc in &mut output {
                doc.fields.retain(|_, v| !v.is_vector());
            }
        }
        if let Some(output_fields) = query.output_fields.as_ref() {
            for doc in &mut output {
                if output_fields.is_empty() {
                    doc.fields.retain(|_, v| v.is_vector());
                } else {
                    doc.fields
                        .retain(|k, v| v.is_vector() || output_fields.contains(k));
                }
            }
        }

        if wants_uid || wants_row_id || wants_global_doc_id {
            // Precompute segment ranges for `_finch_row_id_` derivation.
            let mut persisted_ranges: Vec<(u64, u64, Arc<PersistedSegment>)> = {
                let segs = self.persisted_segments.read();
                segs.iter()
                    .map(|s| (s.min_doc_id, s.max_doc_id, s.clone()))
                    .collect()
            };
            persisted_ranges.sort_by_key(|(min, _, _)| *min);
            let (writing_min, writing_max) = {
                let w = self.writing_segment.read();
                (
                    w.min_doc_id.load(Ordering::Relaxed),
                    w.max_doc_id.load(Ordering::Relaxed),
                )
            };
            let row_id_for_doc_id = |id: u64| -> Option<u64> {
                let mut lo = 0usize;
                let mut hi = persisted_ranges.len();
                while lo < hi {
                    let mid = (lo + hi) / 2;
                    let (_min, max, _seg) = &persisted_ranges[mid];
                    if *max < id {
                        lo = mid + 1;
                    } else {
                        hi = mid;
                    }
                }
                if lo < persisted_ranges.len() {
                    let (min, max, seg) = &persisted_ranges[lo];
                    if id >= *min && id <= *max {
                        return seg.forward_store.read().row_index_of_doc_id(id);
                    }
                }
                if writing_min != u64::MAX && id >= writing_min && id <= writing_max {
                    return Some(id.saturating_sub(writing_min));
                }
                None
            };

            for doc in &mut output {
                if wants_uid {
                    doc.fields
                        .insert(SYS_USER_ID.to_string(), Value::String(doc.pk.clone()));
                }
                if wants_global_doc_id {
                    doc.fields
                        .insert(SYS_GLOBAL_DOC_ID.to_string(), Value::U64(doc.doc_id));
                }
                if wants_row_id {
                    let row_id = row_id_for_doc_id(doc.doc_id).ok_or_else(|| {
                        Status::internal(format!(
                            "failed to resolve segment for doc_id={}",
                            doc.doc_id
                        ))
                    })?;
                    doc.fields
                        .insert(SYS_LOCAL_ROW_ID.to_string(), Value::U64(row_id));
                }
                if !expose_doc_id_member {
                    doc.doc_id = 0;
                }
            }
        }

        if wants_score {
            for doc in &mut output {
                doc.fields
                    .insert(SYS_SCORE.to_string(), Value::F32(doc.score));
            }
        }

        Ok(output.into_iter().map(Arc::new).collect())
    }

    /// Group-by vector query: returns groups of nearest neighbors, one group per distinct value
    pub fn group_by_query(&self, query: GroupByVectorQuery) -> ZResult<Vec<GroupResult>> {
        let group_by_field = query.group_by_field.clone();
        //
        // - `group_topk` is the max number of groups to return (top groups).
        // - `group_count` is the max number of docs per group.
        let docs_per_group = query.group_count;
        let group_limit = query.group_topk;

        if docs_per_group == 0 || group_limit == 0 {
            return Ok(Vec::new());
        }

        #[derive(Copy, Clone, Debug, PartialEq, Eq)]
        enum GroupByKind {
            SchemaScalar,
            SystemUid,
            SystemRowId,
            SystemGlobalDocId,
        }

        let group_by_kind = match group_by_field.as_str() {
            SYS_USER_ID => GroupByKind::SystemUid,
            SYS_LOCAL_ROW_ID => GroupByKind::SystemRowId,
            SYS_GLOBAL_DOC_ID => GroupByKind::SystemGlobalDocId,
            _ => GroupByKind::SchemaScalar,
        };

        // group-by requires a vector query and the group-by field
        // must be a non-array scalar field present in the schema.
        let has_query_vector_payload = !query.base.query_vector.is_empty()
            || !query.base.query_vector_u32.is_empty()
            || !query.base.query_vector_u64.is_empty()
            || !query.base.sparse_indices.is_empty()
            || !query.base.sparse_values.is_empty();
        if query.base.field_name.trim().is_empty() || !has_query_vector_payload {
            return Err(Status::invalid_argument("group by should has vector query"));
        }
        let version = self.cur_version();

        if matches!(group_by_kind, GroupByKind::SchemaScalar) {
            let Some(group_field_schema) = version.schema.get_field(&group_by_field) else {
                return Err(Status::invalid_argument(format!(
                    "{group_by_field} not defined in schema"
                )));
            };
            if group_field_schema.data_type.is_vector() {
                // vector fields are treated as "not defined" in get_forward_field.
                return Err(Status::invalid_argument(format!(
                    "{group_by_field} not defined in schema"
                )));
            }
            if group_field_schema.data_type.is_array() {
                return Err(Status::invalid_argument(
                    "group by fields should not be array data type",
                ));
            }
        }

        // Expand topk to get enough candidates for grouping
        let expanded_topk = group_limit
            .saturating_mul(docs_per_group)
            .saturating_mul(2)
            .max(query.base.topk);
        let mut base_query = query.base;
        base_query.topk = expanded_topk;

        // Ensure the group-by field is available for grouping even when the
        // user did not select it (fetched as an internal dependency).
        let original_output_fields = base_query.output_fields.clone();
        let selects_all_scalars = original_output_fields
            .as_ref()
            .map(|v| v.iter().any(|f| f == "*"))
            .unwrap_or(true);
        let mut added_group_by_field = false;
        if matches!(group_by_kind, GroupByKind::SchemaScalar) && !selects_all_scalars {
            if let Some(fields) = base_query.output_fields.as_mut() {
                if !fields.iter().any(|f| f == &group_by_field) {
                    fields.push(group_by_field.clone());
                    added_group_by_field = true;
                }
            }
        }

        // Grouping by row-id/doc-id requires internal doc_id access. Keep it
        // available for grouping and then restore the original output behavior
        // before returning.
        let original_include_doc_id = base_query.include_doc_id;
        let user_wants_global_doc_id = original_output_fields
            .as_ref()
            .is_some_and(|v| v.iter().any(|f| f == SYS_GLOBAL_DOC_ID));
        let expose_doc_id_member = original_include_doc_id || user_wants_global_doc_id;
        if matches!(
            group_by_kind,
            GroupByKind::SystemRowId | GroupByKind::SystemGlobalDocId
        ) {
            base_query.include_doc_id = true;
        }

        let results = self.query(base_query)?;

        // Group results by field value, preserving the ranked order of the
        // nearest-neighbor results:
        // - groups are ordered by the first (best) document that appears for
        //   that group
        // - documents within a group are ordered by score
        let mut groups: HashMap<String, (Value, Vec<Doc>)> = HashMap::new();
        let mut order: Vec<String> = Vec::new();

        // Precompute segment ranges for `_finch_row_id_` derivation when needed.
        let mut persisted_ranges: Vec<(u64, u64, Arc<PersistedSegment>)> =
            if matches!(group_by_kind, GroupByKind::SystemRowId) {
                let segs = self.persisted_segments.read();
                segs.iter()
                    .map(|s| (s.min_doc_id, s.max_doc_id, s.clone()))
                    .collect()
            } else {
                Vec::new()
            };
        persisted_ranges.sort_by_key(|(min, _, _)| *min);
        let (writing_min, writing_max) = if matches!(group_by_kind, GroupByKind::SystemRowId) {
            let w = self.writing_segment.read();
            (
                w.min_doc_id.load(Ordering::Relaxed),
                w.max_doc_id.load(Ordering::Relaxed),
            )
        } else {
            (u64::MAX, u64::MAX)
        };
        let row_id_for_doc_id = |id: u64| -> Option<u64> {
            let mut lo = 0usize;
            let mut hi = persisted_ranges.len();
            while lo < hi {
                let mid = (lo + hi) / 2;
                let (_min, max, _seg) = &persisted_ranges[mid];
                if *max < id {
                    lo = mid + 1;
                } else {
                    hi = mid;
                }
            }
            if lo < persisted_ranges.len() {
                let (min, max, seg) = &persisted_ranges[lo];
                if id >= *min && id <= *max {
                    return seg.forward_store.read().row_index_of_doc_id(id);
                }
            }
            if writing_min != u64::MAX && id >= writing_min && id <= writing_max {
                return Some(id.saturating_sub(writing_min));
            }
            None
        };

        // If we added the group-by field to satisfy grouping, remove it from
        // returned docs unless the user selected all fields.
        let user_selected_group_by_field = original_output_fields
            .as_ref()
            .is_some_and(|v| v.iter().any(|f| f == &group_by_field));
        let should_strip_group_by_field = added_group_by_field && !user_selected_group_by_field;

        let mut full_groups = 0usize;

        for doc in results.into_iter() {
            let mut d = (*doc).clone();

            let group_val: Value = match group_by_kind {
                GroupByKind::SystemUid => Value::String(d.pk.clone()),
                GroupByKind::SystemGlobalDocId => Value::U64(d.doc_id),
                GroupByKind::SystemRowId => {
                    let row_id = row_id_for_doc_id(d.doc_id).ok_or_else(|| {
                        Status::internal(format!(
                            "failed to resolve segment for doc_id={}",
                            d.doc_id
                        ))
                    })?;
                    Value::U64(row_id)
                }
                GroupByKind::SchemaScalar => d
                    .fields
                    .get(&group_by_field)
                    .cloned()
                    .unwrap_or(Value::Null),
            };

            // NULL group-by keys are ignored (no "NULL group").
            if group_val.is_null() {
                continue;
            }

            // Restore output behavior before emitting docs.
            if should_strip_group_by_field {
                d.fields.remove(&group_by_field);
            }
            if !expose_doc_id_member {
                d.doc_id = 0;
            }

            let key = format!("{:?}", &group_val);

            if !groups.contains_key(&key) {
                if order.len() >= group_limit {
                    continue;
                }
                order.push(key.clone());
                groups.insert(key.clone(), (group_val, Vec::new()));
            }

            let Some((_, docs)) = groups.get_mut(&key) else { continue; };
            if docs.len() < docs_per_group {
                docs.push(d);
                if docs.len() == docs_per_group {
                    full_groups += 1;
                }
            }

            if order.len() == group_limit && full_groups == group_limit {
                break;
            }
        }

        let mut output: Vec<GroupResult> = Vec::new();
        for key in order {
            if let Some((group_value, docs)) = groups.remove(&key) {
                output.push(GroupResult { group_value, docs });
            }
        }

        Ok(output)
    }

    pub fn fetch(&self, pks: Vec<String>) -> ZResult<HashMap<String, Arc<Doc>>> {
        let pk_refs: Vec<&str> = pks.iter().map(|s| s.as_str()).collect();
        let doc_ids = self.id_map.multi_get(&pk_refs)?;

        let id_pk_pairs: Vec<(u64, String)> = pks.iter().zip(doc_ids.iter())
            .filter_map(|(pk, maybe_id)| maybe_id.map(|id| (id, pk.clone())))
            .collect();

        let ids: Vec<u64> = id_pk_pairs.iter().map(|(id, _)| *id).collect();
        let mut fetched = self.fetch_by_ids(&ids)?;

        let mut result = HashMap::new();
        for (id, pk) in id_pk_pairs {
            if let Some(doc) = fetched.remove(&id) {
                result.insert(pk, Arc::new(doc));
            }
        }

        Ok(result)
    }

    fn fetch_by_ids(&self, doc_ids: &[u64]) -> ZResult<HashMap<u64, Doc>> {
        let mut result = HashMap::new();

        // Check writing segment first
        {
            let writing = self.writing_segment.read();
            for &id in doc_ids {
                if let Some(doc) = writing.get_doc(id) {
                    result.insert(id, doc);
                }
            }
        }

        // Check persisted segments for remaining IDs
        let missing: Vec<u64> = doc_ids.iter()
            .filter(|&&id| !result.contains_key(&id))
            .cloned()
            .collect();

        if !missing.is_empty() {
            let segs = self.persisted_segments.read();
            for seg in segs.iter() {
                let still_missing: Vec<u64> = missing.iter()
                    .filter(|&&id| !result.contains_key(&id)
                        && id >= seg.min_doc_id && id <= seg.max_doc_id)
                    .cloned()
                    .collect();

                if still_missing.is_empty() { continue; }
                let docs = seg.fetch_docs(&still_missing)?;
                for (id, maybe_doc) in still_missing.iter().zip(docs.iter()) {
                    if let Some(doc) = maybe_doc {
                        result.insert(*id, doc.clone());
                    }
                }
            }
        }

        Ok(result)
    }

    fn fetch_pks_by_ids(&self, doc_ids: &[u64]) -> ZResult<HashMap<u64, String>> {
        let mut result: HashMap<u64, String> = HashMap::new();

        // Writing segment first
        {
            let writing = self.writing_segment.read();
            for &id in doc_ids {
                if let Some(doc) = writing.get_doc(id) {
                    result.insert(id, doc.pk);
                }
            }
        }

        // Persisted segments for remaining ids
        let missing: Vec<u64> = doc_ids.iter()
            .filter(|&&id| !result.contains_key(&id))
            .cloned()
            .collect();

        if missing.is_empty() {
            return Ok(result);
        }

        let segs = self.persisted_segments.read();
        for seg in segs.iter() {
            let ids: Vec<u64> = missing.iter()
                .filter(|&&id| id >= seg.min_doc_id && id <= seg.max_doc_id)
                .cloned()
                .collect();
            if ids.is_empty() { continue; }
            let pks = seg.forward_store.read().get_pks_by_doc_ids(&ids)?;
            for (id, pk) in ids.into_iter().zip(pks.into_iter()) {
                if let Some(pk) = pk {
                    result.insert(id, pk);
                }
            }
        }

        Ok(result)
    }

    // ── DDL ───────────────────────────────────────────────────────────────────

    fn fetch_i64_pks_by_ids_ordered(&self, doc_ids: &[u64]) -> ZResult<Vec<i64>> {
        let mut result: Vec<Option<i64>> = vec![None; doc_ids.len()];

        {
            let writing = self.writing_segment.read();
            for (pos, &id) in doc_ids.iter().enumerate() {
                if let Some(doc) = writing.get_doc(id) {
                    result[pos] = Some(doc.pk.parse::<i64>().map_err(|e| {
                        Status::invalid_argument(format!("primary key is not an integer: {}", e))
                    })?);
                }
            }
        }

        let segs = self.persisted_segments.read();
        for seg in segs.iter() {
            let ids: Vec<(usize, u64)> = doc_ids
                .iter()
                .enumerate()
                .filter(|(pos, id)| {
                    result[*pos].is_none() && **id >= seg.min_doc_id && **id <= seg.max_doc_id
                })
                .map(|(pos, id)| (pos, *id))
                .collect();
            if ids.is_empty() {
                continue;
            }

            let raw_ids: Vec<u64> = ids.iter().map(|(_, id)| *id).collect();
            let pks = seg.forward_store.read().get_i64_pks_by_doc_ids(&raw_ids)?;
            for ((pos, _), pk) in ids.into_iter().zip(pks.into_iter()) {
                if let Some(pk) = pk {
                    result[pos] = Some(pk);
                }
            }
        }

        Ok(result.into_iter().flatten().collect())
    }

    /// Internal index-build helper; caller must already hold `write_lock`.
    fn create_index_locked(
        &self,
        field: &str,
        params: IndexParams,
        concurrency: Option<usize>,
    ) -> ZResult<()> {
        let is_invert = matches!(params, IndexParams::Invert(_));
        let index_enable_mmap = effective_index_enable_mmap(&self.options)?;
        self.flush_writing_segment_locked()?;

        let segs = self.persisted_segments.read().clone();
        let maybe_pool = Self::build_thread_pool(concurrency)?;
        let pool = maybe_pool
            .as_ref()
            .unwrap_or_else(|| crate::config::optimize_pool());

        match &params {
            IndexParams::Invert(inv_params) => {
                let version = self.cur_version();
                let field_schema = version.schema.get_field(field).ok_or_else(|| {
                    Status::not_found(format!("column {} not found", field))
                })?;

                let jobs: Vec<(Arc<PersistedSegment>, PathBuf)> = segs
                    .iter()
                    .map(|seg| {
                        let seg_path = self.path.join(format!("seg_{}", seg.id));
                        let idx_path = seg_path.join(format!("{}_invert", field));
                        (seg.clone(), idx_path)
                    })
                    .collect();

                let built: Vec<ZResult<()>> = pool.install(|| {
                    jobs.par_iter()
                        .map(|(seg, idx_path)| {
                            // Rebuild from scratch (create_index is only called when needed
                            // or when rebuild=true).
                            seg.invert_indexes.write().remove(field);
                            let _ = std::fs::remove_dir_all(idx_path);
                            let idx = crate::invert::InvertIndex::open(
                                idx_path,
                                field.to_string(),
                                field_schema.data_type,
                                inv_params.clone(),
                            )?;

                            let doc_ids = seg.forward_store.read().all_doc_ids();
                            let docs = seg.fetch_docs(&doc_ids)?;
                            for (doc_id, maybe_doc) in doc_ids.into_iter().zip(docs.into_iter()) {
                                let Some(doc) = maybe_doc else { continue; };
                                match doc.fields.get(field) {
                                    Some(val) if !val.is_null() => {
                                        idx.insert_nonnull_marker(doc_id)?;
                                        idx.insert(doc_id, val)?;
                                    }
                                    _ => {
                                        idx.insert_null_marker(doc_id)?;
                                    }
                                }
                            }

                            // Flush Durability::None writes before reopening read-only.
                            idx.sync()?;
                            // Ensure the writer handle is dropped before reopening
                            // (redb file lock is per-Database instance).
                            drop(idx);

                            // Swap a read-only handle into the segment.
                            let ro = crate::invert::InvertIndex::open_read_only(
                                idx_path,
                                field.to_string(),
                                field_schema.data_type,
                                inv_params.clone(),
                            )?;
                            seg.invert_indexes.write().insert(field.to_string(), Arc::new(ro));
                            Ok(())
                        })
                        .collect()
                });
                for r in built {
                    r?;
                }
            }
            _ => {
                let build_results: Vec<ZResult<Option<crate::segment::persisted::VectorIndex>>> =
                    pool.install(|| {
                        segs.par_iter()
                            .map(|seg| {
                                let index_path = self.path.join(format!("seg_{}/idx_{}", seg.id, field));
                                IndexBuilder::build_from_persisted(seg, field, &params, &index_path)?;
	                                Ok(IndexBuilder::load_index(
	                                    field,
	                                    &params,
	                                    &index_path,
	                                    index_enable_mmap,
	                                )
	                                .ok())
	                            })
	                            .collect()
	                    });
                for (seg, built) in segs.iter().zip(build_results.into_iter()) {
                    if let Some(idx) = built? {
                        seg.add_vector_index(field.to_string(), idx);
                    }
                }
            }
        }
        drop(segs);

        let version = self.cur_version();
        let mut new_schema = version.schema.clone();
        if let Some(f) = new_schema.get_field_mut(field) {
            f.index_params = Some(params);
        }
        let mut new_version = (*version).clone();
        new_version.schema = new_schema;
        if !is_invert {
            for seg in &mut new_version.persisted_segments {
                if !seg.indexed_vector_fields.contains(&field.to_string()) {
                    seg.indexed_vector_fields.push(field.to_string());
                }
            }
        }
        self.version_manager.flush(&new_version)?;

        // Ensure the active writing segment uses the updated schema.
        // For vector index-param changes, avoid re-opening redb-backed invert
        // indexes (can conflict with existing handles) and only refresh the
        // in-memory vector stores.
        if is_invert {
            self.refresh_writing_segment_schema_locked(&new_version.schema)?;
        } else {
            self.writing_segment
                .write()
                .apply_schema_update(new_version.schema.clone())?;
        }
        Ok(())
    }

    /// Build a vector index for an existing field (across all persisted segments)
    pub fn create_index(
        &self,
        field: &str,
        params: IndexParams,
        options: CreateIndexOptions,
    ) -> ZResult<()> {
        self.check_not_readonly()?;
        let _guard = self.write_lock.lock();
        let version = self.cur_version();

        let existing_field = version.schema.get_field(field)
            .ok_or_else(|| Status::not_found(format!("column {} not found in schema", field)))?;

        // Skip rebuild if already indexed and caller did not request it.
        if !options.rebuild && existing_field.index_params.is_some() {
            return Ok(());
        }

        self.create_index_locked(field, params, options.concurrency)
    }

    /// Remove the vector index for a field.
    pub fn drop_index(&self, field: &str) -> ZResult<()> {
        self.check_not_readonly()?;
        let _guard = self.write_lock.lock();
        let version = self.cur_version();

        let existing_field = version.schema.get_field(field)
            .ok_or_else(|| Status::not_found(format!("column {} not found in schema", field)))?;

        if existing_field.index_params.is_none() {
            return Ok(());
        }

        let is_invert = matches!(existing_field.index_params.as_ref(), Some(IndexParams::Invert(_)));

        // Flush writing segment so all data is in persisted segments.
        self.flush_writing_segment_locked()?;
        // IMPORTANT: refresh version after flush so we don't overwrite the
        // manifest with stale persisted-segment metadata.
        let version = self.cur_version();

        // Remove index files from each segment directory and from in-memory state.
        {
            let segs = self.persisted_segments.read();
            for seg in segs.iter() {
                if is_invert {
                    let idx_path = self.path.join(format!("seg_{}/{}_invert", seg.id, field));
                    seg.invert_indexes.write().remove(field);
                    let _ = std::fs::remove_dir_all(&idx_path);
                } else {
                    let idx_path = self.path.join(format!("seg_{}/idx_{}", seg.id, field));
                    let _ = std::fs::remove_dir_all(&idx_path);
                    seg.vector_indexes.write().remove(field);
                }
            }
        }

        // Clear index_params from schema and remove field from indexed lists.
        let mut new_schema = version.schema.clone();
        if let Some(f) = new_schema.get_field_mut(field) {
            f.index_params = None;
        }
        let mut new_version = (*version).clone();
        new_version.schema = new_schema;
        if !is_invert {
            for seg in &mut new_version.persisted_segments {
                seg.indexed_vector_fields.retain(|f| f != field);
            }
        }
        self.version_manager.flush(&new_version)?;

        // Ensure the active writing segment uses the updated schema.
        if is_invert {
            self.refresh_writing_segment_schema_locked(&new_version.schema)?;
        } else {
            self.writing_segment
                .write()
                .apply_schema_update(new_version.schema.clone())?;
        }

        // For invert, also remove the old redb directory after handles are closed.
        if is_invert {
            let writing_id = self.writing_segment.read().id;
            let writing_idx_path = self.path.join(format!("seg_{}/{}_invert", writing_id, field));
            let _ = std::fs::remove_dir_all(&writing_idx_path);
        }

        Ok(())
    }

    /// Add a new field to the schema (does not backfill existing segments)
    pub fn add_column(&self, field: FieldSchema, options: AddColumnOptions) -> ZResult<()> {
        self.add_column_with_expression(field, None, options)
    }

    /// Add a new numeric scalar field, optionally populated by an arithmetic expression.
    ///
    /// `expression` is supported for numeric scalar fields and is evaluated
    /// across all existing persisted segments.
    pub fn add_column_with_expression(
        &self,
        field: FieldSchema,
        expression: Option<&str>,
        options: AddColumnOptions,
    ) -> ZResult<()> {
        use arrow::array::{
            new_null_array, Array, Float32Builder, Float64Builder, Int32Builder, Int64Builder,
            UInt32Builder, UInt64Builder,
        };
        use arrow::ipc::reader::FileReader;
        use arrow::ipc::writer::FileWriter;
        use arrow::record_batch::RecordBatch;

        fn is_basic_numeric(dt: finch_types::DataType) -> bool {
            use finch_types::DataType as D;
            matches!(dt, D::Int32 | D::Int64 | D::Uint32 | D::Uint64 | D::Float32 | D::Float64)
        }

        fn build_numeric_column(
            dt: finch_types::DataType,
            batch: &RecordBatch,
            bound: Option<&BoundExpr>,
        ) -> ZResult<Arc<dyn Array>> {
            let n = batch.num_rows();
            match dt {
                finch_types::DataType::Int32 => {
                    let mut b = Int32Builder::new();
                    for row in 0..n {
                        match bound.and_then(|e| e.eval(batch, row)) {
                            None => b.append_null(),
                            Some(v) if !v.is_finite() => {
                                return Err(Status::invalid_argument("expression produced non-finite value"));
                            }
                            Some(v) => {
                                let t = v.trunc();
                                if t < i32::MIN as f64 || t > i32::MAX as f64 {
                                    return Err(Status::invalid_argument("expression value out of int32 range"));
                                }
                                b.append_value(t as i32);
                            }
                        }
                    }
                    Ok(Arc::new(b.finish()))
                }
                finch_types::DataType::Int64 => {
                    let mut b = Int64Builder::new();
                    for row in 0..n {
                        match bound.and_then(|e| e.eval(batch, row)) {
                            None => b.append_null(),
                            Some(v) if !v.is_finite() => {
                                return Err(Status::invalid_argument("expression produced non-finite value"));
                            }
                            Some(v) => {
                                let t = v.trunc();
                                if t < i64::MIN as f64 || t > i64::MAX as f64 {
                                    return Err(Status::invalid_argument("expression value out of int64 range"));
                                }
                                b.append_value(t as i64);
                            }
                        }
                    }
                    Ok(Arc::new(b.finish()))
                }
                finch_types::DataType::Uint32 => {
                    let mut b = UInt32Builder::new();
                    for row in 0..n {
                        match bound.and_then(|e| e.eval(batch, row)) {
                            None => b.append_null(),
                            Some(v) if !v.is_finite() => {
                                return Err(Status::invalid_argument("expression produced non-finite value"));
                            }
                            Some(v) => {
                                let t = v.trunc();
                                if t < u32::MIN as f64 || t > u32::MAX as f64 {
                                    return Err(Status::invalid_argument("expression value out of uint32 range"));
                                }
                                b.append_value(t as u32);
                            }
                        }
                    }
                    Ok(Arc::new(b.finish()))
                }
                finch_types::DataType::Uint64 => {
                    let mut b = UInt64Builder::new();
                    for row in 0..n {
                        match bound.and_then(|e| e.eval(batch, row)) {
                            None => b.append_null(),
                            Some(v) if !v.is_finite() => {
                                return Err(Status::invalid_argument("expression produced non-finite value"));
                            }
                            Some(v) => {
                                let t = v.trunc();
                                if t < 0.0 || t > u64::MAX as f64 {
                                    return Err(Status::invalid_argument("expression value out of uint64 range"));
                                }
                                b.append_value(t as u64);
                            }
                        }
                    }
                    Ok(Arc::new(b.finish()))
                }
                finch_types::DataType::Float32 => {
                    let mut b = Float32Builder::new();
                    for row in 0..n {
                        match bound.and_then(|e| e.eval(batch, row)) {
                            None => b.append_null(),
                            Some(v) if !v.is_finite() => {
                                return Err(Status::invalid_argument("expression produced non-finite value"));
                            }
                            Some(v) => {
                                let f = v as f32;
                                if !f.is_finite() {
                                    return Err(Status::invalid_argument("expression value out of float32 range"));
                                }
                                b.append_value(f);
                            }
                        }
                    }
                    Ok(Arc::new(b.finish()))
                }
                finch_types::DataType::Float64 => {
                    let mut b = Float64Builder::new();
                    for row in 0..n {
                        match bound.and_then(|e| e.eval(batch, row)) {
                            None => b.append_null(),
                            Some(v) if !v.is_finite() => {
                                return Err(Status::invalid_argument("expression produced non-finite value"));
                            }
                            Some(v) => b.append_value(v),
                        }
                    }
                    Ok(Arc::new(b.finish()))
                }
                _ => Err(Status::invalid_argument("add_column expression only supports basic numeric types")),
            }
        }

        fn rewrite_forward_add_numeric_column(
            forward_path: &Path,
            new_schema: &CollectionSchema,
            new_field: &FieldSchema,
            expression: Option<&str>,
        ) -> ZResult<()> {
            let tmp_path = if is_parquet_file(forward_path) {
                forward_path.with_extension("parquet.tmp")
            } else {
                forward_path.with_extension("arrow.tmp")
            };
            let parent = forward_path.parent().unwrap_or_else(|| Path::new("."));

            let out_schema = finch_storage::ipc_schema_for_collection(new_schema);
            let is_parquet = is_parquet_file(forward_path);

            let expr = expression
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(parse_expression)
                .transpose()?;

            let mut bound: Option<BoundExpr> = None;

            if is_parquet {
                let out_file = std::fs::File::create(&tmp_path)
                    .map_err(|e| Status::io_error(e.to_string()))?;
                let props = parquet::file::properties::WriterProperties::builder().build();
                let mut writer = parquet::arrow::arrow_writer::ArrowWriter::try_new(
                    out_file,
                    out_schema.clone(),
                    Some(props),
                )
                .map_err(|e| Status::io_error(e.to_string()))?;

                let in_file =
                    std::fs::File::open(forward_path).map_err(|e| Status::io_error(e.to_string()))?;
                let mut builder = parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder::try_new(in_file)
                    .map_err(|e| Status::io_error(e.to_string()))?;
                builder = builder.with_batch_size(4096);
                let mut reader = builder.build().map_err(|e| Status::io_error(e.to_string()))?;

                while let Some(batch) = reader.next() {
                    let batch = batch.map_err(|e| Status::io_error(e.to_string()))?;
                    if bound.is_none() {
                        if let Some(e) = &expr {
                            bound = Some(bind_expression(e, &batch)?);
                        }
                    }

                    let mut cols: Vec<Arc<dyn Array>> =
                        Vec::with_capacity(out_schema.fields().len());
                    for f in out_schema.fields() {
                        let name = f.name();
                        if name == &new_field.name {
                            if expr.is_none() {
                                cols.push(new_null_array(f.data_type(), batch.num_rows()));
                            } else {
                                cols.push(build_numeric_column(
                                    new_field.data_type,
                                    &batch,
                                    bound.as_ref(),
                                )?);
                            }
                            continue;
                        }
                        if let Some(col) = batch.column_by_name(name) {
                            cols.push(col.clone());
                        } else {
                            cols.push(new_null_array(f.data_type(), batch.num_rows()));
                        }
                    }

                    let out_batch = RecordBatch::try_new(out_schema.clone(), cols)
                        .map_err(|e| Status::io_error(e.to_string()))?;
                    writer
                        .write(&out_batch)
                        .map_err(|e| Status::io_error(e.to_string()))?;
                }

                writer.close().map_err(|e| Status::io_error(e.to_string()))?;
            } else {
                let out_file = std::fs::File::create(&tmp_path)
                    .map_err(|e| Status::io_error(e.to_string()))?;
                let mut writer = FileWriter::try_new(out_file, &out_schema)
                    .map_err(|e| Status::io_error(e.to_string()))?;

                let in_file = std::fs::File::open(forward_path)
                    .map_err(|e| Status::io_error(e.to_string()))?;
                let reader = FileReader::try_new(in_file, None)
                    .map_err(|e| Status::io_error(e.to_string()))?;

                for batch_result in reader {
                    let batch = batch_result.map_err(|e| Status::io_error(e.to_string()))?;
                if bound.is_none() {
                    if let Some(e) = &expr {
                        bound = Some(bind_expression(e, &batch)?);
                    }
                }

                let mut cols: Vec<Arc<dyn Array>> = Vec::with_capacity(out_schema.fields().len());
                for f in out_schema.fields() {
                    let name = f.name();
                    if name == &new_field.name {
                        if expr.is_none() {
                            cols.push(new_null_array(f.data_type(), batch.num_rows()));
                        } else {
                            cols.push(build_numeric_column(new_field.data_type, &batch, bound.as_ref())?);
                        }
                        continue;
                    }
                    if let Some(col) = batch.column_by_name(name) {
                        cols.push(col.clone());
                    } else {
                        cols.push(new_null_array(f.data_type(), batch.num_rows()));
                    }
                }

                let out_batch = RecordBatch::try_new(out_schema.clone(), cols)
                    .map_err(|e| Status::io_error(e.to_string()))?;
                writer.write(&out_batch)
                    .map_err(|e| Status::io_error(e.to_string()))?;
                }

                writer.finish().map_err(|e| Status::io_error(e.to_string()))?;
            }

            // Best-effort durability: sync file contents before rename, then sync dir.
            if let Ok(f) = std::fs::File::open(&tmp_path) {
                let _ = f.sync_all();
            }

            // Replace any existing file (Windows-compatible).
            let _ = std::fs::remove_file(forward_path);
            std::fs::rename(&tmp_path, forward_path)
                .map_err(|e| Status::io_error(e.to_string()))?;

            if let Ok(dir) = std::fs::File::open(parent) {
                let _ = dir.sync_all();
            }
            Ok(())
        }

        self.check_not_readonly()?;
        let _guard = self.write_lock.lock();

        if !field.data_type.is_scalar() || !is_basic_numeric(field.data_type) {
            return Err(Status::invalid_argument(
                "add_column expression is only supported for basic numeric scalar fields",
            ));
        }

        let expr_trimmed = expression.map(str::trim).unwrap_or("");
        if expr_trimmed.is_empty() && !field.nullable {
            return Err(Status::invalid_argument(
                "add_column with empty expression is not supported for non-nullable columns",
            ));
        }

        // Ensure no in-flight data in the writing segment so DDL applies cleanly
        // to on-disk segments.
        self.flush_writing_segment_locked()?;

        let version = self.cur_version();
        if version.schema.has_field(&field.name) {
            return Err(Status::already_exists(format!(
                "column {} already exists",
                field.name
            )));
        }

        let mut new_schema = version.schema.clone();
        new_schema.fields.push(field.clone());
        new_schema.validate()?;

        // Backfill persisted segments by rewriting forward stores.
        {
            let segs = self.persisted_segments.read().clone();
            for seg in &segs {
                let seg_path = self.path.join(format!("seg_{}", seg.id));
                let forward_path = forward_path_for_segment(
                    &seg_path,
                    effective_forward_file_format(&self.options),
                );
                if !forward_path.exists() {
                    continue;
                }
                rewrite_forward_add_numeric_column(&forward_path, &new_schema, &field, expression)?;
	                let reopened = Arc::new(MmapForwardStore::open_with_options(
	                    &forward_path,
	                    effective_forward_store_open_options(&self.options),
	                )?);
	                *seg.forward_store.write() = reopened;
            }
        }

        let field_name = field.name.clone();
        let field_params = field.index_params.clone();

        let mut new_version = (*version).clone();
        new_version.schema = new_schema;
        self.version_manager.flush(&new_version)?;
        self.refresh_writing_segment_schema_locked(&new_version.schema)?;

        if options.rebuild_index {
            if let Some(params) = field_params {
                self.create_index_locked(&field_name, params, options.concurrency)?;
            }
        }

        Ok(())
    }

    /// Remove a field from the schema (existing data in segments is orphaned but not deleted)
    pub fn drop_column(&self, field_name: &str) -> ZResult<()> {
        self.check_not_readonly()?;
        let _guard = self.write_lock.lock();
        let version = self.cur_version();

        let Some(existing) = version.schema.get_field(field_name) else {
            return Err(Status::not_found(format!("column {} not found", field_name)));
        };

        fn is_basic_numeric(dt: finch_types::DataType) -> bool {
            matches!(
                dt,
                finch_types::DataType::Int32
                    | finch_types::DataType::Int64
                    | finch_types::DataType::Uint32
                    | finch_types::DataType::Uint64
                    | finch_types::DataType::Float32
                    | finch_types::DataType::Float64
            )
        }

        // DDL column operations are only supported for basic numeric scalar fields.
        if !existing.data_type.is_scalar() || !is_basic_numeric(existing.data_type) {
            return Err(Status::invalid_argument(
                "drop_column is only supported for basic numeric scalar fields",
            ));
        }

        // Ensure any buffered writes become durable under the old schema before
        // updating the schema.
        self.flush_writing_segment_locked()?;
        // IMPORTANT: refresh version after flush so we don't overwrite the
        // manifest with stale persisted-segment metadata.
        let version = self.cur_version();

        let mut new_schema = version.schema.clone();
        new_schema.fields.retain(|f| f.name != field_name);
        let mut new_version = (*version).clone();
        new_version.schema = new_schema;
        for seg in &mut new_version.persisted_segments {
            seg.indexed_vector_fields.retain(|f| f != field_name);
        }
        self.version_manager.flush(&new_version)?;
        self.refresh_writing_segment_schema_locked(&new_version.schema)?;

        Ok(())
    }

    /// Rename a field (optionally) and/or update its schema (basic numeric scalars only).
    pub fn alter_column(
        &self,
        field_name: &str,
        rename_to: Option<&str>,
        field_schema: Option<FieldSchema>,
        options: AlterColumnOptions,
    ) -> ZResult<()> {
        self.check_not_readonly()?;
        let _guard = self.write_lock.lock();
        // Ensure any buffered writes become durable under the old schema before
        // updating the schema.
        self.flush_writing_segment_locked()?;
        let version = self.cur_version();

        let Some(existing) = version.schema.get_field(field_name).cloned() else {
            return Err(Status::not_found(format!("column {} not found", field_name)));
        };

        fn is_basic_numeric(dt: finch_types::DataType) -> bool {
            matches!(
                dt,
                finch_types::DataType::Int32
                    | finch_types::DataType::Int64
                    | finch_types::DataType::Uint32
                    | finch_types::DataType::Uint64
                    | finch_types::DataType::Float32
                    | finch_types::DataType::Float64
            )
        }

        // DDL column operations are only supported for basic numeric scalar fields.
        if !existing.data_type.is_scalar() || !is_basic_numeric(existing.data_type) {
            return Err(Status::invalid_argument(
                "alter_column is only supported for basic numeric scalar fields",
            ));
        }

        if let (Some(new_name), Some(fs)) = (rename_to, field_schema.as_ref()) {
            if new_name != fs.name {
                return Err(Status::invalid_argument(
                    "alter_column: new_name must match field_schema.name when both are provided",
                ));
            }
        }

        let target_schema: FieldSchema = if let Some(mut fs) = field_schema {
            if !fs.data_type.is_scalar() || !is_basic_numeric(fs.data_type) {
                return Err(Status::invalid_argument(
                    "alter_column only supports basic numeric scalar field_schema",
                ));
            }
            // If caller didn't specify index params, preserve existing index params by default.
            if fs.index_params.is_none() {
                fs.index_params = existing.index_params.clone();
            }
            fs
        } else {
            let mut fs = existing.clone();
            if let Some(new_name) = rename_to {
                fs.name = new_name.to_string();
            }
            fs
        };

        let old_name = existing.name.clone();
        let new_name = target_schema.name.clone();
        let need_rewrite_forward =
            old_name != new_name
                || existing.data_type != target_schema.data_type
                || existing.nullable != target_schema.nullable;

        if old_name != new_name && version.schema.has_field(&new_name) {
            return Err(Status::already_exists(format!("column {} already exists", new_name)));
        }

        // Validate the updated schema.
        let mut new_schema = version.schema.clone();
        if let Some(f) = new_schema.get_field_mut(&old_name) {
            *f = target_schema.clone();
        }
        new_schema.validate()?;

        use arrow::array::{Array, new_null_array};
        use arrow::ipc::reader::FileReader;
        use arrow::ipc::writer::FileWriter;
        use arrow::record_batch::RecordBatch;

        fn cast_numeric_column(
            old_name: &str,
            new_field: &FieldSchema,
            batch: &RecordBatch,
        ) -> ZResult<Arc<dyn Array>> {
            use arrow::array::*;

            let n = batch.num_rows();
            let Some(col) = batch
                .column_by_name(old_name)
                .or_else(|| batch.column_by_name(&new_field.name))
            else {
                let arrow_dt = finch_storage::data_type_to_arrow(&new_field.data_type)
                    .ok_or_else(|| Status::invalid_argument("alter_column unsupported data type"))?;
                return Ok(new_null_array(&arrow_dt, n));
            };

            let require_nonnull = !new_field.nullable;

            macro_rules! ensure_nonnull {
                ($is_null:expr) => {
                    if require_nonnull && $is_null {
                        return Err(Status::invalid_argument(
                            "alter_column produced null for non-nullable column",
                        ));
                    }
                };
            }

            fn get_i128(col: &Arc<dyn Array>, row: usize) -> ZResult<Option<i128>> {
                if col.is_null(row) {
                    return Ok(None);
                }
                match col.data_type() {
                    arrow::datatypes::DataType::Int32 => Ok(Some(
                        col.as_any()
                            .downcast_ref::<Int32Array>()
                            .unwrap()
                            .value(row) as i128,
                    )),
                    arrow::datatypes::DataType::Int64 => Ok(Some(
                        col.as_any()
                            .downcast_ref::<Int64Array>()
                            .unwrap()
                            .value(row) as i128,
                    )),
                    arrow::datatypes::DataType::UInt32 => Ok(Some(
                        col.as_any()
                            .downcast_ref::<UInt32Array>()
                            .unwrap()
                            .value(row) as i128,
                    )),
                    arrow::datatypes::DataType::UInt64 => {
                        let v = col
                            .as_any()
                            .downcast_ref::<UInt64Array>()
                            .unwrap()
                            .value(row);
                        if v > i128::MAX as u64 {
                            return Err(Status::invalid_argument(
                                "alter_column cast out of int range",
                            ));
                        }
                        Ok(Some(v as i128))
                    }
                    arrow::datatypes::DataType::Float32 => {
                        let v = col
                            .as_any()
                            .downcast_ref::<Float32Array>()
                            .unwrap()
                            .value(row) as f64;
                        if !v.is_finite() {
                            return Err(Status::invalid_argument(
                                "alter_column cast from non-finite float",
                            ));
                        }
                        Ok(Some(v.trunc() as i128))
                    }
                    arrow::datatypes::DataType::Float64 => {
                        let v = col
                            .as_any()
                            .downcast_ref::<Float64Array>()
                            .unwrap()
                            .value(row);
                        if !v.is_finite() {
                            return Err(Status::invalid_argument(
                                "alter_column cast from non-finite float",
                            ));
                        }
                        Ok(Some(v.trunc() as i128))
                    }
                    _ => Err(Status::invalid_argument(
                        "alter_column only supports numeric scalar casts",
                    )),
                }
            }

            fn get_u128(col: &Arc<dyn Array>, row: usize) -> ZResult<Option<u128>> {
                if col.is_null(row) {
                    return Ok(None);
                }
                match col.data_type() {
                    arrow::datatypes::DataType::Int32 => {
                        let v = col.as_any().downcast_ref::<Int32Array>().unwrap().value(row);
                        if v < 0 {
                            return Err(Status::invalid_argument("alter_column cast produced negative value for unsigned"));
                        }
                        Ok(Some(v as u128))
                    }
                    arrow::datatypes::DataType::Int64 => {
                        let v = col.as_any().downcast_ref::<Int64Array>().unwrap().value(row);
                        if v < 0 {
                            return Err(Status::invalid_argument("alter_column cast produced negative value for unsigned"));
                        }
                        Ok(Some(v as u128))
                    }
                    arrow::datatypes::DataType::UInt32 => Ok(Some(
                        col.as_any()
                            .downcast_ref::<UInt32Array>()
                            .unwrap()
                            .value(row) as u128,
                    )),
                    arrow::datatypes::DataType::UInt64 => Ok(Some(
                        col.as_any()
                            .downcast_ref::<UInt64Array>()
                            .unwrap()
                            .value(row) as u128,
                    )),
                    arrow::datatypes::DataType::Float32 => {
                        let v = col.as_any().downcast_ref::<Float32Array>().unwrap().value(row) as f64;
                        if !v.is_finite() {
                            return Err(Status::invalid_argument("alter_column cast from non-finite float"));
                        }
                        let t = v.trunc();
                        if t < 0.0 {
                            return Err(Status::invalid_argument("alter_column cast produced negative value for unsigned"));
                        }
                        Ok(Some(t as u128))
                    }
                    arrow::datatypes::DataType::Float64 => {
                        let v = col.as_any().downcast_ref::<Float64Array>().unwrap().value(row);
                        if !v.is_finite() {
                            return Err(Status::invalid_argument("alter_column cast from non-finite float"));
                        }
                        let t = v.trunc();
                        if t < 0.0 {
                            return Err(Status::invalid_argument("alter_column cast produced negative value for unsigned"));
                        }
                        Ok(Some(t as u128))
                    }
                    _ => Err(Status::invalid_argument(
                        "alter_column only supports numeric scalar casts",
                    )),
                }
            }

            fn get_f64(col: &Arc<dyn Array>, row: usize) -> ZResult<Option<f64>> {
                if col.is_null(row) {
                    return Ok(None);
                }
                let v = match col.data_type() {
                    arrow::datatypes::DataType::Int32 => col
                        .as_any()
                        .downcast_ref::<Int32Array>()
                        .unwrap()
                        .value(row) as f64,
                    arrow::datatypes::DataType::Int64 => col
                        .as_any()
                        .downcast_ref::<Int64Array>()
                        .unwrap()
                        .value(row) as f64,
                    arrow::datatypes::DataType::UInt32 => col
                        .as_any()
                        .downcast_ref::<UInt32Array>()
                        .unwrap()
                        .value(row) as f64,
                    arrow::datatypes::DataType::UInt64 => col
                        .as_any()
                        .downcast_ref::<UInt64Array>()
                        .unwrap()
                        .value(row) as f64,
                    arrow::datatypes::DataType::Float32 => col
                        .as_any()
                        .downcast_ref::<Float32Array>()
                        .unwrap()
                        .value(row) as f64,
                    arrow::datatypes::DataType::Float64 => col
                        .as_any()
                        .downcast_ref::<Float64Array>()
                        .unwrap()
                        .value(row),
                    _ => {
                        return Err(Status::invalid_argument(
                            "alter_column only supports numeric scalar casts",
                        ))
                    }
                };
                if !v.is_finite() {
                    return Err(Status::invalid_argument(
                        "alter_column cast from non-finite float",
                    ));
                }
                Ok(Some(v))
            }

            match new_field.data_type {
                finch_types::DataType::Int32 => {
                    let mut b = Int32Builder::new();
                    for row in 0..n {
                        let v = get_i128(&col, row)?;
                        match v {
                            None => {
                                ensure_nonnull!(true);
                                b.append_null();
                            }
                            Some(v) => {
                                if v < i32::MIN as i128 || v > i32::MAX as i128 {
                                    return Err(Status::invalid_argument(
                                        "alter_column cast out of int32 range",
                                    ));
                                }
                                b.append_value(v as i32);
                            }
                        }
                    }
                    Ok(Arc::new(b.finish()))
                }
                finch_types::DataType::Int64 => {
                    let mut b = Int64Builder::new();
                    for row in 0..n {
                        let v = get_i128(&col, row)?;
                        match v {
                            None => {
                                ensure_nonnull!(true);
                                b.append_null();
                            }
                            Some(v) => {
                                if v < i64::MIN as i128 || v > i64::MAX as i128 {
                                    return Err(Status::invalid_argument(
                                        "alter_column cast out of int64 range",
                                    ));
                                }
                                b.append_value(v as i64);
                            }
                        }
                    }
                    Ok(Arc::new(b.finish()))
                }
                finch_types::DataType::Uint32 => {
                    let mut b = UInt32Builder::new();
                    for row in 0..n {
                        let v = get_u128(&col, row)?;
                        match v {
                            None => {
                                ensure_nonnull!(true);
                                b.append_null();
                            }
                            Some(v) => {
                                if v > u32::MAX as u128 {
                                    return Err(Status::invalid_argument(
                                        "alter_column cast out of uint32 range",
                                    ));
                                }
                                b.append_value(v as u32);
                            }
                        }
                    }
                    Ok(Arc::new(b.finish()))
                }
                finch_types::DataType::Uint64 => {
                    let mut b = UInt64Builder::new();
                    for row in 0..n {
                        let v = get_u128(&col, row)?;
                        match v {
                            None => {
                                ensure_nonnull!(true);
                                b.append_null();
                            }
                            Some(v) => {
                                if v > u64::MAX as u128 {
                                    return Err(Status::invalid_argument(
                                        "alter_column cast out of uint64 range",
                                    ));
                                }
                                b.append_value(v as u64);
                            }
                        }
                    }
                    Ok(Arc::new(b.finish()))
                }
                finch_types::DataType::Float32 => {
                    let mut b = Float32Builder::new();
                    for row in 0..n {
                        let v = get_f64(&col, row)?;
                        match v {
                            None => {
                                ensure_nonnull!(true);
                                b.append_null();
                            }
                            Some(v) => {
                                let f = v as f32;
                                if !f.is_finite() {
                                    return Err(Status::invalid_argument(
                                        "alter_column cast out of float32 range",
                                    ));
                                }
                                b.append_value(f);
                            }
                        }
                    }
                    Ok(Arc::new(b.finish()))
                }
                finch_types::DataType::Float64 => {
                    let mut b = Float64Builder::new();
                    for row in 0..n {
                        let v = get_f64(&col, row)?;
                        match v {
                            None => {
                                ensure_nonnull!(true);
                                b.append_null();
                            }
                            Some(v) => b.append_value(v),
                        }
                    }
                    Ok(Arc::new(b.finish()))
                }
                _ => Err(Status::invalid_argument(
                    "alter_column only supports basic numeric scalar field_schema",
                )),
            }
        }

        fn rewrite_forward_alter_numeric_column(
            forward_path: &Path,
            old_name: &str,
            new_schema: &CollectionSchema,
            new_field: &FieldSchema,
        ) -> ZResult<()> {
            let tmp_path = if is_parquet_file(forward_path) {
                forward_path.with_extension("parquet.tmp")
            } else {
                forward_path.with_extension("arrow.tmp")
            };
            let parent = forward_path.parent().unwrap_or_else(|| Path::new("."));

            let out_schema = finch_storage::ipc_schema_for_collection(new_schema);
            let is_parquet = is_parquet_file(forward_path);

            if is_parquet {
                let out_file = std::fs::File::create(&tmp_path)
                    .map_err(|e| Status::io_error(e.to_string()))?;
                let props = parquet::file::properties::WriterProperties::builder().build();
                let mut writer = parquet::arrow::arrow_writer::ArrowWriter::try_new(
                    out_file,
                    out_schema.clone(),
                    Some(props),
                )
                .map_err(|e| Status::io_error(e.to_string()))?;

                let in_file =
                    std::fs::File::open(forward_path).map_err(|e| Status::io_error(e.to_string()))?;
                let mut builder = parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder::try_new(in_file)
                    .map_err(|e| Status::io_error(e.to_string()))?;
                builder = builder.with_batch_size(4096);
                let mut reader = builder.build().map_err(|e| Status::io_error(e.to_string()))?;

                while let Some(batch) = reader.next() {
                    let batch = batch.map_err(|e| Status::io_error(e.to_string()))?;
                    let mut cols: Vec<Arc<dyn Array>> =
                        Vec::with_capacity(out_schema.fields().len());

                    for f in out_schema.fields() {
                        let name = f.name();
                        if name == &new_field.name {
                            cols.push(cast_numeric_column(old_name, new_field, &batch)?);
                            continue;
                        }
                        if let Some(col) = batch.column_by_name(name) {
                            cols.push(col.clone());
                        } else {
                            cols.push(new_null_array(f.data_type(), batch.num_rows()));
                        }
                    }

                    let out_batch = RecordBatch::try_new(out_schema.clone(), cols)
                        .map_err(|e| Status::io_error(e.to_string()))?;
                    writer
                        .write(&out_batch)
                        .map_err(|e| Status::io_error(e.to_string()))?;
                }

                writer.close().map_err(|e| Status::io_error(e.to_string()))?;
            } else {
                let out_file = std::fs::File::create(&tmp_path)
                    .map_err(|e| Status::io_error(e.to_string()))?;
                let mut writer = FileWriter::try_new(out_file, &out_schema)
                    .map_err(|e| Status::io_error(e.to_string()))?;

                let in_file = std::fs::File::open(forward_path)
                    .map_err(|e| Status::io_error(e.to_string()))?;
                let reader = FileReader::try_new(in_file, None)
                    .map_err(|e| Status::io_error(e.to_string()))?;

                for batch_result in reader {
                    let batch = batch_result.map_err(|e| Status::io_error(e.to_string()))?;
                    let mut cols: Vec<Arc<dyn Array>> =
                        Vec::with_capacity(out_schema.fields().len());

                    for f in out_schema.fields() {
                        let name = f.name();
                        if name == &new_field.name {
                            cols.push(cast_numeric_column(old_name, new_field, &batch)?);
                            continue;
                        }
                        if let Some(col) = batch.column_by_name(name) {
                            cols.push(col.clone());
                        } else {
                            cols.push(new_null_array(f.data_type(), batch.num_rows()));
                        }
                    }

                    let out_batch = RecordBatch::try_new(out_schema.clone(), cols)
                        .map_err(|e| Status::io_error(e.to_string()))?;
                    writer
                        .write(&out_batch)
                        .map_err(|e| Status::io_error(e.to_string()))?;
                }

                writer.finish().map_err(|e| Status::io_error(e.to_string()))?;
            }

            if let Ok(f) = std::fs::File::open(&tmp_path) {
                let _ = f.sync_all();
            }

            let _ = std::fs::remove_file(forward_path);
            std::fs::rename(&tmp_path, forward_path)
                .map_err(|e| Status::io_error(e.to_string()))?;

            if let Ok(dir) = std::fs::File::open(parent) {
                let _ = dir.sync_all();
            }
            Ok(())
        }

        if need_rewrite_forward {
            let segs = self.persisted_segments.read().clone();
            let jobs: Vec<(Arc<PersistedSegment>, PathBuf)> = segs
                .iter()
                .map(|seg| {
                    let seg_path = self.path.join(format!("seg_{}", seg.id));
                    let forward_path = forward_path_for_segment(
                        &seg_path,
                        effective_forward_file_format(&self.options),
                    );
                    (seg.clone(), forward_path)
                })
                .collect();

            let maybe_pool = Self::build_thread_pool(options.concurrency)?;
            let pool = maybe_pool
                .as_ref()
                .unwrap_or_else(|| crate::config::optimize_pool());
            let built: Vec<ZResult<()>> = pool.install(|| {
                jobs.par_iter()
                    .map(|(seg, forward_path)| {
                        if !forward_path.exists() {
                            return Ok(());
                        }
                        rewrite_forward_alter_numeric_column(
                            forward_path,
                            &old_name,
                            &new_schema,
                            &target_schema,
                        )?;
	                        let reopened = Arc::new(MmapForwardStore::open_with_options(
	                            forward_path,
	                            effective_forward_store_open_options(&self.options),
	                        )?);
	                        *seg.forward_store.write() = reopened;
                        Ok(())
                    })
                    .collect()
            });
            for r in built {
                r?;
            }
        }

        let mut new_version = (*version).clone();
        new_version.schema = new_schema;
        self.version_manager.flush(&new_version)?;
        self.refresh_writing_segment_schema_locked(&new_version.schema)?;

        // if the field is indexed (invert), rebuild the index after alter.
        // This is required because the invert index encodes field_name in its key prefix.
        let params = self
            .cur_version()
            .schema
            .get_field(&new_name)
            .and_then(|f| f.index_params.clone());
        if let Some(params) = params {
            let concurrency = options.concurrency;
            // Avoid reopening the same redb path twice when create_index_locked
            // refreshes the active writing segment for invert indexes.
            self.writing_segment.write().drop_invert_indexes();
            let res = self.create_index_locked(&new_name, params, concurrency);
            if res.is_err() {
                let _ = self.writing_segment.write().reopen_invert_indexes(&self.path);
            }
            res?;
        }

        Ok(())
    }

    // ── Admin ─────────────────────────────────────────────────────────────────

    /// Force flush the writing segment to disk
    pub fn flush(&self) -> ZResult<()> {
        self.check_not_readonly()?;
        let _guard = self.write_lock.lock();
        self.flush_writing_segment_locked()
    }

    fn flush_writing_segment_locked(&self) -> ZResult<()> {
        let (meta, indexed_fields) = {
            let writing = self.writing_segment.write();
            if writing.doc_count() == 0 {
                return Ok(());
            }
            // Flush Durability::None redb writes to disk before persisting.
            writing.sync_invert_indexes()?;
            let meta = writing.dump(&self.path, effective_forward_file_format(&self.options))?;

            // Build vector indexes directly from in-memory writing segment (same
            // pattern as compaction).  This avoids a full disk round-trip when
            // optimize() runs later.
            let version = self.cur_version();
            let indexed_field_params: Vec<(String, IndexParams)> = version
                .schema
                .indexed_vector_fields()
                .filter_map(|f| f.index_params.clone().map(|p| (f.name.clone(), p)))
                .collect();

            let mut built_fields: Vec<String> = Vec::new();
            if !indexed_field_params.is_empty() {
                let seg_dir = self.path.join(format!("seg_{}", meta.segment_id));
                for (field_name, params) in &indexed_field_params {
                    // Skip HNSW during flush — it's expensive and likely to be
                    // rebuilt during optimize's compaction when multiple segments
                    // are merged.  Only build cheap index types (Flat, etc.).
                    if matches!(params, IndexParams::Hnsw(_) | IndexParams::HnswSparse(_)) {
                        continue;
                    }
                    let index_path = seg_dir.join(format!("idx_{}", field_name));
                    if !index_path.exists() {
                        if IndexBuilder::build_from_writing(&*writing, field_name, params, &index_path).is_ok() {
                            built_fields.push(field_name.clone());
                        }
                    }
                }
            }

            (meta, built_fields)
        };

	        let seg = PersistedSegment::open_forward_only_with_mmap(&meta, self.options.enable_mmap)?;

        let version = self.cur_version();
        let index_enable_mmap = effective_index_enable_mmap(&self.options)?;

        // Load vector indexes that were built above so query paths can use them.
        for field_name in &indexed_fields {
            if let Some(field) = version.schema.get_field(field_name) {
                if let Some(index_params) = &field.index_params {
                    let index_path = self.path.join(format!(
                        "seg_{}/idx_{}", meta.segment_id, field_name
                    ));
                    if let Ok(idx) = IndexBuilder::load_index(
                        field_name, index_params, &index_path, index_enable_mmap,
                    ) {
                        seg.add_vector_index(field_name.clone(), idx);
                    }
                }
            }
        }

        // Snapshot delete bitmap before truncating WAL. This guarantees that
        // any tombstones (update/upsert replacements) become durable even if
        // they weren't explicitly flushed via `delete()` calls.
        let old_delete_suffix = version.delete_suffix;
        let new_delete_suffix = {
            let mut store = self.delete_store.write();
            if store.modified_since_last_snapshot() {
                store.snapshot()?
            } else {
                old_delete_suffix
            }
        };

        let mut new_version = (*version).clone();
        new_version.delete_suffix = new_delete_suffix;

        new_version.persisted_segments.push(PersistedSegmentVersion {
            segment_id: meta.segment_id,
            min_doc_id: meta.min_doc_id,
            max_doc_id: meta.max_doc_id,
            doc_count: meta.doc_count,
            indexed_vector_fields: indexed_fields,
        });
        new_version.next_segment_id = new_version.next_segment_id.max(meta.segment_id + 1);
        let new_seg_id = new_version.next_segment_id;
        new_version.writing_segment_id = Some(new_seg_id);

        // Snapshot the id_map to a versioned checkpoint before committing the
        // manifest.
        let active_id_map_path = self.id_map.path().to_path_buf();
        let new_id_map_suffix = version.id_map_suffix + 1;
        let new_id_map_path = id_map_path_for_suffix(&self.path, new_id_map_suffix);
        self.id_map.create_snapshot(&new_id_map_path)?;
        new_version.id_map_suffix = new_id_map_suffix;

        self.version_manager.flush(&new_version)?;

        // Avoid having multiple writable invert indexes open on the same file
        // at once (old writing segment + new writing segment). Drop the current
        // writing segment's invert handles before opening the next one.
        self.writing_segment.write().drop_invert_indexes();

        let new_writing = match make_writing_segment(new_seg_id, &version.schema, &self.path, false) {
            Ok(w) => w,
            Err(e) => {
                // Best-effort rollback: attempt to re-open invert handles so the
                // collection remains usable for subsequent writes.
                let _ = self.writing_segment.write().reopen_invert_indexes(&self.path);
                return Err(e);
            }
        };

        // Switch to the next writing segment before opening any persisted invert
        // indexes for the flushed segment.
        *self.writing_segment.write() = new_writing;

        // Now that the old writing segment is dropped, open persisted invert
        // indexes read-only and publish the segment to query paths.
        let _ = seg.load_invert_indexes(&meta);
        let seg = Arc::new(seg);
        self.persisted_segments.write().push(seg);
        cleanup_old_id_map_checkpoints(&self.path, &active_id_map_path, new_id_map_suffix);
        if old_delete_suffix != new_delete_suffix {
            let _ = std::fs::remove_file(self.path.join(format!("delete_{}.bitmap", old_delete_suffix)));
            let _ = fs::File::open(&self.path).and_then(|d| d.sync_all());
        }

        // Switch to a fresh WAL for the new writing segment id. Old WAL files
        // are never replayed again once the manifest advances.
        if let Some(wal) = self.wal.lock().as_mut() {
            let old_path = wal.switch_to(wal_path_for_writing_segment(&self.path, new_seg_id))?;
            let _ = fs::remove_file(old_path);
            let _ = fs::File::open(&self.path).and_then(|d| d.sync_all());
        }

        Ok(())
    }

    fn rotate_segment(&self) -> ZResult<()> {
        self.flush_writing_segment_locked()
    }

    fn should_rotate_writing(&self, writing: &WritingSegment, max_docs_per_segment: u64) -> bool {
        if writing.doc_count() >= max_docs_per_segment {
            return true;
        }
        writing.forward_store.approx_bytes() >= self.options.max_buffer_size as usize
    }

    fn build_thread_pool(concurrency: Option<usize>) -> ZResult<Option<rayon::ThreadPool>> {
        match concurrency {
            Some(n) if n > 0 => rayon::ThreadPoolBuilder::new()
                .num_threads(n)
                .build()
                .map(Some)
                .map_err(|e| Status::internal(format!("failed to build rayon thread pool: {}", e))),
            _ => Ok(None),
        }
    }

    /// Recreate the active writing segment with an updated schema.
    ///
    /// DDL operations in finch flush the current writing segment first, then
    /// update the manifest/schema. The newly-created (empty) writing segment
    /// must be reinitialized with the updated schema so subsequent inserts
    /// correctly populate forward/invert stores.
    fn refresh_writing_segment_schema_locked(&self, schema: &CollectionSchema) -> ZResult<()> {
        let writing_id = {
            let mut writing = self.writing_segment.write();
            let id = writing.id;
            // Avoid holding multiple writable redb-backed invert indexes at
            // once (old writing segment + refreshed writing segment).
            writing.drop_invert_indexes();
            id
        };

        let new_writing = match make_writing_segment(writing_id, schema, &self.path, false) {
            Ok(w) => w,
            Err(e) => {
                // Best-effort rollback: attempt to re-open invert handles so the
                // collection remains usable for subsequent writes.
                let _ = self.writing_segment.write().reopen_invert_indexes(&self.path);
                return Err(e);
            }
        };

        *self.writing_segment.write() = new_writing;
        Ok(())
    }

    /// Compact persisted segments, removing deleted docs and rebuilding indexes.
    ///
    /// This is a streaming implementation: it does not materialize all docs in memory.
    pub fn optimize(&self, options: OptimizeOptions) -> ZResult<()> {
        self.check_not_readonly()?;
        let _guard = self.write_lock.lock();

        // First flush writing segment
        self.flush_writing_segment_locked()?;

        let mut segs = self.persisted_segments.read().clone();
        if segs.is_empty() {
            return Ok(()); // Nothing to optimize
        }
        segs.sort_unstable_by_key(|s| s.id);

        let version = self.cur_version();
        let schema = version.schema.clone();
        let forward_opts = effective_forward_store_open_options(&self.options);
        let index_enable_mmap = effective_index_enable_mmap(&self.options)?;
        let delete_bitmap = self.delete_store.read().bitmap();
        let wants_target_split = options.target_segment_size.is_some_and(|v| v > 0);

        let indexed_field_params: Vec<(String, IndexParams)> = version
            .schema
            .indexed_vector_fields()
            .filter_map(|f| f.index_params.clone().map(|p| (f.name.clone(), p)))
            .collect();
        let has_dense_hnsw_index = indexed_field_params
            .iter()
            .any(|(_, params)| matches!(params, IndexParams::Hnsw(_)));
        let indexed_fields: Vec<String> =
            indexed_field_params.iter().map(|(n, _)| n.clone()).collect();

        let needs_index_build = if indexed_fields.is_empty() {
            false
        } else {
            version.persisted_segments.iter().any(|s| {
                indexed_fields
                    .iter()
                    .any(|f| !s.indexed_vector_fields.iter().any(|x| x == f))
            })
        };

        let mut meta_by_id: HashMap<u32, PersistedSegmentVersion> = HashMap::new();
        for m in &version.persisted_segments {
            meta_by_id.insert(m.segment_id, m.clone());
        }

        // Compute the delete ratio against the docs currently present in segments.
        // Tombstones for doc_ids that no longer exist (e.g. after rebuild compaction) must not
        // force optimize to rebuild again.
        let mut live_by_id: HashMap<u32, u64> = HashMap::new();
        let mut total_doc_count: u64 = 0;
        let mut total_live_count: u64 = 0;
        for seg in &segs {
            let meta = meta_by_id.get(&seg.id).ok_or_else(|| {
                Status::internal("optimize: missing segment meta for persisted segment")
            })?;
            total_doc_count = total_doc_count.saturating_add(meta.doc_count);
            let deleted = count_deleted_docs_in_segment(meta, seg, delete_bitmap.as_ref())?;
            let live = meta.doc_count.saturating_sub(deleted);
            total_live_count = total_live_count.saturating_add(live);
            live_by_id.insert(seg.id, live);
        }
        let deleted_in_segments = total_doc_count.saturating_sub(total_live_count);
        let has_deletes_in_segments = deleted_in_segments > 0;

        let rebuild = total_doc_count > 0
            && (total_live_count as f64)
                < (total_doc_count as f64) * (1.0 - COMPACT_DELETE_RATIO_THRESHOLD);
        let auto_hnsw_split = has_dense_hnsw_index
            && !wants_target_split
            && options.max_segments.is_none()
            && schema.max_doc_count_per_segment >= MAX_DOC_COUNT_PER_SEGMENT
            && total_live_count > HNSW_AUTO_MAX_DOCS_PER_SEGMENT;
        let wants_split = wants_target_split || auto_hnsw_split;

        // If the caller set a max_segments budget, skip if we're already within it and there is no work.
        if let Some(max) = options.max_segments {
            if segs.len() <= max && !has_deletes_in_segments && !wants_split && !needs_index_build {
                return Ok(());
            }
        }

        // Fast path: one segment and only missing indexes (no deletes/target split).
        if segs.len() == 1 && !has_deletes_in_segments && !wants_split && needs_index_build && !rebuild {
            let seg = &segs[0];
            let seg_id = seg.id;
            let Some(seg_meta) = version.persisted_segments.iter().find(|s| s.segment_id == seg_id) else {
                return Err(Status::internal("optimize: missing segment meta for persisted segment"));
            };

            let mut built_fields: Vec<String> = seg_meta.indexed_vector_fields.clone();
            for (field_name, params) in &indexed_field_params {
                if built_fields.iter().any(|x| x == field_name) {
                    continue;
                }
                let index_path = self
                    .path
                    .join(format!("seg_{}/idx_{}", seg_id, field_name));
                IndexBuilder::build_from_persisted(seg, field_name, params, &index_path)?;
	                if let Ok(idx) = IndexBuilder::load_index(
	                    field_name,
	                    params,
	                    &index_path,
	                    index_enable_mmap,
	                ) {
	                    seg.add_vector_index(field_name.clone(), idx);
	                    built_fields.push(field_name.clone());
	                }
            }
            built_fields.sort();
            built_fields.dedup();

            let mut new_version = (*version).clone();
            if let Some(m) = new_version
                .persisted_segments
                .iter_mut()
                .find(|s| s.segment_id == seg_id)
            {
                m.indexed_vector_fields = built_fields;
            }
            self.version_manager.flush(&new_version)?;
            return Ok(());
        }

        // If there's nothing to do, return.
        if segs.len() == 1 && !has_deletes_in_segments && !wants_split && !needs_index_build {
            return Ok(());
        }

        let maybe_pool = Self::build_thread_pool(options.concurrency)?;
        let pool = maybe_pool
            .as_ref()
            .unwrap_or_else(|| crate::config::optimize_pool());

        // Avoid reusing the currently-open writing segment id. Reusing it causes
        // redb invert-index lock conflicts during optimize.
        let active_writing_seg_id = self.writing_segment.read().id;
        let reserved_segment_ids: HashSet<u32> = version
            .persisted_segments
            .iter()
            .map(|s| s.segment_id)
            .chain(std::iter::once(active_writing_seg_id))
            .collect();
        let mut next_out_seg_id = version
            .next_segment_id
            .max(active_writing_seg_id.saturating_add(1));

        let max_docs_per_segment = if auto_hnsw_split {
            HNSW_AUTO_MAX_DOCS_PER_SEGMENT
        } else {
            schema.max_doc_count_per_segment.max(1)
        };
        let target_segment_size = options.target_segment_size.filter(|v| *v > 0);

        #[derive(Debug)]
        enum OptimizeTask {
            BuildIndexes { seg_id: u32 },
            Compact { input_ids: Vec<u32>, drop_deleted: bool },
        }

        fn push_task_for_group(
            group: &[u32],
            rebuild: bool,
            wants_split: bool,
            indexed_fields: &[String],
            meta_by_id: &HashMap<u32, PersistedSegmentVersion>,
            tasks: &mut Vec<OptimizeTask>,
        ) -> ZResult<()> {
            if group.is_empty() {
                return Ok(());
            }

            if group.len() == 1 && !rebuild && !wants_split {
                let seg_id = group[0];
                if indexed_fields.is_empty() {
                    return Ok(());
                }
                let meta = meta_by_id.get(&seg_id).ok_or_else(|| {
                    Status::internal("optimize: missing segment meta for persisted segment")
                })?;
                let all_ready = indexed_fields
                    .iter()
                    .all(|f| meta.indexed_vector_fields.iter().any(|x| x == f));
                if !all_ready {
                    tasks.push(OptimizeTask::BuildIndexes { seg_id });
                }
                return Ok(());
            }

            tasks.push(OptimizeTask::Compact {
                input_ids: group.to_vec(),
                drop_deleted: rebuild,
            });
            Ok(())
        }

        // decide whether optimize should rebuild (drop deleted docs) based on delete ratio,
        // and otherwise only merge segments / build missing indexes.
        let mut tasks: Vec<OptimizeTask> = Vec::new();
        let mut cur_group: Vec<u32> = Vec::new();
        let mut cur_doc_count: u64 = 0;
        let mut cur_live_count: u64 = 0;

        for seg in &segs {
            let meta = meta_by_id.get(&seg.id).ok_or_else(|| {
                Status::internal("optimize: missing segment meta for persisted segment")
            })?;
            let seg_doc_count = meta.doc_count;
            let seg_live_count = *live_by_id.get(&seg.id).unwrap_or(&seg_doc_count);

            if !cur_group.is_empty() {
                let would_exceed = if rebuild {
                    cur_live_count.saturating_add(seg_live_count) > max_docs_per_segment
                } else {
                    cur_doc_count.saturating_add(seg_doc_count) > max_docs_per_segment
                };
                if would_exceed {
                    push_task_for_group(
                        &cur_group,
                        rebuild,
                        wants_split,
                        &indexed_fields,
                        &meta_by_id,
                        &mut tasks,
                    )?;
                    cur_group.clear();
                    cur_doc_count = 0;
                    cur_live_count = 0;
                }
            }

            cur_group.push(seg.id);
            cur_doc_count = cur_doc_count.saturating_add(seg_doc_count);
            cur_live_count = cur_live_count.saturating_add(seg_live_count);
        }

        push_task_for_group(
            &cur_group,
            rebuild,
            wants_split,
            &indexed_fields,
            &meta_by_id,
            &mut tasks,
        )?;

        if tasks.is_empty() {
            return Ok(());
        }

        // Helper: compact a group of input segments into one-or-more output segments, optionally dropping deletes.
        let compact_group = |start_seg_id: u32,
                             input_segs: &[Arc<PersistedSegment>],
                             drop_deleted: bool|
         -> ZResult<(Vec<Arc<PersistedSegment>>, Vec<PersistedSegmentVersion>, u32)> {
            // Phase 1: stream through input segments and write new forward stores.
            let mut written: Vec<WrittenSegmentMeta> = Vec::new();
            let mut next_seg_id: u32 = start_seg_id;
            let mut writing: Option<WritingSegment> = None;

	            let flush_writing =
	                |writing: &mut WritingSegment, written: &mut Vec<WrittenSegmentMeta>| -> ZResult<()> {
	                    if writing.doc_count.load(Ordering::Relaxed) == 0 {
	                        return Ok(());
	                    }
	                    let meta = writing.dump(
	                        &self.path,
	                        effective_forward_file_format(&self.options),
	                    )?;

	                    // Build vector indexes directly from the in-memory writing segment before we
	                    // drop it. This avoids a second full scan over the persisted forward store
	                    // during compaction.
	                    if !indexed_field_params.is_empty() {
	                        let seg_dir = self.path.join(format!("seg_{}", meta.segment_id));
	                        for (field_name, params) in &indexed_field_params {
	                            let index_path = seg_dir.join(format!("idx_{}", field_name));
	                            if !index_path.exists() {
	                                let _ = IndexBuilder::build_from_writing(writing, field_name, params, &index_path);
	                            }
	                        }
	                    }

	                    written.push(meta);
	                    Ok(())
	                };

            for seg in input_segs {
                let forward = seg.forward_store.read();
                forward.scan_rows(|doc_id, batch, row| {
                    if drop_deleted && delete_bitmap.contains(doc_id) {
                        return Ok(());
                    }

                    if writing.is_none() {
                        ensure_orphan_segment_dir_removed(&self.path, next_seg_id, &reserved_segment_ids)?;
                        writing = Some(make_writing_segment(next_seg_id, &schema, &self.path, false)?);
                    }

                    let doc = finch_storage::MmapForwardStore::extract_doc_from_batch(batch, row, doc_id);
                    let doc_bytes = approx_doc_bytes(&doc).max(1);

                    if let Some(cur) = writing.as_ref() {
                        let cur_docs = cur.doc_count.load(Ordering::Relaxed);
                        let cur_bytes = cur.forward_store.approx_bytes() as u64;
                        let would_exceed_docs = cur_docs >= max_docs_per_segment;
                        let would_exceed_bytes = target_segment_size
                            .is_some_and(|t| cur_docs > 0 && cur_bytes.saturating_add(doc_bytes) > t);
                        if would_exceed_docs || would_exceed_bytes {
                            let cur = writing.as_mut().unwrap();
                            flush_writing(cur, &mut written)?;
                            next_seg_id = next_seg_id.saturating_add(1);
                            ensure_orphan_segment_dir_removed(&self.path, next_seg_id, &reserved_segment_ids)?;
                            writing = Some(make_writing_segment(next_seg_id, &schema, &self.path, false)?);
                        }
                    }

                    writing.as_mut().unwrap().insert(doc_id, doc)?;
                    Ok(())
                })?;
            }

            if let Some(mut cur) = writing.take() {
                flush_writing(&mut cur, &mut written)?;
                if cur.doc_count.load(Ordering::Relaxed) > 0 {
                    next_seg_id = next_seg_id.saturating_add(1);
                }
            }

            // Phase 2: open new persisted segments and build vector indexes.
	            let build_one = |meta: WrittenSegmentMeta| -> ZResult<(Arc<PersistedSegment>, PersistedSegmentVersion)> {
	                let seg_id = meta.segment_id;
	                let seg = PersistedSegment::open_with_forward_store_options(&meta, forward_opts)?;

	                let mut built_fields: Vec<String> = Vec::new();
	                for (field_name, params) in &indexed_field_params {
	                    let index_path = self
	                        .path
	                        .join(format!("seg_{}/idx_{}", seg_id, field_name));

	                    // Prefer loading an index if it already exists (e.g. built from the
	                    // in-memory writing segment during compaction). Fall back to building from
	                    // persisted forward-store data for backward compatibility.
	                    let idx = IndexBuilder::load_index(
	                        field_name,
	                        params,
	                        &index_path,
	                        index_enable_mmap,
	                    )
	                        .ok()
	                        .or_else(|| {
	                            if IndexBuilder::build_from_persisted(&seg, field_name, params, &index_path).is_ok() {
	                                IndexBuilder::load_index(
	                                    field_name,
	                                    params,
	                                    &index_path,
	                                    index_enable_mmap,
	                                )
	                                .ok()
	                            } else {
	                                None
	                            }
	                        });
	                    if let Some(idx) = idx {
	                        seg.add_vector_index(field_name.clone(), idx);
	                        built_fields.push(field_name.clone());
	                    }
	                }
	                built_fields.sort();
	                built_fields.dedup();

                Ok((
                    Arc::new(seg),
                    PersistedSegmentVersion {
                        segment_id: seg_id,
                        min_doc_id: meta.min_doc_id,
                        max_doc_id: meta.max_doc_id,
                        doc_count: meta.doc_count,
                        indexed_vector_fields: built_fields,
                    },
                ))
            };

            let built: Vec<ZResult<(Arc<PersistedSegment>, PersistedSegmentVersion)>> = if written.is_empty() {
                Vec::new()
            } else {
                pool.install(|| written.into_par_iter().map(build_one).collect())
            };

            let mut out_segs: Vec<Arc<PersistedSegment>> = Vec::new();
            let mut out_versions: Vec<PersistedSegmentVersion> = Vec::new();
            for item in built {
                let (seg, ver) = item?;
                out_segs.push(seg);
                out_versions.push(ver);
            }

            out_segs.sort_unstable_by_key(|s| s.id);
            out_versions.sort_unstable_by_key(|s| s.segment_id);
            Ok((out_segs, out_versions, next_seg_id))
        };

        let mut new_version = (*version).clone();
        new_version.writing_segment_id = Some(active_writing_seg_id);

        let mut seg_map: HashMap<u32, Arc<PersistedSegment>> =
            segs.iter().map(|s| (s.id, s.clone())).collect();
        let mut removed_seg_ids: Vec<u32> = Vec::new();
        let mut did_compact = false;

        for task in tasks {
            match task {
                OptimizeTask::BuildIndexes { seg_id } => {
                    let seg = seg_map.get(&seg_id).cloned().ok_or_else(|| {
                        Status::internal("optimize: missing persisted segment for index build")
                    })?;
                    let Some(seg_meta) = new_version.persisted_segments.iter().find(|s| s.segment_id == seg_id) else {
                        return Err(Status::internal("optimize: missing segment meta for persisted segment"));
                    };

                    let mut built_fields: Vec<String> = seg_meta.indexed_vector_fields.clone();
                    for (field_name, params) in &indexed_field_params {
                        if built_fields.iter().any(|x| x == field_name) {
                            continue;
                        }
                        let index_path = self
                            .path
                            .join(format!("seg_{}/idx_{}", seg_id, field_name));
                        IndexBuilder::build_from_persisted(&seg, field_name, params, &index_path)?;
                        if let Ok(idx) = IndexBuilder::load_index(
                            field_name,
                            params,
                            &index_path,
                            index_enable_mmap,
                        ) {
                            seg.add_vector_index(field_name.clone(), idx);
                            built_fields.push(field_name.clone());
                        }
                    }
                    built_fields.sort();
                    built_fields.dedup();

                    if let Some(m) = new_version
                        .persisted_segments
                        .iter_mut()
                        .find(|s| s.segment_id == seg_id)
                    {
                        m.indexed_vector_fields = built_fields;
                    }
                }
                OptimizeTask::Compact {
                    input_ids,
                    drop_deleted,
                } => {
                    let mut input_segs: Vec<Arc<PersistedSegment>> = Vec::with_capacity(input_ids.len());
                    for id in &input_ids {
                        let seg = seg_map.get(id).cloned().ok_or_else(|| {
                            Status::internal("optimize: missing persisted segment for compaction")
                        })?;
                        input_segs.push(seg);
                    }
                    input_segs.sort_unstable_by_key(|s| s.id);

                    let (out_segs, out_versions, next_id) =
                        compact_group(next_out_seg_id, &input_segs, drop_deleted)?;
                    next_out_seg_id = next_id;
                    did_compact = true;

                    for id in &input_ids {
                        removed_seg_ids.push(*id);
                        seg_map.remove(id);
                    }
                    for seg in out_segs {
                        seg_map.insert(seg.id, seg);
                    }

                    new_version
                        .persisted_segments
                        .retain(|s| !input_ids.contains(&s.segment_id));
                    new_version.persisted_segments.extend(out_versions);
                }
            }
        }

        if did_compact {
            new_version.next_segment_id = next_out_seg_id;
        }
        new_version.persisted_segments.sort_unstable_by_key(|s| s.segment_id);

        self.version_manager.flush(&new_version)?;

        // Publish updated segment set to query paths.
        let mut new_segs: Vec<Arc<PersistedSegment>> = seg_map.into_values().collect();
        new_segs.sort_unstable_by_key(|s| s.id);
        *self.persisted_segments.write() = new_segs;

        // Remove old segment directories (best-effort) only after the manifest is committed.
        if did_compact {
            removed_seg_ids.sort_unstable();
            removed_seg_ids.dedup();
            for seg_id in removed_seg_ids {
                let _ = std::fs::remove_dir_all(self.path.join(format!("seg_{}", seg_id)));
            }
            let _ = fs::File::open(&self.path).and_then(|d| d.sync_all());
        }

        Ok(())
    }

    pub fn stats(&self) -> ZResult<CollectionStats> {
        let version = self.cur_version();
        let delete_bitmap = self.delete_store.read().bitmap();

        let seg_map: HashMap<u32, Arc<PersistedSegment>> = self
            .persisted_segments
            .read()
            .iter()
            .map(|s| (s.id, s.clone()))
            .collect();

        // Live doc counts per persisted segment (used to weight index completeness).
        let mut persisted_live_counts: Vec<(u32, u64)> = Vec::with_capacity(version.persisted_segments.len());
        for meta in &version.persisted_segments {
            let del = if is_contiguous_range(meta.doc_count, meta.min_doc_id, meta.max_doc_id) {
                bitmap_count_in_range_inclusive(delete_bitmap.as_ref(), meta.min_doc_id, meta.max_doc_id)
            } else if let Some(seg) = seg_map.get(&meta.segment_id) {
                count_deleted_docs_in_segment(meta, seg, delete_bitmap.as_ref())?
            } else {
                bitmap_count_in_range_inclusive(delete_bitmap.as_ref(), meta.min_doc_id, meta.max_doc_id)
            };
            let live = meta.doc_count.saturating_sub(del);
            persisted_live_counts.push((meta.segment_id, live));
        }

        // Live docs in writing segment.
        let writing = self.writing_segment.read();
        let writing_doc_count = writing.doc_count();
        let writing_min = writing.min_doc_id.load(Ordering::Relaxed);
        let writing_max = writing.max_doc_id.load(Ordering::Relaxed);
        let writing_del = if writing_doc_count == 0 || writing_min == u64::MAX {
            0
        } else {
            bitmap_count_in_range_inclusive(delete_bitmap.as_ref(), writing_min, writing_max)
        };
        let writing_live = writing_doc_count.saturating_sub(writing_del);
        drop(writing);

        let live_total: u64 = persisted_live_counts.iter().map(|(_, c)| *c).sum::<u64>() + writing_live;

        let mut index_completeness: HashMap<String, f32> = HashMap::new();
        for f in version.schema.vector_fields() {
            if live_total == 0 {
                index_completeness.insert(f.name.clone(), 1.0);
                continue;
            }

            // Writing segment always maintains an in-memory flat store for vector fields.
            let mut indexed_doc_count = writing_live;

            for s in &version.persisted_segments {
                if s.indexed_vector_fields.iter().any(|name| name == &f.name) {
                    if let Some((_, live)) = persisted_live_counts.iter().find(|(id, _)| *id == s.segment_id) {
                        indexed_doc_count = indexed_doc_count.saturating_add(*live);
                    }
                }
            }

            index_completeness.insert(f.name.clone(), (indexed_doc_count as f32) / (live_total as f32));
        }

        let vector_stats = version.schema.vector_fields().map(|f| {
            VectorFieldStats {
                field_name: f.name.clone(),
                doc_count: live_total,
                indexed: f.is_indexed(),
            }
        }).collect();

        Ok(CollectionStats {
            doc_count: live_total,
            segment_count: version.persisted_segments.len() + 1,
            vector_field_stats: vector_stats,
            index_completeness,
        })
    }

    pub fn schema_info(&self) -> CollectionSchema {
        self.version_manager.current().schema.clone()
    }

    pub fn options(&self) -> CollectionOptions {
        self.options.clone()
    }

    pub fn path_string(&self) -> String {
        self.path.display().to_string()
    }

    pub fn destroy(self) -> ZResult<()> {
        let path = self.path.clone();
        // Drop self first to release all file handles (redb, lock file, etc.)
        drop(self);
        fs::remove_dir_all(&path).map_err(|e| Status::io_error(e.to_string()))
    }
}

impl Drop for Collection {
    fn drop(&mut self) {
        // Flush Durability::None redb writes so data survives reopen.
        if !self.options.read_only {
            let _ = self.id_map.sync();
            let _ = self.writing_segment.write().sync_invert_indexes();
        }
    }
}

// ── Helpers ───────────────────────────────────────────────────────────────────

/// Versioned id_map directory path.  Suffix 0 uses the legacy "id_map" name
/// for backward compatibility; subsequent checkpoints use "id_map_{suffix}".
fn id_map_path_for_suffix(base: &Path, suffix: u32) -> PathBuf {
    if suffix == 0 {
        base.join("id_map")
    } else {
        base.join(format!("id_map_{}", suffix))
    }
}

fn cleanup_old_id_map_checkpoints(base: &Path, active_path: &Path, keep_suffix: u32) {
    if let Ok(entries) = std::fs::read_dir(base) {
        for entry in entries.flatten() {
            let Ok(ft) = entry.file_type() else { continue; };
            if !ft.is_dir() {
                continue;
            }
            let name = entry.file_name();
            let name = name.to_string_lossy();
            let Some(suf) = name.strip_prefix("id_map_") else { continue; };
            let Ok(suf) = suf.parse::<u32>() else { continue; };
            if suf >= keep_suffix {
                continue;
            }
            let p = entry.path();
            if p == active_path {
                continue;
            }
            let _ = std::fs::remove_dir_all(&p);
        }
    }

    // Best-effort crash safety: persist directory entry deletions.
    let _ = std::fs::File::open(base).and_then(|d| d.sync_all());
}

/// Acquire a process-level lock on the collection directory.
/// Read-only opens use shared lock; read-write opens use exclusive lock.
fn acquire_file_lock(path: &Path, read_only: bool) -> ZResult<fs::File> {
    let lock_path = path.join("LOCK");
    let file = fs::OpenOptions::new()
        .read(true)
        .write(true)
        .create(true)
        .open(&lock_path)
        .map_err(|e| Status::io_error(format!("cannot open lock file: {}", e)))?;
    if read_only {
        file.try_lock_shared()
            .map_err(|_| Status::io_error("collection is locked for read-write access by another process"))?;
    } else {
        file.try_lock_exclusive()
            .map_err(|_| Status::io_error("collection is already locked by another process"))?;
    }
    Ok(file)
}

fn approx_doc_bytes(doc: &Doc) -> u64 {
    let mut bytes = std::mem::size_of::<u64>() as u64 + doc.pk.len() as u64;
    for value in doc.fields.values() {
        bytes = bytes.saturating_add(approx_value_bytes(value));
    }
    bytes
}

fn approx_value_bytes(v: &Value) -> u64 {
    use std::mem::size_of;
    match v {
        Value::Null => 0,
        Value::Bool(_) => size_of::<bool>() as u64,
        Value::I8(_) => size_of::<i8>() as u64,
        Value::I16(_) => size_of::<i16>() as u64,
        Value::I32(_) => size_of::<i32>() as u64,
        Value::I64(_) => size_of::<i64>() as u64,
        Value::U8(_) => size_of::<u8>() as u64,
        Value::U16(_) => size_of::<u16>() as u64,
        Value::U32(_) => size_of::<u32>() as u64,
        Value::U64(_) => size_of::<u64>() as u64,
        Value::F16(_) => size_of::<u16>() as u64,
        Value::F32(_) => size_of::<f32>() as u64,
        Value::F64(_) => size_of::<f64>() as u64,
        Value::String(s) => s.len() as u64,
        Value::Bytes(b) => b.len() as u64,
        Value::VecBool(v) => (v.len() * size_of::<bool>()) as u64,
        Value::VecI8(v) => (v.len() * size_of::<i8>()) as u64,
        Value::VecI16(v) => (v.len() * size_of::<i16>()) as u64,
        Value::VecI32(v) => (v.len() * size_of::<i32>()) as u64,
        Value::VecI64(v) => (v.len() * size_of::<i64>()) as u64,
        Value::VecU32(v) => (v.len() * size_of::<u32>()) as u64,
        Value::VecU64(v) => (v.len() * size_of::<u64>()) as u64,
        Value::VecF16(v) => (v.len() * size_of::<u16>()) as u64,
        Value::VecF32(v) => (v.len() * size_of::<f32>()) as u64,
        Value::VecF64(v) => (v.len() * size_of::<f64>()) as u64,
        Value::VecString(v) => v.iter().map(|s| s.len() as u64).sum(),
        Value::SparseF16 { indices, values } => {
            (indices.len() * size_of::<u32>() + values.len() * size_of::<u16>()) as u64
        }
        Value::SparseF32 { indices, values } => {
            (indices.len() * size_of::<u32>() + values.len() * size_of::<f32>()) as u64
        }
        Value::ArrayBinary(v) => v.iter().map(|b| b.len() as u64).sum(),
        Value::ArrayI32(v) => (v.len() * size_of::<i32>()) as u64,
        Value::ArrayI64(v) => (v.len() * size_of::<i64>()) as u64,
        Value::ArrayU32(v) => (v.len() * size_of::<u32>()) as u64,
        Value::ArrayU64(v) => (v.len() * size_of::<u64>()) as u64,
        Value::ArrayBool(v) => (v.len() * size_of::<bool>()) as u64,
        Value::ArrayF32(v) => (v.len() * size_of::<f32>()) as u64,
        Value::ArrayF64(v) => (v.len() * size_of::<f64>()) as u64,
        Value::ArrayString(v) => v.iter().map(|s| s.len() as u64).sum(),
    }
}

/// Assign default Flat/FlatSparse index params to vector fields that have none.
fn assign_default_index_params(mut schema: CollectionSchema) -> CollectionSchema {
    let default_flat = IndexParams::Flat(FlatIndexParams {
        metric: MetricType::InnerProduct,
        quantize: QuantizeType::Undefined,
        column_major: false,
    });
    let default_flat_binary = IndexParams::Flat(FlatIndexParams {
        metric: MetricType::Hamming,
        quantize: QuantizeType::Undefined,
        column_major: false,
    });
    let default_flat_sparse = IndexParams::FlatSparse(FlatIndexParams {
        metric: MetricType::InnerProduct,
        quantize: QuantizeType::Undefined,
        column_major: false,
    });
    for field in &mut schema.fields {
        if field.index_params.is_none() {
            if field.data_type.is_sparse() {
                field.index_params = Some(default_flat_sparse.clone());
            } else if field.data_type.is_vector() {
                if matches!(field.data_type, DataType::VectorBinary32 | DataType::VectorBinary64) {
                    field.index_params = Some(default_flat_binary.clone());
                } else {
                    field.index_params = Some(default_flat.clone());
                }
            }
        }
    }
    schema
}

/// Create a writing segment, using inverted index support if the schema requires it
fn make_writing_segment(
    id: u32,
    schema: &CollectionSchema,
    base_path: &Path,
    read_only: bool,
) -> ZResult<WritingSegment> {
    if read_only {
        return WritingSegment::new(id, schema.clone());
    }

    let has_invert = schema.fields.iter().any(|f| {
        f.index_params.as_ref()
            .map(|p| matches!(p, IndexParams::Invert(_)))
            .unwrap_or(false)
    });
    if has_invert {
        WritingSegment::new_with_invert(id, schema.clone(), base_path)
    } else {
        WritingSegment::new(id, schema.clone())
    }
}
