//! Collection: the top-level database object

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::fs;
use std::io::{BufWriter, Write, BufRead, BufReader};

use parking_lot::{Mutex, RwLock};
use rayon::prelude::*;
use serde::{Serialize, Deserialize};
use fs4::FileExt;

use finch_types::{
    AddColumnOptions, AlterColumnOptions, CollectionOptions, CollectionSchema, CollectionStats,
    CreateIndexOptions, DataType, Doc, FieldSchema, FlatIndexParams, GroupByVectorQuery, GroupResult,
    IndexParams, MetricType, Operator, OptimizeOptions, QuantizeType, Status, Value,
    VectorFieldStats, VectorQuery, ZResult,
};

use crate::id_map::RocksDbIdMap;
use crate::delete_store::DeleteStore;
use crate::segment::writing::WritingSegment;
use crate::segment::persisted::PersistedSegment;
use crate::segment::writing::InvertIndexMeta;
use crate::version::{PersistedSegmentVersion, Version, VersionManager};
use crate::index::IndexBuilder;
use crate::sqlengine::parser::{parse_filter, validate_filter_expr};
use crate::sqlengine::executor::DocFilterEvaluator;
use crate::ddl_expr::{bind_expression, parse_expression, BoundExpr};
use finch_storage::MmapForwardStore;

// ── WAL ───────────────────────────────────────────────────────────────────────

#[derive(Serialize, Deserialize, Debug)]
enum WalOp { Insert, Upsert, Update, Delete }

#[derive(Serialize, Deserialize, Debug)]
struct WalEntry {
    op: WalOp,
    doc_id: u64,
    /// When replacing an existing document (update/upsert), this is the prior
    /// doc_id that must be tombstoned in the delete bitmap. This differs from
    /// `WalOp::Delete`, which also removes the PK mapping.
    #[serde(default)]
    prev_doc_id: Option<u64>,
    pk: String,
    doc: Option<Doc>,
}

struct Wal {
    writer: BufWriter<fs::File>,
    path: PathBuf,
    flush_every_docs: u32,
    fsync_every_docs: u32,
    docs_since_flush: u32,
    docs_since_fsync: u32,
}

impl Wal {
    fn open(path: PathBuf, flush_every_docs: u32, fsync_every_docs: u32) -> ZResult<Self> {
        let file = fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(&path)
            .map_err(|e| Status::io_error(e.to_string()))?;
        Ok(Wal {
            writer: BufWriter::new(file),
            path,
            flush_every_docs,
            fsync_every_docs,
            docs_since_flush: 0,
            docs_since_fsync: 0,
        })
    }

    fn append(&mut self, entry: &WalEntry) -> ZResult<()> {
        let json = serde_json::to_string(entry)
            .map_err(|e| Status::io_error(e.to_string()))?;
        self.writer.write_all(json.as_bytes())
            .map_err(|e| Status::io_error(e.to_string()))?;
        self.writer.write_all(b"\n")
            .map_err(|e| Status::io_error(e.to_string()))?;
        self.docs_since_flush = self.docs_since_flush.saturating_add(1);
        self.docs_since_fsync = self.docs_since_fsync.saturating_add(1);

        if self.flush_every_docs > 0 && self.docs_since_flush >= self.flush_every_docs {
            self.writer
                .flush()
                .map_err(|e| Status::io_error(e.to_string()))?;
            self.docs_since_flush = 0;
        }

        if self.fsync_every_docs > 0 && self.docs_since_fsync >= self.fsync_every_docs {
            self.writer
                .flush()
                .map_err(|e| Status::io_error(e.to_string()))?;
            let _ = self.writer.get_ref().sync_data();
            self.docs_since_fsync = 0;
        }

        Ok(())
    }

    fn replay(path: &Path) -> ZResult<Vec<WalEntry>> {
        if !path.exists() { return Ok(Vec::new()); }
        let file = fs::File::open(path).map_err(|e| Status::io_error(e.to_string()))?;
        let reader = BufReader::new(file);
        let mut entries = Vec::new();
        for line in reader.lines() {
            let line = line.map_err(|e| Status::io_error(e.to_string()))?;
            if line.trim().is_empty() { continue; }
            match serde_json::from_str::<WalEntry>(&line) {
                Ok(entry) => entries.push(entry),
                Err(e) => tracing::warn!("skipping malformed WAL entry: {}", e),
            }
        }
        Ok(entries)
    }

    fn switch_to(&mut self, new_path: PathBuf) -> ZResult<PathBuf> {
        let _ = self.writer.flush();
        let _ = self.writer.get_ref().sync_data();

        let old = std::mem::replace(&mut self.path, new_path.clone());
        let file = fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(&new_path)
            .map_err(|e| Status::io_error(e.to_string()))?;
        self.writer = BufWriter::new(file);
        self.docs_since_flush = 0;
        self.docs_since_fsync = 0;
        Ok(old)
    }
}

fn wal_path_for_writing_segment(collection_path: &Path, writing_segment_id: u32) -> PathBuf {
    collection_path.join(format!("wal_{}.log", writing_segment_id))
}

fn legacy_wal_path(collection_path: &Path) -> PathBuf {
    collection_path.join("wal.log")
}

// ── Collection ────────────────────────────────────────────────────────────────

pub struct Collection {
    pub path: PathBuf,
    version_manager: VersionManager,
    writing_segment: Mutex<WritingSegment>,
    persisted_segments: RwLock<Vec<Arc<PersistedSegment>>>,
    id_map: Arc<RocksDbIdMap>,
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
        if options.read_only {
            return Err(Status::invalid_argument("cannot create a collection in read-only mode"));
        }
        schema.validate()?;
        let schema = assign_default_index_params(schema);

        if path.exists() {
            return Err(Status::already_exists(format!("collection already exists at {:?}", path)));
        }
        fs::create_dir_all(path).map_err(|e| Status::io_error(e.to_string()))?;

        let lock_file = acquire_file_lock(path, false)?;

        let id_map_path = path.join("id_map");
        let id_map = Arc::new(RocksDbIdMap::open(&id_map_path)?);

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
            writing_segment: Mutex::new(writing_segment),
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
        if !path.exists() {
            return Err(Status::not_found(format!("collection not found at {:?}", path)));
        }

        let lock_file = acquire_file_lock(path, options.read_only)?;

        let version_manager = VersionManager::load(path)?;
        let version = version_manager.current();

        // Use the versioned id_map path recorded in the manifest.  Suffix 0
        // always maps to the legacy "id_map" directory for backward compat.
        let id_map_path = id_map_path_for_suffix(path, version.id_map_suffix);
        let id_map = Arc::new(if options.read_only {
            RocksDbIdMap::open_read_only(&id_map_path)?
        } else {
            RocksDbIdMap::open(&id_map_path)?
        });

        let mut delete_store = DeleteStore::load(path, version.delete_suffix)?;

        // Load persisted segments
        let mut persisted_segments = Vec::new();
        let mut max_doc_id: Option<u64> = None;

        for seg_version in &version.persisted_segments {
            let seg_path = path.join(format!("seg_{}", seg_version.segment_id));
            let forward_path = seg_path.join("forward.arrow");

            if !forward_path.exists() {
                tracing::warn!("segment {} forward store missing, skipping", seg_version.segment_id);
                continue;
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
                if p.exists() {
                    invert_paths.insert(
                        field.name.clone(),
                        InvertIndexMeta {
                            path: p,
                            data_type: field.data_type,
                            params: params.clone(),
                        },
                    );
                }
            }
            let meta = WrittenSegmentMeta {
                segment_id: seg_version.segment_id,
                min_doc_id: seg_version.min_doc_id,
                max_doc_id: seg_version.max_doc_id,
                doc_count: seg_version.doc_count,
                forward_path,
                invert_paths,
            };

            let mut seg = PersistedSegment::open(&meta)?;
            max_doc_id = Some(max_doc_id.map_or(seg_version.max_doc_id, |cur| cur.max(seg_version.max_doc_id)));

            // Reload vector indexes
            for field_name in &seg_version.indexed_vector_fields {
                if let Some(field) = version.schema.get_field(field_name) {
                    if let Some(index_params) = &field.index_params {
                        let index_path = seg_path.join(format!("idx_{}", field_name));
                        if index_path.exists() {
                            match IndexBuilder::load_index(field_name, index_params, &index_path) {
                                Ok(idx) => { seg.add_vector_index(field_name.clone(), idx); }
                                Err(e) => tracing::warn!("failed to load index for {}: {}", field_name, e),
                            }
                        }
                    }
                }
            }

            persisted_segments.push(Arc::new(seg));
        }

        // Create writing segment. For read-only opens, keep it in-memory only
        // (no invert-index RocksDB handles) to avoid writer locks.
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
                        let mut updated = (*version_manager.current()).clone();
                        updated.delete_suffix = new_suffix;
                        if let Err(e) = version_manager.flush(&updated) {
                            tracing::warn!("could not update manifest delete_suffix after WAL replay: {}", e);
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
            writing_segment: Mutex::new(writing_segment),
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
                    other => {
                        doc.fields.insert(field.name.clone(), other);
                    }
                },
                DataType::VectorInt16 => match v {
                    Value::VecI16(items) => {
                        let out: Vec<f32> = items.into_iter().map(|x| x as f32).collect();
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
                    other => {
                        doc.fields.insert(field.name.clone(), other);
                    }
                },
                DataType::SparseFp16 | DataType::SparseFp32 => match v {
                    Value::SparseF16 { indices, values } => {
                        let out_vals: Vec<f32> = values.into_iter().map(|x| x.to_f32()).collect();
                        doc.fields.insert(
                            field.name.clone(),
                            Value::SparseF32 {
                                indices,
                                values: out_vals,
                            },
                        );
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

    pub fn insert(&self, docs: Vec<Doc>) -> ZResult<Vec<Status>> {
        self.check_not_readonly()?;
        if docs.len() > 1024 {
            return Err(Status::invalid_argument("Too many docs"));
        }
        let _guard = self.write_lock.lock();
        let version = self.cur_version();

        let mut results = Vec::with_capacity(docs.len());

        for mut doc in docs {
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

            let mut writing = self.writing_segment.lock();
            writing.insert(doc_id, doc)?;

            if self.should_rotate_writing(&writing, version.schema.max_doc_count_per_segment) {
                drop(writing);
                self.rotate_segment()?;
            }

            results.push(Status::ok());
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

            let mut writing = self.writing_segment.lock();
            writing.insert(doc_id, doc)?;
            if self.should_rotate_writing(&writing, max_docs_per_segment) {
                drop(writing);
                self.rotate_segment()?;
            }

            results.push(Status::ok());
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
            let delete_bitmap = self.delete_store.read().bitmap().clone();
            if delete_bitmap.contains(old_doc_id) {
                results.push(Status::not_found(format!("pk '{}' not found", doc.pk)));
                continue;
            }

            // Fetch existing doc and merge patch fields (zvec semantics).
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
            let mut writing = self.writing_segment.lock();
            writing.insert(new_doc_id, merged)?;
            if self.should_rotate_writing(&writing, max_docs_per_segment) {
                drop(writing);
                self.rotate_segment()?;
            }

            results.push(Status::ok());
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
                    results.push(Status::ok());
                }
            }
        }

        // Persist the updated delete bitmap and advance version delete_suffix.
        let new_suffix = delete_store.snapshot()?;
        drop(delete_store);
        let version = self.cur_version();
        let mut new_version = (*version).clone();
        new_version.delete_suffix = new_suffix;
        self.version_manager.flush(&new_version)?;

        Ok(results)
    }

    pub fn delete_by_filter(&self, filter_str: &str) -> ZResult<Status> {
        self.check_not_readonly()?;
        let filter = parse_filter(filter_str)?;
        validate_filter_expr(&filter, &self.cur_version().schema)?;
        let _guard = self.write_lock.lock();
        let mut delete_store = self.delete_store.write();
        let delete_bitmap = delete_store.bitmap().clone();

        // Compute deletions first, then append WAL, then mutate state. This
        // avoids applying deletes that can't be made durable.
        let mut to_delete: HashMap<u64, String> = HashMap::new();
        let mut writing_doc_ids = roaring::RoaringTreemap::new();

        // Scan writing segment.
        {
            let writing = self.writing_segment.lock();
            let matched = writing.scan_filter(&filter, &delete_bitmap);
            for (doc_id, doc) in matched {
                writing_doc_ids.insert(doc_id);
                to_delete.insert(doc_id, doc.pk.clone());
            }
        }

        // Scan persisted segments.
        {
            let segs = self.persisted_segments.read();
            for seg in segs.iter() {
                let ids: Vec<u64> = (seg.min_doc_id..=seg.max_doc_id).collect();
                if let Ok(docs) = seg.fetch_docs(&ids) {
                    for (doc_id, maybe_doc) in ids.iter().zip(docs.iter()) {
                        if delete_bitmap.contains(*doc_id) {
                            continue;
                        }
                        // If a doc_id exists in the writing segment, that version
                        // is considered authoritative for filter evaluation.
                        if writing_doc_ids.contains(*doc_id) {
                            continue;
                        }
                        let Some(doc) = maybe_doc else { continue; };
                        if DocFilterEvaluator::passes(&filter, doc, Some(&delete_bitmap)) {
                            to_delete.entry(*doc_id).or_insert_with(|| doc.pk.clone());
                        }
                    }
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
        let mut new_version = (*version).clone();
        new_version.delete_suffix = new_suffix;
        self.version_manager.flush(&new_version)?;

        Ok(Status::ok())
    }

    // ── DQL ───────────────────────────────────────────────────────────────────

    pub fn query(&self, query: VectorQuery) -> ZResult<Vec<Arc<Doc>>> {
        use crate::segment::persisted::compute_distance;
        use crate::segment::persisted::{compute_hamming_u32, compute_hamming_u64};
        use finch_core::algorithm::flat_sparse::SparseVector;

        const MAX_QUERY_TOPK: usize = 1024;
        const MAX_OUTPUT_FIELDS: usize = 1024;
        const MAX_SPARSE_DIM: usize = 4096;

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

        let filter_expr = query.filter.as_deref().map(parse_filter).transpose()?;
        let version = self.cur_version();
        if let Some(expr) = filter_expr.as_ref() {
            validate_filter_expr(expr, &version.schema)?;
        }
        let delete_bitmap = Arc::new(self.delete_store.read().bitmap().clone());

        let topk = query.topk;
        let field = &query.field_name;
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
                .unwrap_or(finch_types::MetricType::L2)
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
        let maybe_query_pool = Self::build_thread_pool(query.query_params.concurrency)?;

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
                for id in ids {
                    let Some(doc) = docs.get(&id) else { continue; };
                    if let Some(expr) = &filter_expr {
                        if !DocFilterEvaluator::passes(expr, doc, Some(&delete_bitmap)) {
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
                let segment_results: Vec<ZResult<Vec<(u64, f32)>>> = if let Some(pool) = &maybe_query_pool {
                    pool.install(|| {
                        segs.par_iter().map(|seg| {
                            seg.search_sparse_vectors(
                                field, q_sparse_ref, segment_topk, ef_or_nprobe,
                                is_linear,
                                delete_bitmap.clone(),
                                filter_expr.as_ref(),
                            )
                        }).collect()
                    })
                } else {
                    segs.par_iter().map(|seg| {
                        seg.search_sparse_vectors(
                            field, q_sparse_ref, segment_topk, ef_or_nprobe,
                            is_linear,
                            delete_bitmap.clone(),
                            filter_expr.as_ref(),
                        )
                    }).collect()
                };
                for res in segment_results {
                    all_results.extend(res?);
                }
            }

            // Writing segment (in-memory flat stores)
            {
                let writing = self.writing_segment.lock();
                all_results.extend(writing.search_sparse_vectors(
                    field,
                    &q_sparse,
                    segment_topk,
                    &delete_bitmap,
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
                    let segment_results: Vec<ZResult<Vec<(u64, f32)>>> = if let Some(pool) = &maybe_query_pool {
                        pool.install(|| {
                            segs.par_iter().map(|seg| {
                                seg.search_binary_vectors_u32(
                                    field,
                                    q_vec,
                                    segment_topk,
                                    is_linear,
                                    delete_bitmap.clone(),
                                    filter_expr.as_ref(),
                                )
                            }).collect()
                        })
                    } else {
                        segs.par_iter().map(|seg| {
                            seg.search_binary_vectors_u32(
                                field,
                                q_vec,
                                segment_topk,
                                is_linear,
                                delete_bitmap.clone(),
                                filter_expr.as_ref(),
                            )
                        }).collect()
                    };
                    for res in segment_results {
                        all_results.extend(res?);
                    }
                }

                // Writing segment (in-memory flat stores)
                {
                    let writing = self.writing_segment.lock();
                    all_results.extend(writing.search_binary_u32(
                        field,
                        q_vec,
                        segment_topk,
                        &delete_bitmap,
                        filter_expr.as_ref(),
                    )?);
                }
            } else if is_binary64 {
                let q_vec = &query.query_vector_u64;

                // Persisted segments
                {
                    let segs = self.persisted_segments.read();
                    let segment_results: Vec<ZResult<Vec<(u64, f32)>>> = if let Some(pool) = &maybe_query_pool {
                        pool.install(|| {
                            segs.par_iter().map(|seg| {
                                seg.search_binary_vectors_u64(
                                    field,
                                    q_vec,
                                    segment_topk,
                                    is_linear,
                                    delete_bitmap.clone(),
                                    filter_expr.as_ref(),
                                )
                            }).collect()
                        })
                    } else {
                        segs.par_iter().map(|seg| {
                            seg.search_binary_vectors_u64(
                                field,
                                q_vec,
                                segment_topk,
                                is_linear,
                                delete_bitmap.clone(),
                                filter_expr.as_ref(),
                            )
                        }).collect()
                    };
                    for res in segment_results {
                        all_results.extend(res?);
                    }
                }

                // Writing segment (in-memory flat stores)
                {
                    let writing = self.writing_segment.lock();
                    all_results.extend(writing.search_binary_u64(
                        field,
                        q_vec,
                        segment_topk,
                        &delete_bitmap,
                        filter_expr.as_ref(),
                    )?);
                }
            } else {
                let q_vec = &query.query_vector;

                // Persisted segments
                {
                    let segs = self.persisted_segments.read();
                    let segment_results: Vec<ZResult<Vec<(u64, f32)>>> = if let Some(pool) = &maybe_query_pool {
                        pool.install(|| {
                            segs.par_iter().map(|seg| {
                                seg.search_vectors(
                                    field, q_vec, segment_topk, ef_or_nprobe,
                                    is_linear,
                                    delete_bitmap.clone(),
                                    filter_expr.as_ref(),
                                    metric,
                                )
                            }).collect()
                        })
                    } else {
                        segs.par_iter().map(|seg| {
                            seg.search_vectors(
                                field, q_vec, segment_topk, ef_or_nprobe,
                                is_linear,
                                delete_bitmap.clone(),
                                filter_expr.as_ref(),
                                metric,
                            )
                        }).collect()
                    };
                    for res in segment_results {
                        all_results.extend(res?);
                    }
                }

                // Writing segment (in-memory flat stores)
                {
                    let writing = self.writing_segment.lock();
                    all_results.extend(writing.search_dense_vectors(
                        field,
                        q_vec,
                        segment_topk,
                        &delete_bitmap,
                        filter_expr.as_ref(),
                    )?);
                }
            }
        }

        // Global topk merge
        all_results.sort_by(|a, b| a.1.partial_cmp(&b.1).unwrap_or(std::cmp::Ordering::Equal));
        if use_refiner && !all_results.is_empty() {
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
                let writing = self.writing_segment.lock();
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
        }

        if let Some(r) = radius {
            all_results.retain(|(_, d)| *d <= r);
        }
        all_results.truncate(topk);

        // Internal searchers use a "distance-like" score where smaller is better.
        // zvec's public API expects inner-product scores to be positive similarity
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
                doc.fields.retain(|k, _| output_fields.contains(k));
            }
        }

        Ok(output.into_iter().map(Arc::new).collect())
    }

    /// Group-by vector query: returns groups of nearest neighbors, one group per distinct value
    pub fn group_by_query(&self, query: GroupByVectorQuery) -> ZResult<Vec<GroupResult>> {
        let group_by_field = query.group_by_field.clone();
        let group_count = query.group_count;
        let group_topk = query.group_topk;

        if group_count == 0 || group_topk == 0 {
            return Ok(Vec::new());
        }

        // Expand topk to get enough candidates for grouping
        let expanded_topk = group_count
            .saturating_mul(group_topk)
            .saturating_mul(2)
            .max(query.base.topk);
        let mut base_query = query.base;
        base_query.topk = expanded_topk;

        let results = self.query(base_query)?;

        // Group results by field value, preserving the ranked order of the
        // nearest-neighbor results:
        // - groups are ordered by the first (best) document that appears for
        //   that group
        // - documents within a group are ordered by score
        let mut groups: HashMap<String, (Value, Vec<Doc>)> = HashMap::new();
        let mut order: Vec<String> = Vec::new();

        for doc in results.into_iter() {
            let group_val = doc.fields.get(&group_by_field).cloned().unwrap_or(Value::Null);
            let key = format!("{:?}", &group_val);

            if !groups.contains_key(&key) {
                if order.len() >= group_count {
                    continue;
                }
                order.push(key.clone());
                groups.insert(key.clone(), (group_val, Vec::new()));
            }

            let Some((_, docs)) = groups.get_mut(&key) else { continue; };
            if docs.len() < group_topk {
                docs.push((*doc).clone());
            }

            if order.len() == group_count && order.iter().all(|k| groups.get(k).map(|(_, d)| d.len()).unwrap_or(0) >= group_topk) {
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
            let writing = self.writing_segment.lock();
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
            let writing = self.writing_segment.lock();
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

    /// Internal index-build helper; caller must already hold `write_lock`.
    fn create_index_locked(
        &self,
        field: &str,
        params: IndexParams,
        concurrency: Option<usize>,
    ) -> ZResult<()> {
        let is_invert = matches!(params, IndexParams::Invert(_));
        self.flush_writing_segment_locked()?;

        let segs = self.persisted_segments.read().clone();
        let maybe_pool = Self::build_thread_pool(concurrency)?;

        match &params {
            IndexParams::Invert(inv_params) => {
                let version = self.cur_version();
                let field_schema = version.schema.get_field(field).ok_or_else(|| {
                    Status::not_found(format!("field '{}' not found", field))
                })?;

                let jobs: Vec<(Arc<PersistedSegment>, PathBuf)> = segs
                    .iter()
                    .map(|seg| {
                        let seg_path = self.path.join(format!("seg_{}", seg.id));
                        let idx_path = seg_path.join(format!("{}_invert", field));
                        (seg.clone(), idx_path)
                    })
                    .collect();

                let built: Vec<ZResult<()>> = if let Some(pool) = &maybe_pool {
                    pool.install(|| {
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
                                    let Some(val) = doc.fields.get(field) else { continue; };
                                    if val.is_null() { continue; }
                                    idx.insert(doc_id, val)?;
                                }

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
                    })
                } else {
                    jobs.iter()
                        .map(|(seg, idx_path)| {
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
                                let Some(val) = doc.fields.get(field) else { continue; };
                                if val.is_null() { continue; }
                                idx.insert(doc_id, val)?;
                            }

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
                };
                for r in built {
                    r?;
                }
            }
            _ => {
                let build_results: Vec<ZResult<Option<crate::segment::persisted::VectorIndex>>> =
                    if let Some(pool) = &maybe_pool {
                        pool.install(|| {
                            segs.par_iter()
                                .map(|seg| {
                                    let index_path = self.path.join(format!("seg_{}/idx_{}", seg.id, field));
                                    IndexBuilder::build_from_persisted(seg, field, &params, &index_path)?;
                                    Ok(IndexBuilder::load_index(field, &params, &index_path).ok())
                                })
                                .collect()
                        })
                    } else {
                        segs.iter()
                            .map(|seg| {
                                let index_path = self.path.join(format!("seg_{}/idx_{}", seg.id, field));
                                IndexBuilder::build_from_persisted(seg, field, &params, &index_path)?;
                                Ok(IndexBuilder::load_index(field, &params, &index_path).ok())
                            })
                            .collect()
                    };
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

        // Ensure the active writing segment uses the updated schema (zvec parity).
        self.refresh_writing_segment_schema_locked(&new_version.schema)?;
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
            .ok_or_else(|| Status::not_found(format!("field '{}' not found", field)))?;

        // Skip rebuild if already indexed and caller did not request it.
        if !options.rebuild && existing_field.index_params.is_some() {
            return Ok(());
        }

        let cfg = crate::config::global_config();
        let concurrency = options
            .concurrency
            .or(Some(cfg.optimize_thread_count as usize));
        self.create_index_locked(field, params, concurrency)
    }

    /// Remove the vector index for a field.
    pub fn drop_index(&self, field: &str) -> ZResult<()> {
        self.check_not_readonly()?;
        let _guard = self.write_lock.lock();
        let version = self.cur_version();

        let existing_field = version.schema.get_field(field)
            .ok_or_else(|| Status::not_found(format!("field '{}' not found", field)))?;

        if existing_field.index_params.is_none() {
            return Ok(());
        }

        let is_invert = matches!(existing_field.index_params.as_ref(), Some(IndexParams::Invert(_)));

        // Flush writing segment so all data is in persisted segments.
        self.flush_writing_segment_locked()?;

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

        // Ensure the active writing segment uses the updated schema (zvec parity).
        self.refresh_writing_segment_schema_locked(&new_version.schema)?;

        // For invert, also remove the old RocksDB directory after handles are closed.
        if is_invert {
            let writing_id = self.writing_segment.lock().id;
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
    /// zvec parity: `expression` is supported for numeric scalar fields and is evaluated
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
            let tmp_path = forward_path.with_extension("arrow.tmp");

            let in_file = std::fs::File::open(forward_path)
                .map_err(|e| Status::io_error(e.to_string()))?;
            let reader = FileReader::try_new(in_file, None)
                .map_err(|e| Status::io_error(e.to_string()))?;

            let out_schema = finch_storage::ipc_schema_for_collection(new_schema);
            let out_file = std::fs::File::create(&tmp_path)
                .map_err(|e| Status::io_error(e.to_string()))?;
            let mut writer = FileWriter::try_new(out_file, &out_schema)
                .map_err(|e| Status::io_error(e.to_string()))?;

            let expr = expression
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(parse_expression)
                .transpose()?;

            let mut bound: Option<BoundExpr> = None;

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

            std::fs::rename(&tmp_path, forward_path)
                .map_err(|e| Status::io_error(e.to_string()))?;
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
            return Err(Status::already_exists(format!("field '{}' already exists", field.name)));
        }

        let mut new_schema = version.schema.clone();
        new_schema.fields.push(field.clone());
        new_schema.validate()?;

        // Backfill persisted segments by rewriting forward stores.
        {
            let segs = self.persisted_segments.read().clone();
            for seg in &segs {
                let seg_path = self.path.join(format!("seg_{}", seg.id));
                let forward_path = seg_path.join("forward.arrow");
                if !forward_path.exists() {
                    continue;
                }
                rewrite_forward_add_numeric_column(&forward_path, &new_schema, &field, expression)?;
                let reopened = Arc::new(MmapForwardStore::open(&forward_path)?);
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
                let cfg = crate::config::global_config();
                let concurrency = options
                    .concurrency
                    .or(Some(cfg.optimize_thread_count as usize));
                self.create_index_locked(&field_name, params, concurrency)?;
            }
        }

        Ok(())
    }

    /// Remove a field from the schema (existing data in segments is orphaned but not deleted)
    pub fn drop_column(&self, field_name: &str) -> ZResult<()> {
        self.check_not_readonly()?;
        let _guard = self.write_lock.lock();
        let version = self.cur_version();

        if !version.schema.has_field(field_name) {
            return Err(Status::not_found(format!("field '{}' not found", field_name)));
        }

        // Ensure any buffered writes become durable under the old schema before
        // updating the schema (zvec parity).
        self.flush_writing_segment_locked()?;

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

    /// Rename a field (optionally) and/or update its index params
    pub fn alter_column(
        &self,
        field_name: &str,
        rename_to: Option<&str>,
        options: AlterColumnOptions,
    ) -> ZResult<()> {
        self.check_not_readonly()?;
        let _guard = self.write_lock.lock();
        // Ensure any buffered writes become durable under the old schema before
        // updating the schema (zvec parity).
        self.flush_writing_segment_locked()?;
        let version = self.cur_version();

        if !version.schema.has_field(field_name) {
            return Err(Status::not_found(format!("field '{}' not found", field_name)));
        }

        let mut new_schema = version.schema.clone();
        if let Some(new_name) = rename_to {
            if new_schema.has_field(new_name) {
                return Err(Status::already_exists(format!("field '{}' already exists", new_name)));
            }
            if let Some(f) = new_schema.get_field_mut(field_name) {
                f.name = new_name.to_string();
            }
        }
        let mut new_version = (*version).clone();
        new_version.schema = new_schema;
        if let Some(new_name) = rename_to {
            for seg in &mut new_version.persisted_segments {
                for f in &mut seg.indexed_vector_fields {
                    if f == field_name { *f = new_name.to_string(); }
                }
            }
        }
        self.version_manager.flush(&new_version)?;
        self.refresh_writing_segment_schema_locked(&new_version.schema)?;

        // Rebuild the index for the (possibly renamed) field when requested.
        if options.rebuild_index {
            let target = rename_to.unwrap_or(field_name);
            let params = self.cur_version().schema.get_field(target)
                .and_then(|f| f.index_params.clone());
            if let Some(params) = params {
                let cfg = crate::config::global_config();
                let concurrency = options
                    .concurrency
                    .or(Some(cfg.optimize_thread_count as usize));
                self.create_index_locked(target, params, concurrency)?;
            }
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
        let meta = {
            let writing = self.writing_segment.lock();
            if writing.doc_count() == 0 {
                return Ok(());
            }
            writing.dump(&self.path)?
        };

        let mut seg = PersistedSegment::open(&meta)?;

        let version = self.cur_version();

        // Snapshot delete bitmap before truncating WAL. This guarantees that
        // any tombstones (update/upsert replacements) become durable even if
        // they weren't explicitly flushed via `delete()` calls.
        let new_delete_suffix = self.delete_store.write().snapshot()?;

        // Auto-build vector indexes declared in the schema for this newly flushed segment,
        // keeping indexes current on flush.
        let mut indexed_fields: Vec<String> = Vec::new();
        for field in &version.schema.fields {
            if let Some(params) = &field.index_params {
                if matches!(params, IndexParams::Invert(_)) { continue; }
                let index_path = self.path.join(
                    format!("seg_{}/idx_{}", meta.segment_id, field.name)
                );
                if IndexBuilder::build_from_persisted(&seg, &field.name, params, &index_path).is_ok() {
                    if let Ok(idx) = IndexBuilder::load_index(&field.name, params, &index_path) {
                        seg.add_vector_index(field.name.clone(), idx);
                        indexed_fields.push(field.name.clone());
                    }
                }
            }
        }

        let seg = Arc::new(seg);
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

        // Create the next writing segment up-front so manifest and in-memory state
        // advance together if all steps succeed.
        let new_writing = make_writing_segment(new_seg_id, &version.schema, &self.path, false)?;

        // Snapshot the id_map to a versioned checkpoint before committing the
        // manifest.
        let new_id_map_suffix = version.id_map_suffix + 1;
        let new_id_map_path = id_map_path_for_suffix(&self.path, new_id_map_suffix);
        self.id_map.create_snapshot(&new_id_map_path)?;
        new_version.id_map_suffix = new_id_map_suffix;

        self.version_manager.flush(&new_version)?;
        self.persisted_segments.write().push(seg);

        *self.writing_segment.lock() = new_writing;

        // Switch to a fresh WAL for the new writing segment id. Old WAL files
        // are never replayed again once the manifest advances (zvec parity).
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
    /// correctly populate forward/invert stores (zvec parity).
    fn refresh_writing_segment_schema_locked(&self, schema: &CollectionSchema) -> ZResult<()> {
        let writing_id = self.writing_segment.lock().id;
        let new_writing = make_writing_segment(writing_id, schema, &self.path, false)?;
        *self.writing_segment.lock() = new_writing;
        Ok(())
    }

    /// Merge all persisted segments into one, removing deleted docs and rebuilding indexes
    pub fn optimize(&self, options: OptimizeOptions) -> ZResult<()> {
        self.check_not_readonly()?;
        let _guard = self.write_lock.lock();

        // First flush writing segment
        self.flush_writing_segment_locked()?;

        let segs = self.persisted_segments.read().clone();
        if segs.len() < 2 {
            return Ok(()); // Nothing to merge
        }

        // If the caller set a max_segments budget, skip if we're already within it.
        if let Some(max) = options.max_segments {
            if segs.len() <= max {
                return Ok(());
            }
        }

        let version = self.cur_version();
        let delete_bitmap = Arc::new(self.delete_store.read().bitmap().clone());
        let cfg = crate::config::global_config();
        let concurrency = options
            .concurrency
            .or(Some(cfg.optimize_thread_count as usize));
        let maybe_pool = Self::build_thread_pool(concurrency)?;

        // Collect all live docs from all segments.
        let collected: Vec<ZResult<Vec<(u64, Doc)>>> = if let Some(pool) = &maybe_pool {
            pool.install(|| {
                segs.par_iter()
                    .map(|seg| {
                        let ids: Vec<u64> = (seg.min_doc_id..=seg.max_doc_id).collect();
                        let docs = seg.fetch_docs(&ids)?;
                        let mut pairs = Vec::new();
                        for (id, maybe_doc) in ids.iter().zip(docs.iter()) {
                            if !delete_bitmap.contains(*id) {
                                if let Some(doc) = maybe_doc {
                                    pairs.push((*id, doc.clone()));
                                }
                            }
                        }
                        Ok(pairs)
                    })
                    .collect()
            })
        } else {
            segs.iter()
                .map(|seg| {
                    let ids: Vec<u64> = (seg.min_doc_id..=seg.max_doc_id).collect();
                    let docs = seg.fetch_docs(&ids)?;
                    let mut pairs = Vec::new();
                    for (id, maybe_doc) in ids.iter().zip(docs.iter()) {
                        if !delete_bitmap.contains(*id) {
                            if let Some(doc) = maybe_doc {
                                pairs.push((*id, doc.clone()));
                            }
                        }
                    }
                    Ok(pairs)
                })
                .collect()
        };

        let mut all_pairs: Vec<(u64, Doc)> = Vec::new();
        for pairs in collected {
            all_pairs.extend(pairs?);
        }
        if all_pairs.is_empty() {
            return Ok(());
        }
        all_pairs.sort_unstable_by_key(|(doc_id, _)| *doc_id);

        let chunks = split_docs_by_target_size(
            all_pairs,
            options.target_segment_size,
        );

        let indexed_field_params: Vec<(String, IndexParams)> = version
            .schema
            .indexed_vector_fields()
            .filter_map(|f| f.index_params.clone().map(|p| (f.name.clone(), p)))
            .collect();
        let indexed_fields: Vec<String> = indexed_field_params.iter().map(|(n, _)| n.clone()).collect();

        // Avoid reusing the currently-open writing segment id. Reusing it causes
        // RocksDB invert-index lock conflicts during optimize.
        let active_writing_seg_id = self.writing_segment.lock().id;
        let base_seg_id = version
            .next_segment_id
            .max(active_writing_seg_id.saturating_add(1));
        let path = self.path.clone();
        let schema = version.schema.clone();

        let jobs: Vec<(u32, Vec<(u64, Doc)>)> = chunks
            .into_iter()
            .enumerate()
            .map(|(i, docs)| (base_seg_id + i as u32, docs))
            .collect();

        let built: Vec<ZResult<(Arc<PersistedSegment>, PersistedSegmentVersion)>> = if let Some(pool) = &maybe_pool {
            pool.install(|| {
                jobs.into_par_iter()
                    .map(|(seg_id, docs)| {
                        let mut writing = make_writing_segment(seg_id, &schema, &path, false)?;
                        for (doc_id, doc) in &docs {
                            writing.insert(*doc_id, doc.clone())?;
                        }
                        let meta = writing.dump(&path)?;
                        let mut seg = PersistedSegment::open(&meta)?;

                        for (field_name, params) in &indexed_field_params {
                            let index_path = path.join(format!("seg_{}/idx_{}", seg_id, field_name));
                            if IndexBuilder::build_from_persisted(&seg, field_name, params, &index_path).is_ok() {
                                if let Ok(idx) = IndexBuilder::load_index(field_name, params, &index_path) {
                                    seg.add_vector_index(field_name.clone(), idx);
                                }
                            }
                        }

                        Ok((
                            Arc::new(seg),
                            PersistedSegmentVersion {
                                segment_id: seg_id,
                                min_doc_id: meta.min_doc_id,
                                max_doc_id: meta.max_doc_id,
                                doc_count: meta.doc_count,
                                indexed_vector_fields: indexed_fields.clone(),
                            },
                        ))
                    })
                    .collect()
            })
        } else {
            jobs.into_iter()
                .map(|(seg_id, docs)| {
                    let mut writing = make_writing_segment(seg_id, &schema, &path, false)?;
                    for (doc_id, doc) in &docs {
                        writing.insert(*doc_id, doc.clone())?;
                    }
                    let meta = writing.dump(&path)?;
                    let mut seg = PersistedSegment::open(&meta)?;

                    for (field_name, params) in &indexed_field_params {
                        let index_path = path.join(format!("seg_{}/idx_{}", seg_id, field_name));
                        if IndexBuilder::build_from_persisted(&seg, field_name, params, &index_path).is_ok() {
                            if let Ok(idx) = IndexBuilder::load_index(field_name, params, &index_path) {
                                seg.add_vector_index(field_name.clone(), idx);
                            }
                        }
                    }

                    Ok((
                        Arc::new(seg),
                        PersistedSegmentVersion {
                            segment_id: seg_id,
                            min_doc_id: meta.min_doc_id,
                            max_doc_id: meta.max_doc_id,
                            doc_count: meta.doc_count,
                            indexed_vector_fields: indexed_fields.clone(),
                        },
                    ))
                })
                .collect()
        };

        let mut new_segs: Vec<Arc<PersistedSegment>> = Vec::new();
        let mut new_seg_versions: Vec<PersistedSegmentVersion> = Vec::new();
        for item in built {
            let (seg, ver) = item?;
            new_segs.push(seg);
            new_seg_versions.push(ver);
        }
        new_segs.sort_unstable_by_key(|s| s.id);
        new_seg_versions.sort_unstable_by_key(|s| s.segment_id);

        let old_seg_ids: Vec<u32> = segs.iter().map(|s| s.id).collect();

        let mut new_version = (*version).clone();
        new_version.persisted_segments.retain(|s| !old_seg_ids.contains(&s.segment_id));
        new_version.persisted_segments.extend(new_seg_versions);
        new_version.next_segment_id = base_seg_id + new_segs.len() as u32;
        new_version.writing_segment_id = Some(active_writing_seg_id);

        // Snapshot id_map to a versioned checkpoint before committing manifest.
        let new_id_map_suffix = version.id_map_suffix + 1;
        let new_id_map_path = id_map_path_for_suffix(&self.path, new_id_map_suffix);
        self.id_map.create_snapshot(&new_id_map_path)?;
        new_version.id_map_suffix = new_id_map_suffix;

        self.version_manager.flush(&new_version)?;
        *self.persisted_segments.write() = new_segs;

        // Remove old segment directories
        for seg in &segs {
            let _ = std::fs::remove_dir_all(self.path.join(format!("seg_{}", seg.id)));
        }

        Ok(())
    }

    pub fn stats(&self) -> ZResult<CollectionStats> {
        let version = self.cur_version();
        let delete_bitmap = self.delete_store.read().bitmap().clone();

        fn count_deletes_in_range(
            bm: &roaring::RoaringTreemap,
            min_doc_id: u64,
            max_doc_id: u64,
        ) -> u64 {
            if min_doc_id > max_doc_id {
                return 0;
            }
            bm.iter()
                .skip_while(|&x| x < min_doc_id)
                .take_while(|&x| x <= max_doc_id)
                .count() as u64
        }

        // Live doc counts per persisted segment (used to weight index completeness).
        let persisted_live_counts: Vec<(u32, u64)> = version
            .persisted_segments
            .iter()
            .map(|s| {
                let del = count_deletes_in_range(&delete_bitmap, s.min_doc_id, s.max_doc_id);
                let live = s.doc_count.saturating_sub(del);
                (s.segment_id, live)
            })
            .collect();

        // Live docs in writing segment.
        let writing = self.writing_segment.lock();
        let writing_doc_count = writing.doc_count();
        let writing_min = writing.min_doc_id.load(Ordering::Relaxed);
        let writing_max = writing.max_doc_id.load(Ordering::Relaxed);
        let writing_del = if writing_doc_count == 0 || writing_min == u64::MAX {
            0
        } else {
            count_deletes_in_range(&delete_bitmap, writing_min, writing_max)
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
        drop(self.writing_segment);
        drop(self.persisted_segments);
        drop(self.id_map);
        drop(self.delete_store);
        fs::remove_dir_all(&self.path).map_err(|e| Status::io_error(e.to_string()))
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

fn split_docs_by_target_size(
    docs: Vec<(u64, Doc)>,
    target_segment_size: Option<u64>,
) -> Vec<Vec<(u64, Doc)>> {
    let target = match target_segment_size {
        Some(v) if v > 0 => v,
        _ => return vec![docs],
    };

    let mut chunks: Vec<Vec<(u64, Doc)>> = Vec::new();
    let mut current: Vec<(u64, Doc)> = Vec::new();
    let mut current_bytes = 0u64;

    for (doc_id, doc) in docs {
        let doc_bytes = approx_doc_bytes(&doc).max(1);
        if !current.is_empty() && current_bytes.saturating_add(doc_bytes) > target {
            chunks.push(current);
            current = Vec::new();
            current_bytes = 0;
        }
        current_bytes = current_bytes.saturating_add(doc_bytes);
        current.push((doc_id, doc));
    }
    if !current.is_empty() {
        chunks.push(current);
    }

    chunks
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
