use std::collections::HashMap;
use std::fs;
use std::path::Path;
use std::sync::atomic::AtomicU64;
use std::sync::Arc;

use parking_lot::{Mutex, RwLock};

use finch_types::{
    CollectionOptions, CollectionSchema, DataType, FlatIndexParams, IndexParams, MetricType,
    QuantizeType, Status, ZResult,
};

use crate::collection_files::{
    acquire_file_lock, effective_forward_file_format, effective_forward_store_open_options,
    effective_index_enable_mmap, forward_path_for_segment, id_map_path_for_suffix, legacy_wal_path,
    wal_path_for_writing_segment,
};
use crate::delete_store::DeleteStore;
use crate::id_map::IdMap;
use crate::index::IndexBuilder;
use crate::segment::persisted::PersistedSegment;
use crate::segment::writing::InvertIndexMeta;
use crate::version::VersionManager;
use crate::wal::{Wal, WalOp};

use super::{make_writing_segment, Collection};

/// Validate collection path characters to reject unexpected inputs early.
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

    let trimmed = if s.starts_with('/') { &s[1..] } else { s };
    #[cfg(windows)]
    let trimmed = {
        let mut trimmed = trimmed;
        let bytes = trimmed.as_bytes();
        if bytes.len() >= 3
            && bytes[0].is_ascii_alphabetic()
            && bytes[1] == b':'
            && bytes[2] == b'/'
        {
            trimmed = &trimmed[3..];
        }
        trimmed
    };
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
            return Err(Status::invalid_argument(
                "cannot create a collection in read-only mode",
            ));
        }
        schema.validate()?;
        let schema = assign_default_index_params(schema);

        if path.exists() {
            return Err(Status::already_exists(format!(
                "collection already exists at {:?}",
                path
            )));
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
            return Err(Status::not_found(format!(
                "collection not found at {:?}",
                path
            )));
        }

        // Allow switching `read_only` at open time, but `enable_mmap`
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

        // Use the versioned id_map path recorded in the manifest. Suffix 0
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
            max_doc_id = Some(max_doc_id.map_or(seg_version.max_doc_id, |cur| {
                cur.max(seg_version.max_doc_id)
            }));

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
        let writing_seg_id = version
            .writing_segment_id
            .unwrap_or(version.next_segment_id);
        if options.read_only {
            let wal_path = wal_path_for_writing_segment(path, writing_seg_id);
            let legacy = legacy_wal_path(path);
            let recovery_wal_path = if wal_path.exists() {
                Some(wal_path)
            } else if legacy.exists() {
                Some(legacy)
            } else {
                None
            };
            if let Some(recovery_wal_path) = recovery_wal_path {
                let wal_entries = Wal::replay(&recovery_wal_path)?;
                if !wal_entries.is_empty() {
                    return Err(Status::io_error(format!(
                        "read-only open has pending WAL recovery from {:?}; open read-write once to recover",
                        recovery_wal_path
                    )));
                }
            }
        }
        let mut writing_segment =
            make_writing_segment(writing_seg_id, &version.schema, path, options.read_only)?;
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
            if id_map_missing && wal_entries.is_empty() && !version.persisted_segments.is_empty() {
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
                            tracing::warn!(
                                "could not update manifest delete_suffix after WAL replay: {}",
                                e
                            );
                        } else if old_suffix != new_suffix {
                            let _ = std::fs::remove_file(
                                path.join(format!("delete_{}.bitmap", old_suffix)),
                            );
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
                if matches!(
                    field.data_type,
                    DataType::VectorBinary32 | DataType::VectorBinary64
                ) {
                    field.index_params = Some(default_flat_binary.clone());
                } else {
                    field.index_params = Some(default_flat.clone());
                }
            }
        }
    }
    schema
}
