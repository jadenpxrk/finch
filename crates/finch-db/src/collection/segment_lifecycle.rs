use std::fs;
use std::sync::Arc;

use finch_types::{CollectionSchema, IndexParams, Status, ZResult};

use crate::collection_files::{
    cleanup_old_id_map_checkpoints, effective_forward_file_format, effective_index_enable_mmap,
    id_map_path_for_suffix, wal_path_for_writing_segment,
};
use crate::index::IndexBuilder;
use crate::segment::persisted::PersistedSegment;
use crate::segment::writing::WritingSegment;
use crate::version::PersistedSegmentVersion;

use super::{make_writing_segment, Collection};

impl Collection {
    /// Force flush the writing segment to disk
    pub fn flush(&self) -> ZResult<()> {
        self.check_not_readonly()?;
        let _guard = self.write_lock.lock();
        self.flush_writing_segment_locked()
    }

    pub(super) fn flush_writing_segment_locked(&self) -> ZResult<()> {
        let (meta, indexed_fields) = {
            let writing = self.writing_segment.write();
            if writing.doc_count() == 0 {
                return Ok(());
            }
            // Flush Durability::None redb writes to disk before persisting.
            writing.sync_invert_indexes()?;
            let meta = writing.dump(&self.path, effective_forward_file_format(&self.options))?;

            // Build vector indexes directly from in-memory writing segment (same
            // pattern as compaction). This avoids a full disk round-trip when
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
                    // Skip HNSW during flush - it's expensive and likely to be
                    // rebuilt during optimize's compaction when multiple segments
                    // are merged. Only build cheap index types (Flat, etc.).
                    if matches!(params, IndexParams::Hnsw(_) | IndexParams::HnswSparse(_)) {
                        continue;
                    }
                    let index_path = seg_dir.join(format!("idx_{}", field_name));
                    if !index_path.exists() {
                        if IndexBuilder::build_from_writing(
                            &*writing,
                            field_name,
                            params,
                            &index_path,
                        )
                        .is_ok()
                        {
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
        // Segment metadata is marked indexed only after load succeeds.
        let mut loaded_indexed_fields = Vec::new();
        for field_name in &indexed_fields {
            if let Some(field) = version.schema.get_field(field_name) {
                if let Some(index_params) = &field.index_params {
                    let index_path = self
                        .path
                        .join(format!("seg_{}/idx_{}", meta.segment_id, field_name));
                    let idx = IndexBuilder::load_index(
                        field_name,
                        index_params,
                        &index_path,
                        index_enable_mmap,
                    )?;
                    seg.add_vector_index(field_name.clone(), idx);
                    loaded_indexed_fields.push(field_name.clone());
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

        new_version
            .persisted_segments
            .push(PersistedSegmentVersion {
                segment_id: meta.segment_id,
                min_doc_id: meta.min_doc_id,
                max_doc_id: meta.max_doc_id,
                doc_count: meta.doc_count,
                indexed_vector_fields: loaded_indexed_fields,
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

        // Avoid having multiple writable invert indexes open on the same file
        // at once (old writing segment + new writing segment). Drop the current
        // writing segment's invert handles before opening the next one.
        self.writing_segment.write().drop_invert_indexes();

        let new_writing = match make_writing_segment(new_seg_id, &version.schema, &self.path, false)
        {
            Ok(w) => w,
            Err(e) => {
                // Best-effort rollback: attempt to re-open invert handles so the
                // collection remains usable for subsequent writes.
                let _ = self
                    .writing_segment
                    .write()
                    .reopen_invert_indexes(&self.path);
                return Err(e);
            }
        };

        if let Err(e) = self.version_manager.flush(&new_version) {
            drop(new_writing);
            let _ = self
                .writing_segment
                .write()
                .reopen_invert_indexes(&self.path);
            return Err(e);
        }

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
            let _ = std::fs::remove_file(
                self.path
                    .join(format!("delete_{}.bitmap", old_delete_suffix)),
            );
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

    pub(super) fn rotate_segment(&self) -> ZResult<()> {
        self.flush_writing_segment_locked()
    }

    pub(super) fn should_rotate_writing(
        &self,
        writing: &WritingSegment,
        max_docs_per_segment: u64,
    ) -> bool {
        if writing.doc_count() >= max_docs_per_segment {
            return true;
        }
        writing.forward_store.approx_bytes() >= self.options.max_buffer_size as usize
    }

    pub(super) fn build_thread_pool(
        concurrency: Option<usize>,
    ) -> ZResult<Option<rayon::ThreadPool>> {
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
    pub(super) fn refresh_writing_segment_schema_locked(
        &self,
        schema: &CollectionSchema,
    ) -> ZResult<()> {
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
                let _ = self
                    .writing_segment
                    .write()
                    .reopen_invert_indexes(&self.path);
                return Err(e);
            }
        };

        *self.writing_segment.write() = new_writing;
        Ok(())
    }
}
