use std::collections::{HashMap, HashSet};
use std::fs;
use std::path::Path;
use std::sync::Arc;

use crate::collection_files::{
    effective_forward_file_format, effective_forward_store_open_options,
    effective_index_enable_mmap, forward_path_for_segment,
};
use crate::index::IndexBuilder;
use crate::invert::InvertIndex;
use crate::segment::persisted::PersistedSegment;
use crate::segment::writing::{InvertIndexMeta, WritingSegment, WrittenSegmentMeta};
use crate::version::{PersistedSegmentVersion, Version};
use finch_types::{
    AddColumnOptions, AlterColumnOptions, CollectionSchema, FieldSchema, IndexParams, Status,
    ZResult,
};

use super::{ensure_orphan_segment_dir_removed, make_writing_segment, Collection};

mod rewrite;

use self::rewrite::{
    is_basic_numeric, rewrite_forward_add_numeric_column, rewrite_forward_alter_numeric_column,
};

struct RewrittenSegments {
    segments: Vec<Arc<PersistedSegment>>,
    versions: Vec<PersistedSegmentVersion>,
    old_ids: Vec<u32>,
    new_ids: Vec<u32>,
    next_segment_id: u32,
}

fn sync_dir_best_effort(path: &Path) {
    let _ = fs::File::open(path).and_then(|d| d.sync_all());
}

fn copy_forward_store(src: &Path, dst: &Path) -> ZResult<()> {
    if let Some(parent) = dst.parent() {
        fs::create_dir_all(parent).map_err(|e| Status::io_error(e.to_string()))?;
    }
    fs::copy(src, dst).map_err(|e| Status::io_error(e.to_string()))?;
    if let Ok(file) = fs::File::open(dst) {
        let _ = file.sync_all();
    }
    if let Some(parent) = dst.parent() {
        sync_dir_best_effort(parent);
    }
    Ok(())
}

impl Collection {
    // ── Column DDL ───────────────────────────────────────────────────────────

    fn cleanup_segment_dirs_best_effort(&self, ids: &[u32]) {
        for id in ids {
            let path = self.path.join(format!("seg_{}", id));
            let _ = fs::remove_dir_all(&path);
            if path.exists() {
                let _ = fs::remove_dir_all(&path);
            }
        }
        sync_dir_best_effort(&self.path);
    }

    fn cleanup_empty_uncommitted_segment_dirs_best_effort(&self, version: &Version) {
        let persisted: HashSet<u32> = version
            .persisted_segments
            .iter()
            .map(|seg| seg.segment_id)
            .collect();
        let Ok(entries) = fs::read_dir(&self.path) else {
            return;
        };
        for entry in entries.flatten() {
            let name = entry.file_name().to_string_lossy().to_string();
            let Some(id_str) = name.strip_prefix("seg_") else {
                continue;
            };
            let Ok(id) = id_str.parse::<u32>() else {
                continue;
            };
            if persisted.contains(&id) {
                continue;
            }
            let path = entry.path();
            let is_empty = fs::read_dir(&path)
                .map(|mut rd| rd.next().is_none())
                .unwrap_or(false);
            if is_empty {
                let _ = fs::remove_dir_all(path);
            }
        }
        sync_dir_best_effort(&self.path);
    }

    fn prepare_writing_segment_schema_swap(
        &self,
        version: &Version,
        schema: &CollectionSchema,
    ) -> ZResult<WritingSegment> {
        let writing_id = version
            .writing_segment_id
            .unwrap_or(version.next_segment_id);
        self.writing_segment.write().drop_invert_indexes();
        match make_writing_segment(writing_id, schema, &self.path, false) {
            Ok(w) => Ok(w),
            Err(e) => {
                let _ = self
                    .writing_segment
                    .write()
                    .reopen_invert_indexes(&self.path);
                Err(e)
            }
        }
    }

    fn build_invert_indexes_for_rewritten_segment(
        &self,
        schema: &CollectionSchema,
        seg: &PersistedSegment,
        seg_path: &Path,
    ) -> ZResult<HashMap<String, InvertIndexMeta>> {
        let mut metas = HashMap::new();
        for field in &schema.fields {
            let Some(IndexParams::Invert(params)) = field.index_params.clone() else {
                continue;
            };
            let idx_path = seg_path.join(format!("{}_invert", field.name));
            let _ = fs::remove_dir_all(&idx_path);
            let idx = InvertIndex::open(
                &idx_path,
                field.name.clone(),
                field.data_type,
                params.clone(),
            )?;

            let doc_ids = seg.forward_store.read().all_doc_ids();
            let docs = seg.fetch_docs(&doc_ids)?;
            for (doc_id, maybe_doc) in doc_ids.into_iter().zip(docs.into_iter()) {
                let Some(doc) = maybe_doc else {
                    continue;
                };
                match doc.fields.get(&field.name) {
                    Some(val) if !val.is_null() => {
                        idx.insert_nonnull_marker(doc_id)?;
                        idx.insert(doc_id, val)?;
                    }
                    _ => idx.insert_null_marker(doc_id)?,
                }
            }
            idx.sync()?;
            drop(idx);

            metas.insert(
                field.name.clone(),
                InvertIndexMeta {
                    path: idx_path,
                    data_type: field.data_type,
                    params,
                },
            );
        }
        Ok(metas)
    }

    fn load_vector_indexes_for_rewritten_segment(
        &self,
        schema: &CollectionSchema,
        seg: &PersistedSegment,
        seg_path: &Path,
    ) -> ZResult<Vec<String>> {
        let index_enable_mmap = effective_index_enable_mmap(&self.options)?;
        let mut loaded = Vec::new();
        for field in schema.indexed_vector_fields() {
            let Some(params) = field.index_params.clone() else {
                continue;
            };
            if matches!(params, IndexParams::Invert(_)) {
                continue;
            }
            let index_path = seg_path.join(format!("idx_{}", field.name));
            let _ = fs::remove_dir_all(&index_path);
            IndexBuilder::build_from_persisted(seg, &field.name, &params, &index_path)?;
            let idx =
                IndexBuilder::load_index(&field.name, &params, &index_path, index_enable_mmap)?;
            seg.add_vector_index(field.name.clone(), idx);
            loaded.push(field.name.clone());
        }
        Ok(loaded)
    }

    fn rewrite_persisted_segments_copy_on_write(
        &self,
        version: &Version,
        new_schema: &CollectionSchema,
        mut rewrite_forward: impl FnMut(&Path, &Path) -> ZResult<()>,
    ) -> ZResult<RewrittenSegments> {
        let old_segments = self.persisted_segments.read().clone();
        let forward_format = effective_forward_file_format(&self.options);
        let forward_opts = effective_forward_store_open_options(&self.options);

        let mut protected_ids: HashSet<u32> = version
            .persisted_segments
            .iter()
            .map(|seg| seg.segment_id)
            .collect();
        if let Some(id) = version.writing_segment_id {
            protected_ids.insert(id);
        }
        protected_ids.insert(self.writing_segment.read().id);

        let mut next_segment_id = version.next_segment_id;
        for id in &protected_ids {
            next_segment_id = next_segment_id.max(id.saturating_add(1));
        }

        let mut new_ids = Vec::new();
        let result = (|| {
            let mut new_segments = Vec::with_capacity(old_segments.len());
            let mut versions = Vec::with_capacity(old_segments.len());
            let mut old_ids = Vec::with_capacity(old_segments.len());

            for old in &old_segments {
                while protected_ids.contains(&next_segment_id) {
                    next_segment_id = next_segment_id.saturating_add(1);
                }
                let new_id = next_segment_id;
                ensure_orphan_segment_dir_removed(&self.path, new_id, &protected_ids)?;
                next_segment_id = next_segment_id.saturating_add(1);
                new_ids.push(new_id);

                let old_seg_path = self.path.join(format!("seg_{}", old.id));
                let new_seg_path = self.path.join(format!("seg_{}", new_id));
                fs::create_dir_all(&new_seg_path).map_err(|e| Status::io_error(e.to_string()))?;
                let src_forward = forward_path_for_segment(&old_seg_path, forward_format);
                let dst_forward = forward_path_for_segment(&new_seg_path, forward_format);
                rewrite_forward(&src_forward, &dst_forward)?;

                let mut meta = WrittenSegmentMeta {
                    segment_id: new_id,
                    min_doc_id: old.min_doc_id,
                    max_doc_id: old.max_doc_id,
                    doc_count: old.doc_count,
                    forward_path: dst_forward,
                    invert_paths: HashMap::new(),
                };
                let persisted = PersistedSegment::open_forward_only_with_forward_store_options(
                    &meta,
                    forward_opts,
                )?;
                meta.invert_paths = self.build_invert_indexes_for_rewritten_segment(
                    new_schema,
                    &persisted,
                    &new_seg_path,
                )?;
                persisted.load_invert_indexes(&meta)?;
                let indexed_vector_fields = self.load_vector_indexes_for_rewritten_segment(
                    new_schema,
                    &persisted,
                    &new_seg_path,
                )?;

                versions.push(PersistedSegmentVersion {
                    segment_id: new_id,
                    min_doc_id: old.min_doc_id,
                    max_doc_id: old.max_doc_id,
                    doc_count: old.doc_count,
                    indexed_vector_fields,
                });
                old_ids.push(old.id);
                new_segments.push(Arc::new(persisted));
            }

            Ok(RewrittenSegments {
                segments: new_segments,
                versions,
                old_ids,
                new_ids: new_ids.clone(),
                next_segment_id,
            })
        })();

        match result {
            Ok(rewritten) => Ok(rewritten),
            Err(e) => {
                self.cleanup_segment_dirs_best_effort(&new_ids);
                Err(e)
            }
        }
    }

    fn commit_schema_and_swap_segments(
        &self,
        new_version: &Version,
        mut rewritten: Option<RewrittenSegments>,
        new_writing: WritingSegment,
    ) -> ZResult<()> {
        if let Err(e) = self.version_manager.flush(new_version) {
            let failed_writing_id = new_writing.id;
            drop(new_writing);
            let failed_writing_path = self.path.join(format!("seg_{}", failed_writing_id));
            let failed_writing_empty = fs::read_dir(&failed_writing_path)
                .map(|mut rd| rd.next().is_none())
                .unwrap_or(false);
            if failed_writing_empty {
                let _ = fs::remove_dir_all(&failed_writing_path);
            }
            if let Some(rewritten) = rewritten.take() {
                drop(rewritten.segments);
                self.cleanup_segment_dirs_best_effort(&rewritten.new_ids);
            }
            let committed = self.cur_version();
            self.cleanup_empty_uncommitted_segment_dirs_best_effort(&committed);
            let _ = self
                .writing_segment
                .write()
                .reopen_invert_indexes(&self.path);
            return Err(e);
        }

        *self.writing_segment.write() = new_writing;
        if let Some(rewritten) = rewritten {
            *self.persisted_segments.write() = rewritten.segments;
            self.cleanup_segment_dirs_best_effort(&rewritten.old_ids);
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
        _options: AddColumnOptions,
    ) -> ZResult<()> {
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

        let rewritten =
            self.rewrite_persisted_segments_copy_on_write(&version, &new_schema, |src, dst| {
                rewrite_forward_add_numeric_column(src, dst, &new_schema, &field, expression)
            })?;

        let mut new_version = (*version).clone();
        new_version.schema = new_schema.clone();
        new_version.persisted_segments = rewritten.versions.clone();
        new_version.next_segment_id = rewritten.next_segment_id.max(
            new_version
                .writing_segment_id
                .map(|id| id.saturating_add(1))
                .unwrap_or(0)
                .max(self.writing_segment.read().id.saturating_add(1)),
        );
        let new_writing = self.prepare_writing_segment_schema_swap(&version, &new_schema)?;
        if let Err(e) =
            self.commit_schema_and_swap_segments(&new_version, Some(rewritten), new_writing)
        {
            self.cleanup_empty_uncommitted_segment_dirs_best_effort(&version);
            return Err(e);
        }

        Ok(())
    }

    /// Remove a field from the schema (existing data in segments is orphaned but not deleted)
    pub fn drop_column(&self, field_name: &str) -> ZResult<()> {
        self.check_not_readonly()?;
        let _guard = self.write_lock.lock();
        let version = self.cur_version();

        let Some(existing) = version.schema.get_field(field_name) else {
            return Err(Status::not_found(format!(
                "column {} not found",
                field_name
            )));
        };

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
        let new_writing =
            self.prepare_writing_segment_schema_swap(&version, &new_version.schema)?;
        self.commit_schema_and_swap_segments(&new_version, None, new_writing)?;

        for seg in self.persisted_segments.read().iter() {
            seg.invert_indexes.write().remove(field_name);
            seg.vector_indexes.write().remove(field_name);
            let seg_path = self.path.join(format!("seg_{}", seg.id));
            let _ = fs::remove_dir_all(seg_path.join(format!("{}_invert", field_name)));
            let _ = fs::remove_dir_all(seg_path.join(format!("idx_{}", field_name)));
        }
        sync_dir_best_effort(&self.path);

        Ok(())
    }

    /// Rename a field (optionally) and/or update its schema (basic numeric scalars only).
    pub fn alter_column(
        &self,
        field_name: &str,
        rename_to: Option<&str>,
        field_schema: Option<FieldSchema>,
        _options: AlterColumnOptions,
    ) -> ZResult<()> {
        self.check_not_readonly()?;
        let _guard = self.write_lock.lock();
        // Ensure any buffered writes become durable under the old schema before
        // updating the schema.
        self.flush_writing_segment_locked()?;
        let version = self.cur_version();

        let Some(existing) = version.schema.get_field(field_name).cloned() else {
            return Err(Status::not_found(format!(
                "column {} not found",
                field_name
            )));
        };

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
        let need_rewrite_forward = old_name != new_name
            || existing.data_type != target_schema.data_type
            || existing.nullable != target_schema.nullable;

        if old_name != new_name && version.schema.has_field(&new_name) {
            return Err(Status::already_exists(format!(
                "column {} already exists",
                new_name
            )));
        }

        // Validate the updated schema.
        let mut new_schema = version.schema.clone();
        if let Some(f) = new_schema.get_field_mut(&old_name) {
            *f = target_schema.clone();
        }
        new_schema.validate()?;

        let rewritten =
            self.rewrite_persisted_segments_copy_on_write(&version, &new_schema, |src, dst| {
                if need_rewrite_forward {
                    rewrite_forward_alter_numeric_column(
                        src,
                        dst,
                        &old_name,
                        &new_schema,
                        &target_schema,
                    )
                } else {
                    copy_forward_store(src, dst)
                }
            })?;

        let mut new_version = (*version).clone();
        new_version.schema = new_schema.clone();
        new_version.persisted_segments = rewritten.versions.clone();
        new_version.next_segment_id = rewritten.next_segment_id.max(
            new_version
                .writing_segment_id
                .map(|id| id.saturating_add(1))
                .unwrap_or(0)
                .max(self.writing_segment.read().id.saturating_add(1)),
        );
        let new_writing = self.prepare_writing_segment_schema_swap(&version, &new_schema)?;
        if let Err(e) =
            self.commit_schema_and_swap_segments(&new_version, Some(rewritten), new_writing)
        {
            self.cleanup_empty_uncommitted_segment_dirs_best_effort(&version);
            return Err(e);
        }

        Ok(())
    }
}
