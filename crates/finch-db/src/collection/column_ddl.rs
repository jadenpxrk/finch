use std::collections::{HashMap, HashSet};
use std::fs;
use std::path::Path;
use std::sync::Arc;

use finch_types::{
    AddColumnOptions, AlterColumnOptions, CollectionSchema, FieldSchema, IndexParams, Status,
    ZResult,
};
use crate::collection_files::{
    effective_forward_file_format, effective_forward_store_open_options, effective_index_enable_mmap,
    forward_path_for_segment, is_parquet_file,
};
use crate::ddl_expr::{bind_expression, parse_expression, BoundExpr};
use crate::index::IndexBuilder;
use crate::invert::InvertIndex;
use crate::segment::persisted::PersistedSegment;
use crate::segment::writing::{InvertIndexMeta, WritingSegment, WrittenSegmentMeta};
use crate::version::{PersistedSegmentVersion, Version};

use super::{ensure_orphan_segment_dir_removed, make_writing_segment, Collection};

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
            let idx = IndexBuilder::load_index(
                &field.name,
                &params,
                &index_path,
                index_enable_mmap,
            )?;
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
                meta.invert_paths =
                    self.build_invert_indexes_for_rewritten_segment(new_schema, &persisted, &new_seg_path)?;
                persisted.load_invert_indexes(&meta)?;
                let indexed_vector_fields =
                    self.load_vector_indexes_for_rewritten_segment(new_schema, &persisted, &new_seg_path)?;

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
        use arrow::array::{
            new_null_array, Array, Float32Builder, Float64Builder, Int32Builder, Int64Builder,
            UInt32Builder, UInt64Builder,
        };
        use arrow::ipc::reader::FileReader;
        use arrow::ipc::writer::FileWriter;
        use arrow::record_batch::RecordBatch;

        fn is_basic_numeric(dt: finch_types::DataType) -> bool {
            use finch_types::DataType as D;
            matches!(
                dt,
                D::Int32 | D::Int64 | D::Uint32 | D::Uint64 | D::Float32 | D::Float64
            )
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
                                return Err(Status::invalid_argument(
                                    "expression produced non-finite value",
                                ));
                            }
                            Some(v) => {
                                let t = v.trunc();
                                if t < i32::MIN as f64 || t > i32::MAX as f64 {
                                    return Err(Status::invalid_argument(
                                        "expression value out of int32 range",
                                    ));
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
                                return Err(Status::invalid_argument(
                                    "expression produced non-finite value",
                                ));
                            }
                            Some(v) => {
                                let t = v.trunc();
                                if t < i64::MIN as f64 || t > i64::MAX as f64 {
                                    return Err(Status::invalid_argument(
                                        "expression value out of int64 range",
                                    ));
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
                                return Err(Status::invalid_argument(
                                    "expression produced non-finite value",
                                ));
                            }
                            Some(v) => {
                                let t = v.trunc();
                                if t < u32::MIN as f64 || t > u32::MAX as f64 {
                                    return Err(Status::invalid_argument(
                                        "expression value out of uint32 range",
                                    ));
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
                                return Err(Status::invalid_argument(
                                    "expression produced non-finite value",
                                ));
                            }
                            Some(v) => {
                                let t = v.trunc();
                                if t < 0.0 || t > u64::MAX as f64 {
                                    return Err(Status::invalid_argument(
                                        "expression value out of uint64 range",
                                    ));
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
                                return Err(Status::invalid_argument(
                                    "expression produced non-finite value",
                                ));
                            }
                            Some(v) => {
                                let f = v as f32;
                                if !f.is_finite() {
                                    return Err(Status::invalid_argument(
                                        "expression value out of float32 range",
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
                        match bound.and_then(|e| e.eval(batch, row)) {
                            None => b.append_null(),
                            Some(v) if !v.is_finite() => {
                                return Err(Status::invalid_argument(
                                    "expression produced non-finite value",
                                ));
                            }
                            Some(v) => b.append_value(v),
                        }
                    }
                    Ok(Arc::new(b.finish()))
                }
                _ => Err(Status::invalid_argument(
                    "add_column expression only supports basic numeric types",
                )),
            }
        }

        fn rewrite_forward_add_numeric_column(
            src_forward_path: &Path,
            dst_forward_path: &Path,
            new_schema: &CollectionSchema,
            new_field: &FieldSchema,
            expression: Option<&str>,
        ) -> ZResult<()> {
            let tmp_path = if is_parquet_file(dst_forward_path) {
                dst_forward_path.with_extension("parquet.tmp")
            } else {
                dst_forward_path.with_extension("arrow.tmp")
            };
            let parent = dst_forward_path.parent().unwrap_or_else(|| Path::new("."));
            fs::create_dir_all(parent).map_err(|e| Status::io_error(e.to_string()))?;

            let out_schema = finch_storage::ipc_schema_for_collection(new_schema);
            let is_parquet = is_parquet_file(src_forward_path);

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

                let in_file = std::fs::File::open(src_forward_path)
                    .map_err(|e| Status::io_error(e.to_string()))?;
                let mut builder =
                    parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder::try_new(in_file)
                        .map_err(|e| Status::io_error(e.to_string()))?;
                builder = builder.with_batch_size(4096);
                let mut reader = builder
                    .build()
                    .map_err(|e| Status::io_error(e.to_string()))?;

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

                writer
                    .close()
                    .map_err(|e| Status::io_error(e.to_string()))?;
            } else {
                let out_file = std::fs::File::create(&tmp_path)
                    .map_err(|e| Status::io_error(e.to_string()))?;
                let mut writer = FileWriter::try_new(out_file, &out_schema)
                    .map_err(|e| Status::io_error(e.to_string()))?;

                let in_file = std::fs::File::open(src_forward_path)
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

                writer
                    .finish()
                    .map_err(|e| Status::io_error(e.to_string()))?;
            }

            // Best-effort durability: sync file contents before rename, then sync dir.
            if let Ok(f) = std::fs::File::open(&tmp_path) {
                let _ = f.sync_all();
            }

            // Replace any existing file (Windows-compatible).
            let _ = std::fs::remove_file(dst_forward_path);
            std::fs::rename(&tmp_path, dst_forward_path)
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

        use arrow::array::{new_null_array, Array};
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
                let arrow_dt =
                    finch_storage::data_type_to_arrow(&new_field.data_type).ok_or_else(|| {
                        Status::invalid_argument("alter_column unsupported data type")
                    })?;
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
                        let v = col
                            .as_any()
                            .downcast_ref::<Int32Array>()
                            .unwrap()
                            .value(row);
                        if v < 0 {
                            return Err(Status::invalid_argument(
                                "alter_column cast produced negative value for unsigned",
                            ));
                        }
                        Ok(Some(v as u128))
                    }
                    arrow::datatypes::DataType::Int64 => {
                        let v = col
                            .as_any()
                            .downcast_ref::<Int64Array>()
                            .unwrap()
                            .value(row);
                        if v < 0 {
                            return Err(Status::invalid_argument(
                                "alter_column cast produced negative value for unsigned",
                            ));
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
                        let t = v.trunc();
                        if t < 0.0 {
                            return Err(Status::invalid_argument(
                                "alter_column cast produced negative value for unsigned",
                            ));
                        }
                        Ok(Some(t as u128))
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
                        let t = v.trunc();
                        if t < 0.0 {
                            return Err(Status::invalid_argument(
                                "alter_column cast produced negative value for unsigned",
                            ));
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
                    arrow::datatypes::DataType::UInt32 => {
                        col.as_any()
                            .downcast_ref::<UInt32Array>()
                            .unwrap()
                            .value(row) as f64
                    }
                    arrow::datatypes::DataType::UInt64 => {
                        col.as_any()
                            .downcast_ref::<UInt64Array>()
                            .unwrap()
                            .value(row) as f64
                    }
                    arrow::datatypes::DataType::Float32 => {
                        col.as_any()
                            .downcast_ref::<Float32Array>()
                            .unwrap()
                            .value(row) as f64
                    }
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
            src_forward_path: &Path,
            dst_forward_path: &Path,
            old_name: &str,
            new_schema: &CollectionSchema,
            new_field: &FieldSchema,
        ) -> ZResult<()> {
            let tmp_path = if is_parquet_file(dst_forward_path) {
                dst_forward_path.with_extension("parquet.tmp")
            } else {
                dst_forward_path.with_extension("arrow.tmp")
            };
            let parent = dst_forward_path.parent().unwrap_or_else(|| Path::new("."));
            fs::create_dir_all(parent).map_err(|e| Status::io_error(e.to_string()))?;

            let out_schema = finch_storage::ipc_schema_for_collection(new_schema);
            let is_parquet = is_parquet_file(src_forward_path);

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

                let in_file = std::fs::File::open(src_forward_path)
                    .map_err(|e| Status::io_error(e.to_string()))?;
                let mut builder =
                    parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder::try_new(in_file)
                        .map_err(|e| Status::io_error(e.to_string()))?;
                builder = builder.with_batch_size(4096);
                let mut reader = builder
                    .build()
                    .map_err(|e| Status::io_error(e.to_string()))?;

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

                writer
                    .close()
                    .map_err(|e| Status::io_error(e.to_string()))?;
            } else {
                let out_file = std::fs::File::create(&tmp_path)
                    .map_err(|e| Status::io_error(e.to_string()))?;
                let mut writer = FileWriter::try_new(out_file, &out_schema)
                    .map_err(|e| Status::io_error(e.to_string()))?;

                let in_file = std::fs::File::open(src_forward_path)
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

                writer
                    .finish()
                    .map_err(|e| Status::io_error(e.to_string()))?;
            }

            if let Ok(f) = std::fs::File::open(&tmp_path) {
                let _ = f.sync_all();
            }

            let _ = std::fs::remove_file(dst_forward_path);
            std::fs::rename(&tmp_path, dst_forward_path)
                .map_err(|e| Status::io_error(e.to_string()))?;

            if let Ok(dir) = std::fs::File::open(parent) {
                let _ = dir.sync_all();
            }
            Ok(())
        }

        let rewritten = self.rewrite_persisted_segments_copy_on_write(
            &version,
            &new_schema,
            |src, dst| {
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
            },
        )?;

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
