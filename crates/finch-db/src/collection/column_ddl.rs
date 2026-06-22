use std::path::{Path, PathBuf};
use std::sync::Arc;

use finch_types::{
    AddColumnOptions, AlterColumnOptions, CollectionSchema, FieldSchema, Status, ZResult,
};
use rayon::prelude::*;

use crate::collection_files::{
    effective_forward_file_format, effective_forward_store_open_options, forward_path_for_segment,
    is_parquet_file,
};
use crate::ddl_expr::{bind_expression, parse_expression, BoundExpr};
use crate::segment::persisted::PersistedSegment;
use finch_storage::MmapForwardStore;

use super::Collection;

impl Collection {
    // ── Column DDL ───────────────────────────────────────────────────────────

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

                let in_file = std::fs::File::open(forward_path)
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

                let in_file = std::fs::File::open(forward_path)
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

                writer
                    .finish()
                    .map_err(|e| Status::io_error(e.to_string()))?;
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
                let _ = self
                    .writing_segment
                    .write()
                    .reopen_invert_indexes(&self.path);
            }
            res?;
        }

        Ok(())
    }
}
