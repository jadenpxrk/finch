use std::fs;
use std::path::Path;
use std::sync::Arc;

use arrow::array::{
    new_null_array, Array, Float32Builder, Float64Builder, Int32Builder, Int64Builder,
    UInt32Builder, UInt64Builder,
};
use arrow::ipc::reader::FileReader;
use arrow::ipc::writer::FileWriter;
use arrow::record_batch::RecordBatch;
use finch_types::{CollectionSchema, FieldSchema, Status, ZResult};

use crate::collection_files::is_parquet_file;
use crate::ddl_expr::{bind_expression, parse_expression, BoundExpr};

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

pub(in super::super) fn rewrite_forward_add_numeric_column(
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
        let out_file =
            std::fs::File::create(&tmp_path).map_err(|e| Status::io_error(e.to_string()))?;
        let props = parquet::file::properties::WriterProperties::builder().build();
        let mut writer = parquet::arrow::arrow_writer::ArrowWriter::try_new(
            out_file,
            out_schema.clone(),
            Some(props),
        )
        .map_err(|e| Status::io_error(e.to_string()))?;

        let in_file =
            std::fs::File::open(src_forward_path).map_err(|e| Status::io_error(e.to_string()))?;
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

            let mut cols: Vec<Arc<dyn Array>> = Vec::with_capacity(out_schema.fields().len());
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
        let out_file =
            std::fs::File::create(&tmp_path).map_err(|e| Status::io_error(e.to_string()))?;
        let mut writer = FileWriter::try_new(out_file, &out_schema)
            .map_err(|e| Status::io_error(e.to_string()))?;

        let in_file =
            std::fs::File::open(src_forward_path).map_err(|e| Status::io_error(e.to_string()))?;
        let reader =
            FileReader::try_new(in_file, None).map_err(|e| Status::io_error(e.to_string()))?;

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
    std::fs::rename(&tmp_path, dst_forward_path).map_err(|e| Status::io_error(e.to_string()))?;

    if let Ok(dir) = std::fs::File::open(parent) {
        let _ = dir.sync_all();
    }
    Ok(())
}
