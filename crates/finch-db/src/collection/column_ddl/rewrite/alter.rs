use std::fs;
use std::path::Path;
use std::sync::Arc;

use arrow::array::{new_null_array, Array};
use arrow::ipc::reader::FileReader;
use arrow::ipc::writer::FileWriter;
use arrow::record_batch::RecordBatch;
use finch_types::{CollectionSchema, FieldSchema, Status, ZResult};

use crate::collection_files::is_parquet_file;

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

pub(in super::super) fn rewrite_forward_alter_numeric_column(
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
            let mut cols: Vec<Arc<dyn Array>> = Vec::with_capacity(out_schema.fields().len());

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
            let mut cols: Vec<Arc<dyn Array>> = Vec::with_capacity(out_schema.fields().len());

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
    std::fs::rename(&tmp_path, dst_forward_path).map_err(|e| Status::io_error(e.to_string()))?;

    if let Ok(dir) = std::fs::File::open(parent) {
        let _ = dir.sync_all();
    }
    Ok(())
}
