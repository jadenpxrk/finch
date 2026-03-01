//! Arrow-based forward document store

use std::collections::HashMap;
use std::path::Path;
use std::sync::Arc;
use std::fs::File;

use arrow::array::*;
use arrow::buffer::Buffer;
use arrow::datatypes::{DataType as ArrowType, Field, Schema};
use arrow::ipc;
use arrow::ipc::convert::fb_to_schema;
use arrow::ipc::reader::{FileDecoder, read_footer_length};
use arrow::ipc::writer::FileWriter;
use arrow::record_batch::RecordBatch;
use finch_types::{CollectionSchema, DataType, Doc, MetricType, Status, Value, ZResult};
use crate::arrow_schema::data_type_to_arrow;

fn is_persisted_dense_vector(dt: DataType) -> bool {
    matches!(
        dt,
        DataType::VectorFp32
            | DataType::VectorFp16
            | DataType::VectorFp64
            | DataType::VectorInt8
            | DataType::VectorInt16
            | DataType::VectorInt4
    )
}

/// Arrow IPC schema for a persisted forward store (scalars + dense + sparse vectors).
pub fn ipc_schema_for_collection(schema: &CollectionSchema) -> Arc<Schema> {
    let mut arrow_fields: Vec<Field> = Vec::new();
    arrow_fields.push(Field::new("__doc_id__", ArrowType::UInt64, false));
    arrow_fields.push(Field::new("__pk__", ArrowType::Utf8, false));

    for field in schema.scalar_fields() {
        let arrow_dt = data_type_to_arrow(&field.data_type).unwrap_or(ArrowType::Null);
        arrow_fields.push(Field::new(&field.name, arrow_dt, field.nullable));
    }

    // Vector field columns — stored as LargeBinary (dtype-dependent raw bytes).
    for field in schema.vector_fields() {
        match field.data_type {
            dt if is_persisted_dense_vector(dt) => {
                arrow_fields.push(Field::new(
                    &format!("__vec__{}", field.name),
                    ArrowType::LargeBinary,
                    true,
                ));
            }
            DataType::VectorBinary32 => {
                arrow_fields.push(Field::new(
                    &format!("__bvec32__{}", field.name),
                    ArrowType::LargeBinary,
                    true,
                ));
            }
            DataType::VectorBinary64 => {
                arrow_fields.push(Field::new(
                    &format!("__bvec64__{}", field.name),
                    ArrowType::LargeBinary,
                    true,
                ));
            }
            _ => {}
        }
    }

    // Sparse vector field columns — stored as LargeBinary (serialized sparse bytes)
    for field in schema.vector_fields() {
        if !matches!(field.data_type, DataType::SparseFp32 | DataType::SparseFp16) {
            continue;
        }
        arrow_fields.push(Field::new(
            &format!("__svec__{}", field.name),
            ArrowType::LargeBinary,
            true,
        ));
    }

    Arc::new(Schema::new(arrow_fields))
}

/// In-memory forward store, append-only during write phase
pub struct MemoryForwardStore {
    collection_schema: CollectionSchema,
    doc_ids: Vec<u64>,
    pks: Vec<String>,
    /// Scalar field column data
    scalar_fields: HashMap<String, Vec<Option<Value>>>,
    /// Vector field data stored as raw f32 bytes (field_name → rows of Vec<f32>)
    vector_fields: HashMap<String, Vec<Option<Vec<f32>>>>,
    /// Binary vector field data stored as u32 words.
    binary_vector_fields_u32: HashMap<String, Vec<Option<Vec<u32>>>>,
    /// Binary vector field data stored as u64 words.
    binary_vector_fields_u64: HashMap<String, Vec<Option<Vec<u64>>>>,
    /// Sparse vector field data stored as serialized bytes (field_name → rows of bytes)
    sparse_vector_fields: HashMap<String, Vec<Option<Vec<u8>>>>,
    /// Running estimate of in-memory payload bytes.
    approx_bytes: usize,
}

impl MemoryForwardStore {
    pub fn new(schema: CollectionSchema) -> Self {
        let mut scalar_fields = HashMap::new();
        for f in schema.scalar_fields() {
            scalar_fields.insert(f.name.clone(), Vec::new());
        }

        let mut vector_fields = HashMap::new();
        let mut binary_vector_fields_u32 = HashMap::new();
        let mut binary_vector_fields_u64 = HashMap::new();
        let mut sparse_vector_fields = HashMap::new();
        for f in schema.vector_fields() {
            // Dense float32 vectors stored as raw f32 slices
            if is_persisted_dense_vector(f.data_type) {
                vector_fields.insert(f.name.clone(), Vec::new());
            }
            if f.data_type == DataType::VectorBinary32 {
                binary_vector_fields_u32.insert(f.name.clone(), Vec::new());
            }
            if f.data_type == DataType::VectorBinary64 {
                binary_vector_fields_u64.insert(f.name.clone(), Vec::new());
            }
            // Sparse vectors: persist serialized bytes so persisted segments can
            // build/query sparse indexes after flush/reopen.
            if matches!(f.data_type, DataType::SparseFp32 | DataType::SparseFp16) {
                sparse_vector_fields.insert(f.name.clone(), Vec::new());
            }
        }

        MemoryForwardStore {
            collection_schema: schema,
            doc_ids: Vec::new(),
            pks: Vec::new(),
            scalar_fields,
            vector_fields,
            binary_vector_fields_u32,
            binary_vector_fields_u64,
            sparse_vector_fields,
            approx_bytes: 0,
        }
    }

    pub fn insert(&mut self, doc_id: u64, doc: &Doc) -> ZResult<()> {
        self.doc_ids.push(doc_id);
        self.pks.push(doc.pk.clone());
        self.approx_bytes += std::mem::size_of::<u64>() + doc.pk.len();

        for (field_name, col_values) in self.scalar_fields.iter_mut() {
            let value = doc.fields.get(field_name).cloned();
            if let Some(v) = &value {
                self.approx_bytes += approx_value_size(v);
            }
            col_values.push(value);
        }

        for (field_name, col_values) in self.vector_fields.iter_mut() {
            let vec = doc.get_vec_f32(field_name).map(|s| s.to_vec());
            if let Some(v) = &vec {
                self.approx_bytes += v.len() * std::mem::size_of::<f32>();
            }
            col_values.push(vec);
        }

        for (field_name, col_values) in self.binary_vector_fields_u32.iter_mut() {
            let vec = match doc.fields.get(field_name) {
                None | Some(Value::Null) => None,
                Some(Value::VecU32(v)) => Some(v.clone()),
                _ => None,
            };
            if let Some(v) = &vec {
                self.approx_bytes += v.len() * std::mem::size_of::<u32>();
            }
            col_values.push(vec);
        }

        for (field_name, col_values) in self.binary_vector_fields_u64.iter_mut() {
            let vec = match doc.fields.get(field_name) {
                None | Some(Value::Null) => None,
                Some(Value::VecU64(v)) => Some(v.clone()),
                _ => None,
            };
            if let Some(v) = &vec {
                self.approx_bytes += v.len() * std::mem::size_of::<u64>();
            }
            col_values.push(vec);
        }

        for (field_name, col_values) in self.sparse_vector_fields.iter_mut() {
            // reference parity: treat empty sparse vectors as "not set" (NULL) rather than
            // a present-but-empty vector.
            let bytes = doc.get_sparse_f32(field_name).and_then(|(indices, values)| {
                if indices.is_empty() || values.is_empty() {
                    None
                } else {
                    Some(encode_sparse_f32(indices, values))
                }
            });
            if let Some(b) = &bytes {
                self.approx_bytes += b.len();
            }
            col_values.push(bytes);
        }

        Ok(())
    }

    pub fn len(&self) -> usize {
        self.doc_ids.len()
    }

    pub fn is_empty(&self) -> bool {
        self.doc_ids.is_empty()
    }

    /// Approximate in-memory bytes currently buffered by this forward store.
    pub fn approx_bytes(&self) -> usize {
        self.approx_bytes
    }

    /// Lookup docs by doc_id from in-memory data (includes vector fields)
    pub fn get_by_doc_ids(&self, ids: &[u64]) -> ZResult<Vec<Option<Doc>>> {
        let id_to_pos: HashMap<u64, usize> = self.doc_ids.iter().cloned().enumerate()
            .map(|(i, id)| (id, i))
            .collect();

        Ok(ids.iter().map(|&id| {
            id_to_pos.get(&id).map(|&pos| {
                let mut doc = Doc::new(self.pks[pos].clone());
                doc.doc_id = id;
                for (field_name, values) in &self.scalar_fields {
                    if let Some(Some(val)) = values.get(pos) {
                        doc.fields.insert(field_name.clone(), val.clone());
                    }
                }
                for (field_name, values) in &self.vector_fields {
                    if let Some(Some(vec)) = values.get(pos) {
                        doc.fields.insert(field_name.clone(), Value::VecF32(vec.clone()));
                    }
                }
                for (field_name, values) in &self.sparse_vector_fields {
                    if let Some(Some(bytes)) = values.get(pos) {
                        if let Ok((indices, vals)) = decode_sparse_f32(bytes) {
                            doc.fields.insert(
                                field_name.clone(),
                                Value::SparseF32 { indices, values: vals },
                            );
                        }
                    }
                }
                doc
            })
        }).collect())
    }

    /// Flush to Arrow IPC file (stores both scalar and vector fields)
    pub fn dump_to_ipc(&self, path: &Path) -> ZResult<()> {
        const MAX_BATCH_ROWS: usize = 4096; // reference parity: kMaxRecordBatchNumRows
        let schema = ipc_schema_for_collection(&self.collection_schema);
        let parent = path.parent().unwrap_or_else(|| Path::new("."));
        let file_name = path
            .file_name()
            .map(|s| s.to_string_lossy().to_string())
            .unwrap_or_else(|| "forward.arrow".to_string());
        let tmp_path = parent.join(format!("{}.tmp", file_name));

        let file = File::create(&tmp_path).map_err(|e| Status::io_error(e.to_string()))?;
        let mut writer =
            FileWriter::try_new(file, &schema).map_err(|e| Status::io_error(e.to_string()))?;

        let n = self.doc_ids.len();
        let mut start = 0usize;
        while start < n {
            let end = (start + MAX_BATCH_ROWS).min(n);
            let batch = self.build_record_batch_range(schema.clone(), start, end)?;
            writer.write(&batch).map_err(|e| Status::io_error(e.to_string()))?;
            start = end;
        }
        writer.finish().map_err(|e| Status::io_error(e.to_string()))?;

        // Best-effort durability: sync file contents before rename, then sync dir.
        if let Ok(f) = File::open(&tmp_path) {
            let _ = f.sync_all();
        }

        // Replace any existing file (Windows-compatible).
        let _ = std::fs::remove_file(path);
        std::fs::rename(&tmp_path, path).map_err(|e| Status::io_error(e.to_string()))?;

        if let Ok(dir) = File::open(parent) {
            let _ = dir.sync_all();
        }

        Ok(())
    }

    fn build_record_batch_range(
        &self,
        schema: Arc<Schema>,
        start: usize,
        end: usize,
    ) -> ZResult<RecordBatch> {
        let n = end - start;
        let mut columns: Vec<Arc<dyn Array>> = Vec::new();

        // doc_id column
        let doc_id_arr: UInt64Array = self.doc_ids[start..end].iter().cloned().collect();
        columns.push(Arc::new(doc_id_arr));

        // pk column
        let pk_arr: StringArray = self.pks[start..end].iter().map(|s| Some(s.as_str())).collect();
        columns.push(Arc::new(pk_arr));

        // Scalar field columns
        for field in self.collection_schema.scalar_fields() {
            let col_values = self
                .scalar_fields
                .get(&field.name)
                .map(|v| v.as_slice())
                .unwrap_or(&[]);

            let (_arrow_dt, arr): (ArrowType, Arc<dyn Array>) = match &field.data_type {
                DataType::Int8 => {
                    let v: Int8Array = (start..end)
                        .map(|i| {
                            col_values.get(i).and_then(|v| {
                                if let Some(Value::I8(x)) = v { Some(*x) } else { None }
                            })
                        })
                        .collect();
                    (ArrowType::Int8, Arc::new(v))
                }
                DataType::Int16 => {
                    let v: Int16Array = (start..end)
                        .map(|i| {
                            col_values.get(i).and_then(|v| {
                                if let Some(Value::I16(x)) = v { Some(*x) } else { None }
                            })
                        })
                        .collect();
                    (ArrowType::Int16, Arc::new(v))
                }
                DataType::Int32 => {
                    let v: Int32Array = (start..end)
                        .map(|i| col_values.get(i).and_then(|v| v.as_ref()?.as_i64().map(|x| x as i32)))
                        .collect();
                    (ArrowType::Int32, Arc::new(v))
                }
                DataType::Int64 => {
                    let v: Int64Array = (start..end)
                        .map(|i| col_values.get(i).and_then(|v| v.as_ref()?.as_i64()))
                        .collect();
                    (ArrowType::Int64, Arc::new(v))
                }
                DataType::Uint8 => {
                    let v: UInt8Array = (start..end)
                        .map(|i| {
                            col_values.get(i).and_then(|v| {
                                if let Some(Value::U8(x)) = v { Some(*x) } else { None }
                            })
                        })
                        .collect();
                    (ArrowType::UInt8, Arc::new(v))
                }
                DataType::Uint16 => {
                    let v: UInt16Array = (start..end)
                        .map(|i| {
                            col_values.get(i).and_then(|v| {
                                if let Some(Value::U16(x)) = v { Some(*x) } else { None }
                            })
                        })
                        .collect();
                    (ArrowType::UInt16, Arc::new(v))
                }
                DataType::Float32 => {
                    let v: Float32Array = (start..end)
                        .map(|i| col_values.get(i).and_then(|v| v.as_ref()?.as_f32()))
                        .collect();
                    (ArrowType::Float32, Arc::new(v))
                }
                DataType::Float64 => {
                    let v: Float64Array = (start..end)
                        .map(|i| col_values.get(i).and_then(|v| v.as_ref()?.as_f64()))
                        .collect();
                    (ArrowType::Float64, Arc::new(v))
                }
                DataType::Float16 => {
                    let v: Float16Array = (start..end)
                        .map(|i| {
                            col_values.get(i).and_then(|v| {
                                if let Some(Value::F16(x)) = v { Some(*x) } else { None }
                            })
                        })
                        .collect();
                    (ArrowType::Float16, Arc::new(v))
                }
                DataType::String => {
                    let v: StringArray = (start..end)
                        .map(|i| col_values.get(i).and_then(|v| v.as_ref()?.as_str()))
                        .collect();
                    (ArrowType::Utf8, Arc::new(v))
                }
                DataType::ArrayString => {
                    let dt = data_type_to_arrow(&field.data_type).unwrap_or(ArrowType::Null);
                    let mut b = ListBuilder::new(StringBuilder::new());
                    for i in start..end {
                        match col_values.get(i).and_then(|v| v.as_ref()) {
                            Some(Value::ArrayString(items)) => {
                                for s in items {
                                    b.values().append_value(s.as_str());
                                }
                                b.append(true);
                            }
                            _ => b.append(false),
                        }
                    }
                    (dt, Arc::new(b.finish()))
                }
                DataType::ArrayBinary => {
                    let dt = data_type_to_arrow(&field.data_type).unwrap_or(ArrowType::Null);
                    let mut b = ListBuilder::new(BinaryBuilder::new());
                    for i in start..end {
                        match col_values.get(i).and_then(|v| v.as_ref()) {
                            Some(Value::ArrayBinary(items)) => {
                                for bytes in items {
                                    b.values().append_value(bytes.as_slice());
                                }
                                b.append(true);
                            }
                            _ => b.append(false),
                        }
                    }
                    (dt, Arc::new(b.finish()))
                }
                DataType::ArrayBool => {
                    let dt = data_type_to_arrow(&field.data_type).unwrap_or(ArrowType::Null);
                    let mut b = ListBuilder::new(BooleanBuilder::new());
                    for i in start..end {
                        match col_values.get(i).and_then(|v| v.as_ref()) {
                            Some(Value::ArrayBool(items)) => {
                                for &x in items {
                                    b.values().append_value(x);
                                }
                                b.append(true);
                            }
                            _ => b.append(false),
                        }
                    }
                    (dt, Arc::new(b.finish()))
                }
                DataType::ArrayInt32 => {
                    let dt = data_type_to_arrow(&field.data_type).unwrap_or(ArrowType::Null);
                    let mut b = ListBuilder::new(Int32Builder::new());
                    for i in start..end {
                        match col_values.get(i).and_then(|v| v.as_ref()) {
                            Some(Value::ArrayI32(items)) => {
                                for &x in items {
                                    b.values().append_value(x);
                                }
                                b.append(true);
                            }
                            _ => b.append(false),
                        }
                    }
                    (dt, Arc::new(b.finish()))
                }
                DataType::ArrayInt64 => {
                    let dt = data_type_to_arrow(&field.data_type).unwrap_or(ArrowType::Null);
                    let mut b = ListBuilder::new(Int64Builder::new());
                    for i in start..end {
                        match col_values.get(i).and_then(|v| v.as_ref()) {
                            Some(Value::ArrayI64(items)) => {
                                for &x in items {
                                    b.values().append_value(x);
                                }
                                b.append(true);
                            }
                            _ => b.append(false),
                        }
                    }
                    (dt, Arc::new(b.finish()))
                }
                DataType::ArrayUint32 => {
                    let dt = data_type_to_arrow(&field.data_type).unwrap_or(ArrowType::Null);
                    let mut b = ListBuilder::new(UInt32Builder::new());
                    for i in start..end {
                        match col_values.get(i).and_then(|v| v.as_ref()) {
                            Some(Value::ArrayU32(items)) => {
                                for &x in items {
                                    b.values().append_value(x);
                                }
                                b.append(true);
                            }
                            Some(Value::ArrayI32(items)) => {
                                if items.iter().all(|&x| x >= 0) {
                                    for &x in items {
                                        b.values().append_value(x as u32);
                                    }
                                    b.append(true);
                                } else {
                                    b.append(false);
                                }
                            }
                            Some(Value::ArrayI64(items)) => {
                                if items.iter().all(|&x| x >= 0 && x <= u32::MAX as i64) {
                                    for &x in items {
                                        b.values().append_value(x as u32);
                                    }
                                    b.append(true);
                                } else {
                                    b.append(false);
                                }
                            }
                            _ => b.append(false),
                        }
                    }
                    (dt, Arc::new(b.finish()))
                }
                DataType::ArrayUint64 => {
                    let dt = data_type_to_arrow(&field.data_type).unwrap_or(ArrowType::Null);
                    let mut b = ListBuilder::new(UInt64Builder::new());
                    for i in start..end {
                        match col_values.get(i).and_then(|v| v.as_ref()) {
                            Some(Value::ArrayU64(items)) => {
                                for &x in items {
                                    b.values().append_value(x);
                                }
                                b.append(true);
                            }
                            Some(Value::ArrayI32(items)) => {
                                if items.iter().all(|&x| x >= 0) {
                                    for &x in items {
                                        b.values().append_value(x as u64);
                                    }
                                    b.append(true);
                                } else {
                                    b.append(false);
                                }
                            }
                            Some(Value::ArrayI64(items)) => {
                                if items.iter().all(|&x| x >= 0) {
                                    for &x in items {
                                        b.values().append_value(x as u64);
                                    }
                                    b.append(true);
                                } else {
                                    b.append(false);
                                }
                            }
                            _ => b.append(false),
                        }
                    }
                    (dt, Arc::new(b.finish()))
                }
                DataType::ArrayFp32 => {
                    let dt = data_type_to_arrow(&field.data_type).unwrap_or(ArrowType::Null);
                    let mut b = ListBuilder::new(Float32Builder::new());
                    for i in start..end {
                        match col_values.get(i).and_then(|v| v.as_ref()) {
                            Some(Value::ArrayF32(items)) => {
                                for &x in items {
                                    b.values().append_value(x);
                                }
                                b.append(true);
                            }
                            _ => b.append(false),
                        }
                    }
                    (dt, Arc::new(b.finish()))
                }
                DataType::ArrayFp64 => {
                    let dt = data_type_to_arrow(&field.data_type).unwrap_or(ArrowType::Null);
                    let mut b = ListBuilder::new(Float64Builder::new());
                    for i in start..end {
                        match col_values.get(i).and_then(|v| v.as_ref()) {
                            Some(Value::ArrayF64(items)) => {
                                for &x in items {
                                    b.values().append_value(x);
                                }
                                b.append(true);
                            }
                            _ => b.append(false),
                        }
                    }
                    (dt, Arc::new(b.finish()))
                }
                DataType::Bool => {
                    let v: BooleanArray = (start..end)
                        .map(|i| {
                            col_values.get(i).and_then(|v| {
                                if let Some(Value::Bool(b)) = v { Some(*b) } else { None }
                            })
                        })
                        .collect();
                    (ArrowType::Boolean, Arc::new(v))
                }
                DataType::Uint32 => {
                    let v: UInt32Array = (start..end)
                        .map(|i| col_values.get(i).and_then(|v| v.as_ref()?.as_i64().map(|x| x as u32)))
                        .collect();
                    (ArrowType::UInt32, Arc::new(v))
                }
                DataType::Uint64 => {
                    let v: UInt64Array = (start..end)
                        .map(|i| col_values.get(i).and_then(|v| v.as_ref()?.as_i64().map(|x| x as u64)))
                        .collect();
                    (ArrowType::UInt64, Arc::new(v))
                }
                DataType::Bytes | DataType::Binary => {
                    let mut b = BinaryBuilder::new();
                    for i in start..end {
                        match col_values.get(i).and_then(|v| v.as_ref()) {
                            Some(Value::Bytes(bytes)) => b.append_value(bytes.as_slice()),
                            _ => b.append_null(),
                        }
                    }
                    (ArrowType::Binary, Arc::new(b.finish()))
                }
                _ => {
                    let dt = data_type_to_arrow(&field.data_type).unwrap_or(ArrowType::Null);
                    let arr = arrow::array::new_null_array(&dt, n);
                    (dt, arr)
                }
            };
            columns.push(arr);
        }

        // Vector field columns — stored as LargeBinary (dtype-dependent raw bytes).
        for field in self.collection_schema.vector_fields() {
            match field.data_type {
                dt if is_persisted_dense_vector(dt) => {
                    let col_values = self
                        .vector_fields
                        .get(&field.name)
                        .map(|v| v.as_slice())
                        .unwrap_or(&[]);

                    let mut builder = LargeBinaryBuilder::new();
                    for i in start..end {
                        match col_values.get(i).and_then(|v| v.as_ref()) {
                            Some(vec) => {
                                // SAFETY: f32 is plain-old-data, converting to bytes is safe
                                let bytes: &[u8] = unsafe {
                                    std::slice::from_raw_parts(
                                        vec.as_ptr() as *const u8,
                                        vec.len() * std::mem::size_of::<f32>(),
                                    )
                                };
                                builder.append_value(bytes);
                            }
                            None => builder.append_null(),
                        }
                    }
                    columns.push(Arc::new(builder.finish()));
                }
                DataType::VectorBinary32 => {
                    let col_values = self
                        .binary_vector_fields_u32
                        .get(&field.name)
                        .map(|v| v.as_slice())
                        .unwrap_or(&[]);

                    let mut builder = LargeBinaryBuilder::new();
                    for i in start..end {
                        match col_values.get(i).and_then(|v| v.as_ref()) {
                            Some(vec) => {
                                // SAFETY: u32 is plain-old-data, converting to bytes is safe
                                let bytes: &[u8] = unsafe {
                                    std::slice::from_raw_parts(
                                        vec.as_ptr() as *const u8,
                                        vec.len() * std::mem::size_of::<u32>(),
                                    )
                                };
                                builder.append_value(bytes);
                            }
                            None => builder.append_null(),
                        }
                    }
                    columns.push(Arc::new(builder.finish()));
                }
                DataType::VectorBinary64 => {
                    let col_values = self
                        .binary_vector_fields_u64
                        .get(&field.name)
                        .map(|v| v.as_slice())
                        .unwrap_or(&[]);

                    let mut builder = LargeBinaryBuilder::new();
                    for i in start..end {
                        match col_values.get(i).and_then(|v| v.as_ref()) {
                            Some(vec) => {
                                // SAFETY: u64 is plain-old-data, converting to bytes is safe
                                let bytes: &[u8] = unsafe {
                                    std::slice::from_raw_parts(
                                        vec.as_ptr() as *const u8,
                                        vec.len() * std::mem::size_of::<u64>(),
                                    )
                                };
                                builder.append_value(bytes);
                            }
                            None => builder.append_null(),
                        }
                    }
                    columns.push(Arc::new(builder.finish()));
                }
                _ => {}
            }
        }

        // Sparse vector field columns — stored as LargeBinary (serialized sparse bytes)
        for field in self.collection_schema.vector_fields() {
            if !matches!(field.data_type, DataType::SparseFp32 | DataType::SparseFp16) {
                continue;
            }
            let col_values = self
                .sparse_vector_fields
                .get(&field.name)
                .map(|v| v.as_slice())
                .unwrap_or(&[]);

            let mut builder = LargeBinaryBuilder::new();
            for i in start..end {
                match col_values.get(i).and_then(|v| v.as_ref()) {
                    Some(bytes) => builder.append_value(bytes.as_slice()),
                    None => builder.append_null(),
                }
            }
            columns.push(Arc::new(builder.finish()));
        }

        RecordBatch::try_new(schema, columns).map_err(|e| Status::io_error(e.to_string()))
    }

    /// Lookup only primary keys by doc_id (cheap projection used by refiner/bench fast paths).
    pub fn get_pks_by_doc_ids(&self, ids: &[u64]) -> ZResult<Vec<Option<String>>> {
        let id_to_pos: HashMap<u64, usize> = self.doc_ids.iter().cloned().enumerate()
            .map(|(i, id)| (id, i))
            .collect();

        Ok(ids.iter().map(|&id| {
            id_to_pos.get(&id).map(|&pos| self.pks[pos].clone())
        }).collect())
    }
}

/// Memory-mapped (read-only) forward store backed by Arrow IPC
pub struct MmapForwardStore {
    batches: Vec<RecordBatch>,
    /// For each record batch, the (min_doc_id, max_doc_id) range.
    ///
    /// We avoid a `HashMap<doc_id, (batch,row)>` here because it is extremely
    /// memory-heavy (1M docs => 1M hash entries) and gets duplicated across
    /// VectorDBBench's multi-process runner. Doc IDs are monotonically
    /// increasing in practice; we can locate the right batch by range and
    /// then locate the row within the batch via a fast guess + binary search.
    batch_doc_id_ranges: Vec<(u64, u64)>,
    /// For each record batch, the starting row index within the logical
    /// concatenated stream of all batches.
    ///
    /// This enables O(1) conversion from (batch,row) to a segment-local row id
    /// without scanning earlier batches.
    batch_row_offsets: Vec<usize>,
    /// Total doc rows across all batches.
    doc_count: usize,
}

impl MmapForwardStore {
    pub fn open(path: &Path) -> ZResult<Self> {
        // Zero-copy IPC read:
        // - mmap the IPC file
        // - decode record batches against `Buffer` slices (no per-process copies)
        let file = File::open(path).map_err(|e| Status::io_error(e.to_string()))?;
        let mmap =
            unsafe { memmap2::Mmap::map(&file) }.map_err(|e| Status::io_error(e.to_string()))?;
        let bytes = bytes::Bytes::from_owner(mmap);
        let buffer = Buffer::from(bytes);

        if buffer.len() < 10 {
            return Err(Status::io_error("invalid Arrow IPC file (too small)"));
        }

        let trailer_start = buffer.len() - 10;
        let footer_len = read_footer_length(
            buffer[trailer_start..]
                .try_into()
                .map_err(|_| Status::io_error("invalid Arrow IPC trailer"))?,
        )
        .map_err(|e| Status::io_error(e.to_string()))?;
        if footer_len > trailer_start {
            return Err(Status::io_error("invalid Arrow IPC footer length"));
        }

        let footer = ipc::root_as_footer(&buffer[trailer_start - footer_len..trailer_start])
            .map_err(|e| Status::io_error(format!("invalid Arrow IPC footer: {e:?}")))?;
        let ipc_schema = footer
            .schema()
            .ok_or_else(|| Status::io_error("Arrow IPC footer missing schema"))?;
        let schema = fb_to_schema(ipc_schema);

        let mut decoder = FileDecoder::new(Arc::new(schema), footer.version());

        // Read dictionaries (if present).
        if let Some(dicts) = footer.dictionaries() {
            for block in dicts {
                let block_len = (block.bodyLength() as usize)
                    .checked_add(block.metaDataLength() as usize)
                    .ok_or_else(|| Status::io_error("Arrow IPC dictionary block overflow"))?;
                let data = buffer.slice_with_length(block.offset() as _, block_len);
                decoder
                    .read_dictionary(block, &data)
                    .map_err(|e| Status::io_error(e.to_string()))?;
            }
        }

        let batch_blocks: Vec<ipc::Block> = footer
            .recordBatches()
            .map(|b| b.iter().copied().collect())
            .unwrap_or_default();

        let mut batches: Vec<RecordBatch> = Vec::with_capacity(batch_blocks.len());
        let mut batch_doc_id_ranges: Vec<(u64, u64)> = Vec::with_capacity(batch_blocks.len());
        let mut batch_row_offsets: Vec<usize> = Vec::with_capacity(batch_blocks.len());
        let mut doc_count: usize = 0;
        let mut prev_max_doc_id: Option<u64> = None;

        for block in &batch_blocks {
            let batch_idx = batches.len();
            let block_len = (block.bodyLength() as usize)
                .checked_add(block.metaDataLength() as usize)
                .ok_or_else(|| Status::io_error("Arrow IPC record batch block overflow"))?;
            let data = buffer.slice_with_length(block.offset() as _, block_len);
            let batch = decoder
                .read_record_batch(block, &data)
                .map_err(|e| Status::io_error(e.to_string()))?
                .ok_or_else(|| Status::io_error("unexpected empty record batch"))?;

            batch_row_offsets.push(doc_count);
            let len = batch.num_rows();
            doc_count = doc_count.saturating_add(len);

            let col = batch.column_by_name("__doc_id__").ok_or_else(|| {
                Status::io_error("forward store missing __doc_id__ column".to_string())
            })?;
            let id_col = col.as_any().downcast_ref::<UInt64Array>().ok_or_else(|| {
                Status::io_error("forward store __doc_id__ column has wrong type".to_string())
            })?;
            if id_col.null_count() != 0 {
                return Err(Status::io_error(
                    "forward store __doc_id__ column must not contain NULLs",
                ));
            }
            if id_col.is_empty() {
                batch_doc_id_ranges.push((0, 0));
            } else {
                // Finch assumes doc_ids are strictly increasing in the forward store
                // (within a batch and across batches). This enables O(log B + log R)
                // locate() without building a per-doc hash map and is consistent with
                // reference's monotonic doc_id allocation.
                let min = id_col.value(0);
                let mut prev = min;
                for row in 1..id_col.len() {
                    let v = id_col.value(row);
                    if v <= prev {
                        return Err(Status::io_error(format!(
                            "forward store __doc_id__ column must be strictly increasing (batch={}, row={})",
                            batch_idx,
                            row
                        )));
                    }
                    prev = v;
                }
                let max = prev;
                if let Some(prev_max) = prev_max_doc_id {
                    if prev_max >= min {
                        return Err(Status::io_error(format!(
                            "forward store record batches must be ordered and non-overlapping (prev_max={}, this_min={})",
                            prev_max, min
                        )));
                    }
                }
                prev_max_doc_id = Some(max);
                batch_doc_id_ranges.push((min, max));
            }

            batches.push(batch);
        }

        Ok(MmapForwardStore {
            batches,
            batch_doc_id_ranges,
            batch_row_offsets,
            doc_count,
        })
    }

    /// Return the segment-local row index for `doc_id` (0-based), or `None` if
    /// the doc_id is not present in this forward store.
    pub fn row_index_of_doc_id(&self, doc_id: u64) -> Option<u64> {
        let (batch_idx, row) = self.locate(doc_id)?;
        let base = *self.batch_row_offsets.get(batch_idx)?;
        Some(base.saturating_add(row) as u64)
    }

    /// Visit every row in doc-id order, exposing the raw `RecordBatch` and row offset.
    ///
    /// This is used by compaction/DDL paths to stream through the forward store without
    /// materializing ID lists first.
    pub fn scan_rows<F>(&self, mut f: F) -> ZResult<()>
    where
        F: FnMut(u64, &RecordBatch, usize) -> ZResult<()>,
    {
        for batch in &self.batches {
            let col = batch.column_by_name("__doc_id__").ok_or_else(|| {
                Status::io_error("forward store missing __doc_id__ column".to_string())
            })?;
            let id_col = col.as_any().downcast_ref::<UInt64Array>().ok_or_else(|| {
                Status::io_error("forward store __doc_id__ column has wrong type".to_string())
            })?;
            for row in 0..id_col.len() {
                let doc_id = id_col.value(row);
                f(doc_id, batch, row)?;
            }
        }
        Ok(())
    }

    /// Visit every row in doc-id order for a `LargeBinary` column.
    ///
    /// This avoids per-row `column_by_name()` lookups and is intended for
    /// streaming index-build paths.
    pub fn scan_large_binary_column_rows<F>(&self, col_name: &str, mut f: F) -> ZResult<()>
    where
        F: FnMut(u64, Option<&[u8]>) -> ZResult<()>,
    {
        if !self.has_column(col_name) {
            return Err(Status::invalid_argument(format!(
                "forward store missing column '{}'",
                col_name
            )));
        }

        for batch in &self.batches {
            let id_col = batch
                .column_by_name("__doc_id__")
                .and_then(|c| c.as_any().downcast_ref::<UInt64Array>())
                .ok_or_else(|| Status::io_error("forward store missing __doc_id__ column".to_string()))?;

            let col = batch
                .column_by_name(col_name)
                .ok_or_else(|| Status::io_error(format!("forward store missing column '{}'", col_name)))?;
            let bin = col
                .as_any()
                .downcast_ref::<LargeBinaryArray>()
                .ok_or_else(|| Status::io_error(format!("forward store column '{}' has wrong type", col_name)))?;

            for row in 0..id_col.len() {
                let doc_id = id_col.value(row);
                if bin.is_null(row) {
                    f(doc_id, None)?;
                } else {
                    f(doc_id, Some(bin.value(row)))?;
                }
            }
        }
        Ok(())
    }

    /// Return whether the forward store schema contains a column with `name`.
    ///
    /// The Arrow IPC schema is consistent across record batches, so checking
    /// the first batch is sufficient.
    pub fn has_column(&self, name: &str) -> bool {
        self.batches
            .first()
            .map(|b| b.schema().index_of(name).is_ok())
            .unwrap_or(false)
    }

    pub fn get_by_doc_ids(&self, ids: &[u64]) -> ZResult<Vec<Option<Doc>>> {
        Ok(ids
            .iter()
            .map(|&id| {
                let (batch_idx, row) = self.locate(id)?;
                Some(self.extract_doc(batch_idx, row, id))
            })
            .collect())
    }

    /// Compute exact distances for a dense vector field for each doc_id.
    ///
    /// This is a performance helper used by finch-db's refiner path to avoid
    /// extracting full docs (scalars + vectors) from Arrow.
    pub fn compute_dense_distance_by_doc_ids(
        &self,
        field: &str,
        query: &[f32],
        metric: MetricType,
        ids: &[u64],
    ) -> ZResult<Vec<Option<f32>>> {
        let col_name = format!("__vec__{}", field);

        let q_sq_norm = if matches!(metric, MetricType::Cosine | MetricType::MipsL2) {
            Some(query.iter().map(|x| x * x).sum::<f32>())
        } else {
            None
        };
        let q_norm = if matches!(metric, MetricType::Cosine) {
            Some(q_sq_norm.unwrap_or(0.0).sqrt())
        } else {
            None
        };

        Ok(ids
            .iter()
            .map(|&id| {
                let (batch_idx, row) = self.locate(id)?;
                let batch = &self.batches[batch_idx];
                let col = batch.column_by_name(&col_name)?;
                let bin = col.as_any().downcast_ref::<LargeBinaryArray>()?;
                if bin.is_null(row) {
                    return None;
                }
                let bytes = bin.value(row);
                if bytes.len() != query.len() * 4 {
                    return None;
                }
                Some(compute_distance_bytes(bytes, query, metric, q_norm, q_sq_norm))
            })
            .collect())
    }

    /// Fetch only the primary key for each doc_id.
    ///
    /// This avoids extracting scalar/vector fields from Arrow and is much faster
    /// than `get_by_doc_ids()` when callers only need `pk`.
    pub fn get_pks_by_doc_ids(&self, ids: &[u64]) -> ZResult<Vec<Option<String>>> {
        Ok(ids
            .iter()
            .map(|&id| {
                let (batch_idx, row) = self.locate(id)?;
                let batch = &self.batches[batch_idx];
                batch
                    .column_by_name("__pk__")
                    .and_then(|col| col.as_any().downcast_ref::<StringArray>())
                    .and_then(|arr| {
                        if arr.is_null(row) {
                            None
                        } else {
                            Some(arr.value(row).to_string())
                        }
                    })
            })
            .collect())
    }

    /// Return all doc_ids stored in this forward store in row order.
    ///
    /// Used by DDL/index builders to iterate docs without assuming contiguous
    /// ranges.
    pub fn all_doc_ids(&self) -> Vec<u64> {
        let mut out: Vec<u64> = Vec::with_capacity(self.doc_count);
        for batch in &self.batches {
            let Some(col) = batch.column_by_name("__doc_id__") else { continue; };
            let Some(id_col) = col.as_any().downcast_ref::<UInt64Array>() else { continue; };
            out.extend(id_col.values().iter().copied());
        }
        out
    }

    fn locate(&self, doc_id: u64) -> Option<(usize, usize)> {
        let batch_idx = self.find_batch(doc_id)?;
        let row = self.find_row_in_batch(batch_idx, doc_id)?;
        Some((batch_idx, row))
    }

    fn find_batch(&self, doc_id: u64) -> Option<usize> {
        // Ranges should be ordered by doc_id. Use binary search on the max.
        let ranges = &self.batch_doc_id_ranges;
        let mut lo = 0usize;
        let mut hi = ranges.len();
        while lo < hi {
            let mid = (lo + hi) / 2;
            let (_min, max) = ranges[mid];
            if max < doc_id {
                lo = mid + 1;
            } else {
                hi = mid;
            }
        }
        if lo >= ranges.len() {
            return None;
        }
        let (min, max) = ranges[lo];
        if min <= doc_id && doc_id <= max {
            Some(lo)
        } else {
            None
        }
    }

    fn find_row_in_batch(&self, batch_idx: usize, doc_id: u64) -> Option<usize> {
        let batch = &self.batches[batch_idx];
        let col = batch.column_by_name("__doc_id__")?;
        let id_col = col.as_any().downcast_ref::<UInt64Array>()?;
        if id_col.is_empty() {
            return None;
        }

        let (min, _max) = self.batch_doc_id_ranges[batch_idx];
        if doc_id >= min {
            let guess = (doc_id - min) as usize;
            if guess < id_col.len() && !id_col.is_null(guess) && id_col.value(guess) == doc_id {
                return Some(guess);
            }
        }

        // Fallback: binary search within the batch.
        let mut lo = 0usize;
        let mut hi = id_col.len();
        while lo < hi {
            let mid = (lo + hi) / 2;
            let v = id_col.value(mid);
            if v < doc_id {
                lo = mid + 1;
            } else {
                hi = mid;
            }
        }
        if lo < id_col.len() && id_col.value(lo) == doc_id {
            Some(lo)
        } else {
            None
        }
    }

    fn extract_doc(&self, batch_idx: usize, row: usize, doc_id: u64) -> Doc {
        let batch = &self.batches[batch_idx];
        Self::extract_doc_from_batch(batch, row, doc_id)
    }

    pub fn extract_doc_from_batch(batch: &RecordBatch, row: usize, doc_id: u64) -> Doc {
        let schema = batch.schema();

        let pk = batch.column_by_name("__pk__")
            .and_then(|col| col.as_any().downcast_ref::<StringArray>())
            .and_then(|arr| if arr.is_null(row) { None } else { Some(arr.value(row).to_string()) })
            .unwrap_or_default();

        let mut doc = Doc::new(pk);
        doc.doc_id = doc_id;

        for field in schema.fields() {
            let name = field.name();
            if name == "__doc_id__" || name == "__pk__" { continue; }

            if let Some(col) = batch.column_by_name(name) {
                if col.is_null(row) { continue; }

                // Vector fields stored with __vec__ prefix
                if let Some(vec_field) = name.strip_prefix("__vec__") {
                    if let Some(bin_col) = col.as_any().downcast_ref::<LargeBinaryArray>() {
                        if !bin_col.is_null(row) {
                            let bytes = bin_col.value(row);
                            if bytes.len() % 4 == 0 {
                                let floats: Vec<f32> = bytes.chunks_exact(4)
                                    .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
                                    .collect();
                                doc.fields.insert(vec_field.to_string(), Value::VecF32(floats));
                            }
                        }
                    }
                    continue;
                }

                // Binary vector fields stored with __bvec32__ / __bvec64__ prefixes
                if let Some(vec_field) = name.strip_prefix("__bvec32__") {
                    if let Some(bin_col) = col.as_any().downcast_ref::<LargeBinaryArray>() {
                        if !bin_col.is_null(row) {
                            let bytes = bin_col.value(row);
                            if bytes.len() % 4 == 0 {
                                let words: Vec<u32> = bytes.chunks_exact(4)
                                    .map(|b| u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
                                    .collect();
                                doc.fields.insert(vec_field.to_string(), Value::VecU32(words));
                            }
                        }
                    }
                    continue;
                }

                if let Some(vec_field) = name.strip_prefix("__bvec64__") {
                    if let Some(bin_col) = col.as_any().downcast_ref::<LargeBinaryArray>() {
                        if !bin_col.is_null(row) {
                            let bytes = bin_col.value(row);
                            if bytes.len() % 8 == 0 {
                                let words: Vec<u64> = bytes.chunks_exact(8)
                                    .map(|b| u64::from_le_bytes(b.try_into().unwrap()))
                                    .collect();
                                doc.fields.insert(vec_field.to_string(), Value::VecU64(words));
                            }
                        }
                    }
                    continue;
                }

                // Sparse vector fields stored with __svec__ prefix
                if let Some(vec_field) = name.strip_prefix("__svec__") {
                    if let Some(bin_col) = col.as_any().downcast_ref::<LargeBinaryArray>() {
                        if !bin_col.is_null(row) {
                            let bytes = bin_col.value(row);
                            if let Ok((indices, values)) = decode_sparse_f32(bytes) {
                                // reference parity: an encoded empty sparse vector is treated as not set.
                                if !indices.is_empty() && !values.is_empty() {
                                    doc.fields.insert(
                                        vec_field.to_string(),
                                        Value::SparseF32 { indices, values },
                                    );
                                }
                            }
                        }
                    }
                    continue;
                }

                let val = extract_scalar_value(col.as_ref(), row, field.data_type());
                if let Some(v) = val {
                    doc.fields.insert(name.clone(), v);
                }
            }
        }
        doc
    }

    pub fn len(&self) -> usize {
        self.doc_count
    }
}

fn compute_distance_bytes(
    bytes: &[u8],
    query: &[f32],
    metric: MetricType,
    q_norm: Option<f32>,
    q_sq_norm: Option<f32>,
) -> f32 {
    // Fast path: aligned little-endian f32 slice.
    if cfg!(target_endian = "little") && (bytes.as_ptr() as usize) % std::mem::align_of::<f32>() == 0 {
        let n = bytes.len() / 4;
        // SAFETY: alignment checked; length is multiple of 4; backing buffer lives with the Arrow batch.
        let v = unsafe { std::slice::from_raw_parts(bytes.as_ptr() as *const f32, n) };
        return match metric {
            MetricType::InnerProduct => -v.iter().zip(query.iter()).map(|(x, y)| x * y).sum::<f32>(),
            MetricType::MipsL2 => {
                let mut ip = 0.0f32;
                let mut u2 = 0.0f32;
                for (x, y) in v.iter().zip(query.iter()) {
                    ip += x * y;
                    u2 += x * x;
                }
                let v2 = q_sq_norm.unwrap_or_else(|| query.iter().map(|x| x * x).sum::<f32>());
                let denom = u2.max(v2);
                2.0 - 2.0 * ip / denom
            }
            MetricType::Cosine => {
                let dot = v.iter().zip(query.iter()).map(|(x, y)| x * y).sum::<f32>();
                let nv = v.iter().map(|x| x * x).sum::<f32>().sqrt();
                let nq = q_norm.unwrap_or_else(|| query.iter().map(|x| x * x).sum::<f32>().sqrt());
                let denom = nv * nq;
                if denom == 0.0 { 1.0 } else { 1.0 - dot / denom }
            }
            _ => v.iter().zip(query.iter()).map(|(x, y)| (x - y) * (x - y)).sum::<f32>(),
        };
    }

    // Portable fallback: decode per element.
    match metric {
        MetricType::InnerProduct => {
            let mut dot = 0.0f32;
            for (i, &q) in query.iter().enumerate() {
                let off = i * 4;
                let x = f32::from_le_bytes([bytes[off], bytes[off + 1], bytes[off + 2], bytes[off + 3]]);
                dot += x * q;
            }
            -dot
        }
        MetricType::MipsL2 => {
            let mut ip = 0.0f32;
            let mut u2 = 0.0f32;
            for (i, &q) in query.iter().enumerate() {
                let off = i * 4;
                let x = f32::from_le_bytes([bytes[off], bytes[off + 1], bytes[off + 2], bytes[off + 3]]);
                ip += x * q;
                u2 += x * x;
            }
            let v2 = q_sq_norm.unwrap_or_else(|| query.iter().map(|x| x * x).sum::<f32>());
            let denom = u2.max(v2);
            2.0 - 2.0 * ip / denom
        }
        MetricType::Cosine => {
            let mut dot = 0.0f32;
            let mut nv = 0.0f32;
            for (i, &q) in query.iter().enumerate() {
                let off = i * 4;
                let x = f32::from_le_bytes([bytes[off], bytes[off + 1], bytes[off + 2], bytes[off + 3]]);
                dot += x * q;
                nv += x * x;
            }
            let nv = nv.sqrt();
            let nq = q_norm.unwrap_or_else(|| query.iter().map(|x| x * x).sum::<f32>().sqrt());
            let denom = nv * nq;
            if denom == 0.0 { 1.0 } else { 1.0 - dot / denom }
        }
        _ => {
            let mut acc = 0.0f32;
            for (i, &q) in query.iter().enumerate() {
                let off = i * 4;
                let x = f32::from_le_bytes([bytes[off], bytes[off + 1], bytes[off + 2], bytes[off + 3]]);
                let d = x - q;
                acc += d * d;
            }
            acc
        }
    }
}

fn extract_scalar_value(col: &dyn Array, row: usize, dt: &ArrowType) -> Option<Value> {
    use ArrowType as AD;
    match dt {
        AD::Int8 => col.as_any().downcast_ref::<Int8Array>().map(|a| Value::I8(a.value(row))),
        AD::Int16 => col.as_any().downcast_ref::<Int16Array>().map(|a| Value::I16(a.value(row))),
        AD::Int32 => col.as_any().downcast_ref::<Int32Array>().map(|a| Value::I32(a.value(row))),
        AD::Int64 => col.as_any().downcast_ref::<Int64Array>().map(|a| Value::I64(a.value(row))),
        AD::UInt8 => col.as_any().downcast_ref::<UInt8Array>().map(|a| Value::U8(a.value(row))),
        AD::UInt16 => col.as_any().downcast_ref::<UInt16Array>().map(|a| Value::U16(a.value(row))),
        AD::UInt32 => col.as_any().downcast_ref::<UInt32Array>().map(|a| Value::U32(a.value(row))),
        AD::UInt64 => col.as_any().downcast_ref::<UInt64Array>().map(|a| Value::U64(a.value(row))),
        AD::Float16 => col.as_any().downcast_ref::<Float16Array>().map(|a| Value::F16(a.value(row))),
        AD::Float32 => col.as_any().downcast_ref::<Float32Array>().map(|a| Value::F32(a.value(row))),
        AD::Float64 => col.as_any().downcast_ref::<Float64Array>().map(|a| Value::F64(a.value(row))),
        AD::Boolean => col.as_any().downcast_ref::<BooleanArray>().map(|a| Value::Bool(a.value(row))),
        AD::Utf8 => col.as_any().downcast_ref::<StringArray>()
            .map(|a| Value::String(a.value(row).to_string())),
        AD::Binary => col
            .as_any()
            .downcast_ref::<BinaryArray>()
            .map(|a| Value::Bytes(a.value(row).to_vec())),
        AD::List(field) => {
            let list = col.as_any().downcast_ref::<ListArray>()?;
            if list.is_null(row) {
                return None;
            }
            let child = list.value(row);
            match field.data_type() {
                AD::Utf8 => {
                    let a = child.as_any().downcast_ref::<StringArray>()?;
                    let mut out: Vec<String> = Vec::with_capacity(a.len());
                    for i in 0..a.len() {
                        if !a.is_null(i) {
                            out.push(a.value(i).to_string());
                        }
                    }
                    Some(Value::ArrayString(out))
                }
                AD::Binary => {
                    let a = child.as_any().downcast_ref::<BinaryArray>()?;
                    let mut out: Vec<Vec<u8>> = Vec::with_capacity(a.len());
                    for i in 0..a.len() {
                        if !a.is_null(i) {
                            out.push(a.value(i).to_vec());
                        }
                    }
                    Some(Value::ArrayBinary(out))
                }
                AD::Boolean => {
                    let a = child.as_any().downcast_ref::<BooleanArray>()?;
                    let mut out: Vec<bool> = Vec::with_capacity(a.len());
                    for i in 0..a.len() {
                        if !a.is_null(i) {
                            out.push(a.value(i));
                        }
                    }
                    Some(Value::ArrayBool(out))
                }
                AD::Int32 => {
                    let a = child.as_any().downcast_ref::<Int32Array>()?;
                    Some(Value::ArrayI32(a.values().to_vec()))
                }
                AD::Int64 => {
                    let a = child.as_any().downcast_ref::<Int64Array>()?;
                    Some(Value::ArrayI64(a.values().to_vec()))
                }
                AD::UInt32 => {
                    let a = child.as_any().downcast_ref::<UInt32Array>()?;
                    Some(Value::ArrayU32(a.values().to_vec()))
                }
                AD::UInt64 => {
                    let a = child.as_any().downcast_ref::<UInt64Array>()?;
                    Some(Value::ArrayU64(a.values().to_vec()))
                }
                AD::Float32 => {
                    let a = child.as_any().downcast_ref::<Float32Array>()?;
                    Some(Value::ArrayF32(a.values().to_vec()))
                }
                AD::Float64 => {
                    let a = child.as_any().downcast_ref::<Float64Array>()?;
                    Some(Value::ArrayF64(a.values().to_vec()))
                }
                _ => None,
            }
        }
        _ => None,
    }
}

fn approx_value_size(v: &Value) -> usize {
    use std::mem::size_of;
    match v {
        Value::Null => 0,
        Value::Bool(_) => size_of::<bool>(),
        Value::I8(_) => size_of::<i8>(),
        Value::I16(_) => size_of::<i16>(),
        Value::I32(_) => size_of::<i32>(),
        Value::I64(_) => size_of::<i64>(),
        Value::U8(_) => size_of::<u8>(),
        Value::U16(_) => size_of::<u16>(),
        Value::U32(_) => size_of::<u32>(),
        Value::U64(_) => size_of::<u64>(),
        Value::F16(_) => size_of::<u16>(),
        Value::F32(_) => size_of::<f32>(),
        Value::F64(_) => size_of::<f64>(),
        Value::String(s) => s.len(),
        Value::Bytes(b) => b.len(),
        Value::VecBool(v) => v.len() * size_of::<bool>(),
        Value::VecI8(v) => v.len() * size_of::<i8>(),
        Value::VecI16(v) => v.len() * size_of::<i16>(),
        Value::VecI32(v) => v.len() * size_of::<i32>(),
        Value::VecI64(v) => v.len() * size_of::<i64>(),
        Value::VecU32(v) => v.len() * size_of::<u32>(),
        Value::VecU64(v) => v.len() * size_of::<u64>(),
        Value::VecF16(v) => v.len() * size_of::<u16>(),
        Value::VecF32(v) => v.len() * size_of::<f32>(),
        Value::VecF64(v) => v.len() * size_of::<f64>(),
        Value::VecString(v) => v.iter().map(String::len).sum(),
        Value::SparseF16 { indices, values } => {
            indices.len() * size_of::<u32>() + values.len() * size_of::<u16>()
        }
        Value::SparseF32 { indices, values } => {
            indices.len() * size_of::<u32>() + values.len() * size_of::<f32>()
        }
        Value::ArrayBinary(v) => v.iter().map(|b| b.len()).sum(),
        Value::ArrayI32(v) => v.len() * size_of::<i32>(),
        Value::ArrayI64(v) => v.len() * size_of::<i64>(),
        Value::ArrayU32(v) => v.len() * size_of::<u32>(),
        Value::ArrayU64(v) => v.len() * size_of::<u64>(),
        Value::ArrayBool(v) => v.len() * size_of::<bool>(),
        Value::ArrayF32(v) => v.len() * size_of::<f32>(),
        Value::ArrayF64(v) => v.len() * size_of::<f64>(),
        Value::ArrayString(v) => v.iter().map(String::len).sum(),
    }
}

fn encode_sparse_f32(indices: &[u32], values: &[f32]) -> Vec<u8> {
    use byteorder::{LittleEndian, WriteBytesExt};
    let n = indices.len().min(values.len());
    let mut buf = Vec::with_capacity(4 + n * 8);
    buf.write_u32::<LittleEndian>(n as u32).unwrap();
    for &idx in indices.iter().take(n) {
        buf.write_u32::<LittleEndian>(idx).unwrap();
    }
    for &val in values.iter().take(n) {
        buf.write_f32::<LittleEndian>(val).unwrap();
    }
    buf
}

/// Decode Finch's sparse vector encoding used in persisted forward stores.
///
/// Format:
/// - u32 count N (little-endian)
/// - N x u32 indices (little-endian)
/// - N x f32 values (little-endian)
pub fn decode_sparse_f32(bytes: &[u8]) -> ZResult<(Vec<u32>, Vec<f32>)> {
    use byteorder::{LittleEndian, ReadBytesExt};
    let mut cur = std::io::Cursor::new(bytes);
    let n = cur.read_u32::<LittleEndian>().map_err(|e| Status::io_error(e.to_string()))? as usize;
    let mut indices = Vec::with_capacity(n);
    for _ in 0..n {
        indices.push(cur.read_u32::<LittleEndian>().map_err(|e| Status::io_error(e.to_string()))?);
    }
    let mut values = Vec::with_capacity(n);
    for _ in 0..n {
        values.push(cur.read_f32::<LittleEndian>().map_err(|e| Status::io_error(e.to_string()))?);
    }
    Ok((indices, values))
}

#[cfg(test)]
mod tests {
    use super::*;
    use finch_types::{CollectionSchema, DataType, Doc, FieldSchema, MetricType};

    #[test]
    fn test_forward_ipc_is_chunked_and_mmap_lookup_works_across_batches() {
        let schema = CollectionSchema::new("test")
            .with_field(FieldSchema::new("emb", DataType::VectorFp32).with_dimension(4))
            .with_field(FieldSchema::new("emb16", DataType::VectorFp16).with_dimension(4))
            .with_field(FieldSchema::new("emb8", DataType::VectorInt8).with_dimension(4))
            .with_field(FieldSchema::new("label", DataType::String));

        let mut store = MemoryForwardStore::new(schema);
        let n = 5000usize;
        for i in 0..n {
            let doc_id = i as u64;
            let doc = Doc::new(format!("d{}", i))
                .set("emb", vec![1.0f32, 0.0, 0.0, 0.0])
                .set("emb16", vec![0.0f32, 1.0, 0.0, 0.0])
                .set("emb8", vec![0.0f32, 0.0, 1.0, 0.0])
                .set("label", "x");
            store.insert(doc_id, &doc).unwrap();
        }

        let path = std::env::temp_dir().join("finch_forward_ipc_chunk_test.arrow");
        let _ = std::fs::remove_file(&path);
        store.dump_to_ipc(&path).unwrap();

        // Validate the file contains multiple record batches (ceil(5000/4096) = 2).
        let f = std::fs::File::open(&path).unwrap();
        let reader = arrow::ipc::reader::FileReader::try_new(f, None).unwrap();
        let batch_count = reader.count();
        assert_eq!(batch_count, 2);

        // Validate MmapForwardStore can locate doc_ids that span batches.
        let mmap = MmapForwardStore::open(&path).unwrap();
        assert_eq!(mmap.len(), n);

        let ids = vec![0u64, 4095u64, 4096u64, 4999u64];
        let docs = mmap.get_by_doc_ids(&ids).unwrap();
        let got: Vec<String> = docs.into_iter().map(|d| d.unwrap().pk).collect();
        assert_eq!(got, vec!["d0", "d4095", "d4096", "d4999"]);

        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn test_mmap_forward_store_rejects_unsorted_doc_ids() {
        // Construct a minimal Arrow IPC file with an out-of-order __doc_id__ column.
        let schema = Arc::new(Schema::new(vec![
            Field::new("__doc_id__", ArrowType::UInt64, false),
            Field::new("__pk__", ArrowType::Utf8, false),
        ]));

        let doc_ids: UInt64Array = vec![2u64, 1u64].into();
        let pks: StringArray = vec![Some("a"), Some("b")].into();
        let batch = RecordBatch::try_new(
            schema.clone(),
            vec![Arc::new(doc_ids), Arc::new(pks)],
        )
        .unwrap();

        let path = std::env::temp_dir().join("finch_forward_unsorted_doc_ids.arrow");
        let _ = std::fs::remove_file(&path);
        let f = File::create(&path).unwrap();
        let mut writer = FileWriter::try_new(f, &schema).unwrap();
        writer.write(&batch).unwrap();
        writer.finish().unwrap();

        let err = match MmapForwardStore::open(&path) {
            Ok(_) => panic!("expected open to fail for unsorted doc ids"),
            Err(e) => e,
        };
        assert!(
            err.message.contains("strictly increasing"),
            "err={err:?}"
        );

        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn test_mmap_forward_store_compute_dense_distance_mips_l2_matches_reference_formula() {
        let schema = CollectionSchema::new("test")
            .with_field(FieldSchema::new("emb", DataType::VectorFp32).with_dimension(2));

        let mut store = MemoryForwardStore::new(schema);
        store
            .insert(0, &Doc::new("d0").set("emb", vec![3.0f32, 4.0]))
            .unwrap();
        store
            .insert(1, &Doc::new("d1").set("emb", vec![1.0f32, 0.0]))
            .unwrap();

        let path = std::env::temp_dir().join("finch_forward_mips_l2.arrow");
        let _ = std::fs::remove_file(&path);
        store.dump_to_ipc(&path).unwrap();

        let mmap = MmapForwardStore::open(&path).unwrap();
        let query = vec![1.0f32, 2.0];
        let ids = vec![0u64, 1u64];
        let dists = mmap
            .compute_dense_distance_by_doc_ids("emb", &query, MetricType::MipsL2, &ids)
            .unwrap();

        let expected0 = {
            let ip = 1.0f32 * 3.0 + 2.0 * 4.0;
            let u2 = 3.0f32 * 3.0 + 4.0 * 4.0;
            let v2 = 1.0f32 * 1.0 + 2.0 * 2.0;
            2.0 - 2.0 * ip / u2.max(v2)
        };
        let expected1 = {
            let ip = 1.0f32 * 1.0 + 2.0 * 0.0;
            let u2 = 1.0f32 * 1.0 + 0.0 * 0.0;
            let v2 = 1.0f32 * 1.0 + 2.0 * 2.0;
            2.0 - 2.0 * ip / u2.max(v2)
        };

        assert!((dists[0].unwrap() - expected0).abs() < 1e-6);
        assert!((dists[1].unwrap() - expected1).abs() < 1e-6);

        let _ = std::fs::remove_file(&path);
    }
}
