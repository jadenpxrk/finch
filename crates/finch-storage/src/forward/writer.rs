use super::*;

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
            // treat empty sparse vectors as "not set" (NULL) rather than
            // a present-but-empty vector.
            let bytes = doc
                .get_sparse_f32(field_name)
                .and_then(|(indices, values)| {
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
        let id_to_pos: HashMap<u64, usize> = self
            .doc_ids
            .iter()
            .cloned()
            .enumerate()
            .map(|(i, id)| (id, i))
            .collect();

        Ok(ids
            .iter()
            .map(|&id| {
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
                            doc.fields
                                .insert(field_name.clone(), Value::VecF32(vec.clone()));
                        }
                    }
                    for (field_name, values) in &self.sparse_vector_fields {
                        if let Some(Some(bytes)) = values.get(pos) {
                            if let Ok((indices, vals)) = decode_sparse_f32(bytes) {
                                doc.fields.insert(
                                    field_name.clone(),
                                    Value::SparseF32 {
                                        indices,
                                        values: vals,
                                    },
                                );
                            }
                        }
                    }
                    doc
                })
            })
            .collect())
    }

    /// Flush to Arrow IPC file (stores both scalar and vector fields)
    pub fn dump_to_ipc(&self, path: &Path) -> ZResult<()> {
        const MAX_BATCH_ROWS: usize = 4096; // kMaxRecordBatchNumRows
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
            writer
                .write(&batch)
                .map_err(|e| Status::io_error(e.to_string()))?;
            start = end;
        }
        writer
            .finish()
            .map_err(|e| Status::io_error(e.to_string()))?;

        // Best-effort durability: sync file contents before rename, then sync dir.
        if let Ok(f) = File::open(&tmp_path) {
            let _ = f.sync_all();
        }

        // Replace any existing file (Windows-compatible).
        let _ = std::fs::remove_file(path);
        std::fs::rename(&tmp_path, path).map_err(|e| Status::io_error(e.to_string()))?;
        self.dump_i64_pk_sidecar(path)?;

        if let Ok(dir) = File::open(parent) {
            let _ = dir.sync_all();
        }

        Ok(())
    }

    /// Flush to Parquet file (stores both scalar and vector fields).
    pub fn dump_to_parquet(&self, path: &Path) -> ZResult<()> {
        const MAX_BATCH_ROWS: usize = 4096; // match IPC chunking
        let schema = ipc_schema_for_collection(&self.collection_schema);
        let parent = path.parent().unwrap_or_else(|| Path::new("."));
        let file_name = path
            .file_name()
            .map(|s| s.to_string_lossy().to_string())
            .unwrap_or_else(|| "forward.parquet".to_string());
        let tmp_path = parent.join(format!("{}.tmp", file_name));

        let file = File::create(&tmp_path).map_err(|e| Status::io_error(e.to_string()))?;
        let props = WriterProperties::builder().build();
        let mut writer = ArrowWriter::try_new(file, schema.clone(), Some(props))
            .map_err(|e| Status::io_error(e.to_string()))?;

        let n = self.doc_ids.len();
        let mut start = 0usize;
        while start < n {
            let end = (start + MAX_BATCH_ROWS).min(n);
            let batch = self.build_record_batch_range(schema.clone(), start, end)?;
            writer
                .write(&batch)
                .map_err(|e| Status::io_error(e.to_string()))?;
            start = end;
        }
        writer
            .close()
            .map_err(|e| Status::io_error(e.to_string()))?;

        // Best-effort durability: sync file contents before rename, then sync dir.
        if let Ok(f) = File::open(&tmp_path) {
            let _ = f.sync_all();
        }

        // Replace any existing file (Windows-compatible).
        let _ = std::fs::remove_file(path);
        std::fs::rename(&tmp_path, path).map_err(|e| Status::io_error(e.to_string()))?;
        self.dump_i64_pk_sidecar(path)?;

        if let Ok(dir) = File::open(parent) {
            let _ = dir.sync_all();
        }

        Ok(())
    }

    fn dump_i64_pk_sidecar(&self, forward_path: &Path) -> ZResult<()> {
        let sidecar_path = pk_i64_sidecar_path(forward_path);
        let mut parsed_pks: Vec<i64> = Vec::with_capacity(self.pks.len());
        for pk in &self.pks {
            match pk.parse::<i64>() {
                Ok(v) => parsed_pks.push(v),
                Err(_) => {
                    let _ = std::fs::remove_file(&sidecar_path);
                    return Ok(());
                }
            }
        }

        let parent = forward_path.parent().unwrap_or_else(|| Path::new("."));
        let file_name = sidecar_path
            .file_name()
            .map(|s| s.to_string_lossy().to_string())
            .unwrap_or_else(|| "forward.pk_i64".to_string());
        let tmp_path = parent.join(format!("{}.tmp", file_name));
        let mut file = File::create(&tmp_path).map_err(|e| Status::io_error(e.to_string()))?;

        use std::io::Write;
        file.write_all(PK_I64_SIDECAR_MAGIC)
            .map_err(|e| Status::io_error(e.to_string()))?;
        file.write_all(&(self.doc_ids.len() as u64).to_le_bytes())
            .map_err(|e| Status::io_error(e.to_string()))?;
        for &doc_id in &self.doc_ids {
            file.write_all(&doc_id.to_le_bytes())
                .map_err(|e| Status::io_error(e.to_string()))?;
        }
        for pk in parsed_pks {
            file.write_all(&pk.to_le_bytes())
                .map_err(|e| Status::io_error(e.to_string()))?;
        }
        let _ = file.sync_all();

        let _ = std::fs::remove_file(&sidecar_path);
        std::fs::rename(&tmp_path, &sidecar_path).map_err(|e| Status::io_error(e.to_string()))?;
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
        let pk_arr: StringArray = self.pks[start..end]
            .iter()
            .map(|s| Some(s.as_str()))
            .collect();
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
                                if let Some(Value::I8(x)) = v {
                                    Some(*x)
                                } else {
                                    None
                                }
                            })
                        })
                        .collect();
                    (ArrowType::Int8, Arc::new(v))
                }
                DataType::Int16 => {
                    let v: Int16Array = (start..end)
                        .map(|i| {
                            col_values.get(i).and_then(|v| {
                                if let Some(Value::I16(x)) = v {
                                    Some(*x)
                                } else {
                                    None
                                }
                            })
                        })
                        .collect();
                    (ArrowType::Int16, Arc::new(v))
                }
                DataType::Int32 => {
                    let v: Int32Array = (start..end)
                        .map(|i| {
                            col_values
                                .get(i)
                                .and_then(|v| v.as_ref()?.as_i64().map(|x| x as i32))
                        })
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
                                if let Some(Value::U8(x)) = v {
                                    Some(*x)
                                } else {
                                    None
                                }
                            })
                        })
                        .collect();
                    (ArrowType::UInt8, Arc::new(v))
                }
                DataType::Uint16 => {
                    let v: UInt16Array = (start..end)
                        .map(|i| {
                            col_values.get(i).and_then(|v| {
                                if let Some(Value::U16(x)) = v {
                                    Some(*x)
                                } else {
                                    None
                                }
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
                                if let Some(Value::F16(x)) = v {
                                    Some(*x)
                                } else {
                                    None
                                }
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
                                if let Some(Value::Bool(b)) = v {
                                    Some(*b)
                                } else {
                                    None
                                }
                            })
                        })
                        .collect();
                    (ArrowType::Boolean, Arc::new(v))
                }
                DataType::Uint32 => {
                    let v: UInt32Array = (start..end)
                        .map(|i| {
                            col_values
                                .get(i)
                                .and_then(|v| v.as_ref()?.as_i64().map(|x| x as u32))
                        })
                        .collect();
                    (ArrowType::UInt32, Arc::new(v))
                }
                DataType::Uint64 => {
                    let v: UInt64Array = (start..end)
                        .map(|i| {
                            col_values
                                .get(i)
                                .and_then(|v| v.as_ref()?.as_i64().map(|x| x as u64))
                        })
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
        let id_to_pos: HashMap<u64, usize> = self
            .doc_ids
            .iter()
            .cloned()
            .enumerate()
            .map(|(i, id)| (id, i))
            .collect();

        Ok(ids
            .iter()
            .map(|&id| id_to_pos.get(&id).map(|&pos| self.pks[pos].clone()))
            .collect())
    }
}
