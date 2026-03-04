//! Inverted index for scalar field filtering (backed by fjall LSM-tree)

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use fjall::{Database, KeyspaceCreateOptions, PersistMode};
use roaring::RoaringTreemap;
use finch_types::{DataType, InvertIndexParams, Status, Value, ZResult};
use half::f16;

const NS_TERMS: u8 = 1;
const NS_REVERSED_TERMS: u8 = 2;
const NS_ARRAY_LEN: u8 = 3;
const NS_NULL: u8 = 4;
const NS_NONNULL: u8 = 5;
const VALUE_DELIM: u8 = 0;

static INV_RO_COUNTER: AtomicU64 = AtomicU64::new(0);

/// Temp directory that is deleted on drop.
struct CleanupDir(PathBuf);
impl Drop for CleanupDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn copy_dir_recursive(src: &Path, dst: &Path) -> ZResult<()> {
    std::fs::create_dir_all(dst).map_err(|e| Status::io_error(e.to_string()))?;
    for entry in std::fs::read_dir(src).map_err(|e| Status::io_error(e.to_string()))? {
        let entry = entry.map_err(|e| Status::io_error(e.to_string()))?;
        let src_path = entry.path();
        let dst_path = dst.join(entry.file_name());
        if src_path.is_dir() {
            copy_dir_recursive(&src_path, &dst_path)?;
        } else {
            std::fs::copy(&src_path, &dst_path).map_err(|e| Status::io_error(e.to_string()))?;
        }
    }
    Ok(())
}

fn array_element_type(dt: DataType) -> Option<DataType> {
    use DataType as D;
    match dt {
        D::ArrayBinary => Some(D::Bytes),
        D::ArrayString => Some(D::String),
        D::ArrayBool => Some(D::Bool),
        D::ArrayInt32 => Some(D::Int32),
        D::ArrayInt64 => Some(D::Int64),
        D::ArrayUint32 => Some(D::Uint32),
        D::ArrayUint64 => Some(D::Uint64),
        D::ArrayFp32 => Some(D::Float32),
        D::ArrayFp64 => Some(D::Float64),
        _ => None,
    }
}

fn is_array_type(dt: DataType) -> bool {
    array_element_type(dt).is_some()
}

/// Encode a field value to a byte key for the KV store.
/// Key format:
///   [field_name_len:2 little-endian][field_name_bytes][namespace:1]
///   [value_bytes][value_delim=0x00][doc_id:8 big-endian]
///
/// Notes:
/// - The DB is already per-field (`{field}_invert`), but we keep the field
///   header to make it easy to scan and to allow future multi-field storage.
/// - `namespace` separates forward terms from reversed terms (suffix search).
/// - `value_bytes` are encoded to preserve lexicographic ordering for numeric
///   range scans when `enable_range_optimization` is enabled.
fn encode_header(field: &str, namespace: u8) -> Vec<u8> {
    let mut key = Vec::new();
    let fn_bytes = field.as_bytes();
    key.extend_from_slice(&(fn_bytes.len() as u16).to_le_bytes());
    key.extend_from_slice(fn_bytes);
    key.push(namespace);
    key
}

fn encode_value_bytes_ordered(dt: DataType, value: &Value, out: &mut Vec<u8>) -> Option<()> {
    use DataType as D;
    match dt {
        D::Bool => match value {
            Value::Bool(b) => { out.push(*b as u8); Some(()) }
            _ => None,
        },
        D::Int8 => match value {
            Value::I8(v) => { out.push((*v as u8) ^ 0x80); Some(()) }
            _ => None,
        },
        D::Int16 => match value {
            Value::I16(v) => { out.extend_from_slice(&(((*v as u16) ^ 0x8000).to_be_bytes())); Some(()) }
            _ => None,
        },
        D::Int32 => match value {
            Value::I32(v) => { out.extend_from_slice(&(((*v as u32) ^ 0x8000_0000).to_be_bytes())); Some(()) }
            _ => None,
        },
        D::Int64 => match value {
            Value::I64(v) => { out.extend_from_slice(&(((*v as u64) ^ 0x8000_0000_0000_0000).to_be_bytes())); Some(()) }
            _ => None,
        },
        D::Uint8 => match value {
            Value::U8(v) => { out.push(*v); Some(()) }
            _ => None,
        },
        D::Uint16 => match value {
            Value::U16(v) => { out.extend_from_slice(&v.to_be_bytes()); Some(()) }
            _ => None,
        },
        D::Uint32 => match value {
            Value::U32(v) => { out.extend_from_slice(&v.to_be_bytes()); Some(()) }
            _ => None,
        },
        D::Uint64 => match value {
            Value::U64(v) => { out.extend_from_slice(&v.to_be_bytes()); Some(()) }
            _ => None,
        },
        D::Float16 => match value {
            Value::F16(v) => {
                let mut bits = v.to_bits();
                if bits == 0x8000 {
                    // Canonicalize -0.0 to +0.0 so equality lookups match float semantics.
                    bits = 0;
                }
                bits = if (bits & 0x8000) != 0 { !bits } else { bits ^ 0x8000 };
                out.extend_from_slice(&bits.to_be_bytes());
                Some(())
            }
            _ => None,
        },
        D::Float32 => match value {
            Value::F32(v) => {
                let mut bits = v.to_bits();
                if bits == 0x8000_0000 {
                    bits = 0;
                }
                bits = if (bits & 0x8000_0000) != 0 { !bits } else { bits ^ 0x8000_0000 };
                out.extend_from_slice(&bits.to_be_bytes());
                Some(())
            }
            _ => None,
        },
        D::Float64 => match value {
            Value::F64(v) => {
                let mut bits = v.to_bits();
                if bits == 0x8000_0000_0000_0000 {
                    bits = 0;
                }
                bits = if (bits & 0x8000_0000_0000_0000) != 0 { !bits } else { bits ^ 0x8000_0000_0000_0000 };
                out.extend_from_slice(&bits.to_be_bytes());
                Some(())
            }
            _ => None,
        },
        D::String => match value {
            Value::String(s) => {
                // Use raw bytes + a delimiter to ensure equality keys don't match prefixes.
                // (We assume no NUL bytes in stored strings.)
                if s.as_bytes().contains(&VALUE_DELIM) {
                    return None;
                }
                out.extend_from_slice(s.as_bytes());
                Some(())
            }
            _ => None,
        },
        D::Bytes | D::Binary => match value {
            Value::Bytes(b) => {
                // Length-prefix bytes because arbitrary bytes may contain VALUE_DELIM.
                out.extend_from_slice(&(b.len() as u32).to_le_bytes());
                out.extend_from_slice(b);
                Some(())
            }
            _ => None,
        },
        _ => None,
    }
}

fn encode_full_key(field: &str, namespace: u8, dt: DataType, value: &Value, doc_id: u64) -> Option<Vec<u8>> {
    let mut key = encode_header(field, namespace);
    encode_value_bytes_ordered(dt, value, &mut key)?;
    key.push(VALUE_DELIM);
    key.extend_from_slice(&doc_id.to_be_bytes());
    Some(key)
}

fn encode_marker_key(field: &str, namespace: u8, doc_id: u64) -> Vec<u8> {
    let mut key = encode_header(field, namespace);
    key.push(VALUE_DELIM);
    key.extend_from_slice(&doc_id.to_be_bytes());
    key
}

fn namespace_prefix(field: &str, namespace: u8) -> Vec<u8> {
    encode_header(field, namespace)
}

pub struct InvertIndex {
    db: Database,
    items: fjall::Keyspace,
    _ro_cleanup: Option<CleanupDir>,
    pub field_name: String,
    pub data_type: DataType,
    index_value_type: DataType,
    pub params: InvertIndexParams,
    enable_range_optimization_terms: bool,
    enable_range_optimization_array_len: bool,
    enable_extended_wildcard: bool,
}

impl InvertIndex {
    pub fn open(path: &Path, field_name: String, data_type: DataType, params: InvertIndexParams) -> ZResult<Self> {
        let db = Database::builder(path)
            .open()
            .map_err(|e| Status::io_error(e.to_string()))?;
        let items = db.keyspace("invert", || KeyspaceCreateOptions::default())
            .map_err(|e| Status::io_error(e.to_string()))?;
        let index_value_type = array_element_type(data_type).unwrap_or(data_type);
        let enable_range_optimization_terms = params.enable_range_optimization
            && !matches!(index_value_type, DataType::Bool);
        let enable_range_optimization_array_len = params.enable_range_optimization && is_array_type(data_type);
        let enable_extended_wildcard = params.enable_extended_wildcard
            && matches!(index_value_type, DataType::String);
        Ok(InvertIndex {
            db,
            items,
            _ro_cleanup: None,
            field_name,
            data_type,
            index_value_type,
            params,
            enable_range_optimization_terms,
            enable_range_optimization_array_len,
            enable_extended_wildcard,
        })
    }

    pub fn open_read_only(
        path: &Path,
        field_name: String,
        data_type: DataType,
        params: InvertIndexParams,
    ) -> ZResult<Self> {
        // fjall holds an exclusive lock per Database, so read-only opens
        // copy the database directory to a unique temp path.
        let seq = INV_RO_COUNTER.fetch_add(1, Ordering::Relaxed);
        let ro_name = format!("invert_ro_{}_{}", std::process::id(), seq);
        let dst = path.parent().unwrap_or(path).join(&ro_name);
        copy_dir_recursive(path, &dst)?;
        let db = Database::builder(&dst)
            .open()
            .map_err(|e| {
                let _ = std::fs::remove_dir_all(&dst);
                Status::io_error(e.to_string())
            })?;
        let items = db.keyspace("invert", || KeyspaceCreateOptions::default())
            .map_err(|e| Status::io_error(e.to_string()))?;
        let index_value_type = array_element_type(data_type).unwrap_or(data_type);
        let enable_range_optimization_terms = params.enable_range_optimization
            && !matches!(index_value_type, DataType::Bool);
        let enable_range_optimization_array_len = params.enable_range_optimization && is_array_type(data_type);
        let enable_extended_wildcard = params.enable_extended_wildcard
            && matches!(index_value_type, DataType::String);
        Ok(InvertIndex {
            db,
            items,
            _ro_cleanup: Some(CleanupDir(dst)),
            field_name,
            data_type,
            index_value_type,
            params,
            enable_range_optimization_terms,
            enable_range_optimization_array_len,
            enable_extended_wildcard,
        })
    }

    /// Flush all writes to disk so they survive reopen.
    pub fn sync(&self) -> ZResult<()> {
        self.db.persist(PersistMode::SyncAll)
            .map_err(|e| Status::io_error(e.to_string()))
    }

    // ── Write helpers ────────────────────────────────────────────────────

    fn put_kv(&self, key: &[u8], value: &[u8]) -> ZResult<()> {
        self.items.insert(key, value)
            .map_err(|e| Status::io_error(e.to_string()))
    }

    fn del_kv(&self, key: &[u8]) -> ZResult<()> {
        self.items.remove(key)
            .map_err(|e| Status::io_error(e.to_string()))
    }

    /// Iterate all keys starting with `prefix` and collect doc_ids into a bitmap.
    fn scan_prefix_doc_ids(&self, prefix: &[u8]) -> ZResult<RoaringTreemap> {
        let mut bitmap = RoaringTreemap::new();
        for item in self.items.prefix(prefix) {
            let k = item.key().map_err(|e| Status::io_error(e.to_string()))?;
            if k.len() < prefix.len() + 8 { continue; }
            let Ok(doc_id_bytes): Result<[u8; 8], _> = k[k.len()-8..].try_into() else { continue };
            let doc_id = u64::from_be_bytes(doc_id_bytes);
            bitmap.insert(doc_id);
        }
        Ok(bitmap)
    }

    // ── Public API ───────────────────────────────────────────────────────

    pub fn insert(&self, doc_id: u64, value: &Value) -> ZResult<()> {
        if is_array_type(self.data_type) {
            self.insert_array(doc_id, value)
        } else {
            self.insert_scalar(doc_id, value)
        }
    }

    pub fn delete(&self, doc_id: u64, value: &Value) -> ZResult<()> {
        if is_array_type(self.data_type) {
            self.delete_array(doc_id, value)
        } else {
            self.delete_scalar(doc_id, value)
        }
    }

    pub fn insert_null_marker(&self, doc_id: u64) -> ZResult<()> {
        let key = encode_marker_key(&self.field_name, NS_NULL, doc_id);
        self.put_kv(&key, b"")
    }

    pub fn delete_null_marker(&self, doc_id: u64) -> ZResult<()> {
        let key = encode_marker_key(&self.field_name, NS_NULL, doc_id);
        let _ = self.del_kv(&key);
        Ok(())
    }

    pub fn insert_nonnull_marker(&self, doc_id: u64) -> ZResult<()> {
        let key = encode_marker_key(&self.field_name, NS_NONNULL, doc_id);
        self.put_kv(&key, b"")
    }

    pub fn delete_nonnull_marker(&self, doc_id: u64) -> ZResult<()> {
        let key = encode_marker_key(&self.field_name, NS_NONNULL, doc_id);
        let _ = self.del_kv(&key);
        Ok(())
    }

    fn insert_scalar(&self, doc_id: u64, value: &Value) -> ZResult<()> {
        let key = encode_full_key(&self.field_name, NS_TERMS, self.index_value_type, value, doc_id)
            .ok_or_else(|| Status::invalid_argument("invert index: unsupported value for field"))?;
        self.put_kv(&key, b"")?;

        // Optional reversed-term index for suffix search.
        if self.enable_extended_wildcard && self.index_value_type == DataType::String {
            let Value::String(s) = value else { return Ok(()); };
            let rev: String = s.chars().rev().collect();
            let rev_val = Value::String(rev);
            if let Some(rev_key) = encode_full_key(
                &self.field_name,
                NS_REVERSED_TERMS,
                self.index_value_type,
                &rev_val,
                doc_id,
            ) {
                let _ = self.put_kv(&rev_key, b"");
            }
        }

        Ok(())
    }

    fn delete_scalar(&self, doc_id: u64, value: &Value) -> ZResult<()> {
        if let Some(key) = encode_full_key(&self.field_name, NS_TERMS, self.index_value_type, value, doc_id) {
            self.del_kv(&key)?;
        }

        if self.enable_extended_wildcard && self.index_value_type == DataType::String {
            if let Value::String(s) = value {
                let rev: String = s.chars().rev().collect();
                let rev_val = Value::String(rev);
                if let Some(rev_key) = encode_full_key(
                    &self.field_name,
                    NS_REVERSED_TERMS,
                    self.index_value_type,
                    &rev_val,
                    doc_id,
                ) {
                    let _ = self.del_kv(&rev_key);
                }
            }
        }

        Ok(())
    }

    fn insert_array_len(&self, doc_id: u64, len: u32) -> ZResult<()> {
        let v = Value::U32(len);
        let key = encode_full_key(&self.field_name, NS_ARRAY_LEN, DataType::Uint32, &v, doc_id)
            .ok_or_else(|| Status::invalid_argument("invert index: failed to encode array length"))?;
        self.put_kv(&key, b"")
    }

    fn delete_array_len(&self, doc_id: u64, len: u32) -> ZResult<()> {
        let v = Value::U32(len);
        if let Some(key) = encode_full_key(&self.field_name, NS_ARRAY_LEN, DataType::Uint32, &v, doc_id) {
            let _ = self.del_kv(&key);
        }
        Ok(())
    }

    fn insert_array(&self, doc_id: u64, value: &Value) -> ZResult<()> {
        match value {
            Value::ArrayBinary(items) => {
                self.insert_array_len(doc_id, items.len() as u32)?;
                for b in items {
                    self.insert_scalar(doc_id, &Value::Bytes(b.clone()))?;
                }
            }
            Value::ArrayString(items) => {
                self.insert_array_len(doc_id, items.len() as u32)?;
                for s in items {
                    self.insert_scalar(doc_id, &Value::String(s.clone()))?;
                }
            }
            Value::ArrayBool(items) => {
                self.insert_array_len(doc_id, items.len() as u32)?;
                for b in items {
                    self.insert_scalar(doc_id, &Value::Bool(*b))?;
                }
            }
            Value::ArrayI32(items) => {
                self.insert_array_len(doc_id, items.len() as u32)?;
                for x in items {
                    self.insert_scalar(doc_id, &Value::I32(*x))?;
                }
            }
            Value::ArrayI64(items) => {
                self.insert_array_len(doc_id, items.len() as u32)?;
                for x in items {
                    self.insert_scalar(doc_id, &Value::I64(*x))?;
                }
            }
            Value::ArrayU32(items) => {
                self.insert_array_len(doc_id, items.len() as u32)?;
                for x in items {
                    self.insert_scalar(doc_id, &Value::U32(*x))?;
                }
            }
            Value::ArrayU64(items) => {
                self.insert_array_len(doc_id, items.len() as u32)?;
                for x in items {
                    self.insert_scalar(doc_id, &Value::U64(*x))?;
                }
            }
            Value::ArrayF32(items) => {
                self.insert_array_len(doc_id, items.len() as u32)?;
                for x in items {
                    self.insert_scalar(doc_id, &Value::F32(*x))?;
                }
            }
            Value::ArrayF64(items) => {
                self.insert_array_len(doc_id, items.len() as u32)?;
                for x in items {
                    self.insert_scalar(doc_id, &Value::F64(*x))?;
                }
            }
            _ => {
                return Err(Status::invalid_argument(
                    "invert index: array field stored with non-array value",
                ));
            }
        }
        Ok(())
    }

    fn delete_array(&self, doc_id: u64, value: &Value) -> ZResult<()> {
        match value {
            Value::ArrayBinary(items) => {
                self.delete_array_len(doc_id, items.len() as u32)?;
                for b in items {
                    let _ = self.delete_scalar(doc_id, &Value::Bytes(b.clone()));
                }
            }
            Value::ArrayString(items) => {
                self.delete_array_len(doc_id, items.len() as u32)?;
                for s in items {
                    let _ = self.delete_scalar(doc_id, &Value::String(s.clone()));
                }
            }
            Value::ArrayBool(items) => {
                self.delete_array_len(doc_id, items.len() as u32)?;
                for b in items {
                    let _ = self.delete_scalar(doc_id, &Value::Bool(*b));
                }
            }
            Value::ArrayI32(items) => {
                self.delete_array_len(doc_id, items.len() as u32)?;
                for x in items {
                    let _ = self.delete_scalar(doc_id, &Value::I32(*x));
                }
            }
            Value::ArrayI64(items) => {
                self.delete_array_len(doc_id, items.len() as u32)?;
                for x in items {
                    let _ = self.delete_scalar(doc_id, &Value::I64(*x));
                }
            }
            Value::ArrayU32(items) => {
                self.delete_array_len(doc_id, items.len() as u32)?;
                for x in items {
                    let _ = self.delete_scalar(doc_id, &Value::U32(*x));
                }
            }
            Value::ArrayU64(items) => {
                self.delete_array_len(doc_id, items.len() as u32)?;
                for x in items {
                    let _ = self.delete_scalar(doc_id, &Value::U64(*x));
                }
            }
            Value::ArrayF32(items) => {
                self.delete_array_len(doc_id, items.len() as u32)?;
                for x in items {
                    let _ = self.delete_scalar(doc_id, &Value::F32(*x));
                }
            }
            Value::ArrayF64(items) => {
                self.delete_array_len(doc_id, items.len() as u32)?;
                for x in items {
                    let _ = self.delete_scalar(doc_id, &Value::F64(*x));
                }
            }
            _ => {}
        }
        Ok(())
    }

    /// Attempt to convert a filter literal into the exact `Value` variant that
    /// is stored for this field's `DataType`.
    ///
    /// Finch filter parsing uses wider numeric literal types (`I64`/`U64`/`F64`)
    /// while documents store the schema's exact scalar variant (e.g. `I32` for
    /// `DataType::Int32`). Invert-index lookups require exact byte-for-byte
    /// matches, so we normalize here for safe prefiltering.
    pub fn normalize_value(&self, value: &Value) -> Option<Value> {
        use DataType as D;

        if matches!(value, Value::Null) {
            return None;
        }

        match self.index_value_type {
            D::Bool => match value {
                Value::Bool(b) => Some(Value::Bool(*b)),
                _ => None,
            },
            D::String => match value {
                Value::String(s) => Some(Value::String(s.clone())),
                _ => None,
            },
            D::Int32 => normalize_i32(value).map(Value::I32),
            D::Int64 => normalize_i64(value).map(Value::I64),
            D::Uint32 => normalize_u32(value).map(Value::U32),
            D::Uint64 => normalize_u64(value).map(Value::U64),
            // inverted index supports float/double equality and range searches.
            // Keep normalization strict (finite only) to avoid NaN/Inf ordering surprises.
            D::Float16 => normalize_f16(value).map(Value::F16),
            D::Float32 => normalize_f32(value).map(Value::F32),
            D::Float64 => normalize_f64(value).map(Value::F64),
            D::Bytes | D::Binary => match value {
                Value::Bytes(b) => Some(Value::Bytes(b.clone())),
                _ => None,
            },
            _ => None,
        }
    }

    /// Equality lookup: return all doc_ids where field == value
    pub fn lookup_eq(&self, value: &Value) -> ZResult<RoaringTreemap> {
        let mut prefix = encode_header(&self.field_name, NS_TERMS);
        encode_value_bytes_ordered(self.index_value_type, value, &mut prefix)
            .ok_or_else(|| Status::invalid_argument("invert index: unsupported value for field"))?;
        prefix.push(VALUE_DELIM);
        self.scan_prefix_doc_ids(&prefix)
    }

    /// Inequality lookup: return all doc_ids where field != value.
    ///
    /// NULL does not match `!=` (SQL NULL semantics), so this
    /// lookup is anchored on the non-null marker set.
    pub fn lookup_ne(&self, value: &Value) -> ZResult<RoaringTreemap> {
        let mut bm = self.lookup_is_not_null()?;
        let eq = self.lookup_eq(value)?;
        bm -= &eq;
        Ok(bm)
    }

    pub fn lookup_is_null(&self) -> ZResult<RoaringTreemap> {
        self.lookup_marker(NS_NULL)
    }

    pub fn lookup_is_not_null(&self) -> ZResult<RoaringTreemap> {
        self.lookup_marker(NS_NONNULL)
    }

    fn lookup_marker(&self, namespace: u8) -> ZResult<RoaringTreemap> {
        let mut prefix = encode_header(&self.field_name, namespace);
        prefix.push(VALUE_DELIM);
        self.scan_prefix_doc_ids(&prefix)
    }

    pub fn lookup_lt(&self, value: &Value, include_eq: bool) -> ZResult<RoaringTreemap> {
        self.lookup_range_impl_bounded(None, Some((value, include_eq)), None)?
            .ok_or_else(|| Status::internal("lookup_lt: bounded lookup returned None"))
    }

    pub fn lookup_gt(&self, value: &Value, include_eq: bool) -> ZResult<RoaringTreemap> {
        self.lookup_range_impl_bounded(Some((value, include_eq)), None, None)?
            .ok_or_else(|| Status::internal("lookup_gt: bounded lookup returned None"))
    }

    /// Range lookup with an optional early-exit bound.
    ///
    /// When `max_hits` is `Some(n)`, the lookup returns `Ok(None)` as soon as it
    /// observes more than `n` matching doc IDs. This is used to implement
    /// Ratio heuristics (invert → forward scan).
    pub fn lookup_lt_bounded(
        &self,
        value: &Value,
        include_eq: bool,
        max_hits: Option<u64>,
    ) -> ZResult<Option<RoaringTreemap>> {
        self.lookup_range_impl_bounded(None, Some((value, include_eq)), max_hits)
    }

    pub fn lookup_gt_bounded(
        &self,
        value: &Value,
        include_eq: bool,
        max_hits: Option<u64>,
    ) -> ZResult<Option<RoaringTreemap>> {
        self.lookup_range_impl_bounded(Some((value, include_eq)), None, max_hits)
    }

    fn lookup_range_impl_bounded(
        &self,
        min: Option<(&Value, bool)>,
        max: Option<(&Value, bool)>,
        max_hits: Option<u64>,
    ) -> ZResult<Option<RoaringTreemap>> {
        if !self.enable_range_optimization_terms {
            return Err(Status::permission_denied("invert index range optimization is disabled"));
        }

        let ns_prefix = namespace_prefix(&self.field_name, NS_TERMS);
        let header_len = ns_prefix.len();

        let mut min_bytes: Option<Vec<u8>> = None;
        let mut max_bytes: Option<Vec<u8>> = None;

        if let Some((v, _)) = &min {
            let mut buf = Vec::new();
            encode_value_bytes_ordered(self.index_value_type, v, &mut buf)
                .ok_or_else(|| Status::invalid_argument("invert index: unsupported range literal"))?;
            min_bytes = Some(buf);
        }
        if let Some((v, _)) = &max {
            let mut buf = Vec::new();
            encode_value_bytes_ordered(self.index_value_type, v, &mut buf)
                .ok_or_else(|| Status::invalid_argument("invert index: unsupported range literal"))?;
            max_bytes = Some(buf);
        }

        let start_key = if let Some(b) = &min_bytes {
            let mut k = ns_prefix.clone();
            k.extend_from_slice(b);
            k.push(VALUE_DELIM);
            k.extend_from_slice(&0u64.to_be_bytes());
            k
        } else {
            ns_prefix.clone()
        };

        let mut bitmap = RoaringTreemap::new();
        let mut seen: u64 = 0;
        for item in self.items.range(start_key..) {
            let k = item.key().map_err(|e| Status::io_error(e.to_string()))?;
            if !k.starts_with(&ns_prefix) {
                break;
            }
            if k.len() < header_len + 1 + 8 {
                continue;
            }
            let doc_id_offset = k.len().saturating_sub(8);
            if doc_id_offset == 0 {
                continue;
            }
            let delim_pos = doc_id_offset.saturating_sub(1);
            if delim_pos < header_len || k[delim_pos] != VALUE_DELIM {
                continue;
            }
            let val_bytes = &k[header_len..delim_pos];

            if let Some(b) = &min_bytes {
                let (min_v, include_min) = min.unwrap();
                let _ = min_v;
                if !include_min && val_bytes == b.as_slice() {
                    continue;
                }
            }
            if let Some(b) = &max_bytes {
                let (_, include_max) = max.unwrap();
                match val_bytes.cmp(b.as_slice()) {
                    std::cmp::Ordering::Greater => break,
                    std::cmp::Ordering::Equal if !include_max => break,
                    _ => {}
                }
            }

            let Ok(doc_id_bytes): Result<[u8; 8], _> = k[doc_id_offset..].try_into() else { continue };
            let doc_id = u64::from_be_bytes(doc_id_bytes);
            bitmap.insert(doc_id);
            seen = seen.saturating_add(1);
            if let Some(max_hits) = max_hits {
                if seen > max_hits {
                    return Ok(None);
                }
            }
        }

        Ok(Some(bitmap))
    }

    /// Prefix lookup for string fields
    pub fn lookup_prefix(&self, prefix_str: &str) -> ZResult<RoaringTreemap> {
        if self.index_value_type != DataType::String || self.data_type != DataType::String {
            return Err(Status::invalid_argument("prefix lookup only valid for string fields"));
        }
        if prefix_str.as_bytes().contains(&VALUE_DELIM) {
            return Ok(RoaringTreemap::new());
        }

        let mut prefix = encode_header(&self.field_name, NS_TERMS);
        prefix.extend_from_slice(prefix_str.as_bytes());

        let mut bitmap = RoaringTreemap::new();
        for item in self.items.prefix(&prefix) {
            let k = item.key().map_err(|e| Status::io_error(e.to_string()))?;
            if k.len() < prefix.len() + 1 + 8 {
                continue;
            }
            let Ok(doc_id_bytes): Result<[u8; 8], _> = k[k.len()-8..].try_into() else { continue };
            let doc_id = u64::from_be_bytes(doc_id_bytes);
            bitmap.insert(doc_id);
        }
        Ok(bitmap)
    }

    pub fn lookup_suffix(&self, suffix_str: &str) -> ZResult<RoaringTreemap> {
        if !self.enable_extended_wildcard {
            return Err(Status::permission_denied("invert index extended wildcard is disabled"));
        }
        if self.index_value_type != DataType::String || self.data_type != DataType::String {
            return Err(Status::invalid_argument("suffix lookup only valid for string fields"));
        }
        if suffix_str.as_bytes().contains(&VALUE_DELIM) {
            return Ok(RoaringTreemap::new());
        }

        let mut prefix = encode_header(&self.field_name, NS_REVERSED_TERMS);
        let rev: String = suffix_str.chars().rev().collect();
        prefix.extend_from_slice(rev.as_bytes());

        let mut bitmap = RoaringTreemap::new();
        for item in self.items.prefix(&prefix) {
            let k = item.key().map_err(|e| Status::io_error(e.to_string()))?;
            if k.len() < prefix.len() + 1 + 8 {
                continue;
            }
            let Ok(doc_id_bytes): Result<[u8; 8], _> = k[k.len()-8..].try_into() else { continue };
            let doc_id = u64::from_be_bytes(doc_id_bytes);
            bitmap.insert(doc_id);
        }
        Ok(bitmap)
    }

    /// Array membership lookup: `CONTAIN_ANY` / `CONTAIN_ALL` / `NOT_CONTAIN_*`.
    ///
    /// Empty-list semantics (see .contain_empty_list. behaviors):
    /// - `contain_any ()` => false (empty result)
    /// - `contain_all ()` => `is not null`
    /// - `not contain_all ()` => false (empty result)
    /// - `not contain_any ()` => `is not null`
    pub fn lookup_contain_any(&self, values: &[Value]) -> ZResult<RoaringTreemap> {
        if !is_array_type(self.data_type) {
            return Err(Status::invalid_argument("contain lookup only valid for array fields"));
        }
        if values.is_empty() {
            return Ok(RoaringTreemap::new());
        }
        let mut out = RoaringTreemap::new();
        for v in values {
            out |= self.lookup_eq(v)?;
        }
        Ok(out)
    }

    pub fn lookup_contain_all(&self, values: &[Value]) -> ZResult<RoaringTreemap> {
        if !is_array_type(self.data_type) {
            return Err(Status::invalid_argument("contain lookup only valid for array fields"));
        }
        if values.is_empty() {
            return self.lookup_is_not_null();
        }
        let mut it = values.iter();
        let first = it.next().expect("values is non-empty");
        let mut out = self.lookup_eq(first)?;
        for v in it {
            out &= self.lookup_eq(v)?;
        }
        Ok(out)
    }

    pub fn lookup_not_contain_any(&self, values: &[Value]) -> ZResult<RoaringTreemap> {
        if !is_array_type(self.data_type) {
            return Err(Status::invalid_argument("contain lookup only valid for array fields"));
        }
        if values.is_empty() {
            return self.lookup_is_not_null();
        }
        let mut out = self.lookup_is_not_null()?;
        let any = self.lookup_contain_any(values)?;
        out -= &any;
        Ok(out)
    }

    pub fn lookup_not_contain_all(&self, values: &[Value]) -> ZResult<RoaringTreemap> {
        if !is_array_type(self.data_type) {
            return Err(Status::invalid_argument("contain lookup only valid for array fields"));
        }
        if values.is_empty() {
            return Ok(RoaringTreemap::new());
        }
        let mut out = self.lookup_is_not_null()?;
        let all = self.lookup_contain_all(values)?;
        out -= &all;
        Ok(out)
    }

    /// Contains substring lookup (linear scan - expensive)
    pub fn lookup_contains(&self, substr: &str) -> ZResult<RoaringTreemap> {
        if self.index_value_type != DataType::String || self.data_type != DataType::String {
            return Err(Status::invalid_argument("contains lookup only valid for string fields"));
        }

        let ns_prefix = namespace_prefix(&self.field_name, NS_TERMS);
        let header_len = ns_prefix.len();

        let mut bitmap = RoaringTreemap::new();
        for item in self.items.prefix(&ns_prefix) {
            let k = item.key().map_err(|e| Status::io_error(e.to_string()))?;
            if k.len() < header_len + 1 + 8 { continue; }
            let doc_id_offset = k.len() - 8;
            let delim_pos = doc_id_offset - 1;
            if k[delim_pos] != VALUE_DELIM { continue; }
            let val_bytes = &k[header_len..delim_pos];
            let Ok(s) = std::str::from_utf8(val_bytes) else { continue; };
            if !s.contains(substr) { continue; }
            let Ok(doc_id_bytes): Result<[u8; 8], _> = k[doc_id_offset..].try_into() else { continue };
            let doc_id = u64::from_be_bytes(doc_id_bytes);
            bitmap.insert(doc_id);
        }
        Ok(bitmap)
    }

    pub fn lookup_array_len_eq(&self, len: u32) -> ZResult<RoaringTreemap> {
        if !is_array_type(self.data_type) {
            return Err(Status::invalid_argument("array_len lookup only valid for array fields"));
        }
        let mut prefix = encode_header(&self.field_name, NS_ARRAY_LEN);
        let v = Value::U32(len);
        encode_value_bytes_ordered(DataType::Uint32, &v, &mut prefix)
            .ok_or_else(|| Status::invalid_argument("invert index: unsupported array_len literal"))?;
        prefix.push(VALUE_DELIM);
        self.scan_prefix_doc_ids(&prefix)
    }

    pub fn lookup_array_len_ne(&self, len: u32) -> ZResult<RoaringTreemap> {
        if !is_array_type(self.data_type) {
            return Err(Status::invalid_argument("array_len lookup only valid for array fields"));
        }
        let mut bm = self.lookup_is_not_null()?;
        let eq = self.lookup_array_len_eq(len)?;
        bm -= &eq;
        Ok(bm)
    }

    pub fn lookup_array_len_lt(&self, len: u32, include_eq: bool) -> ZResult<RoaringTreemap> {
        if !is_array_type(self.data_type) {
            return Err(Status::invalid_argument("array_len lookup only valid for array fields"));
        }
        self.lookup_array_len_range_bounded(None, Some((len, include_eq)), None)?
            .ok_or_else(|| Status::internal("lookup_array_len_lt: bounded lookup returned None"))
    }

    pub fn lookup_array_len_gt(&self, len: u32, include_eq: bool) -> ZResult<RoaringTreemap> {
        if !is_array_type(self.data_type) {
            return Err(Status::invalid_argument("array_len lookup only valid for array fields"));
        }
        self.lookup_array_len_range_bounded(Some((len, include_eq)), None, None)?
            .ok_or_else(|| Status::internal("lookup_array_len_gt: bounded lookup returned None"))
    }

    pub fn lookup_array_len_lt_bounded(
        &self,
        len: u32,
        include_eq: bool,
        max_hits: Option<u64>,
    ) -> ZResult<Option<RoaringTreemap>> {
        if !is_array_type(self.data_type) {
            return Err(Status::invalid_argument("array_len lookup only valid for array fields"));
        }
        self.lookup_array_len_range_bounded(None, Some((len, include_eq)), max_hits)
    }

    pub fn lookup_array_len_gt_bounded(
        &self,
        len: u32,
        include_eq: bool,
        max_hits: Option<u64>,
    ) -> ZResult<Option<RoaringTreemap>> {
        if !is_array_type(self.data_type) {
            return Err(Status::invalid_argument("array_len lookup only valid for array fields"));
        }
        self.lookup_array_len_range_bounded(Some((len, include_eq)), None, max_hits)
    }

    fn lookup_array_len_range_bounded(
        &self,
        min: Option<(u32, bool)>,
        max: Option<(u32, bool)>,
        max_hits: Option<u64>,
    ) -> ZResult<Option<RoaringTreemap>> {
        if !self.enable_range_optimization_array_len {
            return Err(Status::permission_denied("invert index range optimization is disabled"));
        }

        let ns_prefix = namespace_prefix(&self.field_name, NS_ARRAY_LEN);
        let header_len = ns_prefix.len();

        let mut min_bytes: Option<Vec<u8>> = None;
        let mut max_bytes: Option<Vec<u8>> = None;

        if let Some((v, _)) = min {
            let mut buf = Vec::new();
            let vv = Value::U32(v);
            encode_value_bytes_ordered(DataType::Uint32, &vv, &mut buf)
                .ok_or_else(|| Status::invalid_argument("invert index: unsupported array_len literal"))?;
            min_bytes = Some(buf);
        }
        if let Some((v, _)) = max {
            let mut buf = Vec::new();
            let vv = Value::U32(v);
            encode_value_bytes_ordered(DataType::Uint32, &vv, &mut buf)
                .ok_or_else(|| Status::invalid_argument("invert index: unsupported array_len literal"))?;
            max_bytes = Some(buf);
        }

        let start_key = if let Some(b) = &min_bytes {
            let mut k = ns_prefix.clone();
            k.extend_from_slice(b);
            k.push(VALUE_DELIM);
            k.extend_from_slice(&0u64.to_be_bytes());
            k
        } else {
            ns_prefix.clone()
        };

        let mut bitmap = RoaringTreemap::new();
        let mut seen: u64 = 0;
        for item in self.items.range(start_key..) {
            let k = item.key().map_err(|e| Status::io_error(e.to_string()))?;
            if !k.starts_with(&ns_prefix) {
                break;
            }
            if k.len() < header_len + 1 + 8 {
                continue;
            }
            let doc_id_offset = k.len().saturating_sub(8);
            if doc_id_offset == 0 {
                continue;
            }
            let delim_pos = doc_id_offset.saturating_sub(1);
            if delim_pos < header_len || k[delim_pos] != VALUE_DELIM {
                continue;
            }
            let val_bytes = &k[header_len..delim_pos];

            if let Some(b) = &min_bytes {
                let (_, include_min) = min.unwrap();
                if !include_min && val_bytes == b.as_slice() {
                    continue;
                }
            }
            if let Some(b) = &max_bytes {
                let (_, include_max) = max.unwrap();
                match val_bytes.cmp(b.as_slice()) {
                    std::cmp::Ordering::Greater => break,
                    std::cmp::Ordering::Equal if !include_max => break,
                    _ => {}
                }
            }

            let Ok(doc_id_bytes): Result<[u8; 8], _> = k[doc_id_offset..].try_into() else { continue };
            let doc_id = u64::from_be_bytes(doc_id_bytes);
            bitmap.insert(doc_id);
            seen = seen.saturating_add(1);
            if let Some(max_hits) = max_hits {
                if seen > max_hits {
                    return Ok(None);
                }
            }
        }

        Ok(Some(bitmap))
    }
}

fn normalize_i32(v: &Value) -> Option<i32> {
    match v {
        Value::I32(x) => Some(*x),
        Value::I64(x) => i32::try_from(*x).ok(),
        Value::U32(x) => i32::try_from(*x).ok(),
        Value::U64(x) => i32::try_from(*x).ok(),
        Value::F32(x) => {
            if x.is_finite() && x.fract() == 0.0 {
                i32::try_from(*x as i64).ok()
            } else {
                None
            }
        }
        Value::F64(x) => {
            if x.is_finite() && x.fract() == 0.0 {
                i32::try_from(*x as i64).ok()
            } else {
                None
            }
        }
        _ => None,
    }
}

fn normalize_i64(v: &Value) -> Option<i64> {
    match v {
        Value::I64(x) => Some(*x),
        Value::I32(x) => Some(*x as i64),
        Value::U32(x) => Some(*x as i64),
        Value::U64(x) => i64::try_from(*x).ok(),
        Value::F32(x) => {
            if x.is_finite() && x.fract() == 0.0 {
                Some(*x as i64)
            } else {
                None
            }
        }
        Value::F64(x) => {
            if x.is_finite() && x.fract() == 0.0 {
                Some(*x as i64)
            } else {
                None
            }
        }
        _ => None,
    }
}

fn normalize_u32(v: &Value) -> Option<u32> {
    match v {
        Value::U32(x) => Some(*x),
        Value::U64(x) => u32::try_from(*x).ok(),
        Value::I32(x) => u32::try_from(*x).ok(),
        Value::I64(x) => u32::try_from(*x).ok(),
        Value::F32(x) => {
            if x.is_finite() && *x >= 0.0 && x.fract() == 0.0 {
                u32::try_from(*x as u64).ok()
            } else {
                None
            }
        }
        Value::F64(x) => {
            if x.is_finite() && *x >= 0.0 && x.fract() == 0.0 {
                u32::try_from(*x as u64).ok()
            } else {
                None
            }
        }
        _ => None,
    }
}

fn normalize_u64(v: &Value) -> Option<u64> {
    match v {
        Value::U64(x) => Some(*x),
        Value::U32(x) => Some(*x as u64),
        Value::I32(x) => u64::try_from(*x).ok(),
        Value::I64(x) => u64::try_from(*x).ok(),
        Value::F32(x) => {
            if x.is_finite() && *x >= 0.0 && x.fract() == 0.0 {
                Some(*x as u64)
            } else {
                None
            }
        }
        Value::F64(x) => {
            if x.is_finite() && *x >= 0.0 && x.fract() == 0.0 {
                Some(*x as u64)
            } else {
                None
            }
        }
        _ => None,
    }
}

fn normalize_f16(v: &Value) -> Option<f16> {
    let f = normalize_f64(v)?;
    if !f.is_finite() {
        return None;
    }
    let f32v = f as f32;
    if !f32v.is_finite() {
        return None;
    }
    Some(f16::from_f32(f32v))
}

fn normalize_f32(v: &Value) -> Option<f32> {
    let f = normalize_f64(v)?;
    if !f.is_finite() {
        return None;
    }
    let f32v = f as f32;
    if !f32v.is_finite() {
        return None;
    }
    Some(f32v)
}

fn normalize_f64(v: &Value) -> Option<f64> {
    let f = match v {
        Value::F64(x) => Some(*x),
        Value::F32(x) => Some(*x as f64),
        Value::F16(x) => Some(x.to_f32() as f64),
        Value::I8(x) => Some(*x as f64),
        Value::I16(x) => Some(*x as f64),
        Value::I32(x) => Some(*x as f64),
        Value::I64(x) => Some(*x as f64),
        Value::U8(x) => Some(*x as f64),
        Value::U16(x) => Some(*x as f64),
        Value::U32(x) => Some(*x as f64),
        Value::U64(x) => Some(*x as f64),
        _ => None,
    }?;

    // Canonicalize -0.0 to +0.0. This avoids producing a distinct key
    // for values that are equal under normal float equality semantics.
    if f == 0.0 {
        Some(0.0)
    } else {
        Some(f)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;

    fn temp_db_dir(name: &str) -> std::path::PathBuf {
        let mut p = std::env::temp_dir();
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        p.push(format!("finch_invert_test_{}_{}", name, nanos));
        p
    }

    #[test]
    fn test_lookup_eq_string_is_exact_not_prefix() {
        let path = temp_db_dir("lookup_eq_string_exact");
        fs::create_dir_all(&path).unwrap();

        let idx = InvertIndex::open(
            &path,
            "tag".to_string(),
            DataType::String,
            InvertIndexParams::default(),
        )
        .unwrap();
        idx.insert(1, &Value::String("a".to_string())).unwrap();
        idx.insert(2, &Value::String("ab".to_string())).unwrap();

        let bm = idx.lookup_eq(&Value::String("a".to_string())).unwrap();
        assert!(bm.contains(1));
        assert!(!bm.contains(2));

        let _ = fs::remove_dir_all(&path);
    }

    #[test]
    fn test_lookup_range_bounded_early_exits() {
        let path = temp_db_dir("lookup_range_bounded");
        fs::create_dir_all(&path).unwrap();

        let idx = InvertIndex::open(
            &path,
            "n".to_string(),
            DataType::Int32,
            InvertIndexParams {
                enable_range_optimization: true,
                enable_extended_wildcard: false,
            },
        )
        .unwrap();

        for i in 0..10 {
            idx.insert(i as u64, &Value::I32(i)).unwrap();
        }

        // Bound smaller than match count => returns None (caller should fall back).
        let res = idx
            .lookup_lt_bounded(&Value::I32(100), true, Some(2))
            .unwrap();
        assert!(res.is_none());

        // Large enough bound => returns a bitmap.
        let res = idx
            .lookup_lt_bounded(&Value::I32(3), false, Some(10))
            .unwrap()
            .unwrap();
        assert!(res.contains(0));
        assert!(res.contains(1));
        assert!(res.contains(2));
        assert!(!res.contains(3));

        let _ = fs::remove_dir_all(&path);
    }

    #[test]
    fn test_array_field_indexes_elements_and_length() {
        let path = temp_db_dir("array_string_elements");
        fs::create_dir_all(&path).unwrap();

        let idx = InvertIndex::open(
            &path,
            "tags".to_string(),
            DataType::ArrayString,
            InvertIndexParams::default(),
        )
        .unwrap();

        idx.insert(
            1,
            &Value::ArrayString(vec!["a".to_string(), "b".to_string()]),
        )
        .unwrap();
        idx.insert(2, &Value::ArrayString(vec!["b".to_string()]))
            .unwrap();

        let bm_a = idx.lookup_eq(&Value::String("a".to_string())).unwrap();
        assert!(bm_a.contains(1));
        assert!(!bm_a.contains(2));

        let bm_b = idx.lookup_eq(&Value::String("b".to_string())).unwrap();
        assert!(bm_b.contains(1));
        assert!(bm_b.contains(2));

        let len2 = idx.lookup_array_len_eq(2).unwrap();
        assert!(len2.contains(1));
        assert!(!len2.contains(2));

        let _ = fs::remove_dir_all(&path);
    }

    #[test]
    fn test_array_len_range_is_bounded() {
        let path = temp_db_dir("array_len_bounded");
        fs::create_dir_all(&path).unwrap();

        let idx = InvertIndex::open(
            &path,
            "xs".to_string(),
            DataType::ArrayInt32,
            InvertIndexParams {
                enable_range_optimization: true,
                enable_extended_wildcard: false,
            },
        )
        .unwrap();

        for i in 0..10u32 {
            let items: Vec<i32> = (0..i).map(|v| v as i32).collect();
            idx.insert(100 + (i as u64), &Value::ArrayI32(items))
                .unwrap();
        }

        // This would match most docs; bounded lookup should early-exit.
        let res = idx.lookup_array_len_gt_bounded(0, true, Some(2)).unwrap();
        assert!(res.is_none());

        // Small range with enough headroom should return a bitmap.
        let bm = idx.lookup_array_len_lt_bounded(3, false, Some(10)).unwrap().unwrap();
        // lengths 0,1,2 match
        assert!(bm.contains(100));
        assert!(bm.contains(101));
        assert!(bm.contains(102));
        assert!(!bm.contains(103));

        let _ = fs::remove_dir_all(&path);
    }

    #[test]
    fn test_lookup_range_float32_orders_negatives_correctly() {
        let path = temp_db_dir("lookup_range_f32_neg");
        fs::create_dir_all(&path).unwrap();

        let idx = InvertIndex::open(
            &path,
            "x".to_string(),
            DataType::Float32,
            InvertIndexParams {
                enable_range_optimization: true,
                enable_extended_wildcard: false,
            },
        )
        .unwrap();

        let vals = [-2.0f32, -1.0, 0.0, 1.0, 2.0];
        for (doc_id, v) in vals.iter().enumerate() {
            idx.insert(doc_id as u64, &Value::F32(*v)).unwrap();
            idx.insert_nonnull_marker(doc_id as u64).unwrap();
        }

        // x < 0 should match the two negative docs.
        let bm = idx.lookup_lt(&Value::F32(0.0), false).unwrap();
        assert!(bm.contains(0));
        assert!(bm.contains(1));
        assert!(!bm.contains(2));
        assert!(!bm.contains(3));
        assert!(!bm.contains(4));

        // x >= 0 should match 0,1,2.
        let bm = idx.lookup_gt(&Value::F32(0.0), true).unwrap();
        assert!(!bm.contains(0));
        assert!(!bm.contains(1));
        assert!(bm.contains(2));
        assert!(bm.contains(3));
        assert!(bm.contains(4));

        let _ = fs::remove_dir_all(&path);
    }

    #[test]
    fn test_float_negative_zero_is_canonicalized_for_equality() {
        let path = temp_db_dir("float_neg_zero_eq");
        fs::create_dir_all(&path).unwrap();

        let idx = InvertIndex::open(
            &path,
            "x".to_string(),
            DataType::Float32,
            InvertIndexParams {
                enable_range_optimization: true,
                enable_extended_wildcard: false,
            },
        )
        .unwrap();

        idx.insert(1, &Value::F32(-0.0)).unwrap();
        idx.insert(2, &Value::F32(0.0)).unwrap();

        let bm = idx.lookup_eq(&Value::F32(0.0)).unwrap();
        assert!(bm.contains(1));
        assert!(bm.contains(2));

        let bm = idx.lookup_eq(&Value::F32(-0.0)).unwrap();
        assert!(bm.contains(1));
        assert!(bm.contains(2));

        let norm = idx.normalize_value(&Value::F64(-0.0)).unwrap();
        assert!(matches!(norm, Value::F32(v) if v == 0.0));
        let bm = idx.lookup_eq(&norm).unwrap();
        assert!(bm.contains(1));
        assert!(bm.contains(2));

        let _ = fs::remove_dir_all(&path);
    }

    #[test]
    fn test_normalize_value_allows_float_prefilter_literals() {
        let path = temp_db_dir("normalize_float");
        fs::create_dir_all(&path).unwrap();

        let idx = InvertIndex::open(
            &path,
            "x".to_string(),
            DataType::Float32,
            InvertIndexParams {
                enable_range_optimization: true,
                enable_extended_wildcard: false,
            },
        )
        .unwrap();

        idx.insert(1, &Value::F32(3.0)).unwrap();
        idx.insert_nonnull_marker(1).unwrap();

        let norm = idx.normalize_value(&Value::F64(3.0)).unwrap();
        assert!(matches!(norm, Value::F32(v) if v == 3.0));

        let bm = idx.lookup_eq(&norm).unwrap();
        assert!(bm.contains(1));

        let _ = fs::remove_dir_all(&path);
    }

    #[test]
    fn test_lookup_ne_excludes_nulls_like_sql_semantics() {
        let path = temp_db_dir("lookup_ne_nulls");
        fs::create_dir_all(&path).unwrap();

        let idx = InvertIndex::open(
            &path,
            "x".to_string(),
            DataType::Int32,
            InvertIndexParams {
                enable_range_optimization: true,
                enable_extended_wildcard: false,
            },
        )
        .unwrap();

        idx.insert_null_marker(0).unwrap();
        idx.insert(1, &Value::I32(1)).unwrap();
        idx.insert_nonnull_marker(1).unwrap();
        idx.insert(2, &Value::I32(2)).unwrap();
        idx.insert_nonnull_marker(2).unwrap();

        let bm = idx.lookup_ne(&Value::I32(1)).unwrap();
        assert!(!bm.contains(0));
        assert!(!bm.contains(1));
        assert!(bm.contains(2));

        let _ = fs::remove_dir_all(&path);
    }
}
