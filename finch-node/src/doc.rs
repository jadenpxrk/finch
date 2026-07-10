use half::f16;
use napi::bindgen_prelude::*;
use napi_derive::napi;
use std::collections::HashMap;

#[napi(object)]
pub struct DocObject {
    pub pk: String,
    pub score: Option<f64>,
    pub fields: HashMap<String, serde_json::Value>,
}

pub(crate) fn docobject_to_doc(
    obj: DocObject,
    schema: &finch_types::CollectionSchema,
) -> Result<finch_types::Doc> {
    let mut doc = finch_types::Doc::new(obj.pk);
    doc.score = obj.score.unwrap_or(0.0) as f32;
    for (k, v) in obj.fields {
        let Some(fs) = schema.get_field(&k) else {
            return Err(napi::Error::from_reason(format!(
                "doc validate failed: field[{k}] does not exist in collection's schema"
            )));
        };
        let val = json_to_typed_value(v, fs.data_type)?;
        doc.fields.insert(k, val);
    }
    Ok(doc)
}

impl From<finch_types::Doc> for DocObject {
    fn from(doc: finch_types::Doc) -> Self {
        let fields = doc
            .fields
            .into_iter()
            .map(|(k, v)| (k, value_to_json(v)))
            .collect();
        DocObject {
            pk: doc.pk,
            score: Some(doc.score as f64),
            fields,
        }
    }
}

#[napi(object)]
pub struct VectorQueryOptions {
    pub field_name: String,
    pub query_vector: Vec<f64>,
    /// Binary32 query vector (Hamming); takes precedence over `query_vector` when non-empty.
    pub query_vector_u32: Option<Vec<u32>>,
    /// Binary64 query vector (Hamming), encoded as decimal strings to avoid JS number precision loss.
    /// Takes precedence over `query_vector` when non-empty.
    pub query_vector_u64: Option<Vec<String>>,
    pub topk: u32,
    pub filter: Option<String>,
    pub ef: Option<u32>,
    pub n_probe: Option<u32>,
    pub concurrency: Option<u32>,
    pub bf_pks: Option<Vec<String>>,
    pub radius: Option<f64>,
    pub is_linear: Option<bool>,
    pub use_refiner: Option<bool>,
    pub refiner_k: Option<u32>,
    pub refiner_scale_factor: Option<f64>,
    /// Sparse query indices (for sparse vector fields)
    pub sparse_indices: Option<Vec<u32>>,
    /// Sparse query values (for sparse vector fields)
    pub sparse_values: Option<Vec<f64>>,
    /// Include the stored vector in result docs
    pub include_vector: Option<bool>,
    /// Include internal doc_id in result docs
    pub include_doc_id: Option<bool>,
    /// Whitelist of field names to return:
    /// - `undefined` => all fields
    /// - `[]` => no fields
    /// - `["a", ...]` => selected fields
    pub output_fields: Option<Vec<String>>,
}

impl TryFrom<VectorQueryOptions> for finch_types::VectorQuery {
    type Error = napi::Error;

    fn try_from(opts: VectorQueryOptions) -> Result<Self> {
        let mut query_vector: Vec<f32> = opts.query_vector.into_iter().map(|x| x as f32).collect();
        let mut query_vector_u32: Vec<u32> = Vec::new();
        let mut query_vector_u64: Vec<u64> = Vec::new();

        if let Some(v) = opts.query_vector_u64.as_ref().filter(|v| !v.is_empty()) {
            query_vector.clear();
            query_vector_u64 = v
                .iter()
                .map(|s| {
                    s.parse::<u64>().map_err(|_| {
                        napi::Error::from_reason("queryVectorU64 contains an invalid u64 string")
                    })
                })
                .collect::<Result<Vec<u64>>>()?;
        } else if let Some(v) = opts.query_vector_u32.filter(|v| !v.is_empty()) {
            query_vector.clear();
            query_vector_u32 = v;
        }

        Ok(finch_types::VectorQuery {
            topk: opts.topk as usize,
            field_name: opts.field_name,
            id: None,
            query_vector,
            query_vector_u32,
            query_vector_u64,
            sparse_indices: opts.sparse_indices.unwrap_or_default(),
            sparse_values: opts
                .sparse_values
                .unwrap_or_default()
                .into_iter()
                .map(|x| x as f32)
                .collect(),
            filter: opts.filter,
            include_vector: opts.include_vector.unwrap_or(false),
            include_doc_id: opts.include_doc_id.unwrap_or(false),
            output_fields: opts.output_fields,
            query_params: finch_types::QueryParams {
                ef: opts.ef,
                n_probe: opts.n_probe,
                concurrency: opts.concurrency.map(|n| n as usize),
                bf_pks: opts.bf_pks,
                radius: opts.radius.map(|x| x as f32),
                is_linear: opts.is_linear,
                use_refiner: opts.use_refiner.unwrap_or(false),
                refiner_k: opts.refiner_k,
                refiner_scale_factor: opts.refiner_scale_factor.map(|x| x as f32),
            },
        })
    }
}

fn json_to_typed_value(
    v: serde_json::Value,
    dt: finch_types::DataType,
) -> Result<finch_types::Value> {
    use finch_types::{DataType as D, Value as V};

    fn err(expected: &str) -> napi::Error {
        napi::Error::from_reason(format!("invalid value: expected {expected}"))
    }

    fn num_i64(v: &serde_json::Value) -> Option<i64> {
        match v {
            serde_json::Value::Number(n) => n.as_i64(),
            _ => None,
        }
    }

    fn num_u64(v: &serde_json::Value) -> Option<u64> {
        match v {
            serde_json::Value::Number(n) => n.as_u64(),
            _ => None,
        }
    }

    fn num_f64(v: &serde_json::Value) -> Option<f64> {
        match v {
            serde_json::Value::Number(n) => n.as_f64(),
            _ => None,
        }
    }

    fn parse_u64_str(s: &str) -> Result<u64> {
        s.parse::<u64>()
            .map_err(|_| napi::Error::from_reason("invalid u64 string"))
    }

    fn parse_i64_str(s: &str) -> Result<i64> {
        s.parse::<i64>()
            .map_err(|_| napi::Error::from_reason("invalid i64 string"))
    }

    fn parse_u32_str(s: &str) -> Result<u32> {
        s.parse::<u32>()
            .map_err(|_| napi::Error::from_reason("invalid u32 string"))
    }

    fn parse_i32_str(s: &str) -> Result<i32> {
        s.parse::<i32>()
            .map_err(|_| napi::Error::from_reason("invalid i32 string"))
    }

    if matches!(v, serde_json::Value::Null) {
        return Ok(V::Null);
    }

    match dt {
        D::Bool => match v {
            serde_json::Value::Bool(b) => Ok(V::Bool(b)),
            _ => Err(err("bool")),
        },
        D::String => match v {
            serde_json::Value::String(s) => Ok(V::String(s)),
            _ => Err(err("string")),
        },
        D::Int8 => match v {
            serde_json::Value::Number(_) => {
                let Some(x) = num_i64(&v) else {
                    return Err(err("int8"));
                };
                if x < i8::MIN as i64 || x > i8::MAX as i64 {
                    return Err(napi::Error::from_reason("int8 out of range"));
                }
                Ok(V::I8(x as i8))
            }
            serde_json::Value::String(s) => {
                let x = parse_i64_str(&s)?;
                if x < i8::MIN as i64 || x > i8::MAX as i64 {
                    return Err(napi::Error::from_reason("int8 out of range"));
                }
                Ok(V::I8(x as i8))
            }
            _ => Err(err("int8")),
        },
        D::Int16 => match v {
            serde_json::Value::Number(_) => {
                let Some(x) = num_i64(&v) else {
                    return Err(err("int16"));
                };
                if x < i16::MIN as i64 || x > i16::MAX as i64 {
                    return Err(napi::Error::from_reason("int16 out of range"));
                }
                Ok(V::I16(x as i16))
            }
            serde_json::Value::String(s) => {
                let x = parse_i64_str(&s)?;
                if x < i16::MIN as i64 || x > i16::MAX as i64 {
                    return Err(napi::Error::from_reason("int16 out of range"));
                }
                Ok(V::I16(x as i16))
            }
            _ => Err(err("int16")),
        },
        D::Int32 => match v {
            serde_json::Value::Number(_) => {
                let Some(x) = num_i64(&v) else {
                    return Err(err("int32"));
                };
                if x < i32::MIN as i64 || x > i32::MAX as i64 {
                    return Err(napi::Error::from_reason("int32 out of range"));
                }
                Ok(V::I32(x as i32))
            }
            serde_json::Value::String(s) => Ok(V::I32(parse_i32_str(&s)?)),
            _ => Err(err("int32")),
        },
        D::Int64 => match v {
            serde_json::Value::Number(_) => {
                let Some(x) = num_i64(&v) else {
                    return Err(err("int64"));
                };
                Ok(V::I64(x))
            }
            serde_json::Value::String(s) => Ok(V::I64(parse_i64_str(&s)?)),
            _ => Err(err("int64")),
        },
        D::Uint8 => match v {
            serde_json::Value::Number(_) => {
                let Some(x) = num_u64(&v) else {
                    return Err(err("uint8"));
                };
                if x > u8::MAX as u64 {
                    return Err(napi::Error::from_reason("uint8 out of range"));
                }
                Ok(V::U8(x as u8))
            }
            serde_json::Value::String(s) => {
                let x = parse_u64_str(&s)?;
                if x > u8::MAX as u64 {
                    return Err(napi::Error::from_reason("uint8 out of range"));
                }
                Ok(V::U8(x as u8))
            }
            _ => Err(err("uint8")),
        },
        D::Uint16 => match v {
            serde_json::Value::Number(_) => {
                let Some(x) = num_u64(&v) else {
                    return Err(err("uint16"));
                };
                if x > u16::MAX as u64 {
                    return Err(napi::Error::from_reason("uint16 out of range"));
                }
                Ok(V::U16(x as u16))
            }
            serde_json::Value::String(s) => {
                let x = parse_u64_str(&s)?;
                if x > u16::MAX as u64 {
                    return Err(napi::Error::from_reason("uint16 out of range"));
                }
                Ok(V::U16(x as u16))
            }
            _ => Err(err("uint16")),
        },
        D::Uint32 => match v {
            serde_json::Value::Number(_) => {
                let Some(x) = num_u64(&v) else {
                    return Err(err("uint32"));
                };
                if x > u32::MAX as u64 {
                    return Err(napi::Error::from_reason("uint32 out of range"));
                }
                Ok(V::U32(x as u32))
            }
            serde_json::Value::String(s) => Ok(V::U32(parse_u32_str(&s)?)),
            _ => Err(err("uint32")),
        },
        D::Uint64 => match v {
            serde_json::Value::Number(_) => {
                let Some(x) = num_u64(&v) else {
                    return Err(err("uint64"));
                };
                Ok(V::U64(x))
            }
            serde_json::Value::String(s) => Ok(V::U64(parse_u64_str(&s)?)),
            _ => Err(err("uint64 (number or decimal string)")),
        },
        D::Float16 => match v {
            serde_json::Value::Number(_) => {
                let Some(x) = num_f64(&v) else {
                    return Err(err("float16"));
                };
                Ok(V::F16(f16::from_f32(x as f32)))
            }
            _ => Err(err("float16")),
        },
        D::Float32 => match v {
            serde_json::Value::Number(_) => {
                let Some(x) = num_f64(&v) else {
                    return Err(err("float32"));
                };
                Ok(V::F32(x as f32))
            }
            _ => Err(err("float32")),
        },
        D::Float64 => match v {
            serde_json::Value::Number(_) => {
                let Some(x) = num_f64(&v) else {
                    return Err(err("float64"));
                };
                Ok(V::F64(x))
            }
            _ => Err(err("float64")),
        },
        D::Bytes | D::Binary => match v {
            // Finch will normalize string -> bytes for binary fields before validation.
            serde_json::Value::String(s) => Ok(V::String(s)),
            serde_json::Value::Array(items) => {
                let mut out: Vec<u8> = Vec::with_capacity(items.len());
                for it in items {
                    let Some(x) = it.as_u64() else {
                        return Err(err("bytes (u8 array)"));
                    };
                    if x > u8::MAX as u64 {
                        return Err(napi::Error::from_reason("byte out of range"));
                    }
                    out.push(x as u8);
                }
                Ok(V::Bytes(out))
            }
            _ => Err(err("bytes (string or u8 array)")),
        },

        // Vectors
        D::VectorBinary32 => match v {
            serde_json::Value::Array(items) => {
                let mut out: Vec<u32> = Vec::with_capacity(items.len());
                for it in items {
                    let Some(x) = it.as_u64() else {
                        return Err(err("vector_binary32 (u32 array)"));
                    };
                    if x > u32::MAX as u64 {
                        return Err(napi::Error::from_reason("u32 out of range"));
                    }
                    out.push(x as u32);
                }
                Ok(V::VecU32(out))
            }
            _ => Err(err("vector_binary32 (u32 array)")),
        },
        D::VectorBinary64 => match v {
            serde_json::Value::Array(items) => {
                let mut out: Vec<u64> = Vec::with_capacity(items.len());
                for it in items {
                    match it {
                        serde_json::Value::String(s) => out.push(parse_u64_str(&s)?),
                        serde_json::Value::Number(n) => {
                            let Some(x) = n.as_u64() else {
                                return Err(err("vector_binary64 (u64 array)"));
                            };
                            out.push(x);
                        }
                        _ => return Err(err("vector_binary64 (u64 array)")),
                    }
                }
                Ok(V::VecU64(out))
            }
            _ => Err(err("vector_binary64 (u64 array)")),
        },

        // Dense vectors: for Node ergonomics, accept number arrays and store as VecF32.
        D::VectorFp16
        | D::VectorFp32
        | D::VectorFp64
        | D::VectorInt4
        | D::VectorInt8
        | D::VectorInt16
        | D::VectorBool
        | D::VectorInt32
        | D::VectorInt64
        | D::VectorUint32
        | D::VectorUint64 => match v {
            serde_json::Value::Array(items) => {
                let mut out: Vec<f32> = Vec::with_capacity(items.len());
                for it in items {
                    let Some(x) = it.as_f64() else {
                        return Err(err("vector (number array)"));
                    };
                    out.push(x as f32);
                }
                Ok(V::VecF32(out))
            }
            _ => Err(err("vector (number array)")),
        },

        // Sparse vectors: accept either {index: value, ...} map or {"indices":[...],"values":[...]} shape.
        D::SparseFp16 | D::SparseFp32 => match v {
            serde_json::Value::Object(map) => {
                if let (Some(idx_v), Some(val_v)) = (map.get("indices"), map.get("values")) {
                    let serde_json::Value::Array(idxs) = idx_v else {
                        return Err(err("sparse.indices (u32[])"));
                    };
                    let serde_json::Value::Array(vals) = val_v else {
                        return Err(err("sparse.values (number[])"));
                    };
                    if idxs.len() != vals.len() {
                        return Err(napi::Error::from_reason(
                            "sparse indices/values length mismatch",
                        ));
                    }
                    let mut indices: Vec<u32> = Vec::with_capacity(idxs.len());
                    let mut values: Vec<f32> = Vec::with_capacity(vals.len());
                    for (i, x) in idxs.iter().enumerate() {
                        let Some(ix) = x.as_u64() else {
                            return Err(err("sparse.indices (u32[])"));
                        };
                        if ix > u32::MAX as u64 {
                            return Err(napi::Error::from_reason("sparse index out of range"));
                        }
                        let Some(vx) = vals[i].as_f64() else {
                            return Err(err("sparse.values (number[])"));
                        };
                        indices.push(ix as u32);
                        values.push(vx as f32);
                    }
                    Ok(V::SparseF32 { indices, values })
                } else {
                    // Map form: {"1": 0.5, "2": 1.0}
                    let mut pairs: Vec<(u32, f32)> = Vec::with_capacity(map.len());
                    for (k, vv) in map {
                        let idx = k
                            .parse::<u32>()
                            .map_err(|_| err("sparse index key (u32 string)"))?;
                        let Some(val) = vv.as_f64() else {
                            return Err(err("sparse value (number)"));
                        };
                        pairs.push((idx, val as f32));
                    }
                    pairs.sort_by_key(|(i, _)| *i);
                    let (indices, values): (Vec<u32>, Vec<f32>) = pairs.into_iter().unzip();
                    Ok(V::SparseF32 { indices, values })
                }
            }
            _ => Err(err("sparse vector object")),
        },

        // Arrays
        D::ArrayBool => match v {
            serde_json::Value::Array(items) => {
                let mut out: Vec<bool> = Vec::with_capacity(items.len());
                for it in items {
                    let Some(b) = it.as_bool() else {
                        return Err(err("bool[]"));
                    };
                    out.push(b);
                }
                Ok(V::ArrayBool(out))
            }
            _ => Err(err("bool[]")),
        },
        D::ArrayString => match v {
            serde_json::Value::Array(items) => {
                let mut out: Vec<String> = Vec::with_capacity(items.len());
                for it in items {
                    let Some(s) = it.as_str() else {
                        return Err(err("string[]"));
                    };
                    out.push(s.to_string());
                }
                Ok(V::ArrayString(out))
            }
            _ => Err(err("string[]")),
        },
        D::ArrayInt32 => match v {
            serde_json::Value::Array(items) => {
                let mut out: Vec<i32> = Vec::with_capacity(items.len());
                for it in items {
                    let Some(x) = it.as_i64() else {
                        return Err(err("i32[]"));
                    };
                    if x < i32::MIN as i64 || x > i32::MAX as i64 {
                        return Err(napi::Error::from_reason("i32 out of range"));
                    }
                    out.push(x as i32);
                }
                Ok(V::ArrayI32(out))
            }
            _ => Err(err("i32[]")),
        },
        D::ArrayInt64 => match v {
            serde_json::Value::Array(items) => {
                let mut out: Vec<i64> = Vec::with_capacity(items.len());
                for it in items {
                    let Some(x) = it.as_i64() else {
                        return Err(err("i64[]"));
                    };
                    out.push(x);
                }
                Ok(V::ArrayI64(out))
            }
            _ => Err(err("i64[]")),
        },
        D::ArrayUint32 => match v {
            serde_json::Value::Array(items) => {
                let mut out: Vec<u32> = Vec::with_capacity(items.len());
                for it in items {
                    match it {
                        serde_json::Value::String(s) => out.push(parse_u32_str(&s)?),
                        serde_json::Value::Number(n) => {
                            let Some(x) = n.as_u64() else {
                                return Err(err("u32[]"));
                            };
                            if x > u32::MAX as u64 {
                                return Err(napi::Error::from_reason("u32 out of range"));
                            }
                            out.push(x as u32);
                        }
                        _ => return Err(err("u32[]")),
                    }
                }
                Ok(V::ArrayU32(out))
            }
            _ => Err(err("u32[]")),
        },
        D::ArrayUint64 => match v {
            serde_json::Value::Array(items) => {
                let mut out: Vec<u64> = Vec::with_capacity(items.len());
                for it in items {
                    match it {
                        serde_json::Value::String(s) => out.push(parse_u64_str(&s)?),
                        serde_json::Value::Number(n) => {
                            let Some(x) = n.as_u64() else {
                                return Err(err("u64[]"));
                            };
                            out.push(x);
                        }
                        _ => return Err(err("u64[]")),
                    }
                }
                Ok(V::ArrayU64(out))
            }
            _ => Err(err("u64[]")),
        },
        D::ArrayFp32 => match v {
            serde_json::Value::Array(items) => {
                let mut out: Vec<f32> = Vec::with_capacity(items.len());
                for it in items {
                    let Some(x) = it.as_f64() else {
                        return Err(err("f32[]"));
                    };
                    out.push(x as f32);
                }
                Ok(V::ArrayF32(out))
            }
            _ => Err(err("f32[]")),
        },
        D::ArrayFp64 => match v {
            serde_json::Value::Array(items) => {
                let mut out: Vec<f64> = Vec::with_capacity(items.len());
                for it in items {
                    let Some(x) = it.as_f64() else {
                        return Err(err("f64[]"));
                    };
                    out.push(x);
                }
                Ok(V::ArrayF64(out))
            }
            _ => Err(err("f64[]")),
        },
        D::ArrayBinary => match v {
            // Finch will normalize ArrayString -> ArrayBinary before validation.
            serde_json::Value::Array(items) => {
                // Accept string[] for convenience.
                if items.iter().all(|x| x.is_string()) {
                    let out = items
                        .into_iter()
                        .map(|x| x.as_str().unwrap_or_default().to_string())
                        .collect::<Vec<_>>();
                    return Ok(V::ArrayString(out));
                }
                // Accept u8[][].
                let mut out: Vec<Vec<u8>> = Vec::with_capacity(items.len());
                for it in items {
                    let serde_json::Value::Array(bytes) = it else {
                        return Err(err("array_binary (string[] or u8[][])"));
                    };
                    let mut one: Vec<u8> = Vec::with_capacity(bytes.len());
                    for b in bytes {
                        let Some(x) = b.as_u64() else {
                            return Err(err("array_binary element (u8[])"));
                        };
                        if x > u8::MAX as u64 {
                            return Err(napi::Error::from_reason("byte out of range"));
                        }
                        one.push(x as u8);
                    }
                    out.push(one);
                }
                Ok(V::ArrayBinary(out))
            }
            _ => Err(err("array_binary")),
        },

        _ => Err(napi::Error::from_reason(format!(
            "unsupported field data type for Node doc conversion: {dt:?}"
        ))),
    }
}

#[napi(object)]
pub struct GroupResultObject {
    pub group_value: serde_json::Value,
    pub docs: Vec<DocObject>,
}

impl From<finch_types::GroupResult> for GroupResultObject {
    fn from(r: finch_types::GroupResult) -> Self {
        GroupResultObject {
            group_value: value_to_json(r.group_value),
            docs: r.docs.into_iter().map(DocObject::from).collect(),
        }
    }
}

fn value_to_json(v: finch_types::Value) -> serde_json::Value {
    use finch_types::Value as V;
    match v {
        V::Null => serde_json::Value::Null,
        V::Bool(b) => serde_json::Value::Bool(b),
        V::I8(x) => serde_json::json!(x),
        V::I16(x) => serde_json::json!(x),
        V::I32(x) => serde_json::json!(x),
        V::I64(x) => serde_json::json!(x),
        V::U8(x) => serde_json::json!(x),
        V::U16(x) => serde_json::json!(x),
        V::U32(x) => serde_json::json!(x),
        // JS cannot represent all u64 integers exactly; encode as decimal string.
        V::U64(x) => serde_json::Value::String(x.to_string()),
        V::F16(x) => serde_json::json!(x.to_f32()),
        V::F32(x) => serde_json::json!(x),
        V::F64(x) => serde_json::json!(x),
        V::String(s) => serde_json::Value::String(s),
        // Encode bytes as a JSON number array (u8[]). This is lossless and
        // does not force a base64 convention onto users.
        V::Bytes(b) => serde_json::json!(b),

        // Dense vector types
        V::VecBool(v) => serde_json::json!(v),
        V::VecI8(v) => serde_json::json!(v),
        V::VecI16(v) => serde_json::json!(v),
        V::VecI32(v) => serde_json::json!(v),
        V::VecI64(v) => serde_json::json!(v),
        V::VecU32(v) => serde_json::json!(v),
        // u64 vectors are encoded as decimal strings to avoid JS precision loss.
        V::VecU64(v) => serde_json::json!(v.into_iter().map(|x| x.to_string()).collect::<Vec<_>>()),
        V::VecF16(v) => serde_json::json!(v.into_iter().map(|x| x.to_f32()).collect::<Vec<_>>()),
        V::VecF32(v) => serde_json::json!(v),
        V::VecF64(v) => serde_json::json!(v),
        V::VecString(v) => serde_json::json!(v),

        // Sparse vector types
        V::SparseF16 { indices, values } => {
            serde_json::json!({
                "indices": indices,
                "values": values.into_iter().map(|x| x.to_f32()).collect::<Vec<_>>(),
            })
        }
        V::SparseF32 { indices, values } => {
            serde_json::json!({
                "indices": indices,
                "values": values,
            })
        }

        // Array types
        V::ArrayBinary(v) => serde_json::json!(v),
        V::ArrayI32(v) => serde_json::json!(v),
        V::ArrayI64(v) => serde_json::json!(v),
        V::ArrayU32(v) => serde_json::json!(v),
        // u64 arrays are encoded as decimal strings to avoid JS precision loss.
        V::ArrayU64(v) => {
            serde_json::json!(v.into_iter().map(|x| x.to_string()).collect::<Vec<_>>())
        }
        V::ArrayBool(v) => serde_json::json!(v),
        V::ArrayF32(v) => serde_json::json!(v),
        V::ArrayF64(v) => serde_json::json!(v),
        V::ArrayString(v) => serde_json::json!(v),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;

    #[test]
    fn test_docobject_preserves_system_u64_columns_as_strings() {
        let mut fields = HashMap::new();
        fields.insert("_finch_g_doc_id_".to_string(), finch_types::Value::U64(42));
        fields.insert("_finch_row_id_".to_string(), finch_types::Value::U64(7));
        fields.insert("_finch_score".to_string(), finch_types::Value::F32(1.25));
        let doc = finch_types::Doc {
            pk: "d0".to_string(),
            score: 1.25,
            doc_id: 42,
            op: finch_types::Operator::Insert,
            fields,
        };

        let out = DocObject::from(doc);
        assert_eq!(out.fields.get("_finch_g_doc_id_").unwrap(), "42");
        assert_eq!(out.fields.get("_finch_row_id_").unwrap(), "7");
        assert_eq!(out.fields.get("_finch_score").unwrap(), 1.25);
    }

    #[test]
    fn test_docobject_to_doc_converts_uint64_from_decimal_string() {
        let schema = finch_types::CollectionSchema::new("test")
            .with_field(finch_types::FieldSchema::new(
                "id",
                finch_types::DataType::Uint64,
            ))
            .with_field(
                finch_types::FieldSchema::new("emb", finch_types::DataType::VectorFp32)
                    .with_dimension(2),
            );

        let mut fields = HashMap::new();
        fields.insert(
            "id".to_string(),
            serde_json::Value::String("18446744073709551615".to_string()),
        );
        fields.insert("emb".to_string(), serde_json::json!([1.0, 2.0]));
        let obj = DocObject {
            pk: "d0".to_string(),
            score: None,
            fields,
        };

        let doc = docobject_to_doc(obj, &schema).expect("doc conversion");
        assert!(matches!(doc.fields.get("id"), Some(finch_types::Value::U64(x)) if *x == u64::MAX));
        assert!(
            matches!(doc.fields.get("emb"), Some(finch_types::Value::VecF32(v)) if v == &vec![1.0, 2.0])
        );
    }
}
