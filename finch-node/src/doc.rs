use napi::bindgen_prelude::*;
use napi_derive::napi;
use std::collections::HashMap;

#[napi(object)]
pub struct DocObject {
    pub pk: String,
    pub score: Option<f64>,
    pub fields: HashMap<String, serde_json::Value>,
}

impl TryFrom<DocObject> for finch_types::Doc {
    type Error = napi::Error;

    fn try_from(obj: DocObject) -> Result<Self> {
        let mut doc = finch_types::Doc::new(obj.pk);
        doc.score = obj.score.unwrap_or(0.0) as f32;
        for (k, v) in obj.fields {
            let val = json_to_value(v)?;
            doc.fields.insert(k, val);
        }
        Ok(doc)
    }
}

impl From<finch_types::Doc> for DocObject {
    fn from(doc: finch_types::Doc) -> Self {
        let fields = doc.fields.into_iter()
            .filter_map(|(k, v)| value_to_json(v).map(|j| (k, j)))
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
        .map(|s| s.parse::<u64>().map_err(|_| napi::Error::from_reason("queryVectorU64 contains an invalid u64 string")))
        .collect::<Result<Vec<u64>>>()?;
    } else if let Some(v) = opts.query_vector_u32.filter(|v| !v.is_empty()) {
      query_vector.clear();
      query_vector_u32 = v;
    }

    Ok(finch_types::VectorQuery {
      topk: opts.topk as usize,
      field_name: opts.field_name,
      query_vector,
      query_vector_u32,
      query_vector_u64,
      sparse_indices: opts.sparse_indices.unwrap_or_default(),
      sparse_values: opts.sparse_values
        .unwrap_or_default()
        .into_iter().map(|x| x as f32).collect(),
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

fn json_to_value(v: serde_json::Value) -> Result<finch_types::Value> {
    match v {
        serde_json::Value::Null => Ok(finch_types::Value::Null),
        serde_json::Value::Bool(b) => Ok(finch_types::Value::Bool(b)),
        serde_json::Value::Number(n) => {
            if let Some(i) = n.as_i64() {
                Ok(finch_types::Value::I64(i))
            } else if let Some(f) = n.as_f64() {
                Ok(finch_types::Value::F64(f))
            } else {
                Err(napi::Error::from_reason("invalid number"))
            }
        }
        serde_json::Value::String(s) => Ok(finch_types::Value::String(s)),
        serde_json::Value::Array(arr) => {
            // Try to infer type from first element
            if arr.is_empty() {
                return Ok(finch_types::Value::VecF32(Vec::new()));
            }
            if arr[0].is_boolean() {
                let bools: std::result::Result<Vec<bool>, _> = arr.into_iter()
                    .map(|v| v.as_bool().ok_or(()))
                    .collect();
                bools
                    .map(finch_types::Value::ArrayBool)
                    .map_err(|_| napi::Error::from_reason("array contains non-bool values"))
            } else if arr[0].is_number() {
                let floats: std::result::Result<Vec<f32>, _> = arr.into_iter()
                    .map(|v| v.as_f64().map(|f| f as f32).ok_or(()))
                    .collect();
                floats.map(finch_types::Value::VecF32)
                    .map_err(|_| napi::Error::from_reason("array contains non-numeric values"))
            } else if arr[0].is_string() {
                let strings: Vec<String> = arr.into_iter()
                    .filter_map(|v| v.as_str().map(|s| s.to_string()))
                    .collect();
                Ok(finch_types::Value::ArrayString(strings))
            } else {
                Err(napi::Error::from_reason("unsupported array element type"))
            }
        }
        serde_json::Value::Object(_) => {
            Err(napi::Error::from_reason("nested objects not supported as field values"))
        }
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
            group_value: value_to_json(r.group_value).unwrap_or(serde_json::Value::Null),
            docs: r.docs.into_iter().map(DocObject::from).collect(),
        }
    }
}

fn value_to_json(v: finch_types::Value) -> Option<serde_json::Value> {
  match v {
        finch_types::Value::Null => Some(serde_json::Value::Null),
        finch_types::Value::Bool(b) => Some(serde_json::Value::Bool(b)),
        finch_types::Value::I32(i) => Some(serde_json::json!(i)),
        finch_types::Value::I64(i) => Some(serde_json::json!(i)),
        finch_types::Value::F32(f) => Some(serde_json::json!(f)),
        finch_types::Value::F64(f) => Some(serde_json::json!(f)),
        finch_types::Value::String(s) => Some(serde_json::Value::String(s)),
        finch_types::Value::Bytes(b) => Some(serde_json::json!(b)),
    finch_types::Value::VecF32(v) => Some(serde_json::json!(v)),
    finch_types::Value::VecU32(v) => Some(serde_json::json!(v)),
    finch_types::Value::VecU64(v) => Some(serde_json::json!(v.into_iter().map(|x| x.to_string()).collect::<Vec<_>>())),
    finch_types::Value::VecString(v) => Some(serde_json::json!(v)),
    finch_types::Value::ArrayBinary(v) => Some(serde_json::json!(v)),
    finch_types::Value::ArrayBool(v) => Some(serde_json::json!(v)),
    finch_types::Value::ArrayI32(v) => Some(serde_json::json!(v)),
        finch_types::Value::ArrayI64(v) => Some(serde_json::json!(v)),
        finch_types::Value::ArrayU32(v) => Some(serde_json::json!(v)),
        finch_types::Value::ArrayU64(v) => Some(serde_json::json!(v)),
        finch_types::Value::ArrayF32(v) => Some(serde_json::json!(v)),
        finch_types::Value::ArrayF64(v) => Some(serde_json::json!(v)),
        finch_types::Value::ArrayString(v) => Some(serde_json::json!(v)),
        _ => None,
    }
}
