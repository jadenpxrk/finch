//! Python Doc class

use std::collections::HashMap;
use pyo3::prelude::*;
use pyo3::types::{PyByteArray, PyBytes, PyDict, PyList, PyFloat, PyInt, PyString, PyBool};
use finch_types::{Doc, Value, Operator};
use crate::schema::PyQueryParam;

#[pyclass]
#[derive(Clone)]
pub struct PyDoc {
    pub inner: Doc,
}

#[pymethods]
impl PyDoc {
    #[new]
    #[pyo3(signature = (pk, score=0.0))]
    fn new(pk: &str, score: f32) -> Self {
        PyDoc {
            inner: Doc {
                pk: pk.to_string(),
                score,
                doc_id: 0,
                op: Operator::Insert,
                fields: HashMap::new(),
            },
        }
    }

    #[getter]
    fn pk(&self) -> &str {
        &self.inner.pk
    }

    #[getter]
    fn score(&self) -> f32 {
        self.inner.score
    }

    #[getter]
    fn doc_id(&self) -> u64 {
        self.inner.doc_id
    }

    fn set_field(&mut self, name: &str, value: &Bound<'_, PyAny>) -> PyResult<()> {
        let v = py_to_value(value)?;
        self.inner.fields.insert(name.to_string(), v);
        Ok(())
    }

    fn set_vec_u32(&mut self, name: &str, value: Vec<u32>) -> PyResult<()> {
        self.inner.fields.insert(name.to_string(), Value::VecU32(value));
        Ok(())
    }

    fn set_vec_u64(&mut self, name: &str, value: Vec<u64>) -> PyResult<()> {
        self.inner.fields.insert(name.to_string(), Value::VecU64(value));
        Ok(())
    }

    fn get_field(&self, py: Python<'_>, name: &str) -> PyResult<PyObject> {
        match self.inner.fields.get(name) {
            None => Ok(py.None()),
            Some(v) => value_to_py(py, v),
        }
    }

    fn fields_dict(&self, py: Python<'_>) -> PyResult<PyObject> {
        let d = PyDict::new_bound(py);
        for (k, v) in &self.inner.fields {
            d.set_item(k, value_to_py(py, v)?)?;
        }
        Ok(d.into())
    }

    fn __repr__(&self) -> String {
        format!("Doc(pk='{}', score={:.4})", self.inner.pk, self.inner.score)
    }
}

/// Convert Python object to finch Value (best-effort type inference)
pub fn py_to_value(obj: &Bound<'_, PyAny>) -> PyResult<Value> {
    if obj.is_none() {
        return Ok(Value::Null);
    }
    if let Ok(b) = obj.extract::<bool>() {
        return Ok(Value::Bool(b));
    }
    if let Ok(i) = obj.extract::<i64>() {
        return Ok(Value::I64(i));
    }
    if let Ok(f) = obj.extract::<f64>() {
        return Ok(Value::F64(f));
    }
    if let Ok(s) = obj.extract::<String>() {
        return Ok(Value::String(s));
    }
    if let Ok(b) = obj.downcast::<PyBytes>() {
        return Ok(Value::Bytes(b.as_bytes().to_vec()));
    }
    if let Ok(b) = obj.downcast::<PyByteArray>() {
        return Ok(Value::Bytes(b.to_vec()));
    }
    if let Ok(list) = obj.extract::<Vec<Vec<u8>>>() {
        return Ok(Value::ArrayBinary(list));
    }
    if let Ok(list) = obj.extract::<Vec<String>>() {
        return Ok(Value::ArrayString(list));
    }
    if let Ok(list) = obj.extract::<Vec<bool>>() {
        return Ok(Value::ArrayBool(list));
    }
    if let Ok(list) = obj.extract::<Vec<i64>>() {
        return Ok(Value::ArrayI64(list));
    }
    if let Ok(list) = obj.extract::<Vec<i32>>() {
        return Ok(Value::ArrayI32(list));
    }
    if let Ok(list) = obj.extract::<Vec<f32>>() {
        return Ok(Value::VecF32(list));
    }
    if let Ok(list) = obj.extract::<Vec<f64>>() {
        return Ok(Value::VecF64(list));
    }
    // Sparse vector: dict[int, float] → SparseF32
    if let Ok(dict) = obj.downcast::<PyDict>() {
        let mut pairs: Vec<(u32, f32)> = Vec::new();
        for (k, v) in dict.iter() {
            let idx: u32 = k.extract()?;
            let val: f32 = v.extract()?;
            pairs.push((idx, val));
        }
        pairs.sort_by_key(|(i, _)| *i);
        let (indices, values): (Vec<u32>, Vec<f32>) = pairs.into_iter().unzip();
        return Ok(Value::SparseF32 { indices, values });
    }

    Err(pyo3::exceptions::PyValueError::new_err(
        format!("cannot convert Python type '{}' to finch Value", obj.get_type().name()?)
    ))
}

/// Convert finch Value to Python object
pub fn value_to_py(py: Python<'_>, v: &Value) -> PyResult<PyObject> {
    match v {
        Value::Null => Ok(py.None()),
        Value::Bool(b) => Ok(b.into_py(py)),
        Value::I8(x) => Ok((*x as i64).into_py(py)),
        Value::I16(x) => Ok((*x as i64).into_py(py)),
        Value::I32(x) => Ok((*x as i64).into_py(py)),
        Value::I64(x) => Ok(x.into_py(py)),
        Value::U8(x) => Ok((*x as u64).into_py(py)),
        Value::U16(x) => Ok((*x as u64).into_py(py)),
        Value::U32(x) => Ok((*x as u64).into_py(py)),
        Value::U64(x) => Ok(x.into_py(py)),
        Value::F16(x) => Ok((x.to_f32() as f64).into_py(py)),
        Value::F32(x) => Ok((*x as f64).into_py(py)),
        Value::F64(x) => Ok(x.into_py(py)),
        Value::String(s) => Ok(s.clone().into_py(py)),
        Value::Bytes(b) => Ok(b.clone().into_py(py)),
        Value::VecF32(v) => Ok(v.clone().into_py(py)),
        Value::VecF64(v) => Ok(v.clone().into_py(py)),
        Value::VecU32(v) => Ok(v.clone().into_py(py)),
        Value::VecU64(v) => Ok(v.clone().into_py(py)),
        Value::VecI32(v) => Ok(v.clone().into_py(py)),
        Value::VecI64(v) => Ok(v.clone().into_py(py)),
        Value::VecString(v) => Ok(v.clone().into_py(py)),
        Value::SparseF32 { indices, values } => {
            let d = PyDict::new_bound(py);
            for (i, v) in indices.iter().zip(values.iter()) {
                d.set_item(i, v)?;
            }
            Ok(d.into())
        }
        Value::ArrayBinary(items) => {
            let out = PyList::empty_bound(py);
            for b in items {
                out.append(PyBytes::new_bound(py, b.as_slice()))?;
            }
            Ok(out.into())
        }
        Value::ArrayBool(v) => Ok(v.clone().into_py(py)),
        Value::ArrayI32(v) => Ok(v.clone().into_py(py)),
        Value::ArrayI64(v) => Ok(v.clone().into_py(py)),
        Value::ArrayU32(v) => Ok(v.clone().into_py(py)),
        Value::ArrayU64(v) => Ok(v.clone().into_py(py)),
        Value::ArrayF32(v) => Ok(v.clone().into_py(py)),
        Value::ArrayF64(v) => Ok(v.clone().into_py(py)),
        Value::ArrayString(v) => Ok(v.clone().into_py(py)),
        _ => Ok(format!("{:?}", v).into_py(py)),
    }
}

#[pyclass]
pub struct PyGroupResult {
    pub inner: finch_types::GroupResult,
}

#[pymethods]
impl PyGroupResult {
    #[getter]
    fn group_value(&self, py: Python<'_>) -> PyResult<PyObject> {
        value_to_py(py, &self.inner.group_value)
    }

    #[getter]
    fn docs(&self) -> Vec<PyDoc> {
        self.inner.docs.iter().map(|d| PyDoc { inner: d.clone() }).collect()
    }

    fn __repr__(&self) -> String {
        format!("GroupResult(count={})", self.inner.docs.len())
    }
}

#[pyclass]
pub struct PyVectorQuery {
    pub inner: finch_types::VectorQuery,
}

#[pymethods]
impl PyVectorQuery {
    #[new]
    #[pyo3(signature = (field_name, query_vector, topk, filter=None))]
    fn new(field_name: &str, query_vector: Vec<f32>, topk: usize, filter: Option<&str>) -> Self {
        PyVectorQuery {
            inner: finch_types::VectorQuery {
                topk,
                field_name: field_name.to_string(),
                query_vector,
                query_vector_u32: Vec::new(),
                query_vector_u64: Vec::new(),
                sparse_indices: Vec::new(),
                sparse_values: Vec::new(),
                filter: filter.map(|s| s.to_string()),
                include_vector: false,
                include_doc_id: false,
                output_fields: None,
                query_params: finch_types::QueryParams::default(),
            },
        }
    }

    #[staticmethod]
    #[pyo3(signature = (field_name, query_vector, topk, filter=None))]
    fn binary32(field_name: &str, query_vector: Vec<u32>, topk: usize, filter: Option<&str>) -> Self {
        PyVectorQuery {
            inner: finch_types::VectorQuery {
                topk,
                field_name: field_name.to_string(),
                query_vector: Vec::new(),
                query_vector_u32: query_vector,
                query_vector_u64: Vec::new(),
                sparse_indices: Vec::new(),
                sparse_values: Vec::new(),
                filter: filter.map(|s| s.to_string()),
                include_vector: false,
                include_doc_id: false,
                output_fields: None,
                query_params: finch_types::QueryParams::default(),
            },
        }
    }

    #[staticmethod]
    #[pyo3(signature = (field_name, query_vector, topk, filter=None))]
    fn binary64(field_name: &str, query_vector: Vec<u64>, topk: usize, filter: Option<&str>) -> Self {
        PyVectorQuery {
            inner: finch_types::VectorQuery {
                topk,
                field_name: field_name.to_string(),
                query_vector: Vec::new(),
                query_vector_u32: Vec::new(),
                query_vector_u64: query_vector,
                sparse_indices: Vec::new(),
                sparse_values: Vec::new(),
                filter: filter.map(|s| s.to_string()),
                include_vector: false,
                include_doc_id: false,
                output_fields: None,
                query_params: finch_types::QueryParams::default(),
            },
        }
    }

    fn set_sparse(&mut self, indices: Vec<u32>, values: Vec<f32>) {
        self.inner.sparse_indices = indices;
        self.inner.sparse_values = values;
    }

    fn set_query_vector_u32(&mut self, v: Vec<u32>) {
        self.inner.query_vector.clear();
        self.inner.query_vector_u64.clear();
        self.inner.query_vector_u32 = v;
    }

    fn set_query_vector_u64(&mut self, v: Vec<u64>) {
        self.inner.query_vector.clear();
        self.inner.query_vector_u32.clear();
        self.inner.query_vector_u64 = v;
    }

    fn set_include_vector(&mut self, include: bool) {
        self.inner.include_vector = include;
    }

    fn set_include_doc_id(&mut self, include: bool) {
        self.inner.include_doc_id = include;
    }

    fn set_output_fields(&mut self, fields: Vec<String>) {
        self.inner.output_fields = Some(fields);
    }

    fn clear_output_fields(&mut self) {
        self.inner.output_fields = None;
    }

    fn set_query_param(&mut self, query_param: &PyQueryParam) {
        self.inner.query_params.ef = query_param.ef;
        self.inner.query_params.n_probe = query_param.n_probe;
        self.inner.query_params.concurrency = query_param.concurrency;
        self.inner.query_params.bf_pks = query_param.bf_pks.clone();
        self.inner.query_params.radius = query_param.radius;
        self.inner.query_params.is_linear = query_param.is_linear;
        self.inner.query_params.use_refiner = query_param.use_refiner;
        self.inner.query_params.refiner_k = query_param.refiner_k;
        self.inner.query_params.refiner_scale_factor = query_param.refiner_scale_factor;
    }
}
