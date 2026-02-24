//! Python Collection class

use std::path::Path;
use std::sync::Arc;
use pyo3::prelude::*;
use pyo3::exceptions::PyRuntimeError;
use pyo3::types::PyDict;
use finch_db::Collection;
use crate::doc::{PyDoc, PyVectorQuery, PyGroupResult};
use crate::schema::{
    PyCollectionSchema, PyCollectionOption,
    PyHnswIndexParam, PyIvfIndexParam, PyFlatIndexParam, PyInvertIndexParam,
    PyFieldSchema,
};

fn to_py_err(e: finch_types::Status) -> PyErr {
    PyRuntimeError::new_err(e.to_string())
}

#[pyclass]
pub struct PyCollection {
    inner: Option<Arc<Collection>>,
}

impl PyCollection {
    fn inner_arc(&self) -> PyResult<&Arc<Collection>> {
        self.inner.as_ref().ok_or_else(|| {
            PyRuntimeError::new_err("Collection is closed/destroyed")
        })
    }
}

#[pymethods]
impl PyCollection {
    // ── DML ──────────────────────────────────────────────────────────────────

    fn insert(&self, docs: Vec<PyDoc>) -> PyResult<Vec<bool>> {
        let rust_docs: Vec<finch_types::Doc> = docs.into_iter().map(|d| d.inner).collect();
        let results = self.inner_arc()?.insert(rust_docs).map_err(to_py_err)?;
        Ok(results.into_iter().map(|s| s.is_ok()).collect())
    }

    fn upsert(&self, docs: Vec<PyDoc>) -> PyResult<Vec<bool>> {
        let rust_docs: Vec<finch_types::Doc> = docs.into_iter().map(|d| d.inner).collect();
        let results = self.inner_arc()?.upsert(rust_docs).map_err(to_py_err)?;
        Ok(results.into_iter().map(|s| s.is_ok()).collect())
    }

    fn update(&self, docs: Vec<PyDoc>) -> PyResult<Vec<bool>> {
        let rust_docs: Vec<finch_types::Doc> = docs.into_iter().map(|d| d.inner).collect();
        let results = self.inner_arc()?.update(rust_docs).map_err(to_py_err)?;
        Ok(results.into_iter().map(|s| s.is_ok()).collect())
    }

    fn delete(&self, pks: Vec<String>) -> PyResult<Vec<bool>> {
        let results = self.inner_arc()?.delete(pks).map_err(to_py_err)?;
        Ok(results.into_iter().map(|s| s.is_ok()).collect())
    }

    fn delete_by_filter(&self, filter: &str) -> PyResult<bool> {
        self.inner_arc()?.delete_by_filter(filter).map(|s| s.is_ok()).map_err(to_py_err)
    }

    // ── DQL ──────────────────────────────────────────────────────────────────

    fn query(&self, query: &PyVectorQuery) -> PyResult<Vec<PyDoc>> {
        let results = self.inner_arc()?.query(query.inner.clone()).map_err(to_py_err)?;
        Ok(results.into_iter().map(|doc| PyDoc { inner: (*doc).clone() }).collect())
    }

    fn fetch(&self, pks: Vec<String>) -> PyResult<std::collections::HashMap<String, PyDoc>> {
        let results = self.inner_arc()?.fetch(pks).map_err(to_py_err)?;
        Ok(results.into_iter().map(|(pk, doc)| (pk, PyDoc { inner: (*doc).clone() })).collect())
    }

    fn group_by_query(
        &self,
        query: &PyVectorQuery,
        group_by_field: &str,
        group_count: usize,
        group_topk: usize,
    ) -> PyResult<Vec<PyGroupResult>> {
        let gbq = finch_types::GroupByVectorQuery {
            base: query.inner.clone(),
            group_by_field: group_by_field.to_string(),
            group_count,
            group_topk,
        };
        let results = self.inner_arc()?.group_by_query(gbq).map_err(to_py_err)?;
        Ok(results.into_iter().map(|r| PyGroupResult { inner: r }).collect())
    }

    // ── DDL ──────────────────────────────────────────────────────────────────

    #[pyo3(signature = (field, params, rebuild=false, concurrency=None))]
    fn create_hnsw_index(
        &self,
        field: &str,
        params: &PyHnswIndexParam,
        rebuild: bool,
        concurrency: Option<usize>,
    ) -> PyResult<()> {
        self.inner_arc()?.create_index(
            field,
            finch_types::IndexParams::Hnsw(params.inner.clone()),
            finch_types::CreateIndexOptions { rebuild, concurrency },
        ).map_err(to_py_err)
    }

    #[pyo3(signature = (field, params, rebuild=false, concurrency=None))]
    fn create_ivf_index(
        &self,
        field: &str,
        params: &PyIvfIndexParam,
        rebuild: bool,
        concurrency: Option<usize>,
    ) -> PyResult<()> {
        self.inner_arc()?.create_index(
            field,
            finch_types::IndexParams::Ivf(params.inner.clone()),
            finch_types::CreateIndexOptions { rebuild, concurrency },
        ).map_err(to_py_err)
    }

    #[pyo3(signature = (field, params, rebuild=false, concurrency=None))]
    fn create_flat_index(
        &self,
        field: &str,
        params: &PyFlatIndexParam,
        rebuild: bool,
        concurrency: Option<usize>,
    ) -> PyResult<()> {
        self.inner_arc()?.create_index(
            field,
            finch_types::IndexParams::Flat(params.inner.clone()),
            finch_types::CreateIndexOptions { rebuild, concurrency },
        ).map_err(to_py_err)
    }

    #[pyo3(signature = (field, params, rebuild=false, concurrency=None))]
    fn create_hnsw_sparse_index(
        &self,
        field: &str,
        params: &PyHnswIndexParam,
        rebuild: bool,
        concurrency: Option<usize>,
    ) -> PyResult<()> {
        self.inner_arc()?.create_index(
            field,
            finch_types::IndexParams::HnswSparse(params.inner.clone()),
            finch_types::CreateIndexOptions { rebuild, concurrency },
        ).map_err(to_py_err)
    }

    #[pyo3(signature = (field, params, rebuild=false, concurrency=None))]
    fn create_flat_sparse_index(
        &self,
        field: &str,
        params: &PyFlatIndexParam,
        rebuild: bool,
        concurrency: Option<usize>,
    ) -> PyResult<()> {
        self.inner_arc()?.create_index(
            field,
            finch_types::IndexParams::FlatSparse(params.inner.clone()),
            finch_types::CreateIndexOptions { rebuild, concurrency },
        ).map_err(to_py_err)
    }

    #[pyo3(signature = (field, params, rebuild=false, concurrency=None))]
    fn create_invert_index(
        &self,
        field: &str,
        params: &PyInvertIndexParam,
        rebuild: bool,
        concurrency: Option<usize>,
    ) -> PyResult<()> {
        self.inner_arc()?.create_index(
            field,
            finch_types::IndexParams::Invert(params.inner.clone()),
            finch_types::CreateIndexOptions { rebuild, concurrency },
        ).map_err(to_py_err)
    }

    fn drop_index(&self, field: &str) -> PyResult<()> {
        self.inner_arc()?.drop_index(field).map_err(to_py_err)
    }

    #[pyo3(signature = (field, rebuild_index=false, concurrency=None, *, expression=None))]
    fn add_column(
        &self,
        field: &PyFieldSchema,
        rebuild_index: bool,
        concurrency: Option<usize>,
        expression: Option<&str>,
    ) -> PyResult<()> {
        self.inner_arc()?
            .add_column_with_expression(
                field.inner.clone(),
                expression,
                finch_types::AddColumnOptions {
                    rebuild_index,
                    concurrency,
                },
            )
            .map_err(to_py_err)
    }

    fn drop_column(&self, field: &str) -> PyResult<()> {
        self.inner_arc()?.drop_column(field).map_err(to_py_err)
    }

    #[pyo3(signature = (field, rename_to=None, rebuild_index=false, concurrency=None))]
    fn alter_column(
        &self,
        field: &str,
        rename_to: Option<&str>,
        rebuild_index: bool,
        concurrency: Option<usize>,
    ) -> PyResult<()> {
        self.inner_arc()?.alter_column(
            field,
            rename_to,
            finch_types::AlterColumnOptions { rebuild_index, concurrency },
        ).map_err(to_py_err)
    }

    // ── Admin ─────────────────────────────────────────────────────────────────

    #[pyo3(signature = (max_segments=None, concurrency=None))]
    fn optimize(&self, max_segments: Option<usize>, concurrency: Option<usize>) -> PyResult<()> {
        self.inner_arc()?.optimize(finch_types::OptimizeOptions {
            max_segments,
            concurrency,
            ..Default::default()
        }).map_err(to_py_err)
    }

    fn flush(&self) -> PyResult<()> {
        self.inner_arc()?.flush().map_err(to_py_err)
    }

    fn stats(&self) -> PyResult<std::collections::HashMap<String, u64>> {
        let stats = self.inner_arc()?.stats().map_err(to_py_err)?;
        let mut m = std::collections::HashMap::new();
        m.insert("doc_count".to_string(), stats.doc_count);
        m.insert("segment_count".to_string(), stats.segment_count as u64);
        Ok(m)
    }

    fn stats_info(&self, py: Python<'_>) -> PyResult<PyObject> {
        let stats = self.inner_arc()?.stats().map_err(to_py_err)?;
        let d = PyDict::new_bound(py);
        d.set_item("doc_count", stats.doc_count)?;
        d.set_item("segment_count", stats.segment_count)?;
        let ic = PyDict::new_bound(py);
        for (k, v) in stats.index_completeness {
            ic.set_item(k, v)?;
        }
        d.set_item("index_completeness", ic)?;
        Ok(d.into())
    }

    fn path(&self) -> PyResult<String> {
        Ok(self.inner_arc()?.path_string())
    }

    fn options(&self) -> PyResult<PyCollectionOption> {
        Ok(PyCollectionOption {
            inner: self.inner_arc()?.options(),
        })
    }

    fn schema_info(&self) -> PyResult<PyCollectionSchema> {
        Ok(PyCollectionSchema { inner: self.inner_arc()?.schema_info() })
    }

    fn destroy(&mut self) -> PyResult<()> {
        let arc = self.inner.take().ok_or_else(|| {
            PyRuntimeError::new_err("Collection is closed/destroyed")
        })?;
        match Arc::try_unwrap(arc) {
            Ok(col) => col.destroy().map_err(to_py_err),
            Err(arc) => {
                self.inner = Some(arc);
                Err(PyRuntimeError::new_err(
                    "Collection has other references; drop them before destroy",
                ))
            }
        }
    }

    fn __repr__(&self) -> String {
        match self.inner.as_ref() {
            Some(inner) => format!("Collection(path='{}')", inner.path.display()),
            None => "Collection(destroyed)".to_string(),
        }
    }
}

pub fn create_and_open_impl(
    path: &str,
    schema: &PyCollectionSchema,
    options: Option<&PyCollectionOption>,
) -> PyResult<PyCollection> {
    let opts = options.map(|o| o.inner.clone()).unwrap_or_default();
    let collection = Collection::create_and_open(
        Path::new(path),
        schema.inner.clone(),
        opts,
    ).map_err(to_py_err)?;
    Ok(PyCollection { inner: Some(collection) })
}

pub fn open_impl(
    path: &str,
    options: Option<&PyCollectionOption>,
) -> PyResult<PyCollection> {
    let opts = options.map(|o| o.inner.clone()).unwrap_or_default();
    let collection = Collection::open(Path::new(path), opts).map_err(to_py_err)?;
    Ok(PyCollection { inner: Some(collection) })
}
