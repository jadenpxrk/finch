//! Python schema and index param classes

use pyo3::prelude::*;
use finch_types::{CollectionSchema, FieldSchema, IndexParams};
use crate::types::{PyDataType, PyMetricType, PyQuantizeType};

#[pyclass]
#[derive(Clone)]
pub struct PyHnswIndexParam {
    pub inner: finch_types::HnswIndexParams,
}

#[pymethods]
impl PyHnswIndexParam {
    #[new]
    #[pyo3(signature = (metric=PyMetricType::InnerProduct, m=16, ef_construction=200, quantize=PyQuantizeType::Undefined))]
    fn new(metric: PyMetricType, m: usize, ef_construction: usize, quantize: PyQuantizeType) -> Self {
        PyHnswIndexParam {
            inner: finch_types::HnswIndexParams {
                m,
                ef_construction,
                scaling_factor: 50,
                metric: metric.into(),
                quantize: quantize.into(),
            },
        }
    }
}

#[pyclass]
#[derive(Clone)]
pub struct PyIvfIndexParam {
    pub inner: finch_types::IvfIndexParams,
}

#[pymethods]
impl PyIvfIndexParam {
    #[new]
    #[pyo3(signature = (
        metric=PyMetricType::InnerProduct,
        n_list=0,
        n_iters=10,
        use_soar=false,
        l1_index=None,
        quantize=PyQuantizeType::Undefined
    ))]
    fn new(
        metric: PyMetricType,
        n_list: usize,
        n_iters: usize,
        use_soar: bool,
        l1_index: Option<&PyIvfIndexParam>,
        quantize: PyQuantizeType,
    ) -> Self {
        let l1_index = l1_index.map(|p| Box::new(IndexParams::Ivf(p.inner.clone())));
        PyIvfIndexParam {
            inner: finch_types::IvfIndexParams {
                n_list,
                n_iters,
                use_soar,
                l1_index,
                metric: metric.into(),
                quantize: quantize.into(),
            },
        }
    }
}

#[pyclass]
#[derive(Clone)]
pub struct PyFlatIndexParam {
    pub inner: finch_types::FlatIndexParams,
}

#[pymethods]
impl PyFlatIndexParam {
    #[new]
    #[pyo3(signature = (metric=PyMetricType::InnerProduct, quantize=PyQuantizeType::Undefined))]
    fn new(metric: PyMetricType, quantize: PyQuantizeType) -> Self {
        PyFlatIndexParam {
            inner: finch_types::FlatIndexParams {
                metric: metric.into(),
                quantize: quantize.into(),
                column_major: false,
            },
        }
    }
}

#[pyclass]
#[derive(Clone)]
pub struct PyInvertIndexParam {
    pub inner: finch_types::InvertIndexParams,
}

#[pymethods]
impl PyInvertIndexParam {
    #[new]
    #[pyo3(signature = (
        enable_range_optimization=true,
        enable_extended_wildcard=false
    ))]
    fn new(enable_range_optimization: bool, enable_extended_wildcard: bool) -> Self {
        PyInvertIndexParam {
            inner: finch_types::InvertIndexParams {
                enable_range_optimization,
                enable_extended_wildcard,
            },
        }
    }
}

#[pyclass]
#[derive(Clone)]
pub struct PyFieldSchema {
    pub inner: FieldSchema,
}

#[pymethods]
impl PyFieldSchema {
    #[new]
    #[pyo3(signature = (name, data_type, nullable=true, dimension=None))]
    fn new(name: &str, data_type: PyDataType, nullable: bool, dimension: Option<usize>) -> Self {
        let mut schema = FieldSchema::new(name, data_type.into());
        schema.nullable = nullable;
        schema.dimension = dimension;
        PyFieldSchema { inner: schema }
    }

    fn with_hnsw_index(&self, params: &PyHnswIndexParam) -> Self {
        let mut s = self.clone();
        s.inner.index_params = Some(IndexParams::Hnsw(params.inner.clone()));
        s
    }

    fn with_ivf_index(&self, params: &PyIvfIndexParam) -> Self {
        let mut s = self.clone();
        s.inner.index_params = Some(IndexParams::Ivf(params.inner.clone()));
        s
    }

    fn with_flat_index(&self, params: &PyFlatIndexParam) -> Self {
        let mut s = self.clone();
        s.inner.index_params = Some(IndexParams::Flat(params.inner.clone()));
        s
    }

    fn with_invert_index(&self, params: &PyInvertIndexParam) -> Self {
        let mut s = self.clone();
        s.inner.index_params = Some(IndexParams::Invert(params.inner.clone()));
        s
    }

    fn __repr__(&self) -> String {
        format!("FieldSchema(name='{}', type={:?})", self.inner.name, self.inner.data_type)
    }
}

#[pyclass]
#[derive(Clone)]
pub struct PyCollectionSchema {
    pub inner: CollectionSchema,
}

#[pymethods]
impl PyCollectionSchema {
    #[new]
    #[pyo3(signature = (name, max_doc_count_per_segment=finch_types::MAX_DOC_COUNT_PER_SEGMENT))]
    fn new(name: &str, max_doc_count_per_segment: u64) -> Self {
        PyCollectionSchema {
            inner: CollectionSchema {
                name: name.to_string(),
                fields: Vec::new(),
                max_doc_count_per_segment,
            },
        }
    }

    fn add_field(&mut self, field: &PyFieldSchema) -> PyResult<()> {
        self.inner.fields.push(field.inner.clone());
        Ok(())
    }

    fn __repr__(&self) -> String {
        format!("CollectionSchema(name='{}', fields={})", self.inner.name, self.inner.fields.len())
    }
}

#[pyclass]
#[derive(Clone)]
pub struct PyQueryParam {
    pub ef: Option<u32>,
    pub n_probe: Option<u32>,
    pub concurrency: Option<usize>,
    pub bf_pks: Option<Vec<String>>,
    pub radius: Option<f32>,
    pub is_linear: Option<bool>,
    pub use_refiner: bool,
    pub refiner_k: Option<u32>,
    pub refiner_scale_factor: Option<f32>,
}

#[pymethods]
impl PyQueryParam {
    #[new]
    #[pyo3(signature = (
        ef=None,
        n_probe=None,
        concurrency=None,
        bf_pks=None,
        radius=None,
        is_linear=None,
        use_refiner=false,
        refiner_k=None,
        refiner_scale_factor=None
    ))]
    fn new(
        ef: Option<u32>,
        n_probe: Option<u32>,
        concurrency: Option<usize>,
        bf_pks: Option<Vec<String>>,
        radius: Option<f32>,
        is_linear: Option<bool>,
        use_refiner: bool,
        refiner_k: Option<u32>,
        refiner_scale_factor: Option<f32>,
    ) -> Self {
        PyQueryParam { ef, n_probe, concurrency, bf_pks, radius, is_linear, use_refiner, refiner_k, refiner_scale_factor }
    }
}

#[pyclass]
#[derive(Clone)]
pub struct PyCollectionOption {
    pub inner: finch_types::CollectionOptions,
}

#[pymethods]
impl PyCollectionOption {
    #[new]
    #[pyo3(signature = (
        read_only=false,
        enable_mmap=true,
        max_buffer_size=finch_types::CollectionOptions::DEFAULT_MAX_BUFFER_SIZE
    ))]
    fn new(read_only: bool, enable_mmap: bool, max_buffer_size: u32) -> Self {
        PyCollectionOption {
            inner: finch_types::CollectionOptions { read_only, enable_mmap, max_buffer_size },
        }
    }
}
