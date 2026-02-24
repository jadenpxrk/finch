use pyo3::prelude::*;

mod types;
mod schema;
mod doc;
mod collection;

use types::*;
use schema::*;
use doc::*;
use collection::*;

/// finch Python bindings module
#[pymodule]
fn _finch(m: &Bound<'_, PyModule>) -> PyResult<()> {
    // Type enums — added both to main module and typing submodule
    m.add_class::<PyDataType>()?;
    m.add_class::<PyIndexType>()?;
    m.add_class::<PyMetricType>()?;
    m.add_class::<PyQuantizeType>()?;
    m.add_class::<PyStatusCode>()?;

    let typing = PyModule::new_bound(m.py(), "typing")?;
    typing.add_class::<PyDataType>()?;
    typing.add_class::<PyIndexType>()?;
    typing.add_class::<PyMetricType>()?;
    typing.add_class::<PyQuantizeType>()?;
    typing.add_class::<PyStatusCode>()?;
    m.add_submodule(&typing)?;

    // Schema types
    m.add_class::<PyFieldSchema>()?;
    m.add_class::<PyCollectionSchema>()?;

    // Index params
    m.add_class::<PyHnswIndexParam>()?;
    m.add_class::<PyIvfIndexParam>()?;
    m.add_class::<PyFlatIndexParam>()?;
    m.add_class::<PyInvertIndexParam>()?;

    // Query params
    m.add_class::<PyQueryParam>()?;
    m.add_class::<PyCollectionOption>()?;

    // Doc
    m.add_class::<PyDoc>()?;
    m.add_class::<PyVectorQuery>()?;
    m.add_class::<PyGroupResult>()?;

    // Collection
    m.add_class::<PyCollection>()?;
    m.add_function(wrap_pyfunction!(create_and_open, m)?)?;
    m.add_function(wrap_pyfunction!(open_collection, m)?)?;
    m.add_function(wrap_pyfunction!(init_global_config, m)?)?;

    Ok(())
}

/// Create and open a new collection
#[pyfunction(name = "create_and_open")]
fn create_and_open(
    path: &str,
    schema: &PyCollectionSchema,
    options: Option<&PyCollectionOption>,
) -> PyResult<PyCollection> {
    collection::create_and_open_impl(path, schema, options)
}

/// Open an existing collection
#[pyfunction(name = "open")]
fn open_collection(
    path: &str,
    options: Option<&PyCollectionOption>,
) -> PyResult<PyCollection> {
    collection::open_impl(path, options)
}

/// Initialize Finch global config (zvec parity). This is best called once
/// early in the process before running queries.
#[pyfunction(name = "init_global_config")]
#[pyo3(signature = (
    memory_limit_bytes=None,
    log_level=None,
    log_to_file=None,
    log_dir=None,
    log_basename=None,
    log_file_size_mb=None,
    log_overdue_days=None,
    query_thread_count=None,
    wal_flush_every_docs=None,
    wal_fsync_every_docs=None,
    invert_to_forward_scan_ratio=None,
    brute_force_by_keys_ratio=None,
    optimize_thread_count=None
))]
fn init_global_config(
    memory_limit_bytes: Option<u64>,
    log_level: Option<u8>,
    log_to_file: Option<bool>,
    log_dir: Option<String>,
    log_basename: Option<String>,
    log_file_size_mb: Option<u32>,
    log_overdue_days: Option<u32>,
    query_thread_count: Option<u32>,
    wal_flush_every_docs: Option<u32>,
    wal_fsync_every_docs: Option<u32>,
    invert_to_forward_scan_ratio: Option<f32>,
    brute_force_by_keys_ratio: Option<f32>,
    optimize_thread_count: Option<u32>,
) -> PyResult<()> {
    use pyo3::exceptions::PyRuntimeError;

    let mut cfg = finch_types::GlobalConfigData::default();
    if let Some(v) = memory_limit_bytes { cfg.memory_limit_bytes = v; }
    if let Some(v) = log_level {
        cfg.log_level = match v {
            0 => finch_types::LogLevel::Debug,
            1 => finch_types::LogLevel::Info,
            2 => finch_types::LogLevel::Warn,
            3 => finch_types::LogLevel::Error,
            _ => finch_types::LogLevel::Fatal,
        };
    }
    if let Some(v) = log_to_file { cfg.log_to_file = v; }
    if let Some(v) = log_dir { cfg.log_dir = v; }
    if let Some(v) = log_basename { cfg.log_basename = v; }
    if let Some(v) = log_file_size_mb { cfg.log_file_size_mb = v; }
    if let Some(v) = log_overdue_days { cfg.log_overdue_days = v; }
    if let Some(v) = query_thread_count { cfg.query_thread_count = v; }
    if let Some(v) = wal_flush_every_docs { cfg.wal_flush_every_docs = v; }
    if let Some(v) = wal_fsync_every_docs { cfg.wal_fsync_every_docs = v; }
    if let Some(v) = invert_to_forward_scan_ratio { cfg.invert_to_forward_scan_ratio = v; }
    if let Some(v) = brute_force_by_keys_ratio { cfg.brute_force_by_keys_ratio = v; }
    if let Some(v) = optimize_thread_count { cfg.optimize_thread_count = v; }

    finch_db::initialize_global_config(cfg)
        .map_err(|e| PyRuntimeError::new_err(e.to_string()))
}
