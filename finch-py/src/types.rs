//! Python enums for finch types

use pyo3::prelude::*;

#[pyclass]
#[derive(Clone, Copy, Debug)]
pub enum PyDataType {
    Undefined = 0,
    Binary = 1,
    String = 2,
    Bool = 3,
    Int32 = 4,
    Int64 = 5,
    Uint32 = 6,
    Uint64 = 7,
    Float32 = 8,
    Float64 = 9,
    Int8 = 100,
    Int16 = 101,
    Uint8 = 102,
    Uint16 = 103,
    Float16 = 104,
    Bytes = 105,
    VectorBinary32 = 20,
    VectorBinary64 = 21,
    VectorFp16 = 22,
    VectorFp32 = 23,
    VectorFp64 = 24,
    VectorInt4 = 25,
    VectorInt8 = 26,
    VectorInt16 = 27,
    VectorBool = 120,
    VectorInt32 = 121,
    VectorInt64 = 122,
    VectorUint32 = 123,
    VectorUint64 = 124,
    SparseFp16 = 30,
    SparseFp32 = 31,
    ArrayBinary = 40,
    ArrayString = 41,
    ArrayBool = 42,
    ArrayInt32 = 43,
    ArrayInt64 = 44,
    ArrayUint32 = 45,
    ArrayUint64 = 46,
    ArrayFp32 = 47,
    ArrayFp64 = 48,
}

impl From<PyDataType> for finch_types::DataType {
    fn from(t: PyDataType) -> Self {
        match t {
            PyDataType::Undefined => finch_types::DataType::Undefined,
            PyDataType::Binary => finch_types::DataType::Binary,
            PyDataType::String => finch_types::DataType::String,
            PyDataType::Bool => finch_types::DataType::Bool,
            PyDataType::Int32 => finch_types::DataType::Int32,
            PyDataType::Int64 => finch_types::DataType::Int64,
            PyDataType::Uint32 => finch_types::DataType::Uint32,
            PyDataType::Uint64 => finch_types::DataType::Uint64,
            PyDataType::Float32 => finch_types::DataType::Float32,
            PyDataType::Float64 => finch_types::DataType::Float64,
            PyDataType::Int8 => finch_types::DataType::Int8,
            PyDataType::Int16 => finch_types::DataType::Int16,
            PyDataType::Uint8 => finch_types::DataType::Uint8,
            PyDataType::Uint16 => finch_types::DataType::Uint16,
            PyDataType::Float16 => finch_types::DataType::Float16,
            PyDataType::Bytes => finch_types::DataType::Bytes,
            PyDataType::VectorBinary32 => finch_types::DataType::VectorBinary32,
            PyDataType::VectorBinary64 => finch_types::DataType::VectorBinary64,
            PyDataType::VectorFp16 => finch_types::DataType::VectorFp16,
            PyDataType::VectorFp32 => finch_types::DataType::VectorFp32,
            PyDataType::VectorFp64 => finch_types::DataType::VectorFp64,
            PyDataType::VectorInt4 => finch_types::DataType::VectorInt4,
            PyDataType::VectorInt8 => finch_types::DataType::VectorInt8,
            PyDataType::VectorInt16 => finch_types::DataType::VectorInt16,
            PyDataType::VectorInt32 => finch_types::DataType::VectorInt32,
            PyDataType::VectorInt64 => finch_types::DataType::VectorInt64,
            PyDataType::VectorUint32 => finch_types::DataType::VectorUint32,
            PyDataType::VectorUint64 => finch_types::DataType::VectorUint64,
            PyDataType::VectorBool => finch_types::DataType::VectorBool,
            PyDataType::SparseFp16 => finch_types::DataType::SparseFp16,
            PyDataType::SparseFp32 => finch_types::DataType::SparseFp32,
            PyDataType::ArrayBinary => finch_types::DataType::ArrayBinary,
            PyDataType::ArrayString => finch_types::DataType::ArrayString,
            PyDataType::ArrayBool => finch_types::DataType::ArrayBool,
            PyDataType::ArrayInt32 => finch_types::DataType::ArrayInt32,
            PyDataType::ArrayInt64 => finch_types::DataType::ArrayInt64,
            PyDataType::ArrayUint32 => finch_types::DataType::ArrayUint32,
            PyDataType::ArrayUint64 => finch_types::DataType::ArrayUint64,
            PyDataType::ArrayFp32 => finch_types::DataType::ArrayFp32,
            PyDataType::ArrayFp64 => finch_types::DataType::ArrayFp64,
        }
    }
}

#[pyclass]
#[derive(Clone, Copy, Debug)]
pub enum PyMetricType {
    Undefined = 0,
    L2 = 1,
    InnerProduct = 2,
    Cosine = 3,
    MipsL2 = 4,
    Hamming = 5,
}

impl From<PyMetricType> for finch_types::MetricType {
    fn from(t: PyMetricType) -> Self {
        match t {
            PyMetricType::Undefined => finch_types::MetricType::Undefined,
            PyMetricType::L2 => finch_types::MetricType::L2,
            PyMetricType::InnerProduct => finch_types::MetricType::InnerProduct,
            PyMetricType::Cosine => finch_types::MetricType::Cosine,
            PyMetricType::MipsL2 => finch_types::MetricType::MipsL2,
            PyMetricType::Hamming => finch_types::MetricType::Hamming,
        }
    }
}

#[pyclass]
#[derive(Clone, Copy, Debug)]
pub enum PyQuantizeType {
    Undefined = 0,
    Fp16 = 1,
    Int8 = 2,
    Int4 = 3,
}

impl From<PyQuantizeType> for finch_types::QuantizeType {
    fn from(t: PyQuantizeType) -> Self {
        match t {
            PyQuantizeType::Undefined => finch_types::QuantizeType::Undefined,
            PyQuantizeType::Fp16 => finch_types::QuantizeType::Fp16,
            PyQuantizeType::Int8 => finch_types::QuantizeType::Int8,
            PyQuantizeType::Int4 => finch_types::QuantizeType::Int4,
        }
    }
}

#[pyclass]
#[derive(Clone, Copy, Debug)]
pub enum PyIndexType {
    Undefined = 0,
    Hnsw = 1,
    Ivf = 3,
    Flat = 4,
    Invert = 10,
    HnswSparse = 11,
    FlatSparse = 12,
}

#[pyclass]
#[derive(Clone, Copy, Debug)]
pub enum PyStatusCode {
    Ok, NotFound, AlreadyExists, InvalidArgument, IoError, Internal,
    Unimplemented, OutOfRange, ResourceExhausted,
}
