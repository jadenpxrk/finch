use napi_derive::napi;

#[napi]
pub enum MetricType {
    Undefined = 0,
    L2 = 1,
    InnerProduct = 2,
    Cosine = 3,
    MipsL2 = 4,
    Hamming = 5,
}

impl From<MetricType> for finch_types::MetricType {
    fn from(m: MetricType) -> Self {
        match m {
            MetricType::Undefined => finch_types::MetricType::Undefined,
            MetricType::L2 => finch_types::MetricType::L2,
            MetricType::InnerProduct => finch_types::MetricType::InnerProduct,
            MetricType::Cosine => finch_types::MetricType::Cosine,
            MetricType::MipsL2 => finch_types::MetricType::MipsL2,
            MetricType::Hamming => finch_types::MetricType::Hamming,
        }
    }
}

#[napi]
pub enum DataType {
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
    VectorFp32 = 23,
    SparseFp32 = 31,
}

impl From<DataType> for finch_types::DataType {
    fn from(d: DataType) -> Self {
        match d {
            DataType::Undefined => finch_types::DataType::Undefined,
            DataType::Binary => finch_types::DataType::Binary,
            DataType::String => finch_types::DataType::String,
            DataType::Bool => finch_types::DataType::Bool,
            DataType::Int32 => finch_types::DataType::Int32,
            DataType::Int64 => finch_types::DataType::Int64,
            DataType::Uint32 => finch_types::DataType::Uint32,
            DataType::Uint64 => finch_types::DataType::Uint64,
            DataType::Float32 => finch_types::DataType::Float32,
            DataType::Float64 => finch_types::DataType::Float64,
            DataType::VectorFp32 => finch_types::DataType::VectorFp32,
            DataType::SparseFp32 => finch_types::DataType::SparseFp32,
        }
    }
}

#[napi]
pub enum QuantizeType {
    Undefined = 0,
    Fp16 = 1,
    Int8 = 2,
    Int4 = 3,
}

impl From<QuantizeType> for finch_types::QuantizeType {
    fn from(q: QuantizeType) -> Self {
        match q {
            QuantizeType::Undefined => finch_types::QuantizeType::Undefined,
            QuantizeType::Fp16 => finch_types::QuantizeType::Fp16,
            QuantizeType::Int8 => finch_types::QuantizeType::Int8,
            QuantizeType::Int4 => finch_types::QuantizeType::Int4,
        }
    }
}
