use finch_types::DataType;

mod add;
mod alter;

pub(super) use add::rewrite_forward_add_numeric_column;
pub(super) use alter::rewrite_forward_alter_numeric_column;

pub(super) fn is_basic_numeric(dt: DataType) -> bool {
    matches!(
        dt,
        DataType::Int32
            | DataType::Int64
            | DataType::Uint32
            | DataType::Uint64
            | DataType::Float32
            | DataType::Float64
    )
}
