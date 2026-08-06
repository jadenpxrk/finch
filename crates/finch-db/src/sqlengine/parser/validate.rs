use super::*;

pub fn validate_filter_expr(filter: &FilterExpr, schema: &CollectionSchema) -> ZResult<()> {
    const MAX_ARRAY_FIELD_LEN: usize = 32; // MAX_ARRAY_FIELD_LEN
    const MAX_IN_LIST_LEN: usize = 20_000; // MAX_IN_LIST_LEN
    match filter {
        FilterExpr::AlwaysTrue | FilterExpr::AlwaysFalse => Ok(()),
        FilterExpr::And(a, b) | FilterExpr::Or(a, b) => {
            validate_filter_expr(a, schema)?;
            validate_filter_expr(b, schema)
        }
        FilterExpr::Not(inner) => validate_filter_expr(inner, schema),
        FilterExpr::IsNull(field) | FilterExpr::IsNotNull(field) => {
            require_field_dtype(schema, field).map(|_| ())
        }
        FilterExpr::ArrayLengthCompare { field, .. } => {
            // SearchCondCheckWalker::array_length_func_check(...)
            let Some(fs) = schema.get_field(field) else {
                return Err(Status::invalid_argument(format!(
                    "array_length argument not found in schema, with {}",
                    field
                )));
            };
            if !fs.data_type.is_array() {
                return Err(Status::invalid_argument(format!(
                    "array_length only support array, got {}",
                    fs.data_type.as_codebook_str()
                )));
            }
            Ok(())
        }
        FilterExpr::HasPrefix { field, .. }
        | FilterExpr::HasSuffix { field, .. }
        | FilterExpr::LikePattern { field, .. } => {
            let dt = require_field_dtype(schema, field)?;
            if dt != DataType::String {
                return Err(Status::invalid_argument(format!(
                    "invalid filter: LIKE requires string field, got '{}' ({:?})",
                    field, dt
                )));
            }
            Ok(())
        }
        FilterExpr::ContainAll { field, values } | FilterExpr::ContainAny { field, values } => {
            let dt = require_field_dtype(schema, field)?;
            if !matches!(
                dt,
                DataType::ArrayBinary
                    | DataType::ArrayBool
                    | DataType::ArrayInt32
                    | DataType::ArrayInt64
                    | DataType::ArrayUint32
                    | DataType::ArrayUint64
                    | DataType::ArrayFp32
                    | DataType::ArrayFp64
                    | DataType::ArrayString
            ) {
                return Err(Status::invalid_argument(format!(
                    "invalid filter: contain requires an array field, got '{}' ({:?})",
                    field, dt
                )));
            }
            if values.len() > MAX_ARRAY_FIELD_LEN {
                return Err(Status::invalid_argument(format!(
                    "Contain_* rel expr only support list size no more than {}",
                    MAX_ARRAY_FIELD_LEN
                )));
            }
            if values.iter().any(|v| !is_value_compatible_for_field(dt, v)) {
                return Err(Status::invalid_argument(format!(
                    "invalid filter: contain values are incompatible with field '{}'",
                    field
                )));
            }
            Ok(())
        }
        FilterExpr::Compare { field, op, value } => {
            let dt = require_field_dtype(schema, field)?;
            if matches!(
                dt,
                DataType::ArrayBinary
                    | DataType::ArrayBool
                    | DataType::ArrayInt32
                    | DataType::ArrayInt64
                    | DataType::ArrayUint32
                    | DataType::ArrayUint64
                    | DataType::ArrayFp32
                    | DataType::ArrayFp64
                    | DataType::ArrayString
            ) {
                return Err(Status::invalid_argument(
                    "Contain_* rel expr only works with array data type and array data type only works with contain_* op.",
                ));
            }
            if !is_value_compatible_for_field(dt, value) {
                return Err(Status::invalid_argument(format!(
                    "invalid filter: type mismatch for field '{}'",
                    field
                )));
            }
            if dt == DataType::Bool && !matches!(op, CompareOp::Equal | CompareOp::NotEqual) {
                // SearchCondCheckWalker bool operator check.
                return Err(Status::invalid_argument("bool type only support EQ and NQ"));
            }
            Ok(())
        }
        FilterExpr::InList { field, values, .. } => {
            let dt = require_field_dtype(schema, field)?;
            if matches!(
                dt,
                DataType::ArrayBinary
                    | DataType::ArrayBool
                    | DataType::ArrayInt32
                    | DataType::ArrayInt64
                    | DataType::ArrayUint32
                    | DataType::ArrayUint64
                    | DataType::ArrayFp32
                    | DataType::ArrayFp64
                    | DataType::ArrayString
            ) {
                return Err(Status::invalid_argument(
                    "Contain_* rel expr only works with array data type and array data type only works with contain_* op.",
                ));
            }
            if values.is_empty() {
                return Err(Status::invalid_argument(
                    "invalid filter: IN list cannot be empty",
                ));
            }
            if values.len() > MAX_IN_LIST_LEN {
                return Err(Status::invalid_argument(format!(
                    "In rel expr only support list size no more than {}",
                    MAX_IN_LIST_LEN
                )));
            }
            // list-values only support string/numeric/bool, not BINARY.
            if matches!(dt, DataType::Binary | DataType::Bytes) {
                return Err(Status::invalid_argument(format!(
                    "invalid filter: type mismatch for field '{}'",
                    field
                )));
            }
            if values.iter().any(|v| !is_value_compatible_for_field(dt, v)) {
                return Err(Status::invalid_argument(format!(
                    "invalid filter: type mismatch for field '{}'",
                    field
                )));
            }
            Ok(())
        }
    }
}

pub(super) fn system_column_dtype(field: &str) -> Option<DataType> {
    match field {
        SYS_USER_ID => Some(DataType::String),
        SYS_LOCAL_ROW_ID | SYS_GLOBAL_DOC_ID => Some(DataType::Uint64),
        _ => None,
    }
}

pub(super) fn require_field_dtype(schema: &CollectionSchema, field: &str) -> ZResult<DataType> {
    if let Some(dt) = system_column_dtype(field) {
        return Ok(dt);
    }
    schema
        .get_field(field)
        .map(|fs| fs.data_type)
        .ok_or_else(|| {
            Status::invalid_argument(format!("invalid filter: unknown field '{}'", field))
        })
}

pub(super) fn array_element_type(dt: DataType) -> Option<DataType> {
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

pub(super) fn is_value_compatible_for_field(dtype: DataType, value: &Value) -> bool {
    // NULL constants are only valid via `IS NULL` / `IS NOT NULL`.
    if matches!(value, Value::Null) {
        return false;
    }

    // For contain_* on array fields, validate against the element type.
    if let Some(el) = array_element_type(dtype) {
        return is_value_compatible_for_field(el, value);
    }

    use DataType as D;
    match dtype {
        D::String => matches!(value, Value::String(_)),
        D::Bool => matches!(value, Value::Bool(_)),
        // BINARY uses string literals in the SQL dialect (treated as raw bytes).
        D::Bytes | D::Binary => matches!(value, Value::Bytes(_) | Value::String(_)),

        // integer fields only accept integer literals (not floats).
        D::Int8 => match value {
            Value::I64(v) => *v >= i8::MIN as i64 && *v <= i8::MAX as i64,
            Value::I32(v) => *v >= i8::MIN as i32 && *v <= i8::MAX as i32,
            Value::I16(v) => *v >= i8::MIN as i16 && *v <= i8::MAX as i16,
            Value::I8(_) => true,
            _ => false,
        },
        D::Int16 => match value {
            Value::I64(v) => *v >= i16::MIN as i64 && *v <= i16::MAX as i64,
            Value::I32(v) => *v >= i16::MIN as i32 && *v <= i16::MAX as i32,
            Value::I16(_) => true,
            Value::I8(_) => true,
            _ => false,
        },
        D::Int32 => match value {
            Value::I64(v) => *v >= i32::MIN as i64 && *v <= i32::MAX as i64,
            Value::I32(_) => true,
            Value::I16(_) => true,
            Value::I8(_) => true,
            _ => false,
        },
        D::Int64 => matches!(
            value,
            Value::I64(_) | Value::I32(_) | Value::I16(_) | Value::I8(_)
        ),

        D::Uint8 => match value {
            Value::I64(v) => *v >= 0 && *v <= u8::MAX as i64,
            Value::I32(v) => *v >= 0 && (*v as i64) <= u8::MAX as i64,
            Value::U64(v) => *v <= u8::MAX as u64,
            Value::U32(v) => *v <= u8::MAX as u32,
            Value::U16(v) => *v <= u8::MAX as u16,
            Value::U8(_) => true,
            _ => false,
        },
        D::Uint16 => match value {
            Value::I64(v) => *v >= 0 && *v <= u16::MAX as i64,
            Value::I32(v) => *v >= 0 && (*v as i64) <= u16::MAX as i64,
            Value::U64(v) => *v <= u16::MAX as u64,
            Value::U32(v) => *v <= u16::MAX as u32,
            Value::U16(_) => true,
            Value::U8(_) => true,
            _ => false,
        },
        D::Uint32 => match value {
            Value::I64(v) => *v >= 0 && *v <= u32::MAX as i64,
            Value::I32(v) => *v >= 0,
            Value::U64(v) => *v <= u32::MAX as u64,
            Value::U32(_) => true,
            Value::U16(_) => true,
            Value::U8(_) => true,
            _ => false,
        },
        D::Uint64 => match value {
            Value::I64(v) => *v >= 0,
            Value::I32(v) => *v >= 0,
            Value::U64(_) => true,
            Value::U32(_) => true,
            Value::U16(_) => true,
            Value::U8(_) => true,
            _ => false,
        },

        // float fields accept INT or FLOAT literals.
        D::Float16 | D::Float32 => match value {
            Value::I64(_) | Value::I32(_) | Value::I16(_) | Value::I8(_) => true,
            Value::F64(v) => v.is_finite() && *v >= f32::MIN as f64 && *v <= f32::MAX as f64,
            Value::F32(v) => v.is_finite(),
            Value::F16(v) => v.to_f32().is_finite(),
            _ => false,
        },
        D::Float64 => match value {
            Value::I64(_) | Value::I32(_) | Value::I16(_) | Value::I8(_) => true,
            Value::F64(v) => v.is_finite(),
            Value::F32(v) => v.is_finite(),
            Value::F16(v) => v.to_f32().is_finite(),
            _ => false,
        },

        _ => false,
    }
}

pub fn count_filter_terms(expr: &FilterExpr) -> usize {
    match expr {
        FilterExpr::AlwaysTrue | FilterExpr::AlwaysFalse => 0,
        FilterExpr::And(a, b) | FilterExpr::Or(a, b) => {
            count_filter_terms(a) + count_filter_terms(b)
        }
        FilterExpr::Not(inner) => count_filter_terms(inner),
        FilterExpr::Compare { .. }
        | FilterExpr::IsNull(_)
        | FilterExpr::IsNotNull(_)
        | FilterExpr::InList { .. }
        | FilterExpr::ContainAll { .. }
        | FilterExpr::ContainAny { .. }
        | FilterExpr::LikePattern { .. }
        | FilterExpr::HasPrefix { .. }
        | FilterExpr::HasSuffix { .. }
        | FilterExpr::ArrayLengthCompare { .. } => 1,
    }
}

pub fn enforce_max_filter_terms(expr: &FilterExpr) -> ZResult<()> {
    // kMaxNumOfFilters = 4096 (SearchCondCheckWalker in query_analyzer.cc).
    const MAX_NUM_FILTERS: usize = 4096;
    let n = count_filter_terms(expr);
    if n > MAX_NUM_FILTERS {
        return Err(Status::invalid_argument(format!(
            "max number of filters is limited to {}",
            MAX_NUM_FILTERS
        )));
    }
    Ok(())
}
