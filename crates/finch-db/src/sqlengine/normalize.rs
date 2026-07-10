//! Filter-literal normalization
//!
//! Numeric literals are converted into the field's exact storage
//! type during analysis (e.g. `Uint64` comparisons use uint64 values, not
//! float/double). The parser uses wider literal representations
//! (`I64`/`U64`/`F64`) for convenience; this file provides a schema-aware
//! normalization pass that coerces literals into the schema's exact `Value`
//! variant so later evaluation is exact (no `f64` precision loss).

use finch_types::{
    CollectionSchema, DataType, Status, Value, ZResult, SYS_GLOBAL_DOC_ID, SYS_LOCAL_ROW_ID,
    SYS_USER_ID,
};
use half::f16;

use super::parser::FilterExpr;

pub fn normalize_filter_expr_literals(
    expr: FilterExpr,
    schema: &CollectionSchema,
) -> ZResult<FilterExpr> {
    match expr {
        FilterExpr::AlwaysTrue | FilterExpr::AlwaysFalse => Ok(expr),
        FilterExpr::And(a, b) => Ok(FilterExpr::And(
            Box::new(normalize_filter_expr_literals(*a, schema)?),
            Box::new(normalize_filter_expr_literals(*b, schema)?),
        )),
        FilterExpr::Or(a, b) => Ok(FilterExpr::Or(
            Box::new(normalize_filter_expr_literals(*a, schema)?),
            Box::new(normalize_filter_expr_literals(*b, schema)?),
        )),
        FilterExpr::Not(inner) => Ok(FilterExpr::Not(Box::new(normalize_filter_expr_literals(
            *inner, schema,
        )?))),
        FilterExpr::IsNull(_)
        | FilterExpr::IsNotNull(_)
        | FilterExpr::ArrayLengthCompare { .. } => Ok(expr),
        FilterExpr::HasPrefix { .. }
        | FilterExpr::HasSuffix { .. }
        | FilterExpr::LikePattern { .. } => Ok(expr),

        FilterExpr::Compare { field, op, value } => {
            let dtype = system_column_dtype(field.as_str())
                .or_else(|| schema.get_field(&field).map(|fs| fs.data_type))
                .ok_or_else(|| {
                    Status::invalid_argument(format!("invalid filter: unknown field '{}'", field))
                })?;
            let value = coerce_value_for_dtype(dtype, value)?;
            Ok(FilterExpr::Compare { field, op, value })
        }

        FilterExpr::InList {
            field,
            values,
            negated,
        } => {
            let dtype = system_column_dtype(field.as_str())
                .or_else(|| schema.get_field(&field).map(|fs| fs.data_type))
                .ok_or_else(|| {
                    Status::invalid_argument(format!("invalid filter: unknown field '{}'", field))
                })?;
            let mut out = Vec::with_capacity(values.len());
            for v in values {
                out.push(coerce_value_for_dtype(dtype, v)?);
            }
            Ok(FilterExpr::InList {
                field,
                values: out,
                negated,
            })
        }

        FilterExpr::ContainAll { field, values } => {
            let fs = schema.get_field(&field).ok_or_else(|| {
                Status::invalid_argument(format!("invalid filter: unknown field '{}'", field))
            })?;
            let el = array_element_type(fs.data_type).ok_or_else(|| {
                Status::invalid_argument(format!(
                    "invalid filter: contain requires an array field, got '{}' ({:?})",
                    field, fs.data_type
                ))
            })?;
            let mut out = Vec::with_capacity(values.len());
            for v in values {
                out.push(coerce_value_for_dtype(el, v)?);
            }
            Ok(FilterExpr::ContainAll { field, values: out })
        }

        FilterExpr::ContainAny { field, values } => {
            let fs = schema.get_field(&field).ok_or_else(|| {
                Status::invalid_argument(format!("invalid filter: unknown field '{}'", field))
            })?;
            let el = array_element_type(fs.data_type).ok_or_else(|| {
                Status::invalid_argument(format!(
                    "invalid filter: contain requires an array field, got '{}' ({:?})",
                    field, fs.data_type
                ))
            })?;
            let mut out = Vec::with_capacity(values.len());
            for v in values {
                out.push(coerce_value_for_dtype(el, v)?);
            }
            Ok(FilterExpr::ContainAny { field, values: out })
        }
    }
}

fn array_element_type(dt: DataType) -> Option<DataType> {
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

fn system_column_dtype(field: &str) -> Option<DataType> {
    match field {
        SYS_USER_ID => Some(DataType::String),
        SYS_LOCAL_ROW_ID | SYS_GLOBAL_DOC_ID => Some(DataType::Uint64),
        _ => None,
    }
}

fn coerce_value_for_dtype(dtype: DataType, value: Value) -> ZResult<Value> {
    if matches!(value, Value::Null) {
        return Ok(Value::Null);
    }

    // For contain_* on array fields, coerce against the element type.
    if let Some(el) = array_element_type(dtype) {
        return coerce_value_for_dtype(el, value);
    }

    use DataType as D;
    match dtype {
        D::Bool => match value {
            Value::Bool(v) => Ok(Value::Bool(v)),
            _ => Err(Status::invalid_argument(
                "invalid filter: type mismatch for bool field",
            )),
        },
        D::String => match value {
            Value::String(v) => Ok(Value::String(v)),
            _ => Err(Status::invalid_argument(
                "invalid filter: type mismatch for string field",
            )),
        },
        D::Bytes | D::Binary => match value {
            Value::Bytes(v) => Ok(Value::Bytes(v)),
            // BINARY uses SQL string literals in filters.
            Value::String(v) => Ok(Value::Bytes(v.into_bytes())),
            _ => Err(Status::invalid_argument(
                "invalid filter: type mismatch for bytes field",
            )),
        },

        D::Int8 => normalize_i64(&value)
            .and_then(|v| i8::try_from(v).ok())
            .map(Value::I8)
            .ok_or_else(|| Status::invalid_argument("invalid filter: int8 literal out of range")),
        D::Int16 => normalize_i64(&value)
            .and_then(|v| i16::try_from(v).ok())
            .map(Value::I16)
            .ok_or_else(|| Status::invalid_argument("invalid filter: int16 literal out of range")),
        D::Int32 => normalize_i64(&value)
            .and_then(|v| i32::try_from(v).ok())
            .map(Value::I32)
            .ok_or_else(|| Status::invalid_argument("invalid filter: int32 literal out of range")),
        D::Int64 => normalize_i64(&value)
            .map(Value::I64)
            .ok_or_else(|| Status::invalid_argument("invalid filter: int64 literal out of range")),

        D::Uint8 => normalize_u64(&value)
            .and_then(|v| u8::try_from(v).ok())
            .map(Value::U8)
            .ok_or_else(|| Status::invalid_argument("invalid filter: uint8 literal out of range")),
        D::Uint16 => normalize_u64(&value)
            .and_then(|v| u16::try_from(v).ok())
            .map(Value::U16)
            .ok_or_else(|| Status::invalid_argument("invalid filter: uint16 literal out of range")),
        D::Uint32 => normalize_u64(&value)
            .and_then(|v| u32::try_from(v).ok())
            .map(Value::U32)
            .ok_or_else(|| Status::invalid_argument("invalid filter: uint32 literal out of range")),
        D::Uint64 => normalize_u64(&value)
            .map(Value::U64)
            .ok_or_else(|| Status::invalid_argument("invalid filter: uint64 literal out of range")),

        D::Float16 => normalize_f64(&value)
            .and_then(|v| {
                if v.is_finite() && v >= f32::MIN as f64 && v <= f32::MAX as f64 {
                    Some(f16::from_f32(v as f32))
                } else {
                    None
                }
            })
            .map(Value::F16)
            .ok_or_else(|| {
                Status::invalid_argument("invalid filter: float16 literal out of range")
            }),
        D::Float32 => normalize_f64(&value)
            .and_then(|v| {
                if v.is_finite() && v >= f32::MIN as f64 && v <= f32::MAX as f64 {
                    Some(v as f32)
                } else {
                    None
                }
            })
            .map(Value::F32)
            .ok_or_else(|| {
                Status::invalid_argument("invalid filter: float32 literal out of range")
            }),
        D::Float64 => normalize_f64(&value)
            .and_then(|v| if v.is_finite() { Some(v) } else { None })
            .map(Value::F64)
            .ok_or_else(|| {
                Status::invalid_argument("invalid filter: float64 literal out of range")
            }),

        _ => Err(Status::invalid_argument(
            "invalid filter: unsupported field type",
        )),
    }
}

fn normalize_i64(v: &Value) -> Option<i64> {
    match v {
        Value::I64(x) => Some(*x),
        Value::I32(x) => Some(*x as i64),
        Value::I16(x) => Some(*x as i64),
        Value::I8(x) => Some(*x as i64),
        _ => None,
    }
}

fn normalize_u64(v: &Value) -> Option<u64> {
    match v {
        Value::U64(x) => Some(*x),
        Value::U32(x) => Some(*x as u64),
        Value::U16(x) => Some(*x as u64),
        Value::U8(x) => Some(*x as u64),
        Value::I64(x) if *x >= 0 => Some(*x as u64),
        Value::I32(x) if *x >= 0 => Some(*x as u64),
        Value::I16(x) if *x >= 0 => Some(*x as u64),
        Value::I8(x) if *x >= 0 => Some(*x as u64),
        _ => None,
    }
}

fn normalize_f64(v: &Value) -> Option<f64> {
    match v {
        Value::F64(x) => Some(*x),
        Value::F32(x) => Some(*x as f64),
        Value::F16(x) => Some(x.to_f32() as f64),
        Value::I64(x) => Some(*x as f64),
        Value::I32(x) => Some(*x as f64),
        Value::I16(x) => Some(*x as f64),
        Value::I8(x) => Some(*x as f64),
        Value::U64(x) => Some(*x as f64),
        Value::U32(x) => Some(*x as f64),
        Value::U16(x) => Some(*x as f64),
        Value::U8(x) => Some(*x as f64),
        _ => None,
    }
}
