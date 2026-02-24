//! SQL WHERE clause parser → FilterExpr tree

use sqlparser::ast::{BinaryOperator, Expr, UnaryOperator, Value as SqlValue};
use sqlparser::dialect::GenericDialect;
use sqlparser::parser::Parser;
use finch_types::{CollectionSchema, CompareOp, DataType, Status, Value, ZResult};
use regex::RegexBuilder;

/// A filter expression tree
#[derive(Debug, Clone)]
pub enum FilterExpr {
    /// field op literal
    Compare { field: String, op: CompareOp, value: Value },
    /// expr AND expr
    And(Box<FilterExpr>, Box<FilterExpr>),
    /// expr OR expr
    Or(Box<FilterExpr>, Box<FilterExpr>),
    /// NOT expr
    Not(Box<FilterExpr>),
    /// IS NULL
    IsNull(String),
    /// IS NOT NULL
    IsNotNull(String),
    /// field IN (v1, v2, ...)
    InList { field: String, values: Vec<Value>, negated: bool },
    /// field contains all values in list
    ContainAll { field: String, values: Vec<Value> },
    /// field contains any value in list
    ContainAny { field: String, values: Vec<Value> },
    /// string field matched by SQL LIKE pattern (`%` and `_`)
    LikePattern { field: String, pattern: String },
    /// string field starts with prefix
    HasPrefix { field: String, prefix: String },
    /// string field ends with suffix
    HasSuffix { field: String, suffix: String },
    /// Compare array_length(field) against an integer
    ArrayLengthCompare { field: String, op: CompareOp, len: u32 },
    /// always true
    AlwaysTrue,
}

/// Parse a SQL WHERE expression string into a FilterExpr tree
pub fn parse_filter(sql: &str) -> ZResult<FilterExpr> {
    if sql.trim().is_empty() {
        return Ok(FilterExpr::AlwaysTrue);
    }

    let normalized_sql = rewrite_contain_ops(sql);

    // Wrap in a full SELECT statement so sqlparser can parse it
    let stmt = format!("SELECT * FROM t WHERE {}", normalized_sql);
    let dialect = GenericDialect {};
    let ast = Parser::parse_sql(&dialect, &stmt)
        .map_err(|e| Status::invalid_argument(format!("SQL parse error: {}", e)))?;

    if ast.is_empty() {
        return Ok(FilterExpr::AlwaysTrue);
    }

    if let sqlparser::ast::Statement::Query(q) = &ast[0] {
        if let sqlparser::ast::SetExpr::Select(sel) = q.body.as_ref() {
            if let Some(where_expr) = &sel.selection {
                return convert_expr(where_expr);
            }
        }
    }

    Ok(FilterExpr::AlwaysTrue)
}

fn rewrite_contain_ops(input: &str) -> String {
    // Compatibility: accept infix syntax:
    //   field CONTAIN_ANY (v1, v2)
    //   field NOT CONTAIN_ALL (v1)
    // sqlparser parses function calls more reliably, so rewrite to:
    //   contain_any(field, v1, v2)
    //   NOT contain_all(field, v1)
    let re = RegexBuilder::new(
        r"(?i)\b([A-Za-z_][A-Za-z0-9_\.]*)\s+(NOT\s+)?(CONTAIN_ALL|CONTAIN_ANY)\s*\(",
    )
    .build()
    .expect("valid contain rewrite regex");

    re.replace_all(input, |caps: &regex::Captures<'_>| {
        let field = caps.get(1).map(|m| m.as_str()).unwrap_or_default();
        let has_not = caps.get(2).is_some();
        let func = caps
            .get(3)
            .map(|m| m.as_str().to_ascii_lowercase())
            .unwrap_or_else(|| "contain_any".to_string());
        if has_not {
            format!("NOT {}({}, ", func, field)
        } else {
            format!("{}({}, ", func, field)
        }
    })
    .to_string()
}

fn convert_function_expr(func: &sqlparser::ast::Function) -> ZResult<FilterExpr> {
    let name = func.name.to_string().to_ascii_lowercase();
    let args = extract_function_args(func)?;

    match name.as_str() {
        "contain_all" | "contain_any" => {
            if args.is_empty() {
                return Err(Status::invalid_argument(format!(
                    "{} requires at least the field argument",
                    name
                )));
            }
            let field = extract_field_name(args[0])?;
            let values = args[1..]
                .iter()
                .map(|e| convert_value(e))
                .collect::<ZResult<Vec<_>>>()?;

            if name == "contain_all" {
                Ok(FilterExpr::ContainAll { field, values })
            } else {
                Ok(FilterExpr::ContainAny { field, values })
            }
        }
        "has_prefix" | "has_suffix" => {
            if args.len() != 2 {
                return Err(Status::invalid_argument(format!(
                    "{} requires exactly 2 arguments: (field, string_literal)",
                    name
                )));
            }
            let field = extract_field_name(args[0])?;
            let v = convert_value(args[1])?;
            let Value::String(s) = v else {
                return Err(Status::invalid_argument(format!(
                    "{} requires a string literal as the second argument",
                    name
                )));
            };
            if name == "has_prefix" {
                Ok(FilterExpr::HasPrefix { field, prefix: s })
            } else {
                Ok(FilterExpr::HasSuffix { field, suffix: s })
            }
        }
        _ => Err(Status::invalid_argument(format!(
            "unsupported function in filter: {}",
            name
        ))),
    }
}

fn extract_function_args<'a>(func: &'a sqlparser::ast::Function) -> ZResult<Vec<&'a Expr>> {
    use sqlparser::ast::{FunctionArg, FunctionArgExpr, FunctionArguments};

    match &func.args {
        FunctionArguments::List(list) => {
            let mut out = Vec::with_capacity(list.args.len());
            for arg in &list.args {
                match arg {
                    FunctionArg::Unnamed(FunctionArgExpr::Expr(e)) => out.push(e),
                    _ => {
                        return Err(Status::invalid_argument(
                            "only positional expression arguments are supported in functions",
                        ));
                    }
                }
            }
            Ok(out)
        }
        _ => Err(Status::invalid_argument(
            "unsupported function argument shape in filter",
        )),
    }
}

fn convert_expr(expr: &Expr) -> ZResult<FilterExpr> {
    match expr {
        Expr::BinaryOp { left, op, right } => convert_binary_op(left, op, right),
        Expr::UnaryOp { op: UnaryOperator::Not, expr } => {
            Ok(FilterExpr::Not(Box::new(convert_expr(expr)?)))
        }
        Expr::IsNull(e) => {
            if let Expr::Identifier(ident) = e.as_ref() {
                Ok(FilterExpr::IsNull(ident.value.clone()))
            } else {
                Err(Status::invalid_argument("IS NULL requires a field identifier"))
            }
        }
        Expr::IsNotNull(e) => {
            if let Expr::Identifier(ident) = e.as_ref() {
                Ok(FilterExpr::IsNotNull(ident.value.clone()))
            } else {
                Err(Status::invalid_argument("IS NOT NULL requires a field identifier"))
            }
        }
        Expr::Like { expr, pattern, negated, .. } => {
            let field = extract_field_name(expr)?;
            let pat = match pattern.as_ref() {
                Expr::Value(SqlValue::SingleQuotedString(p))
                | Expr::Value(SqlValue::DoubleQuotedString(p)) => p.clone(),
                _ => {
                    return Err(Status::invalid_argument(
                        "LIKE pattern must be a string literal",
                    ));
                }
            };

            let like_expr = like_pattern_to_filter_expr(field, pat);
            if *negated {
                Ok(FilterExpr::Not(Box::new(like_expr)))
            } else {
                Ok(like_expr)
            }
        }
        Expr::InList { expr, list, negated } => {
            let field = extract_field_name(expr)?;
            let mut values = Vec::with_capacity(list.len());
            for v in list {
                values.push(convert_value(v)?);
            }
            Ok(FilterExpr::InList {
                field,
                values,
                negated: *negated,
            })
        }
        Expr::Function(func) => convert_function_expr(func),
        Expr::Nested(inner) => convert_expr(inner),
        _ => Err(Status::invalid_argument(format!("unsupported expression: {:?}", expr))),
    }
}

fn convert_binary_op(left: &Expr, op: &BinaryOperator, right: &Expr) -> ZResult<FilterExpr> {
    match op {
        BinaryOperator::And => {
            Ok(FilterExpr::And(
                Box::new(convert_expr(left)?),
                Box::new(convert_expr(right)?),
            ))
        }
        BinaryOperator::Or => {
            Ok(FilterExpr::Or(
                Box::new(convert_expr(left)?),
                Box::new(convert_expr(right)?),
            ))
        }
        BinaryOperator::Eq => compare_expr(left, right, CompareOp::Equal),
        BinaryOperator::NotEq => compare_expr(left, right, CompareOp::NotEqual),
        BinaryOperator::Lt => compare_expr(left, right, CompareOp::LessThan),
        BinaryOperator::LtEq => compare_expr(left, right, CompareOp::LessEqual),
        BinaryOperator::Gt => compare_expr(left, right, CompareOp::GreaterThan),
        BinaryOperator::GtEq => compare_expr(left, right, CompareOp::GreaterEqual),
        _ => Err(Status::invalid_argument(format!("unsupported operator: {:?}", op))),
    }
}

fn extract_array_length_field(expr: &Expr) -> Option<String> {
    use sqlparser::ast::{FunctionArg, FunctionArgExpr, FunctionArguments};

    let Expr::Function(func) = expr else { return None; };
    if func.name.to_string().to_ascii_lowercase() != "array_length" {
        return None;
    }

    let args = match &func.args {
        FunctionArguments::List(list) => &list.args,
        _ => return None,
    };
    if args.len() != 1 {
        return None;
    }
    let FunctionArg::Unnamed(FunctionArgExpr::Expr(inner)) = &args[0] else { return None; };
    extract_field_name(inner).ok()
}

fn parse_u32_len(value: &Value) -> Option<u32> {
    match value {
        Value::I64(v) => u32::try_from(*v).ok(),
        Value::U64(v) => u32::try_from(*v).ok(),
        Value::I32(v) => u32::try_from(*v).ok(),
        Value::U32(v) => Some(*v),
        Value::F64(v) => {
            if v.is_finite() && v.fract() == 0.0 && *v >= 0.0 && *v <= (u32::MAX as f64) {
                Some(*v as u32)
            } else {
                None
            }
        }
        Value::F32(v) => {
            if v.is_finite() && v.fract() == 0.0 && *v >= 0.0 && *v <= (u32::MAX as f32) {
                Some(*v as u32)
            } else {
                None
            }
        }
        _ => None,
    }
}

fn compare_expr(left: &Expr, right: &Expr, op: CompareOp) -> ZResult<FilterExpr> {
    // array_length(field) op <int>
    if let Some(field) = extract_array_length_field(left) {
        let v = convert_value(right)?;
        let Some(len) = parse_u32_len(&v) else {
            return Err(Status::invalid_argument("array_length compare requires an integer literal"));
        };
        return Ok(FilterExpr::ArrayLengthCompare { field, op, len });
    }
    if let Some(field) = extract_array_length_field(right) {
        let v = convert_value(left)?;
        let Some(len) = parse_u32_len(&v) else {
            return Err(Status::invalid_argument("array_length compare requires an integer literal"));
        };
        return Ok(FilterExpr::ArrayLengthCompare {
            field,
            op: reverse_compare_op(op),
            len,
        });
    }

    // Handle both "field op value" and "value op field"
    let (field, value) = if let Expr::Identifier(id) = left {
        (id.value.clone(), convert_value(right)?)
    } else if let Expr::CompoundIdentifier(parts) = left {
        let field = parts.iter().map(|p| p.value.as_str()).collect::<Vec<_>>().join(".");
        (field, convert_value(right)?)
    } else if let Expr::Identifier(id) = right {
        return Ok(FilterExpr::Compare {
            field: id.value.clone(),
            op: reverse_compare_op(op),
            value: convert_value(left)?,
        });
    } else if let Expr::CompoundIdentifier(parts) = right {
        let field = parts.iter().map(|p| p.value.as_str()).collect::<Vec<_>>().join(".");
        return Ok(FilterExpr::Compare {
            field,
            op: reverse_compare_op(op),
            value: convert_value(left)?,
        });
    } else {
        return Err(Status::invalid_argument("comparison must involve a field name"));
    };

    Ok(FilterExpr::Compare { field, op, value })
}

fn reverse_compare_op(op: CompareOp) -> CompareOp {
    match op {
        CompareOp::Equal => CompareOp::Equal,
        CompareOp::NotEqual => CompareOp::NotEqual,
        CompareOp::LessThan => CompareOp::GreaterThan,
        CompareOp::LessEqual => CompareOp::GreaterEqual,
        CompareOp::GreaterThan => CompareOp::LessThan,
        CompareOp::GreaterEqual => CompareOp::LessEqual,
    }
}

fn extract_field_name(expr: &Expr) -> ZResult<String> {
    match expr {
        Expr::Identifier(id) => Ok(id.value.clone()),
        Expr::CompoundIdentifier(parts) => {
            Ok(parts.iter().map(|p| p.value.as_str()).collect::<Vec<_>>().join("."))
        }
        _ => Err(Status::invalid_argument("expected field identifier")),
    }
}

fn convert_value(expr: &Expr) -> ZResult<Value> {
    match expr {
        Expr::Value(v) => match v {
            SqlValue::Number(n, _) => {
                if n.contains('.') {
                    n.parse::<f64>().map(Value::F64)
                        .map_err(|_| Status::invalid_argument(format!("invalid number: {}", n)))
                } else {
                    n.parse::<i64>().map(Value::I64)
                        .or_else(|_| n.parse::<u64>().map(Value::U64))
                        .map_err(|_| Status::invalid_argument(format!("invalid integer: {}", n)))
                }
            }
            SqlValue::SingleQuotedString(s) | SqlValue::DoubleQuotedString(s) => {
                Ok(Value::String(s.clone()))
            }
            SqlValue::Boolean(b) => Ok(Value::Bool(*b)),
            SqlValue::Null => Ok(Value::Null),
            _ => Err(Status::invalid_argument(format!("unsupported value type: {:?}", v))),
        },
        Expr::UnaryOp { op: UnaryOperator::Minus, expr } => {
            match convert_value(expr)? {
                Value::I64(v) => Ok(Value::I64(-v)),
                Value::F64(v) => Ok(Value::F64(-v)),
                _ => Err(Status::invalid_argument("negation only valid for numeric literals")),
            }
        }
        _ => Err(Status::invalid_argument(format!("expected literal value, got: {:?}", expr))),
    }
}

fn like_pattern_to_filter_expr(field: String, pattern: String) -> FilterExpr {
    let has_percent = pattern.contains('%');
    let has_underscore = pattern.contains('_');

    if !has_percent && !has_underscore {
        return FilterExpr::Compare {
            field,
            op: CompareOp::Equal,
            value: Value::String(pattern),
        };
    }

    if !has_underscore {
        if let Some(prefix) = pattern.strip_suffix('%') {
            if !prefix.contains('%') {
                return FilterExpr::HasPrefix {
                    field,
                    prefix: prefix.to_string(),
                };
            }
        }
        if let Some(suffix) = pattern.strip_prefix('%') {
            if !suffix.contains('%') {
                return FilterExpr::HasSuffix {
                    field,
                    suffix: suffix.to_string(),
                };
            }
        }
    }

    FilterExpr::LikePattern { field, pattern }
}

pub fn validate_filter_expr(filter: &FilterExpr, schema: &CollectionSchema) -> ZResult<()> {
    const MAX_ARRAY_FIELD_LEN: usize = 32; // zvec parity: MAX_ARRAY_FIELD_LEN
    match filter {
        FilterExpr::AlwaysTrue => Ok(()),
        FilterExpr::And(a, b) | FilterExpr::Or(a, b) => {
            validate_filter_expr(a, schema)?;
            validate_filter_expr(b, schema)
        }
        FilterExpr::Not(inner) => validate_filter_expr(inner, schema),
        FilterExpr::IsNull(field) | FilterExpr::IsNotNull(field) => {
            require_field(schema, field).map(|_| ())
        }
        FilterExpr::ArrayLengthCompare { field, .. } => {
            let fs = require_field(schema, field)?;
            if !matches!(
                fs.data_type,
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
                    "invalid filter: array_length requires an array field, got '{}' ({:?})",
                    field, fs.data_type
                )));
            }
            Ok(())
        }
        FilterExpr::HasPrefix { field, .. }
        | FilterExpr::HasSuffix { field, .. }
        | FilterExpr::LikePattern { field, .. } => {
            let fs = require_field(schema, field)?;
            if fs.data_type != DataType::String {
                return Err(Status::invalid_argument(format!(
                    "invalid filter: LIKE requires string field, got '{}' ({:?})",
                    field, fs.data_type
                )));
            }
            Ok(())
        }
        FilterExpr::ContainAll { field, values } | FilterExpr::ContainAny { field, values } => {
            let fs = require_field(schema, field)?;
            if !matches!(
                fs.data_type,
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
                    field, fs.data_type
                )));
            }
            if values.len() > MAX_ARRAY_FIELD_LEN {
                return Err(Status::invalid_argument(format!(
                    "Contain_* rel expr only support list size no more than {}",
                    MAX_ARRAY_FIELD_LEN
                )));
            }
            if values
                .iter()
                .any(|v| !is_value_compatible_for_field(fs.data_type, v))
            {
                return Err(Status::invalid_argument(format!(
                    "invalid filter: contain values are incompatible with field '{}'",
                    field
                )));
            }
            Ok(())
        }
        FilterExpr::Compare { field, value, .. } => {
            let fs = require_field(schema, field)?;
            if matches!(
                fs.data_type,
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
            if !is_value_compatible_for_field(fs.data_type, value) {
                return Err(Status::invalid_argument(format!(
                    "invalid filter: type mismatch for field '{}'",
                    field
                )));
            }
            Ok(())
        }
        FilterExpr::InList { field, values, .. } => {
            let fs = require_field(schema, field)?;
            if matches!(
                fs.data_type,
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
                return Err(Status::invalid_argument("invalid filter: IN list cannot be empty"));
            }
            if values
                .iter()
                .any(|v| !is_value_compatible_for_field(fs.data_type, v))
            {
                return Err(Status::invalid_argument(format!(
                    "invalid filter: type mismatch for field '{}'",
                    field
                )));
            }
            Ok(())
        }
    }
}

fn require_field<'a>(schema: &'a CollectionSchema, field: &str) -> ZResult<&'a finch_types::FieldSchema> {
    schema.get_field(field).ok_or_else(|| {
        Status::invalid_argument(format!("invalid filter: unknown field '{}'", field))
    })
}

fn is_value_compatible_for_field(dtype: DataType, value: &Value) -> bool {
    if matches!(value, Value::Null) {
        return true;
    }

        match dtype {
            DataType::String => matches!(value, Value::String(_)),
            DataType::Bool => matches!(value, Value::Bool(_)),
        DataType::Int8
        | DataType::Int16
        | DataType::Int32
        | DataType::Int64
        | DataType::Uint8
        | DataType::Uint16
        | DataType::Uint32
        | DataType::Uint64
        | DataType::Float16
        | DataType::Float32
        | DataType::Float64 => value.as_f64().is_some(),
        DataType::ArrayString => matches!(value, Value::String(_)),
        DataType::ArrayBinary => matches!(value, Value::Bytes(_)),
        DataType::ArrayBool => matches!(value, Value::Bool(_)),
        DataType::ArrayInt32
        | DataType::ArrayInt64
        | DataType::ArrayUint32
        | DataType::ArrayUint64
        | DataType::ArrayFp32
        | DataType::ArrayFp64 => value.as_f64().is_some(),
        _ => false,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_parse_simple() {
        let expr = parse_filter("age > 30").unwrap();
        if let FilterExpr::Compare { field, op, value } = &expr {
            assert_eq!(field, "age");
            assert_eq!(*op, CompareOp::GreaterThan);
            assert_eq!(*value, Value::I64(30));
        } else {
            panic!("expected Compare");
        }
    }

    #[test]
    fn test_parse_and() {
        let expr = parse_filter("age > 30 AND name = 'alice'").unwrap();
        assert!(matches!(expr, FilterExpr::And(_, _)));
    }

    #[test]
    fn test_parse_empty() {
        let expr = parse_filter("").unwrap();
        assert!(matches!(expr, FilterExpr::AlwaysTrue));
    }

    #[test]
    fn test_parse_in_list() {
        let expr = parse_filter("age IN (10, 20)").unwrap();
        assert!(matches!(expr, FilterExpr::InList { .. }));
    }

    #[test]
    fn test_parse_not_in_list() {
        let expr = parse_filter("age NOT IN (10, 20)").unwrap();
        if let FilterExpr::InList { negated, .. } = expr {
            assert!(negated);
        } else {
            panic!("expected InList");
        }
    }

    #[test]
    fn test_parse_contain_any_infix() {
        let expr = parse_filter("tags contain_any ('a', 'b')").unwrap();
        assert!(matches!(expr, FilterExpr::ContainAny { .. }));
    }

    #[test]
    fn test_parse_like_pattern() {
        let expr = parse_filter("name LIKE '%ali_%'").unwrap();
        assert!(matches!(expr, FilterExpr::LikePattern { .. }));
    }

    #[test]
    fn test_parse_like_exact_becomes_eq() {
        let expr = parse_filter("name LIKE 'alice'").unwrap();
        assert!(matches!(
            expr,
            FilterExpr::Compare {
                op: CompareOp::Equal,
                value: Value::String(_),
                ..
            }
        ));
    }

    #[test]
    fn test_parse_like_prefix_becomes_has_prefix() {
        let expr = parse_filter("name LIKE 'ali%'").unwrap();
        assert!(matches!(expr, FilterExpr::HasPrefix { .. }));
    }

    #[test]
    fn test_parse_like_suffix_becomes_has_suffix() {
        let expr = parse_filter("name LIKE '%ice'").unwrap();
        assert!(matches!(expr, FilterExpr::HasSuffix { .. }));
    }

    #[test]
    fn test_parse_has_prefix_function() {
        let expr = parse_filter("has_prefix(name, 'ali')").unwrap();
        assert!(matches!(expr, FilterExpr::HasPrefix { .. }));
    }

    #[test]
    fn test_parse_has_suffix_function() {
        let expr = parse_filter("has_suffix(name, 'ice')").unwrap();
        assert!(matches!(expr, FilterExpr::HasSuffix { .. }));
    }

    #[test]
    fn test_parse_array_length_compare() {
        let expr = parse_filter("array_length(tags) >= 2").unwrap();
        assert!(matches!(expr, FilterExpr::ArrayLengthCompare { .. }));
    }
}
