//! Filter expression evaluator

use roaring::{RoaringBitmap, RoaringTreemap};
use finch_types::{CompareOp, Doc, Value, ZVEC_GLOBAL_DOC_ID, ZVEC_LOCAL_ROW_ID, ZVEC_USER_ID};
use super::parser::FilterExpr;

/// Evaluates filter expressions against documents or bitmaps
pub struct DocFilterEvaluator;

impl DocFilterEvaluator {
    /// Check if a single doc passes the filter (for writing segment, forward scan)
    pub fn passes(
        filter: &FilterExpr,
        doc: &Doc,
        delete_bitmap: Option<&RoaringTreemap>,
        row_id_base: Option<u64>,
    ) -> bool {
        // Check delete first
        if let Some(bitmap) = delete_bitmap {
            if bitmap.contains(doc.doc_id) {
                return false;
            }
        }
        eval_expr(filter, doc, row_id_base).is_true()
    }

    /// Evaluate a filter against a bitmap of candidates (within-segment u32 doc_ids)
    pub fn filter_bitmap(
        filter: &FilterExpr,
        candidates: &RoaringBitmap,
        doc_fetch: &impl Fn(u64) -> Option<Doc>,
        delete_bitmap: Option<&RoaringTreemap>,
        row_id_base: Option<u64>,
    ) -> RoaringBitmap {
        let mut result = RoaringBitmap::new();
        for doc_id in candidates.iter() {
            let doc_id_u64 = doc_id as u64;

            // Check delete
            if let Some(bitmap) = delete_bitmap {
                if bitmap.contains(doc_id_u64) { continue; }
            }

            if let Some(doc) = doc_fetch(doc_id_u64) {
                if eval_expr(filter, &doc, row_id_base).is_true() {
                    result.insert(doc_id);
                }
            }
        }
        result
    }
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum Truth {
    True,
    False,
    Unknown,
}

impl Truth {
    fn is_true(self) -> bool {
        matches!(self, Truth::True)
    }
}

fn truth_from_bool(v: bool) -> Truth {
    if v { Truth::True } else { Truth::False }
}

fn truth_not(v: Truth) -> Truth {
    match v {
        Truth::True => Truth::False,
        Truth::False => Truth::True,
        Truth::Unknown => Truth::Unknown,
    }
}

fn truth_and(a: Truth, b: Truth) -> Truth {
    match (a, b) {
        (Truth::False, _) | (_, Truth::False) => Truth::False,
        (Truth::True, Truth::True) => Truth::True,
        _ => Truth::Unknown,
    }
}

fn truth_or(a: Truth, b: Truth) -> Truth {
    match (a, b) {
        (Truth::True, _) | (_, Truth::True) => Truth::True,
        (Truth::False, Truth::False) => Truth::False,
        _ => Truth::Unknown,
    }
}

// SQL-ish 3-valued logic (zvec parity for NULL handling):
// - predicates on NULL/missing values evaluate to Unknown
// - Unknown is treated as non-matching at the top level
// - NOT Unknown stays Unknown
fn eval_expr(filter: &FilterExpr, doc: &Doc, row_id_base: Option<u64>) -> Truth {
    match filter {
        FilterExpr::AlwaysTrue => Truth::True,
        FilterExpr::AlwaysFalse => Truth::False,
        FilterExpr::Compare { field, op, value } => {
            if value.is_null() {
                return Truth::Unknown;
            }

            match field.as_str() {
                ZVEC_USER_ID => match value {
                    Value::String(rhs) => truth_from_bool(compare_str(doc.pk.as_str(), op, rhs.as_str())),
                    _ => Truth::False,
                },
                ZVEC_GLOBAL_DOC_ID => match value {
                    Value::U64(rhs) => truth_from_bool(compare_u64(doc.doc_id, op, *rhs)),
                    Value::U32(rhs) => truth_from_bool(compare_u64(doc.doc_id, op, *rhs as u64)),
                    Value::I64(rhs) if *rhs >= 0 => truth_from_bool(compare_u64(doc.doc_id, op, *rhs as u64)),
                    Value::I32(rhs) if *rhs >= 0 => truth_from_bool(compare_u64(doc.doc_id, op, *rhs as u64)),
                    _ => Truth::False,
                },
                ZVEC_LOCAL_ROW_ID => {
                    let Some(base) = row_id_base else { return Truth::Unknown; };
                    let row_id = doc.doc_id.saturating_sub(base);
                    match value {
                        Value::U64(rhs) => truth_from_bool(compare_u64(row_id, op, *rhs)),
                        Value::U32(rhs) => truth_from_bool(compare_u64(row_id, op, *rhs as u64)),
                        Value::I64(rhs) if *rhs >= 0 => truth_from_bool(compare_u64(row_id, op, *rhs as u64)),
                        Value::I32(rhs) if *rhs >= 0 => truth_from_bool(compare_u64(row_id, op, *rhs as u64)),
                        _ => Truth::False,
                    }
                }
                _ => {
                    let doc_val = doc.fields.get(field);
                    match doc_val {
                        None | Some(Value::Null) => Truth::Unknown,
                        Some(v) => truth_from_bool(compare_values(v, op, value)),
                    }
                }
            }
        }
        FilterExpr::And(a, b) => truth_and(eval_expr(a, doc, row_id_base), eval_expr(b, doc, row_id_base)),
        FilterExpr::Or(a, b) => truth_or(eval_expr(a, doc, row_id_base), eval_expr(b, doc, row_id_base)),
        FilterExpr::Not(inner) => truth_not(eval_expr(inner, doc, row_id_base)),
        FilterExpr::IsNull(field) => {
            match field.as_str() {
                ZVEC_USER_ID | ZVEC_GLOBAL_DOC_ID => Truth::False,
                ZVEC_LOCAL_ROW_ID => if row_id_base.is_some() { Truth::False } else { Truth::Unknown },
                _ => {
                    if doc.fields.get(field).map(|v| v.is_null()).unwrap_or(true) {
                        Truth::True
                    } else {
                        Truth::False
                    }
                }
            }
        }
        FilterExpr::IsNotNull(field) => {
            match field.as_str() {
                ZVEC_USER_ID | ZVEC_GLOBAL_DOC_ID => Truth::True,
                ZVEC_LOCAL_ROW_ID => if row_id_base.is_some() { Truth::True } else { Truth::Unknown },
                _ => {
                    if doc.fields.get(field).map(|v| !v.is_null()).unwrap_or(false) {
                        Truth::True
                    } else {
                        Truth::False
                    }
                }
            }
        }
        FilterExpr::ArrayLengthCompare { field, op, len } => {
            let Some(v) = doc.fields.get(field) else { return Truth::Unknown; };
            if v.is_null() {
                return Truth::Unknown;
            }
            let actual_len: Option<u32> = match v {
                Value::ArrayBinary(items) => Some(items.len() as u32),
                Value::ArrayString(items) => Some(items.len() as u32),
                Value::ArrayBool(items) => Some(items.len() as u32),
                Value::ArrayI32(items) => Some(items.len() as u32),
                Value::ArrayI64(items) => Some(items.len() as u32),
                Value::ArrayU32(items) => Some(items.len() as u32),
                Value::ArrayU64(items) => Some(items.len() as u32),
                Value::ArrayF32(items) => Some(items.len() as u32),
                Value::ArrayF64(items) => Some(items.len() as u32),
                _ => None,
            };
            let Some(actual) = actual_len else { return Truth::False; };
            if compare_u32(actual, op, *len) {
                Truth::True
            } else {
                Truth::False
            }
        }
        FilterExpr::InList { field, values, negated } => {
            let doc_val: Value = match field.as_str() {
                ZVEC_USER_ID => Value::String(doc.pk.clone()),
                ZVEC_GLOBAL_DOC_ID => Value::U64(doc.doc_id),
                ZVEC_LOCAL_ROW_ID => {
                    let Some(base) = row_id_base else { return Truth::Unknown; };
                    Value::U64(doc.doc_id.saturating_sub(base))
                }
                _ => {
                    let Some(v) = doc.fields.get(field) else { return Truth::Unknown; };
                    if v.is_null() { return Truth::Unknown; }
                    v.clone()
                }
            };
            let mut has_null = false;
            for v in values {
                if v.is_null() {
                    has_null = true;
                    continue;
                }
                if compare_values(&doc_val, &CompareOp::Equal, v) {
                    return if *negated { Truth::False } else { Truth::True };
                }
            }

            let base = if has_null { Truth::Unknown } else { Truth::False };
            if *negated { truth_not(base) } else { base }
        }
        FilterExpr::HasPrefix { field, prefix } => {
            let s = match field.as_str() {
                ZVEC_USER_ID => Some(doc.pk.as_str()),
                _ => doc.fields.get(field).and_then(|v| v.as_str()),
            };
            match s {
                None => Truth::Unknown,
                Some(v) => truth_from_bool(v.starts_with(prefix.as_str())),
            }
        }
        FilterExpr::HasSuffix { field, suffix } => {
            let s = match field.as_str() {
                ZVEC_USER_ID => Some(doc.pk.as_str()),
                _ => doc.fields.get(field).and_then(|v| v.as_str()),
            };
            match s {
                None => Truth::Unknown,
                Some(v) => truth_from_bool(v.ends_with(suffix.as_str())),
            }
        }
        FilterExpr::LikePattern { field, pattern } => {
            let s = match field.as_str() {
                ZVEC_USER_ID => Some(doc.pk.as_str()),
                _ => doc.fields.get(field).and_then(|v| v.as_str()),
            };
            match s {
                None => Truth::Unknown,
                Some(v) => truth_from_bool(sql_like_match(v, pattern)),
            }
        }
        FilterExpr::ContainAll { field, values } => {
            let doc_val = doc.fields.get(field);
            match doc_val {
                None | Some(Value::Null) => Truth::Unknown,
                Some(v) => {
                    if values.iter().all(|needle| array_contains(v, needle)) {
                        Truth::True
                    } else {
                        Truth::False
                    }
                }
            }
        }
        FilterExpr::ContainAny { field, values } => {
            let doc_val = doc.fields.get(field);
            match doc_val {
                None | Some(Value::Null) => Truth::Unknown,
                Some(v) => {
                    if values.iter().any(|needle| array_contains(v, needle)) {
                        Truth::True
                    } else {
                        Truth::False
                    }
                }
            }
        }
    }
}

fn array_contains(array: &Value, needle: &Value) -> bool {
    match array {
        Value::ArrayBinary(arr) => match needle {
            Value::Bytes(b) => arr.iter().any(|v| v == b),
            _ => false,
        },
        Value::ArrayString(arr) => match needle {
            Value::String(s) => arr.contains(s),
            _ => false,
        },
        Value::ArrayBool(arr) => match needle {
            Value::Bool(b) => arr.contains(b),
            _ => false,
        },
        Value::ArrayI32(arr) => to_i128(needle).map(|n| arr.iter().any(|v| (*v as i128) == n)).unwrap_or(false),
        Value::ArrayI64(arr) => to_i128(needle).map(|n| arr.iter().any(|v| (*v as i128) == n)).unwrap_or(false),
        Value::ArrayU32(arr) => to_i128(needle).map(|n| arr.iter().any(|v| (*v as i128) == n)).unwrap_or(false),
        Value::ArrayU64(arr) => to_i128(needle).map(|n| arr.iter().any(|v| (*v as i128) == n)).unwrap_or(false),
        Value::ArrayF32(arr) => to_f32(needle).map(|n| arr.iter().any(|v| *v == n)).unwrap_or(false),
        Value::ArrayF64(arr) => to_f64(needle).map(|n| arr.iter().any(|v| *v == n)).unwrap_or(false),
        _ => false,
    }
}

fn sql_like_match(text: &str, pattern: &str) -> bool {
    // zvec parity: support `\` escaping for `%` and `_` (and any next char).
    let t: Vec<char> = text.chars().collect();
    let p: Vec<char> = pattern.chars().collect();
    let m = t.len();
    let n = p.len();

    let mut dp = vec![vec![false; n + 1]; m + 1];
    dp[0][0] = true;

    for i in 0..=m {
        for j in 0..=n {
            if !dp[i][j] || j == n {
                continue;
            }

            let pj = p[j];
            match pj {
                '%' => {
                    // Match empty.
                    dp[i][j + 1] = true;
                    // Match one char.
                    if i < m {
                        dp[i + 1][j] = true;
                    }
                }
                '_' => {
                    if i < m {
                        dp[i + 1][j + 1] = true;
                    }
                }
                '\\' => {
                    if j + 1 < n {
                        let lit = p[j + 1];
                        if i < m && t[i] == lit {
                            dp[i + 1][j + 2] = true;
                        }
                    } else {
                        // Trailing '\' — treat as matching literal '\' if present.
                        if i < m && t[i] == '\\' {
                            dp[i + 1][j + 1] = true;
                        }
                    }
                }
                lit => {
                    if i < m && t[i] == lit {
                        dp[i + 1][j + 1] = true;
                    }
                }
            }
        }
    }

    dp[m][n]
}

fn compare_values(a: &Value, op: &CompareOp, b: &Value) -> bool {
    // Exact integer comparisons (avoid `f64` precision loss for large integers).
    if let (Some(ia), Some(ib)) = (to_i128(a), to_i128(b)) {
        return compare_i128(ia, op, ib);
    }

    // Float comparisons (best-effort for cross-float variants; schema-aware
    // filter normalization ensures the common path compares same-width floats).
    if let (Some(fa), Some(fb)) = (to_f64(a), to_f64(b)) {
        return compare_f64(fa, op, fb);
    }

    // String comparison
    if let (Some(sa), Some(sb)) = (a.as_str(), b.as_str()) {
        return match op {
            CompareOp::Equal => sa == sb,
            CompareOp::NotEqual => sa != sb,
            CompareOp::LessThan => sa < sb,
            CompareOp::LessEqual => sa <= sb,
            CompareOp::GreaterThan => sa > sb,
            CompareOp::GreaterEqual => sa >= sb,
        };
    }

    // Bool comparison
    if let (Value::Bool(ba), Value::Bool(bb)) = (a, b) {
        return match op {
            CompareOp::Equal => ba == bb,
            CompareOp::NotEqual => ba != bb,
            _ => false,
        };
    }

    // Bytes comparison (lexicographic, zvec-like).
    if let (Value::Bytes(ba), Value::Bytes(bb)) = (a, b) {
        return match op {
            CompareOp::Equal => ba.as_slice() == bb.as_slice(),
            CompareOp::NotEqual => ba.as_slice() != bb.as_slice(),
            CompareOp::LessThan => ba.as_slice() < bb.as_slice(),
            CompareOp::LessEqual => ba.as_slice() <= bb.as_slice(),
            CompareOp::GreaterThan => ba.as_slice() > bb.as_slice(),
            CompareOp::GreaterEqual => ba.as_slice() >= bb.as_slice(),
        };
    }

    false
}

fn compare_f64(a: f64, op: &CompareOp, b: f64) -> bool {
    match op {
        CompareOp::Equal => a == b,
        CompareOp::NotEqual => a != b,
        CompareOp::LessThan => a < b,
        CompareOp::LessEqual => a <= b,
        CompareOp::GreaterThan => a > b,
        CompareOp::GreaterEqual => a >= b,
    }
}

fn compare_u32(a: u32, op: &CompareOp, b: u32) -> bool {
    match op {
        CompareOp::Equal => a == b,
        CompareOp::NotEqual => a != b,
        CompareOp::LessThan => a < b,
        CompareOp::LessEqual => a <= b,
        CompareOp::GreaterThan => a > b,
        CompareOp::GreaterEqual => a >= b,
    }
}

fn compare_u64(a: u64, op: &CompareOp, b: u64) -> bool {
    match op {
        CompareOp::Equal => a == b,
        CompareOp::NotEqual => a != b,
        CompareOp::LessThan => a < b,
        CompareOp::LessEqual => a <= b,
        CompareOp::GreaterThan => a > b,
        CompareOp::GreaterEqual => a >= b,
    }
}

fn compare_str(a: &str, op: &CompareOp, b: &str) -> bool {
    match op {
        CompareOp::Equal => a == b,
        CompareOp::NotEqual => a != b,
        CompareOp::LessThan => a < b,
        CompareOp::LessEqual => a <= b,
        CompareOp::GreaterThan => a > b,
        CompareOp::GreaterEqual => a >= b,
    }
}

fn compare_i128(a: i128, op: &CompareOp, b: i128) -> bool {
    match op {
        CompareOp::Equal => a == b,
        CompareOp::NotEqual => a != b,
        CompareOp::LessThan => a < b,
        CompareOp::LessEqual => a <= b,
        CompareOp::GreaterThan => a > b,
        CompareOp::GreaterEqual => a >= b,
    }
}

fn to_i128(v: &Value) -> Option<i128> {
    match v {
        Value::I8(x) => Some(*x as i128),
        Value::I16(x) => Some(*x as i128),
        Value::I32(x) => Some(*x as i128),
        Value::I64(x) => Some(*x as i128),
        Value::U8(x) => Some(*x as i128),
        Value::U16(x) => Some(*x as i128),
        Value::U32(x) => Some(*x as i128),
        Value::U64(x) => Some(*x as i128),
        _ => None,
    }
}

fn to_f32(v: &Value) -> Option<f32> {
    match v {
        Value::F32(x) => Some(*x),
        Value::F16(x) => Some(x.to_f32()),
        Value::I8(x) => Some(*x as f32),
        Value::I16(x) => Some(*x as f32),
        Value::I32(x) => Some(*x as f32),
        Value::I64(x) => Some(*x as f32),
        Value::U8(x) => Some(*x as f32),
        Value::U16(x) => Some(*x as f32),
        Value::U32(x) => Some(*x as f32),
        Value::U64(x) => Some(*x as f32),
        _ => None,
    }
}

fn to_f64(v: &Value) -> Option<f64> {
    match v {
        Value::I8(x) => Some(*x as f64),
        Value::I16(x) => Some(*x as f64),
        Value::I32(x) => Some(*x as f64),
        Value::I64(x) => Some(*x as f64),
        Value::U8(x) => Some(*x as f64),
        Value::U16(x) => Some(*x as f64),
        Value::U32(x) => Some(*x as f64),
        Value::U64(x) => Some(*x as f64),
        Value::F32(x) => Some(*x as f64),
        Value::F64(x) => Some(*x),
        Value::F16(x) => Some(x.to_f32() as f64),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sqlengine::parser::parse_filter;

    #[test]
    fn test_like_escape_semantics_match_zvec() {
        let mut doc = Doc::new("a");
        doc.doc_id = 1;
        doc.fields.insert("name".to_string(), Value::String("user-%22".to_string()));
        doc.fields.insert("name2".to_string(), Value::String("user-_22".to_string()));

        // Escaped '%' matches literal '%'.
        let expr = parse_filter("name LIKE 'user-\\%22'").unwrap();
        assert!(DocFilterEvaluator::passes(&expr, &doc, None, None));

        // Escaped '_' matches literal '_'.
        let expr = parse_filter("name2 LIKE 'user-\\_22'").unwrap();
        assert!(DocFilterEvaluator::passes(&expr, &doc, None, None));

        // Unescaped '_' matches any single character.
        let expr = parse_filter("name LIKE 'user-_22'").unwrap();
        assert!(DocFilterEvaluator::passes(&expr, &doc, None, None));
    }
}
