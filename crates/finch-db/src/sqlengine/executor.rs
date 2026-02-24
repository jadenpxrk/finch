//! Filter expression evaluator

use roaring::{RoaringBitmap, RoaringTreemap};
use finch_types::{CompareOp, Doc, Value};
use super::parser::FilterExpr;

/// Evaluates filter expressions against documents or bitmaps
pub struct DocFilterEvaluator;

impl DocFilterEvaluator {
    /// Check if a single doc passes the filter (for writing segment, forward scan)
    pub fn passes(filter: &FilterExpr, doc: &Doc, delete_bitmap: Option<&RoaringTreemap>) -> bool {
        // Check delete first
        if let Some(bitmap) = delete_bitmap {
            if bitmap.contains(doc.doc_id) {
                return false;
            }
        }
        eval_expr(filter, doc)
    }

    /// Evaluate a filter against a bitmap of candidates (within-segment u32 doc_ids)
    pub fn filter_bitmap(
        filter: &FilterExpr,
        candidates: &RoaringBitmap,
        doc_fetch: &impl Fn(u64) -> Option<Doc>,
        delete_bitmap: Option<&RoaringTreemap>,
    ) -> RoaringBitmap {
        let mut result = RoaringBitmap::new();
        for doc_id in candidates.iter() {
            let doc_id_u64 = doc_id as u64;

            // Check delete
            if let Some(bitmap) = delete_bitmap {
                if bitmap.contains(doc_id_u64) { continue; }
            }

            if let Some(doc) = doc_fetch(doc_id_u64) {
                if eval_expr(filter, &doc) {
                    result.insert(doc_id);
                }
            }
        }
        result
    }
}

fn eval_expr(filter: &FilterExpr, doc: &Doc) -> bool {
    match filter {
        FilterExpr::AlwaysTrue => true,
        FilterExpr::Compare { field, op, value } => {
            let doc_val = doc.fields.get(field);
            match doc_val {
                None | Some(Value::Null) => false,
                Some(v) => compare_values(v, op, value),
            }
        }
        FilterExpr::And(a, b) => eval_expr(a, doc) && eval_expr(b, doc),
        FilterExpr::Or(a, b) => eval_expr(a, doc) || eval_expr(b, doc),
        FilterExpr::Not(inner) => !eval_expr(inner, doc),
        FilterExpr::IsNull(field) => {
            doc.fields.get(field).map(|v| v.is_null()).unwrap_or(true)
        }
        FilterExpr::IsNotNull(field) => {
            doc.fields.get(field).map(|v| !v.is_null()).unwrap_or(false)
        }
        FilterExpr::ArrayLengthCompare { field, op, len } => {
            let Some(v) = doc.fields.get(field) else { return false; };
            if v.is_null() {
                return false;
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
            let Some(actual) = actual_len else { return false; };
            compare_f64(actual as f64, op, *len as f64)
        }
        FilterExpr::InList { field, values, negated } => {
            let Some(doc_val) = doc.fields.get(field) else { return false; };
            if doc_val.is_null() {
                return false;
            }
            let is_in = values
                .iter()
                .any(|v| compare_values(doc_val, &CompareOp::Equal, v));
            if *negated { !is_in } else { is_in }
        }
        FilterExpr::HasPrefix { field, prefix } => {
            doc.fields.get(field)
                .and_then(|v| v.as_str())
                .map(|s| s.starts_with(prefix.as_str()))
                .unwrap_or(false)
        }
        FilterExpr::HasSuffix { field, suffix } => {
            doc.fields.get(field)
                .and_then(|v| v.as_str())
                .map(|s| s.ends_with(suffix.as_str()))
                .unwrap_or(false)
        }
        FilterExpr::LikePattern { field, pattern } => {
            doc.fields
                .get(field)
                .and_then(|v| v.as_str())
                .map(|s| sql_like_match(s, pattern))
                .unwrap_or(false)
        }
        FilterExpr::ContainAll { field, values } => {
            let doc_val = doc.fields.get(field);
            match doc_val {
                Some(v) => values.iter().all(|needle| array_contains(v, needle)),
                None => false,
            }
        }
        FilterExpr::ContainAny { field, values } => {
            let doc_val = doc.fields.get(field);
            match doc_val {
                Some(v) => values.iter().any(|needle| array_contains(v, needle)),
                None => false,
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
        Value::ArrayI32(arr) => to_f64(needle)
            .map(|n| arr.iter().any(|v| compare_f64(*v as f64, &CompareOp::Equal, n)))
            .unwrap_or(false),
        Value::ArrayI64(arr) => to_f64(needle)
            .map(|n| arr.iter().any(|v| compare_f64(*v as f64, &CompareOp::Equal, n)))
            .unwrap_or(false),
        Value::ArrayU32(arr) => to_f64(needle)
            .map(|n| arr.iter().any(|v| compare_f64(*v as f64, &CompareOp::Equal, n)))
            .unwrap_or(false),
        Value::ArrayU64(arr) => to_f64(needle)
            .map(|n| arr.iter().any(|v| compare_f64(*v as f64, &CompareOp::Equal, n)))
            .unwrap_or(false),
        Value::ArrayF32(arr) => to_f64(needle)
            .map(|n| arr.iter().any(|v| compare_f64(*v as f64, &CompareOp::Equal, n)))
            .unwrap_or(false),
        Value::ArrayF64(arr) => to_f64(needle)
            .map(|n| arr.iter().any(|v| compare_f64(*v, &CompareOp::Equal, n)))
            .unwrap_or(false),
        _ => false,
    }
}

fn sql_like_match(text: &str, pattern: &str) -> bool {
    let t: Vec<char> = text.chars().collect();
    let p: Vec<char> = pattern.chars().collect();
    let m = t.len();
    let n = p.len();

    let mut dp = vec![vec![false; n + 1]; m + 1];
    dp[0][0] = true;
    for j in 1..=n {
        if p[j - 1] == '%' {
            dp[0][j] = dp[0][j - 1];
        }
    }

    for i in 1..=m {
        for j in 1..=n {
            let pj = p[j - 1];
            if pj == '%' {
                dp[i][j] = dp[i][j - 1] || dp[i - 1][j];
            } else if pj == '_' || pj == t[i - 1] {
                dp[i][j] = dp[i - 1][j - 1];
            }
        }
    }

    dp[m][n]
}

fn compare_values(a: &Value, op: &CompareOp, b: &Value) -> bool {
    // Try numeric comparison first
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

    false
}

fn compare_f64(a: f64, op: &CompareOp, b: f64) -> bool {
    match op {
        CompareOp::Equal => (a - b).abs() < 1e-10,
        CompareOp::NotEqual => (a - b).abs() >= 1e-10,
        CompareOp::LessThan => a < b,
        CompareOp::LessEqual => a <= b,
        CompareOp::GreaterThan => a > b,
        CompareOp::GreaterEqual => a >= b,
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
        Value::Bool(b) => Some(if *b { 1.0 } else { 0.0 }),
        _ => None,
    }
}
