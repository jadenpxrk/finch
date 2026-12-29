use super::*;
use crate::types::{MemoryScope, MemoryStatus, Visibility};

pub(super) fn enum_name<T: Serialize>(value: T) -> Result<String, serde_json::Error> {
    let value = serde_json::to_value(value)?;
    Ok(value.as_str().unwrap_or_default().to_string())
}

pub(super) fn opt_enum<T: Serialize>(value: Option<T>) -> Result<Value, serde_json::Error> {
    match value {
        Some(v) => Ok(Value::String(enum_name(v)?)),
        None => Ok(Value::Null),
    }
}

pub(super) fn json_string<T: Serialize>(value: &T) -> Result<Value, serde_json::Error> {
    Ok(Value::String(serde_json::to_string(value)?))
}

pub(super) fn opt_string(value: &Option<String>) -> Value {
    value
        .as_ref()
        .map(|v| Value::String(v.clone()))
        .unwrap_or(Value::Null)
}

pub(super) fn opt_i64(value: Option<i64>) -> Value {
    value.map(Value::I64).unwrap_or(Value::Null)
}

pub(super) fn opt_f32(value: Option<f32>) -> Value {
    value.map(Value::F32).unwrap_or(Value::Null)
}

pub(super) fn row_error(message: impl Into<String>) -> Status {
    Status::invalid_argument(format!("memory row decode failed: {}", message.into()))
}

pub(super) fn required<'a>(doc: &'a Doc, field: &str) -> ZResult<&'a Value> {
    doc.fields
        .get(field)
        .ok_or_else(|| row_error(format!("missing `{field}`")))
}

pub(super) fn required_string(doc: &Doc, field: &str) -> ZResult<String> {
    required(doc, field)?
        .as_str()
        .map(str::to_string)
        .ok_or_else(|| row_error(format!("`{field}` is not a string")))
}

pub(super) fn optional_string(doc: &Doc, field: &str) -> ZResult<Option<String>> {
    match doc.fields.get(field) {
        None | Some(Value::Null) => Ok(None),
        Some(value) => value
            .as_str()
            .map(|v| Some(v.to_string()))
            .ok_or_else(|| row_error(format!("`{field}` is not a string or null"))),
    }
}

pub(super) fn required_i64(doc: &Doc, field: &str) -> ZResult<i64> {
    required(doc, field)?
        .as_i64()
        .ok_or_else(|| row_error(format!("`{field}` is not an integer")))
}

pub(super) fn optional_i64(doc: &Doc, field: &str) -> ZResult<Option<i64>> {
    match doc.fields.get(field) {
        None | Some(Value::Null) => Ok(None),
        Some(value) => value
            .as_i64()
            .map(Some)
            .ok_or_else(|| row_error(format!("`{field}` is not an integer or null"))),
    }
}

pub(super) fn optional_f32(doc: &Doc, field: &str) -> ZResult<Option<f32>> {
    match doc.fields.get(field) {
        None | Some(Value::Null) => Ok(None),
        Some(value) => value
            .as_f32()
            .map(Some)
            .ok_or_else(|| row_error(format!("`{field}` is not a float or null"))),
    }
}

pub(super) fn json_vec<T: serde::de::DeserializeOwned>(doc: &Doc, field: &str) -> ZResult<Vec<T>> {
    let text = required_string(doc, field)?;
    serde_json::from_str(&text).map_err(|err| row_error(format!("`{field}` JSON: {err}")))
}

fn parse_enum<T: serde::de::DeserializeOwned>(field: &str, value: &str) -> ZResult<T> {
    serde_json::from_value(serde_json::Value::String(value.to_string()))
        .map_err(|err| row_error(format!("`{field}` enum: {err}")))
}

pub(super) fn required_enum<T: serde::de::DeserializeOwned>(doc: &Doc, field: &str) -> ZResult<T> {
    parse_enum(field, &required_string(doc, field)?)
}

pub(super) fn parse_scope(doc: &Doc) -> ZResult<MemoryScope> {
    Ok(MemoryScope {
        space_id: required_string(doc, "space_id")?,
        tenant_id: optional_string(doc, "tenant_id")?,
        user_id: optional_string(doc, "user_id")?,
        agent_id: optional_string(doc, "agent_id")?,
        project_id: optional_string(doc, "project_id")?,
        thread_id: optional_string(doc, "thread_id")?,
    })
}

pub(super) fn optional_enum<T: serde::de::DeserializeOwned>(
    doc: &Doc,
    field: &str,
) -> ZResult<Option<T>> {
    optional_string(doc, field)?
        .map(|value| parse_enum(field, &value))
        .transpose()
}

pub(super) fn set_scope(
    id: &str,
    scope: &MemoryScope,
    visibility: Visibility,
    policy_tags: &[String],
) -> Result<Doc, serde_json::Error> {
    Ok(Doc::new(id)
        .set("id", Value::String(id.to_string()))
        .set("space_id", Value::String(scope.space_id.clone()))
        .set("tenant_id", opt_string(&scope.tenant_id))
        .set("user_id", opt_string(&scope.user_id))
        .set("agent_id", opt_string(&scope.agent_id))
        .set("project_id", opt_string(&scope.project_id))
        .set("thread_id", opt_string(&scope.thread_id))
        .set("visibility", Value::String(visibility.as_str().to_string()))
        .set("policy_tags_json", json_string(&policy_tags)?))
}

pub(super) fn set_status(doc: Doc, status: MemoryStatus) -> Doc {
    doc.set("status", Value::String(status.as_str().to_string()))
}
