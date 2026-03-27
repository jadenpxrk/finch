use finch_types::{
    CollectionSchema, DataType, FieldSchema, HnswIndexParams, IndexParams, MetricType,
};
use serde::{Deserialize, Serialize};

pub const SESSIONS_COLLECTION: &str = "agent_sessions";
pub const TRACE_EVENTS_COLLECTION: &str = "agent_traces";
pub const TOOL_CALLS_COLLECTION: &str = "agent_tool_calls";
pub const MEMORY_ITEMS_COLLECTION: &str = "agent_memory";

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MemoryRecordKind {
    Fact,
    Preference,
    Procedure,
    Episode,
    Summary,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TraceEventKind {
    UserMessage,
    AssistantMessage,
    ToolCall,
    ToolResult,
    Observation,
    Summary,
}

pub fn session_schema() -> CollectionSchema {
    CollectionSchema::new(SESSIONS_COLLECTION)
        .with_field(FieldSchema::new("agent_id", DataType::String))
        .with_field(FieldSchema::new("working_dir", DataType::String))
        .with_field(FieldSchema::new("status", DataType::String))
        .with_field(FieldSchema::new("started_at_ms", DataType::Int64))
        .with_field(FieldSchema::new("updated_at_ms", DataType::Int64))
        .with_field(FieldSchema::new("budget_tokens", DataType::Int64))
        .with_field(FieldSchema::new("budget_ops", DataType::Int64))
}

pub fn trace_event_schema() -> CollectionSchema {
    CollectionSchema::new(TRACE_EVENTS_COLLECTION)
        .with_field(FieldSchema::new("session_id", DataType::String))
        .with_field(FieldSchema::new("trace_id", DataType::String))
        .with_field(FieldSchema::new("event_kind", DataType::String))
        .with_field(FieldSchema::new("tool_name", DataType::String))
        .with_field(FieldSchema::new("content", DataType::String))
        .with_field(FieldSchema::new("success", DataType::Bool))
        .with_field(FieldSchema::new("timestamp_ms", DataType::Int64))
        .with_field(FieldSchema::new("latency_ms", DataType::Int64))
}

pub fn tool_call_schema() -> CollectionSchema {
    CollectionSchema::new(TOOL_CALLS_COLLECTION)
        .with_field(FieldSchema::new("session_id", DataType::String))
        .with_field(FieldSchema::new("tool_name", DataType::String))
        .with_field(FieldSchema::new("arguments_json", DataType::String))
        .with_field(FieldSchema::new("result_json", DataType::String))
        .with_field(FieldSchema::new("error", DataType::String))
        .with_field(FieldSchema::new("started_at_ms", DataType::Int64))
        .with_field(FieldSchema::new("finished_at_ms", DataType::Int64))
        .with_field(FieldSchema::new("success", DataType::Bool))
}

pub fn memory_item_schema(embedding_dim: usize) -> CollectionSchema {
    CollectionSchema::new(MEMORY_ITEMS_COLLECTION)
        .with_field(FieldSchema::new("session_id", DataType::String))
        .with_field(FieldSchema::new("kind", DataType::String))
        .with_field(FieldSchema::new("content", DataType::String))
        .with_field(FieldSchema::new("summary", DataType::String))
        .with_field(FieldSchema::new("source", DataType::String))
        .with_field(FieldSchema::new("importance", DataType::Float32))
        .with_field(FieldSchema::new("created_at_ms", DataType::Int64))
        .with_field(FieldSchema::new("updated_at_ms", DataType::Int64))
        .with_field(FieldSchema::new("embedding", DataType::VectorFp32)
            .with_dimension(embedding_dim)
            .with_index(IndexParams::Hnsw(HnswIndexParams::new(MetricType::Cosine))))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn scalar_only_memory_schemas_validate() {
        session_schema().validate().unwrap();
        trace_event_schema().validate().unwrap();
        tool_call_schema().validate().unwrap();
    }

    #[test]
    fn memory_item_schema_validates_with_embedding() {
        memory_item_schema(1536).validate().unwrap();
    }
}
