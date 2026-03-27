pub mod types;
pub mod status;
pub mod doc;
pub mod schema;
pub mod index_params;
pub mod query;
pub mod config;
pub mod agent;
pub mod system_columns;

// Re-export most commonly used items
pub use types::{
    DataType, IndexType, MetricType, QuantizeType, BlockType,
    Operator, CompareOp, RelationOp, FileFormat, ColumnOp,
    StorageType,
};
pub use status::{Status, StatusCode, ZResult};
pub use doc::{Doc, Value};
pub use schema::{
    CollectionSchema, FieldSchema, MAX_DOC_COUNT_PER_SEGMENT,
    MAX_DOC_COUNT_PER_SEGMENT_MIN_THRESHOLD,
};
pub use index_params::{
    IndexParams, HnswIndexParams, IvfIndexParams, FlatIndexParams, InvertIndexParams,
};
pub use query::{
    VectorQuery, GroupByVectorQuery, GroupResult, QueryParams,
    CollectionOptions, CollectionStats, VectorFieldStats,
    CreateIndexOptions, AddColumnOptions, AlterColumnOptions, OptimizeOptions,
};
pub use config::GlobalConfigData;
pub use config::LogLevel;
pub use agent::{
    AgentContext, AgentPermissions, AuditEntry, AuditOperation, AuditResult, ContextValue,
    DbPermissions, FsPermissions, NetworkPermissions, OperationBudget, SessionId, ToolCallRecord,
    ToolDefinition,
};
pub use system_columns::{
    FINCH_IPC_DOC_ID, FINCH_IPC_PK, SYS_GLOBAL_DOC_ID, SYS_INTERNAL_GROUP_ID, SYS_INTERNAL_IS_VALID,
    SYS_INTERNAL_SPARSE_INDICES, SYS_INTERNAL_SPARSE_VALUES, SYS_INTERNAL_VECTOR, SYS_LOCAL_ROW_ID,
    SYS_SCORE, SYS_USER_ID,
};
