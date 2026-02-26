//! System/internal column names (zvec parity).
//!
//! zvec exposes a small set of "system columns" that are always present in the
//! forward store and can be referenced in filters/queries:
//! - `_zvec_uid_`      : user primary key (string)
//! - `_zvec_row_id_`   : segment-local row id (uint64)
//! - `_zvec_g_doc_id_` : global doc id (uint64)
//!
//! Finch stores the underlying data in Arrow IPC with its own internal columns
//! (e.g. `__doc_id__`, `__pk__`). These names must never be user-defined fields.

/// zvec: document primary key (string).
pub const ZVEC_USER_ID: &str = "_zvec_uid_";
/// zvec: segment-local row id (uint64).
pub const ZVEC_LOCAL_ROW_ID: &str = "_zvec_row_id_";
/// zvec: global document id (uint64).
pub const ZVEC_GLOBAL_DOC_ID: &str = "_zvec_g_doc_id_";

/// Finch Arrow IPC: global doc id column (uint64).
pub const FINCH_IPC_DOC_ID: &str = "__doc_id__";
/// Finch Arrow IPC: primary key column (utf8).
pub const FINCH_IPC_PK: &str = "__pk__";

pub fn is_zvec_system_column(name: &str) -> bool {
    matches!(name, ZVEC_USER_ID | ZVEC_LOCAL_ROW_ID | ZVEC_GLOBAL_DOC_ID)
}

pub fn is_reserved_field_name(name: &str) -> bool {
    // Finch reserves `__*` for internal Arrow storage columns and vector payload
    // columns (e.g. `__vec__{field}`).
    if name.starts_with("__") {
        return true;
    }
    is_zvec_system_column(name)
}

