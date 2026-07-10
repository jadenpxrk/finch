//! Finch-native agent memory primitives.
//!
//! `finch-memory` is a layer on top of Finch collections. The active foundation
//! is raw evidence plus deterministic retrieval units and corrections:
//! episodes, artifacts, spans, and corrections. Claims, profiles, entities, and
//! edges are defined as future vocabulary, not as authoritative truth.

pub mod context;
pub mod eval;
pub mod ingest;
pub mod json_api;
pub mod retrieval;
pub mod row;
pub mod schema;
pub mod state;
pub mod store;
pub mod types;

pub use context::*;
pub use eval::*;
pub use ingest::*;
pub use retrieval::*;
pub use row::*;
pub use schema::*;
pub use state::*;
pub use store::*;
pub use types::*;

#[cfg(test)]
pub(crate) static TEST_STORE_MUTEX: std::sync::Mutex<()> = std::sync::Mutex::new(());
