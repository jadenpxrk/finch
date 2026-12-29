//! Agent memory stored in Postgres with pgvector. Records evidence and the claims drawn from it,
//! keeps each claim's history on two timelines (when it held and when Finch learned it), and
//! packs the current state into a context for a language model. The Python and Node bindings
//! expose it.

#![deny(missing_docs)]

mod context;
mod eval;
mod filter;
mod ingest;
mod json_api;
mod postgres;
pub use postgres::{drop_store, PostgresStore};
mod retrieval;
mod row;
mod schema;
mod source_index;
mod state;
mod store;
mod table;
mod types;

pub use context::*;
pub use eval::*;
pub use ingest::*;
pub use retrieval::*;
pub use source_index::*;
pub use state::*;
pub use store::*;
pub use types::*;

#[cfg(test)]
pub(crate) struct TestStoreLock(std::sync::RwLock<()>);

#[cfg(test)]
impl TestStoreLock {
    pub(crate) fn lock(
        &self,
    ) -> Result<
        std::sync::RwLockReadGuard<'_, ()>,
        std::sync::PoisonError<std::sync::RwLockReadGuard<'_, ()>>,
    > {
        self.0.read()
    }

    pub(crate) fn exclusive(
        &self,
    ) -> Result<
        std::sync::RwLockWriteGuard<'_, ()>,
        std::sync::PoisonError<std::sync::RwLockWriteGuard<'_, ()>>,
    > {
        self.0.write()
    }
}

#[cfg(test)]
pub(crate) static TEST_STORE_MUTEX: TestStoreLock = TestStoreLock(std::sync::RwLock::new(()));

/// The Postgres server with pgvector that the tests use.
#[cfg(test)]
pub(crate) fn test_postgres_url() -> String {
    std::env::var("FINCH_MEMORY_TEST_POSTGRES_URL").unwrap_or_else(|_| {
        panic!(
            "FINCH_MEMORY_TEST_POSTGRES_URL is not set. Start Postgres with pgvector:\n\
             docker run -d --name finch-pg --shm-size=1g -p 55432:5432 -e POSTGRES_USER=finch -e POSTGRES_PASSWORD=finch -e POSTGRES_DB=finch pgvector/pgvector:pg17\n\
             Then export FINCH_MEMORY_TEST_POSTGRES_URL=postgres://finch:finch@localhost:55432/finch"
        )
    })
}

/// A new, empty store named after `dir`; the directory exists so the test can delete it.
#[cfg(test)]
pub(crate) fn test_store(
    dir: &std::path::Path,
    embedding_dim: usize,
) -> finch_types::ZResult<MemoryStore> {
    std::fs::create_dir_all(dir).map_err(|e| finch_types::Status::io_error(e.to_string()))?;
    let mut store = PostgresStore::new(test_postgres_url(), test_store_name(dir));
    store.max_connections = 4;
    drop_store(&store)?;
    MemoryStore::create(&store, embedding_dim, false)
}

/// The store `test_store` created for `dir`.
#[cfg(test)]
pub(crate) fn reopen_test_store(dir: &std::path::Path) -> finch_types::ZResult<MemoryStore> {
    MemoryStore::open(&PostgresStore::new(
        test_postgres_url(),
        test_store_name(dir),
    ))
}

#[cfg(test)]
fn test_store_name(dir: &std::path::Path) -> String {
    format!("t_{}", ingest::stable_hash_hex(&[&dir.to_string_lossy()]))
}
