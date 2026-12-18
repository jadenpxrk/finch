//! Memory stores in Postgres with pgvector: one schema per store, one table per collection, and
//! each state mutation in one transaction.

mod migrations;
mod session;
mod sql;
mod table;
#[cfg(test)]
mod tests;

pub(crate) use session::PgSession;

use crate::schema::span_schema;
use crate::store::{collection_schemas, take_schema, MemoryStore, OPEN_JOBS_INDEX_DDL};
use finch_types::{Status, ZResult};
use migrations::{
    ensure_vector_extension, isolate_tenants, prepare_schema_in_tx, read_schema_version,
    schema_ddl_lock_key, write_schema_version, SCHEMA_VERSION,
};
use sql::quote;
use std::sync::Arc;
use table::PgTable;

/// Where a memory store lives in Postgres, and how many connections it may hold at once.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PostgresStore {
    /// Connection URL of the server, for example `postgres://user:password@host:5432/db`. Its
    /// `sslmode` sets TLS: `disable`, `prefer` (the default), or `require`.
    pub url: String,
    /// Schema that holds the store: 1 to 63 characters of a-z, 0-9, or _.
    pub name: String,
    /// Most connections the store holds at once. Each read or write holds one until it ends.
    pub max_connections: usize,
    /// When true, Postgres row-level security shows each operation only the rows of its scope's
    /// tenant, and an operation without a tenant fails. The role must not bypass row-level
    /// security.
    pub tenant_isolation: bool,
    /// PEM file of certificate authorities that TLS trusts in addition to the public web roots.
    /// Amazon RDS needs its own bundle here. TLS always verifies the server certificate.
    pub tls_root_certificates: Option<std::path::PathBuf>,
}

impl PostgresStore {
    /// The store `name` at `url`, holding at most 8 connections.
    pub fn new(url: impl Into<String>, name: impl Into<String>) -> Self {
        Self {
            url: url.into(),
            name: name.into(),
            max_connections: 8,
            tenant_isolation: false,
            tls_root_certificates: None,
        }
    }
}

impl MemoryStore {
    /// Creates a store in the new schema `store.name`; fails if that schema exists.
    /// `vector_index` builds an HNSW index on each embedding column; without it searches are
    /// exact.
    pub fn create(
        store: &PostgresStore,
        embedding_dim: usize,
        vector_index: bool,
    ) -> ZResult<Self> {
        let name = &store.name;
        let session = Arc::new(PgSession::connect(store)?);
        ensure_vector_extension(&session)?;
        session.begin_write(&[(&[], Some(schema_ddl_lock_key(name)))], None)?;
        let created = (|| {
            if session.schema_exists()? {
                return Err(Status::already_exists(format!(
                    "postgres store {name} already exists"
                )));
            }
            session.with_client(|client| {
                client.batch_execute(&format!(
                    "CREATE SCHEMA {schema}; CREATE SEQUENCE {schema}.write_seq;",
                    schema = quote(name)
                ))
            })?;
            let mut schemas = collection_schemas(embedding_dim, span_schema(embedding_dim));
            let store = Self::from_tables(session.clone(), |table| {
                let table = PgTable::new(session.clone(), take_schema(&mut schemas, table)?)?;
                table.create(vector_index)?;
                Ok(Arc::new(table))
            })?;
            session.with_client(|client| client.batch_execute(OPEN_JOBS_INDEX_DDL))?;
            session.with_client(|client| write_schema_version(client, SCHEMA_VERSION))?;
            if session.tenant_isolation {
                isolate_tenants(&session, embedding_dim)?;
            }
            Ok(store)
        })();
        session.finish(created)
    }

    #[doc = "Opens the store in the schema `store.name`."]
    pub fn open(store: &PostgresStore) -> ZResult<Self> {
        let name = &store.name;
        let session = Arc::new(PgSession::connect(store)?);
        if !session.schema_exists()? {
            return Err(Status::not_found(format!(
                "postgres store {name} does not exist"
            )));
        }
        let embedding_dim =
            if read_schema_version(&session)? == SCHEMA_VERSION && !store.tenant_isolation {
                session.embedding_dim()?
            } else {
                session.begin_write(&[(&[], Some(schema_ddl_lock_key(name)))], None)?;
                let opened = (|| {
                    let embedding_dim = session.embedding_dim()?;
                    prepare_schema_in_tx(&session, embedding_dim)?;
                    Ok(embedding_dim)
                })();
                session.finish(opened)?
            };
        let schema_indexes = PgTable::load_schema_indexes(&session)?;
        let mut schemas = collection_schemas(embedding_dim, span_schema(embedding_dim));
        Self::from_tables(session.clone(), |table_name| {
            let table = PgTable::new(session.clone(), take_schema(&mut schemas, table_name)?)?;
            table.load_hnsw_fields(&schema_indexes);
            Ok(Arc::new(table))
        })
    }
}

/// Deletes the store in the schema `store.name` and every row it holds.
pub fn drop_store(store: &PostgresStore) -> ZResult<()> {
    PgSession::connect(store)?.with_client(|client| {
        client.batch_execute(&format!(
            "DROP SCHEMA IF EXISTS {} CASCADE",
            quote(&store.name)
        ))
    })
}

pub(crate) fn pg_error(error: postgres::Error) -> Status {
    match error.as_db_error() {
        Some(db) => Status::io_error(format!("postgres: {} ({})", db.message(), db.code().code())),
        None => match std::error::Error::source(&error) {
            Some(cause) => Status::io_error(format!("postgres: {error}: {cause}")),
            None => Status::io_error(format!("postgres: {error}")),
        },
    }
}
