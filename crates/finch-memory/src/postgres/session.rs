use super::sql::quote;
use super::{pg_error, PostgresStore};
use finch_types::{Status, ZResult};
use parking_lot::{Condvar, Mutex};
use postgres::Client;
use std::collections::HashMap;
use std::sync::Arc;
use std::thread::{self, ThreadId};
use tokio_postgres_rustls::MakeRustlsConnect;

fn schema_lock_salt(schema: &str) -> i64 {
    let salt = crate::ingest::stable_hash_hex(&["finch_lock", schema]);
    u64::from_str_radix(&salt, 16).map_or(0, |salt| salt as i64) & i64::MAX
}

pub(crate) struct PgSession {
    pub(super) url: String,
    pub(super) schema: String,
    pub(super) pool: Mutex<Pool>,
    released: Condvar,
    bound: Mutex<HashMap<ThreadId, BoundTx>>,
    tls: MakeRustlsConnect,
    max_connections: usize,
    pub(crate) tenant_isolation: bool,
    lock_salt: i64,
}

enum SnapshotExport {
    Unchecked,
    Unavailable,
    Exported(String),
}

struct BoundTx {
    client: Client,
    read_only: bool,
    exported_snapshot: SnapshotExport,
    tenant: Option<String>,
}

pub(super) struct Pool {
    pub(super) idle: Vec<Client>,
    pub(super) open: usize,
}

impl PgSession {
    pub(super) fn connect(store: &PostgresStore) -> ZResult<Self> {
        let (url, schema) = (store.url.as_str(), store.name.as_str());
        if store.max_connections == 0 {
            return Err(Status::invalid_argument(
                "a postgres store needs at least one connection",
            ));
        }
        if schema.is_empty()
            || schema.len() > 63
            || !schema
                .bytes()
                .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'_')
        {
            return Err(Status::invalid_argument(format!(
                "postgres store name {schema:?} must be 1-63 characters of a-z, 0-9, or _"
            )));
        }
        let tls = tls_connector(store.tls_root_certificates.as_deref())?;
        let first = open_connection(url, schema, &tls)?;
        Ok(Self {
            url: url.to_string(),
            schema: schema.to_string(),
            tls,
            pool: Mutex::new(Pool {
                idle: vec![first],
                open: 1,
            }),
            released: Condvar::new(),
            bound: Mutex::new(HashMap::new()),
            max_connections: store.max_connections,
            tenant_isolation: store.tenant_isolation,
            lock_salt: schema_lock_salt(schema),
        })
    }

    pub(crate) fn advisory_key(&self, key: i64) -> i64 {
        key ^ self.lock_salt
    }

    pub(super) fn schema_exists(&self) -> ZResult<bool> {
        let schema = self.schema.clone();
        self.with_client(|client| {
            client
                .query_opt("SELECT 1 FROM pg_namespace WHERE nspname = $1", &[&schema])
                .map(|row| row.is_some())
        })
    }

    pub(crate) fn embedding_dim(&self) -> ZResult<usize> {
        let dim: i32 = self
            .with_client(|client| {
                client.query_one(
                    "SELECT atttypmod FROM pg_attribute \
                     WHERE attrelid = to_regclass('memory_spans') AND attname = 'embedding'",
                    &[],
                )
            })?
            .get(0);
        usize::try_from(dim)
            .map_err(|_| Status::internal(format!("memory_spans.embedding has dimension {dim}")))
    }

    pub(super) fn checkout(&self) -> ZResult<Client> {
        let mut pool = self.pool.lock();
        loop {
            if let Some(client) = pool.idle.pop() {
                return Ok(client);
            }
            if pool.open < self.max_connections {
                pool.open += 1;
                drop(pool);
                return open_connection(&self.url, &self.schema, &self.tls)
                    .inspect_err(|_| self.free_slot());
            }
            self.released.wait(&mut pool);
        }
    }

    fn checkin(&self, client: Client) {
        if client.is_closed() {
            return self.discard(client);
        }
        self.pool.lock().idle.push(client);
        self.released.notify_one();
    }

    fn free_slot(&self) {
        self.pool.lock().open -= 1;
        self.released.notify_one();
    }

    fn checkout_open(&self) -> ZResult<Client> {
        let client = self.checkout()?;
        if client.is_closed() {
            return self.reopen(client);
        }
        Ok(client)
    }

    fn try_checkout_open(&self) -> ZResult<Option<Client>> {
        let maybe_client = {
            let mut pool = self.pool.lock();
            if let Some(client) = pool.idle.pop() {
                Some(Ok(client))
            } else if pool.open < self.max_connections {
                pool.open += 1;
                Some(Err(()))
            } else {
                None
            }
        };
        let Some(slot) = maybe_client else {
            return Ok(None);
        };
        let client = match slot {
            Ok(client) if !client.is_closed() => client,
            Ok(lost) => self.reopen(lost)?,
            Err(()) => open_connection(&self.url, &self.schema, &self.tls)
                .inspect_err(|_| self.free_slot())?,
        };
        Ok(Some(client))
    }

    fn reopen(&self, lost: Client) -> ZResult<Client> {
        match open_connection(&self.url, &self.schema, &self.tls) {
            Ok(client) => Ok(client),
            Err(status) => {
                self.discard(lost);
                Err(status)
            }
        }
    }

    pub(super) fn discard(&self, client: Client) {
        drop(client);
        self.free_slot();
    }

    pub(crate) fn with_client<T>(
        &self,
        mut run: impl FnMut(&mut Client) -> Result<T, postgres::Error>,
    ) -> ZResult<T> {
        let thread = thread::current().id();
        let bound = self.bound.lock().remove(&thread);
        if let Some(mut tx) = bound {
            let result = run(&mut tx.client);
            self.bound.lock().insert(thread, tx);
            return result.map_err(pg_error);
        }
        let mut client = self.checkout_open()?;
        let result = match run(&mut client) {
            Err(error) if connection_lost(&error) => {
                client = self.reopen(client)?;
                run(&mut client).map_err(pg_error)
            }
            result => result.map_err(pg_error),
        };
        self.checkin(client);
        result
    }

    pub(crate) fn in_transaction(&self) -> bool {
        self.bound.lock().contains_key(&thread::current().id())
    }

    pub(crate) fn begin_write(
        &self,
        locks: &[(&[i64], Option<i64>)],
        tenant: Option<&str>,
    ) -> ZResult<()> {
        self.begin("BEGIN", locks, tenant, false)
    }

    pub(crate) fn begin_snapshot(&self, tenant: Option<&str>) -> ZResult<()> {
        self.begin(
            "BEGIN ISOLATION LEVEL REPEATABLE READ READ ONLY",
            &[],
            tenant,
            true,
        )
    }

    pub(super) fn begin(
        &self,
        statement: &str,
        locks: &[(&[i64], Option<i64>)],
        tenant: Option<&str>,
        read_only: bool,
    ) -> ZResult<()> {
        if self.in_transaction() {
            return Err(Status::internal("a postgres transaction is already open"));
        }
        let mut client = self.checkout_open()?;
        let start = |client: &mut Client| {
            client.batch_execute(statement)?;
            for (shared, exclusive) in locks {
                for key in *shared {
                    let key = self.advisory_key(*key);
                    client.execute("SELECT pg_advisory_xact_lock_shared($1)", &[&key])?;
                }
                if let Some(key) = exclusive {
                    let key = self.advisory_key(*key);
                    client.execute("SELECT pg_advisory_xact_lock($1)", &[&key])?;
                }
            }
            if let Some(tenant) = tenant {
                client.execute("SELECT set_config('finch.tenant_id', $1, true)", &[&tenant])?;
            }
            Ok(())
        };
        let mut started = start(&mut client);
        if started.as_ref().is_err_and(connection_lost) {
            client = self.reopen(client)?;
            started = start(&mut client);
        }
        if let Err(error) = started {
            match client.batch_execute("ROLLBACK") {
                Ok(()) => self.checkin(client),
                Err(_) => self.discard(client),
            }
            return Err(pg_error(error));
        }
        self.bound.lock().insert(
            thread::current().id(),
            BoundTx {
                client,
                read_only,
                exported_snapshot: SnapshotExport::Unchecked,
                tenant: tenant.map(str::to_string),
            },
        );
        Ok(())
    }

    pub(crate) fn parallel_read_pair<A, B>(
        &self,
        left: impl FnOnce() -> ZResult<A>,
        right: impl FnOnce() -> ZResult<B> + Send,
    ) -> ZResult<(A, B)>
    where
        B: Send,
    {
        if self.max_connections < 2 {
            return Ok((left()?, right()?));
        }
        let Some((snapshot_id, tenant)) = self.export_active_read_snapshot()? else {
            return Ok((left()?, right()?));
        };
        let Some(mut worker_client) = self.try_checkout_open()? else {
            return Ok((left()?, right()?));
        };
        let attach = |client: &mut Client| {
            let escaped = snapshot_id.replace('\'', "''");
            client.batch_execute(&format!(
                "BEGIN ISOLATION LEVEL REPEATABLE READ READ ONLY; \
                 SET TRANSACTION SNAPSHOT '{escaped}';"
            ))?;
            if let Some(tenant) = tenant.as_deref() {
                client.execute("SELECT set_config('finch.tenant_id', $1, true)", &[&tenant])?;
            }
            Ok::<_, postgres::Error>(())
        };
        let mut attached = attach(&mut worker_client);
        if attached.as_ref().is_err_and(connection_lost) {
            worker_client = self.reopen(worker_client)?;
            attached = attach(&mut worker_client);
        }
        if let Err(error) = attached {
            match worker_client.batch_execute("ROLLBACK") {
                Ok(()) => self.checkin(worker_client),
                Err(_) => self.discard(worker_client),
            }
            return Err(pg_error(error));
        }
        std::thread::scope(|s| {
            let right_task = s.spawn(move || {
                struct WorkerCleanup<'a> {
                    session: &'a PgSession,
                    ends_cache: bool,
                }
                impl Drop for WorkerCleanup<'_> {
                    fn drop(&mut self) {
                        if self.ends_cache {
                            crate::table::end_read_cache();
                        }
                        let _ = self.session.rollback();
                    }
                }
                self.bound.lock().insert(
                    thread::current().id(),
                    BoundTx {
                        client: worker_client,
                        read_only: true,
                        exported_snapshot: SnapshotExport::Exported(snapshot_id),
                        tenant,
                    },
                );
                let _cleanup = WorkerCleanup {
                    session: self,
                    ends_cache: crate::table::begin_read_cache(),
                };
                right()
            });
            let left_res = left();
            let right_res = right_task
                .join()
                .unwrap_or_else(|_| Err(Status::internal("parallel read worker panicked")));
            Ok((left_res?, right_res?))
        })
    }

    fn export_active_read_snapshot(&self) -> ZResult<Option<(String, Option<String>)>> {
        let thread = thread::current().id();
        let Some(mut tx) = self.bound.lock().remove(&thread) else {
            return Ok(None);
        };
        if !tx.read_only {
            self.bound.lock().insert(thread, tx);
            return Ok(None);
        }
        let result = match &tx.exported_snapshot {
            SnapshotExport::Exported(id) => Ok(Some((id.clone(), tx.tenant.clone()))),
            SnapshotExport::Unavailable => Ok(None),
            SnapshotExport::Unchecked => tx
                .client
                .query_one(
                    "SELECT CASE WHEN pg_is_in_recovery() THEN NULL ELSE pg_export_snapshot() END",
                    &[],
                )
                .map(|row| {
                    let id: Option<String> = row.get(0);
                    match id {
                        Some(id) => {
                            tx.exported_snapshot = SnapshotExport::Exported(id.clone());
                            Some((id, tx.tenant.clone()))
                        }
                        None => {
                            tx.exported_snapshot = SnapshotExport::Unavailable;
                            None
                        }
                    }
                })
                .map_err(pg_error),
        };
        self.bound.lock().insert(thread, tx);
        result
    }

    pub(crate) fn commit(&self) -> ZResult<()> {
        self.end("COMMIT")
    }

    pub(crate) fn finish<T>(&self, result: ZResult<T>) -> ZResult<T> {
        match result {
            Ok(value) => {
                self.commit()?;
                Ok(value)
            }
            Err(error) => match self.rollback() {
                Ok(()) => Err(error),
                Err(rollback) => Err(Status::internal(format!(
                    "{error}; rolling it back failed: {rollback}"
                ))),
            },
        }
    }

    pub(super) fn check_tenant_bound(&self, table: &str) -> ZResult<()> {
        if self.tenant_isolation && !self.in_transaction() {
            return Err(Status::permission_denied(format!(
                "tenant isolation is on, so {table} is read and written only by an operation \
                 with a tenant scope"
            )));
        }
        Ok(())
    }

    pub(crate) fn rollback(&self) -> ZResult<()> {
        if !self.in_transaction() {
            return Ok(());
        }
        self.end("ROLLBACK")
    }

    fn end(&self, statement: &str) -> ZResult<()> {
        let mut tx = self
            .bound
            .lock()
            .remove(&thread::current().id())
            .ok_or_else(|| Status::internal("no postgres transaction to end"))?;
        let ended = tx.client.batch_execute(statement).map_err(pg_error);
        self.checkin(tx.client);
        ended
    }

    #[cfg(test)]
    pub(crate) fn open_connections(&self) -> usize {
        self.pool.lock().open
    }
}

fn tls_connector(extra_roots: Option<&std::path::Path>) -> ZResult<MakeRustlsConnect> {
    use rustls_pki_types::pem::PemObject;
    let mut roots =
        rustls::RootCertStore::from_iter(webpki_roots::TLS_SERVER_ROOTS.iter().cloned());
    if let Some(path) = extra_roots {
        let certificates = rustls_pki_types::CertificateDer::pem_file_iter(path)
            .and_then(|certificates| certificates.collect::<Result<Vec<_>, _>>())
            .map_err(|e| {
                Status::invalid_argument(format!("TLS root certificates {}: {e}", path.display()))
            })?;
        if certificates.is_empty() {
            return Err(Status::invalid_argument(format!(
                "TLS root certificates {} holds no certificate",
                path.display()
            )));
        }
        for certificate in certificates {
            roots.add(certificate).map_err(|e| {
                Status::invalid_argument(format!("TLS root certificates {}: {e}", path.display()))
            })?;
        }
    }
    let provider = Arc::new(rustls::crypto::ring::default_provider());
    let config = rustls::ClientConfig::builder_with_provider(provider)
        .with_safe_default_protocol_versions()
        .map_err(|e| Status::internal(format!("TLS setup: {e}")))?
        .with_root_certificates(roots)
        .with_no_client_auth();
    Ok(MakeRustlsConnect::new(config))
}

fn open_connection(url: &str, schema: &str, tls: &MakeRustlsConnect) -> ZResult<Client> {
    let mut client = Client::connect(url, tls.clone()).map_err(pg_error)?;
    client
        .batch_execute(&format!(
            "SET search_path TO {}, public; SET hnsw.ef_search = 400; \
             SET hnsw.iterative_scan = relaxed_order;",
            quote(schema)
        ))
        .map_err(pg_error)?;
    Ok(client)
}

fn connection_lost(error: &postgres::Error) -> bool {
    use postgres::error::SqlState;
    error.is_closed()
        || error
            .code()
            .is_some_and(|code| [SqlState::ADMIN_SHUTDOWN, SqlState::CRASH_SHUTDOWN].contains(code))
}
