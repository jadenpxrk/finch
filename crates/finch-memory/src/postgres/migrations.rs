use super::session::PgSession;
use super::sql::quote;
use super::table::{
    hnsw_index_ddl, hnsw_index_name, scope_indexes_ddl, Column, ColumnKind, PgTable,
};
use crate::row::{span_from_doc, state_record_from_doc};
use crate::schema::{
    span_schema, CLAIMS_COLLECTION, ENTITY_ALIASES_COLLECTION, SLOTS_COLLECTION, SPANS_COLLECTION,
    STATE_RECORDS_COLLECTION,
};
use crate::store::state_records::state_lexical_terms;
use crate::store::{collection_schemas, span_term_counts, OPEN_JOBS_INDEX_DDL};
use finch_types::{Status, ZResult};
use postgres::Client;
use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

type Migration = fn(&Arc<PgSession>, usize) -> ZResult<()>;

const MIGRATIONS: &[Migration] = &[
    migrate_to_1,
    migrate_to_2,
    migrate_to_3,
    migrate_to_4,
    migrate_to_5,
    migrate_to_6,
    migrate_to_7,
];
pub(super) const SCHEMA_VERSION: usize = MIGRATIONS.len();
const HNSW_BUILD_WORK_MEM_BYTES: i64 = 512 * 1024 * 1024;
const VECTOR_EXTENSION_LOCK_KEY: i64 = 0x5645_4354_4f52_4558;

pub(super) fn schema_ddl_lock_key(schema: &str) -> i64 {
    let lock = crate::ingest::stable_hash_hex(&["finch_schema", schema]);
    u64::from_str_radix(&lock, 16).map_or(0, |key| key as i64)
}

pub(super) fn prepare_schema_in_tx(session: &Arc<PgSession>, embedding_dim: usize) -> ZResult<()> {
    let version = session.with_client(|client| {
        let table = client.query_opt(
            "SELECT 1 FROM pg_tables \
             WHERE schemaname = current_schema() AND tablename = 'finch_meta'",
            &[],
        )?;
        match table {
            Some(_) => client
                .query_opt("SELECT schema_version FROM finch_meta", &[])
                .map(|row| row.map_or(0, |row| row.get::<_, i32>(0))),
            None => Ok(0),
        }
    })?;
    let version = usize::try_from(version).unwrap_or(0);
    if version > SCHEMA_VERSION {
        return Err(Status::unimplemented(format!(
            "postgres store {} has schema version {version}, and this Finch knows versions \
             up to {SCHEMA_VERSION}",
            session.schema
        )));
    }
    if version < SCHEMA_VERSION {
        for migration in &MIGRATIONS[version..] {
            migration(session, embedding_dim)?;
        }
        session.with_client(|client| write_schema_version(client, SCHEMA_VERSION))?;
    }
    if session.tenant_isolation {
        isolate_tenants(session, embedding_dim)?;
    }
    Ok(())
}

pub(super) fn write_schema_version(
    client: &mut Client,
    version: usize,
) -> Result<(), postgres::Error> {
    let version = i32::try_from(version).unwrap_or(i32::MAX);
    client.batch_execute(
        "CREATE TABLE IF NOT EXISTS finch_meta (schema_version integer NOT NULL); \
         DELETE FROM finch_meta;",
    )?;
    client
        .execute("INSERT INTO finch_meta VALUES ($1)", &[&version])
        .map(drop)
}

fn migrate_to_1(session: &Arc<PgSession>, embedding_dim: usize) -> ZResult<()> {
    let tables = add_missing_tables_and_columns(session, embedding_dim)?;
    let had_terms = session.with_client(|client| {
        client
            .query_opt("SELECT to_regclass('memory_terms')::text", &[])
            .map(|row| {
                row.and_then(|row| row.get::<_, Option<String>>(0))
                    .is_some()
            })
    })?;
    if had_terms {
        let spans = &tables[SPANS_COLLECTION];
        let indexed = spans.pks_where(
            "lexical_terms IS NULL AND EXISTS \
             (SELECT 1 FROM memory_terms t WHERE t.span_id = memory_spans.pk)",
        )?;
        spans.backfill_terms("lexical_terms", indexed, |doc| {
            Ok(span_term_counts(&span_from_doc(doc)?)
                .0
                .into_keys()
                .collect())
        })?;
    }
    let state_records = &tables[STATE_RECORDS_COLLECTION];
    let pending = state_records.pks_where("lexical_terms IS NULL")?;
    state_records.backfill_terms("lexical_terms", pending, |doc| {
        Ok(state_lexical_terms(&state_record_from_doc(doc)?))
    })?;
    session.with_client(|client| {
        client.batch_execute(&format!(
            "UPDATE memory_spans SET lexical_terms = '{{}}' WHERE lexical_terms IS NULL; \
             DROP TABLE IF EXISTS memory_terms; \
             UPDATE {claims} SET evidence_ids = ARRAY(SELECT DISTINCT id COLLATE \"C\" \
               FROM jsonb_array_elements_text(COALESCE(source_spans_json, '[]')::jsonb \
                 || COALESCE(source_eps_json, '[]')::jsonb) AS e(id) ORDER BY 1) \
             WHERE evidence_ids IS NULL; \
             {OPEN_JOBS_INDEX_DDL};",
            claims = quote(CLAIMS_COLLECTION)
        ))
    })
}

fn migrate_to_2(session: &Arc<PgSession>, embedding_dim: usize) -> ZResult<()> {
    add_missing_tables_and_columns(session, embedding_dim).map(drop)
}

fn migrate_to_3(session: &Arc<PgSession>, embedding_dim: usize) -> ZResult<()> {
    let ddl = collection_schemas(embedding_dim, span_schema(embedding_dim))
        .keys()
        .map(|name| scope_indexes_ddl(name))
        .collect::<String>();
    session.with_client(|client| client.batch_execute(&ddl))
}

fn migrate_to_4(session: &Arc<PgSession>, embedding_dim: usize) -> ZResult<()> {
    let spans_hnsw = hnsw_index_name(SPANS_COLLECTION, "embedding");
    let claims_hnsw = hnsw_index_name(CLAIMS_COLLECTION, "embedding");
    let (has_spans_hnsw, has_claims_hnsw) = session.with_client(|client| {
        let rows = client.query(
            "SELECT indexname FROM pg_indexes \
             WHERE schemaname = current_schema() AND indexname IN ($1, $2)",
            &[&spans_hnsw, &claims_hnsw],
        )?;
        let names = rows
            .iter()
            .map(|row| row.get::<_, String>(0))
            .collect::<BTreeSet<_>>();
        Ok((names.contains(&spans_hnsw), names.contains(&claims_hnsw)))
    })?;
    if !has_spans_hnsw || has_claims_hnsw {
        return Ok(());
    }
    let claim_col = Column {
        name: "embedding".to_string(),
        kind: ColumnKind::Vector,
        dimension: embedding_dim,
        indexed: true,
    };
    let ddl = format!(
        "{} ANALYZE {};",
        hnsw_index_ddl(CLAIMS_COLLECTION, &claim_col, None),
        quote(CLAIMS_COLLECTION)
    );
    execute_with_hnsw_work_mem(session, &ddl)
}

fn migrate_to_5(session: &Arc<PgSession>, _embedding_dim: usize) -> ZResult<()> {
    let ddl = format!(
        "ALTER TABLE {} ALTER COLUMN lexical_terms SET STATISTICS 2000; \
         ALTER TABLE {} ALTER COLUMN lexical_terms SET STATISTICS 500; \
         ANALYZE {}; \
         ANALYZE {};",
        quote(SPANS_COLLECTION),
        quote(STATE_RECORDS_COLLECTION),
        quote(SPANS_COLLECTION),
        quote(STATE_RECORDS_COLLECTION),
    );
    session.with_client(|client| client.batch_execute(&ddl))
}

fn migrate_to_6(session: &Arc<PgSession>, _embedding_dim: usize) -> ZResult<()> {
    let ddl = format!(
        "CREATE INDEX IF NOT EXISTS {alias_idx} ON {entity_aliases} (\"alias_key\"); \
         CREATE INDEX IF NOT EXISTS {slot_key_idx} ON {slots} (\"slot_key\"); \
         CREATE INDEX IF NOT EXISTS {predicate_key_idx} ON {slots} (\"predicate_key\"); \
         ANALYZE {entity_aliases}; \
         ANALYZE {slots};",
        alias_idx = quote(&format!("{ENTITY_ALIASES_COLLECTION}_alias_key_idx")),
        entity_aliases = quote(ENTITY_ALIASES_COLLECTION),
        slot_key_idx = quote(&format!("{SLOTS_COLLECTION}_slot_key_idx")),
        predicate_key_idx = quote(&format!("{SLOTS_COLLECTION}_predicate_key_idx")),
        slots = quote(SLOTS_COLLECTION),
    );
    session.with_client(|client| client.batch_execute(&ddl))
}

pub(super) fn ensure_vector_extension(session: &PgSession) -> ZResult<()> {
    let installed = session.with_client(|client| {
        client
            .query_opt("SELECT 1 FROM pg_extension WHERE extname = 'vector'", &[])
            .map(|row| row.is_some())
    })?;
    if installed {
        return Ok(());
    }
    session.with_client(|client| {
        client.batch_execute("BEGIN")?;
        let outcome = (|| {
            client.execute(
                "SELECT pg_advisory_xact_lock($1)",
                &[&VECTOR_EXTENSION_LOCK_KEY],
            )?;
            client.batch_execute("CREATE EXTENSION IF NOT EXISTS vector")
        })();
        match outcome {
            Ok(()) => client.batch_execute("COMMIT"),
            Err(err) => {
                let _ = client.batch_execute("ROLLBACK");
                Err(err)
            }
        }
    })
}

fn migrate_to_7(session: &Arc<PgSession>, embedding_dim: usize) -> ZResult<()> {
    add_missing_tables_and_columns(session, embedding_dim).map(drop)
}

pub(super) fn execute_with_hnsw_work_mem(session: &Arc<PgSession>, ddl: &str) -> ZResult<()> {
    let in_tx = session.in_transaction();
    session.with_client(|client| {
        let prev = client
            .query_opt(
                "SELECT current_setting('maintenance_work_mem'), \
                        pg_size_bytes(current_setting('maintenance_work_mem'))",
                &[],
            )?
            .map(|row| (row.get::<_, String>(0), row.get::<_, i64>(1)));
        let raised = match &prev {
            Some((_, bytes)) if *bytes < HNSW_BUILD_WORK_MEM_BYTES => {
                let stmt = if in_tx {
                    "SET LOCAL maintenance_work_mem = '512MB'"
                } else {
                    "SET maintenance_work_mem = '512MB'"
                };
                client.batch_execute(stmt).is_ok()
            }
            _ => false,
        };
        let result = client.batch_execute(ddl);
        if raised && !in_tx {
            if let Some((orig, _)) = &prev {
                let escaped = orig.replace('\'', "''");
                let _ = client.batch_execute(&format!("SET maintenance_work_mem = '{escaped}'"));
            }
        }
        result
    })
}

fn add_missing_tables_and_columns(
    session: &Arc<PgSession>,
    embedding_dim: usize,
) -> ZResult<BTreeMap<String, PgTable>> {
    let spans_hnsw = hnsw_index_name(SPANS_COLLECTION, "embedding");
    let vector_index = session.with_client(|client| {
        client
            .query_opt(
                "SELECT 1 FROM pg_indexes WHERE schemaname = current_schema() AND indexname = $1",
                &[&spans_hnsw],
            )
            .map(|row| row.is_some())
    })?;
    let mut tables = BTreeMap::new();
    for (name, schema) in collection_schemas(embedding_dim, span_schema(embedding_dim)) {
        let table = PgTable::new(session.clone(), schema)?;
        let present = session.with_client(|client| {
            client.query(
                "SELECT column_name::text FROM information_schema.columns \
                 WHERE table_schema = current_schema() AND table_name = $1",
                &[&name],
            )
        })?;
        let present = present
            .iter()
            .map(|row| row.get::<_, String>(0))
            .collect::<BTreeSet<_>>();
        if present.is_empty() {
            table.create(vector_index)?;
        } else {
            let indexed = session.with_client(|client| {
                client.query(
                    "SELECT a.attname::text FROM pg_index i \
                     JOIN pg_class t ON t.oid = i.indrelid \
                     JOIN pg_attribute a ON a.attrelid = t.oid AND a.attnum = i.indkey[0] \
                     WHERE t.relnamespace = current_schema()::regnamespace \
                       AND t.relname = $1 AND i.indnatts = 1",
                    &[&name],
                )
            })?;
            let indexed = indexed
                .iter()
                .map(|row| row.get::<_, String>(0))
                .collect::<BTreeSet<_>>();
            table.add_columns(&present, &indexed, vector_index)?;
        }
        tables.insert(name, table);
    }
    Ok(tables)
}

pub(super) fn isolate_tenants(session: &PgSession, embedding_dim: usize) -> ZResult<()> {
    let bypasses = session.with_client(|client| {
        client
            .query_one(
                "SELECT rolsuper OR rolbypassrls FROM pg_roles WHERE rolname = current_user",
                &[],
            )
            .map(|row| row.get::<_, bool>(0))
    })?;
    if bypasses {
        return Err(Status::permission_denied(
            "tenant isolation needs a postgres role that does not bypass row-level security",
        ));
    }
    let ddl = collection_schemas(embedding_dim, span_schema(embedding_dim))
        .keys()
        .map(|name| {
            let table = quote(name);
            format!(
                "ALTER TABLE {table} ENABLE ROW LEVEL SECURITY; \
                 ALTER TABLE {table} FORCE ROW LEVEL SECURITY; \
                 DROP POLICY IF EXISTS finch_tenant ON {table}; \
                 CREATE POLICY finch_tenant ON {table} \
                 USING (tenant_id = NULLIF(current_setting('finch.tenant_id', true), ''));"
            )
        })
        .collect::<String>();
    session.with_client(|client| client.batch_execute(&ddl))
}
