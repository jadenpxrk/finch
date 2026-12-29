use super::migrations::SCHEMA_VERSION;
use super::session::PgSession;
use super::*;
use crate::store::MemoryStore;
use finch_types::{Doc, HnswIndexParams, VectorQuery, ZResult};
use postgres::Client;
use std::collections::BTreeSet;
use std::sync::Arc;
use std::thread;

use crate::{
    ActorKind, ChunkOptions, ClaimKind, ClaimPolarity, EpisodeInput, ManualClaimInput, MemoryScope,
    SourceKind, Visibility,
};
use postgres::NoTls;

#[test]
fn sslmode_require_refuses_a_server_without_tls() {
    let url = crate::test_postgres_url();
    let separator = if url.contains('?') { '&' } else { '?' };
    let store = PostgresStore::new(format!("{url}{separator}sslmode=require"), "t_tls_require");
    let error = MemoryStore::open(&store)
        .err()
        .expect("a server without TLS must be refused");
    assert!(
        error.message().contains("server does not support TLS"),
        "{}",
        error.message()
    );
}

#[test]
fn tls_root_certificates_must_name_a_file_with_certificates() {
    let url = crate::test_postgres_url();
    let dir = std::env::temp_dir().join(format!("finch_tls_roots_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let empty = dir.join("empty.pem");
    std::fs::write(&empty, "not a certificate\n").unwrap();
    for path in [dir.join("missing.pem"), empty] {
        let store = PostgresStore {
            tls_root_certificates: Some(path.clone()),
            ..PostgresStore::new(&url, "t_tls_roots")
        };
        let error = MemoryStore::open(&store)
            .err()
            .expect("bad roots must be refused");
        assert!(
            error.code() == finch_types::StatusCode::InvalidArgument,
            "{}: {}",
            path.display(),
            error.message()
        );
    }
    std::fs::remove_dir_all(dir).unwrap();
}

fn episode(scope: &MemoryScope, id: &str, text: &str) -> EpisodeInput {
    EpisodeInput {
        id: Some(id.to_string()),
        scope: scope.clone(),
        visibility: Visibility::Private,
        policy_tags: Vec::new(),
        source_kind: SourceKind::UserMessage,
        actor: ActorKind::User,
        sequence_no: 1,
        event_time_ms: Some(10),
        valid_from_ms: None,
        valid_to_ms: None,
        raw_text: text.to_string(),
        blob_ref: None,
        mime_type: None,
        causal_parent_ids: Vec::new(),
        metadata_json: None,
    }
}

fn chunks() -> ChunkOptions {
    ChunkOptions {
        max_chars: 24,
        overlap_chars: 0,
        chunker_version: "test".to_string(),
    }
}

fn seed(store: &MemoryStore, scope: &MemoryScope) {
    let ingested = store
        .ingest_episode(
            episode(
                scope,
                "ep1",
                "alpha beta gamma alpha delta epsilon zeta gamma",
            ),
            11,
            &chunks(),
        )
        .unwrap();
    let mut plain = ingested.spans[0].clone();
    plain.id = "plain_span".to_string();
    store
        .append_vector_spans(&[(plain, vec![1.0, 0.0, 0.0])])
        .unwrap();
    store
        .add_manual_claim(
            ManualClaimInput {
                id: Some("c1".to_string()),
                scope: scope.clone(),
                visibility: Visibility::Private,
                policy_tags: Vec::new(),
                claim_text: "Alpha status is green".to_string(),
                subject: Some("alpha".to_string()),
                predicate: Some("status".to_string()),
                object_value: Some("green".to_string()),
                claim_kind: ClaimKind::Fact,
                cardinality: None,
                polarity: ClaimPolarity::Affirmative,
                source_span_ids: vec![ingested.spans[0].id.clone()],
                source_episode_ids: vec!["ep1".to_string()],
                asserted_by: "user".to_string(),
                confidence: None,
                observed_at_ms: 10,
                valid_from_ms: Some(10),
                valid_to_ms: None,
            },
            None,
        )
        .unwrap();
}

fn column(
    admin: &mut Client,
    schema: &str,
    table: &str,
    column: &str,
) -> Vec<(String, Vec<String>)> {
    admin
        .query(
            &format!("SELECT pk, {column} FROM {schema}.{table} ORDER BY pk"),
            &[],
        )
        .unwrap()
        .iter()
        .map(|row| (row.get(0), row.get(1)))
        .collect()
}

#[test]
fn open_migrates_a_version_0_store_in_place() {
    let url = crate::test_postgres_url();
    let _guard = crate::TEST_STORE_MUTEX.exclusive().unwrap();
    let old = PostgresStore::new(&url, "t_migrate_old");
    let fresh = PostgresStore::new(&url, "t_migrate_fresh");
    let scope = MemoryScope::new("s");
    for location in [&old, &fresh] {
        drop_store(location).unwrap();
        seed(&MemoryStore::create(location, 3, false).unwrap(), &scope);
    }
    let mut admin = Client::connect(&url, NoTls).unwrap();
    let written = [
        ("memory_spans", "lexical_terms"),
        ("memory_claims", "evidence_ids"),
        ("memory_state_records", "lexical_terms"),
    ]
    .map(|(table, name)| column(&mut admin, "t_migrate_old", table, name));
    assert!(written
        .iter()
        .all(|rows| rows.iter().any(|(_, terms)| !terms.is_empty())));
    admin
        .batch_execute(
            "SET search_path TO t_migrate_old, public; \
             DROP TABLE finch_meta; \
             CREATE TABLE memory_terms (pk text PRIMARY KEY, seq bigint NOT NULL, \
               space_id text, tenant_id text, user_id text, agent_id text, project_id text, \
               thread_id text, visibility text, policy_tags_json text, id text, term text, \
               span_id text, tf bigint, doc_len bigint); \
             INSERT INTO memory_terms (pk, seq, space_id, id, term, span_id, tf, doc_len) \
               SELECT pk || ':' || term, 0, space_id, pk || ':' || term, term, pk, 1, 1 \
               FROM memory_spans, unnest(lexical_terms) AS term; \
             ALTER TABLE memory_spans DROP COLUMN lexical_terms; \
             ALTER TABLE memory_claims DROP COLUMN evidence_ids; \
             ALTER TABLE memory_state_records DROP COLUMN lexical_terms; \
             RESET search_path;",
        )
        .unwrap();

    let migrated = MemoryStore::open(&old).unwrap();
    let version = |admin: &mut Client| -> (i32, String) {
        let row = admin
            .query_one(
                "SELECT schema_version, xmin::text FROM t_migrate_old.finch_meta",
                &[],
            )
            .unwrap();
        (row.get(0), row.get(1))
    };
    let (number, written_by) = version(&mut admin);
    assert_eq!(number as usize, SCHEMA_VERSION);
    let backfilled = [
        ("memory_spans", "lexical_terms"),
        ("memory_claims", "evidence_ids"),
        ("memory_state_records", "lexical_terms"),
    ]
    .map(|(table, name)| column(&mut admin, "t_migrate_old", table, name));
    assert_eq!(backfilled, written);
    let terms_table = admin
        .query_one(
            "SELECT to_regclass('t_migrate_old.memory_terms')::text",
            &[],
        )
        .unwrap()
        .get::<_, Option<String>>(0);
    assert_eq!(terms_table, None);
    let search = |store: &MemoryStore| {
        store
            .keyword_search_spans(&scope, "alpha gamma zeta", 10, 100, None)
            .unwrap()
            .into_iter()
            .map(|hit| (hit.span.id, hit.score))
            .collect::<Vec<_>>()
    };
    let hits = search(&migrated);
    assert!(!hits.is_empty());
    assert_eq!(hits, search(&MemoryStore::open(&fresh).unwrap()));
    drop(migrated);

    MemoryStore::open(&old).unwrap();
    assert_eq!(version(&mut admin), (number, written_by));
}

#[test]
fn open_adds_the_subject_entity_source_column_to_a_version_1_store() {
    let url = crate::test_postgres_url();
    let _guard = crate::TEST_STORE_MUTEX.exclusive().unwrap();
    let location = PostgresStore::new(&url, "t_migrate_v1");
    let scope = MemoryScope::new("s");
    drop_store(&location).unwrap();
    seed(&MemoryStore::create(&location, 3, false).unwrap(), &scope);
    let mut admin = Client::connect(&url, NoTls).unwrap();
    admin
        .batch_execute(
            "UPDATE t_migrate_v1.finch_meta SET schema_version = 1; \
             ALTER TABLE t_migrate_v1.memory_claims DROP COLUMN subject_entity_source;",
        )
        .unwrap();

    let store = MemoryStore::open(&location).unwrap();
    let claims = store.scan_claims(&scope, usize::MAX, None).unwrap();
    let version = admin
        .query_one("SELECT schema_version FROM t_migrate_v1.finch_meta", &[])
        .unwrap()
        .get::<_, i32>(0);
    let sources = admin
        .query(
            "SELECT subject_entity_source FROM t_migrate_v1.memory_claims",
            &[],
        )
        .unwrap()
        .iter()
        .map(|row| row.get::<_, Option<String>>(0))
        .collect::<Vec<_>>();
    assert_eq!(version as usize, SCHEMA_VERSION);
    assert_eq!(sources, vec![None]);
    assert_eq!(claims.len(), 1);
}

#[test]
fn open_indexes_the_existing_columns_of_a_version_1_store_once() {
    let url = crate::test_postgres_url();
    let _guard = crate::TEST_STORE_MUTEX.exclusive().unwrap();
    let location = PostgresStore::new(&url, "t_migrate_v1_indexes");
    drop_store(&location).unwrap();
    drop(MemoryStore::create(&location, 3, false).unwrap());
    let mut admin = Client::connect(&url, NoTls).unwrap();
    let mut index_counts = |downgrade: &str| {
        admin.batch_execute(downgrade).unwrap();
        [
            ("memory_spans", "source_id"),
            ("memory_rules", "trigger_slot_id"),
        ]
        .iter()
        .map(|(table, column)| {
            admin
                .query_one(
                    "SELECT count(*) FROM pg_indexes WHERE schemaname = $1 \
                         AND tablename = $2 AND indexdef LIKE '%(' || $3 || ')'",
                    &[&"t_migrate_v1_indexes", table, column],
                )
                .unwrap()
                .get::<_, i64>(0)
        })
        .collect::<Vec<_>>()
    };
    let to_version_1 = "UPDATE t_migrate_v1_indexes.finch_meta SET schema_version = 1;";
    let dropped = index_counts(&format!(
        "{to_version_1} \
         DROP INDEX t_migrate_v1_indexes.memory_spans_source_id_idx; \
         DROP INDEX t_migrate_v1_indexes.memory_rules_trigger_slot_id_idx;"
    ));
    assert_eq!(dropped, [0, 0]);

    drop(MemoryStore::open(&location).unwrap());
    assert_eq!(index_counts(to_version_1), [1, 1]);
    drop(MemoryStore::open(&location).unwrap());
    assert_eq!(index_counts(""), [1, 1]);
}

#[test]
fn open_adds_scope_indexes_to_a_version_2_store() {
    let url = crate::test_postgres_url();
    let _guard = crate::TEST_STORE_MUTEX.exclusive().unwrap();
    let location = PostgresStore::new(&url, "t_migrate_v2_scope_indexes");
    drop_store(&location).unwrap();
    drop(MemoryStore::create(&location, 3, false).unwrap());
    let mut admin = Client::connect(&url, NoTls).unwrap();
    admin
        .batch_execute(
            "UPDATE t_migrate_v2_scope_indexes.finch_meta SET schema_version = 2; \
             DROP INDEX t_migrate_v2_scope_indexes.memory_spans_scope_user_idx; \
             DROP INDEX t_migrate_v2_scope_indexes.memory_spans_scope_project_thread_idx; \
             DROP INDEX t_migrate_v2_scope_indexes.memory_spans_scope_thread_idx;",
        )
        .unwrap();

    drop(MemoryStore::open(&location).unwrap());
    let version = admin
        .query_one(
            "SELECT schema_version FROM t_migrate_v2_scope_indexes.finch_meta",
            &[],
        )
        .unwrap()
        .get::<_, i32>(0);
    let indexes = admin
        .query(
            "SELECT indexname FROM pg_indexes \
             WHERE schemaname = 't_migrate_v2_scope_indexes' \
               AND tablename = 'memory_spans' \
               AND indexname LIKE 'memory_spans_scope_%' \
             ORDER BY indexname",
            &[],
        )
        .unwrap()
        .iter()
        .map(|row| row.get::<_, String>(0))
        .collect::<Vec<_>>();
    assert_eq!(version as usize, SCHEMA_VERSION);
    assert_eq!(
        indexes,
        vec![
            "memory_spans_scope_project_thread_idx",
            "memory_spans_scope_thread_idx",
            "memory_spans_scope_user_idx",
        ]
    );
}

#[test]
fn a_store_of_a_newer_schema_version_does_not_open() {
    let url = crate::test_postgres_url();
    let _guard = crate::TEST_STORE_MUTEX.exclusive().unwrap();
    let location = PostgresStore::new(&url, "t_newer_version");
    drop_store(&location).unwrap();
    drop(MemoryStore::create(&location, 3, false).unwrap());
    Client::connect(&url, NoTls)
        .unwrap()
        .batch_execute("UPDATE t_newer_version.finch_meta SET schema_version = 99")
        .unwrap();
    let error = MemoryStore::open(&location).err().unwrap();
    assert!(error.message().contains("version 99"), "{error}");
    assert!(
        error.message().contains(&format!("up to {SCHEMA_VERSION}")),
        "{error}"
    );
}

fn tenant_role_url(url: &str) -> String {
    let mut admin = Client::connect(url, NoTls).unwrap();
    let database = admin
        .query_one("SELECT current_database()", &[])
        .unwrap()
        .get::<_, String>(0);
    let role = format!("{database}_tenant_role");
    admin
        .batch_execute(&format!(
            "DO $$ BEGIN \
               IF NOT EXISTS (SELECT 1 FROM pg_roles WHERE rolname = '{role}') THEN \
                 CREATE ROLE {role} LOGIN PASSWORD '{role}' NOSUPERUSER NOBYPASSRLS; \
               END IF; \
             END $$; \
             GRANT CREATE ON DATABASE {database} TO {role};"
        ))
        .unwrap();
    let config = url.parse::<postgres::Config>().unwrap();
    let host = match &config.get_hosts()[0] {
        postgres::config::Host::Tcp(host) => host.clone(),
        postgres::config::Host::Unix(path) => path.display().to_string(),
    };
    format!(
        "host={host} port={} dbname={database} user={role} password={role}",
        config.get_ports().first().copied().unwrap_or(5432)
    )
}

fn tenant_scope(tenant: &str) -> MemoryScope {
    let mut scope = MemoryScope::new("s");
    scope.tenant_id = Some(tenant.to_string());
    scope
}

fn space_scan() -> VectorQuery {
    VectorQuery::new("", Vec::new(), 100).with_filter("space_id = 's'")
}

#[test]
fn tenant_isolation_shows_each_operation_only_its_tenants_rows() {
    let url = crate::test_postgres_url();
    let _guard = crate::TEST_STORE_MUTEX.exclusive().unwrap();
    drop_store(&PostgresStore::new(&url, "t_tenants")).unwrap();
    let mut location = PostgresStore::new(tenant_role_url(&url), "t_tenants");
    location.tenant_isolation = true;
    let store = MemoryStore::create(&location, 3, false).unwrap();
    let (a, b) = (tenant_scope("a"), tenant_scope("b"));
    store
        .ingest_episode(episode(&a, "ep_a", "alpha beta"), 11, &chunks())
        .unwrap();
    let b_spans = store
        .ingest_episode(episode(&b, "ep_b", "alpha beta"), 11, &chunks())
        .unwrap()
        .spans
        .into_iter()
        .map(|span| span.id)
        .collect::<Vec<_>>();

    let reopened = MemoryStore::open(&location).unwrap();
    for store in [&store, &reopened] {
        let guard = store.lock_state_read(&a).unwrap();
        let rows = store.spans.scan_filter_only(space_scan()).unwrap();
        assert!(!rows.is_empty());
        assert!(rows
            .iter()
            .all(|doc| doc.fields.get("tenant_id").and_then(|v| v.as_str()) == Some("a")));
        assert!(store.spans.fetch(b_spans.clone(), true).unwrap().is_empty());
        drop(guard);
        assert!(store
            .fetch_spans_by_ids(&a, &b_spans, None)
            .unwrap()
            .is_empty());
        assert_eq!(
            store.fetch_spans_by_ids(&b, &b_spans, None).unwrap().len(),
            b_spans.len()
        );
    }

    let no_tenant = MemoryScope::new("s");
    let write = store.ingest_episode(episode(&no_tenant, "ep_none", "gamma"), 11, &chunks());
    assert!(write.is_err_and(|status| status.message().contains("tenant_id")));
    assert!(store.scan_spans(&no_tenant, 10, None).is_err());
    assert!(store.spans.fetch(b_spans, true).is_err());
}

#[test]
fn tenant_isolation_gives_a_queue_call_the_jobs_of_its_tenant() {
    let url = crate::test_postgres_url();
    let _guard = crate::TEST_STORE_MUTEX.exclusive().unwrap();
    drop_store(&PostgresStore::new(&url, "t_tenant_jobs")).unwrap();
    let mut location = PostgresStore::new(tenant_role_url(&url), "t_tenant_jobs");
    location.tenant_isolation = true;
    let store = MemoryStore::create(&location, 3, false).unwrap();
    let (a, b) = (tenant_scope("a"), tenant_scope("b"));
    for (scope, id) in [(&a, "ep_a"), (&b, "ep_b")] {
        store
            .ingest_episode(episode(scope, id, "alpha beta"), 11, &chunks())
            .unwrap();
    }
    let mut request = crate::ExtractionLeaseRequest {
        worker_id: "worker".to_string(),
        limit: 10,
        lease_ms: 100,
        now_ms: Some(20),
        max_attempts: 3,
        tenant_id: None,
        episode_id: None,
    };
    let without_tenant = store.lease_extraction_jobs(&request);
    request.tenant_id = Some("a".to_string());
    let leased = store.lease_extraction_jobs(&request).unwrap();
    let failed = store.fail_extraction_job(&crate::ExtractionFailure {
        job_id: leased[0].id.clone(),
        worker_id: "worker".to_string(),
        error: "extractor timed out".to_string(),
        max_attempts: 1,
        tenant_id: Some("a".to_string()),
    });
    let job_id = leased[0].id.as_str();
    let no_tenant = store.retry_extraction_job(job_id, None);
    let other_tenant = store.retry_extraction_job(job_id, Some("b"));
    let failed_backlog = store.extraction_backlog(&a).unwrap();
    let retried = store.retry_extraction_job(job_id, Some("a"));
    request.now_ms = Some(30);
    let leased_again = store.lease_extraction_jobs(&request).unwrap();
    let completed = store.complete_extraction_job(job_id, "worker", Some("a"));

    assert!(without_tenant.is_err_and(|status| status.message().contains("tenant_id")));
    let episodes = leased
        .iter()
        .map(|job| job.episode_id.as_str())
        .collect::<Vec<_>>();
    assert_eq!(episodes, ["ep_a"]);
    assert_eq!(failed.unwrap().status, crate::ExtractionJobStatus::Failed);
    assert!(no_tenant.is_err_and(|status| status.message().contains("tenant_id")));
    assert_eq!(
        other_tenant.unwrap_err().code(),
        finch_types::StatusCode::NotFound
    );
    assert_eq!((failed_backlog.jobs, failed_backlog.failed_jobs), (1, 1));
    assert_eq!(retried.unwrap().status, crate::ExtractionJobStatus::Pending);
    assert_eq!(leased_again.len(), 1);
    assert_eq!(completed.unwrap().status, crate::ExtractionJobStatus::Done);
    assert_eq!(store.extraction_backlog(&a).unwrap().jobs, 0);
    assert_eq!(store.extraction_backlog(&b).unwrap().jobs, 1);
}

#[test]
fn tenant_isolation_lets_a_tenant_skip_its_failed_job() {
    let url = crate::test_postgres_url();
    let _guard = crate::TEST_STORE_MUTEX.exclusive().unwrap();
    drop_store(&PostgresStore::new(&url, "t_tenant_skip")).unwrap();
    let mut location = PostgresStore::new(tenant_role_url(&url), "t_tenant_skip");
    location.tenant_isolation = true;
    let store = MemoryStore::create(&location, 3, false).unwrap();
    let a = tenant_scope("a");
    for (id, sequence_no) in [("ep_first", 11), ("ep_second", 12)] {
        let mut input = episode(&a, id, "alpha beta");
        input.sequence_no = sequence_no;
        store.ingest_episode(input, sequence_no, &chunks()).unwrap();
    }
    let mut request = crate::ExtractionLeaseRequest {
        worker_id: "worker".to_string(),
        limit: 10,
        lease_ms: 100,
        now_ms: Some(20),
        max_attempts: 3,
        tenant_id: Some("a".to_string()),
        episode_id: None,
    };
    let first = store.lease_extraction_jobs(&request).unwrap().remove(0);
    store
        .fail_extraction_job(&crate::ExtractionFailure {
            job_id: first.id.clone(),
            worker_id: "worker".to_string(),
            error: "extractor timed out".to_string(),
            max_attempts: 1,
            tenant_id: Some("a".to_string()),
        })
        .unwrap();
    request.now_ms = Some(30);
    let blocked = store.lease_extraction_jobs(&request).unwrap();
    let skipped = store.skip_extraction_job(&first.id, Some("a")).unwrap();
    let next = store.lease_extraction_jobs(&request).unwrap();

    assert_eq!(first.episode_id, "ep_first");
    assert!(blocked.is_empty(), "the failed job blocks its scope");
    assert_eq!(skipped.status, crate::ExtractionJobStatus::Skipped);
    let episodes = next
        .iter()
        .map(|job| job.episode_id.as_str())
        .collect::<Vec<_>>();
    assert_eq!(episodes, ["ep_second"]);
}

#[test]
fn a_transaction_that_fails_to_start_leaves_its_connection_usable() {
    let _guard = crate::TEST_STORE_MUTEX.lock().unwrap();
    let url = crate::test_postgres_url();
    let location = PostgresStore {
        max_connections: 1,
        ..PostgresStore::new(&url, "t_failed_begin")
    };
    let session = PgSession::connect(&location).unwrap();
    let started = session.begin("BEGIN; SELECT 1/0", &[], None, false);
    let after = session.with_client(|client| client.query_one("SELECT 1", &[]));

    assert!(started.is_err());
    assert_eq!(after.unwrap().get::<_, i32>(0), 1);
}

#[test]
fn a_closed_connection_that_cannot_open_again_frees_its_pool_slot() {
    let _guard = crate::TEST_STORE_MUTEX.lock().unwrap();
    let url = crate::test_postgres_url();
    let location = PostgresStore {
        max_connections: 1,
        ..PostgresStore::new(&url, "t_pool_slot")
    };
    let mut session = PgSession::connect(&location).unwrap();
    let mut pooled = session.pool.lock().idle.pop().unwrap();
    let pid = pooled
        .query_one("SELECT pg_backend_pid()", &[])
        .unwrap()
        .get::<_, i32>(0);
    Client::connect(&url, NoTls)
        .unwrap()
        .execute("SELECT pg_terminate_backend($1)", &[&pid])
        .unwrap();
    assert!(pooled.query_one("SELECT 1", &[]).is_err());
    assert!(pooled.is_closed());
    session.pool.lock().idle.push(pooled);
    session.url = "postgres://finch@127.0.0.1:1/finch".to_string();
    let lost = session.with_client(|client| client.query_one("SELECT 1", &[]));

    assert!(lost.is_err());
    assert_eq!(session.open_connections(), 0);
}

#[test]
fn a_connection_that_fails_to_open_wakes_the_next_waiting_thread() {
    let _guard = crate::TEST_STORE_MUTEX.lock().unwrap();
    let url = crate::test_postgres_url();
    let location = PostgresStore {
        max_connections: 1,
        ..PostgresStore::new(&url, "t_pool_wake")
    };
    let mut session = PgSession::connect(&location).unwrap();
    let held = session.pool.lock().idle.pop().unwrap();
    session.url = "postgres://finch@127.0.0.1:1/finch".to_string();
    let session = Arc::new(session);
    let (sent, done) = std::sync::mpsc::channel();
    for _ in 0..2 {
        let (session, sent) = (session.clone(), sent.clone());
        thread::spawn(move || sent.send(session.checkout().is_err()).unwrap());
    }
    thread::sleep(std::time::Duration::from_millis(300));
    session.discard(held);

    for _ in 0..2 {
        let failed = done.recv_timeout(std::time::Duration::from_secs(5));
        assert_eq!(failed, Ok(true), "a waiting thread never woke");
    }
}

#[test]
fn tenant_isolation_refuses_a_role_that_bypasses_row_level_security() {
    let url = crate::test_postgres_url();
    let _guard = crate::TEST_STORE_MUTEX.exclusive().unwrap();
    let mut location = PostgresStore::new(&url, "t_tenants_superuser");
    drop_store(&location).unwrap();
    let bypasses = Client::connect(&url, NoTls)
        .unwrap()
        .query_one(
            "SELECT rolsuper OR rolbypassrls FROM pg_roles WHERE rolname = current_user",
            &[],
        )
        .unwrap()
        .get::<_, bool>(0);
    location.tenant_isolation = true;
    assert_eq!(MemoryStore::create(&location, 3, false).is_err(), bypasses);
}

#[test]
fn without_tenant_isolation_a_store_holds_rows_without_a_tenant() {
    let url = crate::test_postgres_url();
    let _guard = crate::TEST_STORE_MUTEX.exclusive().unwrap();
    drop_store(&PostgresStore::new(&url, "t_tenants_off")).unwrap();
    let location = PostgresStore::new(tenant_role_url(&url), "t_tenants_off");
    let store = MemoryStore::create(&location, 3, false).unwrap();
    for (id, scope) in [
        ("ep_none", MemoryScope::new("s")),
        ("ep_a", tenant_scope("a")),
        ("ep_b", tenant_scope("b")),
    ] {
        store
            .ingest_episode(episode(&scope, id, "alpha"), 11, &chunks())
            .unwrap();
    }
    let tenants = store
        .spans
        .scan_filter_only(space_scan())
        .unwrap()
        .iter()
        .map(|doc| {
            doc.fields
                .get("tenant_id")
                .and_then(|v| v.as_str())
                .map(str::to_string)
        })
        .collect::<BTreeSet<_>>();
    assert_eq!(tenants.len(), 3);
}

#[test]
fn create_enables_pgvector_in_a_fresh_database() {
    let url = crate::test_postgres_url();
    let _guard = crate::TEST_STORE_MUTEX.exclusive().unwrap();
    let mut admin = Client::connect(&url, NoTls).unwrap();
    let drop_database = "DROP DATABASE IF EXISTS finch_fresh WITH (FORCE)";
    admin.batch_execute(drop_database).unwrap();
    admin.batch_execute("CREATE DATABASE finch_fresh").unwrap();
    let (base, query) = url.split_at(url.find('?').unwrap_or(url.len()));
    let fresh_url = format!("{}/finch_fresh{query}", base.rsplit_once('/').unwrap().0);
    let created = MemoryStore::create(&PostgresStore::new(fresh_url, "t_fresh"), 3, true).map(drop);
    admin.batch_execute(drop_database).unwrap();
    created.unwrap();
}

#[test]
fn create_refuses_an_existing_store_and_keeps_its_rows() {
    let url = crate::test_postgres_url();
    let _guard = crate::TEST_STORE_MUTEX.exclusive().unwrap();
    let location = PostgresStore::new(&url, "t_existing");
    drop_store(&location).unwrap();
    let store = MemoryStore::create(&location, 3, false).unwrap();
    store.claims.insert(vec![Doc::new("kept")]).unwrap();
    drop(store);
    let again = MemoryStore::create(&location, 3, false);
    assert!(again.is_err_and(|status| status.is_already_exists()));
    let reopened = MemoryStore::open(&location).unwrap();
    assert!(reopened
        .claims
        .fetch(vec!["kept".to_string()], true)
        .unwrap()
        .contains_key("kept"));
}

#[test]
fn an_indexed_search_with_a_narrow_filter_returns_every_match() {
    let url = crate::test_postgres_url();
    let _guard = crate::TEST_STORE_MUTEX.exclusive().unwrap();
    let location = PostgresStore::new(&url, "t_narrow_hnsw");
    drop_store(&location).unwrap();
    let store = MemoryStore::create(&location, 3, true).unwrap();
    let span = |pk: String, status: &str, embedding: Vec<f32>| {
        Doc::new(pk)
            .set("space_id", "s")
            .set("status", status)
            .set("embedding", embedding)
    };
    let mut docs: Vec<Doc> = (0..300)
        .map(|i| {
            span(
                format!("near{i}"),
                "common",
                vec![1.0, i as f32 / 1000.0, 0.0],
            )
        })
        .collect();
    docs.extend((0..3).map(|i| span(format!("far{i}"), "rare", vec![-1.0, 0.0, i as f32])));
    store.spans.insert(docs).unwrap();
    store
        .session
        .with_client(|client| {
            client.batch_execute("SET enable_seqscan = off; SET hnsw.max_scan_tuples = 1")
        })
        .unwrap();
    let hits = store
        .spans
        .query(VectorQuery::new("embedding", vec![1.0, 0.0, 0.0], 3).with_filter("status = 'rare'"))
        .unwrap();
    assert_eq!(hits.len(), 3);
}

#[test]
fn reads_reconnect_after_the_server_drops_every_pooled_connection() {
    let url = crate::test_postgres_url();
    let _guard = crate::TEST_STORE_MUTEX.exclusive().unwrap();
    let location = PostgresStore::new(&url, "t_reconnect");
    drop_store(&location).unwrap();
    let store = MemoryStore::create(&location, 3, false).unwrap();
    let mut admin = Client::connect(&url, NoTls).unwrap();
    admin
        .execute(
            "SELECT pg_terminate_backend(pid) FROM pg_stat_activity \
             WHERE datname = current_database() AND pid <> pg_backend_pid()",
            &[],
        )
        .unwrap();
    for _ in 0..location.max_connections + 1 {
        assert!(store
            .scan_claims(&MemoryScope::new("s"), 10, None)
            .unwrap()
            .is_empty());
    }
}

#[test]
fn ensure_span_hnsw_index_also_indexes_claims() {
    let url = crate::test_postgres_url();
    let _guard = crate::TEST_STORE_MUTEX.exclusive().unwrap();
    let location = PostgresStore::new(&url, "t_claim_hnsw");
    drop_store(&location).unwrap();
    let store = MemoryStore::create(&location, 3, false).unwrap();
    store
        .ensure_span_hnsw_index(
            HnswIndexParams::new(finch_types::MetricType::Cosine),
            Some(2),
        )
        .unwrap();
    let mut client = Client::connect(&url, NoTls).unwrap();
    let indexes: BTreeSet<String> = client
        .query(
            "SELECT indexname FROM pg_indexes WHERE schemaname = 't_claim_hnsw'",
            &[],
        )
        .unwrap()
        .into_iter()
        .map(|row| row.get::<_, String>(0))
        .collect();
    assert!(indexes.contains("memory_spans_embedding_hnsw"));
    assert!(indexes.contains("memory_claims_embedding_hnsw"));
}

#[test]
fn open_adds_claim_hnsw_index_to_a_version_3_store_with_span_hnsw() {
    let url = crate::test_postgres_url();
    let _guard = crate::TEST_STORE_MUTEX.exclusive().unwrap();
    let location = PostgresStore::new(&url, "t_migrate_v3_claim_hnsw");
    drop_store(&location).unwrap();
    let _store = MemoryStore::create(&location, 3, true).unwrap();
    let mut client = Client::connect(&url, NoTls).unwrap();
    client
        .batch_execute(
            "DROP INDEX t_migrate_v3_claim_hnsw.memory_claims_embedding_hnsw; \
             UPDATE t_migrate_v3_claim_hnsw.finch_meta SET schema_version = 3;",
        )
        .unwrap();
    let _reopened = MemoryStore::open(&location).unwrap();
    let has_claims_hnsw = client
        .query_opt(
            "SELECT 1 FROM pg_indexes \
             WHERE schemaname = 't_migrate_v3_claim_hnsw' \
               AND indexname = 'memory_claims_embedding_hnsw'",
            &[],
        )
        .unwrap()
        .is_some();
    assert!(has_claims_hnsw);
    let version: i32 = client
        .query_one(
            "SELECT schema_version FROM t_migrate_v3_claim_hnsw.finch_meta",
            &[],
        )
        .unwrap()
        .get(0);
    assert_eq!(version as usize, SCHEMA_VERSION);
}

#[test]
fn open_raises_lexical_terms_statistics_target_on_version_4_store() {
    let url = crate::test_postgres_url();
    let _guard = crate::TEST_STORE_MUTEX.exclusive().unwrap();
    let location = PostgresStore::new(&url, "t_migrate_v4_stats");
    drop_store(&location).unwrap();
    let _store = MemoryStore::create(&location, 3, false).unwrap();
    let mut client = Client::connect(&url, NoTls).unwrap();
    client
        .batch_execute(
            "ALTER TABLE t_migrate_v4_stats.memory_spans ALTER COLUMN lexical_terms SET STATISTICS -1; \
             UPDATE t_migrate_v4_stats.finch_meta SET schema_version = 4;",
        )
        .unwrap();
    let _reopened = MemoryStore::open(&location).unwrap();
    let target: i16 = client
        .query_one(
            "SELECT a.attstattarget \
             FROM pg_attribute a \
             JOIN pg_class c ON c.oid = a.attrelid \
             JOIN pg_namespace n ON n.oid = c.relnamespace \
             WHERE n.nspname = 't_migrate_v4_stats' \
               AND c.relname = 'memory_spans' \
               AND a.attname = 'lexical_terms'",
            &[],
        )
        .unwrap()
        .get(0);
    assert_eq!(target, 2000);
}

#[test]
fn parallel_read_pair_shares_one_snapshot_and_handles_single_connection_pool() {
    let url = crate::test_postgres_url();
    let _guard = crate::TEST_STORE_MUTEX.exclusive().unwrap();
    let location = PostgresStore::new(&url, "t_parallel_snapshot");
    drop_store(&location).unwrap();
    let store = MemoryStore::create(&location, 3, false).unwrap();

    let span_a = Doc::new("sp_a")
        .set("space_id", "s")
        .set("status", "active");
    store.spans.insert(vec![span_a]).unwrap();

    store.session.begin_snapshot(None).unwrap();
    let count_rows = || -> ZResult<i64> {
        store.session.with_client(|client| {
            client
                .query_one("SELECT count(*) FROM memory_spans", &[])
                .map(|row| row.get(0))
        })
    };
    assert_eq!(count_rows().unwrap(), 1);
    let mut writer = Client::connect(&url, NoTls).unwrap();
    writer
        .execute(
            "INSERT INTO t_parallel_snapshot.memory_spans (pk, seq, space_id, status) \
             VALUES ('sp_b', nextval('t_parallel_snapshot.write_seq'), 's', 'active')",
            &[],
        )
        .unwrap();
    let (left, right) = store
        .session
        .parallel_read_pair(count_rows, count_rows)
        .unwrap();
    store.session.rollback().unwrap();
    assert_eq!((left, right), (1, 1));

    let mut single = PostgresStore::new(&url, "t_parallel_snapshot");
    single.max_connections = 1;
    let single_store = MemoryStore::open(&single).unwrap();
    single_store.session.begin_snapshot(None).unwrap();
    let count_single = || -> ZResult<i64> {
        single_store.session.with_client(|client| {
            client
                .query_one("SELECT count(*) FROM memory_spans", &[])
                .map(|row| row.get(0))
        })
    };
    let (left2, right2) = single_store
        .session
        .parallel_read_pair(count_single, count_single)
        .unwrap();
    single_store.session.rollback().unwrap();
    assert_eq!((left2, right2), (2, 2));
}

#[test]
fn open_indexes_entity_aliases_and_slots_on_version_5_store() {
    let url = crate::test_postgres_url();
    let _guard = crate::TEST_STORE_MUTEX.exclusive().unwrap();
    let location = PostgresStore::new(&url, "t_migrate_v5_slot_indexes");
    drop_store(&location).unwrap();
    let _store = MemoryStore::create(&location, 3, false).unwrap();
    let mut client = Client::connect(&url, NoTls).unwrap();
    client
        .batch_execute(
            "DROP INDEX t_migrate_v5_slot_indexes.memory_entity_aliases_alias_key_idx; \
             DROP INDEX t_migrate_v5_slot_indexes.memory_slots_slot_key_idx; \
             DROP INDEX t_migrate_v5_slot_indexes.memory_slots_predicate_key_idx; \
             UPDATE t_migrate_v5_slot_indexes.finch_meta SET schema_version = 5;",
        )
        .unwrap();
    let _reopened = MemoryStore::open(&location).unwrap();
    let indexes: BTreeSet<String> = client
        .query(
            "SELECT indexname FROM pg_indexes \
             WHERE schemaname = 't_migrate_v5_slot_indexes' \
               AND indexname IN (\
                 'memory_entity_aliases_alias_key_idx', \
                 'memory_slots_slot_key_idx', \
                 'memory_slots_predicate_key_idx'\
               )",
            &[],
        )
        .unwrap()
        .into_iter()
        .map(|row| row.get::<_, String>(0))
        .collect();
    assert_eq!(indexes.len(), 3);
    let version: i32 = client
        .query_one(
            "SELECT schema_version FROM t_migrate_v5_slot_indexes.finch_meta",
            &[],
        )
        .unwrap()
        .get(0);
    assert_eq!(version as usize, SCHEMA_VERSION);
}

#[test]
fn open_adds_cardinality_columns_to_a_version_6_store() {
    let url = crate::test_postgres_url();
    let _guard = crate::TEST_STORE_MUTEX.exclusive().unwrap();
    let location = PostgresStore::new(&url, "t_migrate_v6_cardinality");
    drop_store(&location).unwrap();
    let _store = MemoryStore::create(&location, 3, false).unwrap();
    let mut client = Client::connect(&url, NoTls).unwrap();
    client
        .batch_execute(
            "ALTER TABLE t_migrate_v6_cardinality.memory_claims DROP COLUMN cardinality; \
             ALTER TABLE t_migrate_v6_cardinality.memory_state_records DROP COLUMN cardinality; \
             ALTER TABLE t_migrate_v6_cardinality.memory_slots DROP COLUMN cardinality; \
             UPDATE t_migrate_v6_cardinality.finch_meta SET schema_version = 6;",
        )
        .unwrap();
    let reopened = MemoryStore::open(&location).unwrap();
    let scope = MemoryScope::new("s");
    assert!(reopened.scan_claims(&scope, 10, None).unwrap().is_empty());
    assert!(reopened.scan_slots(&scope, 10, None).unwrap().is_empty());
    let tables: BTreeSet<String> = client
        .query(
            "SELECT table_name FROM information_schema.columns \
             WHERE table_schema = 't_migrate_v6_cardinality' \
               AND column_name = 'cardinality'",
            &[],
        )
        .unwrap()
        .into_iter()
        .map(|row| row.get::<_, String>(0))
        .collect();
    assert_eq!(
        tables,
        BTreeSet::from([
            "memory_claims".to_string(),
            "memory_slots".to_string(),
            "memory_state_records".to_string(),
        ])
    );
    let version: i32 = client
        .query_one(
            "SELECT schema_version FROM t_migrate_v6_cardinality.finch_meta",
            &[],
        )
        .unwrap()
        .get(0);
    assert_eq!(version as usize, SCHEMA_VERSION);
}

#[test]
fn concurrent_create_on_fresh_database_serializes_vector_extension() {
    let url = crate::test_postgres_url();
    let _guard = crate::TEST_STORE_MUTEX.exclusive().unwrap();
    let mut admin = Client::connect(&url, NoTls).unwrap();
    let db = "finch_vector_ext_race_test";
    admin
        .batch_execute(&format!(
            "SELECT pg_terminate_backend(pid) FROM pg_stat_activity \
             WHERE datname = '{db}' AND pid <> pg_backend_pid();"
        ))
        .unwrap();
    admin
        .batch_execute(&format!("DROP DATABASE IF EXISTS {db};"))
        .unwrap();
    admin
        .batch_execute(&format!("CREATE DATABASE {db};"))
        .unwrap();
    let config = url.parse::<postgres::Config>().unwrap();
    let host = match &config.get_hosts()[0] {
        postgres::config::Host::Tcp(host) => host.clone(),
        postgres::config::Host::Unix(path) => path.display().to_string(),
    };
    let port = config.get_ports().first().copied().unwrap_or(5432);
    let user = config.get_user().unwrap_or("postgres");
    let pass = config
        .get_password()
        .and_then(|bytes| std::str::from_utf8(bytes).ok())
        .unwrap_or("postgres");
    let fresh_url = format!("host={host} port={port} dbname={db} user={user} password={pass}");
    let barrier = Arc::new(std::sync::Barrier::new(6));
    let results: Vec<ZResult<()>> = std::thread::scope(|scope| {
        let handles: Vec<_> = (0..6)
            .map(|index| {
                let barrier = barrier.clone();
                let fresh_url = fresh_url.clone();
                scope.spawn(move || {
                    let location = PostgresStore::new(&fresh_url, format!("t_ext_race_{index}"));
                    barrier.wait();
                    MemoryStore::create(&location, 3, false).map(drop)
                })
            })
            .collect();
        handles.into_iter().map(|h| h.join().unwrap()).collect()
    });
    let _ = admin.batch_execute(&format!(
        "SELECT pg_terminate_backend(pid) FROM pg_stat_activity \
         WHERE datname = '{db}' AND pid <> pg_backend_pid();"
    ));
    let _ = admin.batch_execute(&format!("DROP DATABASE IF EXISTS {db};"));
    let failures: Vec<_> = results.into_iter().filter_map(Result::err).collect();
    assert!(
        failures.is_empty(),
        "concurrent create failed: {failures:?}"
    );
}

#[test]
fn failed_create_rolls_back_schema_atomically() {
    let url = crate::test_postgres_url();
    let _guard = crate::TEST_STORE_MUTEX.exclusive().unwrap();
    let mut location = PostgresStore::new(&url, "t_atomic_create_rollback");
    location.tenant_isolation = true;
    drop_store(&location).unwrap();
    let err = MemoryStore::create(&location, 3, false).err().unwrap();
    assert_eq!(err.code(), finch_types::StatusCode::PermissionDenied);
    let open_err = MemoryStore::open(&location).err().unwrap();
    assert_eq!(
        open_err.code(),
        finch_types::StatusCode::NotFound,
        "expected NotFound after rolled-back create, got: {open_err}"
    );
}

#[test]
fn concurrent_create_and_open_never_observe_half_built_schema() {
    let url = crate::test_postgres_url();
    let _guard = crate::TEST_STORE_MUTEX.exclusive().unwrap();
    for run in 0..4 {
        let name = format!("t_create_open_race_{run}");
        let location = PostgresStore::new(&url, &name);
        drop_store(&location).unwrap();
        let done = std::sync::atomic::AtomicBool::new(false);
        let barrier = std::sync::Barrier::new(2);
        let open_errors = std::thread::scope(|scope| {
            let creator = scope.spawn(|| {
                barrier.wait();
                let created = MemoryStore::create(&location, 3, false);
                done.store(true, std::sync::atomic::Ordering::Release);
                created.map(drop)
            });
            let opener = scope.spawn(|| {
                barrier.wait();
                let mut unexpected = Vec::new();
                while !done.load(std::sync::atomic::Ordering::Acquire) {
                    if let Err(err) = MemoryStore::open(&location) {
                        if err.code() != finch_types::StatusCode::NotFound {
                            unexpected.push(err);
                        }
                    }
                }
                unexpected
            });
            creator.join().unwrap().unwrap();
            opener.join().unwrap()
        });
        drop_store(&location).unwrap();
        assert!(
            open_errors.is_empty(),
            "run {run} saw half-built schema: {open_errors:?}"
        );
    }
}

#[test]
fn concurrent_ensure_span_hnsw_index_serializes_cleanly() {
    let url = crate::test_postgres_url();
    let _guard = crate::TEST_STORE_MUTEX.exclusive().unwrap();
    let location = PostgresStore::new(&url, "t_concurrent_hnsw_idx");
    drop_store(&location).unwrap();
    let _store = MemoryStore::create(&location, 3, false).unwrap();
    let barrier = Arc::new(std::sync::Barrier::new(6));
    let results: Vec<ZResult<()>> = std::thread::scope(|scope| {
        let handles: Vec<_> = (0..6)
            .map(|_| {
                let barrier = barrier.clone();
                let location = location.clone();
                scope.spawn(move || {
                    let handle = MemoryStore::open(&location)?;
                    barrier.wait();
                    handle.ensure_span_hnsw_index(
                        HnswIndexParams::new(finch_types::MetricType::Cosine),
                        None,
                    )
                })
            })
            .collect();
        handles.into_iter().map(|h| h.join().unwrap()).collect()
    });
    drop_store(&location).unwrap();
    let failures: Vec<_> = results.into_iter().filter_map(Result::err).collect();
    assert!(
        failures.is_empty(),
        "concurrent ensure_span_hnsw_index failed: {failures:?}"
    );
}

#[test]
fn append_vector_spans_stores_none_embedding_when_vector_is_empty() {
    let url = crate::test_postgres_url();
    let _guard = crate::TEST_STORE_MUTEX.exclusive().unwrap();
    let location = PostgresStore::new(&url, "t_append_empty_vec_span");
    drop_store(&location).unwrap();
    let store = MemoryStore::create(&location, 1, false).unwrap();
    let scope = MemoryScope::new("s");
    let ingested = crate::ingest_episode(
        episode(&scope, "ep_local", "Local lexical span without embeddings."),
        10,
        &chunks(),
    );
    let span = ingested.spans[0].clone();
    store
        .append_vector_spans(&[(span.clone(), Vec::new())])
        .unwrap();
    assert_eq!(store.span_embedding(&scope, &span.id, None).unwrap(), None);
    let fetched = store
        .fetch_spans_by_ids(&scope, std::slice::from_ref(&span.id), None)
        .unwrap();
    assert_eq!(fetched.len(), 1);
    assert_eq!(fetched[0].text, span.text);
    drop_store(&location).unwrap();
}

#[test]
fn open_on_current_schema_does_not_block_on_ddl_lock() {
    let url = crate::test_postgres_url();
    let _guard = crate::TEST_STORE_MUTEX.exclusive().unwrap();
    let location = PostgresStore::new(&url, "t_open_lock_free");
    drop_store(&location).unwrap();
    let store = MemoryStore::create(&location, 3, false).unwrap();
    store
        .ensure_span_hnsw_index(HnswIndexParams::new(finch_types::MetricType::Cosine), None)
        .unwrap();
    drop(store);

    let session = PgSession::connect(&location).unwrap();
    let lock_key = session.advisory_key(schema_ddl_lock_key(&location.name));
    let mut holder = Client::connect(&url, NoTls).unwrap();
    holder
        .execute("SELECT pg_advisory_lock($1)", &[&lock_key])
        .unwrap();

    let reopened = MemoryStore::open(&location).unwrap();
    assert_eq!(reopened.embedding_dim().unwrap(), 3);
    drop(reopened);

    holder
        .execute("SELECT pg_advisory_unlock($1)", &[&lock_key])
        .unwrap();
    drop(holder);
    drop_store(&location).unwrap();
}
