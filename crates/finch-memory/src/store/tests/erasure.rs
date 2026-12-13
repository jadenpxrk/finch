use super::*;
use crate::ingest::EpisodeInput;
use std::collections::BTreeMap;
use std::sync::mpsc;
use std::thread;
use std::time::{Duration, Instant};

fn wait_for_advisory_waiter(transaction: &mut postgres::Transaction<'_>, key: i64) {
    let deadline = Instant::now() + Duration::from_secs(10);
    loop {
        let waiting: bool = transaction
            .query_one(
                "SELECT EXISTS (SELECT 1 FROM pg_locks \
                 WHERE locktype = 'advisory' AND NOT granted \
                 AND classid::bigint = $1 AND objid::bigint = $2 AND objsubid = 1 \
                 AND pg_backend_pid() = ANY(pg_blocking_pids(pid)))",
                &[
                    &((key as u64 >> 32) as i64),
                    &((key as u64 & 0xffff_ffff) as i64),
                ],
            )
            .unwrap()
            .get(0);
        if waiting {
            return;
        }
        assert!(
            Instant::now() < deadline,
            "write did not wait for the advisory lock"
        );
        thread::sleep(Duration::from_millis(10));
    }
}

fn user_scope(user: &str) -> MemoryScope {
    let mut scope = scope();
    scope.user_id = Some(user.to_string());
    scope
}

fn ingest_input(scope: &MemoryScope, id: &str, text: &str, at_ms: i64) -> EpisodeInput {
    EpisodeInput {
        id: Some(id.to_string()),
        scope: scope.clone(),
        visibility: Visibility::Private,
        policy_tags: Vec::new(),
        source_kind: SourceKind::UserMessage,
        actor: ActorKind::User,
        sequence_no: at_ms,
        event_time_ms: Some(at_ms),
        valid_from_ms: None,
        valid_to_ms: None,
        raw_text: text.to_string(),
        blob_ref: None,
        mime_type: None,
        causal_parent_ids: Vec::new(),
        metadata_json: None,
    }
}

fn ingest(
    store: &MemoryStore,
    scope: &MemoryScope,
    id: &str,
    text: &str,
    at_ms: i64,
) -> IngestedEpisode {
    let input = ingest_input(scope, id, text, at_ms);
    store
        .ingest_episode(input, at_ms, &ChunkOptions::default())
        .unwrap()
}

fn cited_claim(
    scope: &MemoryScope,
    id: &str,
    (subject, predicate, value): (&str, &str, &str),
    at_ms: i64,
    evidence: &IngestedEpisode,
) -> ClaimRecord {
    let mut claim = make_claim(
        scope,
        id,
        subject,
        predicate,
        Some(value),
        at_ms,
        (ClaimKind::Fact, ClaimPolarity::Affirmative),
    );
    claim.source_span_ids = evidence.spans.iter().map(|span| span.id.clone()).collect();
    claim.source_episode_ids = vec![evidence.episode.id.clone()];
    claim
}

fn city_rule(scope: &MemoryScope, id: &str, evidence: &IngestedEpisode) -> RuleInput {
    RuleInput {
        id: Some(id.to_string()),
        scope: scope.clone(),
        trigger_subject_key: "user".to_string(),
        trigger_predicate_key: "city".to_string(),
        target_subject_key: "user".to_string(),
        target_predicate_key: "region".to_string(),
        trigger_subject: Some("user".to_string()),
        trigger_predicate: Some("city".to_string()),
        target_subject: Some("user".to_string()),
        target_predicate: Some("region".to_string()),
        value_template: Some("{value} region".to_string()),
        source_span_ids: evidence.spans.iter().map(|span| span.id.clone()).collect(),
        source_episode_ids: vec![evidence.episode.id.clone()],
        ..make_derived_rule_inputs()
    }
}

fn entity(scope: &MemoryScope, name: &str, claim_id: &str) -> EntityInput {
    EntityInput {
        id: None,
        scope: scope.clone(),
        visibility: Visibility::Private,
        policy_tags: Vec::new(),
        entity_type: "place".to_string(),
        canonical_name: name.to_string(),
        aliases: Vec::new(),
        source_claim_ids: vec![claim_id.to_string()],
        merge_parent_ids: Vec::new(),
        split_from_id: None,
        confidence: None,
    }
}

fn batch(scope: &MemoryScope, at_ms: i64) -> StateMutationBatch {
    StateMutationBatch {
        extraction_job: None,
        scope: scope.clone(),
        transaction_time_ms: at_ms,
        propagation_seed: format!("erase-{at_ms}"),
        max_rule_hops: 8,
        claims: Vec::new(),
        entities: Vec::new(),
        rules: Vec::new(),
        slot_aliases: Vec::new(),
        corrections: Vec::new(),
    }
}

fn forget(scope: &MemoryScope, id: &str, selector: &str, at_ms: i64) -> CorrectionRecord {
    crate::ingest::add_correction(
        CorrectionInput {
            id: Some(id.to_string()),
            scope: scope.clone(),
            visibility: Visibility::Private,
            policy_tags: Vec::new(),
            operation: CorrectionOperation::Forget,
            target_type: "claim".to_string(),
            target_ids: Vec::new(),
            target_selector: Some(selector.to_string()),
            new_value: None,
            reason: Some(format!("forget {selector}")),
            actor: ActorKind::User,
            authority: CorrectionAuthority::User,
            effective_at_ms: Some(at_ms),
            applies_valid_from_ms: None,
            applies_valid_to_ms: None,
            cascade_policy: None,
            metadata_json: None,
        },
        at_ms,
    )
}

/// A correction of `operation` that names the claim `target` by id.
fn by_id(
    scope: &MemoryScope,
    id: &str,
    operation: CorrectionOperation,
    target: &str,
    at_ms: i64,
) -> CorrectionRecord {
    crate::ingest::add_correction(
        CorrectionInput {
            id: Some(id.to_string()),
            scope: scope.clone(),
            visibility: Visibility::Private,
            policy_tags: Vec::new(),
            operation,
            target_type: "claim".to_string(),
            target_ids: vec![target.to_string()],
            target_selector: None,
            new_value: None,
            reason: None,
            actor: ActorKind::User,
            authority: CorrectionAuthority::User,
            effective_at_ms: Some(at_ms),
            applies_valid_from_ms: None,
            applies_valid_to_ms: None,
            cascade_policy: None,
            metadata_json: None,
        },
        at_ms,
    )
}

#[test]
fn a_forget_by_id_hides_and_ends_a_claim_that_starts_after_it() {
    let guard = crate::TEST_STORE_MUTEX.lock().unwrap();
    for in_batch in [false, true] {
        let path = temp_dir("forget_future_claim_by_id");
        let store = crate::test_store(&path, 3).unwrap();
        let scope = user_scope("user_future_claim");
        let said = ingest(
            &store,
            &scope,
            "ep_move",
            "Next year I move to Quixadaville.",
            10,
        );
        let mut moved = cited_claim(
            &scope,
            "c_move",
            ("user", "city", "Quixadaville"),
            10,
            &said,
        );
        moved.valid_from_ms = Some(1000);
        store.append_claim(&moved, None).unwrap();
        let mut forget = by_id(&scope, "f_move", CorrectionOperation::Forget, "c_move", 20);
        if in_batch {
            let asked = ingest(&store, &scope, "ep_forget", "Forget where I move.", 20);
            forget.source_span_ids = asked.spans.iter().map(|span| span.id.clone()).collect();
            forget.source_episode_ids = vec![asked.episode.id];
            let mut write = batch(&scope, 20);
            write.corrections = vec![forget];
            store.apply_state_mutation_batch(write).unwrap();
        } else {
            store.add_correction(&forget).unwrap();
        }
        let texts = store
            .keyword_search_spans(&scope, "Quixadaville", 10, 1000, None)
            .unwrap()
            .into_iter()
            .map(|hit| hit.span.text)
            .collect::<Vec<_>>();
        let states = store
            .scan_state_records(&scope, state_scan(usize::MAX, Some(2000)))
            .unwrap()
            .into_iter()
            .map(|state| (state.state_kind, state.object_value))
            .collect::<Vec<_>>();
        drop(store);
        std::fs::remove_dir_all(path).unwrap();

        assert!(
            texts.iter().all(|text| !text.contains("Quixadaville")),
            "in batch {in_batch}: {texts:?}"
        );
        assert!(
            states
                .iter()
                .all(|(_, value)| value.as_deref() != Some("Quixadaville")),
            "in batch {in_batch}: {states:?}"
        );
    }
    drop(guard);
}

/// Rows per table of the store's schema that `condition` matches, with `$1` bound to `value`.
fn raw_rows(path: &Path, condition: &str, value: &str) -> BTreeMap<String, i64> {
    let mut client =
        postgres::Client::connect(&crate::test_postgres_url(), postgres::NoTls).unwrap();
    let schema = crate::test_store_name(path);
    let tables = client
        .query(
            "SELECT table_name::text FROM information_schema.tables \
             WHERE table_schema = $1 AND table_name LIKE 'memory\\_%'",
            &[&schema],
        )
        .unwrap()
        .iter()
        .map(|row| row.get::<_, String>(0))
        .collect::<Vec<_>>();
    assert!(!tables.is_empty());
    tables
        .into_iter()
        .map(|table| {
            let sql = format!("SELECT count(*) FROM \"{schema}\".\"{table}\" t WHERE {condition}");
            let count = client.query_one(&sql, &[&value]).unwrap().get::<_, i64>(0);
            (table, count)
        })
        .filter(|(_, count)| *count > 0)
        .collect()
}

fn rows_with_text(path: &Path, text: &str) -> BTreeMap<String, i64> {
    raw_rows(path, "strpos(t::text, $1) > 0", text)
}

fn user_reads(store: &MemoryStore, scope: &MemoryScope) -> String {
    serde_json::to_string(&(
        store.scan_claims(scope, usize::MAX, None).unwrap(),
        store
            .scan_state_records(scope, state_scan(usize::MAX, None))
            .unwrap(),
        store.scan_entities(scope, usize::MAX).unwrap(),
        store.scan_rules(scope, usize::MAX, None).unwrap(),
        store.scan_spans(scope, usize::MAX, None).unwrap(),
    ))
    .unwrap()
}

/// Writes one user's episode, claim, rule, entity, and retraction.
fn write_user(store: &MemoryStore, scope: &MemoryScope, user: &str) {
    let evidence = ingest(
        store,
        scope,
        &format!("ep_{user}"),
        &format!("{user} lives in Porto"),
        10,
    );
    let claim = cited_claim(
        scope,
        &format!("city_{user}"),
        ("user", "city", "Porto"),
        10,
        &evidence,
    );
    let old = cited_claim(
        scope,
        &format!("pet_{user}"),
        ("user", "pet", "cat"),
        10,
        &evidence,
    );
    let mut write = batch(scope, 10);
    write.entities = vec![entity(scope, "Porto", &claim.id)];
    write.claims = vec![claim, old.clone()];
    write.rules = vec![city_rule(scope, &format!("rule_{user}"), &evidence)];
    store.apply_state_mutation_batch(write).unwrap();
    let mut retract = forget(scope, &format!("retract_{user}"), "cat", 20);
    retract.operation = CorrectionOperation::Retract;
    retract.target_selector = None;
    retract.target_ids = vec![old.id];
    store.add_correction(&retract).unwrap();
}

#[test]
fn ingestion_waits_for_an_erase_of_its_scope() {
    let _guard = crate::TEST_STORE_MUTEX.lock().unwrap();
    let path = temp_dir("ingestion_waits_for_erase");
    let store = crate::test_store(&path, 3).unwrap();
    let a = user_scope("user_a");
    let mut child = a.clone();
    child.thread_id = Some("thread_a".to_string());
    let key = store.session.advisory_key(scope_lock_keys(&a, true).1);

    let ingested = thread::scope(|threads| {
        let mut client =
            postgres::Client::connect(&crate::test_postgres_url(), postgres::NoTls).unwrap();
        let mut transaction = client.transaction().unwrap();
        transaction
            .execute("SELECT pg_advisory_xact_lock($1)", &[&key])
            .unwrap();
        let writer = threads.spawn(|| ingest(&store, &child, "ep_a", "A lives in Porto", 10));
        wait_for_advisory_waiter(&mut transaction, key);
        assert!(!writer.is_finished());
        assert!(raw_rows(&path, "user_id = $1", "user_a").is_empty());
        transaction.commit().unwrap();
        writer.join().unwrap()
    });

    assert_eq!(
        raw_rows(&path, "user_id = $1", "user_a"),
        BTreeMap::from([
            (EPISODES_COLLECTION.to_string(), 1),
            (SPANS_COLLECTION.to_string(), ingested.spans.len() as i64),
            (EXTRACTION_JOBS_COLLECTION.to_string(), 1),
        ])
    );
    drop(store);
    std::fs::remove_dir_all(path).unwrap();
}

#[test]
fn erase_waits_for_an_ingestion_in_flight() {
    let _guard = crate::TEST_STORE_MUTEX.lock().unwrap();
    let path = temp_dir("erase_waits_for_ingestion");
    let store = crate::test_store(&path, 3).unwrap();
    let a = user_scope("user_a");
    write_user(&store, &a, "user_a");
    let before = raw_rows(&path, "user_id = $1", "user_a");
    let key = store.session.advisory_key(scope_lock_keys(&a, true).1);

    thread::scope(|threads| {
        let mut client =
            postgres::Client::connect(&crate::test_postgres_url(), postgres::NoTls).unwrap();
        let mut transaction = client.transaction().unwrap();
        transaction
            .execute("SELECT pg_advisory_xact_lock_shared($1)", &[&key])
            .unwrap();
        let eraser = threads.spawn(|| store.erase_scope(&a));
        wait_for_advisory_waiter(&mut transaction, key);
        assert!(!eraser.is_finished());
        assert_eq!(raw_rows(&path, "user_id = $1", "user_a"), before);
        transaction.commit().unwrap();
        eraser.join().unwrap().unwrap();
    });

    assert!(raw_rows(&path, "user_id = $1", "user_a").is_empty());
    drop(store);
    std::fs::remove_dir_all(path).unwrap();
}

#[test]
fn bulk_write_locks_every_record_scope() {
    let _guard = crate::TEST_STORE_MUTEX.lock().unwrap();
    let path = temp_dir("bulk_erase_locks");
    let store = crate::test_store(&path, 3).unwrap();
    let (a, b) = (user_scope("user_a"), user_scope("user_b"));
    let mut span_a = span_record("span_a", MemoryStatus::Active, None);
    span_a.scope = a.clone();
    let mut span_b = span_record("span_b", MemoryStatus::Active, None);
    span_b.scope = b;
    let records = vec![(span_b, vec![0.0, 1.0, 0.0]), (span_a, vec![1.0, 0.0, 0.0])];
    let key = store.session.advisory_key(scope_lock_keys(&a, true).1);

    thread::scope(|threads| {
        let mut client =
            postgres::Client::connect(&crate::test_postgres_url(), postgres::NoTls).unwrap();
        let mut transaction = client.transaction().unwrap();
        transaction
            .execute("SELECT pg_advisory_xact_lock($1)", &[&key])
            .unwrap();
        let writer = threads.spawn(|| store.append_vector_spans(&records));
        wait_for_advisory_waiter(&mut transaction, key);
        assert!(!writer.is_finished());
        assert!(raw_rows(&path, "space_id = $1", "default").is_empty());
        transaction.commit().unwrap();
        writer.join().unwrap().unwrap();
    });

    assert_eq!(
        raw_rows(&path, "space_id = $1", "default"),
        BTreeMap::from([(SPANS_COLLECTION.to_string(), 2),])
    );
    drop(store);
    std::fs::remove_dir_all(path).unwrap();
}

#[test]
fn sibling_and_state_writes_do_not_wait_for_ingestion_locks() {
    let _guard = crate::TEST_STORE_MUTEX.lock().unwrap();
    let path = temp_dir("independent_ingestion_locks");
    let store = crate::test_store(&path, 3).unwrap();
    let (a, b) = (user_scope("user_a"), user_scope("user_b"));
    let mut claim = make_claim(
        &a,
        "claim_a",
        "user",
        "city",
        Some("Porto"),
        10,
        (ClaimKind::Fact, ClaimPolarity::Affirmative),
    );
    claim.source_span_ids.clear();
    claim.source_episode_ids.clear();
    let key = store.session.advisory_key(scope_lock_keys(&a, true).1);

    thread::scope(|threads| {
        let mut client =
            postgres::Client::connect(&crate::test_postgres_url(), postgres::NoTls).unwrap();
        let mut transaction = client.transaction().unwrap();
        transaction
            .execute("SELECT pg_advisory_xact_lock($1)", &[&key])
            .unwrap();
        let blocked = threads.spawn(|| ingest(&store, &a, "ep_a", "A lives in Porto", 10));
        wait_for_advisory_waiter(&mut transaction, key);
        let (sent, done) = mpsc::channel();
        let sibling_done = sent.clone();
        let store = &store;
        threads.spawn(move || {
            ingest(store, &b, "ep_b", "B lives in Lisbon", 10);
            sibling_done.send(()).unwrap();
        });
        threads.spawn(move || {
            store.append_claim(&claim, None).unwrap();
            sent.send(()).unwrap();
        });
        for _ in 0..2 {
            done.recv_timeout(Duration::from_secs(10))
                .expect("sibling and state writes must finish while the erase lock is held");
        }
        assert!(!blocked.is_finished());
        transaction.commit().unwrap();
        blocked.join().unwrap();
    });

    assert_eq!(
        store
            .claims_by_ids(&a, &["claim_a".to_string()])
            .unwrap()
            .len(),
        1
    );
    drop(store);
    std::fs::remove_dir_all(path).unwrap();
}

#[test]
fn batch_rejects_evidence_erased_before_it_takes_the_lock() {
    let _guard = crate::TEST_STORE_MUTEX.lock().unwrap();
    let path = temp_dir("batch_evidence_under_lock");
    let store = crate::test_store(&path, 3).unwrap();
    let a = user_scope("user_a");
    let evidence = ingest(&store, &a, "ep_a", "A lives in Porto", 10);
    let mut write = batch(&a, 20);
    write.claims = vec![cited_claim(
        &a,
        "claim_a",
        ("user", "city", "Porto"),
        10,
        &evidence,
    )];
    let key = store.session.advisory_key(scope_lock_keys(&a, false).1);
    let schema = crate::test_store_name(&path);

    let result = thread::scope(|threads| {
        let mut client =
            postgres::Client::connect(&crate::test_postgres_url(), postgres::NoTls).unwrap();
        let mut transaction = client.transaction().unwrap();
        transaction
            .execute("SELECT pg_advisory_xact_lock($1)", &[&key])
            .unwrap();
        let store = &store;
        let writer = threads.spawn(move || store.apply_state_mutation_batch(write));
        wait_for_advisory_waiter(&mut transaction, key);
        transaction
            .execute(
                &format!("DELETE FROM \"{schema}\".memory_spans WHERE source_id = $1"),
                &[&evidence.episode.id],
            )
            .unwrap();
        transaction
            .execute(
                &format!("DELETE FROM \"{schema}\".memory_episodes WHERE id = $1"),
                &[&evidence.episode.id],
            )
            .unwrap();
        transaction.commit().unwrap();
        writer.join().unwrap()
    });

    let error = result.expect_err("batch accepted evidence deleted before its write lock");
    assert_eq!(error.code, finch_types::StatusCode::InvalidArgument);
    assert_eq!(
        error.message,
        "evidence spans must exist in the requested scope"
    );
    assert_eq!(
        raw_rows(&path, "user_id = $1", "user_a"),
        BTreeMap::from([(EXTRACTION_JOBS_COLLECTION.to_string(), 1),])
    );
    drop(store);
    std::fs::remove_dir_all(path).unwrap();
}

#[test]
fn erase_scope_deletes_every_row_of_the_user_and_keeps_other_scopes() {
    let guard = crate::TEST_STORE_MUTEX.lock().unwrap();
    let path = temp_dir("erase_scope");
    let store = crate::test_store(&path, 3).unwrap();
    let (a, b) = (user_scope("user_a"), user_scope("user_b"));
    write_user(&store, &a, "user_a");
    write_user(&store, &b, "user_b");
    let mut thread = a.clone();
    thread.thread_id = Some("thread_1".to_string());
    write_user(&store, &thread, "user_a_thread");
    let space_claim = make_claim(
        &scope(),
        "space_claim",
        "office",
        "city",
        Some("Porto"),
        10,
        (ClaimKind::Fact, ClaimPolarity::Affirmative),
    );
    let mut space_claim = space_claim;
    space_claim.source_span_ids.clear();
    space_claim.source_episode_ids.clear();
    store.append_claim(&space_claim, None).unwrap();
    let b_before = user_reads(&store, &b);
    let b_rows = raw_rows(&path, "user_id = $1", "user_b");
    let a_rows = raw_rows(&path, "user_id = $1", "user_a");

    let report = store.erase_scope(&a).unwrap();
    drop(store);
    let store = crate::reopen_test_store(&path).unwrap();
    let a_after = raw_rows(&path, "user_id = $1", "user_a");
    let b_after = user_reads(&store, &b);
    let b_rows_after = raw_rows(&path, "user_id = $1", "user_b");
    let space_left = store
        .claims_by_ids(&scope(), &["space_claim".to_string()])
        .unwrap();
    drop(store);
    std::fs::remove_dir_all(path).unwrap();
    drop(guard);

    assert!(a_rows.len() > 5, "user A wrote too few tables: {a_rows:?}");
    assert!(a_after.is_empty(), "rows of user A remain: {a_after:?}");
    assert_eq!(
        report.deleted_rows.values().sum::<usize>() as i64,
        a_rows.values().sum::<i64>()
    );
    assert_eq!(b_after, b_before);
    assert_eq!(b_rows_after, b_rows);
    assert_eq!(space_left.len(), 1);
}

#[test]
fn erase_episodes_deletes_their_text_and_derived_state_and_keeps_other_support() {
    let guard = crate::TEST_STORE_MUTEX.lock().unwrap();
    let path = temp_dir("erase_episodes");
    let store = crate::test_store(&path, 3).unwrap();
    let scope = user_scope("user_e");
    let erased_text = "I moved to Zanzibarville and Lisbon stays my favourite city.";
    let erased = ingest(&store, &scope, "ep_erased", erased_text, 10);
    let kept = ingest(
        &store,
        &scope,
        "ep_kept",
        "Lisbon is still my favourite city.",
        20,
    );
    let city = cited_claim(
        &scope,
        "city",
        ("user", "city", "Zanzibarville"),
        10,
        &erased,
    );
    let first_favourite = cited_claim(
        &scope,
        "favourite_1",
        ("user", "favourite city", "Lisbon"),
        10,
        &erased,
    );
    let mut write = batch(&scope, 10);
    write.entities = vec![entity(&scope, "Zanzibarville", &city.id)];
    write.claims = vec![city, first_favourite];
    write.rules = vec![city_rule(&scope, "rule_region", &kept)];
    store.apply_state_mutation_batch(write).unwrap();
    let mut write = batch(&scope, 20);
    write.claims = vec![cited_claim(
        &scope,
        "favourite_2",
        ("user", "favourite city", "Lisbon"),
        20,
        &kept,
    )];
    store.apply_state_mutation_batch(write).unwrap();
    let before = rows_with_text(&path, "Zanzibarville");

    let report = store
        .erase_episodes(&scope, &["ep_erased".to_string()])
        .unwrap();
    drop(store);
    let store = crate::reopen_test_store(&path).unwrap();
    let after = rows_with_text(&path, "Zanzibarville");
    let text_after = rows_with_text(&path, erased_text);
    let current = store.scan_current_claims(&scope, usize::MAX, None).unwrap();
    let states = store
        .scan_state_records(&scope, state_scan(usize::MAX, None))
        .unwrap();
    let projection = store
        .project_answer_ready_state(
            &scope,
            &answer_request(
                "erase",
                "Which city does the user live in?",
                &[],
                20,
                20,
                None,
            ),
        )
        .unwrap();
    drop(store);
    std::fs::remove_dir_all(path).unwrap();
    drop(guard);

    assert!(
        before.contains_key("memory_state_records") && before.contains_key("memory_entities"),
        "the value never reached derived state: {before:?}"
    );
    assert!(after.is_empty(), "the erased value remains: {after:?}");
    assert!(
        text_after.is_empty(),
        "the erased text remains: {text_after:?}"
    );
    assert_eq!(report.deleted_rows["memory_episodes"], 1);
    assert!(report.deleted_rows["memory_claims"] >= 2);
    let current_values = current
        .iter()
        .map(|claim| (claim.id.as_str(), claim.object_value.as_deref()))
        .collect::<Vec<_>>();
    assert_eq!(current_values, vec![("favourite_2", Some("Lisbon"))]);
    assert!(states
        .iter()
        .any(|state| state.claim_ids == vec!["favourite_2".to_string()]));
    assert!(!serde_json::to_string(&projection)
        .unwrap()
        .contains("Zanzibarville"));
}

#[test]
fn purge_deletes_the_forgotten_value_and_keeps_the_correction() {
    let guard = crate::TEST_STORE_MUTEX.lock().unwrap();
    let path = temp_dir("forget_deletes");
    let store = crate::test_store(&path, 3).unwrap();
    let scope = user_scope("user_f");
    let evidence = ingest(&store, &scope, "ep_rule", "Regions follow the city.", 5);
    let request = ingest(
        &store,
        &scope,
        "ep_request",
        "Please forget where I live.",
        30,
    );
    let mut write = batch(&scope, 5);
    write.rules = vec![city_rule(&scope, "rule_region", &evidence)];
    store.apply_state_mutation_batch(write).unwrap();
    for (id, subject, value, at) in [
        ("city", "user", "Quixadaville", 10),
        ("phone", "user", "555-0199-private", 10),
    ] {
        let predicate = if id == "city" { "city" } else { "phone" };
        let mut claim = make_claim(
            &scope,
            id,
            subject,
            predicate,
            Some(value),
            at,
            (ClaimKind::Fact, ClaimPolarity::Affirmative),
        );
        claim.source_span_ids.clear();
        claim.source_episode_ids.clear();
        store.append_claim(&claim, None).unwrap();
    }
    let before = rows_with_text(&path, "Quixadaville");

    // A selector would also match the derived region claim, so the forget names its target.
    let mut by_id = forget(&scope, "forget_city", "Quixadaville", 20);
    by_id.target_selector = None;
    by_id.target_ids = vec!["city".to_string()];
    store.add_correction(&by_id).unwrap();
    let mut correction = forget(&scope, "forget_phone", "555-0199-private", 30);
    correction.source_span_ids = request.spans.iter().map(|span| span.id.clone()).collect();
    correction.source_episode_ids = vec![request.episode.id.clone()];
    let mut write = batch(&scope, 30);
    write.corrections = vec![correction];
    store.apply_state_mutation_batch(write).unwrap();
    store.purge_forgotten(&scope, i64::MAX).unwrap();
    drop(store);
    let store = crate::reopen_test_store(&path).unwrap();
    let city_after = rows_with_text(&path, "Quixadaville");
    let phone_after = rows_with_text(&path, "555-0199-private");
    let corrections = store.scan_corrections(&scope, usize::MAX).unwrap();
    let current = store.scan_current_claims(&scope, usize::MAX, None).unwrap();
    drop(store);
    std::fs::remove_dir_all(path).unwrap();
    drop(guard);

    assert!(
        before.contains_key("memory_state_records"),
        "the value never reached state: {before:?}"
    );
    assert!(
        city_after.is_empty(),
        "the forgotten city remains: {city_after:?}"
    );
    assert!(
        phone_after.is_empty(),
        "the forgotten phone remains: {phone_after:?}"
    );
    // Each forget keeps its id and targets only the forget ids of its slots. The city forget
    // also holds the marker of the region that the rule derived from the city.
    let mut kept = corrections
        .iter()
        .map(|correction| {
            let forget_ids = correction
                .target_ids
                .iter()
                .all(|id| id.starts_with("forget_"));
            (
                correction.id.as_str(),
                correction.target_ids.len(),
                forget_ids,
            )
        })
        .collect::<Vec<_>>();
    kept.sort();
    assert_eq!(
        kept,
        vec![("forget_city", 2, true), ("forget_phone", 1, true)]
    );
    assert!(corrections
        .iter()
        .all(|correction| correction.target_selector.is_none()));
    assert!(
        current.iter().all(|claim| claim.object_value.is_none()),
        "claims with a value remain: {current:?}"
    );
}

#[test]
fn forget_leaves_a_tombstone_until_a_new_claim() {
    let guard = crate::TEST_STORE_MUTEX.lock().unwrap();
    let path = temp_dir("forget_tombstone");
    let store = crate::test_store(&path, 3).unwrap();
    let scope = user_scope("user_t");
    let city = |id: &str, value: &str, at: i64| {
        let mut claim = make_claim(
            &scope,
            id,
            "user",
            "city",
            Some(value),
            at,
            (ClaimKind::Fact, ClaimPolarity::Affirmative),
        );
        claim.source_span_ids.clear();
        claim.source_episode_ids.clear();
        claim
    };
    store
        .append_claim(&city("boston", "Boston", 10), None)
        .unwrap();
    store
        .append_claim(&city("denver", "Denver", 20), None)
        .unwrap();
    store
        .add_correction(&forget(&scope, "forget_denver", "Denver", 30))
        .unwrap();
    store.purge_forgotten(&scope, i64::MAX).unwrap();
    let states_31 = store
        .scan_state_records(&scope, state_scan(usize::MAX, Some(31)))
        .unwrap();
    let current_31 = store
        .scan_current_claims(&scope, usize::MAX, Some(31))
        .unwrap();
    let denver_rows = rows_with_text(&path, "Denver");
    let boston_rows = rows_with_text(&path, "Boston");
    store
        .append_claim(&city("seattle", "Seattle", 40), None)
        .unwrap();
    let states_41 = store
        .scan_state_records(&scope, state_scan(usize::MAX, Some(41)))
        .unwrap();
    drop(store);
    std::fs::remove_dir_all(path).unwrap();
    drop(guard);

    let kinds = |states: &[StateRecord]| {
        states
            .iter()
            .map(|state| (state.state_kind, state.object_value.clone()))
            .collect::<Vec<_>>()
    };
    assert_eq!(kinds(&states_31), vec![(StateRecordKind::Tombstone, None)]);
    assert!(
        denver_rows.is_empty(),
        "the forgotten value remains: {denver_rows:?}"
    );
    assert!(boston_rows.contains_key("memory_claims"));
    assert!(!current_31.iter().any(|claim| {
        claim.status == MemoryStatus::Active && claim.object_value.as_deref() == Some("Boston")
    }));
    assert_eq!(
        kinds(&states_41),
        vec![(StateRecordKind::Current, Some("Seattle".to_string()))]
    );
}

#[test]
fn forgetting_one_set_member_keeps_the_other_members() {
    let guard = crate::TEST_STORE_MUTEX.lock().unwrap();
    let path = temp_dir("forget_set_member");
    let store = crate::test_store(&path, 3).unwrap();
    let scope = user_scope("user_s");
    let allergy = |id: &str, value: &str, at: i64| {
        let mut claim = make_claim(
            &scope,
            id,
            "user",
            "allergy",
            Some(value),
            at,
            (ClaimKind::Preference, ClaimPolarity::Affirmative),
        );
        claim.source_span_ids.clear();
        claim.source_episode_ids.clear();
        claim
    };
    store
        .append_claim(&allergy("peanuts", "peanuts", 10), None)
        .unwrap();
    store
        .append_claim(&allergy("shellfish", "shellfish", 20), None)
        .unwrap();
    store
        .add_correction(&forget(&scope, "forget_peanuts", "peanuts", 30))
        .unwrap();
    store.purge_forgotten(&scope, i64::MAX).unwrap();
    let current = store
        .scan_current_claims(&scope, usize::MAX, Some(31))
        .unwrap();
    let peanut_rows = rows_with_text(&path, "peanuts");
    drop(store);
    std::fs::remove_dir_all(path).unwrap();
    drop(guard);

    assert!(
        peanut_rows.is_empty(),
        "the forgotten value remains: {peanut_rows:?}"
    );
    let values = current
        .iter()
        .filter(|claim| claim.status == MemoryStatus::Active)
        .filter_map(|claim| claim.object_value.clone())
        .collect::<Vec<_>>();
    assert_eq!(values, vec!["shellfish".to_string()]);
}

#[test]
fn forget_masks_the_value_in_search_results_and_purge_redacts_the_span() {
    let guard = crate::TEST_STORE_MUTEX.lock().unwrap();
    let path = temp_dir("forget_masks_raw_text");
    let store = crate::test_store(&path, 3).unwrap();
    let scope = user_scope("user_m");
    let said = ingest(
        &store,
        &scope,
        "ep_said",
        "I go to Marlo's Kitchen on Fridays.",
        10,
    );
    let mut claim = make_claim(
        &scope,
        "claim_restaurant",
        "user",
        "favorite restaurant",
        Some("Marlo's Kitchen"),
        10,
        (ClaimKind::Fact, ClaimPolarity::Affirmative),
    );
    claim.source_span_ids = said.spans.iter().map(|span| span.id.clone()).collect();
    claim.source_episode_ids = vec![said.episode.id.clone()];
    store.append_claim(&claim, None).unwrap();
    store
        .add_correction(&forget(&scope, "forget_restaurant", "Marlo's Kitchen", 20))
        .unwrap();

    let hidden = store
        .keyword_search_spans(&scope, "Fridays", 10, 1000, None)
        .unwrap();
    let stored_before = rows_with_text(&path, "Marlo");
    let report = store.purge_forgotten(&scope, i64::MAX).unwrap();
    let stored_after = rows_with_text(&path, "Marlo");
    let found_after = store
        .keyword_search_spans(&scope, "Marlo", 10, 1000, None)
        .unwrap();
    drop(store);
    std::fs::remove_dir_all(path).unwrap();
    drop(guard);

    assert_eq!(hidden.len(), 1, "{hidden:?}");
    assert_eq!(hidden[0].span.text, "I go to [forgotten] on Fridays.");
    assert!(
        stored_before.contains_key("memory_spans"),
        "{stored_before:?}"
    );
    assert!(
        stored_after.is_empty(),
        "the value remains: {stored_after:?}"
    );
    assert_eq!(
        report.redacted_span_ids,
        said.spans
            .iter()
            .map(|span| span.id.clone())
            .collect::<Vec<_>>()
    );
    assert!(found_after.is_empty(), "{found_after:?}");
}

#[test]
fn forget_bound_to_a_slot_masks_the_slot_values_in_search_results() {
    let guard = crate::TEST_STORE_MUTEX.lock().unwrap();
    let path = temp_dir("forget_slot_masks_raw_text");
    let store = crate::test_store(&path, 3).unwrap();
    let scope = user_scope("user_s");
    let said = ingest(
        &store,
        &scope,
        "ep_said",
        "I go to Marlo's Kitchen on Fridays.",
        10,
    );
    let mut claim = make_claim(
        &scope,
        "claim_restaurant",
        "user",
        "favorite restaurant",
        Some("Marlo's Kitchen"),
        10,
        (ClaimKind::Fact, ClaimPolarity::Affirmative),
    );
    claim.source_span_ids = said.spans.iter().map(|span| span.id.clone()).collect();
    claim.source_episode_ids = vec![said.episode.id.clone()];
    store.append_claim(&claim, None).unwrap();
    let slot_id = store
        .claims_by_ids(&scope, &["claim_restaurant".to_string()])
        .unwrap()[0]
        .slot_id
        .clone()
        .unwrap();
    // The selector names the topic, not the stored value, so the forget resolves no claim ids.
    let mut correction = forget(&scope, "forget_restaurant", "where I eat on Fridays", 20);
    correction.target_match = CorrectionTargetMatch::CanonicalSlot;
    correction.target_slot_id = Some(slot_id);
    store.add_correction(&correction).unwrap();

    let hidden = store
        .keyword_search_spans(&scope, "Fridays", 10, 1000, None)
        .unwrap();
    drop(store);
    std::fs::remove_dir_all(path).unwrap();
    drop(guard);

    assert_eq!(hidden.len(), 1, "{hidden:?}");
    assert_eq!(hidden[0].span.text, "I go to [forgotten] on Fridays.");
}

#[test]
fn forget_bound_to_a_slot_with_several_values_masks_only_the_named_value() {
    let guard = crate::TEST_STORE_MUTEX.lock().unwrap();
    let path = temp_dir("forget_slot_masks_named_value");
    let store = crate::test_store(&path, 3).unwrap();
    let scope = user_scope("user_n");
    let said = ingest(
        &store,
        &scope,
        "ep_said",
        "I like Marlo's Kitchen and Marrow House.",
        10,
    );
    for (id, value) in [
        ("claim_marlo", "Marlo's Kitchen"),
        ("claim_marrow", "Marrow House"),
    ] {
        let mut claim = make_claim(
            &scope,
            id,
            "user",
            "liked restaurant",
            Some(value),
            10,
            (ClaimKind::Preference, ClaimPolarity::Affirmative),
        );
        claim.source_span_ids = said.spans.iter().map(|span| span.id.clone()).collect();
        claim.source_episode_ids = vec![said.episode.id.clone()];
        store.append_claim(&claim, None).unwrap();
    }
    let slot_id = store
        .claims_by_ids(&scope, &["claim_marlo".to_string()])
        .unwrap()[0]
        .slot_id
        .clone()
        .unwrap();
    let mut correction = forget(&scope, "forget_marlo", "Marlo's Kitchen", 20);
    correction.target_match = CorrectionTargetMatch::CanonicalSlot;
    correction.target_slot_id = Some(slot_id);
    correction.target_ids = Vec::new();
    store.add_correction(&correction).unwrap();

    let hidden = store
        .keyword_search_spans(&scope, "like", 10, 1000, None)
        .unwrap();
    drop(store);
    std::fs::remove_dir_all(path).unwrap();
    drop(guard);

    assert_eq!(hidden.len(), 1, "{hidden:?}");
    assert_eq!(hidden[0].span.text, "I like [forgotten] and Marrow House.");
}

#[test]
fn masking_replaces_whole_words_in_any_case() {
    let values = BTreeSet::from(["keto".to_string(), "marlo's kitchen".to_string()]);
    assert_eq!(
        crate::store::erasure::mask_values(
            "Keto, not ketones, at MARLO'S KITCHEN.",
            &values,
            CutEdges::NONE
        ),
        "[forgotten], not ketones, at [forgotten]."
    );
}

#[test]
fn masking_matches_a_value_whose_lowercase_form_differs_in_length_or_final_letter() {
    let values = BTreeSet::from(["İzmir".to_lowercase(), "ΟΔΥΣΣΕΑΣ".to_lowercase()]);
    assert_eq!(
        crate::store::erasure::mask_values("I moved to İzmir.", &values, CutEdges::NONE),
        "I moved to [forgotten]."
    );
    assert_eq!(
        crate::store::erasure::mask_values("My cat is ΟΔΥΣΣΕΑΣ.", &values, CutEdges::NONE),
        "My cat is [forgotten]."
    );
}

/// Ingests the text of `said` (episode id, text) and returns a claim (id, predicate, value)
/// that cites its spans and episode.
fn stated_claim(
    store: &MemoryStore,
    scope: &MemoryScope,
    said: (&str, &str),
    claim: (&str, &str, &str),
    at_ms: i64,
) -> ClaimRecord {
    let ingested = ingest(store, scope, said.0, said.1, at_ms);
    let mut record = make_claim(
        scope,
        claim.0,
        "user",
        claim.1,
        Some(claim.2),
        at_ms,
        (ClaimKind::Fact, ClaimPolarity::Affirmative),
    );
    record.source_span_ids = ingested.spans.iter().map(|span| span.id.clone()).collect();
    record.source_episode_ids = vec![ingested.episode.id.clone()];
    store.append_claim(&record, None).unwrap();
    record
}

/// The texts of the spans that a keyword search for each of `queries` returns, in order.
fn searched_texts(store: &MemoryStore, scope: &MemoryScope, queries: &[&str]) -> Vec<String> {
    let mut texts = BTreeSet::new();
    for query in queries {
        let hits = store
            .keyword_search_spans(scope, query, 10, 1000, None)
            .unwrap();
        texts.extend(hits.into_iter().map(|hit| hit.span.text));
    }
    texts.into_iter().collect()
}

#[test]
fn forgotten_value_stays_out_of_the_context_packed_with_another_slot() {
    let guard = crate::TEST_STORE_MUTEX.lock().unwrap();
    let path = temp_dir("forget_context_history");
    let store = crate::test_store(&path, 3).unwrap();
    let scope = user_scope("user_h");
    let home = ("claim_home", "home city", "Quixadaville");
    stated_claim(
        &store,
        &scope,
        ("ep_home", "I live in Quixadaville."),
        home,
        10,
    );
    let color = ("claim_color", "favorite color", "teal");
    stated_claim(
        &store,
        &scope,
        ("ep_color", "My favorite color is teal."),
        color,
        12,
    );
    store
        .add_correction(&forget(&scope, "forget_home", "Quixadaville", 20))
        .unwrap();
    let selections = store
        .claims_by_ids(
            &scope,
            &["claim_home".to_string(), "claim_color".to_string()],
        )
        .unwrap()
        .iter()
        .filter_map(|claim| claim.slot_id.clone())
        .map(|slot_id| serde_json::json!({"slot_id": slot_id, "view": "current"}))
        .collect::<Vec<_>>();
    let request = serde_json::json!({
        "scope": scope,
        "query_text": "what do you know about me?",
        "selections": selections,
        "profile_limit": 0,
        "claim_limit": 50,
        "artifact_limit": 0,
        "token_budget": 4096,
        "include_provenance": true,
    });
    let packed = store
        .build_answer_ready_context_json(&request.to_string())
        .unwrap();
    drop(store);
    std::fs::remove_dir_all(path).unwrap();
    drop(guard);

    assert!(packed.contains("teal"), "{packed}");
    assert!(
        !packed.to_lowercase().contains("quixadaville"),
        "the forgotten value is in the context: {packed}"
    );
}

#[test]
fn forget_masks_a_short_value_only_in_the_text_that_states_it() {
    let guard = crate::TEST_STORE_MUTEX.lock().unwrap();
    let path = temp_dir("forget_short_value");
    let store = crate::test_store(&path, 3).unwrap();
    let scope = user_scope("user_short");
    let locker = ("claim_locker", "locker number", "42");
    stated_claim(
        &store,
        &scope,
        ("ep_locker", "My locker number is 42."),
        locker,
        10,
    );
    ingest(&store, &scope, "ep_bus", "Bus 42 leaves at noon.", 11);
    store
        .add_correction(&forget(&scope, "forget_locker", "42", 20))
        .unwrap();
    let masked = searched_texts(&store, &scope, &["locker", "Bus"]);
    let report = store.purge_forgotten(&scope, i64::MAX).unwrap();
    let purged = searched_texts(&store, &scope, &["locker", "Bus"]);
    drop(store);
    std::fs::remove_dir_all(path).unwrap();
    drop(guard);

    let want = vec![
        "Bus 42 leaves at noon.".to_string(),
        "My locker number is [forgotten].".to_string(),
    ];
    assert_eq!(masked, want);
    assert_eq!(purged, want);
    assert_eq!(report.redacted_span_ids.len(), 1, "{report:?}");
}

#[test]
fn forget_bound_to_a_slot_that_names_no_value_masks_every_value_of_the_slot() {
    let guard = crate::TEST_STORE_MUTEX.lock().unwrap();
    let path = temp_dir("forget_slot_masks_history");
    let store = crate::test_store(&path, 3).unwrap();
    let scope = user_scope("user_two");
    let first = ("claim_first", "home city", "Quixadaville");
    stated_claim(
        &store,
        &scope,
        ("ep_first", "I live in Quixadaville."),
        first,
        10,
    );
    let second = ("claim_second", "home city", "Marrowport");
    let moved = stated_claim(
        &store,
        &scope,
        ("ep_second", "I moved to Marrowport."),
        second,
        15,
    );
    let slot_id = store
        .claims_by_ids(&scope, &[moved.id])
        .unwrap()
        .remove(0)
        .slot_id;
    let mut correction = forget(&scope, "forget_where", "where I live", 20);
    correction.target_match = CorrectionTargetMatch::CanonicalSlot;
    correction.target_slot_id = slot_id;
    store.add_correction(&correction).unwrap();
    let masked = searched_texts(&store, &scope, &["live", "moved"]);
    drop(store);
    std::fs::remove_dir_all(path).unwrap();
    drop(guard);

    assert_eq!(
        masked,
        vec![
            "I live in [forgotten].".to_string(),
            "I moved to [forgotten].".to_string(),
        ]
    );
}

#[test]
fn purge_redacts_every_copy_of_the_value_and_a_second_purge_changes_nothing() {
    let guard = crate::TEST_STORE_MUTEX.lock().unwrap();
    let path = temp_dir("purge_uncited_copy");
    let store = crate::test_store(&path, 3).unwrap();
    let scope = user_scope("user_copy");
    let home = ("claim_home", "home city", "Quixadaville");
    stated_claim(
        &store,
        &scope,
        ("ep_home", "I live in Quixadaville."),
        home,
        10,
    );
    // No claim cites the reply, so only a redaction of the whole scope reaches it.
    ingest(
        &store,
        &scope,
        "ep_reply",
        "Got it, Quixadaville is noted.",
        11,
    );
    store
        .add_correction(&forget(&scope, "forget_home", "Quixadaville", 20))
        .unwrap();
    let masked = searched_texts(&store, &scope, &["live", "noted"]);
    let first = store.purge_forgotten(&scope, i64::MAX).unwrap();
    let purged = searched_texts(&store, &scope, &["live", "noted"]);
    let stored = rows_with_text(&path, "Quixadaville");
    let second = store.purge_forgotten(&scope, i64::MAX).unwrap();
    drop(store);
    std::fs::remove_dir_all(path).unwrap();
    drop(guard);

    let want = vec![
        "Got it, [forgotten] is noted.".to_string(),
        "I live in [forgotten].".to_string(),
    ];
    assert_eq!(masked, want);
    assert_eq!(purged, want);
    assert!(stored.is_empty(), "the value remains: {stored:?}");
    assert_eq!(first.redacted_span_ids.len(), 2, "{first:?}");
    assert_eq!(second, crate::store::erasure::PurgeReport::default());
}

#[test]
fn erase_scope_reads_a_backslash_before_a_double_quote_in_an_id_literally() {
    let guard = crate::TEST_STORE_MUTEX.lock().unwrap();
    let path = temp_dir("erase_backslash_quote");
    let store = crate::test_store(&path, 3).unwrap();
    let mut erased = scope();
    erased.thread_id = Some("x\\\"y".to_string());
    let mut kept = scope();
    kept.thread_id = Some("x\"y".to_string());
    ingest(&store, &erased, "ep_erased", "alpha note", 10);
    ingest(&store, &kept, "ep_kept", "bravo note", 10);
    let own_before = searched_texts(&store, &erased, &["note"]);
    store.erase_scope(&erased).unwrap();
    let left = searched_texts(&store, &scope(), &["note"]);
    drop(store);
    std::fs::remove_dir_all(path).unwrap();
    drop(guard);

    assert_eq!(own_before, vec!["alpha note".to_string()]);
    assert_eq!(left, vec!["bravo note".to_string()]);
}

#[test]
fn source_text_masks_a_forgotten_value_after_it_joins_overlapping_spans() {
    let guard = crate::TEST_STORE_MUTEX.lock().unwrap();
    let path = temp_dir("forget_source_text");
    let index_dir = temp_dir("forget_source_text_index");
    let store = crate::test_store(&path, 3).unwrap();
    let scope = user_scope("user_doc");
    let text = (0..400)
        .map(|n| format!("Line {n} names Quixadaville as stop {n}."))
        .collect::<Vec<_>>()
        .join("\n");
    let ingested = ingest(&store, &scope, "ep_doc", &text, 10);
    let span_ids = ingested
        .spans
        .iter()
        .map(|span| span.id.clone())
        .collect::<Vec<_>>();
    let mut claim = make_claim(
        &scope,
        "claim_stop",
        "user",
        "stop",
        Some("Quixadaville"),
        10,
        (ClaimKind::Fact, ClaimPolarity::Affirmative),
    );
    claim.source_span_ids = span_ids.clone();
    claim.source_episode_ids = vec![ingested.episode.id.clone()];
    store.append_claim(&claim, None).unwrap();
    store
        .add_correction(&forget(&scope, "forget_stop", "Quixadaville", 20))
        .unwrap();
    let mut builder = crate::source_index::SourceLexicalIndexBuilder::new();
    builder
        .add_source(crate::source_index::IndexedSource {
            source_id: "ep_doc",
            title: "Stops",
            metadata: "",
            directory: "docs",
            body: &text,
            date_ms: None,
            span_ids: span_ids.clone(),
        })
        .unwrap();
    builder.write(&index_dir).unwrap();
    let index = crate::source_index::SourceLexicalIndex::open(&index_dir).unwrap();
    let texts = store
        .source_texts(&scope, &index, &["ep_doc".to_string()], None)
        .unwrap()
        .texts;
    drop(store);
    std::fs::remove_dir_all(path).unwrap();
    std::fs::remove_dir_all(index_dir).unwrap();
    drop(guard);

    assert!(span_ids.len() > 1, "the text must span several chunks");
    assert_eq!(texts["ep_doc"], text.replace("Quixadaville", "[forgotten]"));
}

#[test]
fn source_texts_masks_short_overlap_value_and_counts_retracted_spans() {
    let guard = crate::TEST_STORE_MUTEX.lock().unwrap();
    let path = temp_dir("forget_short_overlap");
    let index_dir = temp_dir("forget_short_overlap_index");
    let store = crate::test_store(&path, 3).unwrap();
    let scope = user_scope("user_short");
    // A 2-byte forgotten value ("NY") expands to "[forgotten]" (11 bytes) inside every overlap.
    let text = (0..400)
        .map(|n| format!("Line {n} office NY stop {n}."))
        .collect::<Vec<_>>()
        .join("\n");
    let ingested = ingest(&store, &scope, "ep_short", &text, 10);
    let span_ids = ingested
        .spans
        .iter()
        .map(|span| span.id.clone())
        .collect::<Vec<_>>();
    assert!(span_ids.len() > 1, "the text must span several chunks");
    let mut claim = make_claim(
        &scope,
        "claim_ny",
        "user",
        "office",
        Some("NY"),
        10,
        (ClaimKind::Fact, ClaimPolarity::Affirmative),
    );
    claim.source_span_ids = span_ids.clone();
    claim.source_episode_ids = vec![ingested.episode.id.clone()];
    store.append_claim(&claim, None).unwrap();
    store
        .add_correction(&forget(&scope, "forget_ny", "NY", 20))
        .unwrap();
    let mut builder = crate::source_index::SourceLexicalIndexBuilder::new();
    builder
        .add_source(crate::source_index::IndexedSource {
            source_id: "ep_short",
            title: "Offices",
            metadata: "",
            directory: "docs",
            body: &text,
            date_ms: None,
            span_ids: span_ids.clone(),
        })
        .unwrap();
    builder.write(&index_dir).unwrap();
    let index = crate::source_index::SourceLexicalIndex::open(&index_dir).unwrap();

    let complete = store
        .source_texts(&scope, &index, &["ep_short".to_string()], None)
        .unwrap();
    assert_eq!(complete.incomplete_sources, 0);
    assert_eq!(
        complete.texts["ep_short"],
        text.replace("NY", "[forgotten]")
    );
    let mut retract = claim_correction(&scope, CorrectionOperation::Tombstone, &span_ids[1], 30);
    retract.target_type = "span".to_string();
    retract.source_span_ids.clear();
    retract.source_episode_ids.clear();
    store.add_correction(&retract).unwrap();
    let partial = store
        .source_texts(&scope, &index, &["ep_short".to_string()], None)
        .unwrap();
    assert_eq!(partial.incomplete_sources, 1);
    drop(store);
    let _ = std::fs::remove_dir_all(path);
    let _ = std::fs::remove_dir_all(index_dir);
    drop(guard);
}

#[test]
fn source_texts_masks_cut_edge_fragment_when_neighbor_span_is_retracted() {
    let guard = crate::TEST_STORE_MUTEX.lock().unwrap();
    let path = temp_dir("forget_cut_edge_retract");
    let index_dir = temp_dir("forget_cut_edge_retract_index");
    let store = crate::test_store(&path, 3).unwrap();
    let scope = user_scope("user_cut_retract");
    // 199 words of 6 chars split "Quixadaville" across the end of span 0 ("Quixad").
    let text = format!("{}Quixadaville is where I live.", "lorem ".repeat(199));
    let said = ingest(&store, &scope, "ep_cut", &text, 10);
    assert_eq!(said.spans.len(), 2, "setup: the text makes two spans");
    assert!(said.spans[0].text.ends_with("lorem Quixad"), "setup");
    let span_ids = said
        .spans
        .iter()
        .map(|span| span.id.clone())
        .collect::<Vec<_>>();
    let mut claim = make_claim(
        &scope,
        "claim_city_cut",
        "user",
        "city",
        Some("Quixadaville"),
        10,
        (ClaimKind::Fact, ClaimPolarity::Affirmative),
    );
    claim.source_span_ids = span_ids.clone();
    claim.source_episode_ids = vec![said.episode.id.clone()];
    store.append_claim(&claim, None).unwrap();
    store
        .add_correction(&forget(&scope, "forget_city_cut", "Quixadaville", 20))
        .unwrap();
    let mut retract = claim_correction(&scope, CorrectionOperation::Tombstone, &span_ids[1], 30);
    retract.target_type = "span".to_string();
    retract.source_span_ids.clear();
    retract.source_episode_ids.clear();
    store.add_correction(&retract).unwrap();

    let mut builder = crate::source_index::SourceLexicalIndexBuilder::new();
    builder
        .add_source(crate::source_index::IndexedSource {
            source_id: "ep_cut",
            title: "City",
            metadata: "",
            directory: "docs",
            body: &text,
            date_ms: None,
            span_ids,
        })
        .unwrap();
    builder.write(&index_dir).unwrap();
    let index = crate::source_index::SourceLexicalIndex::open(&index_dir).unwrap();
    let res = store
        .source_texts(&scope, &index, &["ep_cut".to_string()], None)
        .unwrap();
    drop(store);
    let _ = std::fs::remove_dir_all(path);
    let _ = std::fs::remove_dir_all(index_dir);
    drop(guard);

    assert_eq!(res.incomplete_sources, 1);
    assert!(
        !res.texts["ep_cut"].contains("Quixad"),
        "surviving cut-edge fragment must be masked: {:?}",
        res.texts["ep_cut"]
    );
}

#[test]
fn source_texts_masks_cut_edge_fragment_when_index_is_partial() {
    let guard = crate::TEST_STORE_MUTEX.lock().unwrap();
    let path = temp_dir("forget_partial_index");
    let index_dir = temp_dir("forget_partial_index_idx");
    let store = crate::test_store(&path, 3).unwrap();
    let scope = user_scope("user_partial_idx");
    let text = format!("{}Quixadaville is where I live.", "lorem ".repeat(199));
    let said = ingest(&store, &scope, "ep_partial", &text, 10);
    assert_eq!(said.spans.len(), 2, "setup: the text makes two spans");
    let span_ids = said.spans.iter().map(|s| s.id.clone()).collect::<Vec<_>>();
    let claim = cited_claim(
        &scope,
        "claim_p",
        ("user", "city", "Quixadaville"),
        10,
        &said,
    );
    store.append_claim(&claim, None).unwrap();
    store
        .add_correction(&forget(&scope, "forget_p", "Quixadaville", 20))
        .unwrap();

    let mut builder = crate::source_index::SourceLexicalIndexBuilder::new();
    builder
        .add_source(crate::source_index::IndexedSource {
            source_id: "ep_partial",
            title: "City",
            metadata: "",
            directory: "docs",
            body: &text,
            date_ms: None,
            span_ids: vec![span_ids[0].clone()],
        })
        .unwrap();
    builder.write(&index_dir).unwrap();
    let index = crate::source_index::SourceLexicalIndex::open(&index_dir).unwrap();
    let res = store
        .source_texts(&scope, &index, &["ep_partial".to_string()], None)
        .unwrap();
    drop(store);
    let _ = std::fs::remove_dir_all(path);
    let _ = std::fs::remove_dir_all(index_dir);
    drop(guard);

    assert!(
        !res.texts["ep_partial"].contains("Quixad"),
        "partial index must not bypass cut-edge masking: {:?}",
        res.texts["ep_partial"]
    );
}

#[test]
fn source_texts_masks_mixed_scope_spans_using_each_spans_own_scope() {
    let guard = crate::TEST_STORE_MUTEX.lock().unwrap();
    let path = temp_dir("forget_mixed_scope");
    let index_dir = temp_dir("forget_mixed_scope_idx");
    let store = crate::test_store(&path, 3).unwrap();
    let scope_a = user_scope("user_a");
    let scope_b = user_scope("user_b");
    let broad = scope();
    let said_b = ingest(
        &store,
        &scope_b,
        "shared_doc",
        "User B SecretToken note.",
        10,
    );
    let mut span_a = span_record("span_a", MemoryStatus::Active, Some(10));
    span_a.scope = scope_a;
    span_a.source_id = "shared_doc".to_string();
    span_a.text = "User A public note.".to_string();
    span_a.lexical_text = span_a.text.clone();
    span_a.byte_end = span_a.text.len() as i64;
    span_a.char_end = span_a.text.chars().count() as i64;
    store.append_span(&span_a, None).unwrap();
    let claim_b = cited_claim(
        &scope_b,
        "claim_b",
        ("user", "token", "SecretToken"),
        10,
        &said_b,
    );
    store.append_claim(&claim_b, None).unwrap();
    store
        .add_correction(&forget(&scope_b, "forget_b", "SecretToken", 20))
        .unwrap();

    let mut builder = crate::source_index::SourceLexicalIndexBuilder::new();
    builder
        .add_source(crate::source_index::IndexedSource {
            source_id: "shared_doc",
            title: "Shared",
            metadata: "",
            directory: "docs",
            body: "shared",
            date_ms: None,
            span_ids: vec![span_a.id.clone(), said_b.spans[0].id.clone()],
        })
        .unwrap();
    builder.write(&index_dir).unwrap();
    let index = crate::source_index::SourceLexicalIndex::open(&index_dir).unwrap();
    let res = store
        .source_texts(&broad, &index, &["shared_doc".to_string()], None)
        .unwrap();
    drop(store);
    let _ = std::fs::remove_dir_all(path);
    let _ = std::fs::remove_dir_all(index_dir);
    drop(guard);

    assert!(
        !res.texts["shared_doc"].contains("SecretToken"),
        "second user's forget must mask second user's span: {:?}",
        res.texts["shared_doc"]
    );
    assert!(res.texts["shared_doc"].contains("User A public note."));
}

#[test]
fn source_texts_retracted_middle_span_with_overlapping_neighbors_does_not_duplicate_text() {
    let guard = crate::TEST_STORE_MUTEX.lock().unwrap();
    let path = temp_dir("forget_overlap_retract");
    let index_dir = temp_dir("forget_overlap_retract_idx");
    let store = crate::test_store(&path, 3).unwrap();
    let scope = user_scope("user_overlap");
    let opts = ChunkOptions {
        max_chars: 10,
        overlap_chars: 8,
        ..ChunkOptions::default()
    };
    let text = "abcdefghijklmn";
    let said = store
        .ingest_episode(ingest_input(&scope, "ep_overlap", text, 10), 10, &opts)
        .unwrap();
    assert_eq!(
        said.spans.len(),
        3,
        "setup: expected three overlapping spans"
    );
    let span_ids = said.spans.iter().map(|s| s.id.clone()).collect::<Vec<_>>();
    let mut retract = claim_correction(&scope, CorrectionOperation::Tombstone, &span_ids[1], 20);
    retract.target_type = "span".to_string();
    retract.source_span_ids.clear();
    retract.source_episode_ids.clear();
    store.add_correction(&retract).unwrap();

    let mut builder = crate::source_index::SourceLexicalIndexBuilder::new();
    builder
        .add_source(crate::source_index::IndexedSource {
            source_id: "ep_overlap",
            title: "Overlap",
            metadata: "",
            directory: "docs",
            body: text,
            date_ms: None,
            span_ids,
        })
        .unwrap();
    builder.write(&index_dir).unwrap();
    let index = crate::source_index::SourceLexicalIndex::open(&index_dir).unwrap();
    let res = store
        .source_texts(&scope, &index, &["ep_overlap".to_string()], None)
        .unwrap();
    drop(store);
    let _ = std::fs::remove_dir_all(path);
    let _ = std::fs::remove_dir_all(index_dir);
    drop(guard);

    assert_eq!(res.incomplete_sources, 1);
    assert_eq!(res.texts["ep_overlap"], text);
}

#[test]
fn forgetting_one_preference_keeps_the_slot_supported_by_its_other_members() {
    let guard = crate::TEST_STORE_MUTEX.lock().unwrap();
    let path = temp_dir("forget_preference_member");
    let store = EvidencedStore::create(&path, 3).unwrap();
    let scope = user_scope("user_pref");
    for (id, value, at) in [
        ("claim_peanuts", "peanuts", 10),
        ("claim_shellfish", "shellfish", 20),
    ] {
        let claim = make_claim(
            &scope,
            id,
            "user",
            "allergy",
            Some(value),
            at,
            (ClaimKind::Preference, ClaimPolarity::Affirmative),
        );
        store.append_claim(&claim, None).unwrap();
    }
    store
        .add_correction(&forget(&scope, "forget_peanuts", "peanuts", 30))
        .unwrap();
    let slot_id = store
        .claims_by_ids(&scope, &["claim_shellfish".to_string()])
        .unwrap()
        .remove(0)
        .slot_id
        .unwrap();
    let projection = store
        .project_answer_ready_state(
            &scope,
            &AnswerReadyStateRequest {
                selections: &StateReadSelection::answer_targets(&[slot_id]),
                ..answer_request("forget-preference", "allergies", &[], 20, 0, Some(40))
            },
        )
        .unwrap();
    drop(store);
    std::fs::remove_dir_all(path).unwrap();
    drop(guard);

    assert_eq!(projection.support.state, AnswerSupportState::Supported);
    let members = projection
        .set_states
        .iter()
        .flat_map(|state| state.members.clone())
        .collect::<Vec<_>>();
    assert_eq!(members, ["shellfish"]);
}

/// Runs `statement` on the stored span, with `{spans}` as its table and `$1` as its id.
fn span_sql(path: &Path, statement: &str, span_id: &str) -> Vec<postgres::Row> {
    let mut client =
        postgres::Client::connect(&crate::test_postgres_url(), postgres::NoTls).unwrap();
    let table = format!("\"{}\".memory_spans", crate::test_store_name(path));
    client
        .query(&statement.replace("{spans}", &table), &[&span_id])
        .unwrap()
}

#[test]
fn purge_at_a_parent_scope_redacts_only_the_scope_of_each_forget() {
    let guard = crate::TEST_STORE_MUTEX.lock().unwrap();
    let path = temp_dir("purge_parent_scope");
    let store = crate::test_store(&path, 3).unwrap();
    let (a, b) = (user_scope("user_a"), user_scope("user_b"));
    let home = ("claim_home", "home city", "Quixadaville");
    stated_claim(&store, &a, ("ep_a", "I live in Quixadaville."), home, 10);
    let cousin = "My cousin lives in Quixadaville.";
    let other = ingest(&store, &b, "ep_b", cousin, 11);
    let b_span = other.spans[0].id.as_str();
    span_sql(
        &path,
        "UPDATE {spans} SET embedding = '[0,1,0]' WHERE pk = $1",
        b_span,
    );
    store
        .add_correction(&forget(&a, "forget_home", "Quixadaville", 20))
        .unwrap();
    let report = store.purge_forgotten(&scope(), i64::MAX).unwrap();
    let a_texts = searched_texts(&store, &a, &["live"]);
    let b_texts = searched_texts(&store, &b, &["cousin"]);
    let b_rows = rows_with_text(&path, cousin);
    let b_embedded = span_sql(
        &path,
        "SELECT embedding IS NOT NULL FROM {spans} WHERE pk = $1",
        b_span,
    )[0]
    .get::<_, bool>(0);
    drop(store);
    std::fs::remove_dir_all(path).unwrap();
    drop(guard);

    assert_eq!(a_texts, vec!["I live in [forgotten].".to_string()]);
    assert_eq!(b_texts, vec![cousin.to_string()]);
    assert_eq!(
        b_rows,
        BTreeMap::from([
            (EPISODES_COLLECTION.to_string(), 1),
            (SPANS_COLLECTION.to_string(), 1),
        ])
    );
    assert!(b_embedded, "the purge cleared the embedding of user B");
    assert_eq!(report.redacted_span_ids.len(), 1, "{report:?}");
}

/// The start time and the values of each version of the slot's history at `at_ms` that holds a
/// value or a set member, oldest first.
fn history_versions(
    store: &MemoryStore,
    scope: &MemoryScope,
    slot_id: &MemoryId,
    at_ms: i64,
) -> Vec<(Option<i64>, Vec<String>)> {
    let selections = [StateReadSelection {
        slot_id: slot_id.clone(),
        view: StateReadView::Timeline,
        role: StateReadRole::AnswerTarget,
    }];
    let projection = store
        .project_answer_ready_state(
            scope,
            &AnswerReadyStateRequest {
                selections: &selections,
                ..answer_request("history", "history", &[], 20, 0, Some(at_ms))
            },
        )
        .unwrap();
    projection
        .slot_histories
        .iter()
        .flat_map(|history| &history.versions)
        .map(|version| {
            let values = version.object_value.iter().chain(&version.members);
            (version.valid_from_ms, values.cloned().collect::<Vec<_>>())
        })
        .filter(|(_, values)| !values.is_empty())
        .collect()
}

/// Writes one preference claim per (id, predicate, value) and returns the slot id of each.
fn preferences(
    store: &EvidencedStore,
    scope: &MemoryScope,
    claims: &[(&str, &str, &str)],
) -> Vec<MemoryId> {
    for (at_ms, (id, predicate, value)) in claims.iter().enumerate() {
        let kind = (ClaimKind::Preference, ClaimPolarity::Affirmative);
        let at_ms = 10 + at_ms as i64;
        let claim = make_claim(scope, id, "user", predicate, Some(value), at_ms, kind);
        store.append_claim(&claim, None).unwrap();
    }
    let ids = claims
        .iter()
        .map(|(id, _, _)| id.to_string())
        .collect::<Vec<_>>();
    let stored = store.claims_by_ids(scope, &ids).unwrap();
    ids.iter()
        .map(|id| {
            let claim = stored.iter().find(|claim| &claim.id == id).unwrap();
            claim.slot_id.clone().unwrap()
        })
        .collect()
}

#[test]
fn forget_bound_to_a_slot_hides_only_the_member_its_selector_names_in_the_history() {
    let guard = crate::TEST_STORE_MUTEX.lock().unwrap();
    let path = temp_dir("forget_slot_history_member");
    let store = EvidencedStore::create(&path, 3).unwrap();
    let scope = user_scope("user_hist");
    let slot_ids = preferences(
        &store,
        &scope,
        &[
            ("claim_marlo", "liked restaurant", "Marlo's Kitchen"),
            ("claim_marrow", "liked restaurant", "Marrow House"),
        ],
    );
    let before = history_versions(&store, &scope, &slot_ids[0], 40);
    let mut correction = forget(&scope, "forget_marlo", "Marlo's Kitchen", 20);
    correction.target_match = CorrectionTargetMatch::CanonicalSlot;
    correction.target_slot_id = Some(slot_ids[0].clone());
    store.add_correction(&correction).unwrap();
    let after = history_versions(&store, &scope, &slot_ids[0], 40);
    drop(store);
    std::fs::remove_dir_all(path).unwrap();
    drop(guard);

    let versions = |versions: &[(i64, &[&str])]| {
        versions
            .iter()
            .map(|(at_ms, values)| (Some(*at_ms), values.iter().map(|v| v.to_string()).collect()))
            .collect::<Vec<(Option<i64>, Vec<String>)>>()
    };
    assert_eq!(
        before,
        versions(&[
            (10, &["Marlo's Kitchen"]),
            (11, &["Marlo's Kitchen", "Marrow House"])
        ])
    );
    // The set changes at 20, where the forget takes the hidden member out.
    assert_eq!(
        after,
        versions(&[(11, &["Marrow House"]), (20, &["Marrow House"])])
    );
}

#[test]
fn forgetting_a_value_in_one_slot_keeps_that_value_in_the_history_of_another_set_slot() {
    let guard = crate::TEST_STORE_MUTEX.lock().unwrap();
    let path = temp_dir("forget_history_other_slot");
    let store = EvidencedStore::create(&path, 3).unwrap();
    let scope = user_scope("user_slots");
    let slot_ids = preferences(
        &store,
        &scope,
        &[
            ("claim_liked_dunmere", "liked city", "Dunmere"),
            ("claim_visited_ostrel", "visited city", "Ostrel"),
            ("claim_visited_dunmere", "visited city", "Dunmere"),
        ],
    );
    let mut liked = forget(&scope, "forget_liked", "", 20);
    liked.target_selector = None;
    liked.reason = None;
    liked.target_ids = vec!["claim_liked_dunmere".to_string()];
    store.add_correction(&liked).unwrap();
    // A forget bound to the slot keeps the versions from before it, so the history must hide
    // "Ostrel" in them and nothing else.
    let mut ostrel = forget(&scope, "forget_ostrel", "Ostrel", 22);
    ostrel.target_match = CorrectionTargetMatch::CanonicalSlot;
    ostrel.target_slot_id = Some(slot_ids[1].clone());
    store.add_correction(&ostrel).unwrap();
    let visited = history_versions(&store, &scope, &slot_ids[1], 40);
    drop(store);
    std::fs::remove_dir_all(path).unwrap();
    drop(guard);

    // The set changes at 22, where the forget takes "Ostrel" out.
    let dunmere = vec!["Dunmere".to_string()];
    assert_eq!(visited, [(Some(12), dunmere.clone()), (Some(22), dunmere)]);
}

#[test]
fn source_text_joins_overlapping_spans_that_a_purge_made_shorter() {
    let guard = crate::TEST_STORE_MUTEX.lock().unwrap();
    let path = temp_dir("purge_source_text");
    let index_dir = temp_dir("purge_source_text_index");
    let store = crate::test_store(&path, 3).unwrap();
    let scope = user_scope("user_join");
    // Each line is 50 characters, so no span starts or ends inside the forgotten value.
    let lines = (0..100)
        .map(|n| format!("Línea {n:03} names Quixadaville as the new stop {n:03}."))
        .collect::<Vec<_>>();
    assert!(lines.iter().all(|line| line.chars().count() == 49));
    let text = lines.join("\n");
    let ingested = ingest(&store, &scope, "ep_doc", &text, 10);
    let span_ids = ingested
        .spans
        .iter()
        .map(|span| span.id.clone())
        .collect::<Vec<_>>();
    let mut claim = make_claim(
        &scope,
        "claim_stop",
        "user",
        "stop",
        Some("Quixadaville"),
        10,
        (ClaimKind::Fact, ClaimPolarity::Affirmative),
    );
    claim.source_span_ids = span_ids.clone();
    claim.source_episode_ids = vec![ingested.episode.id.clone()];
    store.append_claim(&claim, None).unwrap();
    store
        .add_correction(&forget(&scope, "forget_stop", "Quixadaville", 20))
        .unwrap();
    store.purge_forgotten(&scope, i64::MAX).unwrap();
    let mut builder = crate::source_index::SourceLexicalIndexBuilder::new();
    builder
        .add_source(crate::source_index::IndexedSource {
            source_id: "ep_doc",
            title: "Stops",
            metadata: "",
            directory: "docs",
            body: &text,
            date_ms: None,
            span_ids: span_ids.clone(),
        })
        .unwrap();
    builder.write(&index_dir).unwrap();
    let index = crate::source_index::SourceLexicalIndex::open(&index_dir).unwrap();
    let texts = store
        .source_texts(&scope, &index, &["ep_doc".to_string()], None)
        .unwrap()
        .texts;
    drop(store);
    std::fs::remove_dir_all(path).unwrap();
    std::fs::remove_dir_all(index_dir).unwrap();
    drop(guard);

    assert!(span_ids.len() > 1, "the text must span several chunks");
    assert_eq!(texts["ep_doc"], text.replace("Quixadaville", "[forgotten]"));
}

#[test]
fn erase_episodes_deletes_the_spans_of_a_document_stored_without_its_episode() {
    let guard = crate::TEST_STORE_MUTEX.lock().unwrap();
    let path = temp_dir("erase_document_spans");
    let store = crate::test_store(&path, 3).unwrap();
    let scope = user_scope("user_docs");
    let chunks = |id: &str, text: &str| {
        let options = ChunkOptions {
            max_chars: 20,
            overlap_chars: 5,
            ..ChunkOptions::default()
        };
        let mut input = ingest_input(&scope, id, text, 10);
        input.source_kind = SourceKind::Import;
        crate::ingest::ingest_episode(input, 10, &options)
            .spans
            .into_iter()
            .map(|span| (span, vec![1.0, 0.0, 0.0]))
            .collect::<Vec<_>>()
    };
    let long = chunks("doc", "alpha bravo charlie delta echo foxtrot golf hotel");
    let other = chunks("other", "kilo lima");
    store.append_vector_spans(&long).unwrap();
    store.append_vector_spans(&other).unwrap();
    // The document is now shorter, so every chunk of its first version must go.
    store.erase_episodes(&scope, &["doc".to_string()]).unwrap();
    store
        .append_vector_spans(&chunks("doc", "alpha bravo"))
        .unwrap();
    let mut texts = store
        .scan_spans(&scope, usize::MAX, None)
        .unwrap()
        .into_iter()
        .map(|span| span.text)
        .collect::<Vec<_>>();
    texts.sort();
    drop(store);
    std::fs::remove_dir_all(path).unwrap();
    drop(guard);

    assert!(long.len() > 1, "the first version must have several chunks");
    assert_eq!(texts, ["alpha bravo", "kilo lima"]);
}

#[test]
fn purge_keeps_a_claim_that_a_restore_brought_back_after_its_forget() {
    let guard = crate::TEST_STORE_MUTEX.lock().unwrap();
    let path = temp_dir("purge_keeps_restored");
    let store = crate::test_store(&path, 3).unwrap();
    let scope = user_scope("user_restore");
    let said = ingest(&store, &scope, "ep_said", "I live in Quixadaville.", 10);
    let home = ("user", "city", "Quixadaville");
    store
        .append_claim(&cited_claim(&scope, "claim_home", home, 10, &said), None)
        .unwrap();
    for (id, operation, at_ms) in [
        ("forget_home", CorrectionOperation::Forget, 20),
        ("restore_home", CorrectionOperation::Restore, 30),
    ] {
        store
            .add_correction(&by_id(&scope, id, operation, "claim_home", at_ms))
            .unwrap();
    }
    let report = store.purge_forgotten(&scope, i64::MAX).unwrap();
    let current = store
        .scan_current_claims(&scope, usize::MAX, None)
        .unwrap()
        .into_iter()
        .filter(|claim| claim.status == MemoryStatus::Active)
        .filter_map(|claim| claim.object_value)
        .collect::<Vec<_>>();
    let texts = searched_texts(&store, &scope, &["live"]);
    drop(store);
    std::fs::remove_dir_all(path).unwrap();
    drop(guard);

    assert_eq!(report, crate::store::erasure::PurgeReport::default());
    assert_eq!(current, vec!["Quixadaville".to_string()]);
    assert_eq!(texts, vec!["I live in Quixadaville.".to_string()]);
}

#[test]
fn forget_of_one_tenant_does_not_mask_the_span_of_another_tenant_in_a_space_read() {
    let guard = crate::TEST_STORE_MUTEX.lock().unwrap();
    let path = temp_dir("forget_mask_tenant");
    let store = EvidencedStore::create(&path, 3).unwrap();
    let claim = make_claim(
        &tenant("tenant_a"),
        "claim_a_city",
        "user",
        "lives in",
        Some("Denver"),
        10,
        (ClaimKind::Fact, ClaimPolarity::Affirmative),
    );
    store.append_claim(&claim, None).unwrap();
    let forget = by_id(
        &tenant("tenant_a"),
        "forget_a_city",
        CorrectionOperation::Forget,
        &claim.id,
        20,
    );
    store.add_correction(&forget).unwrap();
    let mut span = span_record("span_b", MemoryStatus::Active, Some(10));
    span.scope = tenant("tenant_b");
    span.text = "I visited Denver in May".to_string();
    span.lexical_text = span.text.to_lowercase();
    store
        .append_vector_spans(&[(span, vec![1.0, 0.0, 0.0])])
        .unwrap();
    let texts = |read: &MemoryScope| {
        store
            .query_spans(read, vec![1.0, 0.0, 0.0], 10, Some(30), None)
            .unwrap()
            .hits
            .into_iter()
            .map(|hit| hit.span.text)
            .collect::<Vec<_>>()
    };
    let tenant_read = texts(&tenant("tenant_b"));
    let space_read = texts(&scope());
    drop(store);
    std::fs::remove_dir_all(path).unwrap();
    drop(guard);

    let unmasked = vec!["I visited Denver in May".to_string()];
    assert_eq!(tenant_read, unmasked);
    assert_eq!(space_read, unmasked);
}

#[test]
fn forget_of_a_space_masks_the_value_in_a_tenant_read() {
    let guard = crate::TEST_STORE_MUTEX.lock().unwrap();
    let path = temp_dir("forget_space_tenant_read");
    let store = EvidencedStore::create(&path, 3).unwrap();
    let claim = make_claim(
        &scope(),
        "claim_space_city",
        "user",
        "lives in",
        Some("Denver"),
        10,
        (ClaimKind::Fact, ClaimPolarity::Affirmative),
    );
    store.append_claim(&claim, None).unwrap();
    store
        .add_correction(&by_id(
            &scope(),
            "forget_space_city",
            CorrectionOperation::Forget,
            &claim.id,
            20,
        ))
        .unwrap();
    spans_with_text(
        &store,
        &[
            (&scope(), "span_space", "doc_space", "Denver is cold."),
            (&tenant("tenant_a"), "span_a", "doc_a", "I visited Denver."),
        ],
    );
    let space_read = read_texts(&store, &scope());
    let tenant_read = read_texts(&store, &tenant("tenant_a"));
    let index_dir = temp_dir("forget_space_tenant_read_index");
    let mut builder = crate::source_index::SourceLexicalIndexBuilder::new();
    builder
        .add_source(crate::source_index::IndexedSource {
            source_id: "doc_space",
            title: "Weather",
            metadata: "",
            directory: "docs",
            body: "Denver is cold.",
            date_ms: None,
            span_ids: vec!["span_space".to_string()],
        })
        .unwrap();
    builder.write(&index_dir).unwrap();
    let index = crate::source_index::SourceLexicalIndex::open(&index_dir).unwrap();
    // A caller can hand a tenant read a hit of the space, such as a hit of an earlier space read.
    let space_hit = store
        .query_spans(&scope(), vec![1.0, 0.0, 0.0], 10, Some(30), None)
        .unwrap()
        .hits
        .into_iter()
        .find(|hit| hit.span.id == "span_space")
        .unwrap();
    let mut space_hit_in_tenant_read = store
        .hydrate_selected_sources(
            &tenant("tenant_a"),
            &[SourceSpanSelection {
                source_id: "doc_space".to_string(),
                max_spans: 10,
            }],
            &[SpanSearchHit {
                span: SpanRecord {
                    text: "Denver is cold.".to_string(),
                    ..space_hit.span
                },
                score: 1.0,
            }],
            &index,
            Some(30),
        )
        .unwrap();
    drop(store);
    std::fs::remove_dir_all(path).unwrap();
    std::fs::remove_dir_all(index_dir).unwrap();
    drop(guard);

    assert_eq!(space_read["span_a"], "I visited [forgotten].");
    assert_eq!(
        tenant_read,
        BTreeMap::from([("span_a".to_string(), "I visited [forgotten].".to_string())])
    );
    assert_eq!(
        space_hit_in_tenant_read.remove(0).span.text,
        "[forgotten] is cold."
    );
}

fn tenant(id: &str) -> MemoryScope {
    MemoryScope {
        tenant_id: Some(id.to_string()),
        ..scope()
    }
}

/// Spans of `scope` with `(id, source id, text)`, each embedded at the same vector.
fn spans_with_text(store: &EvidencedStore, spans: &[(&MemoryScope, &str, &str, &str)]) {
    let records = spans
        .iter()
        .map(|(scope, id, source_id, text)| {
            let mut span = span_record(id, MemoryStatus::Active, Some(10));
            span.scope = (*scope).clone();
            span.source_id = source_id.to_string();
            span.text = text.to_string();
            span.lexical_text = text.to_lowercase();
            (span, vec![1.0, 0.0, 0.0])
        })
        .collect::<Vec<_>>();
    store.append_vector_spans(&records).unwrap();
}

/// The text of each span that a vector read of `read` returns, by span id.
fn read_texts(store: &EvidencedStore, read: &MemoryScope) -> BTreeMap<String, String> {
    store
        .query_spans(read, vec![1.0, 0.0, 0.0], 10, Some(30), None)
        .unwrap()
        .hits
        .into_iter()
        .map(|hit| (hit.span.id, hit.span.text))
        .collect()
}

#[test]
fn forget_of_a_short_value_masks_only_the_spans_of_its_own_tenant_that_share_a_source_id() {
    let guard = crate::TEST_STORE_MUTEX.lock().unwrap();
    let path = temp_dir("forget_short_value_tenant");
    let store = EvidencedStore::create(&path, 3).unwrap();
    let mut claim = make_claim(
        &tenant("tenant_a"),
        "claim_a_city",
        "user",
        "city",
        Some("NY"),
        10,
        (ClaimKind::Fact, ClaimPolarity::Affirmative),
    );
    claim.source_episode_ids = vec!["shared_doc".to_string()];
    store.append_claim(&claim, None).unwrap();
    let forget = by_id(
        &tenant("tenant_a"),
        "forget_a_city",
        CorrectionOperation::Forget,
        &claim.id,
        20,
    );
    store.add_correction(&forget).unwrap();
    spans_with_text(
        &store,
        &[
            (
                &tenant("tenant_a"),
                "span_a",
                "shared_doc",
                "I moved to NY.",
            ),
            (&tenant("tenant_b"), "span_b", "shared_doc", "I visited NY."),
        ],
    );
    let space_read = read_texts(&store, &scope());
    drop(store);
    std::fs::remove_dir_all(path).unwrap();
    drop(guard);

    assert_eq!(
        space_read,
        BTreeMap::from([
            ("span_a".to_string(), "I moved to [forgotten].".to_string()),
            ("span_b".to_string(), "I visited NY.".to_string()),
        ])
    );
}

#[test]
fn purge_strips_the_value_from_a_restored_forget_when_a_later_forget_purges_the_claim() {
    let guard = crate::TEST_STORE_MUTEX.lock().unwrap();
    let path = temp_dir("purge_strips_restored_forget");
    let store = crate::test_store(&path, 3).unwrap();
    let scope = user_scope("user_reforget");
    let said = ingest(&store, &scope, "ep_said", "I live in Quixadaville.", 10);
    let city = ("user", "city", "Quixadaville");
    let claim = cited_claim(&scope, "claim_city", city, 10, &said);
    store.append_claim(&claim, None).unwrap();
    let mut first = by_id(
        &scope,
        "forget_1",
        CorrectionOperation::Forget,
        &claim.id,
        20,
    );
    first.reason = Some("remove Quixadaville".to_string());
    store.add_correction(&first).unwrap();
    for (id, operation, at_ms) in [
        ("restore_1", CorrectionOperation::Restore, 30),
        ("forget_2", CorrectionOperation::Forget, 40),
    ] {
        let mut correction = by_id(&scope, id, operation, &claim.id, at_ms);
        if operation == CorrectionOperation::Forget {
            correction.reason = Some("remove Quixadaville".to_string());
        }
        store.add_correction(&correction).unwrap();
    }
    store.purge_forgotten(&scope, 50).unwrap();
    let rows = rows_with_text(&path, "Quixadaville");
    drop(store);
    std::fs::remove_dir_all(path).unwrap();
    drop(guard);

    assert_eq!(rows, BTreeMap::new());
}

#[test]
fn masking_matches_a_value_that_ends_in_a_final_sigma_before_an_apostrophe_or_a_dot() {
    let values = BTreeSet::from(["ΟΔΥΣΣΕΑΣ".to_lowercase()]);
    assert_eq!(
        crate::store::erasure::mask_values("ΟΔΥΣΣΕΑΣ's cat sleeps.", &values, CutEdges::NONE),
        "[forgotten]'s cat sleeps."
    );
    assert_eq!(
        crate::store::erasure::mask_values("Open ΟΔΥΣΣΕΑΣ.txt now.", &values, CutEdges::NONE),
        "Open [forgotten].txt now."
    );
}

/// The kind and value of each current state record of `scope`.
fn current_states(
    store: &MemoryStore,
    scope: &MemoryScope,
) -> Vec<(StateRecordKind, Option<String>)> {
    store
        .scan_state_records(scope, state_scan(usize::MAX, None))
        .unwrap()
        .into_iter()
        .map(|state| (state.state_kind, state.object_value))
        .collect()
}

fn slot_of(store: &MemoryStore, scope: &MemoryScope, claim_id: &str) -> MemoryId {
    store.claims_by_ids(scope, &[claim_id.to_string()]).unwrap()[0]
        .slot_id
        .clone()
        .unwrap()
}

/// A forget of `target` at `at_ms` whose reason names the forgotten value.
fn forget_naming(
    scope: &MemoryScope,
    id: &str,
    target: &str,
    reason: &str,
    at_ms: i64,
) -> CorrectionRecord {
    let mut correction = by_id(scope, id, CorrectionOperation::Forget, target, at_ms);
    correction.reason = Some(reason.to_string());
    correction
}

#[test]
fn purge_keeps_a_newer_value_current_when_a_later_forget_names_a_replaced_claim() {
    let guard = crate::TEST_STORE_MUTEX.lock().unwrap();
    let path = temp_dir("purge_keeps_newer_value");
    let store = crate::test_store(&path, 3).unwrap();
    let scope = user_scope("user_newer");
    let said = ingest(&store, &scope, "ep_said", "I live in Quixadaville.", 10);
    let city = ("user", "city", "Quixadaville");
    store
        .append_claim(&cited_claim(&scope, "claim_city", city, 10, &said), None)
        .unwrap();
    store
        .add_correction(&by_id(
            &scope,
            "forget_1",
            CorrectionOperation::Forget,
            "claim_city",
            20,
        ))
        .unwrap();
    let moved = ingest(&store, &scope, "ep_moved", "I moved to Paris.", 25);
    let paris = ("user", "city", "Paris");
    store
        .append_claim(&cited_claim(&scope, "claim_paris", paris, 25, &moved), None)
        .unwrap();
    store
        .add_correction(&forget_naming(
            &scope,
            "forget_2",
            "claim_city",
            "remove Quixadaville",
            40,
        ))
        .unwrap();
    let before = current_states(&store, &scope);
    store.purge_forgotten(&scope, 50).unwrap();
    let after = current_states(&store, &scope);
    let rows = rows_with_text(&path, "Quixadaville");
    drop(store);
    std::fs::remove_dir_all(path).unwrap();
    drop(guard);

    let paris = vec![(StateRecordKind::Current, Some("Paris".to_string()))];
    assert_eq!(before, paris);
    assert_eq!(after, paris);
    assert_eq!(rows, BTreeMap::new());
}

#[test]
fn purge_keeps_the_tombstone_when_a_slot_restore_falls_between_two_forgets() {
    let guard = crate::TEST_STORE_MUTEX.lock().unwrap();
    let path = temp_dir("purge_slot_restore_between_forgets");
    let store = crate::test_store(&path, 3).unwrap();
    let scope = user_scope("user_slot_restore");
    let said = ingest(&store, &scope, "ep_said", "I live in Quixadaville.", 10);
    let city = ("user", "city", "Quixadaville");
    store
        .append_claim(&cited_claim(&scope, "claim_city", city, 10, &said), None)
        .unwrap();
    store
        .add_correction(&by_id(
            &scope,
            "forget_1",
            CorrectionOperation::Forget,
            "claim_city",
            20,
        ))
        .unwrap();
    let mut restore = by_id(
        &scope,
        "restore_1",
        CorrectionOperation::Restore,
        "claim_city",
        30,
    );
    restore.target_match = CorrectionTargetMatch::CanonicalSlot;
    restore.target_slot_id = Some(slot_of(&store, &scope, "claim_city"));
    store.add_correction(&restore).unwrap();
    store
        .add_correction(&forget_naming(
            &scope,
            "forget_2",
            "claim_city",
            "remove Quixadaville",
            40,
        ))
        .unwrap();
    let before = current_states(&store, &scope);
    store.purge_forgotten(&scope, 50).unwrap();
    let after = current_states(&store, &scope);
    let rows = rows_with_text(&path, "Quixadaville");
    drop(store);
    std::fs::remove_dir_all(path).unwrap();
    drop(guard);

    let tombstone = vec![(StateRecordKind::Tombstone, None)];
    assert_eq!(before, tombstone);
    assert_eq!(after, tombstone);
    assert_eq!(rows, BTreeMap::new());
}

#[test]
fn second_purge_changes_nothing_after_two_slot_forgets_at_one_time() {
    let guard = crate::TEST_STORE_MUTEX.lock().unwrap();
    let path = temp_dir("purge_two_slot_forgets");
    let store = crate::test_store(&path, 3).unwrap();
    let scope = user_scope("user_two_slot_forgets");
    let said = ingest(&store, &scope, "ep_said", "I live in Quixadaville.", 10);
    let city = ("user", "city", "Quixadaville");
    store
        .append_claim(&cited_claim(&scope, "claim_city", city, 10, &said), None)
        .unwrap();
    let slot_id = slot_of(&store, &scope, "claim_city");
    for id in ["forget_a", "forget_b"] {
        let mut correction = by_id(&scope, id, CorrectionOperation::Forget, "claim_city", 20);
        correction.target_match = CorrectionTargetMatch::CanonicalSlot;
        correction.target_slot_id = Some(slot_id.clone());
        store.add_correction(&correction).unwrap();
    }
    store.purge_forgotten(&scope, 50).unwrap();
    let second = store.purge_forgotten(&scope, 50).unwrap();
    let after = current_states(&store, &scope);
    drop(store);
    std::fs::remove_dir_all(path).unwrap();
    drop(guard);

    assert_eq!(second, crate::store::erasure::PurgeReport::default());
    assert_eq!(after, vec![(StateRecordKind::Tombstone, None)]);
}

#[test]
fn purge_strips_the_value_from_a_later_forget_of_a_claim_it_deletes() {
    let guard = crate::TEST_STORE_MUTEX.lock().unwrap();
    let path = temp_dir("purge_strips_later_forget");
    let store = crate::test_store(&path, 3).unwrap();
    let scope = user_scope("user_later_forget");
    let said = ingest(&store, &scope, "ep_said", "I live in Quixadaville.", 10);
    let city = ("user", "city", "Quixadaville");
    store
        .append_claim(&cited_claim(&scope, "claim_city", city, 10, &said), None)
        .unwrap();
    store
        .add_correction(&by_id(
            &scope,
            "forget_1",
            CorrectionOperation::Forget,
            "claim_city",
            20,
        ))
        .unwrap();
    store
        .add_correction(&forget_naming(
            &scope,
            "forget_2",
            "claim_city",
            "remove Quixadaville",
            60,
        ))
        .unwrap();
    store.purge_forgotten(&scope, 50).unwrap();
    store.purge_forgotten(&scope, 100).unwrap();
    let after = current_states(&store, &scope);
    let rows = rows_with_text(&path, "Quixadaville");
    drop(store);
    std::fs::remove_dir_all(path).unwrap();
    drop(guard);

    assert_eq!(after, vec![(StateRecordKind::Tombstone, None)]);
    assert_eq!(rows, BTreeMap::new());
}

#[test]
fn purge_strips_the_value_from_a_restored_forget_of_a_derived_claim_it_deletes() {
    let guard = crate::TEST_STORE_MUTEX.lock().unwrap();
    let path = temp_dir("purge_strips_derived_forget");
    let store = crate::test_store(&path, 3).unwrap();
    let scope = user_scope("user_derived_forget");
    let rule_evidence = ingest(&store, &scope, "ep_rule", "Regions follow the city.", 5);
    let mut write = batch(&scope, 5);
    write.rules = vec![city_rule(&scope, "rule_region", &rule_evidence)];
    store.apply_state_mutation_batch(write).unwrap();
    let said = ingest(&store, &scope, "ep_said", "I live in Quixadaville.", 10);
    let city = ("user", "city", "Quixadaville");
    store
        .append_claim(&cited_claim(&scope, "claim_city", city, 10, &said), None)
        .unwrap();
    let derived = store
        .scan_claims(&scope, usize::MAX, None)
        .unwrap()
        .into_iter()
        .find(|claim| claim.predicate.as_deref() == Some("region"))
        .expect("the rule derives a region claim")
        .id;
    store
        .add_correction(&forget_naming(
            &scope,
            "forget_region",
            &derived,
            "remove Quixadaville region",
            20,
        ))
        .unwrap();
    store
        .add_correction(&by_id(
            &scope,
            "restore_region",
            CorrectionOperation::Restore,
            &derived,
            30,
        ))
        .unwrap();
    store
        .add_correction(&by_id(
            &scope,
            "forget_city",
            CorrectionOperation::Forget,
            "claim_city",
            40,
        ))
        .unwrap();
    store.purge_forgotten(&scope, 50).unwrap();
    let rows = rows_with_text(&path, "Quixadaville");
    drop(store);
    std::fs::remove_dir_all(path).unwrap();
    drop(guard);

    assert_eq!(rows, BTreeMap::new());
}

#[test]
fn purge_keeps_the_other_targets_of_a_later_forget_until_that_forget_is_purged() {
    let guard = crate::TEST_STORE_MUTEX.lock().unwrap();
    let path = temp_dir("purge_later_forget_other_targets");
    let store = crate::test_store(&path, 3).unwrap();
    let scope = user_scope("user_later_forget_others");
    let lived = ingest(&store, &scope, "ep_lived", "I lived in Lima.", 5);
    let said = ingest(&store, &scope, "ep_said", "I live in Quixadaville.", 10);
    store
        .append_claim(
            &cited_claim(&scope, "claim_lima", ("user", "city", "Lima"), 5, &lived),
            None,
        )
        .unwrap();
    let city = ("user", "city", "Quixadaville");
    store
        .append_claim(&cited_claim(&scope, "claim_city", city, 10, &said), None)
        .unwrap();
    store
        .add_correction(&by_id(
            &scope,
            "forget_1",
            CorrectionOperation::Forget,
            "claim_city",
            20,
        ))
        .unwrap();
    let mut later = forget_naming(&scope, "forget_2", "claim_city", "remove Quixadaville", 60);
    later.target_ids.push("claim_lima".to_string());
    later.target_selector = Some("Quixadaville".to_string());
    store.add_correction(&later).unwrap();
    store.purge_forgotten(&scope, 50).unwrap();
    let first = (
        rows_with_text(&path, "Quixadaville"),
        rows_with_text(&path, "Lima").contains_key("memory_claims"),
        current_states(&store, &scope),
    );
    store.purge_forgotten(&scope, 100).unwrap();
    let second = (
        rows_with_text(&path, "Lima"),
        current_states(&store, &scope),
    );
    let third = store.purge_forgotten(&scope, 100).unwrap();
    drop(store);
    std::fs::remove_dir_all(path).unwrap();
    drop(guard);

    let tombstone = vec![(StateRecordKind::Tombstone, None)];
    assert_eq!(first, (BTreeMap::new(), true, tombstone.clone()));
    assert_eq!(second, (BTreeMap::new(), tombstone));
    assert_eq!(third, crate::store::erasure::PurgeReport::default());
}

/// Writes "Lima" at 5 and "Quixadaville" at 10 to the city slot, each cited by its own episode.
fn lima_then_quixadaville(store: &MemoryStore, scope: &MemoryScope) -> MemoryId {
    let lived = ingest(store, scope, "ep_lived", "I lived in Lima.", 5);
    let said = ingest(store, scope, "ep_said", "I live in Quixadaville.", 10);
    let lima = ("user", "city", "Lima");
    store
        .append_claim(&cited_claim(scope, "claim_lima", lima, 5, &lived), None)
        .unwrap();
    let city = ("user", "city", "Quixadaville");
    store
        .append_claim(&cited_claim(scope, "claim_city", city, 10, &said), None)
        .unwrap();
    store
        .add_correction(&by_id(
            scope,
            "forget_1",
            CorrectionOperation::Forget,
            "claim_city",
            20,
        ))
        .unwrap();
    slot_of(store, scope, "claim_city")
}

#[test]
fn purge_keeps_a_later_slot_forget_masking_the_values_it_still_hides() {
    let guard = crate::TEST_STORE_MUTEX.lock().unwrap();
    let path = temp_dir("purge_later_slot_forget_masks");
    let store = crate::test_store(&path, 3).unwrap();
    let scope = user_scope("user_later_slot_forget");
    let slot_id = lima_then_quixadaville(&store, &scope);
    let mut later = forget(&scope, "forget_2", "where I live", 60);
    later.target_match = CorrectionTargetMatch::CanonicalSlot;
    later.target_slot_id = Some(slot_id);
    later.target_ids = Vec::new();
    store.add_correction(&later).unwrap();
    let before = searched_texts(&store, &scope, &["lived"]);
    store.purge_forgotten(&scope, 50).unwrap();
    let after = searched_texts(&store, &scope, &["lived"]);
    drop(store);
    std::fs::remove_dir_all(path).unwrap();
    drop(guard);

    let masked = vec!["I lived in [forgotten].".to_string()];
    assert_eq!(before, masked);
    assert_eq!(after, masked);
}

#[test]
fn purge_writes_no_marker_for_a_forget_that_takes_effect_later() {
    let guard = crate::TEST_STORE_MUTEX.lock().unwrap();
    let path = temp_dir("purge_no_future_marker");
    let store = crate::test_store(&path, 3).unwrap();
    let scope = user_scope("user_no_future_marker");
    let said = ingest(&store, &scope, "ep_said", "I live in Quixadaville.", 10);
    let city = ("user", "city", "Quixadaville");
    store
        .append_claim(&cited_claim(&scope, "claim_city", city, 10, &said), None)
        .unwrap();
    store
        .add_correction(&by_id(
            &scope,
            "forget_1",
            CorrectionOperation::Forget,
            "claim_city",
            20,
        ))
        .unwrap();
    store
        .add_correction(&forget_naming(
            &scope,
            "forget_2",
            "claim_city",
            "remove Quixadaville",
            60,
        ))
        .unwrap();
    store.purge_forgotten(&scope, 50).unwrap();
    let moved = ingest(&store, &scope, "ep_moved", "I moved to Paris.", 55);
    let paris = ("user", "city", "Paris");
    store
        .append_claim(&cited_claim(&scope, "claim_paris", paris, 55, &moved), None)
        .unwrap();
    let after = current_states(&store, &scope);
    drop(store);
    std::fs::remove_dir_all(path).unwrap();
    drop(guard);

    assert_eq!(
        after,
        vec![(StateRecordKind::Current, Some("Paris".to_string()))]
    );
}

#[test]
fn a_second_purge_of_one_forget_keeps_the_marker_of_the_first() {
    let guard = crate::TEST_STORE_MUTEX.lock().unwrap();
    let path = temp_dir("purge_keeps_first_marker");
    let store = crate::test_store(&path, 3).unwrap();
    let scope = user_scope("user_first_marker");
    let lived = ingest(&store, &scope, "ep_lived", "I lived in Lima.", 5);
    let said = ingest(&store, &scope, "ep_said", "I live in Quixadaville.", 10);
    let lima = ("user", "city", "Lima");
    store
        .append_claim(&cited_claim(&scope, "claim_lima", lima, 5, &lived), None)
        .unwrap();
    let city = ("user", "city", "Quixadaville");
    store
        .append_claim(&cited_claim(&scope, "claim_city", city, 10, &said), None)
        .unwrap();
    let mut first = by_id(
        &scope,
        "forget_lima",
        CorrectionOperation::Forget,
        "claim_city",
        20,
    );
    first.target_ids.push("claim_lima".to_string());
    store.add_correction(&first).unwrap();
    store
        .add_correction(&by_id(
            &scope,
            "restore_lima",
            CorrectionOperation::Restore,
            "claim_lima",
            30,
        ))
        .unwrap();
    store.purge_forgotten(&scope, 50).unwrap();
    store
        .add_correction(&by_id(
            &scope,
            "forget_2",
            CorrectionOperation::Forget,
            "claim_lima",
            60,
        ))
        .unwrap();
    store.purge_forgotten(&scope, 100).unwrap();
    // The marker of the first purge stays a tombstone, so no valueless claim is current at 40.
    let at_40 = store
        .scan_current_claims(&scope, usize::MAX, Some(40))
        .unwrap()
        .into_iter()
        .map(|claim| (claim.status, claim.object_value))
        .collect::<Vec<_>>();
    let third = store.purge_forgotten(&scope, 100).unwrap();
    drop(store);
    std::fs::remove_dir_all(path).unwrap();
    drop(guard);

    assert_eq!(at_40, vec![(MemoryStatus::Tombstoned, None)]);
    assert_eq!(third, crate::store::erasure::PurgeReport::default());
}

#[test]
fn purge_clears_the_new_value_of_a_later_forget_that_keeps_other_targets() {
    let guard = crate::TEST_STORE_MUTEX.lock().unwrap();
    let path = temp_dir("purge_clears_new_value");
    let store = crate::test_store(&path, 3).unwrap();
    let scope = user_scope("user_new_value");
    lima_then_quixadaville(&store, &scope);
    let mut later = by_id(
        &scope,
        "forget_2",
        CorrectionOperation::Forget,
        "claim_city",
        60,
    );
    later.target_ids.push("claim_lima".to_string());
    later.new_value = Some("Quixadaville".to_string());
    store.add_correction(&later).unwrap();
    store.purge_forgotten(&scope, 50).unwrap();
    let rows = rows_with_text(&path, "Quixadaville");
    drop(store);
    std::fs::remove_dir_all(path).unwrap();
    drop(guard);

    assert_eq!(rows, BTreeMap::new());
}

#[test]
fn purge_keeps_the_tombstone_of_a_selector_forget_that_keeps_a_restored_claim() {
    let guard = crate::TEST_STORE_MUTEX.lock().unwrap();
    let path = temp_dir("purge_selector_forget_marker");
    let store = crate::test_store(&path, 3).unwrap();
    let scope = user_scope("user_selector_marker");
    let old = ingest(&store, &scope, "ep_old", "My city was Oldtown.", 5);
    store
        .append_claim(
            &cited_claim(&scope, "claim_old", ("user", "city", "Oldtown"), 5, &old),
            None,
        )
        .unwrap();
    // The selector names no stored claim yet, so the forget keeps no claim ids.
    let mut by_selector = forget(&scope, "forget_secret", "secret", 40);
    by_selector.target_slot_id = Some(slot_of(&store, &scope, "claim_old"));
    store.add_correction(&by_selector).unwrap();
    let said = ingest(&store, &scope, "ep_said", "secret_a and secret_b", 10);
    store
        .append_claim(
            &cited_claim(&scope, "claim_a", ("user", "city", "secret_a"), 10, &said),
            None,
        )
        .unwrap();
    store
        .append_claim(
            &cited_claim(&scope, "claim_b", ("user", "note", "secret_b"), 15, &said),
            None,
        )
        .unwrap();
    store
        .add_correction(&by_id(
            &scope,
            "restore_b",
            CorrectionOperation::Restore,
            "claim_b",
            45,
        ))
        .unwrap();
    let city = |store: &MemoryStore| {
        store
            .scan_state_records(&scope, state_scan(usize::MAX, None))
            .unwrap()
            .into_iter()
            .filter(|state| state.predicate.as_deref() == Some("city"))
            .map(|state| (state.state_kind, state.object_value))
            .collect::<Vec<_>>()
    };
    // The claims came after the forget, so a rebuild projects the forget onto them.
    store.refresh_state_projection(&scope, None).unwrap();
    let before = city(&store);
    store.purge_forgotten(&scope, 50).unwrap();
    let after = city(&store);
    drop(store);
    std::fs::remove_dir_all(path).unwrap();
    drop(guard);

    let tombstone = vec![(StateRecordKind::Tombstone, None)];
    assert_eq!(before, tombstone);
    assert_eq!(after, tombstone);
}

#[test]
fn a_second_purge_of_a_selector_forget_keeps_the_markers_of_the_first() {
    let guard = crate::TEST_STORE_MUTEX.lock().unwrap();
    let path = temp_dir("purge_selector_forget_twice");
    let store = crate::test_store(&path, 3).unwrap();
    let scope = user_scope("user_selector_twice");
    let old = ingest(&store, &scope, "ep_old", "Oldtown and Olddog.", 5);
    for (id, predicate, value) in [
        ("claim_old", "city", "Oldtown"),
        ("claim_dog", "pet", "Olddog"),
    ] {
        store
            .append_claim(
                &cited_claim(&scope, id, ("user", predicate, value), 5, &old),
                None,
            )
            .unwrap();
    }
    // The selector names no stored claim yet, so the forget keeps no claim ids.
    let mut by_selector = forget(&scope, "forget_secret", "secret", 40);
    by_selector.target_slot_id = Some(slot_of(&store, &scope, "claim_old"));
    store.add_correction(&by_selector).unwrap();
    let said = ingest(&store, &scope, "ep_said", "secret_a and secret_b", 10);
    for (id, predicate, value, at_ms) in [
        ("claim_a", "city", "secret_a", 10),
        ("claim_b", "note", "secret_b", 15),
    ] {
        store
            .append_claim(
                &cited_claim(&scope, id, ("user", predicate, value), at_ms, &said),
                None,
            )
            .unwrap();
    }
    store
        .add_correction(&by_id(
            &scope,
            "restore_b",
            CorrectionOperation::Restore,
            "claim_b",
            45,
        ))
        .unwrap();
    store.purge_forgotten(&scope, 50).unwrap();
    let later = ingest(&store, &scope, "ep_later", "secret_c", 12);
    store
        .append_claim(
            &cited_claim(&scope, "claim_c", ("user", "pet", "secret_c"), 12, &later),
            None,
        )
        .unwrap();
    store.purge_forgotten(&scope, 100).unwrap();
    // The claims came after the forget, so a rebuild projects the forget onto them.
    store.refresh_state_projection(&scope, None).unwrap();
    let mut states = store
        .scan_state_records(&scope, state_scan(usize::MAX, None))
        .unwrap()
        .into_iter()
        .filter(|state| matches!(state.predicate.as_deref(), Some("city" | "pet")))
        .map(|state| (state.predicate, state.state_kind, state.object_value))
        .collect::<Vec<_>>();
    states.sort_by(|a, b| a.0.cmp(&b.0));
    let third = store.purge_forgotten(&scope, 100).unwrap();
    drop(store);
    std::fs::remove_dir_all(path).unwrap();
    drop(guard);

    let tombstone = |predicate: &str| {
        (
            Some(predicate.to_string()),
            StateRecordKind::Tombstone,
            None,
        )
    };
    assert_eq!(states, vec![tombstone("city"), tombstone("pet")]);
    assert_eq!(third, crate::store::erasure::PurgeReport::default());
}

#[test]
fn purge_keeps_the_tombstone_of_a_selector_forget_whose_window_ends_before_it() {
    let guard = crate::TEST_STORE_MUTEX.lock().unwrap();
    let path = temp_dir("purge_selector_forget_window");
    let store = crate::test_store(&path, 3).unwrap();
    let scope = user_scope("user_selector_window");
    let old = ingest(&store, &scope, "ep_old", "My city was Oldtown.", 5);
    store
        .append_claim(
            &cited_claim(&scope, "claim_old", ("user", "city", "Oldtown"), 5, &old),
            None,
        )
        .unwrap();
    let mut by_selector = forget(&scope, "forget_secret", "secret", 40);
    by_selector.target_slot_id = Some(slot_of(&store, &scope, "claim_old"));
    by_selector.applies_valid_to_ms = Some(30);
    store.add_correction(&by_selector).unwrap();
    let said = ingest(&store, &scope, "ep_said", "secret_a and secret_b", 10);
    for (id, predicate, value, at_ms) in [
        ("claim_a", "city", "secret_a", 10),
        ("claim_b", "note", "secret_b", 15),
    ] {
        store
            .append_claim(
                &cited_claim(&scope, id, ("user", predicate, value), at_ms, &said),
                None,
            )
            .unwrap();
    }
    store
        .add_correction(&by_id(
            &scope,
            "restore_b",
            CorrectionOperation::Restore,
            "claim_b",
            45,
        ))
        .unwrap();
    let city = |store: &MemoryStore| {
        store
            .scan_state_records(&scope, state_scan(usize::MAX, None))
            .unwrap()
            .into_iter()
            .filter(|state| state.predicate.as_deref() == Some("city"))
            .map(|state| (state.state_kind, state.object_value))
            .collect::<Vec<_>>()
    };
    // The claims came after the forget, so a rebuild projects the forget onto them.
    store.refresh_state_projection(&scope, None).unwrap();
    let before = city(&store);
    store.purge_forgotten(&scope, 50).unwrap();
    let after = city(&store);
    drop(store);
    std::fs::remove_dir_all(path).unwrap();
    drop(guard);

    let tombstone = vec![(StateRecordKind::Tombstone, None)];
    assert_eq!(before, tombstone);
    assert_eq!(after, tombstone);
}

#[test]
fn purge_keeps_the_tombstone_of_a_forget_whose_window_ends_before_it() {
    let guard = crate::TEST_STORE_MUTEX.lock().unwrap();
    let path = temp_dir("purge_forget_window");
    let store = crate::test_store(&path, 3).unwrap();
    let scope = user_scope("user_forget_window");
    let said = ingest(&store, &scope, "ep_said", "I live in Quixadaville.", 10);
    let city = ("user", "city", "Quixadaville");
    store
        .append_claim(&cited_claim(&scope, "claim_city", city, 10, &said), None)
        .unwrap();
    let mut windowed = by_id(
        &scope,
        "forget_1",
        CorrectionOperation::Forget,
        "claim_city",
        20,
    );
    windowed.applies_valid_to_ms = Some(15);
    store.add_correction(&windowed).unwrap();
    let before = current_states(&store, &scope);
    store.purge_forgotten(&scope, 50).unwrap();
    let after = current_states(&store, &scope);
    drop(store);
    std::fs::remove_dir_all(path).unwrap();
    drop(guard);

    let tombstone = vec![(StateRecordKind::Tombstone, None)];
    assert_eq!(before, tombstone);
    assert_eq!(after, tombstone);
}

#[test]
fn purge_keeps_the_tombstone_of_a_forget_with_ids_whose_window_ends_before_it() {
    let guard = crate::TEST_STORE_MUTEX.lock().unwrap();
    let path = temp_dir("purge_forget_ids_window");
    let store = crate::test_store(&path, 3).unwrap();
    let scope = user_scope("user_forget_ids_window");
    let lived = ingest(&store, &scope, "ep_lived", "I lived in Lima.", 5);
    let said = ingest(&store, &scope, "ep_said", "I live in Quixadaville.", 10);
    let lima = ("user", "city", "Lima");
    store
        .append_claim(&cited_claim(&scope, "claim_lima", lima, 5, &lived), None)
        .unwrap();
    let city = ("user", "city", "Quixadaville");
    store
        .append_claim(&cited_claim(&scope, "claim_city", city, 10, &said), None)
        .unwrap();
    let mut windowed = by_id(
        &scope,
        "forget_1",
        CorrectionOperation::Forget,
        "claim_city",
        20,
    );
    windowed.target_ids.push("claim_lima".to_string());
    windowed.applies_valid_to_ms = Some(15);
    store.add_correction(&windowed).unwrap();
    store
        .add_correction(&by_id(
            &scope,
            "restore_lima",
            CorrectionOperation::Restore,
            "claim_lima",
            30,
        ))
        .unwrap();
    store.purge_forgotten(&scope, 50).unwrap();
    // The forget holds from 20 and the restore from 30, so no claim is current at 25.
    let at_25 = store
        .scan_current_claims(&scope, usize::MAX, Some(25))
        .unwrap()
        .into_iter()
        .map(|claim| (claim.status, claim.object_value))
        .collect::<Vec<_>>();
    drop(store);
    std::fs::remove_dir_all(path).unwrap();
    drop(guard);

    assert!(
        at_25
            .iter()
            .all(|(status, _)| *status != MemoryStatus::Active),
        "{at_25:?}"
    );
}

#[test]
fn purge_orders_the_marker_forget_right_after_its_forget() {
    let guard = crate::TEST_STORE_MUTEX.lock().unwrap();
    let path = temp_dir("purge_marker_forget_order");
    let store = crate::test_store(&path, 3).unwrap();
    let scope = user_scope("user_marker_forget_order");
    let lived = ingest(&store, &scope, "ep_lived", "I lived in Lima.", 5);
    let said = ingest(&store, &scope, "ep_said", "I live in Quixadaville.", 10);
    let lima = ("user", "city", "Lima");
    store
        .append_claim(&cited_claim(&scope, "claim_lima", lima, 5, &lived), None)
        .unwrap();
    let city = ("user", "city", "Quixadaville");
    store
        .append_claim(&cited_claim(&scope, "claim_z", city, 10, &said), None)
        .unwrap();
    let mut slot_restore = by_id(
        &scope,
        "restore_1",
        CorrectionOperation::Restore,
        "claim_lima",
        20,
    );
    slot_restore.target_match = CorrectionTargetMatch::CanonicalSlot;
    slot_restore.target_slot_id = Some(slot_of(&store, &scope, "claim_lima"));
    store.add_correction(&slot_restore).unwrap();
    let mut windowed = by_id(
        &scope,
        "z_forget",
        CorrectionOperation::Forget,
        "claim_lima",
        20,
    );
    windowed.target_ids.push("claim_z".to_string());
    windowed.applies_valid_to_ms = Some(15);
    store.add_correction(&windowed).unwrap();
    store
        .add_correction(&by_id(
            &scope,
            "restore_lima",
            CorrectionOperation::Restore,
            "claim_lima",
            30,
        ))
        .unwrap();
    let active_at_25 = |store: &MemoryStore| {
        store
            .scan_current_claims(&scope, usize::MAX, Some(25))
            .unwrap()
            .into_iter()
            .filter(|claim| claim.status == MemoryStatus::Active)
            .map(|claim| claim.object_value)
            .collect::<Vec<_>>()
    };
    let before = active_at_25(&store);
    store.purge_forgotten(&scope, 50).unwrap();
    let after = active_at_25(&store);
    drop(store);
    std::fs::remove_dir_all(path).unwrap();
    drop(guard);

    assert_eq!(before, Vec::<Option<String>>::new());
    assert_eq!(after, Vec::<Option<String>>::new());
}

#[test]
fn a_purge_that_renames_a_forget_keeps_no_value_in_its_marker_forget() {
    let guard = crate::TEST_STORE_MUTEX.lock().unwrap();
    let path = temp_dir("purge_renamed_marker_forget");
    let store = crate::test_store(&path, 3).unwrap();
    let scope = user_scope("user_renamed_marker_forget");
    let was = ingest(&store, &scope, "ep_was", "I lived in Oslo.", 5);
    let is = ingest(&store, &scope, "ep_is", "I live in Lima.", 10);
    store
        .append_claim(
            &cited_claim(&scope, "claim_earlier", ("user", "city", "Oslo"), 5, &was),
            None,
        )
        .unwrap();
    store
        .append_claim(
            &cited_claim(&scope, "claim_lima", ("user", "city", "Lima"), 10, &is),
            None,
        )
        .unwrap();
    let mut windowed = by_id(
        &scope,
        "forget_oslo",
        CorrectionOperation::Forget,
        "claim_lima",
        20,
    );
    windowed.target_ids.push("claim_earlier".to_string());
    windowed.applies_valid_to_ms = Some(15);
    store.add_correction(&windowed).unwrap();
    store
        .add_correction(&by_id(
            &scope,
            "restore_1",
            CorrectionOperation::Restore,
            "claim_earlier",
            30,
        ))
        .unwrap();
    store.purge_forgotten(&scope, 35).unwrap();
    store
        .add_correction(&by_id(
            &scope,
            "forget_2",
            CorrectionOperation::Forget,
            "claim_earlier",
            40,
        ))
        .unwrap();
    store.purge_forgotten(&scope, 50).unwrap();
    let rows = rows_with_text(&path, "oslo");
    let active = store
        .scan_current_claims(&scope, usize::MAX, None)
        .unwrap()
        .into_iter()
        .filter(|claim| claim.status == MemoryStatus::Active)
        .collect::<Vec<_>>();
    drop(store);
    std::fs::remove_dir_all(path).unwrap();
    drop(guard);

    assert_eq!(rows, BTreeMap::new());
    assert!(active.is_empty(), "{active:?}");
}

#[test]
fn a_correction_at_the_same_time_keeps_its_order_after_the_marker_forget() {
    let guard = crate::TEST_STORE_MUTEX.lock().unwrap();
    let path = temp_dir("purge_marker_forget_same_time");
    let store = crate::test_store(&path, 3).unwrap();
    let scope = user_scope("user_marker_forget_same_time");
    let old = ingest(&store, &scope, "ep_old", "My city was Oldtown.", 5);
    store
        .append_claim(
            &cited_claim(&scope, "claim_old", ("user", "city", "Oldtown"), 5, &old),
            None,
        )
        .unwrap();
    let slot_id = slot_of(&store, &scope, "claim_old");
    // The selector names no stored claim yet, so the forget keeps no claim ids.
    let mut by_selector = forget(&scope, "c", "secret", 20);
    by_selector.target_slot_id = Some(slot_id.clone());
    store.add_correction(&by_selector).unwrap();
    let said = ingest(&store, &scope, "ep_said", "secret_a and secret_b", 10);
    for (id, predicate, value, at_ms) in [
        ("claim_a", "city", "secret_a", 10),
        ("claim_b", "note", "secret_b", 15),
    ] {
        store
            .append_claim(
                &cited_claim(&scope, id, ("user", predicate, value), at_ms, &said),
                None,
            )
            .unwrap();
    }
    let mut stale = by_id(&scope, "c_2", CorrectionOperation::MarkStale, "claim_a", 20);
    stale.target_match = CorrectionTargetMatch::CanonicalSlot;
    stale.target_slot_id = Some(slot_id);
    store.add_correction(&stale).unwrap();
    store
        .add_correction(&by_id(
            &scope,
            "restore_b",
            CorrectionOperation::Restore,
            "claim_b",
            30,
        ))
        .unwrap();
    let city_at_25 = |store: &MemoryStore| {
        store
            .scan_current_claims(&scope, usize::MAX, Some(25))
            .unwrap()
            .into_iter()
            .filter(|claim| claim.predicate.as_deref() == Some("city"))
            .map(|claim| claim.status)
            .collect::<Vec<_>>()
    };
    let before = city_at_25(&store);
    store.purge_forgotten(&scope, 50).unwrap();
    let after = city_at_25(&store);
    drop(store);
    std::fs::remove_dir_all(path).unwrap();
    drop(guard);

    assert_eq!(before, vec![MemoryStatus::Superseded]);
    assert_eq!(after, before);
}

#[test]
fn a_caller_forget_named_like_a_marker_forget_keeps_no_value_after_a_purge() {
    let guard = crate::TEST_STORE_MUTEX.lock().unwrap();
    let path = temp_dir("purge_caller_markers_id");
    let store = crate::test_store(&path, 3).unwrap();
    let scope = user_scope("user_caller_markers_id");
    let said = ingest(&store, &scope, "ep1", "I live in Oslo.", 10);
    let city = ("user", "city", "Oslo");
    store
        .append_claim(&cited_claim(&scope, "claim_oslo", city, 10, &said), None)
        .unwrap();
    store
        .add_correction(&by_id(
            &scope,
            "forget_oslo",
            CorrectionOperation::Forget,
            "claim_oslo",
            20,
        ))
        .unwrap();
    let caller = forget_naming(
        &scope,
        "forget_oslo_markers",
        "claim_oslo",
        "remove Oslo",
        25,
    );
    // A store may refuse the id; either way no row keeps the value after the purge.
    let _ = store.add_correction(&caller);
    store.purge_forgotten(&scope, 50).unwrap();
    let rows = rows_with_text(&path, "oslo");
    drop(store);
    std::fs::remove_dir_all(path).unwrap();
    drop(guard);

    assert_eq!(rows, BTreeMap::new());
}

#[test]
fn a_caller_forget_named_like_a_marker_forget_keeps_its_order() {
    let guard = crate::TEST_STORE_MUTEX.lock().unwrap();
    let path = temp_dir("caller_markers_id_order");
    let store = crate::test_store(&path, 3).unwrap();
    let scope = user_scope("user_caller_markers_order");
    let said = ingest(&store, &scope, "ep1", "I live in Quixadaville.", 10);
    let city = ("user", "city", "Quixadaville");
    store
        .append_claim(&cited_claim(&scope, "claim_city", city, 10, &said), None)
        .unwrap();
    store
        .add_correction(&by_id(
            &scope,
            "a_1",
            CorrectionOperation::Restore,
            "claim_city",
            20,
        ))
        .unwrap();
    let written = store
        .add_correction(&by_id(
            &scope,
            "a_markers",
            CorrectionOperation::Forget,
            "claim_city",
            20,
        ))
        .is_ok();
    let statuses = store
        .scan_current_claims(&scope, usize::MAX, None)
        .unwrap()
        .into_iter()
        .map(|claim| claim.status)
        .collect::<Vec<_>>();
    drop(store);
    std::fs::remove_dir_all(path).unwrap();
    drop(guard);

    // At one time, corrections take effect in id order, so the forget comes after the restore.
    if written {
        assert_eq!(statuses, vec![MemoryStatus::Tombstoned]);
    }
}

#[test]
fn a_correction_id_with_the_marker_forget_suffix_is_refused() {
    let guard = crate::TEST_STORE_MUTEX.lock().unwrap();
    let path = temp_dir("marker_suffix_refused");
    let store = crate::test_store(&path, 3).unwrap();
    let scope = user_scope("user_marker_suffix");
    let said = ingest(&store, &scope, "ep1", "I live in Quixadaville.", 10);
    let city = ("user", "city", "Quixadaville");
    store
        .append_claim(&cited_claim(&scope, "claim_city", city, 10, &said), None)
        .unwrap();
    let mut correction = by_id(
        &scope,
        "x_markers",
        CorrectionOperation::Retract,
        "claim_city",
        20,
    );
    let single = store.add_correction(&correction).map_err(|e| e.code());
    correction.source_span_ids = said.spans.iter().map(|span| span.id.clone()).collect();
    correction.source_episode_ids = vec![said.episode.id.clone()];
    let mut write = batch(&scope, 20);
    write.corrections = vec![correction];
    let batched = store
        .apply_state_mutation_batch(write)
        .map(drop)
        .map_err(|e| e.code());
    drop(store);
    std::fs::remove_dir_all(path).unwrap();
    drop(guard);

    let refused = Err(finch_types::StatusCode::InvalidArgument);
    assert_eq!(single, refused);
    assert_eq!(batched, refused);
}

#[test]
fn purge_strips_a_deleted_value_from_the_reason_of_a_forget_of_another_claim() {
    // Each forget names one purged claim, and the reason of the second names the other value.
    let guard = crate::TEST_STORE_MUTEX.lock().unwrap();
    let path = temp_dir("purge_strips_value_of_another_forget");
    let store = crate::test_store(&path, 3).unwrap();
    let scope = user_scope("user_reason");
    let city_ep = ingest(&store, &scope, "ep_city", "I live in Quixadaville.", 10);
    let food_ep = ingest(&store, &scope, "ep_food", "I like sushi a lot.", 11);
    let city = cited_claim(
        &scope,
        "claim_city",
        ("user", "city", "Quixadaville"),
        10,
        &city_ep,
    );
    let food = cited_claim(
        &scope,
        "claim_food",
        ("user", "food", "sushi"),
        11,
        &food_ep,
    );
    store.append_claim(&city, None).unwrap();
    store.append_claim(&food, None).unwrap();
    let reason = "forget the food I ate in Quixadaville";
    for correction in [
        forget_naming(&scope, "forget_city", "claim_city", "forget my city", 20),
        forget_naming(&scope, "forget_food", "claim_food", reason, 21),
    ] {
        store.add_correction(&correction).unwrap();
    }
    let report = store.purge_forgotten(&scope, i64::MAX).unwrap();
    let rows = rows_with_text(&path, "Quixadaville");
    drop(store);
    std::fs::remove_dir_all(path).unwrap();
    drop(guard);

    assert_eq!(
        report.deleted_rows.get(CLAIMS_COLLECTION),
        Some(&2),
        "setup: {report:?}"
    );
    assert_eq!(rows, BTreeMap::new());
}

#[test]
fn purge_of_a_slot_forget_with_a_selector_keeps_the_set_members_it_does_not_hide() {
    let guard = crate::TEST_STORE_MUTEX.lock().unwrap();
    let path = temp_dir("purge_slot_selector_keeps_members");
    let store = crate::test_store(&path, 3).unwrap();
    let scope = user_scope("user_slot_selector");
    let said = ingest(
        &store,
        &scope,
        "ep_said",
        "I like Marlo's Kitchen and Marrow House.",
        10,
    );
    for (id, value, at_ms) in [
        ("claim_marlo", "Marlo's Kitchen", 10),
        ("claim_marrow", "Marrow House", 11),
    ] {
        let mut claim = cited_claim(
            &scope,
            id,
            ("user", "liked restaurant", value),
            at_ms,
            &said,
        );
        claim.claim_kind = ClaimKind::Preference;
        store.append_claim(&claim, None).unwrap();
    }
    let mut correction = forget(&scope, "forget_marlo", "Marlo's Kitchen", 20);
    correction.reason = None;
    correction.target_match = CorrectionTargetMatch::CanonicalSlot;
    correction.target_slot_id = Some(slot_of(&store, &scope, "claim_marlo"));
    store.add_correction(&correction).unwrap();
    let liked = |store: &MemoryStore| {
        store
            .keyword_search_spans(&scope, "like", 10, 1000, None)
            .unwrap()
            .into_iter()
            .map(|hit| hit.span.text)
            .collect::<Vec<_>>()
    };
    let before = liked(&store);
    let report = store.purge_forgotten(&scope, i64::MAX).unwrap();
    let after = liked(&store);
    let marrow = store
        .claims_by_ids(&scope, &["claim_marrow".to_string()])
        .unwrap()
        .len();
    drop(store);
    std::fs::remove_dir_all(path).unwrap();
    drop(guard);

    let shown = vec!["I like [forgotten] and Marrow House.".to_string()];
    assert_eq!(
        before, shown,
        "setup: the forget hides only Marlo's Kitchen"
    );
    assert_eq!((marrow, after), (1, shown), "{report:?}");
}

#[test]
fn forget_and_purge_mask_the_piece_of_a_value_that_a_span_end_cuts() {
    let guard = crate::TEST_STORE_MUTEX.lock().unwrap();
    let path = temp_dir("forget_cut_value");
    let store = crate::test_store(&path, 3).unwrap();
    let scope = user_scope("user_cut");
    // 199 words of 6 chars put the value at chars 1194..1206, and the first span ends at 1200.
    let text = format!("{}Quixadaville is where I live.", "lorem ".repeat(199));
    let said = ingest(&store, &scope, "ep_cut", &text, 10);
    assert_eq!(said.spans.len(), 2, "setup: the text makes two spans");
    assert!(said.spans[0].text.ends_with("lorem Quixad"), "setup");
    let city = cited_claim(
        &scope,
        "claim_city",
        ("user", "city", "Quixadaville"),
        10,
        &said,
    );
    store.append_claim(&city, None).unwrap();
    store
        .add_correction(&by_id(
            &scope,
            "forget_city",
            CorrectionOperation::Forget,
            "claim_city",
            20,
        ))
        .unwrap();
    let searched = store
        .keyword_search_spans(&scope, "lorem", 10, 1000, None)
        .unwrap()
        .into_iter()
        .map(|hit| hit.span.text)
        .collect::<Vec<_>>();
    store.purge_forgotten(&scope, i64::MAX).unwrap();
    let rows = rows_with_text(&path, "Quixad");
    drop(store);
    std::fs::remove_dir_all(path).unwrap();
    drop(guard);

    assert_eq!(searched.len(), 2, "setup: both spans are hits");
    let shown = searched
        .iter()
        .filter(|text| text.contains("Quixad"))
        .collect::<Vec<_>>();
    assert_eq!((shown, rows), (Vec::<&String>::new(), BTreeMap::new()));
}

#[test]
fn masking_hides_a_piece_of_a_value_only_at_a_cut_edge() {
    use crate::store::erasure::mask_values;
    let values = BTreeSet::from(["quixadaville".to_string(), "marrow house".to_string()]);
    let span = CutEdges {
        start: true,
        end: true,
    };
    let whole = CutEdges::NONE;
    assert_eq!(
        mask_values("We met in Quixad", &values, span),
        "We met in [forgotten]"
    );
    assert_eq!(
        mask_values("aville is home", &values, span),
        "[forgotten] is home"
    );
    assert_eq!(
        mask_values("Dinner at Marrow Ho", &values, span),
        "Dinner at [forgotten]"
    );
    // A piece inside the text, a short piece, and a piece at an edge that is not cut stay.
    assert_eq!(
        mask_values("Quixad is near", &values, span),
        "Quixad is near"
    );
    assert_eq!(mask_values("We met in Qu", &values, span), "We met in Qu");
    assert_eq!(
        mask_values("We met in Quixad", &values, whole),
        "We met in Quixad"
    );
    assert_eq!(
        mask_values(
            "We sat in Marrow",
            &values,
            CutEdges {
                start: true,
                end: false
            }
        ),
        "We sat in Marrow"
    );
}

#[test]
fn purge_strips_the_value_from_a_restore_of_a_claim_it_deletes() {
    let guard = crate::TEST_STORE_MUTEX.lock().unwrap();
    let path = temp_dir("purge_strips_restore");
    let store = crate::test_store(&path, 3).unwrap();
    let scope = user_scope("user_strips_restore");
    let said = ingest(&store, &scope, "ep_said", "I live in Quixadaville.", 10);
    let city = ("user", "city", "Quixadaville");
    store
        .append_claim(&cited_claim(&scope, "claim_city", city, 10, &said), None)
        .unwrap();
    store
        .add_correction(&by_id(
            &scope,
            "forget_1",
            CorrectionOperation::Forget,
            "claim_city",
            20,
        ))
        .unwrap();
    let mut restore = forget(&scope, "restore_quixadaville", "Quixadaville", 30);
    restore.operation = CorrectionOperation::Restore;
    restore.reason = Some("bring back Quixadaville".to_string());
    store.add_correction(&restore).unwrap();
    store
        .add_correction(&by_id(
            &scope,
            "forget_2",
            CorrectionOperation::Forget,
            "claim_city",
            40,
        ))
        .unwrap();
    let before = current_states(&store, &scope);
    store.purge_forgotten(&scope, 50).unwrap();
    let after = current_states(&store, &scope);
    let rows = rows_with_text(&path, "Quixadaville");
    drop(store);
    std::fs::remove_dir_all(path).unwrap();
    drop(guard);

    assert_eq!(rows, BTreeMap::new());
    let tombstone = vec![(StateRecordKind::Tombstone, None)];
    assert_eq!((before, after), (tombstone.clone(), tombstone));
}

#[test]
fn purge_keeps_an_older_derived_value_out_of_the_slot_when_it_deletes_the_derived_value() {
    let guard = crate::TEST_STORE_MUTEX.lock().unwrap();
    let path = temp_dir("purge_derived_marker");
    let store = crate::test_store(&path, 3).unwrap();
    let scope = user_scope("user_derived_marker");
    let rule_evidence = ingest(&store, &scope, "ep_rule", "Regions follow the city.", 1);
    let mut write = batch(&scope, 1);
    // The rule ends before the forget, so no new derived value marks the region unsupported.
    let mut rule = city_rule(&scope, "rule_region", &rule_evidence);
    rule.valid_to_ms = Some(15);
    write.rules = vec![rule];
    store.apply_state_mutation_batch(write).unwrap();
    lima_then_quixadaville(&store, &scope);
    let region = |store: &MemoryStore, at_ms: Option<i64>| {
        store
            .scan_state_records(&scope, state_scan(usize::MAX, at_ms))
            .unwrap()
            .into_iter()
            .filter(|state| state.predicate.as_deref() == Some("region"))
            .map(|state| (state.state_kind, state.object_value))
            .collect::<Vec<_>>()
    };
    let before = region(&store, Some(12));
    store.purge_forgotten(&scope, 50).unwrap();
    let after = region(&store, Some(12));
    drop(store);
    std::fs::remove_dir_all(path).unwrap();
    drop(guard);

    let quixadaville = (
        StateRecordKind::Derived,
        Some("Quixadaville region".to_string()),
    );
    assert_eq!(before, vec![quixadaville], "setup");
    assert!(after.iter().all(|(_, value)| value.is_none()), "{after:?}");
}

#[test]
fn purge_keeps_the_tombstone_of_each_facet_of_a_slot_that_one_forget_names() {
    let guard = crate::TEST_STORE_MUTEX.lock().unwrap();
    let path = temp_dir("purge_two_facets");
    let store = crate::test_store(&path, 3).unwrap();
    let scope = user_scope("user_two_facets");
    let lived = ingest(&store, &scope, "ep_lived", "I lived in Lima.", 5);
    let said = ingest(&store, &scope, "ep_said", "I live in Quixadaville.", 10);
    let lima = ("user", "city", "Lima");
    store
        .append_claim(&cited_claim(&scope, "claim_lima", lima, 5, &lived), None)
        .unwrap();
    let city = ("user", "city", "Quixadaville");
    store
        .append_claim(&cited_claim(&scope, "claim_city", city, 10, &said), None)
        .unwrap();
    let slot_id = slot_of(&store, &scope, "claim_city");
    let said = ingest(&store, &scope, "ep_home", "My hometown is Oslo.", 12);
    let mut hometown = cited_claim(
        &scope,
        "claim_oslo",
        ("user", "hometown", "Oslo"),
        12,
        &said,
    );
    // A rule or a proposed slot merge writes such a claim: bound to the slot, in its own facet.
    hometown.slot_id = Some(slot_id.clone());
    hometown.slot_facet = Some(canonical_slot_id(None, "user", "hometown"));
    upsert_many(
        store.claims.as_ref(),
        vec![claim_doc(&hometown, None, false).unwrap()],
    )
    .unwrap();
    store
        .rebuild_state_projection(&scope, None, system_time_ms())
        .unwrap();
    let mut both = by_id(
        &scope,
        "forget_both",
        CorrectionOperation::Forget,
        "claim_city",
        25,
    );
    both.target_ids.push("claim_oslo".to_string());
    store.add_correction(&both).unwrap();
    let before = current_states(&store, &scope);
    store.purge_forgotten(&scope, 50).unwrap();
    let after = current_states(&store, &scope);
    drop(store);
    std::fs::remove_dir_all(path).unwrap();
    drop(guard);

    let tombstones = vec![(StateRecordKind::Tombstone, None); 2];
    assert_eq!((before, after), (tombstones.clone(), tombstones));
}

/// The ids of the forget corrections of `scope`.
fn forget_ids(store: &MemoryStore, scope: &MemoryScope) -> Vec<MemoryId> {
    store
        .scan_corrections(scope, usize::MAX)
        .unwrap()
        .into_iter()
        .filter(|correction| correction.operation == CorrectionOperation::Forget)
        .map(|correction| correction.id)
        .collect()
}

#[test]
fn purge_keeps_two_forgets_that_name_the_value_in_their_ids_at_one_time() {
    let guard = crate::TEST_STORE_MUTEX.lock().unwrap();
    let path = temp_dir("purge_two_renamed_forgets");
    let store = crate::test_store(&path, 3).unwrap();
    let scope = user_scope("user_two_renamed");
    let said = ingest(&store, &scope, "ep_said", "I live in Quixadaville.", 10);
    let city = ("user", "city", "Quixadaville");
    store
        .append_claim(&cited_claim(&scope, "claim_city", city, 10, &said), None)
        .unwrap();
    for id in ["forget_quixadaville_a", "forget_quixadaville_b"] {
        store
            .add_correction(&by_id(
                &scope,
                id,
                CorrectionOperation::Forget,
                "claim_city",
                20,
            ))
            .unwrap();
    }
    store.purge_forgotten(&scope, 50).unwrap();
    let ids = forget_ids(&store, &scope);
    drop(store);
    std::fs::remove_dir_all(path).unwrap();
    drop(guard);

    assert_eq!(ids.len(), 2, "{ids:?}");
    assert!(ids.iter().all(|id| !id.contains("quixadaville")), "{ids:?}");
}

#[test]
fn a_purge_that_renames_a_forget_keeps_its_order_with_a_restore_at_the_same_time() {
    let guard = crate::TEST_STORE_MUTEX.lock().unwrap();
    let path = temp_dir("purge_renamed_forget_order");
    let store = crate::test_store(&path, 3).unwrap();
    let scope = user_scope("user_renamed_order");
    let slot_id = lima_then_quixadaville(&store, &scope);
    let mut restore = by_id(
        &scope,
        "restore_1",
        CorrectionOperation::Restore,
        "claim_city",
        30,
    );
    restore.target_match = CorrectionTargetMatch::CanonicalSlot;
    restore.target_slot_id = Some(slot_id);
    store.add_correction(&restore).unwrap();
    // At one time, corrections take effect in id order, so this forget comes after the restore.
    store
        .add_correction(&by_id(
            &scope,
            "z_quixadaville",
            CorrectionOperation::Forget,
            "claim_city",
            30,
        ))
        .unwrap();
    let before = current_states(&store, &scope);
    store.purge_forgotten(&scope, 50).unwrap();
    let after = current_states(&store, &scope);
    let ids = forget_ids(&store, &scope);
    drop(store);
    std::fs::remove_dir_all(path).unwrap();
    drop(guard);

    assert!(ids.iter().all(|id| !id.contains("quixadaville")), "{ids:?}");
    let tombstone = vec![(StateRecordKind::Tombstone, None)];
    assert_eq!((before, after), (tombstone.clone(), tombstone));
}

#[test]
fn a_purge_that_renames_a_forget_keeps_it_after_a_retract_whose_id_names_the_value() {
    let guard = crate::TEST_STORE_MUTEX.lock().unwrap();
    let path = temp_dir("purge_renamed_forget_after_retract");
    let store = crate::test_store(&path, 3).unwrap();
    let scope = user_scope("user_renamed_after_retract");
    let said = ingest(&store, &scope, "ep_said", "I live in Denver.", 10);
    let city = ("user", "city", "Denver");
    store
        .append_claim(&cited_claim(&scope, "claim_city", city, 10, &said), None)
        .unwrap();
    let mut retract = by_id(
        &scope,
        "r_denver",
        CorrectionOperation::Retract,
        "claim_city",
        100,
    );
    retract.target_ids.clear();
    retract.target_match = CorrectionTargetMatch::CanonicalSlot;
    retract.target_slot_id = Some(slot_of(&store, &scope, "claim_city"));
    store.add_correction(&retract).unwrap();
    // At one time, corrections take effect in id order, so this forget comes after the retract.
    let forget = by_id(
        &scope,
        "s_denver",
        CorrectionOperation::Forget,
        "claim_city",
        100,
    );
    store.add_correction(&forget).unwrap();
    store.purge_forgotten(&scope, 1000).unwrap();
    let ids = forget_ids(&store, &scope);
    drop(store);
    std::fs::remove_dir_all(path).unwrap();
    drop(guard);

    assert!(
        ids.iter()
            .all(|id| !id.contains("denver") && id.as_str() > "r_denver"),
        "{ids:?}"
    );
}

#[test]
fn a_slot_restore_whose_window_misses_a_purged_claim_misses_its_marker() {
    let guard = crate::TEST_STORE_MUTEX.lock().unwrap();
    let path = temp_dir("purge_marker_window");
    let store = crate::test_store(&path, 3).unwrap();
    let scope = user_scope("user_marker_window");
    let slot_id = lima_then_quixadaville(&store, &scope);
    let mut restore = by_id(
        &scope,
        "restore_late",
        CorrectionOperation::Restore,
        "claim_city",
        30,
    );
    restore.target_ids.clear();
    restore.target_match = CorrectionTargetMatch::CanonicalSlot;
    restore.target_slot_id = Some(slot_id);
    restore.applies_valid_from_ms = Some(15);
    store.add_correction(&restore).unwrap();
    let before = current_states(&store, &scope);
    store.purge_forgotten(&scope, 50).unwrap();
    let after = current_states(&store, &scope);
    drop(store);
    std::fs::remove_dir_all(path).unwrap();
    drop(guard);

    let tombstone = vec![(StateRecordKind::Tombstone, None)];
    assert_eq!((before, after), (tombstone.clone(), tombstone));
}

#[test]
fn purge_does_not_take_a_stored_caller_correction_for_the_marker_forget() {
    let guard = crate::TEST_STORE_MUTEX.lock().unwrap();
    let path = temp_dir("purge_stored_caller_markers");
    let store = crate::test_store(&path, 3).unwrap();
    let scope = user_scope("user_stored_caller_markers");
    let said = ingest(
        &store,
        &scope,
        "ep_said",
        "Lima, then Quito. My pet is Rex.",
        5,
    );
    for (id, predicate, value, at_ms) in [
        ("claim_lima", "city", "Lima", 5),
        ("claim_quito", "city", "Quito", 10),
        ("claim_pet", "pet", "Rex", 10),
    ] {
        store
            .append_claim(
                &cited_claim(&scope, id, ("user", predicate, value), at_ms, &said),
                None,
            )
            .unwrap();
    }
    // The forget keeps the restored claim, and its window misses its own time, so the purge
    // writes a marker forget.
    let mut windowed = by_id(
        &scope,
        "forget_1",
        CorrectionOperation::Forget,
        "claim_quito",
        20,
    );
    windowed.target_ids.push("claim_lima".to_string());
    windowed.applies_valid_to_ms = Some(15);
    store.add_correction(&windowed).unwrap();
    store
        .add_correction(&by_id(
            &scope,
            "restore_lima",
            CorrectionOperation::Restore,
            "claim_lima",
            30,
        ))
        .unwrap();
    // A store can hold such an id from before `add_correction` refused it.
    let caller = by_id(
        &scope,
        "forget_1_markers",
        CorrectionOperation::Retract,
        "claim_pet",
        25,
    );
    let caller = store.resolve_existing_correction_target(&caller).unwrap();
    upsert_many(
        store.corrections.as_ref(),
        vec![correction_doc(&caller).unwrap()],
    )
    .unwrap();
    store
        .rebuild_state_projection(&scope, None, system_time_ms())
        .unwrap();
    let pet = |store: &MemoryStore| {
        store
            .scan_corrections(&scope, usize::MAX)
            .unwrap()
            .into_iter()
            .filter(|correction| correction.target_ids.contains(&"claim_pet".to_string()))
            .map(|correction| correction.operation)
            .collect::<Vec<_>>()
    };
    let before = pet(&store);
    store.purge_forgotten(&scope, 50).unwrap();
    let after = pet(&store);
    drop(store);
    std::fs::remove_dir_all(path).unwrap();
    drop(guard);

    assert_eq!(before, vec![CorrectionOperation::Retract]);
    assert_eq!(after, before);
}

#[test]
fn a_slot_forget_with_a_selector_keeps_the_other_set_members_before_a_purge() {
    let guard = crate::TEST_STORE_MUTEX.lock().unwrap();
    let path = temp_dir("slot_selector_set_state");
    let store = crate::test_store(&path, 3).unwrap();
    let scope = user_scope("user_slot_selector_state");
    let said = ingest(
        &store,
        &scope,
        "ep_said",
        "I like Lapsang and Darjeeling.",
        10,
    );
    for (id, value, at_ms) in [
        ("claim_lapsang", "Lapsang", 10),
        ("claim_darj", "Darjeeling", 11),
    ] {
        let mut claim = cited_claim(&scope, id, ("user", "liked tea", value), at_ms, &said);
        claim.claim_kind = ClaimKind::Preference;
        store.append_claim(&claim, None).unwrap();
    }
    let mut correction = forget(&scope, "forget_lapsang", "Lapsang", 20);
    correction.target_match = CorrectionTargetMatch::CanonicalSlot;
    correction.target_slot_id = Some(slot_of(&store, &scope, "claim_lapsang"));
    store.add_correction(&correction).unwrap();
    let states = |store: &MemoryStore| {
        store
            .scan_state_records(&scope, state_scan(usize::MAX, None))
            .unwrap()
            .into_iter()
            .filter(|state| state.claim_ids.contains(&"claim_darj".to_string()))
            .map(|state| (state.state_kind, state.members))
            .collect::<Vec<_>>()
    };
    let before = states(&store);
    store.purge_forgotten(&scope, 50).unwrap();
    let after = states(&store);
    drop(store);
    std::fs::remove_dir_all(path).unwrap();
    drop(guard);

    let darjeeling = vec![(StateRecordKind::Set, vec!["Darjeeling".to_string()])];
    assert_eq!((before, after), (darjeeling.clone(), darjeeling));
}

#[test]
fn a_forget_with_ids_whose_window_misses_a_claim_does_not_mask_its_value() {
    let guard = crate::TEST_STORE_MUTEX.lock().unwrap();
    let path = temp_dir("forget_ids_window_mask");
    let store = crate::test_store(&path, 3).unwrap();
    let scope = user_scope("user_ids_window_mask");
    let said = ingest(&store, &scope, "ep_said", "I live in Quixadaville.", 10);
    let city = ("user", "city", "Quixadaville");
    store
        .append_claim(&cited_claim(&scope, "claim_city", city, 10, &said), None)
        .unwrap();
    let mut windowed = by_id(
        &scope,
        "forget_early",
        CorrectionOperation::Forget,
        "claim_city",
        20,
    );
    windowed.applies_valid_to_ms = Some(5);
    store.add_correction(&windowed).unwrap();
    let before = searched_texts(&store, &scope, &["live"]);
    store.purge_forgotten(&scope, 50).unwrap();
    let after = searched_texts(&store, &scope, &["live"]);
    drop(store);
    std::fs::remove_dir_all(path).unwrap();
    drop(guard);

    let shown = vec!["I live in Quixadaville.".to_string()];
    assert_eq!((before, after), (shown.clone(), shown));
}

#[test]
fn a_purge_that_renames_a_forget_keeps_no_copy_of_its_old_marker_forget() {
    // A stored caller forget can hold the id of the marker forget, at the time of the forget or
    // at another time.
    for caller in [None, Some(15), Some(20)] {
        let guard = crate::TEST_STORE_MUTEX.lock().unwrap();
        let path = temp_dir(&format!("purge_renamed_marker_forget_copy_{caller:?}"));
        let store = crate::test_store(&path, 3).unwrap();
        let scope = user_scope("user_renamed_marker_copy");
        let rule_evidence = ingest(&store, &scope, "ep_rule", "Regions follow the city.", 1);
        let mut write = batch(&scope, 1);
        write.rules = vec![city_rule(&scope, "rule_region", &rule_evidence)];
        store.apply_state_mutation_batch(write).unwrap();
        let said = ingest(
            &store,
            &scope,
            "ep_said",
            "Oslo, Lima, Quixadaville, Rex.",
            3,
        );
        for (id, predicate, value, at_ms) in [
            ("claim_oslo", "city", "Oslo", 3),
            ("claim_lima", "city", "Lima", 5),
            ("claim_quix", "home", "Quixadaville", 10),
            ("claim_rex", "pet", "Rex", 10),
        ] {
            store
                .append_claim(
                    &cited_claim(&scope, id, ("user", predicate, value), at_ms, &said),
                    None,
                )
                .unwrap();
        }
        // The forget reaches the city slot, which keeps Oslo, so the marker of the derived
        // region goes into a marker forget whose id names Quixadaville.
        let mut slot_forget = by_id(
            &scope,
            "f_quixadaville",
            CorrectionOperation::Forget,
            "claim_lima",
            20,
        );
        slot_forget.target_match = CorrectionTargetMatch::CanonicalSlot;
        slot_forget.target_slot_id = Some(slot_of(&store, &scope, "claim_lima"));
        store.add_correction(&slot_forget).unwrap();
        if let Some(caller_at) = caller {
            // A store can hold such an id from before `add_correction` refused it.
            let caller = by_id(
                &scope,
                "f_quixadaville_markers",
                CorrectionOperation::Forget,
                "claim_rex",
                caller_at,
            );
            let caller = store.resolve_existing_correction_target(&caller).unwrap();
            upsert_many(
                store.corrections.as_ref(),
                vec![correction_doc(&caller).unwrap()],
            )
            .unwrap();
            store
                .rebuild_state_projection(&scope, None, system_time_ms())
                .unwrap();
        }
        store.purge_forgotten(&scope, 22).unwrap();
        let first = forget_ids(&store, &scope);
        store
            .add_correction(&by_id(
                &scope,
                "f_quix",
                CorrectionOperation::Forget,
                "claim_quix",
                30,
            ))
            .unwrap();
        store.purge_forgotten(&scope, 40).unwrap();
        let rows = rows_with_text(&path, "quixadaville");
        let ids = forget_ids(&store, &scope);
        drop(store);
        std::fs::remove_dir_all(path).unwrap();
        drop(guard);

        assert!(
            first.contains(&"f_quixadaville_markers".to_string())
                && first.contains(&"f_quixadaville_markers_markers".to_string())
                    == caller.is_some(),
            "setup: {first:?}"
        );
        assert_eq!(rows, BTreeMap::new(), "caller {caller:?}: {ids:?}");
        let marker_forgets = ids.iter().filter(|id| id.ends_with("_markers")).count();
        assert_eq!(marker_forgets, 1, "caller {caller:?}: {ids:?}");
    }
}

#[test]
fn purge_renames_a_stored_caller_forget_whose_id_ends_in_the_marker_suffix() {
    let guard = crate::TEST_STORE_MUTEX.lock().unwrap();
    let path = temp_dir("purge_renames_caller_markers");
    let store = crate::test_store(&path, 3).unwrap();
    let scope = user_scope("user_renames_caller_markers");
    let said = ingest(&store, &scope, "ep_said", "I live in Quixadaville.", 10);
    let city = ("user", "city", "Quixadaville");
    store
        .append_claim(&cited_claim(&scope, "claim_city", city, 10, &said), None)
        .unwrap();
    // A store can hold such an id from before `add_correction` refused it.
    let caller = by_id(
        &scope,
        "forget_quixadaville_markers",
        CorrectionOperation::Forget,
        "claim_city",
        20,
    );
    let caller = store.resolve_existing_correction_target(&caller).unwrap();
    upsert_many(
        store.corrections.as_ref(),
        vec![correction_doc(&caller).unwrap()],
    )
    .unwrap();
    store
        .rebuild_state_projection(&scope, None, system_time_ms())
        .unwrap();
    store.purge_forgotten(&scope, 50).unwrap();
    let rows = rows_with_text(&path, "quixadaville");
    drop(store);
    std::fs::remove_dir_all(path).unwrap();
    drop(guard);

    assert_eq!(rows, BTreeMap::new());
}

#[test]
fn purge_deletes_a_restore_that_names_only_deleted_claims_by_id() {
    let guard = crate::TEST_STORE_MUTEX.lock().unwrap();
    let path = temp_dir("purge_deletes_dangling_restore");
    let store = crate::test_store(&path, 3).unwrap();
    let scope = user_scope("user_dangling_restore");
    let said = ingest(&store, &scope, "ep_said", "I live in Quixadaville.", 10);
    let city = ("user", "city", "Quixadaville");
    store
        .append_claim(&cited_claim(&scope, "claim_1", city, 10, &said), None)
        .unwrap();
    for (id, operation, at_ms) in [
        ("forget_1", CorrectionOperation::Forget, 20),
        ("restore_1", CorrectionOperation::Restore, 30),
        ("forget_2", CorrectionOperation::Forget, 40),
    ] {
        store
            .add_correction(&by_id(&scope, id, operation, "claim_1", at_ms))
            .unwrap();
    }
    store.purge_forgotten(&scope, 50).unwrap();
    let restores = store
        .scan_corrections(&scope, usize::MAX)
        .unwrap()
        .into_iter()
        .filter(|correction| correction.operation == CorrectionOperation::Restore)
        .map(|correction| (correction.id, correction.target_ids))
        .collect::<Vec<_>>();
    drop(store);
    std::fs::remove_dir_all(path).unwrap();
    drop(guard);

    assert_eq!(restores, Vec::new());
}

#[test]
fn purge_does_not_widen_a_restore_by_id_to_its_selector() {
    let guard = crate::TEST_STORE_MUTEX.lock().unwrap();
    let path = temp_dir("purge_restore_ids_selector");
    let store = crate::test_store(&path, 3).unwrap();
    let scope = user_scope("user_restore_ids_selector");
    let said = ingest(&store, &scope, "ep_said", "I live in Quixadaville.", 10);
    let city = ("user", "city", "Quixadaville");
    store
        .append_claim(&cited_claim(&scope, "claim_quix", city, 10, &said), None)
        .unwrap();
    // The ids choose the claims of the restore, so its selector reaches nothing.
    let mut restore = by_id(
        &scope,
        "restore_city",
        CorrectionOperation::Restore,
        "claim_quix",
        30,
    );
    restore.target_selector = Some("Lima".to_string());
    restore.reason = Some("restore Quixadaville".to_string());
    store.add_correction(&restore).unwrap();
    let lived = ingest(&store, &scope, "ep_lived", "I lived in Lima.", 5);
    let lima = ("user", "city", "Lima");
    store
        .append_claim(&cited_claim(&scope, "claim_lima", lima, 5, &lived), None)
        .unwrap();
    for (id, operation, target, at_ms) in [
        (
            "retract_lima",
            CorrectionOperation::Retract,
            "claim_lima",
            15,
        ),
        ("forget_quix", CorrectionOperation::Forget, "claim_quix", 40),
    ] {
        store
            .add_correction(&by_id(&scope, id, operation, target, at_ms))
            .unwrap();
    }
    let restores = |store: &MemoryStore| {
        store
            .scan_corrections(&scope, usize::MAX)
            .unwrap()
            .into_iter()
            .filter(|correction| correction.operation == CorrectionOperation::Restore)
            .map(|correction| (correction.target_ids, correction.target_selector))
            .collect::<Vec<_>>()
    };
    let before = restores(&store);
    store.purge_forgotten(&scope, 50).unwrap();
    let after = restores(&store);
    drop(store);
    std::fs::remove_dir_all(path).unwrap();
    drop(guard);

    let by_id = (vec!["claim_quix".to_string()], Some("Lima".to_string()));
    assert_eq!(before, vec![by_id], "setup");
    // The restore chose only the deleted claim, so the purge deletes it.
    assert_eq!(after, Vec::new());
}

#[test]
fn purge_strips_a_deleted_value_from_the_new_value_and_selector_of_a_later_forget() {
    let guard = crate::TEST_STORE_MUTEX.lock().unwrap();
    let path = temp_dir("purge_strips_new_value");
    let store = crate::test_store(&path, 3).unwrap();
    let scope = user_scope("user_strips_new_value");
    let said = ingest(
        &store,
        &scope,
        "ep_said",
        "I live in Quixadaville. I like sushi.",
        10,
    );
    let food = ("user", "food", "sushi");
    store
        .append_claim(&cited_claim(&scope, "claim_food", food, 11, &said), None)
        .unwrap();
    let mut new_value = by_id(
        &scope,
        "f_food",
        CorrectionOperation::Forget,
        "claim_food",
        100,
    );
    new_value.new_value = Some("Quixadaville".to_string());
    store.add_correction(&new_value).unwrap();
    let mut selector = by_id(
        &scope,
        "f_food_2",
        CorrectionOperation::Forget,
        "claim_food",
        100,
    );
    selector.target_selector = Some("Quixadaville".to_string());
    store.add_correction(&selector).unwrap();
    // Both forgets came before the city, so their text names no stored claim yet.
    let city = ("user", "city", "Quixadaville");
    store
        .append_claim(&cited_claim(&scope, "claim_city", city, 10, &said), None)
        .unwrap();
    store
        .add_correction(&by_id(
            &scope,
            "f_city",
            CorrectionOperation::Forget,
            "claim_city",
            20,
        ))
        .unwrap();
    store.purge_forgotten(&scope, 50).unwrap();
    let rows = rows_with_text(&path, "Quixadaville");
    drop(store);
    std::fs::remove_dir_all(path).unwrap();
    drop(guard);

    assert_eq!(rows, BTreeMap::new());
}

#[test]
fn masking_hides_whole_values_that_overlap_a_piece_at_a_cut_edge() {
    use crate::store::erasure::mask_values;
    let cut = CutEdges {
        start: true,
        end: true,
    };
    let values = BTreeSet::from(["east denver".to_string(), "denver airport".to_string()]);
    assert_eq!(
        mask_values("I live in east denver", &values, cut),
        "I live in [forgotten]"
    );
    let values = BTreeSet::from(["home sweet home".to_string()]);
    assert_eq!(mask_values("home sweet home", &values, cut), "[forgotten]");
    // The head piece "bar" also starts the tail piece "bar baz".
    let values = BTreeSet::from(["foo bar".to_string(), "bar baz qux".to_string()]);
    assert_eq!(mask_values("bar baz", &values, cut), "[forgotten]");
}

#[test]
fn purge_keeps_the_end_of_a_forgotten_claim_in_its_marker() {
    let guard = crate::TEST_STORE_MUTEX.lock().unwrap();
    let path = temp_dir("purge_marker_end");
    let store = crate::test_store(&path, 3).unwrap();
    let scope = user_scope("user_marker_end");
    let lived = ingest(&store, &scope, "ep_lived", "I live in Lima.", 5);
    let said = ingest(&store, &scope, "ep_said", "I stayed in Quixadaville.", 10);
    let lima = ("user", "city", "Lima");
    store
        .append_claim(&cited_claim(&scope, "claim_lima", lima, 5, &lived), None)
        .unwrap();
    let city = ("user", "city", "Quixadaville");
    let mut stay = cited_claim(&scope, "claim_quix", city, 10, &said);
    stay.valid_to_ms = Some(15);
    store.append_claim(&stay, None).unwrap();
    store
        .add_correction(&by_id(
            &scope,
            "forget_quix",
            CorrectionOperation::Forget,
            "claim_quix",
            20,
        ))
        .unwrap();
    let at_25 = |store: &MemoryStore| {
        store
            .scan_state_records(&scope, state_scan(usize::MAX, Some(25)))
            .unwrap()
            .into_iter()
            .map(|state| (state.state_kind, state.object_value))
            .collect::<Vec<_>>()
    };
    let before = at_25(&store);
    store.purge_forgotten(&scope, 50).unwrap();
    let after = at_25(&store);
    drop(store);
    std::fs::remove_dir_all(path).unwrap();
    drop(guard);

    assert_eq!(after, before);
}

#[test]
fn a_purge_renames_a_forget_to_an_id_without_a_short_deleted_value() {
    let guard = crate::TEST_STORE_MUTEX.lock().unwrap();
    let path = temp_dir("purge_rename_short_value");
    let store = crate::test_store(&path, 3).unwrap();
    let scope = user_scope("user_rename_short_value");
    let lived = ingest(&store, &scope, "ep_lived", "I lived in Lima.", 5);
    let said = ingest(&store, &scope, "ep_said", "My city is For.", 10);
    let lima = ("user", "city", "Lima");
    store
        .append_claim(&cited_claim(&scope, "claim_lima", lima, 5, &lived), None)
        .unwrap();
    let city = ("user", "city", "For");
    store
        .append_claim(&cited_claim(&scope, "claim_city", city, 10, &said), None)
        .unwrap();
    let mut restore = by_id(
        &scope,
        "restore_1",
        CorrectionOperation::Restore,
        "claim_city",
        30,
    );
    restore.target_match = CorrectionTargetMatch::CanonicalSlot;
    restore.target_slot_id = Some(slot_of(&store, &scope, "claim_city"));
    store.add_correction(&restore).unwrap();
    // At one time, corrections take effect in id order, so this forget comes after the restore.
    store
        .add_correction(&by_id(
            &scope,
            "z_for",
            CorrectionOperation::Forget,
            "claim_city",
            30,
        ))
        .unwrap();
    let before = current_states(&store, &scope);
    store.purge_forgotten(&scope, 50).unwrap();
    let after = current_states(&store, &scope);
    let ids = forget_ids(&store, &scope);
    drop(store);
    std::fs::remove_dir_all(path).unwrap();
    drop(guard);

    assert!(ids.iter().all(|id| !id.contains("for")), "{ids:?}");
    let tombstone = vec![(StateRecordKind::Tombstone, None)];
    assert_eq!((before, after), (tombstone.clone(), tombstone));
}

#[test]
fn search_keeps_a_word_at_the_end_of_a_message_that_no_chunk_cut() {
    let guard = crate::TEST_STORE_MUTEX.lock().unwrap();
    let path = temp_dir("mask_uncut_end");
    let store = crate::test_store(&path, 3).unwrap();
    let scope = user_scope("user_uncut_end");
    let said = ingest(
        &store,
        &scope,
        "ep_said",
        "I work at the Theater Royal.",
        10,
    );
    let place = ("user", "workplace", "Theater Royal");
    store
        .append_claim(&cited_claim(&scope, "claim_work", place, 10, &said), None)
        .unwrap();
    store
        .add_correction(&by_id(
            &scope,
            "forget_work",
            CorrectionOperation::Forget,
            "claim_work",
            20,
        ))
        .unwrap();
    ingest(&store, &scope, "ep_meet", "Let us meet near the", 30);
    let texts = searched_texts(&store, &scope, &["meet"]);
    drop(store);
    std::fs::remove_dir_all(path).unwrap();
    drop(guard);

    assert_eq!(texts, vec!["Let us meet near the".to_string()]);
}

#[test]
fn a_later_purge_renames_a_forget_that_an_earlier_purge_left_with_only_markers() {
    let guard = crate::TEST_STORE_MUTEX.lock().unwrap();
    let path = temp_dir("purge_renames_marker_only_forget");
    let store = crate::test_store(&path, 3).unwrap();
    let scope = user_scope("user_renames_marker_only_forget");
    let lived = ingest(&store, &scope, "ep_lived", "I lived in Lima.", 5);
    let home = ingest(&store, &scope, "ep_home", "My home is Quixadaville.", 10);
    let lima = ("user", "city", "Lima");
    store
        .append_claim(&cited_claim(&scope, "c_lima", lima, 5, &lived), None)
        .unwrap();
    let quix = ("user", "home", "Quixadaville");
    store
        .append_claim(&cited_claim(&scope, "c_quix", quix, 10, &home), None)
        .unwrap();
    store
        .add_correction(&by_id(
            &scope,
            "f_quixadaville",
            CorrectionOperation::Forget,
            "c_lima",
            20,
        ))
        .unwrap();
    store.purge_forgotten(&scope, 25).unwrap();
    store
        .add_correction(&by_id(
            &scope,
            "f_quix",
            CorrectionOperation::Forget,
            "c_quix",
            30,
        ))
        .unwrap();
    store.purge_forgotten(&scope, 40).unwrap();
    let rows = rows_with_text(&path, "quixadaville");
    drop(store);
    std::fs::remove_dir_all(path).unwrap();
    drop(guard);

    assert_eq!(rows, BTreeMap::new());
}

#[test]
fn a_later_purge_renames_a_caller_forget_with_the_marker_suffix_left_with_only_markers() {
    let guard = crate::TEST_STORE_MUTEX.lock().unwrap();
    let path = temp_dir("purge_renames_caller_marker_only_forget");
    let store = crate::test_store(&path, 3).unwrap();
    let scope = user_scope("user_renames_caller_marker_only_forget");
    let lived = ingest(&store, &scope, "ep_lived", "I lived in Lima.", 5);
    let home = ingest(&store, &scope, "ep_home", "My home is Quixadaville.", 10);
    let lima = ("user", "city", "Lima");
    store
        .append_claim(&cited_claim(&scope, "c_lima", lima, 5, &lived), None)
        .unwrap();
    let quix = ("user", "home", "Quixadaville");
    store
        .append_claim(&cited_claim(&scope, "c_quix", quix, 10, &home), None)
        .unwrap();
    // A store can hold such an id from before `add_correction` refused it.
    let caller = by_id(
        &scope,
        "f_quixadaville_markers",
        CorrectionOperation::Forget,
        "c_lima",
        20,
    );
    let caller = store.resolve_existing_correction_target(&caller).unwrap();
    upsert_many(
        store.corrections.as_ref(),
        vec![correction_doc(&caller).unwrap()],
    )
    .unwrap();
    store
        .rebuild_state_projection(&scope, None, system_time_ms())
        .unwrap();
    store.purge_forgotten(&scope, 25).unwrap();
    store
        .add_correction(&by_id(
            &scope,
            "f_quix",
            CorrectionOperation::Forget,
            "c_quix",
            30,
        ))
        .unwrap();
    store.purge_forgotten(&scope, 40).unwrap();
    let rows = rows_with_text(&path, "quixadaville");
    drop(store);
    std::fs::remove_dir_all(path).unwrap();
    drop(guard);

    assert_eq!(rows, BTreeMap::new());
}
