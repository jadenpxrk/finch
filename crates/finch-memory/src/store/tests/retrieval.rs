use super::*;

#[test]
fn memory_store_persists_active_records() {
    let _guard = crate::TEST_STORE_MUTEX.lock().unwrap();
    let dir = temp_dir("persist");
    let store = MemoryStore::create(&dir, 3, CollectionOptions::default()).unwrap();
    let ingested = store
        .ingest_episode(
            EpisodeInput {
                id: Some("ep_store".to_string()),
                scope: scope(),
                visibility: Visibility::Private,
                policy_tags: Vec::new(),
                source_kind: SourceKind::UserMessage,
                actor: ActorKind::User,
                sequence_no: 1,
                event_time_ms: Some(10),
                valid_from_ms: None,
                valid_to_ms: None,
                raw_text: "alpha beta gamma".to_string(),
                blob_ref: None,
                mime_type: Some("text/plain".to_string()),
                causal_parent_ids: Vec::new(),
                metadata_json: None,
            },
            11,
            &ChunkOptions {
                max_chars: 8,
                overlap_chars: 0,
                chunker_version: "test".to_string(),
            },
        )
        .unwrap();
    assert_eq!(ingested.spans.len(), 2);

    let correction = crate::ingest::add_correction(
        CorrectionInput {
            id: Some("corr_store".to_string()),
            scope: scope(),
            visibility: Visibility::Private,
            policy_tags: Vec::new(),
            operation: CorrectionOperation::Tombstone,
            target_type: "span".to_string(),
            target_ids: vec![ingested.spans[0].id.clone()],
            target_selector: None,
            new_value: None,
            reason: None,
            actor: ActorKind::User,
            authority: CorrectionAuthority::User,
            effective_at_ms: None,
            applies_valid_from_ms: None,
            applies_valid_to_ms: None,
            cascade_policy: None,
            metadata_json: None,
        },
        12,
    );
    store.add_correction(&correction).unwrap();
    drop(store);

    let reopened = MemoryStore::open(&dir, CollectionOptions::default()).unwrap();
    assert_eq!(reopened.path, dir);
    let _ = std::fs::remove_dir_all(&reopened.path);
}

#[test]
fn memory_store_preserves_episode_actor_in_retrieved_provenance() {
    let _guard = crate::TEST_STORE_MUTEX.lock().unwrap();
    let dir = temp_dir("retrieved_actor_provenance");
    let store = MemoryStore::create(&dir, 3, CollectionOptions::default()).unwrap();
    store
        .ingest_episode(
            EpisodeInput {
                id: Some("ep_assistant".to_string()),
                scope: scope(),
                visibility: Visibility::Private,
                policy_tags: Vec::new(),
                source_kind: SourceKind::AssistantMessage,
                actor: ActorKind::Assistant,
                sequence_no: 1,
                event_time_ms: Some(10),
                valid_from_ms: None,
                valid_to_ms: None,
                raw_text: "El proyecto sigue activo.".to_string(),
                blob_ref: None,
                mime_type: Some("text/plain".to_string()),
                causal_parent_ids: Vec::new(),
                metadata_json: None,
            },
            11,
            &ChunkOptions::default(),
        )
        .unwrap();

    let hits = store
        .keyword_search_spans(&scope(), "proyecto", 1, 10, Some(20))
        .unwrap();

    assert_eq!(hits.len(), 1);
    assert_eq!(hits[0].span.provenance[0].actor, Some(ActorKind::Assistant));
    let context = crate::build_context(
        &hits,
        crate::ContextOptions {
            token_budget: 128,
            include_provenance: true,
        },
    );
    assert!(context.body.contains("source_actor: assistant"));
    let _ = std::fs::remove_dir_all(&store.path);
}

#[test]
fn memory_store_ingests_artifact_text_as_keyword_searchable_spans() {
    let _guard = crate::TEST_STORE_MUTEX.lock().unwrap();
    let dir = temp_dir("artifact_text");
    let store = MemoryStore::create(&dir, 3, CollectionOptions::default()).unwrap();
    let artifact = ArtifactRecord {
        id: "artifact_text".to_string(),
        scope: scope(),
        status: MemoryStatus::Active,
        visibility: Visibility::Private,
        policy_tags: Vec::new(),
        artifact_kind: ArtifactKind::File,
        title: "notes.md".to_string(),
        uri: Some("file:///notes.md".to_string()),
        blob_ref: None,
        mime_type: Some("text/markdown".to_string()),
        content_hash: "artifact_hash".to_string(),
        source_created_at_ms: None,
        source_modified_at_ms: None,
        created_at_ms: 20,
        ingested_at_ms: 20,
        valid_from_ms: Some(20),
        valid_to_ms: None,
        extracted_text_ref: None,
        metadata_json: None,
    };
    let ingested = store
        .ingest_artifact_text(
            artifact,
            "Artifact text contains RARE-ARTIFACT-KEY.",
            &ChunkOptions {
                max_chars: 200,
                overlap_chars: 0,
                chunker_version: "test".to_string(),
            },
        )
        .unwrap();
    assert_eq!(ingested.spans.len(), 1);
    assert_eq!(ingested.spans[0].source_id, "artifact_text");
    let hits = store
        .keyword_search_spans(&scope(), "RARE-ARTIFACT-KEY", 10, 100, Some(20))
        .unwrap();
    assert_eq!(hits.len(), 1);
    assert_eq!(hits[0].span.source_id, "artifact_text");
    let _ = std::fs::remove_dir_all(&store.path);
}

#[test]
fn memory_store_artifact_limit_applies_after_scope_filtering() {
    let _guard = crate::TEST_STORE_MUTEX.lock().unwrap();
    let dir = temp_dir("artifact_limit_after_filtering");
    let store = MemoryStore::create(&dir, 3, CollectionOptions::default()).unwrap();
    let mut target_scope = scope();
    target_scope.user_id = Some("target_user".to_string());
    let mut other_scope = scope();
    other_scope.user_id = Some("other_user".to_string());

    for i in 0..MAX_VECTOR_QUERY_TOPK {
        store
            .append_artifact(&ArtifactRecord {
                id: format!("artifact_other_{i}"),
                scope: other_scope.clone(),
                status: MemoryStatus::Active,
                visibility: Visibility::Private,
                policy_tags: Vec::new(),
                artifact_kind: ArtifactKind::File,
                title: format!("other-{i}.md"),
                uri: None,
                blob_ref: None,
                mime_type: Some("text/markdown".to_string()),
                content_hash: format!("artifact_other_hash_{i}"),
                source_created_at_ms: None,
                source_modified_at_ms: None,
                created_at_ms: 10,
                ingested_at_ms: 10,
                valid_from_ms: Some(10),
                valid_to_ms: None,
                extracted_text_ref: None,
                metadata_json: None,
            })
            .unwrap();
    }
    store
        .append_artifact(&ArtifactRecord {
            id: "artifact_target_runbook".to_string(),
            scope: target_scope.clone(),
            status: MemoryStatus::Active,
            visibility: Visibility::Private,
            policy_tags: Vec::new(),
            artifact_kind: ArtifactKind::File,
            title: "target-runbook.md".to_string(),
            uri: None,
            blob_ref: None,
            mime_type: Some("text/markdown".to_string()),
            content_hash: "artifact_target_hash".to_string(),
            source_created_at_ms: None,
            source_modified_at_ms: None,
            created_at_ms: 20,
            ingested_at_ms: 20,
            valid_from_ms: Some(20),
            valid_to_ms: None,
            extracted_text_ref: None,
            metadata_json: None,
        })
        .unwrap();

    let artifacts = store.scan_artifacts(&target_scope, 1, Some(30)).unwrap();
    assert_eq!(artifacts.len(), 1);
    assert_eq!(artifacts[0].id, "artifact_target_runbook");
    let _ = std::fs::remove_dir_all(&store.path);
}

#[test]
fn memory_store_keyword_search_chunks_large_term_queries() {
    let _guard = crate::TEST_STORE_MUTEX.lock().unwrap();
    let dir = temp_dir("keyword_many_terms");
    let store = MemoryStore::create(&dir, 3, CollectionOptions::default()).unwrap();

    let mut span = span_record("many_terms_span", MemoryStatus::Active, Some(1));
    span.text = "term39 should be found".to_string();
    span.lexical_text = span.text.clone();
    store.append_span(&span, Some(&[1.0, 0.0, 0.0])).unwrap();

    let query = (0..40)
        .map(|i| format!("term{i}"))
        .collect::<Vec<_>>()
        .join(" ");
    let hits = store
        .keyword_search_spans(&scope(), &query, 10, 100, Some(1))
        .unwrap();

    assert_eq!(hits.len(), 1);
    assert_eq!(hits[0].span.id, "many_terms_span");
    let _ = std::fs::remove_dir_all(&store.path);
}

#[test]
fn memory_store_keyword_search_chunks_large_span_id_fetches() {
    let _guard = crate::TEST_STORE_MUTEX.lock().unwrap();
    let dir = temp_dir("keyword_many_ids");
    let store = MemoryStore::create(&dir, 3, CollectionOptions::default()).unwrap();

    for i in 0..40 {
        let mut span = span_record(
            &format!("many_ids_span_{i:02}"),
            MemoryStatus::Active,
            Some(1),
        );
        span.text = format!("alpha shared memory {i}");
        span.lexical_text = span.text.clone();
        store.append_span(&span, Some(&[1.0, 0.0, 0.0])).unwrap();
    }

    let hits = store
        .keyword_search_spans(&scope(), "alpha", 40, 100, Some(1))
        .unwrap();

    assert_eq!(hits.len(), 40);
    let _ = std::fs::remove_dir_all(&store.path);
}

#[test]
fn memory_store_completes_span_evidence_with_neighbors() {
    let _guard = crate::TEST_STORE_MUTEX.lock().unwrap();
    let dir = temp_dir("span_neighbors");
    let store = MemoryStore::create(&dir, 3, CollectionOptions::default()).unwrap();

    let mut before = span_record("span_before", MemoryStatus::Active, Some(1));
    before.span_index = 0;
    let mut middle = span_record("span_middle", MemoryStatus::Active, Some(1));
    middle.span_index = 1;
    let mut after = span_record("span_after", MemoryStatus::Active, Some(1));
    after.span_index = 2;
    for span in [&before, &middle, &after] {
        store.append_span(span, Some(&[1.0, 0.0, 0.0])).unwrap();
    }

    let completed = store
        .complete_span_evidence(
            &scope(),
            &[SpanSearchHit {
                span: middle,
                score: 1.0,
            }],
            1,
            1,
            100,
            Some(2),
        )
        .unwrap();
    let ids = completed
        .iter()
        .map(|hit| hit.span.id.as_str())
        .collect::<Vec<_>>();
    assert_eq!(ids, vec!["span_before", "span_middle", "span_after"]);
    let _ = std::fs::remove_dir_all(&store.path);
}

#[test]
fn memory_store_scan_span_limit_applies_after_scope_filtering() {
    let _guard = crate::TEST_STORE_MUTEX.lock().unwrap();
    let dir = temp_dir("span_scan_limit_after_filtering");
    let store = MemoryStore::create(&dir, 3, CollectionOptions::default()).unwrap();
    let mut target_scope = scope();
    target_scope.user_id = Some("target_user".to_string());
    let mut other_scope = scope();
    other_scope.user_id = Some("other_user".to_string());

    for i in 0..MAX_VECTOR_QUERY_TOPK {
        let mut span = span_record(&format!("span_other_{i}"), MemoryStatus::Active, Some(1));
        span.scope = other_scope.clone();
        store.append_span(&span, Some(&[1.0, 0.0, 0.0])).unwrap();
    }
    let mut target = span_record("span_target_proof", MemoryStatus::Active, Some(1));
    target.scope = target_scope.clone();
    store.append_span(&target, Some(&[1.0, 0.0, 0.0])).unwrap();

    let spans = store.scan_spans(&target_scope, 1, Some(2)).unwrap();
    assert_eq!(spans.len(), 1);
    assert_eq!(spans[0].id, "span_target_proof");
    let _ = std::fs::remove_dir_all(&store.path);
}

#[test]
fn memory_store_queries_persisted_spans_and_applies_corrections() {
    let _guard = crate::TEST_STORE_MUTEX.lock().unwrap();
    let dir = temp_dir("query_spans");
    let store = MemoryStore::create(&dir, 3, CollectionOptions::default()).unwrap();
    let mut query_scope = scope();
    query_scope.user_id = Some("user_1".to_string());
    let mut other_scope = scope();
    other_scope.user_id = Some("user_2".to_string());
    let mut active = span_record("active", MemoryStatus::Active, Some(1));
    active.scope = query_scope.clone();
    let mut future = span_record("future", MemoryStatus::Active, Some(100));
    future.scope = query_scope.clone();
    let mut tombstoned = span_record("gone", MemoryStatus::Tombstoned, Some(1));
    tombstoned.scope = query_scope.clone();
    let mut other_user = span_record("other", MemoryStatus::Active, Some(1));
    other_user.scope = other_scope.clone();
    store.append_span(&active, Some(&[1.0, 0.0, 0.0])).unwrap();
    store.append_span(&future, Some(&[1.0, 0.0, 0.0])).unwrap();
    store
        .append_span(&tombstoned, Some(&[1.0, 0.0, 0.0]))
        .unwrap();
    store
        .append_span(&other_user, Some(&[1.0, 0.0, 0.0]))
        .unwrap();
    drop(store);

    let reopened = MemoryStore::open(&dir, CollectionOptions::default()).unwrap();
    let hits = reopened
        .query_spans(&query_scope, vec![1.0, 0.0, 0.0], 10, Some(10))
        .unwrap();
    assert_eq!(hits.len(), 1);
    assert_eq!(hits[0].span.id, "active");

    let keyword_hits = reopened
        .keyword_search_spans(&query_scope, "active", 10, 100, Some(10))
        .unwrap();
    assert_eq!(keyword_hits.len(), 1);
    assert_eq!(keyword_hits[0].span.id, "active");

    let hybrid_hits = reopened
        .hybrid_search_spans(
            &query_scope,
            vec![1.0, 0.0, 0.0],
            "active",
            10,
            100,
            Some(10),
        )
        .unwrap();
    assert_eq!(hybrid_hits.len(), 1);
    assert_eq!(hybrid_hits[0].span.id, "active");

    let recall_20_hits = reopened
        .query_spans(&query_scope, vec![1.0, 0.0, 0.0], 20, Some(10))
        .unwrap();
    assert_eq!(recall_20_hits.len(), 1);
    assert_eq!(recall_20_hits[0].span.id, "active");

    let correction = crate::ingest::add_correction(
        CorrectionInput {
            id: Some("corr_query".to_string()),
            scope: query_scope.clone(),
            visibility: Visibility::Private,
            policy_tags: Vec::new(),
            operation: CorrectionOperation::Tombstone,
            target_type: "span".to_string(),
            target_ids: vec!["active".to_string()],
            target_selector: None,
            new_value: None,
            reason: None,
            actor: ActorKind::User,
            authority: CorrectionAuthority::User,
            effective_at_ms: None,
            applies_valid_from_ms: None,
            applies_valid_to_ms: None,
            cascade_policy: None,
            metadata_json: None,
        },
        12,
    );
    for i in 0..DEFAULT_CORRECTION_SCAN_LIMIT {
        let irrelevant = crate::ingest::add_correction(
            CorrectionInput {
                id: Some(format!("corr_irrelevant_{i}")),
                scope: other_scope.clone(),
                visibility: Visibility::Private,
                policy_tags: Vec::new(),
                operation: CorrectionOperation::Tombstone,
                target_type: "span".to_string(),
                target_ids: vec!["active".to_string()],
                target_selector: None,
                new_value: None,
                reason: None,
                actor: ActorKind::User,
                authority: CorrectionAuthority::User,
                effective_at_ms: None,
                applies_valid_from_ms: None,
                applies_valid_to_ms: None,
                cascade_policy: None,
                metadata_json: None,
            },
            12,
        );
        reopened.add_correction(&irrelevant).unwrap();
    }
    reopened.add_correction(&correction).unwrap();
    let historical_hits = reopened
        .query_spans(&query_scope, vec![1.0, 0.0, 0.0], 10, Some(10))
        .unwrap();
    assert_eq!(historical_hits.len(), 1);

    let hits = reopened
        .query_spans(&query_scope, vec![1.0, 0.0, 0.0], 10, Some(12))
        .unwrap();
    assert!(hits.is_empty());

    let hits = reopened
        .query_spans_with_corrections(
            &query_scope,
            vec![1.0, 0.0, 0.0],
            10,
            Some(12),
            &[correction],
        )
        .unwrap();
    assert!(hits.is_empty());
    let _ = std::fs::remove_dir_all(&reopened.path);
}

#[test]
fn memory_store_vector_span_limit_applies_after_scope_filtering() {
    let _guard = crate::TEST_STORE_MUTEX.lock().unwrap();
    let dir = temp_dir("span_vector_limit_after_filtering");
    let store = MemoryStore::create(&dir, 3, CollectionOptions::default()).unwrap();
    let mut target_scope = scope();
    target_scope.user_id = Some("target_user".to_string());
    let mut other_scope = scope();
    other_scope.user_id = Some("other_user".to_string());

    for i in 0..MAX_VECTOR_QUERY_TOPK {
        let mut span = span_record(&format!("span_other_{i}"), MemoryStatus::Active, Some(1));
        span.scope = other_scope.clone();
        store.append_span(&span, Some(&[1.0, 0.0, 0.0])).unwrap();
    }
    let mut target = span_record("span_target_vector", MemoryStatus::Active, Some(1));
    target.scope = target_scope.clone();
    store.append_span(&target, Some(&[1.0, 0.0, 0.0])).unwrap();

    let hits = store
        .query_spans(&target_scope, vec![1.0, 0.0, 0.0], 1, Some(2))
        .unwrap();
    assert_eq!(hits.len(), 1);
    assert_eq!(hits[0].span.id, "span_target_vector");
    let _ = std::fs::remove_dir_all(&store.path);
}

#[test]
fn memory_store_span_selector_tombstone_survives_future_correction_saturation() {
    let _guard = crate::TEST_STORE_MUTEX.lock().unwrap();
    let dir = temp_dir("span_selector_future_saturation");
    let store = MemoryStore::create(&dir, 3, CollectionOptions::default()).unwrap();
    let mut target_scope = scope();
    target_scope.user_id = Some("target_user".to_string());
    let mut target = span_record("span_target_selector", MemoryStatus::Active, Some(1));
    target.scope = target_scope.clone();
    target.text = "Runbook token SELECTOR-TOMBSTONE.".to_string();
    target.lexical_text = target.text.clone();
    store.append_span(&target, Some(&[1.0, 0.0, 0.0])).unwrap();

    for i in 0..DEFAULT_CORRECTION_SCAN_LIMIT {
        let correction = crate::ingest::add_correction(
            CorrectionInput {
                id: Some(format!("corr_future_selector_{i}")),
                scope: target_scope.clone(),
                visibility: Visibility::Private,
                policy_tags: Vec::new(),
                operation: CorrectionOperation::Tombstone,
                target_type: "span".to_string(),
                target_ids: Vec::new(),
                target_selector: Some("SELECTOR-TOMBSTONE".to_string()),
                new_value: None,
                reason: None,
                actor: ActorKind::User,
                authority: CorrectionAuthority::User,
                effective_at_ms: Some(100),
                applies_valid_from_ms: None,
                applies_valid_to_ms: None,
                cascade_policy: None,
                metadata_json: None,
            },
            100,
        );
        store.add_correction(&correction).unwrap();
    }
    let tombstone = crate::ingest::add_correction(
        CorrectionInput {
            id: Some("corr_target_selector_deleted".to_string()),
            scope: target_scope.clone(),
            visibility: Visibility::Private,
            policy_tags: Vec::new(),
            operation: CorrectionOperation::Tombstone,
            target_type: "span".to_string(),
            target_ids: Vec::new(),
            target_selector: Some("SELECTOR-TOMBSTONE".to_string()),
            new_value: None,
            reason: None,
            actor: ActorKind::User,
            authority: CorrectionAuthority::User,
            effective_at_ms: Some(12),
            applies_valid_from_ms: None,
            applies_valid_to_ms: None,
            cascade_policy: None,
            metadata_json: None,
        },
        12,
    );
    store.add_correction(&tombstone).unwrap();

    let historical = store
        .query_spans(&target_scope, vec![1.0, 0.0, 0.0], 10, Some(10))
        .unwrap();
    assert_eq!(historical.len(), 1);
    let current = store
        .query_spans(&target_scope, vec![1.0, 0.0, 0.0], 10, Some(12))
        .unwrap();
    assert!(current.is_empty());
    let _ = std::fs::remove_dir_all(&store.path);
}
