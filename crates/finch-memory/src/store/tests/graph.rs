use super::*;

#[test]
fn memory_store_persists_profile_views_by_scope_and_time() {
    let _guard = crate::TEST_STORE_MUTEX.lock().unwrap();
    let dir = temp_dir("profiles");
    let store = MemoryStore::create(&dir, 3, CollectionOptions::default()).unwrap();
    let mut user_1 = scope();
    user_1.user_id = Some("user_1".to_string());
    store
        .add_profile(ProfileInput {
            id: Some("profile_user_1".to_string()),
            scope: user_1.clone(),
            visibility: Visibility::Private,
            policy_tags: Vec::new(),
            subject_id: Some("user_1".to_string()),
            profile_key: "style".to_string(),
            profile_text: "Prefers compact Rust examples.".to_string(),
            value_json: Some(r#""compact""#.to_string()),
            evidence_claim_ids: vec!["claim_user_1".to_string()],
            source_span_ids: Vec::new(),
            generated_at_ms: 20,
            generator_version: "manual".to_string(),
            valid_from_ms: Some(20),
            valid_to_ms: None,
            correction_watermark: 20,
        })
        .unwrap();
    store
        .add_profile(ProfileInput {
            id: Some("profile_user_2".to_string()),
            scope: {
                let mut scope = scope();
                scope.user_id = Some("user_2".to_string());
                scope
            },
            visibility: Visibility::Private,
            policy_tags: Vec::new(),
            subject_id: Some("user_2".to_string()),
            profile_key: "style".to_string(),
            profile_text: "Prefers verbose examples.".to_string(),
            value_json: Some(r#""verbose""#.to_string()),
            evidence_claim_ids: Vec::new(),
            source_span_ids: Vec::new(),
            generated_at_ms: 20,
            generator_version: "manual".to_string(),
            valid_from_ms: Some(20),
            valid_to_ms: Some(30),
            correction_watermark: 20,
        })
        .unwrap();
    drop(store);

    let reopened = MemoryStore::open(&dir, CollectionOptions::default()).unwrap();
    let profiles = reopened.scan_profiles(&user_1, 100, Some(40)).unwrap();
    assert_eq!(profiles.len(), 1);
    assert_eq!(profiles[0].id, "profile_user_1");
    assert!(profiles[0].profile_text.contains("compact"));
    let _ = std::fs::remove_dir_all(&reopened.path);
}

#[test]
fn memory_store_profile_limit_applies_after_scope_filtering() {
    let _guard = crate::TEST_STORE_MUTEX.lock().unwrap();
    let dir = temp_dir("profile_scope_limit");
    let store = MemoryStore::create(&dir, 3, CollectionOptions::default()).unwrap();
    let mut target_scope = scope();
    target_scope.user_id = Some("target_user".to_string());
    let mut other_scope = scope();
    other_scope.user_id = Some("other_user".to_string());

    for id in ["profile_other_a", "profile_other_b"] {
        store
            .add_profile(ProfileInput {
                id: Some(id.to_string()),
                scope: other_scope.clone(),
                visibility: Visibility::Private,
                policy_tags: Vec::new(),
                subject_id: Some("other_user".to_string()),
                profile_key: "style".to_string(),
                profile_text: "Prefers verbose examples.".to_string(),
                value_json: Some(r#""verbose""#.to_string()),
                evidence_claim_ids: Vec::new(),
                source_span_ids: Vec::new(),
                generated_at_ms: 10,
                generator_version: "manual".to_string(),
                valid_from_ms: Some(10),
                valid_to_ms: None,
                correction_watermark: 10,
            })
            .unwrap();
    }

    store
        .add_profile(ProfileInput {
            id: Some("profile_target_style".to_string()),
            scope: target_scope.clone(),
            visibility: Visibility::Private,
            policy_tags: Vec::new(),
            subject_id: Some("target_user".to_string()),
            profile_key: "style".to_string(),
            profile_text: "Prefers concise state summaries.".to_string(),
            value_json: Some(r#""concise""#.to_string()),
            evidence_claim_ids: vec!["claim_target_style".to_string()],
            source_span_ids: Vec::new(),
            generated_at_ms: 20,
            generator_version: "manual".to_string(),
            valid_from_ms: Some(20),
            valid_to_ms: None,
            correction_watermark: 20,
        })
        .unwrap();

    let profiles = store.scan_profiles(&target_scope, 1, Some(30)).unwrap();
    assert_eq!(profiles.len(), 1);
    assert_eq!(profiles[0].id, "profile_target_style");
    assert!(profiles[0].profile_text.contains("concise"));

    let _ = std::fs::remove_dir_all(&store.path);
}

#[test]
fn memory_store_persists_entities_and_expands_edges_one_hop() {
    let _guard = crate::TEST_STORE_MUTEX.lock().unwrap();
    let dir = temp_dir("graph");
    let store = MemoryStore::create(&dir, 3, CollectionOptions::default()).unwrap();
    let mut user_1 = scope();
    user_1.user_id = Some("user_1".to_string());
    store
        .add_entity(
            EntityInput {
                id: Some("entity_finch".to_string()),
                scope: user_1.clone(),
                visibility: Visibility::Private,
                policy_tags: Vec::new(),
                entity_type: "project".to_string(),
                canonical_name: "Finch".to_string(),
                aliases: vec!["finch-db".to_string()],
                source_claim_ids: Vec::new(),
                merge_parent_ids: Vec::new(),
                split_from_id: None,
                confidence: Some(1.0),
            },
            Some(&[1.0, 0.0, 0.0]),
        )
        .unwrap();
    store
        .add_entity(
            EntityInput {
                id: Some("entity_memory".to_string()),
                scope: user_1.clone(),
                visibility: Visibility::Private,
                policy_tags: Vec::new(),
                entity_type: "feature".to_string(),
                canonical_name: "finch-memory".to_string(),
                aliases: Vec::new(),
                source_claim_ids: Vec::new(),
                merge_parent_ids: Vec::new(),
                split_from_id: None,
                confidence: Some(1.0),
            },
            Some(&[0.0, 1.0, 0.0]),
        )
        .unwrap();
    store
        .add_entity(
            EntityInput {
                id: Some("entity_context".to_string()),
                scope: user_1.clone(),
                visibility: Visibility::Private,
                policy_tags: Vec::new(),
                entity_type: "concept".to_string(),
                canonical_name: "context packing".to_string(),
                aliases: Vec::new(),
                source_claim_ids: Vec::new(),
                merge_parent_ids: Vec::new(),
                split_from_id: None,
                confidence: Some(1.0),
            },
            Some(&[0.0, 0.0, 1.0]),
        )
        .unwrap();
    store
        .add_edge(EdgeInput {
            id: Some("edge_project_feature".to_string()),
            scope: user_1.clone(),
            visibility: Visibility::Private,
            policy_tags: Vec::new(),
            src_entity_id: "entity_finch".to_string(),
            dst_entity_id: "entity_memory".to_string(),
            relation_type: "has_feature".to_string(),
            claim_id: None,
            source_span_ids: Vec::new(),
            valid_from_ms: Some(10),
            valid_to_ms: None,
            confidence: Some(0.9),
        })
        .unwrap();
    store
        .add_edge(EdgeInput {
            id: Some("edge_feature_concept".to_string()),
            scope: user_1.clone(),
            visibility: Visibility::Private,
            policy_tags: Vec::new(),
            src_entity_id: "entity_memory".to_string(),
            dst_entity_id: "entity_context".to_string(),
            relation_type: "uses".to_string(),
            claim_id: None,
            source_span_ids: Vec::new(),
            valid_from_ms: Some(10),
            valid_to_ms: None,
            confidence: Some(0.8),
        })
        .unwrap();
    drop(store);

    let reopened = MemoryStore::open(&dir, CollectionOptions::default()).unwrap();
    let entities = reopened.scan_entities(&user_1, 100).unwrap();
    assert_eq!(entities.len(), 3);
    let edges = reopened
        .expand_edges_one_hop(&user_1, &["entity_finch".to_string()], 100, Some(20))
        .unwrap();
    assert_eq!(edges.len(), 1);
    assert_eq!(edges[0].dst_entity_id, "entity_memory");
    let ranked = reopened
        .expand_edges_ranked(&user_1, &["entity_finch".to_string()], 2, 100, Some(20))
        .unwrap();
    assert_eq!(ranked.len(), 2);
    assert_eq!(ranked[0].edge.id, "edge_project_feature");
    assert_eq!(ranked[0].depth, 1);
    assert_eq!(ranked[1].edge.id, "edge_feature_concept");
    assert_eq!(ranked[1].depth, 2);
    let _ = std::fs::remove_dir_all(&reopened.path);
}

#[test]
fn memory_store_edge_limit_applies_after_scope_filtering() {
    let _guard = crate::TEST_STORE_MUTEX.lock().unwrap();
    let dir = temp_dir("edge_scope_limit");
    let store = MemoryStore::create(&dir, 3, CollectionOptions::default()).unwrap();
    let mut target_scope = scope();
    target_scope.user_id = Some("target_user".to_string());
    let mut other_scope = scope();
    other_scope.user_id = Some("other_user".to_string());

    for i in 0..MAX_VECTOR_QUERY_TOPK {
        store
            .add_edge(EdgeInput {
                id: Some(format!("edge_other_{i}")),
                scope: other_scope.clone(),
                visibility: Visibility::Private,
                policy_tags: Vec::new(),
                src_entity_id: "entity_seed".to_string(),
                dst_entity_id: format!("entity_other_{i}"),
                relation_type: "mentions".to_string(),
                claim_id: None,
                source_span_ids: Vec::new(),
                valid_from_ms: Some(10),
                valid_to_ms: None,
                confidence: Some(0.5),
            })
            .unwrap();
    }
    store
        .add_edge(EdgeInput {
            id: Some("edge_target_relation".to_string()),
            scope: target_scope.clone(),
            visibility: Visibility::Private,
            policy_tags: Vec::new(),
            src_entity_id: "entity_seed".to_string(),
            dst_entity_id: "entity_target".to_string(),
            relation_type: "owns".to_string(),
            claim_id: None,
            source_span_ids: Vec::new(),
            valid_from_ms: Some(20),
            valid_to_ms: None,
            confidence: Some(1.0),
        })
        .unwrap();

    let edges = store
        .expand_edges_one_hop(&target_scope, &["entity_seed".to_string()], 1, Some(30))
        .unwrap();
    assert_eq!(edges.len(), 1);
    assert_eq!(edges[0].id, "edge_target_relation");
    let _ = std::fs::remove_dir_all(&store.path);
}

#[test]
fn memory_store_entity_limit_applies_after_scope_filtering() {
    let _guard = crate::TEST_STORE_MUTEX.lock().unwrap();
    let dir = temp_dir("entity_scope_limit");
    let store = MemoryStore::create(&dir, 3, CollectionOptions::default()).unwrap();
    let mut target_scope = scope();
    target_scope.user_id = Some("target_user".to_string());
    let mut other_scope = scope();
    other_scope.user_id = Some("other_user".to_string());

    for id in ["entity_other_a", "entity_other_b"] {
        store
            .add_entity(
                EntityInput {
                    id: Some(id.to_string()),
                    scope: other_scope.clone(),
                    visibility: Visibility::Private,
                    policy_tags: Vec::new(),
                    entity_type: "project".to_string(),
                    canonical_name: id.to_string(),
                    aliases: Vec::new(),
                    source_claim_ids: vec![format!("claim_{id}")],
                    merge_parent_ids: Vec::new(),
                    split_from_id: None,
                    confidence: Some(1.0),
                },
                None,
            )
            .unwrap();
    }

    store
        .add_entity(
            EntityInput {
                id: Some("entity_finch_memory".to_string()),
                scope: target_scope.clone(),
                visibility: Visibility::Private,
                policy_tags: Vec::new(),
                entity_type: "project".to_string(),
                canonical_name: "Finch Memory".to_string(),
                aliases: vec!["memory substrate".to_string()],
                source_claim_ids: vec!["claim_memory_alias".to_string()],
                merge_parent_ids: Vec::new(),
                split_from_id: None,
                confidence: Some(1.0),
            },
            None,
        )
        .unwrap();

    let entities = store.scan_entities(&target_scope, 1).unwrap();
    assert_eq!(entities.len(), 1);
    assert_eq!(entities[0].id, "entity_finch_memory");
    assert_eq!(entities[0].aliases, vec!["memory substrate".to_string()]);

    let _ = std::fs::remove_dir_all(&store.path);
}
