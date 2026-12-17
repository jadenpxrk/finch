use super::*;
use crate::store::lifecycle::{
    correction_targets_claim, materialized_rule_value, replacement_claim_from_correction,
};
use crate::store::state_records::{state_record_from_claim, SetMemberRemovals};

#[test]
fn fixed_rule_value_takes_precedence_over_copy_template() {
    let _guard = crate::TEST_STORE_MUTEX.lock().unwrap();
    let dir = temp_dir("fixed_rule_value_precedence");
    let store = EvidencedStore::create(&dir, 3).unwrap();
    let mut input = make_derived_rule_inputs();
    input.value = Some("resultado fijo".to_string());
    input.value_template = Some("{value}".to_string());
    let rule = store.add_rule(input).unwrap();
    let trigger = make_claim(
        &scope(),
        "claim_trigger_value",
        "proyecto",
        "responsable",
        Some("valor del disparador"),
        10,
        (ClaimKind::Fact, ClaimPolarity::Affirmative),
    );

    let (value, polarity, _) = materialized_rule_value(&rule, &trigger, false).unwrap();
    assert_eq!(value.as_deref(), Some("resultado fijo"));
    assert_eq!(polarity, ClaimPolarity::Affirmative);

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn equal_time_lifecycle_state_has_one_authoritative_winner() {
    let scope = scope();
    let direct = make_claim(
        &scope,
        "z_direct",
        "servicio",
        "contacto",
        Some("Ana"),
        10,
        (ClaimKind::Fact, ClaimPolarity::Affirmative),
    );
    let mut derived = direct.clone();
    derived.id = "a_derived".to_string();
    derived.object_value = Some("Béa".to_string());
    derived.asserted_by = "extractor_derived".to_string();
    let mut unsupported = direct.clone();
    unsupported.id = "a_unsupported".to_string();
    unsupported.object_value = None;
    unsupported.polarity = ClaimPolarity::Uncertain;
    let mut tombstone = direct.clone();
    tombstone.id = "a_tombstone".to_string();
    tombstone.object_value = None;
    tombstone.status = MemoryStatus::Tombstoned;

    let current = resolve_current_claims(
        vec![direct, derived, unsupported, tombstone.clone()],
        usize::MAX,
    );
    assert_eq!(current.len(), 1);
    assert_eq!(current[0].id, tombstone.id);

    let later = make_claim(
        &scope,
        "later_direct",
        "servicio",
        "contacto",
        Some("Clara"),
        20,
        (ClaimKind::Fact, ClaimPolarity::Affirmative),
    );
    let restored = resolve_current_claims(vec![tombstone, later.clone()], usize::MAX);
    assert_eq!(restored.len(), 1);
    assert_eq!(restored[0].id, later.id);
}

#[test]
fn retracted_claim_projects_closed_tombstone_state() {
    let scope = scope();
    let claim = make_claim(
        &scope,
        "claim_retracted",
        "service",
        "endpoint",
        Some("legacy"),
        10,
        (ClaimKind::Fact, ClaimPolarity::Affirmative),
    );
    let mut correction = crate::ingest::add_correction(
        CorrectionInput {
            id: Some("correction_retracted".to_string()),
            scope,
            visibility: Visibility::Private,
            policy_tags: Vec::new(),
            operation: CorrectionOperation::Retract,
            target_type: "claim".to_string(),
            target_ids: vec![claim.id.clone()],
            target_selector: None,
            new_value: None,
            reason: None,
            actor: ActorKind::User,
            authority: CorrectionAuthority::User,
            effective_at_ms: Some(20),
            applies_valid_from_ms: None,
            applies_valid_to_ms: None,
            cascade_policy: None,
            metadata_json: None,
        },
        20,
    );
    correction.source_span_ids = vec!["span_retraction".to_string()];
    correction.source_episode_ids = vec!["episode_retraction".to_string()];

    let corrected = apply_corrections_to_claims(vec![claim], &[], &[correction], Some(20));
    assert_eq!(corrected[0].status, MemoryStatus::Retracted);
    assert_eq!(
        state_record_from_claim(corrected[0].clone(), &BTreeMap::new(), 20).state_kind,
        StateRecordKind::Tombstone
    );
    assert_eq!(
        support_contract_for_claims(&corrected, &[] as &[SetStateRecord]).state,
        AnswerSupportState::Deleted
    );
}

#[test]
fn canonical_slot_correction_suppresses_all_earlier_versions_and_allows_later_evidence() {
    let _guard = crate::TEST_STORE_MUTEX.lock().unwrap();
    let dir = temp_dir("canonical_slot_correction_lifecycle");
    let store = EvidencedStore::create(&dir, 3).unwrap();
    let scope = scope();
    let first = make_claim(
        &scope,
        "service_contact_first",
        "servicio",
        "contacto",
        Some("Ana"),
        5,
        (ClaimKind::Fact, ClaimPolarity::Affirmative),
    );
    let second = make_claim(
        &scope,
        "service_contact_second",
        "servicio",
        "contacto",
        Some("Bea"),
        10,
        (ClaimKind::Fact, ClaimPolarity::Affirmative),
    );
    store.append_claim(&first, None).unwrap();
    store.append_claim(&second, None).unwrap();
    let slot_id = store
        .scan_slots(&scope, usize::MAX, Some(10))
        .unwrap()
        .into_iter()
        .find(|slot| slot.predicate.as_deref() == Some("contacto"))
        .unwrap()
        .slot_key;
    let mut correction = crate::ingest::add_correction(
        CorrectionInput {
            id: Some("delete_service_contact_slot".to_string()),
            scope: scope.clone(),
            visibility: Visibility::Private,
            policy_tags: Vec::new(),
            operation: CorrectionOperation::Tombstone,
            target_type: "claim".to_string(),
            target_ids: vec![second.id.clone()],
            target_selector: None,
            new_value: None,
            reason: None,
            actor: ActorKind::User,
            authority: CorrectionAuthority::User,
            effective_at_ms: Some(20),
            applies_valid_from_ms: None,
            applies_valid_to_ms: None,
            cascade_policy: None,
            metadata_json: None,
        },
        20,
    );
    correction.target_match = CorrectionTargetMatch::CanonicalSlot;
    correction.target_subject_key = Some(canonical_slot_part("servicio"));
    correction.target_predicate_key = Some(canonical_slot_part("contacto"));
    correction.target_slot_id = Some(slot_id.clone());
    store.add_correction(&correction).unwrap();

    let deleted = store
        .scan_state_records(&scope, state_scan(20, Some(20)))
        .unwrap();
    assert!(deleted.iter().any(|state| {
        state.slot_id.as_ref() == Some(&slot_id)
            && matches!(state.state_kind, StateRecordKind::Tombstone)
    }));
    assert!(!deleted.iter().any(|state| {
        state.slot_id.as_ref() == Some(&slot_id)
            && matches!(state.state_kind, StateRecordKind::Current)
    }));

    let current_read = store
        .project_answer_ready_state(
            &scope,
            &AnswerReadyStateRequest {
                selections: &[StateReadSelection {
                    slot_id: slot_id.clone(),
                    view: StateReadView::Current,
                    role: StateReadRole::AnswerTarget,
                }],
                ..answer_request("contact-current", "現在の連絡先", &[], 20, 20, Some(20))
            },
        )
        .unwrap();
    assert_eq!(current_read.support.slots[0].view, StateReadView::Current);
    assert_eq!(
        current_read.support.slots[0].state,
        AnswerSupportState::Deleted
    );
    let current_context =
        build_answer_ready_state_context(&[], &current_read, &[], &[], ContextOptions::default());
    assert!(current_context.body.contains("read_view: current"));
    assert!(current_context.body.contains("answer_disposition: refuse"));

    let timeline_read = store
        .project_answer_ready_state(
            &scope,
            &AnswerReadyStateRequest {
                selections: &[StateReadSelection {
                    slot_id: slot_id.clone(),
                    view: StateReadView::Timeline,
                    role: StateReadRole::AnswerTarget,
                }],
                ..answer_request("contact-timeline", "連絡先の履歴", &[], 20, 20, Some(20))
            },
        )
        .unwrap();
    assert_eq!(timeline_read.support.slots[0].view, StateReadView::Timeline);
    assert_eq!(
        timeline_read.support.slots[0].state,
        AnswerSupportState::Supported
    );
    let timeline_context =
        build_answer_ready_state_context(&[], &timeline_read, &[], &[], ContextOptions::default());
    assert!(timeline_context.body.contains("read_view: timeline"));
    assert!(timeline_context.body.contains("answer_disposition: answer"));
    assert!(timeline_context
        .body
        .contains("authoritative_current_value: false"));

    let restored = make_claim(
        &scope,
        "service_contact_restored",
        "servicio",
        "contacto",
        Some("Carla"),
        30,
        (ClaimKind::Fact, ClaimPolarity::Affirmative),
    );
    store.append_claim(&restored, None).unwrap();
    let current = store
        .scan_state_records(&scope, state_scan(20, Some(30)))
        .unwrap();
    assert!(current.iter().any(|state| {
        state.slot_id.as_ref() == Some(&slot_id)
            && matches!(state.state_kind, StateRecordKind::Current)
            && state.object_value.as_deref() == Some("Carla")
    }));
    assert!(!current.iter().any(|state| {
        state.slot_id.as_ref() == Some(&slot_id)
            && matches!(state.state_kind, StateRecordKind::Tombstone)
    }));

    let _ = std::fs::remove_dir_all(dir);
}

#[test]
fn structured_correction_binds_to_a_grounded_claim_in_the_same_batch() {
    let _guard = crate::TEST_STORE_MUTEX.lock().unwrap();
    let dir = temp_dir("pending_claim_correction_target");
    let store = crate::test_store(&dir, 3).unwrap();
    let scope = scope();
    let pending = make_claim(
        &scope,
        "pending_sleep_schedule",
        "사용자",
        "수면 일정",
        Some("교대 근무에 따라 달라짐"),
        20,
        (ClaimKind::Fact, ClaimPolarity::Affirmative),
    );
    let mut correction = crate::ingest::add_correction(
        CorrectionInput {
            id: Some("remove_sleep_schedule".to_string()),
            scope,
            visibility: Visibility::Private,
            policy_tags: Vec::new(),
            operation: CorrectionOperation::Tombstone,
            target_type: "claim".to_string(),
            target_ids: Vec::new(),
            target_selector: None,
            new_value: None,
            reason: None,
            actor: ActorKind::User,
            authority: CorrectionAuthority::User,
            effective_at_ms: Some(20),
            applies_valid_from_ms: None,
            applies_valid_to_ms: None,
            cascade_policy: None,
            metadata_json: None,
        },
        20,
    );
    correction.target_match = CorrectionTargetMatch::CanonicalSlot;
    correction.target_subject_key = Some(canonical_slot_part("사용자"));
    correction.target_predicate_key = Some(canonical_slot_part("수면 일정"));
    correction.source_span_ids = vec!["span_remove_sleep_schedule".to_string()];

    assert!(store
        .resolve_correction_target_with_pending_claims(&correction, &[])
        .is_err());
    let resolved = store
        .resolve_correction_target_with_pending_claims(&correction, &[pending])
        .unwrap();
    let expected_slot_id = canonical_slot_id(
        None,
        &canonical_slot_part("사용자"),
        &canonical_slot_part("수면 일정"),
    );
    assert_eq!(
        resolved.target_slot_id.as_deref(),
        Some(expected_slot_id.as_str())
    );

    let _ = std::fs::remove_dir_all(dir);
}

#[test]
fn answer_ready_projection_does_not_admit_unrelated_same_subject_slots() {
    let _guard = crate::TEST_STORE_MUTEX.lock().unwrap();
    let dir = temp_dir("answer_ready_slot_selection");
    let store = EvidencedStore::create(&dir, 3).unwrap();
    let scope = scope();
    let owner = make_claim(
        &scope,
        "claim_project_owner_selection",
        "project",
        "owner",
        Some("Mina"),
        10,
        (ClaimKind::Fact, ClaimPolarity::Affirmative),
    );
    let billing = make_claim(
        &scope,
        "claim_project_billing_selection",
        "project",
        "billing_contact",
        Some("Noah"),
        11,
        (ClaimKind::Fact, ClaimPolarity::Affirmative),
    );
    store.append_claim(&owner, None).unwrap();
    store.append_claim(&billing, None).unwrap();
    let hits = vec![SpanSearchHit {
        span: span_record(
            "span_claim_project_owner_selection",
            MemoryStatus::Active,
            Some(10),
        ),
        score: 1.0,
    }];

    let projection = store
        .project_answer_ready_state(
            &scope,
            &answer_request("selection", "project owner", &hits, 20, 0, Some(20)),
        )
        .unwrap();

    assert!(projection.claims.iter().any(|claim| claim.id == owner.id));
    assert!(!projection.claims.iter().any(|claim| claim.id == billing.id));

    let billing_slot_id = store
        .scan_state_records(&scope, state_scan(20, Some(20)))
        .unwrap()
        .into_iter()
        .find(|record| record.predicate.as_deref() == Some("billing_contact"))
        .and_then(|record| record.slot_id)
        .unwrap();
    let selected = store
        .project_answer_ready_state(
            &scope,
            &AnswerReadyStateRequest {
                selections: &StateReadSelection::answer_targets(&[billing_slot_id]),
                ..answer_request("selection", "project owner", &hits, 20, 0, Some(20))
            },
        )
        .unwrap();
    assert!(selected.claims.iter().any(|claim| claim.id == billing.id));
    let _ = std::fs::remove_dir_all(dir);
}

#[test]
fn retrieved_history_projects_current_state_for_the_same_canonical_slot() {
    let _guard = crate::TEST_STORE_MUTEX.lock().unwrap();
    let dir = temp_dir("historical_evidence_current_state");
    let store = EvidencedStore::create(&dir, 3).unwrap();
    let scope = scope();
    let previous = make_claim(
        &scope,
        "previous_owner",
        "proyecto",
        "propietaria",
        Some("Ana"),
        10,
        (ClaimKind::Fact, ClaimPolarity::Affirmative),
    );
    let current = make_claim(
        &scope,
        "current_owner",
        "proyecto",
        "propietaria",
        Some("Bea"),
        20,
        (ClaimKind::Fact, ClaimPolarity::Affirmative),
    );
    store.append_claim(&previous, None).unwrap();
    store.append_claim(&current, None).unwrap();

    let projection = store
        .project_answer_ready_state(
            &scope,
            &answer_request(
                "historical-evidence",
                "誰ですか？",
                &[SpanSearchHit {
                    span: {
                        let mut span = span_record("sibling_span", MemoryStatus::Active, Some(10));
                        span.source_id = "ep_previous_owner".to_string();
                        span
                    },
                    score: 1.0,
                }],
                20,
                0,
                Some(30),
            ),
        )
        .unwrap();

    assert!(projection.claims.iter().any(|claim| claim.id == current.id));
    assert!(!projection
        .claims
        .iter()
        .any(|claim| claim.id == previous.id));
    let _ = std::fs::remove_dir_all(dir);
}

#[test]
fn atomic_claim_embedding_projects_current_state_for_a_matched_historical_claim() {
    let _guard = crate::TEST_STORE_MUTEX.lock().unwrap();
    let dir = temp_dir("atomic_claim_current_state");
    let store = EvidencedStore::create(&dir, 3).unwrap();
    let scope = scope();
    let previous = make_claim(
        &scope,
        "previous_owner_vector",
        "proyecto",
        "propietaria",
        Some("Ana"),
        10,
        (ClaimKind::Fact, ClaimPolarity::Affirmative),
    );
    let current = make_claim(
        &scope,
        "current_owner_vector",
        "proyecto",
        "propietaria",
        Some("Bea"),
        20,
        (ClaimKind::Fact, ClaimPolarity::Affirmative),
    );
    let claim_embeddings = BTreeMap::from([
        (previous.id.clone(), vec![1.0, 0.0, 0.0]),
        (current.id.clone(), vec![0.0, 1.0, 0.0]),
    ]);
    store
        .apply_state_mutation_batch_with_claim_embeddings(
            StateMutationBatch {
                extraction_job: None,
                scope: scope.clone(),
                transaction_time_ms: 30,
                propagation_seed: "atomic-claim".to_string(),
                max_rule_hops: 8,
                claims: vec![previous.clone(), current.clone()],
                entities: Vec::new(),
                rules: Vec::new(),
                slot_aliases: Vec::new(),
                corrections: Vec::new(),
            },
            claim_embeddings,
        )
        .unwrap();

    let selected_slot_ids = store
        .query_claim_slot_ids(&scope, vec![1.0, 0.0, 0.0], 1, Some(30))
        .unwrap();
    let projection = store
        .project_answer_ready_state(
            &scope,
            &AnswerReadyStateRequest {
                selections: &StateReadSelection::answer_targets(&selected_slot_ids),
                ..answer_request("atomic-claim", "誰ですか？", &[], 20, 0, Some(30))
            },
        )
        .unwrap();

    assert_eq!(selected_slot_ids.len(), 1);
    assert!(projection.claims.iter().any(|claim| claim.id == current.id));
    assert!(!projection
        .claims
        .iter()
        .any(|claim| claim.id == previous.id));
    let _ = std::fs::remove_dir_all(dir);
}

#[test]
fn grounded_claims_inherit_source_span_embeddings_for_slot_selection() {
    let _guard = crate::TEST_STORE_MUTEX.lock().unwrap();
    let dir = temp_dir("grounded_claim_source_embedding");
    let store = EvidencedStore::create(&dir, 3).unwrap();
    let scope = scope();
    let owner = make_claim(
        &scope,
        "source_embedded_owner",
        "proyecto",
        "responsable",
        Some("Ana"),
        10,
        (ClaimKind::Fact, ClaimPolarity::Affirmative),
    );
    let region = make_claim(
        &scope,
        "source_embedded_region",
        "proyecto",
        "región",
        Some("sur"),
        10,
        (ClaimKind::Fact, ClaimPolarity::Affirmative),
    );
    for (claim, embedding) in [
        (&owner, vec![1.0, 0.0, 0.0]),
        (&region, vec![0.0, 1.0, 0.0]),
    ] {
        let mut span = span_record(&claim.source_span_ids[0], MemoryStatus::Active, Some(10));
        span.scope = scope.clone();
        span.source_id = claim.source_episode_ids[0].clone();
        store.append_span(&span, Some(&embedding)).unwrap();
    }
    store
        .apply_state_mutation_batch(StateMutationBatch {
            extraction_job: None,
            scope: scope.clone(),
            transaction_time_ms: 20,
            propagation_seed: "grounded-claim-source-embedding".to_string(),
            max_rule_hops: 8,
            claims: vec![owner.clone(), region],
            entities: Vec::new(),
            rules: Vec::new(),
            slot_aliases: Vec::new(),
            corrections: Vec::new(),
        })
        .unwrap();

    let selected = store
        .query_claim_slot_ids(&scope, vec![1.0, 0.0, 0.0], 1, Some(20))
        .unwrap();

    assert_eq!(selected.len(), 1);
    let selected_slot = store
        .scan_slots(&scope, usize::MAX, Some(20))
        .unwrap()
        .into_iter()
        .find(|slot| slot.slot_key == selected[0])
        .unwrap();
    assert_eq!(selected_slot.predicate.as_deref(), Some("responsable"));
    let _ = std::fs::remove_dir_all(dir);
}

#[test]
fn claim_vector_retrieval_applies_limit_after_canonical_slot_deduplication() {
    let _guard = crate::TEST_STORE_MUTEX.lock().unwrap();
    let dir = temp_dir("claim_vector_canonical_slot_limit");
    let store = EvidencedStore::create(&dir, 3).unwrap();
    let scope = scope();
    let mut claims = (0..8)
        .map(|version| {
            make_claim(
                &scope,
                &format!("owner_version_{version}"),
                "project",
                "owner",
                Some(&format!("owner {version}")),
                10 + version,
                (ClaimKind::Fact, ClaimPolarity::Affirmative),
            )
        })
        .collect::<Vec<_>>();
    claims.push(make_claim(
        &scope,
        "project_region",
        "project",
        "region",
        Some("north"),
        20,
        (ClaimKind::Fact, ClaimPolarity::Affirmative),
    ));
    let embeddings = claims
        .iter()
        .map(|claim| {
            let embedding = if claim.id == "project_region" {
                vec![0.8, 0.2, 0.0]
            } else {
                vec![1.0, 0.0, 0.0]
            };
            (claim.id.clone(), embedding)
        })
        .collect::<BTreeMap<_, _>>();
    store
        .apply_state_mutation_batch_with_claim_embeddings(
            StateMutationBatch {
                extraction_job: None,
                scope: scope.clone(),
                transaction_time_ms: 30,
                propagation_seed: "claim-vector-slot-limit".to_string(),
                max_rule_hops: 8,
                claims,
                entities: Vec::new(),
                rules: Vec::new(),
                slot_aliases: Vec::new(),
                corrections: Vec::new(),
            },
            embeddings,
        )
        .unwrap();

    let selected = store
        .query_claim_slot_ids(&scope, vec![1.0, 0.0, 0.0], 2, Some(30))
        .unwrap();

    assert_eq!(selected.len(), 2);
    let predicates = store
        .scan_slots(&scope, usize::MAX, None)
        .unwrap()
        .into_iter()
        .filter(|slot| selected.contains(&slot.slot_key))
        .map(|slot| slot.predicate_key)
        .collect::<BTreeSet<_>>();
    assert_eq!(
        predicates,
        BTreeSet::from(["owner".to_string(), "region".to_string()])
    );
    let _ = std::fs::remove_dir_all(dir);
}

#[test]
fn current_state_retrieval_admits_unembedded_derived_slots_by_slot_identity() {
    let _guard = crate::TEST_STORE_MUTEX.lock().unwrap();
    let dir = temp_dir("current_state_lexical_derived_slot");
    let store = EvidencedStore::create(&dir, 3).unwrap();
    let scope = scope();
    let owner = make_claim(
        &scope,
        "claim_responsable_vector",
        "proyecto",
        "responsable",
        Some("Ana"),
        10,
        (ClaimKind::Fact, ClaimPolarity::Affirmative),
    );
    store.append_claim(&owner, Some(&[1.0, 0.0, 0.0])).unwrap();

    let mut standing = make_derived_rule_inputs();
    standing.id = Some("rule_revisor_sigue_responsable_retrieval".to_string());
    standing.trigger_subject_key = "proyecto".to_string();
    standing.trigger_predicate_key = "responsable".to_string();
    standing.target_subject_key = "proyecto".to_string();
    standing.target_predicate_key = "revisor".to_string();
    standing.trigger_subject = Some("proyecto".to_string());
    standing.trigger_predicate = Some("responsable".to_string());
    standing.target_subject = Some("proyecto".to_string());
    standing.target_predicate = Some("revisor".to_string());
    standing.activation = RuleActivation::ContinuousProjection;
    standing.valid_from_ms = Some(20);
    store.add_rule(standing).unwrap();

    let vector_only = store
        .query_claim_slot_ids(&scope, vec![1.0, 0.0, 0.0], 2, Some(20))
        .unwrap();
    let current = store
        .query_current_state_slot_rankings(
            &scope,
            vec![1.0, 0.0, 0.0],
            "quién es el revisor",
            2,
            Some(20),
        )
        .unwrap()
        .fused;
    let slot_predicate = |slot_id: &str| {
        store
            .scan_slots(&scope, usize::MAX, Some(20))
            .unwrap()
            .into_iter()
            .find(|slot| slot.slot_key == slot_id)
            .and_then(|slot| slot.predicate)
    };
    assert!(vector_only
        .iter()
        .any(|slot_id| { slot_predicate(slot_id).as_deref() == Some("responsable") }));
    assert!(!vector_only
        .iter()
        .any(|slot_id| { slot_predicate(slot_id).as_deref() == Some("revisor") }));
    assert!(current
        .iter()
        .any(|slot_id| { slot_predicate(slot_id).as_deref() == Some("revisor") }));

    let _ = std::fs::remove_dir_all(dir);
}

#[test]
fn current_state_retrieval_ranks_paraphrased_value_over_vector_neighbor() {
    let _guard = crate::TEST_STORE_MUTEX.lock().unwrap();
    let dir = temp_dir("current_state_paraphrase_overlap");
    let store = EvidencedStore::create(&dir, 3).unwrap();
    let scope = scope();
    let neighbor = make_claim(
        &scope,
        "claim_auth_vecina",
        "cuenta",
        "autenticacion",
        Some("autenticación en dos pasos"),
        10,
        (ClaimKind::Fact, ClaimPolarity::Affirmative),
    );
    let target = make_claim(
        &scope,
        "claim_gestor_contrasenas",
        "cuenta",
        "almacen_secretos",
        Some("gestor de contraseñas"),
        20,
        (ClaimKind::Fact, ClaimPolarity::Affirmative),
    );
    store
        .append_claim(&neighbor, Some(&[1.0, 0.0, 0.0]))
        .unwrap();
    store.append_claim(&target, Some(&[0.0, 1.0, 0.0])).unwrap();

    let vector_only = store
        .query_claim_slot_ids(&scope, vec![1.0, 0.0, 0.0], 1, Some(20))
        .unwrap();
    let current = store
        .query_current_state_slot_rankings(
            &scope,
            vec![1.0, 0.0, 0.0],
            "cómo mejoré la seguridad de las contraseñas",
            2,
            Some(20),
        )
        .unwrap()
        .fused;
    let slot_value = |slot_id: &str| {
        store
            .scan_state_records(&scope, state_scan(usize::MAX, Some(20)))
            .unwrap()
            .into_iter()
            .find(|record| record.slot_id.as_deref() == Some(slot_id))
            .and_then(|record| record.object_value)
    };
    assert_eq!(
        slot_value(&vector_only[0]).as_deref(),
        Some("autenticación en dos pasos")
    );
    assert!(current
        .iter()
        .any(|slot_id| { slot_value(slot_id).as_deref() == Some("gestor de contraseñas") }));
    assert_eq!(
        slot_value(&current[0]).as_deref(),
        Some("gestor de contraseñas")
    );

    let _ = std::fs::remove_dir_all(dir);
}

#[test]
fn projection_trace_separates_candidate_filtering_from_preserved_history() {
    let _guard = crate::TEST_STORE_MUTEX.lock().unwrap();
    let dir = temp_dir("projection_trace_history");
    let store = EvidencedStore::create(&dir, 3).unwrap();
    let scope = scope();
    for (id, value, at) in [
        ("responsable_primero", "Ana", 10),
        ("responsable_segundo", "Bea", 20),
        ("responsable_tercero", "Carla", 30),
    ] {
        store
            .append_claim(
                &make_claim(
                    &scope,
                    id,
                    "proyecto",
                    "responsable",
                    Some(value),
                    at,
                    (ClaimKind::Fact, ClaimPolarity::Affirmative),
                ),
                None,
            )
            .unwrap();
    }
    store
        .append_claim(
            &make_claim(
                &scope,
                "proyecto_region",
                "proyecto",
                "región",
                Some("norte"),
                30,
                (ClaimKind::Fact, ClaimPolarity::Affirmative),
            ),
            None,
        )
        .unwrap();
    let slots = store.scan_slots(&scope, usize::MAX, Some(30)).unwrap();
    let owner_slot = slots
        .iter()
        .find(|slot| slot.predicate.as_deref() == Some("responsable"))
        .unwrap()
        .slot_key
        .clone();
    let region_slot = slots
        .iter()
        .find(|slot| slot.predicate.as_deref() == Some("región"))
        .unwrap()
        .slot_key
        .clone();
    let current_projection = store
        .project_answer_ready_state(
            &scope,
            &AnswerReadyStateRequest {
                selections: &StateReadSelection::answer_targets(std::slice::from_ref(&owner_slot)),
                ..answer_request(
                    "estado-actual",
                    "¿Quién está a cargo?",
                    &[],
                    20,
                    20,
                    Some(30),
                )
            },
        )
        .unwrap();
    // A current read keeps its Current support view; the version history rides along as
    // non-authoritative context so supersession is visible rather than implied.
    assert_eq!(
        current_projection.support.slots[0].view,
        StateReadView::Current
    );
    assert!(current_projection
        .slot_histories
        .iter()
        .any(|history| history.slot_id == owner_slot && history.versions.len() == 3));

    let projection = store
        .project_answer_ready_state(
            &scope,
            &AnswerReadyStateRequest {
                selections: &[StateReadSelection {
                    slot_id: owner_slot.clone(),
                    view: StateReadView::Timeline,
                    role: StateReadRole::AnswerTarget,
                }],
                ..answer_request("traza", "¿Quién estuvo a cargo?", &[], 20, 20, Some(30))
            },
        )
        .unwrap();
    let projected_history = projection
        .slot_histories
        .iter()
        .find(|history| history.slot_id == owner_slot)
        .unwrap();
    assert_eq!(projection.support.slots[0].view, StateReadView::Timeline);
    assert_eq!(projected_history.versions.len(), 3);
    assert_eq!(
        projected_history
            .versions
            .iter()
            .filter_map(|version| version.object_value.as_deref())
            .collect::<Vec<_>>(),
        vec!["Ana", "Bea", "Carla"]
    );
    let context = build_answer_ready_state_context(
        &[],
        &projection,
        &[],
        &[],
        ContextOptions {
            token_budget: 1_000,
            include_provenance: true,
        },
    );
    let current_position = context.body.find("### ResolvedAnswerState").unwrap();
    let history_position = context.body.find("### SlotHistory").unwrap();
    assert!(current_position < history_position);
    let history_body = &context.body[history_position..];
    assert!(history_body.find("Ana").unwrap() < history_body.find("Bea").unwrap());
    assert!(history_body.find("Bea").unwrap() < history_body.find("Carla").unwrap());

    let historical_projection = store
        .project_answer_ready_state(
            &scope,
            &AnswerReadyStateRequest {
                selections: &[StateReadSelection {
                    slot_id: owner_slot.clone(),
                    view: StateReadView::Timeline,
                    role: StateReadRole::AnswerTarget,
                }],
                ..answer_request(
                    "traza-histórica",
                    "¿Quién estuvo a cargo?",
                    &[],
                    20,
                    20,
                    Some(20),
                )
            },
        )
        .unwrap();
    let historical_values = historical_projection.slot_histories[0]
        .versions
        .iter()
        .filter_map(|version| version.object_value.as_deref())
        .collect::<Vec<_>>();
    assert_eq!(historical_values, vec!["Ana", "Bea"]);
    let trace = store
        .explain_answer_ready_state(
            &scope,
            &AnswerReadyStateRequest {
                selections: &StateReadSelection::answer_targets(std::slice::from_ref(&owner_slot)),
                ..answer_request("", "¿Quién estuvo a cargo?", &[], 20, 20, Some(30))
            },
            &projection,
        )
        .unwrap();

    let history = trace
        .slot_histories
        .iter()
        .find(|history| history.slot_id == owner_slot)
        .unwrap();
    assert_eq!(history.version_count, 3);
    assert_eq!(history.distinct_value_count, 3);
    assert_eq!(history.first_valid_from_ms, Some(10));
    assert_eq!(history.last_valid_from_ms, Some(30));
    assert!(trace.candidates.iter().any(|candidate| {
        candidate.slot_id.as_ref() == Some(&owner_slot)
            && matches!(candidate.disposition, StateSelectionDisposition::Selected)
    }));
    assert!(trace.candidates.iter().any(|candidate| {
        candidate.slot_id.as_ref() == Some(&region_slot)
            && matches!(
                candidate.disposition,
                StateSelectionDisposition::CandidateFiltered
            )
    }));

    let _ = std::fs::remove_dir_all(dir);
}

#[test]
fn target_and_coverage_projection_keeps_coverage_without_equal_target_authority() {
    let _guard = crate::TEST_STORE_MUTEX.lock().unwrap();
    let dir = temp_dir("target_and_coverage_projection");
    let store = EvidencedStore::create(&dir, 3).unwrap();
    let scope = scope();
    for (id, predicate, value) in [
        ("proyecto_responsable", "responsable", "Ana"),
        ("proyecto_region", "región", "norte"),
    ] {
        store
            .append_claim(
                &make_claim(
                    &scope,
                    id,
                    "proyecto",
                    predicate,
                    Some(value),
                    10,
                    (ClaimKind::Fact, ClaimPolarity::Affirmative),
                ),
                None,
            )
            .unwrap();
    }
    let slots = store.scan_slots(&scope, usize::MAX, Some(10)).unwrap();
    let owner_slot = slots
        .iter()
        .find(|slot| slot.predicate.as_deref() == Some("responsable"))
        .unwrap()
        .slot_key
        .clone();
    let region_slot = slots
        .iter()
        .find(|slot| slot.predicate.as_deref() == Some("región"))
        .unwrap()
        .slot_key
        .clone();
    let projection = store
        .project_answer_ready_state(
            &scope,
            &AnswerReadyStateRequest {
                selections: &[StateReadSelection {
                    slot_id: region_slot.clone(),
                    view: StateReadView::Current,
                    role: StateReadRole::Supporting,
                }],
                target_selections: Some(&[StateReadSelection {
                    slot_id: owner_slot.clone(),
                    view: StateReadView::Current,
                    role: StateReadRole::AnswerTarget,
                }]),
                ..answer_request(
                    "objetivo-cobertura",
                    "¿Quién está a cargo?",
                    &[],
                    20,
                    20,
                    Some(10),
                )
            },
        )
        .unwrap();

    assert!(projection
        .claims
        .iter()
        .any(|claim| claim.object_value.as_deref() == Some("Ana")));
    assert!(projection
        .claims
        .iter()
        .any(|claim| claim.object_value.as_deref() == Some("norte")));
    assert_eq!(projection.support.slots.len(), 1);
    assert_eq!(projection.support.slots[0].slot_id, owner_slot);

    let context = build_answer_ready_state_context(
        &[],
        &projection,
        &[],
        &[],
        ContextOptions {
            token_budget: 1_000,
            include_provenance: true,
        },
    );
    assert_eq!(context.body.matches("read_role: answer_target").count(), 1);
    assert!(!context.body.contains("\n\nread_role: answer_target"));
    assert!(context.body.find("Ana").unwrap() < context.body.find("norte").unwrap());

    let trace = store
        .explain_answer_ready_state(
            &scope,
            &AnswerReadyStateRequest {
                selections: &StateReadSelection::answer_targets(std::slice::from_ref(&region_slot)),
                target_selections: Some(&StateReadSelection::answer_targets(std::slice::from_ref(
                    &owner_slot,
                ))),
                ..answer_request("", "¿Quién está a cargo?", &[], 20, 20, Some(10))
            },
            &projection,
        )
        .unwrap();
    assert_eq!(trace.answer_target_slot_ids, vec![owner_slot]);

    let _ = std::fs::remove_dir_all(dir);
}

#[test]
fn explicit_state_selection_excludes_unrequested_evidence_slots() {
    let _guard = crate::TEST_STORE_MUTEX.lock().unwrap();
    let dir = temp_dir("projection_evidence_slot_admission");
    let store = EvidencedStore::create(&dir, 3).unwrap();
    let scope = scope();
    for (id, predicate, value) in [
        ("servicio_responsable", "responsable", "Ana"),
        ("servicio_renovacion", "renovación", "septiembre"),
        ("servicio_region", "región", "sur"),
    ] {
        store
            .append_claim(
                &make_claim(
                    &scope,
                    id,
                    "servicio",
                    predicate,
                    Some(value),
                    10,
                    (ClaimKind::Fact, ClaimPolarity::Affirmative),
                ),
                None,
            )
            .unwrap();
    }
    let slots = store.scan_slots(&scope, usize::MAX, Some(10)).unwrap();
    let owner_slot = slots
        .iter()
        .find(|slot| slot.predicate.as_deref() == Some("responsable"))
        .unwrap()
        .slot_key
        .clone();
    let renewal_slot = slots
        .iter()
        .find(|slot| slot.predicate.as_deref() == Some("renovación"))
        .unwrap()
        .slot_key
        .clone();
    let region_slot = slots
        .iter()
        .find(|slot| slot.predicate.as_deref() == Some("región"))
        .unwrap()
        .slot_key
        .clone();
    let evidence = SpanSearchHit {
        span: span_record("span_servicio_renovacion", MemoryStatus::Active, Some(10)),
        score: 1.0,
    };

    let projection = store
        .project_answer_ready_state(
            &scope,
            &AnswerReadyStateRequest {
                selections: &StateReadSelection::answer_targets(std::slice::from_ref(&owner_slot)),
                ..answer_request("selección", "更新された情報", &[evidence], 20, 20, Some(10))
            },
        )
        .unwrap();
    let projected_slots = projection
        .claims
        .iter()
        .filter_map(|claim| claim.slot_id.as_ref())
        .collect::<BTreeSet<_>>();

    assert!(projected_slots.contains(&owner_slot));
    assert!(!projected_slots.contains(&renewal_slot));
    assert!(!projected_slots.contains(&region_slot));

    let _ = std::fs::remove_dir_all(dir);
}

#[test]
fn entity_alias_index_resolves_among_1100_aliases() {
    let _guard = crate::TEST_STORE_MUTEX.lock().unwrap();
    let dir = temp_dir("entity_alias_index_scale");
    let store = EvidencedStore::create(&dir, 3).unwrap();
    let scope = scope();
    let entities = (0..1_100)
        .map(|index| EntityInput {
            id: Some(format!("entity_{index}")),
            scope: scope.clone(),
            visibility: Visibility::Private,
            policy_tags: Vec::new(),
            entity_type: "service".to_string(),
            canonical_name: format!("service {index}"),
            aliases: vec![format!("別名 {index}")],
            source_claim_ids: vec![format!("claim_entity_{index}")],
            merge_parent_ids: Vec::new(),
            split_from_id: None,
            confidence: Some(1.0),
        })
        .collect();
    store
        .apply_state_mutation_batch(crate::state::StateMutationBatch {
            extraction_job: None,
            scope: scope.clone(),
            transaction_time_ms: 100,
            propagation_seed: "stream".to_string(),
            max_rule_hops: 3,
            claims: Vec::new(),
            entities,
            rules: Vec::new(),
            slot_aliases: Vec::new(),
            corrections: Vec::new(),
        })
        .unwrap();

    let result = store
        .apply_state_mutation_batch(crate::state::StateMutationBatch {
            extraction_job: None,
            scope: scope.clone(),
            transaction_time_ms: 200,
            propagation_seed: "stream".to_string(),
            max_rule_hops: 3,
            claims: vec![make_claim(
                &scope,
                "claim_last_service",
                "別名 1099",
                "状態",
                Some("稼働中"),
                200,
                (ClaimKind::Fact, ClaimPolarity::Affirmative),
            )],
            entities: Vec::new(),
            rules: Vec::new(),
            slot_aliases: Vec::new(),
            corrections: Vec::new(),
        })
        .unwrap();

    assert_eq!(
        result.claims[0].subject_entity_id.as_deref(),
        Some("entity_1099")
    );
    assert!(result.claims[0].slot_id.is_some());
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn entity_alias_index_fails_closed_on_ambiguous_unicode_alias() {
    let _guard = crate::TEST_STORE_MUTEX.lock().unwrap();
    let dir = temp_dir("entity_alias_index_collision");
    let store = EvidencedStore::create(&dir, 3).unwrap();
    let scope = scope();
    let entities = ["entity_alpha", "entity_beta"]
        .into_iter()
        .map(|id| EntityInput {
            id: Some(id.to_string()),
            scope: scope.clone(),
            visibility: Visibility::Private,
            policy_tags: Vec::new(),
            entity_type: "service".to_string(),
            canonical_name: id.to_string(),
            aliases: vec!["共有名".to_string()],
            source_claim_ids: vec![format!("claim_{id}")],
            merge_parent_ids: Vec::new(),
            split_from_id: None,
            confidence: Some(1.0),
        })
        .collect();
    store
        .apply_state_mutation_batch(crate::state::StateMutationBatch {
            extraction_job: None,
            scope: scope.clone(),
            transaction_time_ms: 100,
            propagation_seed: "stream".to_string(),
            max_rule_hops: 3,
            claims: Vec::new(),
            entities,
            rules: Vec::new(),
            slot_aliases: Vec::new(),
            corrections: Vec::new(),
        })
        .unwrap();

    let result = store
        .apply_state_mutation_batch(crate::state::StateMutationBatch {
            extraction_job: None,
            scope: scope.clone(),
            transaction_time_ms: 200,
            propagation_seed: "stream".to_string(),
            max_rule_hops: 3,
            claims: vec![make_claim(
                &scope,
                "claim_ambiguous_service",
                "共有名",
                "状態",
                Some("稼働中"),
                200,
                (ClaimKind::Fact, ClaimPolarity::Affirmative),
            )],
            entities: Vec::new(),
            rules: Vec::new(),
            slot_aliases: Vec::new(),
            corrections: Vec::new(),
        })
        .unwrap();

    assert!(result.claims[0].subject_entity_id.is_none());
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn structured_slot_deletion_invalidates_explicit_dependent_state() {
    let _guard = crate::TEST_STORE_MUTEX.lock().unwrap();
    let dir = temp_dir("structured_slot_deletion_dependency");
    let store = EvidencedStore::create(&dir, 3).unwrap();
    let scope = scope();
    let mut rule = make_derived_rule_inputs();
    rule.id = Some("rule_responsable_contact".to_string());
    rule.trigger_subject_key = "service".to_string();
    rule.trigger_predicate_key = "responsable".to_string();
    rule.target_subject_key = "service".to_string();
    rule.target_predicate_key = "contact".to_string();
    rule.trigger_subject = Some("service".to_string());
    rule.trigger_predicate = Some("responsable".to_string());
    rule.target_subject = Some("service".to_string());
    rule.target_predicate = Some("contact".to_string());
    rule.activation = RuleActivation::OnChange;
    rule.action = RuleAction::MarkUnsupported;
    rule.value_template = None;
    rule.source_span_ids = vec!["span_rule".to_string()];
    rule.source_episode_ids = vec!["episode_rule".to_string()];

    store
        .apply_state_mutation_batch(crate::state::StateMutationBatch {
            extraction_job: None,
            scope: scope.clone(),
            transaction_time_ms: 100,
            propagation_seed: "flux".to_string(),
            max_rule_hops: 3,
            claims: vec![
                make_claim(
                    &scope,
                    "claim_responsable",
                    "service",
                    "responsable",
                    Some("Ana"),
                    10,
                    (ClaimKind::Fact, ClaimPolarity::Affirmative),
                ),
                make_claim(
                    &scope,
                    "claim_contact",
                    "service",
                    "contact",
                    Some("Béa"),
                    10,
                    (ClaimKind::Fact, ClaimPolarity::Affirmative),
                ),
            ],
            entities: Vec::new(),
            rules: vec![rule],
            slot_aliases: Vec::new(),
            corrections: Vec::new(),
        })
        .unwrap();

    let mut correction = crate::ingest::add_correction(
        CorrectionInput {
            id: Some("correction_responsable_supprime".to_string()),
            scope: scope.clone(),
            visibility: Visibility::Private,
            policy_tags: Vec::new(),
            operation: CorrectionOperation::Tombstone,
            target_type: "claim".to_string(),
            target_ids: Vec::new(),
            target_selector: None,
            new_value: None,
            reason: None,
            actor: ActorKind::User,
            authority: CorrectionAuthority::User,
            effective_at_ms: Some(20),
            applies_valid_from_ms: None,
            applies_valid_to_ms: None,
            cascade_policy: None,
            metadata_json: None,
        },
        20,
    );
    correction.target_subject_key = Some("service".to_string());
    correction.target_predicate_key = Some("responsable".to_string());
    correction.source_span_ids = vec!["span_correction".to_string()];
    correction.source_episode_ids = vec!["episode_correction".to_string()];

    let result = store
        .apply_state_mutation_batch(crate::state::StateMutationBatch {
            extraction_job: None,
            scope: scope.clone(),
            transaction_time_ms: 200,
            propagation_seed: "flux".to_string(),
            max_rule_hops: 3,
            claims: Vec::new(),
            entities: Vec::new(),
            rules: Vec::new(),
            slot_aliases: Vec::new(),
            corrections: vec![correction],
        })
        .unwrap();

    assert!(result.derived_claims.iter().any(|claim| {
        claim.predicate.as_deref() == Some("contact")
            && matches!(claim.polarity, ClaimPolarity::Uncertain)
    }));
    assert!(result.state_records.iter().any(|state| {
        state.predicate.as_deref() == Some("responsable")
            && matches!(state.state_kind, StateRecordKind::Tombstone)
            && state.valid_from_ms == Some(20)
    }));
    assert!(result.state_records.iter().any(|state| {
        state.predicate.as_deref() == Some("contact")
            && matches!(state.state_kind, StateRecordKind::Unsupported)
    }));
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn memory_store_queries_valid_time_independently_from_transaction_time() {
    let _guard = crate::TEST_STORE_MUTEX.lock().unwrap();
    let dir = temp_dir("bitemporal_state_projection");
    let store = EvidencedStore::create(&dir, 3).unwrap();
    let scope = scope();

    store
        .apply_state_mutation_batch(crate::state::StateMutationBatch {
            extraction_job: None,
            scope: scope.clone(),
            transaction_time_ms: 100,
            propagation_seed: "stream".to_string(),
            max_rule_hops: 3,
            claims: vec![
                make_claim(
                    &scope,
                    "claim_owner_old",
                    "project",
                    "owner",
                    Some("Eli"),
                    10,
                    (ClaimKind::Fact, ClaimPolarity::Affirmative),
                ),
                make_claim(
                    &scope,
                    "claim_status",
                    "project",
                    "status",
                    Some("active"),
                    10,
                    (ClaimKind::Fact, ClaimPolarity::Affirmative),
                ),
            ],
            entities: Vec::new(),
            rules: Vec::new(),
            slot_aliases: Vec::new(),
            corrections: Vec::new(),
        })
        .unwrap();
    store
        .apply_state_mutation_batch(crate::state::StateMutationBatch {
            extraction_job: None,
            scope: scope.clone(),
            transaction_time_ms: 200,
            propagation_seed: "stream".to_string(),
            max_rule_hops: 3,
            claims: vec![make_claim(
                &scope,
                "claim_owner_new",
                "project",
                "owner",
                Some("Dana"),
                20,
                (ClaimKind::Fact, ClaimPolarity::Affirmative),
            )],
            entities: Vec::new(),
            rules: Vec::new(),
            slot_aliases: Vec::new(),
            corrections: Vec::new(),
        })
        .unwrap();

    let value_at = |valid_at_ms, transaction_at_ms| {
        store
            .scan_state_records(
                &scope,
                StateRecordScan {
                    limit: 20,
                    temporal: crate::state::BiTemporalQuery::as_of(valid_at_ms, transaction_at_ms),
                },
            )
            .unwrap()
            .into_iter()
            .find(|record| record.predicate.as_deref() == Some("owner"))
            .and_then(|record| record.object_value)
    };
    assert_eq!(value_at(15, 150).as_deref(), Some("Eli"));
    assert_eq!(value_at(25, 150).as_deref(), Some("Eli"));
    assert_eq!(value_at(15, 250).as_deref(), Some("Eli"));
    assert_eq!(value_at(25, 250).as_deref(), Some("Dana"));
    let current = store
        .scan_state_records(
            &scope,
            StateRecordScan {
                limit: 20,
                temporal: crate::state::BiTemporalQuery::as_of(25, 250),
            },
        )
        .unwrap();
    assert_eq!(
        current
            .iter()
            .find(|record| record.predicate.as_deref() == Some("status"))
            .map(|record| record.recorded_at_ms),
        Some(100),
    );

    let _ = fs::remove_dir_all(dir);
}

#[test]
fn answer_ready_evidence_hydration_attaches_missing_target_proof() {
    let _guard = crate::TEST_STORE_MUTEX.lock().unwrap();
    let dir = temp_dir("answer_target_proof_hydration");
    let store = crate::test_store(&dir, 3).unwrap();
    let proof = span_record("span_target_proof", MemoryStatus::Active, Some(10));
    store.append_span(&proof, None).unwrap();

    let mut target = make_claim(
        &scope(),
        "claim_target_proof",
        "entrega",
        "revisor",
        Some("Dana"),
        10,
        (ClaimKind::Fact, ClaimPolarity::Affirmative),
    );
    target.slot_id = Some("slot_entrega_revisor".to_string());
    target.source_span_ids = vec![proof.id.clone()];
    let projection = AnswerReadyStateProjection {
        claims: vec![target.clone()],
        set_states: Vec::new(),
        slot_histories: Vec::new(),
        rules: Vec::new(),
        rule_outcomes: Vec::new(),
        corrections: Vec::new(),
        entities: Vec::new(),
        proof_span_ids: vec![proof.id.clone()],
        support: AnswerSupportContract {
            state: AnswerSupportState::Supported,
            source_claim_ids: vec![target.id.clone()],
            source_span_ids: vec![proof.id.clone()],
            slots: vec![AnswerSlotSupport {
                slot_id: target.slot_id.clone().unwrap(),
                subject: target.subject.clone(),
                predicate: target.predicate.clone(),
                view: StateReadView::Current,
                state: AnswerSupportState::Supported,
                source_claim_ids: vec![target.id],
                source_span_ids: vec![proof.id.clone()],
            }],
        },
    };
    let retrieved = SpanSearchHit {
        span: span_record("span_retrieved", MemoryStatus::Active, Some(10)),
        score: 0.7,
    };

    let hydrated = store
        .hydrate_answer_ready_state_evidence(&scope(), &projection, &[retrieved])
        .unwrap();

    assert_eq!(hydrated[0].span.id, proof.id);
    assert_eq!(hydrated[1].span.id, "span_retrieved");
    assert_eq!(hydrated.len(), 2);

    let _ = fs::remove_dir_all(dir);
}

#[test]
fn expired_answer_target_projects_no_evidence_until_direct_reassertion() {
    let _guard = crate::TEST_STORE_MUTEX.lock().unwrap();
    let dir = temp_dir("expired_answer_target_no_evidence");
    let store = EvidencedStore::create(&dir, 3).unwrap();
    let scope = scope();
    let mut expired = make_claim(
        &scope,
        "claim_delivery_approver_expired",
        "配送",
        "承認者",
        Some("愛子"),
        10,
        (ClaimKind::Fact, ClaimPolarity::Affirmative),
    );
    expired.valid_to_ms = Some(20);
    store.append_claim(&expired, None).unwrap();

    let slot_id = store
        .scan_slots(&scope, usize::MAX, Some(30))
        .unwrap()
        .into_iter()
        .find(|slot| slot.predicate.as_deref() == Some("承認者"))
        .expect("expired state retains its canonical slot")
        .slot_key;
    let mut historical_span = span_record(
        "span_claim_delivery_approver_expired",
        MemoryStatus::Active,
        Some(10),
    );
    historical_span.text = "配送の承認者は愛子でした。".to_string();
    historical_span.lexical_text = historical_span.text.clone();
    historical_span.valid_to_ms = Some(20);
    let historical_hit = SpanSearchHit {
        span: historical_span,
        score: 1.0,
    };

    let missing = store
        .project_answer_ready_state(
            &scope,
            &AnswerReadyStateRequest {
                selections: &[StateReadSelection {
                    slot_id: slot_id.clone(),
                    view: StateReadView::Current,
                    role: StateReadRole::AnswerTarget,
                }],
                ..answer_request(
                    "expired-target",
                    "配送 承認者",
                    std::slice::from_ref(&historical_hit),
                    20,
                    0,
                    Some(30),
                )
            },
        )
        .unwrap();
    assert_eq!(missing.support.slots.len(), 1);
    assert_eq!(missing.support.slots[0].slot_id, slot_id);
    assert_eq!(
        missing.support.slots[0].state,
        AnswerSupportState::NoEvidence
    );
    let resolved = missing.resolved_answer_slots();
    assert_eq!(resolved.len(), 1);
    assert_eq!(resolved[0].subject.as_deref(), Some("配送"));
    assert_eq!(resolved[0].predicate.as_deref(), Some("承認者"));
    assert!(resolved[0].current_value.is_none());

    let context = build_answer_ready_state_context(
        &[],
        &missing,
        &[],
        std::slice::from_ref(&historical_hit),
        ContextOptions {
            token_budget: 512,
            include_provenance: true,
        },
    );
    assert!(context.body.starts_with("### ResolvedAnswerState"));
    assert!(context.body.contains("support_state: no_evidence"));
    assert!(context.body.contains("current_value: null"));
    assert!(!context.body.contains("配送の承認者は愛子でした。"));

    let historical = store
        .project_answer_ready_state(
            &scope,
            &AnswerReadyStateRequest {
                selections: &[StateReadSelection {
                    slot_id: slot_id.clone(),
                    view: StateReadView::Timeline,
                    role: StateReadRole::AnswerTarget,
                }],
                ..answer_request(
                    "expired-target-history",
                    "配送 承認者",
                    std::slice::from_ref(&historical_hit),
                    20,
                    0,
                    Some(30),
                )
            },
        )
        .unwrap();
    let historical_context = build_answer_ready_state_context(
        &[],
        &historical,
        &[],
        std::slice::from_ref(&historical_hit),
        ContextOptions {
            token_budget: 512,
            include_provenance: true,
        },
    );
    assert!(historical_context.body.contains("read_view: timeline"));
    assert!(historical_context
        .body
        .contains("配送の承認者は愛子でした。"));

    store
        .append_claim(
            &make_claim(
                &scope,
                "claim_delivery_approver_reasserted",
                "配送",
                "承認者",
                Some("Lucía"),
                40,
                (ClaimKind::Fact, ClaimPolarity::Affirmative),
            ),
            None,
        )
        .unwrap();
    let restored = store
        .project_answer_ready_state(
            &scope,
            &AnswerReadyStateRequest {
                selections: &[StateReadSelection {
                    slot_id,
                    view: StateReadView::Current,
                    role: StateReadRole::AnswerTarget,
                }],
                ..answer_request("restored-target", "配送 承認者", &[], 20, 0, Some(41))
            },
        )
        .unwrap();
    assert_eq!(restored.support.slots.len(), 1);
    assert_eq!(
        restored.support.slots[0].state,
        AnswerSupportState::Supported
    );
    assert_eq!(
        restored.resolved_answer_slots()[0].current_value.as_deref(),
        Some("Lucía")
    );

    let _ = fs::remove_dir_all(dir);
}

#[test]
fn mixed_answer_targets_have_one_authoritative_state_per_slot() {
    let _guard = crate::TEST_STORE_MUTEX.lock().unwrap();
    let dir = temp_dir("mixed_answer_target_authority");
    let store = EvidencedStore::create(&dir, 3).unwrap();
    let scope = scope();
    let current = make_claim(
        &scope,
        "claim_route_status_current",
        "ruta",
        "estado",
        Some("activa"),
        20,
        (ClaimKind::Fact, ClaimPolarity::Affirmative),
    );
    let mut expired = make_claim(
        &scope,
        "claim_route_approver_expired",
        "ruta",
        "承認者",
        Some("愛子"),
        10,
        (ClaimKind::Fact, ClaimPolarity::Affirmative),
    );
    expired.valid_to_ms = Some(15);
    store.append_claim(&current, None).unwrap();
    store.append_claim(&expired, None).unwrap();

    let slots = store.scan_slots(&scope, usize::MAX, Some(30)).unwrap();
    let current_slot = slots
        .iter()
        .find(|slot| slot.predicate.as_deref() == Some("estado"))
        .unwrap()
        .slot_key
        .clone();
    let expired_slot = slots
        .iter()
        .find(|slot| slot.predicate.as_deref() == Some("承認者"))
        .unwrap()
        .slot_key
        .clone();
    let hits = [
        SpanSearchHit {
            span: span_record(
                "span_claim_route_status_current",
                MemoryStatus::Active,
                Some(20),
            ),
            score: 1.0,
        },
        SpanSearchHit {
            span: span_record(
                "span_claim_route_approver_expired",
                MemoryStatus::Active,
                Some(10),
            ),
            score: 0.9,
        },
    ];
    let projection = store
        .project_answer_ready_state(
            &scope,
            &AnswerReadyStateRequest {
                selections: &[
                    StateReadSelection {
                        slot_id: current_slot.clone(),
                        view: StateReadView::Current,
                        role: StateReadRole::AnswerTarget,
                    },
                    StateReadSelection {
                        slot_id: expired_slot.clone(),
                        view: StateReadView::Current,
                        role: StateReadRole::AnswerTarget,
                    },
                ],
                ..answer_request(
                    "mixed-targets",
                    "ruta estado 承認者",
                    &hits,
                    20,
                    0,
                    Some(30),
                )
            },
        )
        .unwrap();

    assert_eq!(projection.support.slots.len(), 2);
    assert_eq!(
        projection
            .support
            .slots
            .iter()
            .filter(|slot| slot.slot_id == current_slot)
            .count(),
        1
    );
    assert_eq!(
        projection
            .support
            .slots
            .iter()
            .find(|slot| slot.slot_id == current_slot)
            .unwrap()
            .state,
        AnswerSupportState::Supported
    );
    assert_eq!(
        projection
            .support
            .slots
            .iter()
            .filter(|slot| slot.slot_id == expired_slot)
            .count(),
        1
    );
    assert_eq!(
        projection
            .support
            .slots
            .iter()
            .find(|slot| slot.slot_id == expired_slot)
            .unwrap()
            .state,
        AnswerSupportState::NoEvidence
    );
    let resolved = projection.resolved_answer_slots();
    assert_eq!(resolved.len(), 2);
    let context = build_answer_ready_state_context(
        &[],
        &projection,
        &[],
        &hits,
        ContextOptions {
            token_budget: 768,
            include_provenance: true,
        },
    );
    assert_eq!(context.body.matches("### ResolvedAnswerState").count(), 2);
    assert!(!context.body.contains("### CurrentState"));

    let _ = fs::remove_dir_all(dir);
}

#[test]
fn named_correction_spares_the_replacement_claim_from_its_own_message() {
    let scope = scope();
    let mut old = make_claim(
        &scope,
        "condition_old",
        "user",
        "health_condition",
        Some("tendinitis"),
        10,
        (ClaimKind::Fact, ClaimPolarity::Affirmative),
    );
    old.slot_id = Some("slot_condition".to_string());
    old.source_sequence_no = Some(1);
    let mut new = old.clone();
    new.id = "condition_new".to_string();
    new.object_value = Some("chronic migraine".to_string());
    new.claim_text = "user health_condition is chronic migraine".to_string();
    new.valid_from_ms = Some(20);
    new.observed_at_ms = 20;
    new.source_sequence_no = Some(2);
    let mut correction = crate::ingest::add_correction(
        CorrectionInput {
            id: Some("retract_condition".to_string()),
            scope: scope.clone(),
            visibility: Visibility::Private,
            policy_tags: Vec::new(),
            operation: CorrectionOperation::Retract,
            target_type: "claim".to_string(),
            target_ids: Vec::new(),
            target_selector: Some("tendinitis".to_string()),
            new_value: None,
            reason: None,
            actor: ActorKind::User,
            authority: CorrectionAuthority::User,
            effective_at_ms: Some(20),
            applies_valid_from_ms: None,
            applies_valid_to_ms: None,
            cascade_policy: None,
            metadata_json: None,
        },
        20,
    );
    correction.target_match = CorrectionTargetMatch::CanonicalSlot;
    correction.target_slot_id = Some("slot_condition".to_string());
    correction.source_sequence_no = Some(2);

    assert!(correction_targets_claim(&correction, &old));
    assert!(!correction_targets_claim(&correction, &new));

    correction.target_selector = None;
    assert!(correction_targets_claim(&correction, &new));
}

#[test]
fn named_retraction_keeps_the_value_from_its_own_message_current() {
    let _guard = crate::TEST_STORE_MUTEX.lock().unwrap();
    let dir = temp_dir("named_retraction_same_message");
    let store = EvidencedStore::create(&dir, 3).unwrap();
    let scope = scope();
    let old = make_claim(
        &scope,
        "condition_old",
        "user",
        "health_condition",
        Some("tendinitis"),
        10,
        (ClaimKind::Fact, ClaimPolarity::Affirmative),
    );
    let new = make_claim(
        &scope,
        "condition_new",
        "user",
        "health_condition",
        Some("chronic migraine"),
        20,
        (ClaimKind::Fact, ClaimPolarity::Affirmative),
    );
    store.append_claim(&old, None).unwrap();
    store.append_claim(&new, None).unwrap();
    let stored_new = store
        .scan_claims(&scope, usize::MAX, None)
        .unwrap()
        .into_iter()
        .find(|claim| claim.id == new.id)
        .unwrap();
    let slot_id = stored_new.slot_id.clone().unwrap();
    let mut correction = crate::ingest::add_correction(
        CorrectionInput {
            id: Some("retract_condition".to_string()),
            scope: scope.clone(),
            visibility: Visibility::Private,
            policy_tags: Vec::new(),
            operation: CorrectionOperation::Retract,
            target_type: "claim".to_string(),
            target_ids: Vec::new(),
            target_selector: Some("tendinitis".to_string()),
            new_value: None,
            reason: None,
            actor: ActorKind::User,
            authority: CorrectionAuthority::User,
            effective_at_ms: Some(20),
            applies_valid_from_ms: None,
            applies_valid_to_ms: None,
            cascade_policy: None,
            metadata_json: None,
        },
        20,
    );
    correction.target_match = CorrectionTargetMatch::CanonicalSlot;
    correction.target_slot_id = Some(slot_id.clone());
    correction.source_span_ids = new.source_span_ids.clone();
    correction.source_episode_ids = new.source_episode_ids.clone();
    correction.source_sequence_no = stored_new.source_sequence_no;
    store.add_correction(&correction).unwrap();

    let states = store
        .scan_state_records(&scope, state_scan(20, Some(20)))
        .unwrap();
    let slot_states = states
        .iter()
        .filter(|state| state.slot_id.as_ref() == Some(&slot_id))
        .collect::<Vec<_>>();
    assert!(
        slot_states.iter().any(|state| {
            matches!(state.state_kind, StateRecordKind::Current)
                && state.object_value.as_deref() == Some("chronic migraine")
        }),
        "{slot_states:#?}"
    );
    assert!(!slot_states
        .iter()
        .any(|state| matches!(state.state_kind, StateRecordKind::Tombstone)));

    let _ = std::fs::remove_dir_all(dir);
}

#[test]
fn forget_erases_a_value_restated_in_its_own_message() {
    let scope = scope();
    let mut restated = make_claim(
        &scope,
        "condition_restated",
        "user",
        "health_condition",
        Some("High blood pressure"),
        20,
        (ClaimKind::Fact, ClaimPolarity::Affirmative),
    );
    restated.slot_id = Some("slot_condition".to_string());
    restated.source_sequence_no = Some(2);
    let mut correction = crate::ingest::add_correction(
        CorrectionInput {
            id: Some("forget_condition".to_string()),
            scope: scope.clone(),
            visibility: Visibility::Private,
            policy_tags: Vec::new(),
            operation: CorrectionOperation::Retract,
            target_type: "claim".to_string(),
            target_ids: Vec::new(),
            target_selector: Some("Previously stored value: High blood pressure".to_string()),
            new_value: None,
            reason: None,
            actor: ActorKind::User,
            authority: CorrectionAuthority::User,
            effective_at_ms: Some(20),
            applies_valid_from_ms: None,
            applies_valid_to_ms: None,
            cascade_policy: None,
            metadata_json: None,
        },
        20,
    );
    correction.target_match = CorrectionTargetMatch::CanonicalSlot;
    correction.target_slot_id = Some("slot_condition".to_string());
    correction.source_sequence_no = Some(2);
    assert!(correction_targets_claim(&correction, &restated));

    correction.operation = CorrectionOperation::Forget;
    correction.target_selector = Some("tendinitis".to_string());
    assert!(correction_targets_claim(&correction, &restated));
}

#[test]
fn same_day_values_keep_their_message_order_in_history() {
    assert_same_day_history(false, [10, 10, 20], false);
    assert_same_day_history(false, [10, 20, 20], false);
}

#[test]
fn same_day_values_written_in_one_batch_keep_their_message_order_in_history() {
    assert_same_day_history(true, [10, 10, 20], false);
    assert_same_day_history(true, [10, 20, 20], false);
}

#[test]
fn a_value_replaced_by_a_correction_the_same_day_stays_in_history() {
    assert_same_day_history(true, [10, 20, 20], true);
}

/// `replace_second` has the third message also replace the second value with a correction.
fn assert_same_day_history(in_one_batch: bool, valid_from: [i64; 3], replace_second: bool) {
    let _guard = crate::TEST_STORE_MUTEX.lock().unwrap();
    let dir = temp_dir("same_day_history");
    let store = EvidencedStore::create(&dir, 3).unwrap();
    let scope = scope();
    let mut claims = Vec::new();
    for (sequence, (value, valid_from)) in ["Brimvault", "Tallowmark", "Corvanet"]
        .into_iter()
        .zip(valid_from)
        .enumerate()
    {
        let claim = make_claim(
            &scope,
            &format!("secret_manager_{value}"),
            "team",
            "secret_manager",
            Some(value),
            valid_from,
            (ClaimKind::Fact, ClaimPolarity::Affirmative),
        );
        store
            .append_episode(&EpisodeRecord {
                id: claim.source_episode_ids[0].clone(),
                scope: scope.clone(),
                status: MemoryStatus::Active,
                visibility: Visibility::Private,
                policy_tags: Vec::new(),
                source_kind: SourceKind::UserMessage,
                actor: ActorKind::User,
                sequence_no: sequence as i64 + 1,
                temporal: crate::types::TemporalFields {
                    created_at_ms: valid_from,
                    ingested_at_ms: valid_from,
                    event_time_ms: None,
                    valid_from_ms: None,
                    valid_to_ms: None,
                },
                raw_text: value.to_string(),
                blob_ref: None,
                mime_type: None,
                content_hash: value.to_string(),
                causal_parent_ids: Vec::new(),
                metadata_json: None,
            })
            .unwrap();
        claims.push(claim);
    }
    let corrections = if replace_second {
        let mut correction = crate::ingest::add_correction(
            CorrectionInput {
                id: Some("replace_secret_manager".to_string()),
                scope: scope.clone(),
                visibility: Visibility::Private,
                policy_tags: Vec::new(),
                operation: CorrectionOperation::Replace,
                target_type: "claim".to_string(),
                target_ids: vec![claims[1].id.clone()],
                target_selector: None,
                new_value: Some("Corvanet".to_string()),
                reason: None,
                actor: ActorKind::User,
                authority: CorrectionAuthority::User,
                effective_at_ms: Some(valid_from[2]),
                applies_valid_from_ms: None,
                applies_valid_to_ms: None,
                cascade_policy: None,
                metadata_json: None,
            },
            valid_from[2],
        );
        correction.source_span_ids = claims[2].source_span_ids.clone();
        correction.source_episode_ids = claims[2].source_episode_ids.clone();
        vec![correction]
    } else {
        Vec::new()
    };
    if in_one_batch {
        store
            .apply_state_mutation_batch(StateMutationBatch {
                extraction_job: None,
                scope: scope.clone(),
                transaction_time_ms: 20,
                propagation_seed: "same-day".to_string(),
                max_rule_hops: 8,
                claims,
                entities: Vec::new(),
                rules: Vec::new(),
                slot_aliases: Vec::new(),
                corrections,
            })
            .unwrap();
    } else {
        for claim in &claims {
            store.append_claim(claim, None).unwrap();
        }
    }
    let slot_id = store
        .scan_slots(&scope, usize::MAX, Some(30))
        .unwrap()
        .into_iter()
        .find(|slot| slot.predicate.as_deref() == Some("secret_manager"))
        .unwrap()
        .slot_key;

    let projection = store
        .project_answer_ready_state(
            &scope,
            &AnswerReadyStateRequest {
                selections: &[StateReadSelection {
                    slot_id: slot_id.clone(),
                    view: StateReadView::Timeline,
                    role: StateReadRole::AnswerTarget,
                }],
                ..answer_request("history", "Which secret managers?", &[], 20, 20, Some(30))
            },
        )
        .unwrap();
    let history = projection
        .slot_histories
        .iter()
        .find(|history| history.slot_id == slot_id)
        .unwrap();
    let values = history
        .versions
        .iter()
        .filter(|version| matches!(version.state_kind, StateRecordKind::Current))
        .filter_map(|version| version.object_value.as_deref())
        .collect::<Vec<_>>();
    let mut distinct = values.clone();
    distinct.dedup();
    assert_eq!(distinct, vec!["Brimvault", "Tallowmark", "Corvanet"]);

    let current = store
        .scan_state_records(&scope, state_scan(10, Some(valid_from[2])))
        .unwrap()
        .into_iter()
        .filter(|state| state.slot_id.as_ref() == Some(&slot_id))
        .filter_map(|state| state.object_value)
        .collect::<Vec<_>>();
    assert_eq!(current, vec!["Corvanet"]);

    let _ = std::fs::remove_dir_all(dir);
}

#[test]
fn read_without_a_time_keeps_a_state_until_its_end_time_passes() {
    let _guard = crate::TEST_STORE_MUTEX.lock().unwrap();
    let store = EvidencedStore::create(&temp_dir("future_end_time"), 3).unwrap();
    let scope = scope();
    let now_ms = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_millis() as i64;
    let day_ms = 86_400_000;
    for (id, predicate, value, valid_to_ms) in [
        ("claim_leave", "work status", "on leave", now_ms + day_ms),
        ("claim_trip", "location", "in Lisbon", now_ms - day_ms),
    ] {
        let mut claim = make_claim(
            &scope,
            id,
            "user",
            predicate,
            Some(value),
            now_ms - 2 * day_ms,
            (ClaimKind::Fact, ClaimPolarity::Affirmative),
        );
        claim.valid_to_ms = Some(valid_to_ms);
        store.append_claim(&claim, None).unwrap();
    }
    let values = store
        .scan_state_records(&scope, state_scan(10, None))
        .unwrap()
        .into_iter()
        .filter_map(|record| record.object_value)
        .collect::<Vec<_>>();

    assert_eq!(values, ["on leave"]);
}

#[test]
fn read_without_a_time_takes_the_state_that_holds_now_and_not_its_scheduled_successor() {
    let _guard = crate::TEST_STORE_MUTEX.lock().unwrap();
    let store = EvidencedStore::create(&temp_dir("scheduled_successor"), 3).unwrap();
    let scope = scope();
    let now_ms = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_millis() as i64;
    let day_ms = 86_400_000;
    let change_ms = now_ms + day_ms;
    let office = |id: &str, value: &str, observed_at_ms: i64| {
        let kind = (ClaimKind::Fact, ClaimPolarity::Affirmative);
        make_claim(
            &scope,
            id,
            "user",
            "office",
            Some(value),
            observed_at_ms,
            kind,
        )
    };
    let mut current = office("claim_office", "Porto", now_ms - 2 * day_ms);
    current.valid_to_ms = Some(change_ms);
    let mut scheduled = office("claim_office_next", "Lisbon", now_ms - day_ms);
    scheduled.valid_from_ms = Some(change_ms);
    store.append_claim(&current, None).unwrap();
    store.append_claim(&scheduled, None).unwrap();
    let values_at = |at_ms: Option<i64>| {
        store
            .scan_state_records(&scope, state_scan(10, at_ms))
            .unwrap()
            .into_iter()
            .filter_map(|record| record.object_value)
            .collect::<Vec<_>>()
    };

    assert_eq!(values_at(None), ["Porto"]);
    assert_eq!(values_at(Some(change_ms - 1)), ["Porto"]);
    assert_eq!(values_at(Some(change_ms)), ["Lisbon"]);
}

#[test]
fn the_latest_removal_of_a_set_member_decides_in_any_claim_order() {
    let scope = scope();
    let allergy = |id: &str, at_ms: i64, status: MemoryStatus| {
        let mut claim = make_claim(
            &scope,
            id,
            "user",
            "allergy",
            Some("peanuts"),
            at_ms,
            (ClaimKind::Preference, ClaimPolarity::Affirmative),
        );
        claim.status = status;
        claim
    };
    let stated_between = allergy("claim_between", 25, MemoryStatus::Active);
    let slot_key = crate::store::lifecycle::claim_slot_lifecycle_key(&stated_between);
    let (early, late) = (
        allergy("claim_removed_early", 20, MemoryStatus::Tombstoned),
        allergy("claim_removed_late", 30, MemoryStatus::Tombstoned),
    );
    for claims in [[early.clone(), late.clone()], [late, early]] {
        let removals = SetMemberRemovals::from_claims(&claims);
        assert!(removals.removes(&slot_key, &stated_between));
    }
}

/// Kind, value, and valid interval of one state record.
type StateSummary = (StateRecordKind, Option<String>, Option<i64>, Option<i64>);

/// Writes each (time, claims, corrections) batch of one store, then returns the kind and value
/// of every state record that holds now.
fn current_state_after(
    label: &str,
    batches: impl Fn(&MemoryScope) -> Vec<(i64, Vec<ClaimRecord>, Vec<CorrectionRecord>)>,
) -> Vec<StateSummary> {
    let dir = temp_dir(label);
    let store = EvidencedStore::create(&dir, 3).unwrap();
    let scope = scope();
    for (time_ms, claims, corrections) in batches(&scope) {
        store
            .apply_state_mutation_batch(StateMutationBatch {
                extraction_job: None,
                scope: scope.clone(),
                transaction_time_ms: time_ms,
                propagation_seed: format!("{label}_{time_ms}"),
                max_rule_hops: 8,
                claims,
                entities: Vec::new(),
                rules: Vec::new(),
                slot_aliases: Vec::new(),
                corrections,
            })
            .unwrap();
    }
    let current = store
        .scan_state_records(&scope, state_scan(usize::MAX, None))
        .unwrap()
        .into_iter()
        .map(|record| {
            (
                record.state_kind,
                record.object_value,
                record.valid_from_ms,
                record.valid_to_ms,
            )
        })
        .collect();
    let _ = std::fs::remove_dir_all(&dir);
    current
}

fn city(
    scope: &MemoryScope,
    id: &str,
    value: &str,
    from_ms: i64,
    to_ms: Option<i64>,
) -> ClaimRecord {
    let mut claim = make_claim(
        scope,
        id,
        "user",
        "lives in",
        Some(value),
        from_ms,
        (ClaimKind::Fact, ClaimPolarity::Affirmative),
    );
    claim.valid_to_ms = to_ms;
    claim
}

#[test]
fn retracting_a_replaced_claim_keeps_the_newer_value_current() {
    let _guard = crate::TEST_STORE_MUTEX.lock().unwrap();
    let current = current_state_after("retract_replaced_claim", |scope| {
        vec![
            (
                100,
                vec![city(scope, "claim_denver", "Denver", 10, None)],
                vec![],
            ),
            (
                200,
                vec![city(scope, "claim_boston", "Boston", 30, None)],
                vec![],
            ),
            (
                300,
                vec![],
                vec![claim_correction(
                    scope,
                    CorrectionOperation::Retract,
                    "claim_denver",
                    40,
                )],
            ),
        ]
    });
    assert_eq!(
        current,
        [(
            StateRecordKind::Current,
            Some("Boston".to_string()),
            Some(30),
            None
        )]
    );
}

#[test]
fn restore_brings_a_value_back_after_the_newer_value_was_retracted() {
    let _guard = crate::TEST_STORE_MUTEX.lock().unwrap();
    for retracted_first in [false, true] {
        let current = current_state_after("restore_after_newer_retracted", |scope| {
            let retract = |target: &str, at_ms: i64| {
                claim_correction(scope, CorrectionOperation::Retract, target, at_ms)
            };
            let mut batches = vec![
                (
                    100,
                    vec![city(scope, "claim_denver", "Denver", 10, None)],
                    vec![],
                ),
                (
                    200,
                    vec![city(scope, "claim_boston", "Boston", 30, None)],
                    vec![],
                ),
                (300, vec![], vec![retract("claim_boston", 35)]),
                (
                    400,
                    vec![],
                    vec![claim_correction(
                        scope,
                        CorrectionOperation::Restore,
                        "claim_denver",
                        40,
                    )],
                ),
            ];
            if retracted_first {
                batches.insert(1, (150, vec![], vec![retract("claim_denver", 20)]));
            }
            batches
        });
        assert_eq!(
            current,
            [(
                StateRecordKind::Current,
                Some("Denver".to_string()),
                Some(40),
                None
            )],
            "Denver retracted before Boston: {retracted_first}"
        );
    }
}

#[test]
fn retracting_a_claim_after_its_replacement_ended_does_not_depend_on_the_read_time() {
    let scope = scope();
    let denver = city(&scope, "claim_denver", "Denver", 10, None);
    let boston = city(&scope, "claim_boston", "Boston", 20, Some(30));
    let retract = claim_correction(&scope, CorrectionOperation::Retract, "claim_denver", 40);
    let current = |claims: Vec<ClaimRecord>, at_ms: Option<i64>| {
        resolve_current_claims(
            apply_corrections_to_claims(claims, &[], std::slice::from_ref(&retract), at_ms),
            10,
        )
        .into_iter()
        .map(|claim| (claim.id, claim.status, claim.valid_from_ms))
        .collect::<Vec<_>>()
    };

    let without_time = current(vec![denver.clone(), boston], None);
    let at_correction = current(vec![denver], Some(40));
    assert_eq!(without_time, at_correction);
    assert_eq!(
        at_correction,
        [(
            "claim_denver".to_string(),
            MemoryStatus::Retracted,
            Some(40)
        )]
    );
}

#[test]
fn restore_brings_a_value_back_after_the_newer_value_was_replaced_and_its_replacement_retracted() {
    let scope = scope();
    let denver = city(&scope, "claim_denver", "Denver", 10, None);
    let boston = city(&scope, "claim_boston", "Boston", 30, None);
    let mut replace_boston =
        claim_correction(&scope, CorrectionOperation::Replace, "claim_boston", 35);
    replace_boston.new_value = Some("Chicago".to_string());
    let chicago = replacement_claim_from_correction(&replace_boston, &boston).unwrap();
    let corrections = [
        replace_boston,
        claim_correction(&scope, CorrectionOperation::Retract, &chicago.id, 38),
        claim_correction(&scope, CorrectionOperation::Restore, "claim_denver", 40),
    ];

    let current = resolve_current_claims(
        apply_corrections_to_claims(vec![denver, boston], &[], &corrections, None),
        10,
    )
    .into_iter()
    .map(|claim| (claim.id, claim.status, claim.valid_from_ms))
    .collect::<Vec<_>>();
    assert_eq!(
        current,
        [("claim_denver".to_string(), MemoryStatus::Active, Some(40))]
    );
}

#[test]
fn restore_brings_a_value_back_after_the_newer_value_was_marked_stale() {
    let _guard = crate::TEST_STORE_MUTEX.lock().unwrap();
    let current = current_state_after("restore_after_newer_stale", |scope| {
        vec![
            (
                100,
                vec![city(scope, "claim_denver", "Denver", 10, None)],
                vec![],
            ),
            (
                200,
                vec![city(scope, "claim_boston", "Boston", 30, None)],
                vec![],
            ),
            (
                300,
                vec![],
                vec![claim_correction(
                    scope,
                    CorrectionOperation::MarkStale,
                    "claim_boston",
                    35,
                )],
            ),
            (
                400,
                vec![],
                vec![claim_correction(
                    scope,
                    CorrectionOperation::Restore,
                    "claim_denver",
                    40,
                )],
            ),
        ]
    });
    assert_eq!(
        current,
        [(
            StateRecordKind::Current,
            Some("Denver".to_string()),
            Some(40),
            None
        )]
    );
}

#[test]
fn a_selector_correction_binds_to_a_matching_claim_in_the_same_batch() {
    let _guard = crate::TEST_STORE_MUTEX.lock().unwrap();
    let dir = temp_dir("pending_claim_selector_target");
    let store = crate::test_store(&dir, 3).unwrap();
    let scope = scope();
    let pending = make_claim(
        &scope,
        "pending_city",
        "user",
        "city",
        Some("Quixadaville"),
        10,
        (ClaimKind::Fact, ClaimPolarity::Affirmative),
    );
    let correction = crate::ingest::add_correction(
        CorrectionInput {
            id: Some("forget_city".to_string()),
            scope: scope.clone(),
            visibility: Visibility::Private,
            policy_tags: Vec::new(),
            operation: CorrectionOperation::Forget,
            target_type: "claim".to_string(),
            target_ids: Vec::new(),
            target_selector: Some("Quixadaville".to_string()),
            new_value: None,
            reason: None,
            actor: ActorKind::User,
            authority: CorrectionAuthority::User,
            effective_at_ms: Some(20),
            applies_valid_from_ms: None,
            applies_valid_to_ms: None,
            cascade_policy: None,
            metadata_json: None,
        },
        20,
    );
    let resolved = store
        .resolve_correction_target_with_pending_claims(&correction, &[pending])
        .map(|correction| (correction.target_ids, correction.target_slot_id));
    let _ = std::fs::remove_dir_all(dir);

    let slot_id = canonical_slot_id(None, "user", "city");
    assert_eq!(
        resolved,
        Ok((vec!["pending_city".to_string()], Some(slot_id)))
    );
}

#[test]
fn a_selector_retraction_spares_a_claim_of_its_batch_whose_text_only_mentions_the_value() {
    let _guard = crate::TEST_STORE_MUTEX.lock().unwrap();
    let dir = temp_dir("selector_retraction_spares_batch_claim");
    let store = EvidencedStore::create(&dir, 3).unwrap();
    let scope = scope();
    let city = |id: &str, value: &str, at_ms: i64| {
        make_claim(
            &scope,
            id,
            "user",
            "city",
            Some(value),
            at_ms,
            (ClaimKind::Fact, ClaimPolarity::Affirmative),
        )
    };
    store
        .append_claim(&city("c_denver", "Denver", 10), None)
        .unwrap();
    let mut boston = city("c_boston", "Boston", 100);
    boston.claim_text = "user moved from Denver to Boston".to_string();
    let mut retract = crate::ingest::add_correction(
        CorrectionInput {
            id: Some("r_old_city".to_string()),
            scope: scope.clone(),
            visibility: Visibility::Private,
            policy_tags: Vec::new(),
            operation: CorrectionOperation::Retract,
            target_type: "claim".to_string(),
            target_ids: Vec::new(),
            target_selector: Some("Denver".to_string()),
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
    retract.source_span_ids = boston.source_span_ids.clone();
    retract.source_episode_ids = boston.source_episode_ids.clone();
    store
        .apply_state_mutation_batch(StateMutationBatch {
            extraction_job: None,
            scope: scope.clone(),
            transaction_time_ms: 300,
            propagation_seed: "selector_retraction".to_string(),
            max_rule_hops: 8,
            claims: vec![boston],
            entities: Vec::new(),
            rules: Vec::new(),
            slot_aliases: Vec::new(),
            corrections: vec![retract],
        })
        .unwrap();
    let target_ids = store
        .scan_corrections(&scope, usize::MAX)
        .unwrap()
        .into_iter()
        .map(|correction| correction.target_ids)
        .collect::<Vec<_>>();
    let states = store
        .scan_state_records(&scope, state_scan(usize::MAX, Some(150)))
        .unwrap()
        .into_iter()
        .map(|state| (state.state_kind, state.object_value))
        .collect::<Vec<_>>();
    let _ = std::fs::remove_dir_all(dir);

    assert_eq!(target_ids, [vec!["c_denver".to_string()]]);
    assert_eq!(
        states,
        [(StateRecordKind::Current, Some("Boston".to_string()))]
    );
}

#[test]
fn a_forget_by_id_of_a_later_claim_keeps_the_earlier_value_and_ends_what_rules_derive_from_it() {
    let _guard = crate::TEST_STORE_MUTEX.lock().unwrap();
    // A manual claim or forget cites no message, so it has no sequence number. A batch needs
    // a message.
    for (in_batch, bea_from_message, from_message, forget_at) in [
        (false, true, true, 20),
        (true, true, true, 20),
        (false, true, false, 20),
        (false, true, false, 1000),
        (false, false, false, 20),
        (false, false, false, 1000),
    ] {
        let case = format!(
            "in batch {in_batch}, bea from message {bea_from_message}, forget from message \
             {from_message}, at {forget_at}"
        );
        let dir = temp_dir("forget_later_claim_keeps_earlier_value");
        let store = EvidencedStore::create(&dir, 3).unwrap();
        let scope = scope();
        // The messages come in this order: ana, bea, then the forget.
        for (sequence_no, episode_id) in [(1, "ep_c_ana"), (2, "ep_c_bea"), (3, "ep_forget")] {
            store
                .ingest_episode(
                    crate::ingest::EpisodeInput {
                        id: Some(episode_id.to_string()),
                        scope: scope.clone(),
                        visibility: Visibility::Private,
                        policy_tags: Vec::new(),
                        source_kind: SourceKind::UserMessage,
                        actor: ActorKind::User,
                        sequence_no,
                        event_time_ms: Some(10),
                        valid_from_ms: None,
                        valid_to_ms: None,
                        raw_text: episode_id.to_string(),
                        blob_ref: None,
                        mime_type: None,
                        causal_parent_ids: Vec::new(),
                        metadata_json: None,
                    },
                    10,
                    &crate::ChunkOptions::default(),
                )
                .unwrap();
        }
        store.add_rule(make_derived_rule_inputs()).unwrap();
        let owner = |id: &str, value: &str, at_ms: i64| {
            make_claim(
                &scope,
                id,
                "project",
                "owner",
                Some(value),
                at_ms,
                (ClaimKind::Fact, ClaimPolarity::Affirmative),
            )
        };
        store
            .append_claim(&owner("c_ana", "ana", 10), None)
            .unwrap();
        let mut bea = owner("c_bea", "bea", 1000);
        if !bea_from_message {
            bea.source_span_ids.clear();
            bea.source_episode_ids.clear();
        }
        store.append_claim(&bea, None).unwrap();
        let mut forget = claim_correction(&scope, CorrectionOperation::Forget, "c_bea", forget_at);
        if from_message {
            forget.source_episode_ids = vec!["ep_forget".to_string()];
        } else {
            forget.source_span_ids.clear();
            forget.source_episode_ids.clear();
        }
        if in_batch {
            store
                .apply_state_mutation_batch(StateMutationBatch {
                    extraction_job: None,
                    scope: scope.clone(),
                    transaction_time_ms: 300,
                    propagation_seed: "forget_later_claim".to_string(),
                    max_rule_hops: 8,
                    claims: Vec::new(),
                    entities: Vec::new(),
                    rules: Vec::new(),
                    slot_aliases: Vec::new(),
                    corrections: vec![forget],
                })
                .unwrap();
        } else {
            store.add_correction(&forget).unwrap();
        }
        let values_at = |at_ms: i64| {
            let mut values = store
                .scan_state_records(&scope, state_scan(usize::MAX, Some(at_ms)))
                .unwrap()
                .into_iter()
                .filter(|state| {
                    matches!(
                        state.state_kind,
                        StateRecordKind::Current | StateRecordKind::Derived
                    )
                })
                .map(|state| (state.predicate, state.object_value))
                .collect::<Vec<_>>();
            values.sort();
            values
        };
        let claims_at_50 = store
            .scan_current_claims(&scope, usize::MAX, Some(50))
            .unwrap()
            .into_iter()
            .filter(|claim| claim.predicate.as_deref() == Some("owner"))
            .map(|claim| claim.object_value)
            .collect::<Vec<_>>();
        let (at_50, at_2000) = (values_at(50), values_at(2000));
        let _ = std::fs::remove_dir_all(dir);

        let value =
            |predicate: &str, value: &str| (Some(predicate.to_string()), Some(value.to_string()));
        assert_eq!(claims_at_50, [Some("ana".to_string())], "{case}");
        assert_eq!(
            at_50,
            [value("owner", "ana"), value("reviewer", "ana")],
            "{case}"
        );
        assert!(
            at_2000
                .iter()
                .all(|(_, value)| value.as_deref() != Some("bea")),
            "{case}: {at_2000:?}"
        );
    }
}

#[test]
fn claim_correction_order_is_a_total_order_when_only_some_corrections_have_a_sequence() {
    let at = |id: &str, sequence: Option<i64>| {
        let mut correction = crate::ingest::add_correction(
            CorrectionInput {
                id: Some(id.to_string()),
                scope: scope(),
                visibility: Visibility::Private,
                policy_tags: Vec::new(),
                operation: CorrectionOperation::Retract,
                target_type: "claim".to_string(),
                target_ids: vec!["claim".to_string()],
                target_selector: None,
                new_value: None,
                reason: None,
                actor: ActorKind::User,
                authority: CorrectionAuthority::User,
                effective_at_ms: Some(20),
                applies_valid_from_ms: None,
                applies_valid_to_ms: None,
                cascade_policy: None,
                metadata_json: None,
            },
            20,
        );
        correction.source_sequence_no = sequence;
        correction
    };
    let corrections = [at("z", Some(1)), at("m", None), at("a", Some(2))];
    let order = crate::store::lifecycle::claim_correction_order;
    // A correction that no message carries, such as one of the user, takes effect last.
    assert!(order(&corrections[1], &corrections[2]).is_gt());
    for a in &corrections {
        for b in &corrections {
            for c in &corrections {
                if order(a, b).is_le() && order(b, c).is_le() {
                    assert!(
                        order(a, c).is_le(),
                        "{} <= {} <= {} but not {} <= {}",
                        a.id,
                        b.id,
                        c.id,
                        a.id,
                        c.id
                    );
                }
            }
        }
    }
}

#[test]
fn retracting_a_replaced_claim_does_not_depend_on_the_read_time() {
    // Boston replaced Denver at 30 and holds at the retract of Denver at 40; Boston ends at 50.
    let _guard = crate::TEST_STORE_MUTEX.lock().unwrap();
    let dir = temp_dir("retract_replaced_read_time");
    let store = EvidencedStore::create(&dir, 3).unwrap();
    let scope = scope();
    for (time_ms, claims, corrections) in [
        (
            100,
            vec![city(&scope, "claim_denver", "Denver", 10, None)],
            vec![],
        ),
        (
            200,
            vec![city(&scope, "claim_boston", "Boston", 30, Some(50))],
            vec![],
        ),
        (
            300,
            vec![],
            vec![claim_correction(
                &scope,
                CorrectionOperation::Retract,
                "claim_denver",
                40,
            )],
        ),
    ] {
        store
            .apply_state_mutation_batch(StateMutationBatch {
                extraction_job: None,
                scope: scope.clone(),
                transaction_time_ms: time_ms,
                propagation_seed: format!("retract_replaced_read_time_{time_ms}"),
                max_rule_hops: 8,
                claims,
                entities: Vec::new(),
                rules: Vec::new(),
                slot_aliases: Vec::new(),
                corrections,
            })
            .unwrap();
    }
    let current_at = |at_ms: i64| {
        store
            .scan_current_claims(&scope, 10, Some(at_ms))
            .unwrap()
            .into_iter()
            .map(|claim| (claim.id, claim.status, claim.valid_from_ms))
            .collect::<Vec<_>>()
    };
    let while_boston_holds = current_at(45);
    let after_boston_ends = current_at(60);

    let _ = std::fs::remove_dir_all(&dir);
    assert_eq!(
        while_boston_holds,
        [("claim_boston".to_string(), MemoryStatus::Active, Some(30))]
    );
    assert_eq!(
        after_boston_ends,
        [(
            "claim_denver".to_string(),
            MemoryStatus::Retracted,
            Some(10)
        )]
    );
}

#[test]
fn a_late_claim_falls_under_a_stored_slot_correction_that_takes_effect_after_it_starts() {
    // Denver held over [10, 30); the slot correction at 50 finds no value then. Chicago, written
    // later, holds from 20 on, so the correction ends it at 50.
    let _guard = crate::TEST_STORE_MUTEX.lock().unwrap();
    for operation in [CorrectionOperation::Forget, CorrectionOperation::Retract] {
        for appended in [false, true] {
            let dir = temp_dir("late_claim_under_stored_correction");
            let store = EvidencedStore::create(&dir, 3).unwrap();
            let scope = scope();
            let batch = |time_ms: i64, claims, corrections| StateMutationBatch {
                extraction_job: None,
                scope: scope.clone(),
                transaction_time_ms: time_ms,
                propagation_seed: format!("late_claim_{time_ms}"),
                max_rule_hops: 8,
                claims,
                entities: Vec::new(),
                rules: Vec::new(),
                slot_aliases: Vec::new(),
                corrections,
            };
            store
                .apply_state_mutation_batch(batch(
                    100,
                    vec![city(&scope, "claim_denver", "Denver", 10, Some(30))],
                    vec![],
                ))
                .unwrap();
            let mut correction = claim_correction(&scope, operation, "claim_denver", 50);
            correction.target_ids.clear();
            correction.target_match = CorrectionTargetMatch::CanonicalSlot;
            correction.target_subject_key = Some(canonical_slot_part("user"));
            correction.target_predicate_key = Some(canonical_slot_part("lives in"));
            store
                .apply_state_mutation_batch(batch(200, vec![], vec![correction]))
                .unwrap();
            let chicago = city(&scope, "claim_chicago", "Chicago", 20, None);
            if appended {
                store.append_claim(&chicago, None).unwrap();
            } else {
                store
                    .apply_state_mutation_batch(batch(300, vec![chicago], vec![]))
                    .unwrap();
            }
            let states_at = |at_ms: Option<i64>| {
                store
                    .scan_state_records(&scope, state_scan(usize::MAX, at_ms))
                    .unwrap()
                    .into_iter()
                    .map(|record| (record.state_kind, record.object_value, record.valid_from_ms))
                    .collect::<Vec<_>>()
            };
            let states = [Some(25), Some(60), None].map(states_at);
            let slot_id = store
                .scan_slots(&scope, usize::MAX, Some(25))
                .unwrap()
                .into_iter()
                .find(|slot| slot.predicate.as_deref() == Some("lives in"))
                .unwrap()
                .slot_key;
            let versions_after = store
                .slot_state_version_count(&scope, &slot_id, Some(60))
                .unwrap();

            let _ = std::fs::remove_dir_all(&dir);
            let label = format!("{operation:?}, appended: {appended}");
            let chicago_from_20 = (
                StateRecordKind::Current,
                Some("Chicago".to_string()),
                Some(20),
            );
            let deleted_from_50 = (StateRecordKind::Tombstone, None, Some(50));
            let [at_25, at_60, now] = states;
            if matches!(operation, CorrectionOperation::Retract) {
                assert_eq!(at_25, [chicago_from_20], "{label}");
            }
            assert_eq!(at_60, std::slice::from_ref(&deleted_from_50), "{label}");
            assert_eq!(now, [deleted_from_50], "{label}");
            assert!(versions_after > 0, "{label}");
        }
    }
}

#[test]
fn claim_is_newer_is_a_strict_order_when_only_some_claims_have_a_sequence() {
    let at = |id: &str, sequence: Option<i64>| {
        let mut claim = make_claim(
            &scope(),
            id,
            "user",
            "city",
            Some(id),
            20,
            (ClaimKind::Fact, ClaimPolarity::Affirmative),
        );
        claim.source_sequence_no = sequence;
        claim
    };
    let claims = [at("z", Some(1)), at("m", None), at("a", Some(2))];
    let newer = crate::store::lifecycle::claim_is_newer;
    for a in &claims {
        for b in &claims {
            for c in &claims {
                if newer(a, b) && newer(b, c) {
                    assert!(
                        newer(a, c),
                        "{} > {} > {} but not {} > {}",
                        a.id,
                        b.id,
                        c.id,
                        a.id,
                        c.id
                    );
                }
            }
        }
    }
    // A claim that no message carries is newer, as a correction that no message carries is later.
    assert!(newer(&claims[1], &claims[2]));
}

#[test]
fn forgetting_a_claim_before_it_starts_keeps_the_newer_claim_of_its_start_current() {
    let _guard = crate::TEST_STORE_MUTEX.lock().unwrap();
    let dir = temp_dir("forget_before_start_keeps_newer_claim");
    let store = EvidencedStore::create(&dir, 3).unwrap();
    let scope = scope();
    for (sequence_no, episode_id) in [(1, "ep_c_a"), (2, "ep_c_b"), (3, "ep_forget")] {
        store
            .ingest_episode(
                crate::ingest::EpisodeInput {
                    id: Some(episode_id.to_string()),
                    scope: scope.clone(),
                    visibility: Visibility::Private,
                    policy_tags: Vec::new(),
                    source_kind: SourceKind::UserMessage,
                    actor: ActorKind::User,
                    sequence_no,
                    event_time_ms: Some(10),
                    valid_from_ms: None,
                    valid_to_ms: None,
                    raw_text: episode_id.to_string(),
                    blob_ref: None,
                    mime_type: None,
                    causal_parent_ids: Vec::new(),
                    metadata_json: None,
                },
                10,
                &crate::ChunkOptions::default(),
            )
            .unwrap();
    }
    // Both claims start at 100, and "B" comes in the later message, so "B" holds from 100.
    for (id, value) in [("c_a", "A"), ("c_b", "B")] {
        store
            .append_claim(&city(&scope, id, value, 100, None), None)
            .unwrap();
    }
    let mut forget = claim_correction(&scope, CorrectionOperation::Forget, "c_a", 20);
    forget.source_episode_ids = vec!["ep_forget".to_string()];
    store.add_correction(&forget).unwrap();
    let at_150 = store
        .scan_state_records(&scope, state_scan(usize::MAX, Some(150)))
        .unwrap()
        .into_iter()
        .map(|state| (state.state_kind, state.object_value))
        .collect::<Vec<_>>();
    let _ = std::fs::remove_dir_all(dir);

    assert_eq!(at_150, [(StateRecordKind::Current, Some("B".to_string()))]);
}

#[test]
fn forgetting_one_trigger_keeps_the_value_another_rule_derives_at_the_same_position() {
    let _guard = crate::TEST_STORE_MUTEX.lock().unwrap();
    let dir = temp_dir("forget_trigger_keeps_sibling_derivation");
    let store = EvidencedStore::create(&dir, 3).unwrap();
    let scope = scope();
    for (id, predicate, confidence) in [
        ("rule_owner_reviewer", "owner", 0.5),
        ("rule_lead_reviewer", "lead", 0.9),
    ] {
        let mut rule = make_derived_rule_inputs();
        rule.id = Some(id.to_string());
        rule.trigger_predicate_key = predicate.to_string();
        rule.trigger_predicate = Some(predicate.to_string());
        rule.confidence = Some(confidence);
        store.add_rule(rule).unwrap();
    }
    for (id, predicate, value) in [("c_owner", "owner", "ana"), ("c_lead", "lead", "bea")] {
        let claim = make_claim(
            &scope,
            id,
            "project",
            predicate,
            Some(value),
            100,
            (ClaimKind::Fact, ClaimPolarity::Affirmative),
        );
        store.append_claim(&claim, None).unwrap();
    }
    let reviewer_at_150 = || {
        store
            .scan_state_records(&scope, state_scan(usize::MAX, Some(150)))
            .unwrap()
            .into_iter()
            .filter(|state| state.predicate.as_deref() == Some("reviewer"))
            .map(|state| (state.state_kind, state.object_value))
            .collect::<Vec<_>>()
    };
    let before = reviewer_at_150();
    let mut forget = claim_correction(&scope, CorrectionOperation::Forget, "c_owner", 20);
    forget.source_span_ids.clear();
    forget.source_episode_ids.clear();
    store.add_correction(&forget).unwrap();
    let after = reviewer_at_150();
    let _ = std::fs::remove_dir_all(dir);

    let bea = [(StateRecordKind::Derived, Some("bea".to_string()))];
    assert_eq!(before, bea);
    assert_eq!(after, bea);
}
