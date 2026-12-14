use super::*;

#[test]
fn memory_store_rejects_rules_without_source_evidence() {
    let _guard = crate::TEST_STORE_MUTEX.lock().unwrap();
    let dir = temp_dir("rule_source_evidence");
    let store = crate::test_store(&dir, 3).unwrap();

    let mut input = make_derived_rule_inputs();
    input.source_span_ids = Vec::new();
    assert!(store.add_rule(input).is_err());

    let mut second = make_derived_rule_inputs();
    second.id = Some("rule_no_episode".to_string());
    second.source_episode_ids = Vec::new();
    assert!(store.add_rule(second).is_err());
}

#[test]
fn memory_store_stores_explicit_rules_with_provenance() {
    let _guard = crate::TEST_STORE_MUTEX.lock().unwrap();
    let dir = temp_dir("rule_with_provenance");
    let store = EvidencedStore::create(&dir, 3).unwrap();

    let input = make_derived_rule_inputs();
    let rule = store.add_rule(input.clone()).unwrap();
    let rules = store.scan_rules(&scope(), 10, None).unwrap();

    assert_eq!(rules.len(), 1);
    assert_eq!(rules[0].id, rule.id);
    assert_eq!(
        rules[0].source_span_ids,
        vec!["rule_span_owner".to_string()]
    );
    assert_eq!(rules[0].source_episode_ids, vec!["ep_owner".to_string()]);
}

#[test]
fn memory_store_scan_rules_fails_on_undecodable_row() {
    let _guard = crate::TEST_STORE_MUTEX.lock().unwrap();
    let dir = temp_dir("rule_decode_error");
    let store = EvidencedStore::create(&dir, 3).unwrap();

    let rule = store.add_rule(make_derived_rule_inputs()).unwrap();
    let corrupt = rule_doc(&rule).unwrap().set("status", "not_a_status");
    let statuses = store.rules.upsert(vec![corrupt]).unwrap();
    assert!(statuses.iter().all(|status| status.is_ok()));

    assert!(store.scan_rules(&scope(), 10, None).is_err());
}

#[test]
fn memory_store_persists_surface_bound_rule_before_registry_resolution() {
    let _guard = crate::TEST_STORE_MUTEX.lock().unwrap();
    let dir = temp_dir("rule_surface_binding");
    let store = EvidencedStore::create(&dir, 3).unwrap();

    let mut input = make_derived_rule_inputs();
    input.trigger_subject_key = "proyecto alfa".to_string();
    input.trigger_predicate_key = "responsable".to_string();
    input.target_subject_key = "proyecto alfa".to_string();
    input.target_predicate_key = "revisor".to_string();
    input.trigger_subject = Some("Proyecto Alfa".to_string());
    input.trigger_predicate = Some("responsable".to_string());
    input.target_subject = Some("Proyecto Alfa".to_string());
    input.target_predicate = Some("revisor".to_string());

    let rule = store.add_rule(input).unwrap();
    assert_eq!(rule.trigger_binding_status, RuleBindingStatus::Bound);
    assert_eq!(rule.target_binding_status, RuleBindingStatus::Bound);
    assert!(rule.trigger_slot_id.is_some());
    assert!(rule.target_slot_id.is_some());
    assert_eq!(rule.source_span_ids, vec!["rule_span_owner"]);
    let slots = store.scan_slots(&scope(), 10, None).unwrap();
    assert_eq!(slots.len(), 2);
    assert!(slots.iter().all(|slot| {
        slot.source_rule_ids == vec![rule.id.clone()]
            && slot.valid_from_ms.is_none()
            && slot.valid_to_ms.is_none()
    }));
}

#[test]
fn memory_store_rebinds_rule_when_entity_alias_becomes_available() {
    let _guard = crate::TEST_STORE_MUTEX.lock().unwrap();
    let dir = temp_dir("rule_deferred_entity_binding");
    let store = EvidencedStore::create(&dir, 3).unwrap();

    let mut input = make_derived_rule_inputs();
    input.trigger_subject_key = "equipo norte".to_string();
    input.trigger_predicate_key = "responsable".to_string();
    input.target_subject_key = "equipo norte".to_string();
    input.target_predicate_key = "revisor".to_string();
    input.trigger_subject = Some("equipo norte".to_string());
    input.trigger_predicate = Some("responsable".to_string());
    input.target_subject = Some("equipo norte".to_string());
    input.target_predicate = Some("revisor".to_string());
    let before = store.add_rule(input).unwrap();
    assert_eq!(before.trigger_subject_entity_id, None);

    store
        .add_entity(
            EntityInput {
                id: Some("entity_equipo_norte".to_string()),
                scope: scope(),
                visibility: Visibility::Private,
                policy_tags: Vec::new(),
                entity_type: "team".to_string(),
                canonical_name: "Équipe Nord".to_string(),
                aliases: vec!["equipo norte".to_string()],
                source_claim_ids: vec!["claim_alias_equipo_norte".to_string()],
                merge_parent_ids: Vec::new(),
                split_from_id: None,
                confidence: Some(1.0),
            },
            None,
        )
        .unwrap();

    let after = store
        .scan_rules(&scope(), 10, None)
        .unwrap()
        .into_iter()
        .find(|rule| rule.id == before.id)
        .unwrap();
    assert_eq!(
        after.trigger_subject_entity_id.as_deref(),
        Some("entity_equipo_norte")
    );
    assert_eq!(
        after.target_subject_entity_id.as_deref(),
        Some("entity_equipo_norte")
    );
    assert_eq!(after.trigger_binding_status, RuleBindingStatus::Bound);
    assert_eq!(after.target_binding_status, RuleBindingStatus::Bound);
    assert_ne!(after.trigger_slot_id, before.trigger_slot_id);
    assert_eq!(after.source_span_ids, before.source_span_ids);
}

#[test]
fn memory_store_resolver_applies_derive_rule_on_changed_trigger() {
    let _guard = crate::TEST_STORE_MUTEX.lock().unwrap();
    let dir = temp_dir("rule_derive");
    let store = EvidencedStore::create(&dir, 3).unwrap();

    store.add_rule(make_derived_rule_inputs()).unwrap();
    let scope = scope();
    let claim = make_claim(
        &scope,
        "claim_owner",
        "project",
        "owner",
        Some("dana"),
        10,
        (ClaimKind::Fact, ClaimPolarity::Affirmative),
    );

    let applications = store
        .resolve_rules_for_changed_claims(&[claim], &BTreeSet::from(["claim_owner".to_string()]), 3)
        .unwrap();
    assert_eq!(applications.len(), 1);
    let derived = &applications[0].claim;
    assert_eq!(derived.subject.as_deref(), Some("project"));
    assert_eq!(derived.predicate.as_deref(), Some("reviewer"));
    assert_eq!(derived.object_value.as_deref(), Some("dana"));
}

fn ingest_sequenced_rule_evidence(
    store: &MemoryStore,
    id: &str,
    text: &str,
    sequence_no: i64,
    at_ms: i64,
) -> crate::ingest::IngestedEpisode {
    store
        .ingest_episode(
            crate::ingest::EpisodeInput {
                id: Some(id.to_string()),
                scope: scope(),
                visibility: Visibility::Private,
                policy_tags: Vec::new(),
                source_kind: SourceKind::UserMessage,
                actor: ActorKind::User,
                sequence_no,
                event_time_ms: Some(at_ms),
                valid_from_ms: Some(at_ms),
                valid_to_ms: None,
                raw_text: text.to_string(),
                blob_ref: None,
                mime_type: Some("text/plain".to_string()),
                causal_parent_ids: Vec::new(),
                metadata_json: None,
            },
            at_ms,
            &crate::ingest::ChunkOptions::default(),
        )
        .unwrap()
}

#[test]
fn on_change_rule_uses_episode_sequence_when_timestamps_are_equal() {
    let _guard = crate::TEST_STORE_MUTEX.lock().unwrap();
    let dir = temp_dir("rule_equal_timestamp_sequence");
    let store = crate::test_store(&dir, 3).unwrap();
    let at_ms = 100;
    let prior_evidence =
        ingest_sequenced_rule_evidence(&store, "episode_prior", "La responsable es Ana.", 0, at_ms);
    let rule_evidence = ingest_sequenced_rule_evidence(
        &store,
        "episode_rule",
        "Cuando cambie la responsable, la revisora seguirá ese valor.",
        1,
        at_ms,
    );
    let changed_evidence = ingest_sequenced_rule_evidence(
        &store,
        "episode_changed",
        "La responsable es Bea.",
        2,
        at_ms,
    );

    let mut prior = make_claim(
        &scope(),
        "claim_prior_owner",
        "proyecto",
        "responsable",
        Some("Ana"),
        at_ms,
        (ClaimKind::Fact, ClaimPolarity::Affirmative),
    );
    prior.source_span_ids = vec![prior_evidence.spans[0].id.clone()];
    prior.source_episode_ids = vec![prior_evidence.episode.id.clone()];
    store.append_claim(&prior, None).unwrap();

    let mut rule = make_derived_rule_inputs();
    rule.id = Some("rule_responsable_revisora".to_string());
    rule.trigger_subject_key = "proyecto".to_string();
    rule.trigger_predicate_key = "responsable".to_string();
    rule.target_subject_key = "proyecto".to_string();
    rule.target_predicate_key = "revisora".to_string();
    rule.trigger_subject = Some("proyecto".to_string());
    rule.trigger_predicate = Some("responsable".to_string());
    rule.target_subject = Some("proyecto".to_string());
    rule.target_predicate = Some("revisora".to_string());
    rule.activation = RuleActivation::OnChange;
    rule.valid_from_ms = Some(at_ms);
    rule.source_span_ids = vec![rule_evidence.spans[0].id.clone()];
    rule.source_episode_ids = vec![rule_evidence.episode.id.clone()];
    let stored_rule = store.add_rule(rule).unwrap();
    assert_eq!(stored_rule.source_sequence_no, Some(1));

    let mut changed = make_claim(
        &scope(),
        "claim_changed_owner",
        "proyecto",
        "responsable",
        Some("Bea"),
        at_ms,
        (ClaimKind::Fact, ClaimPolarity::Affirmative),
    );
    changed.source_span_ids = vec![changed_evidence.spans[0].id.clone()];
    changed.source_episode_ids = vec![changed_evidence.episode.id.clone()];
    store.append_claim(&changed, None).unwrap();

    let current = store
        .scan_current_claims(&scope(), usize::MAX, Some(at_ms))
        .unwrap();
    let reviewer = current
        .iter()
        .find(|claim| claim.predicate.as_deref() == Some("revisora"))
        .unwrap();
    assert_eq!(reviewer.object_value.as_deref(), Some("Bea"));
    assert_eq!(reviewer.source_sequence_no, Some(2));
    let owner = current
        .iter()
        .find(|claim| claim.predicate.as_deref() == Some("responsable"))
        .unwrap();
    assert_eq!(owner.object_value.as_deref(), Some("Bea"));
}

#[test]
fn unsupported_rule_uses_episode_sequence_when_timestamps_are_equal() {
    let _guard = crate::TEST_STORE_MUTEX.lock().unwrap();
    let dir = temp_dir("unsupported_equal_timestamp_sequence");
    let store = crate::test_store(&dir, 3).unwrap();
    let at_ms = 200;
    let prior_evidence = ingest_sequenced_rule_evidence(
        &store,
        "episode_initial",
        "担当者は葵で、連絡先は凛です。",
        0,
        at_ms,
    );
    let rule_evidence = ingest_sequenced_rule_evidence(
        &store,
        "episode_dependency",
        "担当者が変わった場合、連絡先は再確認が必要です。",
        1,
        at_ms,
    );
    let changed_evidence = ingest_sequenced_rule_evidence(
        &store,
        "episode_update",
        "担当者は海になりました。",
        2,
        at_ms,
    );

    let mut owner = make_claim(
        &scope(),
        "claim_initial_owner",
        "案件",
        "担当者",
        Some("葵"),
        at_ms,
        (ClaimKind::Fact, ClaimPolarity::Affirmative),
    );
    owner.source_span_ids = vec![prior_evidence.spans[0].id.clone()];
    owner.source_episode_ids = vec![prior_evidence.episode.id.clone()];
    let mut contact = make_claim(
        &scope(),
        "claim_initial_contact",
        "案件",
        "連絡先",
        Some("凛"),
        at_ms,
        (ClaimKind::Fact, ClaimPolarity::Affirmative),
    );
    contact.source_span_ids = vec![prior_evidence.spans[0].id.clone()];
    contact.source_episode_ids = vec![prior_evidence.episode.id.clone()];
    store.append_claim(&owner, None).unwrap();
    store.append_claim(&contact, None).unwrap();

    let mut rule = make_derived_rule_inputs();
    rule.id = Some("rule_owner_contact".to_string());
    rule.trigger_subject_key = "案件".to_string();
    rule.trigger_predicate_key = "担当者".to_string();
    rule.target_subject_key = "案件".to_string();
    rule.target_predicate_key = "連絡先".to_string();
    rule.trigger_subject = Some("案件".to_string());
    rule.trigger_predicate = Some("担当者".to_string());
    rule.target_subject = Some("案件".to_string());
    rule.target_predicate = Some("連絡先".to_string());
    rule.activation = RuleActivation::OnChange;
    rule.action = RuleAction::MarkUnsupported;
    rule.value_template = None;
    rule.valid_from_ms = Some(at_ms);
    rule.source_span_ids = vec![rule_evidence.spans[0].id.clone()];
    rule.source_episode_ids = vec![rule_evidence.episode.id.clone()];
    store.add_rule(rule).unwrap();

    let mut changed = make_claim(
        &scope(),
        "claim_changed_owner",
        "案件",
        "担当者",
        Some("海"),
        at_ms,
        (ClaimKind::Fact, ClaimPolarity::Affirmative),
    );
    changed.source_span_ids = vec![changed_evidence.spans[0].id.clone()];
    changed.source_episode_ids = vec![changed_evidence.episode.id.clone()];
    store.append_claim(&changed, None).unwrap();

    let current = store
        .scan_current_claims(&scope(), usize::MAX, Some(at_ms))
        .unwrap();
    let contact = current
        .iter()
        .find(|claim| claim.predicate.as_deref() == Some("連絡先"))
        .unwrap();
    assert_eq!(contact.polarity, ClaimPolarity::Uncertain);
    assert_eq!(contact.object_value, None);
    assert_eq!(contact.source_sequence_no, Some(2));
}

#[test]
fn on_change_rule_requires_a_proven_value_transition() {
    let _guard = crate::TEST_STORE_MUTEX.lock().unwrap();
    let dir = temp_dir("rule_requires_transition");
    let store = EvidencedStore::create(&dir, 3).unwrap();
    let scope = scope();
    let prior = make_claim(
        &scope,
        "claim_owner_prior",
        "proyecto",
        "responsable",
        Some("Ana"),
        5,
        (ClaimKind::Fact, ClaimPolarity::Affirmative),
    );
    store.append_claim(&prior, None).unwrap();

    let mut input = make_derived_rule_inputs();
    input.id = Some("rule_transition_only".to_string());
    input.trigger_subject_key = "proyecto".to_string();
    input.trigger_predicate_key = "responsable".to_string();
    input.target_subject_key = "proyecto".to_string();
    input.target_predicate_key = "revisor".to_string();
    input.trigger_subject = Some("proyecto".to_string());
    input.trigger_predicate = Some("responsable".to_string());
    input.target_subject = Some("proyecto".to_string());
    input.target_predicate = Some("revisor".to_string());
    input.activation = RuleActivation::OnChange;
    store.add_rule(input).unwrap();

    let unchanged = make_claim(
        &scope,
        "claim_owner_unchanged",
        "proyecto",
        "responsable",
        Some("Ana"),
        10,
        (ClaimKind::Fact, ClaimPolarity::Affirmative),
    );
    assert!(store
        .resolve_rules_for_changed_claims(
            std::slice::from_ref(&unchanged),
            &BTreeSet::from([unchanged.id.clone()]),
            3,
        )
        .unwrap()
        .is_empty());
    store.append_claim(&unchanged, None).unwrap();

    let changed = make_claim(
        &scope,
        "claim_owner_changed",
        "proyecto",
        "responsable",
        Some("Béa"),
        20,
        (ClaimKind::Fact, ClaimPolarity::Affirmative),
    );
    let applications = store
        .resolve_rules_for_changed_claims(
            std::slice::from_ref(&changed),
            &BTreeSet::from([changed.id.clone()]),
            3,
        )
        .unwrap();
    assert_eq!(applications.len(), 1);
    assert_eq!(
        applications[0].prior_trigger_claim_id.as_deref(),
        Some("claim_owner_unchanged")
    );
    assert_eq!(applications[0].claim.object_value.as_deref(), Some("Béa"));
    for proof in [
        "span_claim_owner_unchanged",
        "span_claim_owner_changed",
        "rule_span_owner",
    ] {
        assert!(applications[0]
            .claim
            .source_span_ids
            .iter()
            .any(|id| id == proof));
    }
}

#[test]
fn standing_derive_rule_applies_to_current_trigger_from_the_rule_boundary() {
    let _guard = crate::TEST_STORE_MUTEX.lock().unwrap();
    let dir = temp_dir("standing_derive_current_trigger");
    let store = EvidencedStore::create(&dir, 3).unwrap();
    let scope = scope();
    store
        .append_claim(
            &make_claim(
                &scope,
                "claim_responsable_actual",
                "proyecto",
                "responsable",
                Some("Ana"),
                10,
                (ClaimKind::Fact, ClaimPolarity::Affirmative),
            ),
            None,
        )
        .unwrap();

    let mut standing = make_derived_rule_inputs();
    standing.id = Some("rule_revisor_sigue_responsable".to_string());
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

    let before_rule = store
        .scan_current_claims(&scope, usize::MAX, Some(15))
        .unwrap();
    assert!(!before_rule
        .iter()
        .any(|claim| claim.predicate.as_deref() == Some("revisor")));

    let after_rule = store
        .scan_current_claims(&scope, usize::MAX, Some(20))
        .unwrap();
    let reviewer = after_rule
        .iter()
        .find(|claim| claim.predicate.as_deref() == Some("revisor"))
        .expect("standing derive should copy the current trigger from the rule start");
    assert_eq!(reviewer.object_value.as_deref(), Some("Ana"));
    assert_eq!(reviewer.valid_from_ms, Some(20));
}

#[test]
fn standing_derive_rule_in_a_later_batch_applies_to_existing_trigger() {
    let _guard = crate::TEST_STORE_MUTEX.lock().unwrap();
    let dir = temp_dir("standing_derive_later_batch");
    let store = EvidencedStore::create(&dir, 3).unwrap();
    let scope = scope();
    store
        .apply_state_mutation_batch(StateMutationBatch {
            extraction_job: None,
            scope: scope.clone(),
            transaction_time_ms: 10,
            propagation_seed: "trigger-first".to_string(),
            max_rule_hops: 8,
            claims: vec![make_claim(
                &scope,
                "claim_owner_before_rule",
                "proyecto",
                "responsable",
                Some("Ana"),
                10,
                (ClaimKind::Fact, ClaimPolarity::Affirmative),
            )],
            entities: Vec::new(),
            rules: Vec::new(),
            slot_aliases: Vec::new(),
            corrections: Vec::new(),
        })
        .unwrap();

    let mut standing = make_derived_rule_inputs();
    standing.id = Some("rule_revisor_desde_ahora".to_string());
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
    store
        .apply_state_mutation_batch(StateMutationBatch {
            extraction_job: None,
            scope: scope.clone(),
            transaction_time_ms: 20,
            propagation_seed: "rule-later".to_string(),
            max_rule_hops: 8,
            claims: Vec::new(),
            entities: Vec::new(),
            rules: vec![standing],
            slot_aliases: Vec::new(),
            corrections: Vec::new(),
        })
        .unwrap();

    let current = store
        .scan_current_claims(&scope, usize::MAX, Some(20))
        .unwrap();
    let reviewer = current
        .iter()
        .find(|claim| claim.predicate.as_deref() == Some("revisor"))
        .expect("later standing rule should derive from the already-current trigger");
    assert_eq!(reviewer.object_value.as_deref(), Some("Ana"));
    assert_eq!(reviewer.valid_from_ms, Some(20));
}

#[test]
fn add_rule_that_starts_before_its_trigger_derives_like_the_batch_write() {
    let _guard = crate::TEST_STORE_MUTEX.lock().unwrap();
    let scope = scope();
    let owner = make_claim(
        &scope,
        "claim_owner",
        "project",
        "owner",
        Some("dana"),
        10,
        (ClaimKind::Fact, ClaimPolarity::Affirmative),
    );
    let mut rule = make_derived_rule_inputs();
    rule.activation = RuleActivation::ContinuousProjection;
    rule.valid_from_ms = Some(0);
    let current_reviewers = |store: &MemoryStore| {
        store
            .scan_current_claims(&scope, usize::MAX, Some(30))
            .unwrap()
            .into_iter()
            .filter(|claim| claim.predicate.as_deref() == Some("reviewer"))
            .map(|claim| (claim.id, claim.object_value))
            .collect::<Vec<_>>()
    };

    let dir = temp_dir("rule_before_trigger_batch");
    let batch_store = EvidencedStore::create(&dir, 3).unwrap();
    batch_store.append_claim(&owner, None).unwrap();
    batch_store
        .apply_state_mutation_batch(StateMutationBatch {
            extraction_job: None,
            scope: scope.clone(),
            transaction_time_ms: 20,
            propagation_seed: "rule-later".to_string(),
            max_rule_hops: 8,
            claims: Vec::new(),
            entities: Vec::new(),
            rules: vec![rule.clone()],
            slot_aliases: Vec::new(),
            corrections: Vec::new(),
        })
        .unwrap();
    let dir = temp_dir("rule_before_trigger_single");
    let single_store = EvidencedStore::create(&dir, 3).unwrap();
    single_store.append_claim(&owner, None).unwrap();
    single_store.add_rule(rule).unwrap();

    let via_batch = current_reviewers(&batch_store);
    assert!(
        via_batch
            .iter()
            .any(|(_, value)| value.as_deref() == Some("dana")),
        "{via_batch:?}"
    );
    assert_eq!(current_reviewers(&single_store), via_batch);
}

#[test]
fn a_second_rule_on_a_trigger_that_already_fired_a_rule_is_written() {
    let _guard = crate::TEST_STORE_MUTEX.lock().unwrap();
    let dir = temp_dir("second_rule_on_fired_trigger");
    let store = EvidencedStore::create(&dir, 3).unwrap();
    let scope = scope();
    store
        .append_claim(
            &make_claim(
                &scope,
                "claim_owner",
                "project",
                "owner",
                Some("dana"),
                10,
                (ClaimKind::Fact, ClaimPolarity::Affirmative),
            ),
            None,
        )
        .unwrap();
    let mut reviewer_rule = make_derived_rule_inputs();
    reviewer_rule.valid_from_ms = Some(20);
    store.add_rule(reviewer_rule).unwrap();
    let mut approver_rule = make_derived_rule_inputs();
    approver_rule.id = Some("rule_owner_approver".to_string());
    approver_rule.target_predicate_key = "approver".to_string();
    approver_rule.target_predicate = Some("approver".to_string());
    approver_rule.valid_from_ms = Some(20);
    // Both rules fire on the same trigger, so the first rule's derivation is written again.
    store.add_rule(approver_rule).unwrap();

    let mut derived = store
        .scan_current_claims(&scope, usize::MAX, Some(30))
        .unwrap()
        .into_iter()
        .filter(|claim| !crate::state::is_direct_state_claim(claim))
        .map(|claim| (claim.predicate, claim.object_value))
        .collect::<Vec<_>>();
    derived.sort();
    let dana = Some("dana".to_string());
    assert_eq!(
        derived,
        vec![
            (Some("approver".to_string()), dana.clone()),
            (Some("reviewer".to_string()), dana),
        ]
    );
}

#[test]
fn on_change_derive_does_not_copy_a_pre_rule_trigger_without_a_later_change() {
    let _guard = crate::TEST_STORE_MUTEX.lock().unwrap();
    let dir = temp_dir("on_change_no_pre_rule_copy");
    let store = EvidencedStore::create(&dir, 3).unwrap();
    let scope = scope();
    store
        .append_claim(
            &make_claim(
                &scope,
                "claim_responsable_antes",
                "proyecto",
                "responsable",
                Some("Ana"),
                10,
                (ClaimKind::Fact, ClaimPolarity::Affirmative),
            ),
            None,
        )
        .unwrap();

    let mut on_change = make_derived_rule_inputs();
    on_change.id = Some("rule_revisor_cuando_cambie".to_string());
    on_change.trigger_subject_key = "proyecto".to_string();
    on_change.trigger_predicate_key = "responsable".to_string();
    on_change.target_subject_key = "proyecto".to_string();
    on_change.target_predicate_key = "revisor".to_string();
    on_change.trigger_subject = Some("proyecto".to_string());
    on_change.trigger_predicate = Some("responsable".to_string());
    on_change.target_subject = Some("proyecto".to_string());
    on_change.target_predicate = Some("revisor".to_string());
    on_change.activation = RuleActivation::OnChange;
    on_change.valid_from_ms = Some(20);
    store.add_rule(on_change).unwrap();

    let after_rule = store
        .scan_current_claims(&scope, usize::MAX, Some(20))
        .unwrap();
    assert!(!after_rule
        .iter()
        .any(|claim| claim.predicate.as_deref() == Some("revisor")));

    store
        .append_claim(
            &make_claim(
                &scope,
                "claim_responsable_despues",
                "proyecto",
                "responsable",
                Some("Bea"),
                30,
                (ClaimKind::Fact, ClaimPolarity::Affirmative),
            ),
            None,
        )
        .unwrap();
    let after_change = store
        .scan_current_claims(&scope, usize::MAX, Some(30))
        .unwrap();
    let reviewer = after_change
        .iter()
        .find(|claim| claim.predicate.as_deref() == Some("revisor"))
        .expect("on_change derive should fire on a later trigger change");
    assert_eq!(reviewer.object_value.as_deref(), Some("Bea"));
}

#[test]
fn derive_rule_with_an_unevidenced_trigger_fires_on_its_sibling_rules_trigger() {
    let _guard = crate::TEST_STORE_MUTEX.lock().unwrap();
    let dir = temp_dir("derive_adopts_sibling_trigger");
    let store = EvidencedStore::create(&dir, 3).unwrap();
    let scope = scope();
    let claim = |id: &str, predicate: &str, value: &str, at_ms: i64| {
        make_claim(
            &scope,
            id,
            "project",
            predicate,
            Some(value),
            at_ms,
            (ClaimKind::Fact, ClaimPolarity::Affirmative),
        )
    };
    let rule = |id: &str, trigger_predicate: &str| {
        let mut input = make_derived_rule_inputs();
        input.id = Some(id.to_string());
        input.trigger_predicate_key = trigger_predicate.to_string();
        input.trigger_predicate = Some(trigger_predicate.to_string());
        input.target_predicate_key = "ci_config".to_string();
        input.target_predicate = Some("ci_config".to_string());
        input.activation = RuleActivation::OnChange;
        input.value_template = None;
        input.valid_from_ms = Some(20);
        input
    };
    for before in [
        claim("claim_platform_before", "deployment_platform", "Narvex", 10),
        claim("claim_ci_before", "ci_config", "narvex.yml", 10),
    ] {
        store.append_claim(&before, None).unwrap();
    }
    let mut depends_on_platform = rule("rule_ci_depends_on_platform", "deployment_platform");
    depends_on_platform.action = RuleAction::MarkUnsupported;
    store.add_rule(depends_on_platform).unwrap();
    // No claim carries the predicate this derivation names as its trigger.
    let mut after_a_move = rule("rule_ci_after_a_move", "deploy_target");
    after_a_move.value = Some("thandrel.yml".to_string());
    store.add_rule(after_a_move).unwrap();

    let moved = claim(
        "claim_platform_after",
        "deployment_platform",
        "Thandrel",
        30,
    );
    store.append_claim(&moved, None).unwrap();

    let current = store
        .scan_current_claims(&scope, usize::MAX, Some(30))
        .unwrap();
    assert!(current.iter().any(|claim| {
        claim.predicate.as_deref() == Some("ci_config")
            && claim.object_value.as_deref() == Some("thandrel.yml")
    }));
}

#[test]
fn on_change_rule_finds_prior_value_after_slot_id_rebinding() {
    let _guard = crate::TEST_STORE_MUTEX.lock().unwrap();
    let dir = temp_dir("rule_transition_rebound_slot");
    let store = EvidencedStore::create(&dir, 3).unwrap();
    let scope = scope();
    let prior = make_claim(
        &scope,
        "claim_owner_before_rebinding",
        "proyecto",
        "responsable",
        Some("Ana"),
        5,
        (ClaimKind::Fact, ClaimPolarity::Affirmative),
    );
    let target = make_claim(
        &scope,
        "claim_reviewer_before_rebinding",
        "proyecto",
        "revisor",
        Some("Ivo"),
        5,
        (ClaimKind::Fact, ClaimPolarity::Affirmative),
    );
    store.append_claim(&prior, None).unwrap();
    store.append_claim(&target, None).unwrap();

    let mut input = make_derived_rule_inputs();
    input.id = Some("rule_rebound_trigger_slot".to_string());
    input.trigger_subject_key = "proyecto".to_string();
    input.trigger_predicate_key = "responsable".to_string();
    input.target_subject_key = "proyecto".to_string();
    input.target_predicate_key = "revisor".to_string();
    input.trigger_subject = Some("proyecto".to_string());
    input.trigger_predicate = Some("responsable".to_string());
    input.target_subject = Some("proyecto".to_string());
    input.target_predicate = Some("revisor".to_string());
    input.activation = RuleActivation::OnChange;
    let mut rule = store.build_rule_record(input).unwrap();
    rule.trigger_slot_id = Some("slot_after_registry_rebinding".to_string());
    rule.trigger_binding_status = RuleBindingStatus::Bound;
    // The row keeps the trigger slot that differs from the prior claim's slot; a write binds again.
    insert_many(&store.rules, vec![rule_doc(&rule).unwrap()]).unwrap();

    let mut changed = make_claim(
        &scope,
        "claim_owner_after_rebinding",
        "proyecto",
        "responsable",
        Some("Béa"),
        20,
        (ClaimKind::Fact, ClaimPolarity::Affirmative),
    );
    changed.slot_id = Some("slot_after_registry_rebinding".to_string());
    let applications = store
        .resolve_rules_for_changed_claims(
            std::slice::from_ref(&changed),
            &BTreeSet::from([changed.id.clone()]),
            3,
        )
        .unwrap();

    assert_eq!(applications.len(), 1);
    assert_eq!(
        applications[0].prior_trigger_claim_id.as_deref(),
        Some("claim_owner_before_rebinding")
    );
    assert_eq!(applications[0].claim.object_value.as_deref(), Some("Béa"));
}

#[test]
fn on_change_unsupported_rule_finds_prior_value_through_later_entity_alias() {
    let _guard = crate::TEST_STORE_MUTEX.lock().unwrap();
    let dir = temp_dir("rule_transition_entity_alias");
    let store = EvidencedStore::create(&dir, 3).unwrap();
    let scope = scope();
    let prior = make_claim(
        &scope,
        "claim_owner_before_entity_alias",
        "equipo anterior",
        "responsable",
        Some("Ana"),
        5,
        (ClaimKind::Fact, ClaimPolarity::Affirmative),
    );
    store.append_claim(&prior, None).unwrap();
    store
        .append_entity(
            &EntityRecord {
                id: "entity_equipo".to_string(),
                scope: scope.clone(),
                status: MemoryStatus::Active,
                visibility: Visibility::Private,
                policy_tags: Vec::new(),
                entity_type: "team".to_string(),
                canonical_name: "equipo".to_string(),
                aliases: vec!["equipo anterior".to_string()],
                source_claim_ids: vec![prior.id.clone()],
                merge_parent_ids: Vec::new(),
                split_from_id: None,
                confidence: Some(1.0),
            },
            None,
        )
        .unwrap();
    let target = make_claim(
        &scope,
        "claim_contact_before_entity_change",
        "equipo",
        "contacto",
        Some("Ivo"),
        7,
        (ClaimKind::Fact, ClaimPolarity::Affirmative),
    );
    store.append_claim(&target, None).unwrap();

    let mut input = make_derived_rule_inputs();
    input.id = Some("rule_entity_alias_transition".to_string());
    input.trigger_subject_key = "equipo".to_string();
    input.trigger_predicate_key = "responsable".to_string();
    input.target_subject_key = "equipo".to_string();
    input.target_predicate_key = "contacto".to_string();
    input.trigger_subject = Some("equipo".to_string());
    input.trigger_predicate = Some("responsable".to_string());
    input.target_subject = Some("equipo".to_string());
    input.target_predicate = Some("contacto".to_string());
    input.activation = RuleActivation::OnChange;
    input.action = RuleAction::MarkUnsupported;
    input.value_template = None;
    input.value = None;
    store.add_rule(input).unwrap();

    let changed = make_claim(
        &scope,
        "claim_owner_after_entity_alias",
        "equipo",
        "responsable",
        Some("Béa"),
        20,
        (ClaimKind::Fact, ClaimPolarity::Affirmative),
    );
    let registry = store
        .canonical_registry_for_names(&scope, changed.subject.iter())
        .unwrap();
    let changed = canonicalize_claim(changed, &registry);
    let applications = store
        .resolve_rules_for_changed_claims(
            std::slice::from_ref(&changed),
            &BTreeSet::from([changed.id.clone()]),
            3,
        )
        .unwrap();

    assert_eq!(applications.len(), 1);
    assert_eq!(
        applications[0].prior_trigger_claim_id.as_deref(),
        Some("claim_owner_before_entity_alias")
    );
    assert_eq!(applications[0].claim.subject.as_deref(), Some("equipo"));
    assert_eq!(applications[0].claim.predicate.as_deref(), Some("contacto"));
    assert_eq!(applications[0].claim.object_value, None);
    assert_eq!(applications[0].claim.polarity, ClaimPolarity::Uncertain);
}

#[test]
fn memory_store_resolver_marks_dependent_target_unsupported() {
    let _guard = crate::TEST_STORE_MUTEX.lock().unwrap();
    let dir = temp_dir("rule_unsupported");
    let store = EvidencedStore::create(&dir, 3).unwrap();

    let mut unsupported_rule = make_derived_rule_inputs();
    let scope = scope();
    unsupported_rule.id = Some("rule_unsupported".to_string());
    unsupported_rule.trigger_subject_key = "account".to_string();
    unsupported_rule.trigger_predicate_key = "payment_vendor".to_string();
    unsupported_rule.target_subject_key = "account".to_string();
    unsupported_rule.target_predicate_key = "billing_contact".to_string();
    unsupported_rule.target_subject = Some("account".to_string());
    unsupported_rule.target_predicate = Some("billing_contact".to_string());
    unsupported_rule.activation = RuleActivation::OnChange;
    unsupported_rule.action = RuleAction::MarkUnsupported;
    unsupported_rule.value_template = None;
    unsupported_rule.value = None;
    store
        .append_claim(
            &make_claim(
                &scope,
                "claim_vendor_prior",
                "account",
                "payment_vendor",
                Some("legacy"),
                1,
                (ClaimKind::Fact, ClaimPolarity::Affirmative),
            ),
            None,
        )
        .unwrap();
    store.add_rule(unsupported_rule).unwrap();

    let target = make_claim(
        &scope,
        "claim_billing",
        "account",
        "billing_contact",
        Some("morgan"),
        5,
        (ClaimKind::Fact, ClaimPolarity::Affirmative),
    );
    let trigger = make_claim(
        &scope,
        "claim_vendor",
        "account",
        "payment_vendor",
        Some("northstar"),
        10,
        (ClaimKind::Fact, ClaimPolarity::Affirmative),
    );
    let applications = store
        .resolve_rules_for_changed_claims(
            &[target, trigger],
            &BTreeSet::from(["claim_billing".to_string(), "claim_vendor".to_string()]),
            3,
        )
        .unwrap();

    assert_eq!(applications.len(), 1);
    assert_eq!(
        applications[0].prior_trigger_claim_id.as_deref(),
        Some("claim_vendor_prior")
    );
    let unsupported = &applications[0].claim;
    assert_eq!(unsupported.subject.as_deref(), Some("account"));
    assert_eq!(unsupported.predicate.as_deref(), Some("billing_contact"));
    assert_eq!(unsupported.object_value, None);
    assert!(unsupported
        .claim_text
        .contains(r#""support_state":"unsupported""#));
    for proof in [
        "span_claim_vendor_prior",
        "span_claim_vendor",
        "rule_span_owner",
    ] {
        assert!(unsupported.source_span_ids.iter().any(|id| id == proof));
    }
}

#[test]
fn memory_store_resolver_marks_persisted_current_target_unsupported() {
    let _guard = crate::TEST_STORE_MUTEX.lock().unwrap();
    let dir = temp_dir("rule_unsupported_persisted_target");
    let store = EvidencedStore::create(&dir, 3).unwrap();

    let mut unsupported_rule = make_derived_rule_inputs();
    let scope = scope();
    unsupported_rule.id = Some("rule_unsupported_persisted".to_string());
    unsupported_rule.trigger_subject_key = "account".to_string();
    unsupported_rule.trigger_predicate_key = "payment_vendor".to_string();
    unsupported_rule.target_subject_key = "account".to_string();
    unsupported_rule.target_predicate_key = "billing_contact".to_string();
    unsupported_rule.target_subject = Some("account".to_string());
    unsupported_rule.target_predicate = Some("billing_contact".to_string());
    unsupported_rule.activation = RuleActivation::OnChange;
    unsupported_rule.action = RuleAction::MarkUnsupported;
    unsupported_rule.value_template = None;
    unsupported_rule.value = None;
    store
        .append_claim(
            &make_claim(
                &scope,
                "claim_vendor_prior_persisted",
                "account",
                "payment_vendor",
                Some("legacy"),
                1,
                (ClaimKind::Fact, ClaimPolarity::Affirmative),
            ),
            None,
        )
        .unwrap();
    store.add_rule(unsupported_rule).unwrap();

    let target = make_claim(
        &scope,
        "claim_billing_persisted",
        "account",
        "billing_contact",
        Some("morgan"),
        5,
        (ClaimKind::Fact, ClaimPolarity::Affirmative),
    );
    store.append_claim(&target, None).unwrap();

    let trigger = make_claim(
        &scope,
        "claim_vendor_changed",
        "account",
        "payment_vendor",
        Some("northstar"),
        10,
        (ClaimKind::Fact, ClaimPolarity::Affirmative),
    );
    store.append_claim(&trigger, None).unwrap();

    let current = store.scan_current_claims(&scope, 20, Some(10)).unwrap();
    let unsupported = current
        .iter()
        .find(|claim| {
            claim.predicate.as_deref() == Some("billing_contact")
                && matches!(claim.polarity, ClaimPolarity::Uncertain)
        })
        .expect("unsupported billing contact");
    assert_eq!(unsupported.subject.as_deref(), Some("account"));
    assert_eq!(unsupported.predicate.as_deref(), Some("billing_contact"));
    assert_eq!(unsupported.object_value, None);
    assert!(unsupported
        .claim_text
        .contains(r#""support_state":"unsupported""#));
}

#[test]
fn memory_store_resolver_matches_structured_generic_target_for_mark_unsupported() {
    let _guard = crate::TEST_STORE_MUTEX.lock().unwrap();
    let dir = temp_dir("rule_structured_generic_target");
    let store = EvidencedStore::create(&dir, 3).unwrap();

    let mut unsupported_rule = make_derived_rule_inputs();
    let scope = scope();
    unsupported_rule.id = Some("rule_vendor_billing_generic".to_string());
    unsupported_rule.trigger_subject_key = "account".to_string();
    unsupported_rule.trigger_predicate_key = "payment_vendor".to_string();
    unsupported_rule.target_subject_key = "billing contact".to_string();
    unsupported_rule.target_predicate_key = "vendor_dependent_slot".to_string();
    unsupported_rule.target_subject = Some("billing contact".to_string());
    unsupported_rule.target_predicate = Some("vendor_dependent_slot".to_string());
    unsupported_rule.target_match = RuleTargetMatch::AnyActiveSlotForSubject;
    unsupported_rule.activation = RuleActivation::OnChange;
    unsupported_rule.action = RuleAction::MarkUnsupported;
    unsupported_rule.value_template = None;
    unsupported_rule.value = None;
    store
        .append_claim(
            &make_claim(
                &scope,
                "claim_payment_vendor_prior",
                "account",
                "payment_vendor",
                Some("legacy"),
                1,
                (ClaimKind::Fact, ClaimPolarity::Affirmative),
            ),
            None,
        )
        .unwrap();
    store.add_rule(unsupported_rule).unwrap();

    let target = make_claim(
        &scope,
        "claim_billing_contact_old",
        "billing_contact",
        "current_vendor_handler",
        Some("Morgan"),
        5,
        (ClaimKind::Fact, ClaimPolarity::Affirmative),
    );
    let trigger = make_claim(
        &scope,
        "claim_payment_vendor_new",
        "account",
        "payment_vendor",
        Some("Northstar Pay"),
        10,
        (ClaimKind::Fact, ClaimPolarity::Affirmative),
    );
    let applications = store
        .resolve_rules_for_changed_claims(
            &[target, trigger],
            &BTreeSet::from([
                "claim_billing_contact_old".to_string(),
                "claim_payment_vendor_new".to_string(),
            ]),
            3,
        )
        .unwrap();

    assert_eq!(applications.len(), 1);
    let unsupported = &applications[0].claim;
    assert_eq!(unsupported.subject.as_deref(), Some("billing_contact"));
    assert_eq!(
        unsupported.predicate.as_deref(),
        Some("current_vendor_handler")
    );
    assert_eq!(unsupported.object_value, None);
    assert!(unsupported
        .claim_text
        .contains(r#""support_state":"unsupported""#));
}

#[test]
fn memory_store_resolver_generic_fallback_does_not_invalidate_exact_signal_target() {
    let _guard = crate::TEST_STORE_MUTEX.lock().unwrap();
    let dir = temp_dir("rule_generic_target_with_specific_signal");
    let store = EvidencedStore::create(&dir, 3).unwrap();
    let scope = scope();

    let mut generic_rule = make_derived_rule_inputs();
    generic_rule.id = Some("rule_vendor_generic_unsupported".to_string());
    generic_rule.trigger_subject_key = "account".to_string();
    generic_rule.trigger_predicate_key = "payment_vendor".to_string();
    generic_rule.target_subject_key = "account".to_string();
    generic_rule.target_predicate_key = "vendor_dependent_slot".to_string();
    generic_rule.target_subject = Some("account".to_string());
    generic_rule.target_predicate = Some("vendor_dependent_slot".to_string());
    generic_rule.target_match = RuleTargetMatch::AnyActiveSlotForSubject;
    generic_rule.activation = RuleActivation::OnChange;
    generic_rule.action = RuleAction::MarkUnsupported;
    generic_rule.value_template = None;
    generic_rule.value = None;

    let mut specific_rule = make_derived_rule_inputs();
    specific_rule.id = Some("rule_owner_is_vendor".to_string());
    specific_rule.trigger_subject_key = "account".to_string();
    specific_rule.trigger_predicate_key = "payment_vendor".to_string();
    specific_rule.target_subject_key = "account".to_string();
    specific_rule.target_predicate_key = "owner".to_string();
    specific_rule.target_subject = Some("account".to_string());
    specific_rule.target_predicate = Some("owner".to_string());
    specific_rule.action = RuleAction::DeriveValue;
    specific_rule.value_template = Some("owner-from-{value}".to_string());
    specific_rule.value = None;

    store
        .append_claim(
            &make_claim(
                &scope,
                "claim_vendor_prior_specific",
                "account",
                "payment_vendor",
                Some("legacy"),
                1,
                (ClaimKind::Fact, ClaimPolarity::Affirmative),
            ),
            None,
        )
        .unwrap();
    store.add_rule(generic_rule).unwrap();
    store.add_rule(specific_rule).unwrap();

    let billing_contact = make_claim(
        &scope,
        "claim_billing_contact_old",
        "account",
        "billing_contact",
        Some("Morgan"),
        5,
        (ClaimKind::Fact, ClaimPolarity::Affirmative),
    );
    let owner = make_claim(
        &scope,
        "claim_owner",
        "account",
        "owner",
        Some("Eli"),
        8,
        (ClaimKind::Fact, ClaimPolarity::Affirmative),
    );
    let trigger = make_claim(
        &scope,
        "claim_vendor_new",
        "account",
        "payment_vendor",
        Some("Northstar Pay"),
        10,
        (ClaimKind::Fact, ClaimPolarity::Affirmative),
    );
    let applications = store
        .resolve_rules_for_changed_claims(
            &[billing_contact, owner, trigger],
            &BTreeSet::from([
                "claim_billing_contact_old".to_string(),
                "claim_owner".to_string(),
                "claim_vendor_new".to_string(),
            ]),
            3,
        )
        .unwrap();

    assert_eq!(applications.len(), 2);
    let unsupported_billing = applications
        .iter()
        .find(|application| {
            application.claim.subject.as_deref() == Some("account")
                && application.claim.predicate.as_deref() == Some("billing_contact")
                && application.claim.object_value.is_none()
        })
        .expect("billing contact should be unsupported");
    assert!(unsupported_billing
        .claim
        .claim_text
        .contains(r#""support_state":"unsupported""#));
    assert!(!applications.iter().any(|application| {
        application.claim.predicate.as_deref() == Some("owner")
            && application.claim.object_value.is_none()
    }));
    assert!(applications
        .iter()
        .any(
            |application| application.claim.subject.as_deref() == Some("account")
                && application.claim.predicate.as_deref() == Some("owner")
                && application.claim.object_value.as_deref() == Some("owner-from-Northstar Pay")
        ));
}

#[test]
fn memory_store_resolver_derive_value_uses_exact_target_slot() {
    let _guard = crate::TEST_STORE_MUTEX.lock().unwrap();
    let dir = temp_dir("rule_exact_target_derive_value");
    let store = EvidencedStore::create(&dir, 3).unwrap();
    let scope = scope();

    let mut derive_rule = make_derived_rule_inputs();
    derive_rule.id = Some("rule_owner_from_vendor".to_string());
    derive_rule.trigger_subject_key = "account".to_string();
    derive_rule.trigger_predicate_key = "payment_vendor".to_string();
    derive_rule.target_subject_key = "account".to_string();
    derive_rule.target_predicate_key = "owner".to_string();
    derive_rule.target_subject = Some("account".to_string());
    derive_rule.target_predicate = Some("owner".to_string());
    derive_rule.action = RuleAction::DeriveValue;
    derive_rule.value_template = Some("{value}".to_string());
    derive_rule.value = None;

    store.add_rule(derive_rule).unwrap();

    let owner_slot = make_claim(
        &scope,
        "claim_owner_old",
        "account",
        "owner",
        Some("Eli"),
        5,
        (ClaimKind::Fact, ClaimPolarity::Affirmative),
    );
    let trigger = make_claim(
        &scope,
        "claim_vendor_new",
        "account",
        "payment_vendor",
        Some("Northstar Pay"),
        10,
        (ClaimKind::Fact, ClaimPolarity::Affirmative),
    );
    let applications = store
        .resolve_rules_for_changed_claims(
            &[owner_slot, trigger],
            &BTreeSet::from([
                "claim_owner_old".to_string(),
                "claim_vendor_new".to_string(),
            ]),
            3,
        )
        .unwrap();

    assert_eq!(applications.len(), 1);
    assert_eq!(applications[0].claim.predicate.as_deref(), Some("owner"));
    assert_eq!(
        applications[0].claim.object_value.as_deref(),
        Some("Northstar Pay")
    );
}

#[test]
fn memory_store_resolver_supports_two_hop_derivation() {
    let _guard = crate::TEST_STORE_MUTEX.lock().unwrap();
    let dir = temp_dir("rule_two_hop");
    let store = EvidencedStore::create(&dir, 3).unwrap();

    store
        .add_rule(RuleInput {
            id: Some("rule_status_mirror".to_string()),
            scope: scope(),
            status: MemoryStatus::Active,
            visibility: Visibility::Private,
            policy_tags: Vec::new(),
            trigger_subject_key: "source".to_string(),
            trigger_predicate_key: "status".to_string(),
            target_subject_key: "mirror".to_string(),
            target_predicate_key: "status".to_string(),
            trigger_slot_id: None,
            target_slot_id: None,
            trigger_subject: Some("source".to_string()),
            trigger_predicate: Some("status".to_string()),
            target_subject: Some("mirror".to_string()),
            target_predicate: Some("status".to_string()),
            target_match: RuleTargetMatch::ExactSlot,
            activation: RuleActivation::ContinuousProjection,
            action: RuleAction::DeriveValue,
            value_template: Some("{value}".to_string()),
            value: None,
            source_span_ids: vec!["rule_span".to_string()],
            source_episode_ids: vec!["ep_rule".to_string()],
            valid_from_ms: Some(0),
            valid_to_ms: None,
            confidence: Some(1.0),
        })
        .unwrap();

    store
        .add_rule(RuleInput {
            id: Some("rule_mirror_downstream".to_string()),
            scope: scope(),
            status: MemoryStatus::Active,
            visibility: Visibility::Private,
            policy_tags: Vec::new(),
            trigger_subject_key: "mirror".to_string(),
            trigger_predicate_key: "status".to_string(),
            target_predicate_key: "status".to_string(),
            target_subject_key: "downstream".to_string(),
            trigger_slot_id: None,
            target_slot_id: None,
            trigger_subject: Some("mirror".to_string()),
            trigger_predicate: Some("status".to_string()),
            target_subject: Some("downstream".to_string()),
            target_predicate: Some("status".to_string()),
            target_match: RuleTargetMatch::ExactSlot,
            activation: RuleActivation::ContinuousProjection,
            action: RuleAction::DeriveValue,
            value_template: Some("{value}".to_string()),
            value: None,
            source_span_ids: vec!["rule_span".to_string()],
            source_episode_ids: vec!["ep_rule".to_string()],
            valid_from_ms: Some(0),
            valid_to_ms: None,
            confidence: Some(1.0),
        })
        .unwrap();

    let scope = scope();
    let changed = make_claim(
        &scope,
        "claim_source_status",
        "source",
        "status",
        Some("green"),
        10,
        (ClaimKind::Fact, ClaimPolarity::Affirmative),
    );
    let applications = store
        .resolve_rules_for_changed_claims(
            &[changed],
            &BTreeSet::from(["claim_source_status".to_string()]),
            3,
        )
        .unwrap();

    assert_eq!(applications.len(), 2);
    let target_subjects = applications
        .iter()
        .map(|application| {
            application
                .claim
                .subject
                .as_deref()
                .unwrap_or_default()
                .to_string()
        })
        .collect::<Vec<_>>();
    assert!(target_subjects.iter().any(|value| value == "mirror"));
    assert!(target_subjects.iter().any(|value| value == "downstream"));
    let mirror = applications
        .iter()
        .find(|application| application.claim.subject.as_deref() == Some("mirror"))
        .expect("mirror application");
    let downstream = applications
        .iter()
        .find(|application| application.claim.subject.as_deref() == Some("downstream"))
        .expect("downstream application");
    assert_eq!(mirror.hop, 1);
    assert!(mirror.parent_trace_ids.is_empty());
    assert_eq!(downstream.hop, 2);
    assert_eq!(downstream.parent_trace_ids, vec![mirror.trace_id.clone()]);
    assert_eq!(downstream.trigger_claim_id, mirror.claim.id);
}

#[test]
fn memory_store_resolver_orders_branching_dependency_applications() {
    let _guard = crate::TEST_STORE_MUTEX.lock().unwrap();
    let dir = temp_dir("rule_branch_order");
    let store = EvidencedStore::create(&dir, 3).unwrap();

    for (id, trigger_subject, target_subject) in [
        ("rule_source_alpha", "source", "alpha"),
        ("rule_source_beta", "source", "beta"),
        ("rule_alpha_leaf", "alpha", "alpha_leaf"),
        ("rule_beta_leaf", "beta", "beta_leaf"),
    ] {
        store
            .add_rule(RuleInput {
                id: Some(id.to_string()),
                scope: scope(),
                status: MemoryStatus::Active,
                visibility: Visibility::Private,
                policy_tags: Vec::new(),
                trigger_subject_key: trigger_subject.to_string(),
                trigger_predicate_key: "status".to_string(),
                target_subject_key: target_subject.to_string(),
                target_predicate_key: "status".to_string(),
                trigger_slot_id: None,
                target_slot_id: None,
                trigger_subject: Some(trigger_subject.to_string()),
                trigger_predicate: Some("status".to_string()),
                target_subject: Some(target_subject.to_string()),
                target_predicate: Some("status".to_string()),
                target_match: RuleTargetMatch::ExactSlot,
                activation: RuleActivation::ContinuousProjection,
                action: RuleAction::DeriveValue,
                value_template: Some("{value}".to_string()),
                value: None,
                source_span_ids: vec![format!("span_{id}")],
                source_episode_ids: vec![format!("episode_{id}")],
                valid_from_ms: Some(0),
                valid_to_ms: None,
                confidence: Some(1.0),
            })
            .unwrap();
    }

    let changed = make_claim(
        &scope(),
        "claim_source_status",
        "source",
        "status",
        Some("green"),
        10,
        (ClaimKind::Fact, ClaimPolarity::Affirmative),
    );
    let applications = store
        .resolve_rules_for_changed_claims(
            &[changed],
            &BTreeSet::from(["claim_source_status".to_string()]),
            3,
        )
        .unwrap();

    assert_eq!(
        applications
            .iter()
            .map(|application| application.rule_id.as_str())
            .collect::<Vec<_>>(),
        vec![
            "rule_source_alpha",
            "rule_source_beta",
            "rule_alpha_leaf",
            "rule_beta_leaf",
        ]
    );
    assert_eq!(
        applications[2].parent_trace_ids,
        vec![applications[0].trace_id.clone()]
    );
    assert_eq!(
        applications[3].parent_trace_ids,
        vec![applications[1].trace_id.clone()]
    );
}

#[test]
fn memory_store_rules_for_trigger_slot_and_scope_time_filtering() {
    let _guard = crate::TEST_STORE_MUTEX.lock().unwrap();
    let dir = temp_dir("rule_trigger_slot_scope_time");
    let store = EvidencedStore::create(&dir, 3).unwrap();
    let mut base_scope = scope();
    base_scope.tenant_id = Some("tenant-A".to_string());

    let mut by_trigger = make_derived_rule_inputs();
    by_trigger.id = Some("rule_trigger_exact".to_string());
    by_trigger.trigger_subject_key = "Project Alpha".to_string();
    by_trigger.trigger_predicate_key = "owner".to_string();
    by_trigger.valid_from_ms = Some(10);
    by_trigger.valid_to_ms = None;
    by_trigger.scope = base_scope.clone();

    let mut off_scope = scope();
    off_scope.tenant_id = Some("tenant-B".to_string());

    let mut off_scope_rule = make_derived_rule_inputs();
    off_scope_rule.id = Some("rule_off_scope".to_string());
    off_scope_rule.scope = off_scope.clone();
    off_scope_rule.source_span_ids = vec!["rule_span_owner_tenant_b".to_string()];
    off_scope_rule.source_episode_ids = vec!["ep_owner_tenant_b".to_string()];
    off_scope_rule.trigger_subject_key = "project alpha".to_string();
    off_scope_rule.trigger_predicate_key = "owner".to_string();
    off_scope_rule.valid_from_ms = Some(5);

    let mut stale_rule = make_derived_rule_inputs();
    stale_rule.id = Some("rule_inactive_or_expired".to_string());
    stale_rule.trigger_subject_key = "project alpha".to_string();
    stale_rule.trigger_predicate_key = "status".to_string();
    stale_rule.valid_from_ms = Some(1);
    stale_rule.valid_to_ms = Some(5);
    stale_rule.scope = base_scope.clone();

    let mut future_rule = make_derived_rule_inputs();
    future_rule.id = Some("rule_future".to_string());
    future_rule.target_predicate_key = "reviewer".to_string();
    future_rule.trigger_subject_key = "project alpha".to_string();
    future_rule.trigger_predicate_key = "owner".to_string();
    future_rule.valid_from_ms = Some(100);
    future_rule.scope = base_scope.clone();

    store.add_rule(by_trigger).unwrap();
    store.add_rule(off_scope_rule).unwrap();
    store.add_rule(stale_rule).unwrap();
    store.add_rule(future_rule).unwrap();

    let filtered = store
        .rules_for_trigger_slot(&base_scope, " Project Alpha ", "owner", 10, Some(50))
        .unwrap();
    assert_eq!(filtered.len(), 1);
    assert_eq!(filtered[0].id, "rule_trigger_exact".to_string());

    let by_target = store
        .rules_for_target_slot(
            &base_scope,
            &CanonicalSlot::new("project", "reviewer"),
            10,
            Some(50),
        )
        .unwrap();
    assert_eq!(by_target.len(), 1);
    assert_eq!(by_target[0].id, "rule_trigger_exact");

    let scoped_all = store.scan_rules(&base_scope, 10, Some(200)).unwrap();
    assert_eq!(scoped_all.len(), 2);
    assert!(scoped_all
        .iter()
        .any(|rule| rule.id == "rule_trigger_exact"));
    assert!(scoped_all.iter().any(|rule| rule.id == "rule_future"));
    assert!(!scoped_all
        .iter()
        .any(|rule| rule.id == "rule_inactive_or_expired"));

    let full = store.scan_rules(&base_scope, 10, None).unwrap();
    assert_eq!(full.len(), 3);
}

#[test]
fn memory_store_rule_limit_applies_after_filtering() {
    let _guard = crate::TEST_STORE_MUTEX.lock().unwrap();
    let dir = temp_dir("rule_limit_after_filtering");
    let store = EvidencedStore::create(&dir, 3).unwrap();
    let mut base_scope = scope();
    base_scope.tenant_id = Some("tenant-A".to_string());
    let mut other_scope = scope();
    other_scope.tenant_id = Some("tenant-B".to_string());

    for i in 0..MAX_VECTOR_QUERY_TOPK {
        let mut rule = make_derived_rule_inputs();
        rule.id = Some(format!("rule_off_scope_{i}"));
        rule.scope = other_scope.clone();
        rule.source_span_ids = vec!["rule_span_owner_tenant_b".to_string()];
        rule.source_episode_ids = vec!["ep_owner_tenant_b".to_string()];
        store.add_rule(rule).unwrap();
    }

    let mut valid = make_derived_rule_inputs();
    valid.id = Some("rule_valid_owner".to_string());
    valid.scope = base_scope.clone();
    valid.trigger_subject_key = "project alpha".to_string();
    valid.trigger_predicate_key = "owner".to_string();
    store.add_rule(valid).unwrap();

    let rules = store
        .rules_for_trigger_slot(&base_scope, "project alpha", "owner", 1, None)
        .unwrap();
    assert_eq!(rules.len(), 1);
    assert_eq!(rules[0].id, "rule_valid_owner");
}

#[test]
fn memory_store_rule_scan_does_not_truncate_at_vector_query_limit() {
    let _guard = crate::TEST_STORE_MUTEX.lock().unwrap();
    let dir = temp_dir("rule_scan_without_vector_cap");
    let store = crate::test_store(&dir, 3).unwrap();
    let scope = scope();
    let mut docs = Vec::new();
    for i in 0..=MAX_VECTOR_QUERY_TOPK {
        let mut input = make_derived_rule_inputs();
        input.id = Some(format!("rule_uncapped_{i}"));
        input.scope = scope.clone();
        let record = store.build_rule_record(input).unwrap();
        docs.push(rule_doc(&record).unwrap());
    }
    insert_many(&store.rules, docs).unwrap();

    let rules = store
        .rules_for_trigger_slot(&scope, "project", "owner", MAX_VECTOR_QUERY_TOPK + 1, None)
        .unwrap();
    assert_eq!(rules.len(), MAX_VECTOR_QUERY_TOPK + 1);
}

#[test]
fn memory_store_preserves_explicit_distinct_rule_slot_bindings() {
    let _guard = crate::TEST_STORE_MUTEX.lock().unwrap();
    let dir = temp_dir("explicit_distinct_rule_slot_bindings");
    let store = EvidencedStore::create(&dir, 3).unwrap();
    let scope = scope();
    let trigger = store
        .add_manual_claim(
            ManualClaimInput {
                id: Some("claim_owner".to_string()),
                scope: scope.clone(),
                visibility: Visibility::Private,
                policy_tags: Vec::new(),
                claim_text: "La propriétaire est Mina.".to_string(),
                subject: Some("projet".to_string()),
                predicate: Some("propriétaire".to_string()),
                object_value: Some("Mina".to_string()),
                claim_kind: ClaimKind::Fact,
                cardinality: None,
                polarity: ClaimPolarity::Affirmative,
                source_span_ids: Vec::new(),
                source_episode_ids: Vec::new(),
                asserted_by: "user".to_string(),
                confidence: Some(1.0),
                observed_at_ms: 10,
                valid_from_ms: Some(10),
                valid_to_ms: None,
            },
            None,
        )
        .unwrap();
    let target = store
        .add_manual_claim(
            ManualClaimInput {
                id: Some("claim_reviewer".to_string()),
                scope: scope.clone(),
                visibility: Visibility::Private,
                policy_tags: Vec::new(),
                claim_text: "La réviseuse est Mina.".to_string(),
                subject: Some("projet".to_string()),
                predicate: Some("réviseuse".to_string()),
                object_value: Some("Mina".to_string()),
                claim_kind: ClaimKind::Fact,
                cardinality: None,
                polarity: ClaimPolarity::Affirmative,
                source_span_ids: Vec::new(),
                source_episode_ids: Vec::new(),
                asserted_by: "user".to_string(),
                confidence: Some(1.0),
                observed_at_ms: 10,
                valid_from_ms: Some(10),
                valid_to_ms: None,
            },
            None,
        )
        .unwrap();
    let trigger_slot_id = trigger.slot_id.unwrap();
    let target_slot_id = target.slot_id.unwrap();

    let rule = store
        .add_rule(RuleInput {
            id: Some("rule_owner_reviewer".to_string()),
            scope,
            status: MemoryStatus::Active,
            visibility: Visibility::Private,
            policy_tags: Vec::new(),
            trigger_subject_key: "surface ambiguë".to_string(),
            trigger_predicate_key: "champ".to_string(),
            target_subject_key: "surface ambiguë".to_string(),
            target_predicate_key: "champ".to_string(),
            trigger_slot_id: Some(trigger_slot_id.clone()),
            target_slot_id: Some(target_slot_id.clone()),
            trigger_subject: Some("surface ambiguë".to_string()),
            trigger_predicate: Some("champ".to_string()),
            target_subject: Some("surface ambiguë".to_string()),
            target_predicate: Some("champ".to_string()),
            target_match: RuleTargetMatch::ExactSlot,
            activation: RuleActivation::ContinuousProjection,
            action: RuleAction::DeriveValue,
            value_template: Some("{value}".to_string()),
            value: None,
            source_span_ids: vec!["span_rule".to_string()],
            source_episode_ids: vec!["episode_rule".to_string()],
            valid_from_ms: Some(10),
            valid_to_ms: None,
            confidence: Some(1.0),
        })
        .unwrap();

    assert_eq!(
        rule.trigger_slot_id.as_deref(),
        Some(trigger_slot_id.as_str())
    );
    assert_eq!(
        rule.target_slot_id.as_deref(),
        Some(target_slot_id.as_str())
    );
    assert_ne!(rule.trigger_slot_id, rule.target_slot_id);
    assert_eq!(rule.trigger_binding_status, RuleBindingStatus::Bound);
    assert_eq!(rule.target_binding_status, RuleBindingStatus::Bound);
}

#[test]
fn subject_wide_invalidation_with_a_concrete_target_slot_only_retires_that_slot() {
    let _guard = crate::TEST_STORE_MUTEX.lock().unwrap();
    let dir = temp_dir("wildcard_with_concrete_target");
    let store = EvidencedStore::create(&dir, 3).unwrap();
    let scope = scope();
    let mk = |id: &str, predicate: &str, value: &str, at: i64| {
        make_claim(
            &scope,
            id,
            "usuaria",
            predicate,
            Some(value),
            at,
            (ClaimKind::Fact, ClaimPolarity::Affirmative),
        )
    };
    let mut rule = make_derived_rule_inputs();
    rule.id = Some("rule_zona_de_reforma_si_cambia_deseo".to_string());
    rule.trigger_subject_key = "usuaria".to_string();
    rule.trigger_predicate_key = "deseo".to_string();
    rule.target_subject_key = "usuaria".to_string();
    rule.target_predicate_key = "zona de reforma".to_string();
    rule.trigger_subject = Some("usuaria".to_string());
    rule.trigger_predicate = Some("deseo".to_string());
    rule.target_subject = Some("usuaria".to_string());
    rule.target_predicate = Some("zona de reforma".to_string());
    rule.target_match = RuleTargetMatch::AnyActiveSlotForSubject;
    rule.activation = RuleActivation::OnChange;
    rule.action = RuleAction::MarkUnsupported;
    rule.value_template = None;
    rule.valid_from_ms = Some(10);
    let result = store
        .apply_state_mutation_batch(StateMutationBatch {
            extraction_job: None,
            scope: scope.clone(),
            transaction_time_ms: 10,
            propagation_seed: "wildcard-concrete".to_string(),
            max_rule_hops: 8,
            claims: vec![
                mk("c_deseo_1", "deseo", "reformar la casa", 10),
                mk("c_zona", "zona de reforma", "cocina", 10),
                mk("c_lenguaje", "lenguaje preferido", "Python", 10),
            ],
            entities: Vec::new(),
            rules: vec![rule],
            slot_aliases: Vec::new(),
            corrections: Vec::new(),
        })
        .unwrap();
    assert!(matches!(
        result.rules[0].target_match,
        RuleTargetMatch::ExactSlot
    ));
    store
        .append_claim(&mk("c_deseo_2", "deseo", "aprender cerámica", 20), None)
        .unwrap();
    let current = store
        .scan_current_claims(&scope, usize::MAX, Some(20))
        .unwrap();
    let state = |predicate: &str| {
        current
            .iter()
            .find(|claim| claim.predicate.as_deref() == Some(predicate))
            .map(|claim| (claim.polarity, claim.object_value.clone()))
    };
    assert!(matches!(
        state("zona de reforma"),
        Some((ClaimPolarity::Uncertain, _))
    ));
    assert_eq!(
        state("lenguaje preferido"),
        Some((ClaimPolarity::Affirmative, Some("Python".to_string())))
    );
}

#[test]
fn a_subject_that_gains_an_entity_keeps_one_slot_and_its_rules_still_fire() {
    let _guard = crate::TEST_STORE_MUTEX.lock().unwrap();
    let dir = temp_dir("entity_keeps_name_slots");
    let store = EvidencedStore::create(&dir, 3).unwrap();
    let scope = scope();
    let fact = (ClaimKind::Fact, ClaimPolarity::Affirmative);
    let old_database = make_claim(
        &scope,
        "claim_db_old",
        "project team",
        "database",
        Some("Dunmere"),
        10,
        fact,
    );
    let mut rule = make_derived_rule_inputs();
    rule.id = Some("rule_database_invalidates_migration_tool".to_string());
    rule.trigger_subject_key = "project team".to_string();
    rule.trigger_predicate_key = "database".to_string();
    rule.target_subject_key = "project team".to_string();
    rule.target_predicate_key = "migration tool".to_string();
    rule.trigger_subject = Some("project team".to_string());
    rule.trigger_predicate = Some("database".to_string());
    rule.target_subject = Some("project team".to_string());
    rule.target_predicate = Some("migration tool".to_string());
    rule.activation = RuleActivation::OnChange;
    rule.action = RuleAction::MarkUnsupported;
    rule.value_template = None;
    store
        .apply_state_mutation_batch(StateMutationBatch {
            extraction_job: None,
            scope: scope.clone(),
            transaction_time_ms: 10,
            propagation_seed: "before-entity".to_string(),
            max_rule_hops: 8,
            claims: vec![
                old_database.clone(),
                make_claim(
                    &scope,
                    "claim_tool",
                    "project team",
                    "migration tool",
                    Some("Ostrel Alter"),
                    10,
                    fact,
                ),
            ],
            entities: Vec::new(),
            rules: vec![rule],
            slot_aliases: Vec::new(),
            corrections: Vec::new(),
        })
        .unwrap();

    let result = store
        .apply_state_mutation_batch(StateMutationBatch {
            extraction_job: None,
            scope: scope.clone(),
            transaction_time_ms: 20,
            propagation_seed: "entity-and-change".to_string(),
            max_rule_hops: 8,
            claims: vec![make_claim(
                &scope,
                "claim_db_new",
                "project team",
                "database",
                Some("Ostrel Base"),
                20,
                fact,
            )],
            entities: vec![EntityInput {
                id: Some("entity_project_team".to_string()),
                scope: scope.clone(),
                visibility: Visibility::Private,
                policy_tags: Vec::new(),
                entity_type: "team".to_string(),
                canonical_name: "project team".to_string(),
                aliases: Vec::new(),
                source_claim_ids: vec![old_database.id.clone()],
                merge_parent_ids: Vec::new(),
                split_from_id: None,
                confidence: Some(1.0),
            }],
            rules: Vec::new(),
            slot_aliases: Vec::new(),
            corrections: Vec::new(),
        })
        .unwrap();

    let moved_slot = store
        .claims_by_ids(&scope, &["claim_db_old".to_string()])
        .unwrap()[0]
        .slot_id
        .clone();
    assert_eq!(result.claims[0].slot_id, moved_slot);
    let states = store
        .scan_state_records(&scope, state_scan(usize::MAX, Some(20)))
        .unwrap();
    let tool_states = states
        .iter()
        .filter(|state| state.predicate.as_deref() == Some("migration tool"))
        .map(|state| state.state_kind)
        .collect::<Vec<_>>();
    assert!(
        tool_states.contains(&StateRecordKind::Unsupported),
        "{tool_states:?}"
    );
    assert!(
        !tool_states.contains(&StateRecordKind::Current),
        "{tool_states:?}"
    );
}

#[test]
fn a_name_shared_by_two_entities_leaves_its_claims_unlinked() {
    let _guard = crate::TEST_STORE_MUTEX.lock().unwrap();
    let dir = temp_dir("shared_name_slot_unlinked");
    let store = EvidencedStore::create(&dir, 3).unwrap();
    let scope = scope();
    let fact = (ClaimKind::Fact, ClaimPolarity::Affirmative);
    let job = make_claim(
        &scope,
        "claim_sarah_job",
        "sarah",
        "job",
        Some("nurse"),
        10,
        fact,
    );
    let person = |id: &str| EntityInput {
        id: Some(id.to_string()),
        scope: scope.clone(),
        visibility: Visibility::Private,
        policy_tags: Vec::new(),
        entity_type: "person".to_string(),
        canonical_name: "sarah".to_string(),
        aliases: Vec::new(),
        source_claim_ids: vec![job.id.clone()],
        merge_parent_ids: Vec::new(),
        split_from_id: None,
        confidence: Some(1.0),
    };
    store
        .apply_state_mutation_batch(StateMutationBatch {
            extraction_job: None,
            scope: scope.clone(),
            transaction_time_ms: 10,
            propagation_seed: "two-sarahs".to_string(),
            max_rule_hops: 8,
            claims: vec![job.clone()],
            entities: vec![person("entity_sarah_a"), person("entity_sarah_b")],
            rules: Vec::new(),
            slot_aliases: Vec::new(),
            corrections: Vec::new(),
        })
        .unwrap();

    assert!(store
        .scan_slot_aliases(&scope, usize::MAX, None)
        .unwrap()
        .is_empty());
}

#[test]
fn a_name_shared_by_two_entities_added_one_by_one_leaves_its_claims_unlinked() {
    let _guard = crate::TEST_STORE_MUTEX.lock().unwrap();
    let dir = temp_dir("shared_name_entities_one_by_one");
    let store = EvidencedStore::create(&dir, 3).unwrap();
    let scope = scope();
    let fact = (ClaimKind::Fact, ClaimPolarity::Affirmative);
    let nurse = make_claim(
        &scope,
        "claim_sarah_nurse",
        "sarah",
        "job",
        Some("nurse"),
        10,
        fact,
    );
    store.append_claim(&nurse, None).unwrap();
    let person = |id: &str| EntityInput {
        id: Some(id.to_string()),
        scope: scope.clone(),
        visibility: Visibility::Private,
        policy_tags: Vec::new(),
        entity_type: "person".to_string(),
        canonical_name: "sarah".to_string(),
        aliases: Vec::new(),
        source_claim_ids: vec![nurse.id.clone()],
        merge_parent_ids: Vec::new(),
        split_from_id: None,
        confidence: Some(1.0),
    };
    store.add_entity(person("entity_sarah_a"), None).unwrap();
    store.add_entity(person("entity_sarah_b"), None).unwrap();
    let doctor = make_claim(
        &scope,
        "claim_sarah_doctor",
        "sarah",
        "job",
        Some("doctor"),
        20,
        fact,
    );
    store.append_claim(&doctor, None).unwrap();

    let claims = store
        .claims_by_ids(&scope, &[nurse.id.clone(), doctor.id.clone()])
        .unwrap();
    let stored = |id: &str| claims.iter().find(|claim| claim.id == id).unwrap();
    assert_eq!(stored(&nurse.id).subject_entity_id, None);
    assert_eq!(stored(&nurse.id).slot_id, stored(&doctor.id).slot_id);
    let current_jobs = store
        .scan_state_records(&scope, state_scan(usize::MAX, Some(30)))
        .unwrap()
        .into_iter()
        .filter(|state| {
            state.predicate.as_deref() == Some("job")
                && matches!(state.state_kind, StateRecordKind::Current)
        })
        .map(|state| state.object_value)
        .collect::<Vec<_>>();
    assert_eq!(current_jobs, vec![Some("doctor".to_string())]);
}

#[test]
fn a_claim_linked_to_its_entity_by_the_caller_keeps_the_link_when_the_name_is_shared() {
    let _guard = crate::TEST_STORE_MUTEX.lock().unwrap();
    let dir = temp_dir("explicit_entity_link_on_shared_name");
    let store = EvidencedStore::create(&dir, 3).unwrap();
    let scope = scope();
    let fact = (ClaimKind::Fact, ClaimPolarity::Affirmative);
    let person = |id: &str| EntityInput {
        id: Some(id.to_string()),
        scope: scope.clone(),
        visibility: Visibility::Private,
        policy_tags: Vec::new(),
        entity_type: "person".to_string(),
        canonical_name: "sarah".to_string(),
        aliases: Vec::new(),
        source_claim_ids: Vec::new(),
        merge_parent_ids: Vec::new(),
        split_from_id: None,
        confidence: Some(1.0),
    };
    store.add_entity(person("entity_sarah_a"), None).unwrap();
    // The name names one entity here, so the claim links to it by name alone.
    let age = make_claim(
        &scope,
        "claim_sarah_age",
        "sarah",
        "age",
        Some("30"),
        10,
        fact,
    );
    store.append_claim(&age, None).unwrap();
    store.add_entity(person("entity_sarah_b"), None).unwrap();
    let mut job = make_claim(
        &scope,
        "claim_sarah_job",
        "sarah",
        "job",
        Some("nurse"),
        20,
        fact,
    );
    job.subject_entity_id = Some("entity_sarah_a".to_string());
    store.append_claim(&job, None).unwrap();
    let links = || {
        store
            .claims_by_ids(&scope, &[age.id.clone(), job.id.clone()])
            .unwrap()
            .into_iter()
            .map(|claim| (claim.id, claim.subject_entity_id))
            .collect::<Vec<_>>()
    };
    let written = links();
    store.add_entity(person("entity_sarah_a"), None).unwrap();
    let after_add = links();
    store
        .apply_state_mutation_batch(StateMutationBatch {
            extraction_job: None,
            scope: scope.clone(),
            transaction_time_ms: 30,
            propagation_seed: "explicit-link".to_string(),
            max_rule_hops: 8,
            claims: Vec::new(),
            entities: vec![EntityInput {
                source_claim_ids: vec![job.id.clone()],
                ..person("entity_sarah_b")
            }],
            rules: Vec::new(),
            slot_aliases: Vec::new(),
            corrections: Vec::new(),
        })
        .unwrap();
    let after_batch = links();

    let want = vec![
        ("claim_sarah_age".to_string(), None),
        (
            "claim_sarah_job".to_string(),
            Some("entity_sarah_a".to_string()),
        ),
    ];
    assert_eq!(written, want);
    assert_eq!(after_add, want);
    assert_eq!(after_batch, want);
}

#[test]
fn a_manual_claim_linked_by_its_name_unlinks_when_a_second_entity_takes_the_name() {
    let _guard = crate::TEST_STORE_MUTEX.lock().unwrap();
    let dir = temp_dir("manual_claim_unlinks_on_shared_name");
    let store = EvidencedStore::create(&dir, 3).unwrap();
    let scope = scope();
    let person = |id: &str| EntityInput {
        id: Some(id.to_string()),
        scope: scope.clone(),
        visibility: Visibility::Private,
        policy_tags: Vec::new(),
        entity_type: "person".to_string(),
        canonical_name: "sarah".to_string(),
        aliases: Vec::new(),
        source_claim_ids: Vec::new(),
        merge_parent_ids: Vec::new(),
        split_from_id: None,
        confidence: Some(1.0),
    };
    store.add_entity(person("entity_sarah_a"), None).unwrap();
    let job = make_claim(
        &scope,
        "claim_sarah_job",
        "sarah",
        "job",
        Some("nurse"),
        10,
        (ClaimKind::Fact, ClaimPolarity::Affirmative),
    );
    store.seed_evidence(&scope, &job.source_span_ids, &job.source_episode_ids);
    let written = store
        .add_manual_claim(
            ManualClaimInput {
                id: Some(job.id.clone()),
                scope: scope.clone(),
                visibility: Visibility::Private,
                policy_tags: Vec::new(),
                claim_text: job.claim_text.clone(),
                subject: job.subject.clone(),
                predicate: job.predicate.clone(),
                object_value: job.object_value.clone(),
                claim_kind: job.claim_kind,
                cardinality: None,
                polarity: job.polarity,
                source_span_ids: job.source_span_ids.clone(),
                source_episode_ids: job.source_episode_ids.clone(),
                asserted_by: "user".to_string(),
                confidence: None,
                observed_at_ms: 10,
                valid_from_ms: Some(10),
                valid_to_ms: None,
            },
            None,
        )
        .unwrap();
    store.add_entity(person("entity_sarah_b"), None).unwrap();
    let stored = store
        .claims_by_ids(&scope, std::slice::from_ref(&job.id))
        .unwrap();

    assert_eq!(written.subject_entity_id.as_deref(), Some("entity_sarah_a"));
    assert_eq!(stored[0].subject_entity_id, None);
}

#[test]
fn a_rule_that_fires_again_keeps_the_embedding_of_its_derived_claim() {
    let _guard = crate::TEST_STORE_MUTEX.lock().unwrap();
    let dir = temp_dir("refired_derivation_keeps_embedding");
    let store = EvidencedStore::create(&dir, 3).unwrap();
    let scope = scope();
    let owner = make_claim(
        &scope,
        "claim_owner",
        "project",
        "owner",
        Some("dana"),
        10,
        (ClaimKind::Fact, ClaimPolarity::Affirmative),
    );
    store.seed_evidence(&scope, &[], &owner.source_episode_ids);
    let mut span = span_record(&owner.source_span_ids[0], MemoryStatus::Active, None);
    span.source_id = owner.source_episode_ids[0].clone();
    insert_one(
        &store.spans,
        span_doc(&span, Some(&[0.0, 0.0, 1.0]), false).unwrap(),
    )
    .unwrap();
    store
        .apply_state_mutation_batch(StateMutationBatch {
            extraction_job: None,
            scope: scope.clone(),
            transaction_time_ms: 20,
            propagation_seed: "embedded-trigger".to_string(),
            max_rule_hops: 8,
            claims: vec![owner],
            entities: Vec::new(),
            rules: vec![make_derived_rule_inputs()],
            slot_aliases: Vec::new(),
            corrections: Vec::new(),
        })
        .unwrap();
    let reviewer_slot_id = store
        .scan_current_claims(&scope, usize::MAX, Some(30))
        .unwrap()
        .into_iter()
        .find(|claim| claim.predicate.as_deref() == Some("reviewer"))
        .and_then(|claim| claim.slot_id)
        .unwrap();
    let slots_near_span = |store: &MemoryStore| {
        store
            .query_claim_slot_ids(&scope, vec![0.0, 0.0, 1.0], 10, Some(30))
            .unwrap()
    };
    assert!(slots_near_span(&store).contains(&reviewer_slot_id));

    let mut approver_rule = make_derived_rule_inputs();
    approver_rule.id = Some("rule_owner_approver".to_string());
    approver_rule.target_predicate_key = "approver".to_string();
    approver_rule.target_predicate = Some("approver".to_string());
    store.add_rule(approver_rule).unwrap();

    assert!(slots_near_span(&store).contains(&reviewer_slot_id));
}

/// A store with the owner-to-reviewer rule from 0 and owner "dana" from 10, so the rule derives
/// reviewer "dana".
fn store_with_derived_reviewer(name: &str) -> EvidencedStore {
    let store = EvidencedStore::create(&temp_dir(name), 3).unwrap();
    store.add_rule(make_derived_rule_inputs()).unwrap();
    let owner = make_claim(
        &scope(),
        "claim_owner",
        "project",
        "owner",
        Some("dana"),
        10,
        (ClaimKind::Fact, ClaimPolarity::Affirmative),
    );
    store.append_claim(&owner, None).unwrap();
    assert_eq!(
        current_reviewer_values(&store),
        vec![Some("dana".to_string())]
    );
    store
}

/// The reviewer values of the current claims and of the current or derived states at 30.
fn current_reviewer_values(store: &MemoryStore) -> Vec<Option<String>> {
    let claims = store
        .scan_current_claims(&scope(), usize::MAX, Some(30))
        .unwrap()
        .into_iter()
        .filter(|claim| claim.predicate.as_deref() == Some("reviewer"))
        .filter(|claim| matches!(claim.status, MemoryStatus::Active))
        .map(|claim| claim.object_value);
    let states = store
        .scan_state_records(&scope(), state_scan(usize::MAX, Some(30)))
        .unwrap()
        .into_iter()
        .filter(|state| state.predicate.as_deref() == Some("reviewer"))
        .filter(|state| {
            matches!(
                state.state_kind,
                StateRecordKind::Current | StateRecordKind::Derived
            )
        })
        .map(|state| state.object_value);
    let mut values = claims.chain(states).collect::<Vec<_>>();
    values.sort();
    values.dedup();
    values
}

fn rule_trigger_binding(store: &MemoryStore) -> RuleBindingStatus {
    store
        .scan_rules(&scope(), usize::MAX, None)
        .unwrap()
        .into_iter()
        .find(|rule| rule.id == "rule_owner_reviewer")
        .unwrap()
        .trigger_binding_status
}

#[test]
fn a_derived_value_stops_being_current_when_its_trigger_subject_becomes_ambiguous() {
    let _guard = crate::TEST_STORE_MUTEX.lock().unwrap();
    let store = store_with_derived_reviewer("derived_value_trigger_subject_ambiguous");
    let project = |id: &str| EntityInput {
        id: Some(id.to_string()),
        scope: scope(),
        visibility: Visibility::Private,
        policy_tags: Vec::new(),
        entity_type: "project".to_string(),
        canonical_name: "project".to_string(),
        aliases: Vec::new(),
        source_claim_ids: vec!["claim_owner".to_string()],
        merge_parent_ids: Vec::new(),
        split_from_id: None,
        confidence: Some(1.0),
    };
    store.add_entity(project("entity_project_a"), None).unwrap();
    store.add_entity(project("entity_project_b"), None).unwrap();

    assert_eq!(rule_trigger_binding(&store), RuleBindingStatus::Ambiguous);
    assert_eq!(
        current_reviewer_values(&store),
        Vec::<Option<String>>::new()
    );
}

/// Writes owner "bea" from 20 for the entity "apollo" under the name "project", so the rule's
/// trigger "project owner" has two slots.
fn add_apollo_owner(store: &EvidencedStore) {
    store
        .add_entity(
            EntityInput {
                id: Some("entity_apollo".to_string()),
                scope: scope(),
                visibility: Visibility::Private,
                policy_tags: Vec::new(),
                entity_type: "project".to_string(),
                canonical_name: "apollo".to_string(),
                aliases: Vec::new(),
                source_claim_ids: Vec::new(),
                merge_parent_ids: Vec::new(),
                split_from_id: None,
                confidence: Some(1.0),
            },
            None,
        )
        .unwrap();
    let mut apollo_owner = make_claim(
        &scope(),
        "claim_apollo_owner",
        "project",
        "owner",
        Some("bea"),
        20,
        (ClaimKind::Fact, ClaimPolarity::Affirmative),
    );
    apollo_owner.subject_entity_id = Some("entity_apollo".to_string());
    store.append_claim(&apollo_owner, None).unwrap();
}

#[test]
fn a_derived_value_stops_being_current_when_its_trigger_binding_becomes_ambiguous() {
    let _guard = crate::TEST_STORE_MUTEX.lock().unwrap();
    let store = store_with_derived_reviewer("derived_value_trigger_binding_ambiguous");
    add_apollo_owner(&store);

    assert_eq!(rule_trigger_binding(&store), RuleBindingStatus::Ambiguous);
    assert_eq!(
        current_reviewer_values(&store),
        Vec::<Option<String>>::new()
    );
}

#[test]
fn a_rule_binds_the_same_way_whatever_the_order_of_the_writes() {
    let _guard = crate::TEST_STORE_MUTEX.lock().unwrap();
    let outcome = |lead_first: bool| {
        let store = store_with_derived_reviewer(&format!("rule_binding_write_order_{lead_first}"));
        let lead = make_claim(
            &scope(),
            "claim_team_lead",
            "team",
            "lead",
            Some("cy"),
            15,
            (ClaimKind::Fact, ClaimPolarity::Affirmative),
        );
        if lead_first {
            store.append_claim(&lead, None).unwrap();
            add_apollo_owner(&store);
        } else {
            add_apollo_owner(&store);
            store.append_claim(&lead, None).unwrap();
        }
        (
            rule_trigger_binding(&store),
            current_reviewer_values(&store),
        )
    };

    assert_eq!(outcome(true), outcome(false));
}

#[test]
fn a_derived_value_is_current_again_when_its_rule_binds_again() {
    let _guard = crate::TEST_STORE_MUTEX.lock().unwrap();
    let store = store_with_derived_reviewer("derived_value_rule_binds_again");
    add_apollo_owner(&store);
    assert_eq!(rule_trigger_binding(&store), RuleBindingStatus::Ambiguous);

    // "project" becomes a name of apollo, so the two "project owner" slots become one.
    store
        .add_entity(
            EntityInput {
                id: Some("entity_apollo".to_string()),
                scope: scope(),
                visibility: Visibility::Private,
                policy_tags: Vec::new(),
                entity_type: "project".to_string(),
                canonical_name: "apollo".to_string(),
                aliases: vec!["project".to_string()],
                source_claim_ids: vec!["claim_apollo_owner".to_string()],
                merge_parent_ids: Vec::new(),
                split_from_id: None,
                confidence: Some(1.0),
            },
            None,
        )
        .unwrap();

    assert_eq!(rule_trigger_binding(&store), RuleBindingStatus::Bound);
    // At 30 the one owner slot holds "bea", which apollo's owner states from 20.
    assert_eq!(
        current_reviewer_values(&store),
        vec![Some("bea".to_string())]
    );
}

#[test]
fn a_rule_written_after_its_trigger_claims_binds_like_one_written_before() {
    let _guard = crate::TEST_STORE_MUTEX.lock().unwrap();
    let mut rule = make_derived_rule_inputs();
    rule.valid_from_ms = Some(15);
    let dana = make_claim(
        &scope(),
        "claim_owner",
        "project",
        "owner",
        Some("dana"),
        10,
        (ClaimKind::Fact, ClaimPolarity::Affirmative),
    );
    let outcome = |rule_first: bool| {
        let store = EvidencedStore::create(&temp_dir("rule_bind_order"), 3).unwrap();
        if rule_first {
            store.add_rule(rule.clone()).unwrap();
        }
        store.append_claim(&dana, None).unwrap();
        add_apollo_owner(&store);
        if !rule_first {
            store.add_rule(rule.clone()).unwrap();
        }
        (
            rule_trigger_binding(&store),
            current_reviewer_values(&store),
        )
    };

    assert_eq!(outcome(false), outcome(true));
}

#[test]
fn a_rule_chain_retires_every_hop_when_its_first_rule_becomes_ambiguous() {
    let _guard = crate::TEST_STORE_MUTEX.lock().unwrap();
    let store = EvidencedStore::create(&temp_dir("rule_chain_retired"), 3).unwrap();
    let mut approver = make_derived_rule_inputs();
    approver.id = Some("rule_reviewer_approver".to_string());
    approver.trigger_predicate_key = "reviewer".to_string();
    approver.trigger_predicate = Some("reviewer".to_string());
    approver.target_predicate_key = "approver".to_string();
    approver.target_predicate = Some("approver".to_string());
    store.add_rule(make_derived_rule_inputs()).unwrap();
    store.add_rule(approver).unwrap();
    let owner = make_claim(
        &scope(),
        "claim_owner",
        "project",
        "owner",
        Some("dana"),
        10,
        (ClaimKind::Fact, ClaimPolarity::Affirmative),
    );
    store.append_claim(&owner, None).unwrap();
    let approvers = || {
        let claims = store
            .scan_current_claims(&scope(), usize::MAX, Some(30))
            .unwrap()
            .into_iter()
            .filter(|claim| claim.predicate.as_deref() == Some("approver"))
            .filter(|claim| matches!(claim.status, MemoryStatus::Active))
            .map(|claim| claim.object_value);
        let states = store
            .scan_state_records(&scope(), state_scan(usize::MAX, Some(30)))
            .unwrap()
            .into_iter()
            .filter(|state| state.predicate.as_deref() == Some("approver"))
            .filter(|state| matches!(state.state_kind, StateRecordKind::Derived))
            .map(|state| state.object_value);
        claims.chain(states).collect::<Vec<_>>()
    };
    assert!(!approvers().is_empty());

    add_apollo_owner(&store);

    assert_eq!(rule_trigger_binding(&store), RuleBindingStatus::Ambiguous);
    assert_eq!(approvers(), Vec::<Option<String>>::new());
}

#[test]
fn a_batch_retires_a_derived_value_at_its_own_transaction_time() {
    let _guard = crate::TEST_STORE_MUTEX.lock().unwrap();
    let store = EvidencedStore::create(&temp_dir("batch_retire_transaction_time"), 3).unwrap();
    let dana = make_claim(
        &scope(),
        "claim_owner",
        "project",
        "owner",
        Some("dana"),
        10,
        (ClaimKind::Fact, ClaimPolarity::Affirmative),
    );
    let mut bea = make_claim(
        &scope(),
        "claim_apollo_owner",
        "project",
        "owner",
        Some("bea"),
        20,
        (ClaimKind::Fact, ClaimPolarity::Affirmative),
    );
    bea.subject_entity_id = Some("entity_apollo".to_string());
    let apollo = |aliases: Vec<String>, sources: Vec<String>| EntityInput {
        id: Some("entity_apollo".to_string()),
        scope: scope(),
        visibility: Visibility::Private,
        policy_tags: Vec::new(),
        entity_type: "project".to_string(),
        canonical_name: "apollo".to_string(),
        aliases,
        source_claim_ids: sources,
        merge_parent_ids: Vec::new(),
        split_from_id: None,
        confidence: Some(1.0),
    };
    let batch = |time: i64,
                 claims: Vec<ClaimRecord>,
                 entities: Vec<EntityInput>,
                 rules: Vec<RuleInput>,
                 corrections: Vec<CorrectionRecord>| StateMutationBatch {
        extraction_job: None,
        scope: scope(),
        transaction_time_ms: time,
        propagation_seed: format!("batch-{time}"),
        max_rule_hops: 8,
        claims,
        entities,
        rules,
        slot_aliases: Vec::new(),
        corrections,
    };
    let derived_reviewers_known_at = |transaction_at_ms: i64| {
        store
            .scan_state_records(
                &scope(),
                StateRecordScan {
                    limit: usize::MAX,
                    temporal: BiTemporalQuery {
                        valid_at_ms: Some(30),
                        transaction_at_ms: Some(transaction_at_ms),
                    },
                },
            )
            .unwrap()
            .into_iter()
            .filter(|state| state.predicate.as_deref() == Some("reviewer"))
            .filter(|state| matches!(state.state_kind, StateRecordKind::Derived))
            .map(|state| state.object_value)
            .collect::<Vec<_>>()
    };
    store
        .apply_state_mutation_batch(batch(
            100,
            vec![dana],
            Vec::new(),
            vec![make_derived_rule_inputs()],
            Vec::new(),
        ))
        .unwrap();
    assert_eq!(
        derived_reviewers_known_at(150),
        vec![Some("dana".to_string())]
    );

    store
        .apply_state_mutation_batch(batch(
            200,
            vec![bea],
            vec![apollo(Vec::new(), vec!["claim_apollo_owner".to_string()])],
            Vec::new(),
            Vec::new(),
        ))
        .unwrap();
    assert_eq!(rule_trigger_binding(&store), RuleBindingStatus::Ambiguous);
    assert_eq!(
        derived_reviewers_known_at(250),
        Vec::<Option<String>>::new()
    );

    // The rule binds again in the batch that retracts "bea", so "bea" derives nothing.
    let retract_bea = claim_correction(
        &scope(),
        CorrectionOperation::Retract,
        "claim_apollo_owner",
        20,
    );
    store
        .apply_state_mutation_batch(batch(
            300,
            Vec::new(),
            vec![apollo(
                vec!["project".to_string()],
                vec!["claim_apollo_owner".to_string()],
            )],
            Vec::new(),
            vec![retract_bea],
        ))
        .unwrap();
    assert_eq!(rule_trigger_binding(&store), RuleBindingStatus::Bound);
    assert!(!current_reviewer_values(&store).contains(&Some("bea".to_string())));
}

#[test]
fn a_batch_entity_that_moves_claims_to_its_slots_projects_them_at_its_transaction_time() {
    let _guard = crate::TEST_STORE_MUTEX.lock().unwrap();
    let store = EvidencedStore::create(&temp_dir("batch_entity_move_transaction_time"), 3).unwrap();
    let dana = make_claim(
        &scope(),
        "claim_owner",
        "project",
        "owner",
        Some("dana"),
        10,
        (ClaimKind::Fact, ClaimPolarity::Affirmative),
    );
    let project = EntityInput {
        id: Some("entity_project".to_string()),
        scope: scope(),
        visibility: Visibility::Private,
        policy_tags: Vec::new(),
        entity_type: "project".to_string(),
        canonical_name: "project".to_string(),
        aliases: Vec::new(),
        source_claim_ids: vec!["claim_owner".to_string()],
        merge_parent_ids: Vec::new(),
        split_from_id: None,
        confidence: Some(1.0),
    };
    let batch = |time: i64,
                 claims: Vec<ClaimRecord>,
                 entities: Vec<EntityInput>,
                 rules: Vec<RuleInput>| StateMutationBatch {
        extraction_job: None,
        scope: scope(),
        transaction_time_ms: time,
        propagation_seed: format!("batch-{time}"),
        max_rule_hops: 8,
        claims,
        entities,
        rules,
        slot_aliases: Vec::new(),
        corrections: Vec::new(),
    };
    let derived_reviewers_known_at = |transaction_at_ms: i64| {
        store
            .scan_state_records(
                &scope(),
                StateRecordScan {
                    limit: usize::MAX,
                    temporal: BiTemporalQuery {
                        valid_at_ms: Some(30),
                        transaction_at_ms: Some(transaction_at_ms),
                    },
                },
            )
            .unwrap()
            .into_iter()
            .filter(|state| state.predicate.as_deref() == Some("reviewer"))
            .filter(|state| matches!(state.state_kind, StateRecordKind::Derived))
            .map(|state| (state.object_value, state.subject_entity_id))
            .collect::<Vec<_>>()
    };
    store
        .apply_state_mutation_batch(batch(
            100,
            vec![dana],
            Vec::new(),
            vec![make_derived_rule_inputs()],
        ))
        .unwrap();
    assert_eq!(
        derived_reviewers_known_at(150),
        vec![(Some("dana".to_string()), None)]
    );

    // The entity moves the owner claim, and the reviewer it derives, into the entity's slots.
    let moved = store
        .apply_state_mutation_batch(batch(200, Vec::new(), vec![project], Vec::new()))
        .unwrap();
    assert!(moved.state_records.iter().any(|state| {
        state.object_value.as_deref() == Some("dana")
            && state.subject_entity_id.as_deref() == Some("entity_project")
    }));
    assert_eq!(
        derived_reviewers_known_at(150),
        vec![(Some("dana".to_string()), None)]
    );
    assert_eq!(
        derived_reviewers_known_at(250),
        vec![(Some("dana".to_string()), Some("entity_project".to_string()))]
    );
}

fn project_entity_input() -> EntityInput {
    EntityInput {
        id: Some("entity_project".to_string()),
        scope: scope(),
        visibility: Visibility::Private,
        policy_tags: Vec::new(),
        entity_type: "project".to_string(),
        canonical_name: "project".to_string(),
        aliases: Vec::new(),
        source_claim_ids: vec!["claim_owner".to_string()],
        merge_parent_ids: Vec::new(),
        split_from_id: None,
        confidence: Some(1.0),
    }
}

fn entity_move_batch(
    time: i64,
    max_rule_hops: usize,
    claims: Vec<ClaimRecord>,
    entities: Vec<EntityInput>,
    rules: Vec<RuleInput>,
) -> StateMutationBatch {
    StateMutationBatch {
        extraction_job: None,
        scope: scope(),
        transaction_time_ms: time,
        propagation_seed: format!("batch-{time}"),
        max_rule_hops,
        claims,
        entities,
        rules,
        slot_aliases: Vec::new(),
        corrections: Vec::new(),
    }
}

fn owner_claim(id: &str, subject: &str, value: &str, at_ms: i64) -> ClaimRecord {
    make_claim(
        &scope(),
        id,
        subject,
        "owner",
        Some(value),
        at_ms,
        (ClaimKind::Fact, ClaimPolarity::Affirmative),
    )
}

/// The values and entities of the active states of `predicate` at `valid_at_ms`.
fn state_values_at(
    store: &MemoryStore,
    predicate: &str,
    valid_at_ms: Option<i64>,
) -> Vec<(StateRecordKind, Option<String>, Option<String>)> {
    let mut values = store
        .scan_state_records(&scope(), state_scan(usize::MAX, valid_at_ms))
        .unwrap()
        .into_iter()
        .filter(|state| state.predicate.as_deref() == Some(predicate))
        .map(|state| {
            (
                state.state_kind,
                state.object_value,
                state.subject_entity_id,
            )
        })
        .collect::<Vec<_>>();
    values.sort_by(|a, b| format!("{a:?}").cmp(&format!("{b:?}")));
    values
}

/// The claim ids that active states and traces cite but that no stored claim has.
fn projected_claim_ids_not_stored(store: &MemoryStore) -> BTreeSet<MemoryId> {
    let states = store
        .scan_state_records(&scope(), state_scan(usize::MAX, None))
        .unwrap();
    let traces = store
        .scan_dependency_traces(&scope(), usize::MAX, None)
        .unwrap();
    let cited = states
        .into_iter()
        .flat_map(|state| state.claim_ids)
        .chain(
            traces
                .into_iter()
                .flat_map(|trace| [trace.trigger_claim_id, trace.derived_claim_id]),
        )
        .collect::<BTreeSet<_>>();
    let stored = store
        .claims_by_ids(&scope(), &cited.iter().cloned().collect::<Vec<_>>())
        .unwrap()
        .into_iter()
        .map(|claim| claim.id)
        .collect::<BTreeSet<_>>();
    cited.difference(&stored).cloned().collect()
}

#[test]
fn a_batch_entity_that_moves_claims_returns_the_states_it_projects() {
    let _guard = crate::TEST_STORE_MUTEX.lock().unwrap();
    let store = EvidencedStore::create(&temp_dir("batch_entity_move_returns_states"), 3).unwrap();
    store
        .apply_state_mutation_batch(entity_move_batch(
            100,
            8,
            vec![owner_claim("claim_owner", "project", "dana", 10)],
            Vec::new(),
            vec![make_derived_rule_inputs()],
        ))
        .unwrap();

    let result = store
        .apply_state_mutation_batch(entity_move_batch(
            200,
            8,
            vec![owner_claim("claim_owner_2", "project", "eli", 50)],
            vec![project_entity_input()],
            Vec::new(),
        ))
        .unwrap();
    let returned = result
        .state_records
        .iter()
        .filter(|state| state.valid_from_ms == Some(50))
        .map(|state| (state.state_kind.as_str(), state.object_value.clone()))
        .collect::<BTreeSet<_>>();
    assert_eq!(
        returned,
        BTreeSet::from([
            (StateRecordKind::Current.as_str(), Some("eli".to_string())),
            (StateRecordKind::Derived.as_str(), Some("eli".to_string())),
        ])
    );
}

#[test]
fn a_batch_entity_move_without_rule_hops_projects_only_stored_claims() {
    let _guard = crate::TEST_STORE_MUTEX.lock().unwrap();
    let store = EvidencedStore::create(&temp_dir("batch_entity_move_no_hops"), 3).unwrap();
    store
        .apply_state_mutation_batch(entity_move_batch(
            100,
            8,
            vec![owner_claim("claim_owner", "project", "dana", 10)],
            Vec::new(),
            vec![make_derived_rule_inputs()],
        ))
        .unwrap();
    store
        .apply_state_mutation_batch(entity_move_batch(
            200,
            0,
            vec![owner_claim("claim_owner_2", "project", "eli", 50)],
            vec![project_entity_input()],
            Vec::new(),
        ))
        .unwrap();
    // With no rule hops the batch derives nothing, so the moved reviewer stays the derived one.
    assert_eq!(
        state_values_at(&store, "reviewer", Some(60)),
        vec![(
            StateRecordKind::Derived,
            Some("dana".to_string()),
            Some("entity_project".to_string())
        )]
    );
    assert_eq!(projected_claim_ids_not_stored(&store), BTreeSet::new());
}

#[test]
fn a_batch_entity_move_keeps_the_states_of_a_slot_alias_before_it_starts() {
    let _guard = crate::TEST_STORE_MUTEX.lock().unwrap();
    let store = EvidencedStore::create(&temp_dir("batch_entity_move_alias_window"), 3).unwrap();
    let city = |id: &str, subject: &str, value: &str| {
        make_claim(
            &scope(),
            id,
            subject,
            "city",
            Some(value),
            10,
            (ClaimKind::Fact, ClaimPolarity::Affirmative),
        )
    };
    let mut first = entity_move_batch(
        100,
        8,
        vec![
            owner_claim("claim_owner", "project", "dana", 10),
            city("claim_home", "home", "Lima"),
            city("claim_house", "household", "Denver"),
        ],
        Vec::new(),
        Vec::new(),
    );
    first.slot_aliases.push(SlotAliasInput {
        id: Some("slot_alias_home_city".to_string()),
        scope: scope(),
        visibility: Visibility::Private,
        policy_tags: Vec::new(),
        alias_subject: "home".to_string(),
        alias_predicate: "city".to_string(),
        canonical_slot_id: None,
        target_claim_id: Some("claim_house".to_string()),
        source_claim_ids: vec!["claim_house".to_string()],
        valid_from_ms: Some(50),
        valid_to_ms: None,
    });
    store.apply_state_mutation_batch(first).unwrap();
    let cities_at_20 = state_values_at(&store, "city", Some(20));
    assert_eq!(cities_at_20.len(), 2, "{cities_at_20:?}");

    store
        .apply_state_mutation_batch(entity_move_batch(
            200,
            8,
            Vec::new(),
            vec![project_entity_input()],
            Vec::new(),
        ))
        .unwrap();
    assert_eq!(state_values_at(&store, "city", Some(20)), cities_at_20);
}

#[test]
fn an_entity_move_keeps_the_earlier_versions_of_the_moved_slots() {
    let _guard = crate::TEST_STORE_MUTEX.lock().unwrap();
    for through_batch in [false, true] {
        let store = EvidencedStore::create(&temp_dir("entity_move_keeps_history"), 3).unwrap();
        store
            .apply_state_mutation_batch(entity_move_batch(
                100,
                8,
                vec![
                    owner_claim("claim_owner", "project", "dana", 10),
                    owner_claim("claim_owner_2", "project", "eli", 50),
                ],
                Vec::new(),
                Vec::new(),
            ))
            .unwrap();
        if through_batch {
            store
                .apply_state_mutation_batch(entity_move_batch(
                    200,
                    8,
                    Vec::new(),
                    vec![project_entity_input()],
                    Vec::new(),
                ))
                .unwrap();
        } else {
            store.add_entity(project_entity_input(), None).unwrap();
        }
        let entity = Some("entity_project".to_string());
        assert_eq!(
            state_values_at(&store, "owner", Some(30)),
            vec![(
                StateRecordKind::Current,
                Some("dana".to_string()),
                entity.clone()
            )],
            "through batch: {through_batch}"
        );
        assert_eq!(
            state_values_at(&store, "owner", Some(60)),
            vec![(StateRecordKind::Current, Some("eli".to_string()), entity)],
            "through batch: {through_batch}"
        );
    }
}

#[test]
fn a_slot_alias_rebuild_writes_the_claims_it_derives() {
    let _guard = crate::TEST_STORE_MUTEX.lock().unwrap();
    let store = store_with_derived_reviewer("alias_rebuild_derived_claims");
    store
        .append_claim(&owner_claim("claim_proj_owner", "proj", "eli", 20), None)
        .unwrap();
    store
        .add_slot_alias(
            SlotAliasInput {
                id: Some("slot_alias_proj_owner".to_string()),
                scope: scope(),
                visibility: Visibility::Private,
                policy_tags: Vec::new(),
                alias_subject: "proj".to_string(),
                alias_predicate: "owner".to_string(),
                canonical_slot_id: None,
                target_claim_id: Some("claim_owner".to_string()),
                source_claim_ids: vec!["claim_owner".to_string()],
                valid_from_ms: None,
                valid_to_ms: None,
            },
            100,
        )
        .unwrap();
    assert_eq!(projected_claim_ids_not_stored(&store), BTreeSet::new());
}

/// Denver at 10 on household/city and Lima at 20 on home/city, `correction`, and then an alias
/// of home/city to household/city at every valid time.
fn store_with_aliased_city_after(name: &str, correction: CorrectionRecord) -> EvidencedStore {
    let store = EvidencedStore::create(&temp_dir(name), 3).unwrap();
    let city = |id: &str, subject: &str, value: &str, at_ms: i64| {
        make_claim(
            &scope(),
            id,
            subject,
            "city",
            Some(value),
            at_ms,
            (ClaimKind::Fact, ClaimPolarity::Affirmative),
        )
    };
    store
        .append_claim(&city("claim_house", "household", "Denver", 10), None)
        .unwrap();
    store
        .append_claim(&city("claim_home", "home", "Lima", 20), None)
        .unwrap();
    store.add_correction(&correction).unwrap();
    store
        .add_slot_alias(
            SlotAliasInput {
                id: Some("slot_alias_home_city".to_string()),
                scope: scope(),
                visibility: Visibility::Private,
                policy_tags: Vec::new(),
                alias_subject: "home".to_string(),
                alias_predicate: "city".to_string(),
                canonical_slot_id: None,
                target_claim_id: Some("claim_house".to_string()),
                source_claim_ids: vec!["claim_house".to_string()],
                valid_from_ms: None,
                valid_to_ms: None,
            },
            100,
        )
        .unwrap();
    store
}

#[test]
fn a_slot_alias_rebuild_corrects_the_claims_on_their_aliased_slots() {
    let _guard = crate::TEST_STORE_MUTEX.lock().unwrap();
    let retract_denver =
        claim_correction(&scope(), CorrectionOperation::Retract, "claim_house", 30);
    let store = store_with_aliased_city_after("alias_rebuild_corrects_canonical", retract_denver);
    // Lima replaced Denver at 20, so the retraction of Denver at 30 does not rank above Lima.
    for at_ms in [Some(25), Some(35), None] {
        assert_eq!(
            state_values_at(&store, "city", at_ms),
            vec![(StateRecordKind::Current, Some("Lima".to_string()), None)],
            "at {at_ms:?}"
        );
    }
}

#[test]
fn an_ambiguous_rule_endpoint_names_no_entity() {
    let _guard = crate::TEST_STORE_MUTEX.lock().unwrap();
    let store = store_with_derived_reviewer("ambiguous_endpoint_entity");
    let project = |id: &str| EntityInput {
        id: Some(id.to_string()),
        scope: scope(),
        visibility: Visibility::Private,
        policy_tags: Vec::new(),
        entity_type: "project".to_string(),
        canonical_name: "project".to_string(),
        aliases: Vec::new(),
        source_claim_ids: vec!["claim_owner".to_string()],
        merge_parent_ids: Vec::new(),
        split_from_id: None,
        confidence: Some(1.0),
    };
    store.add_entity(project("entity_project_a"), None).unwrap();
    store.add_entity(project("entity_project_b"), None).unwrap();

    let rule = store
        .scan_rules(&scope(), usize::MAX, None)
        .unwrap()
        .into_iter()
        .find(|rule| rule.id == "rule_owner_reviewer")
        .unwrap();
    assert_eq!(rule.trigger_binding_status, RuleBindingStatus::Ambiguous);
    assert_eq!(
        (
            rule.trigger_subject_entity_id,
            rule.target_subject_entity_id
        ),
        (None, None)
    );
}

#[test]
fn add_rule_returns_the_rule_as_stored_when_a_claim_commits_during_its_write() {
    let _guard = crate::TEST_STORE_MUTEX.lock().unwrap();
    let store = EvidencedStore::create(&temp_dir("add_rule_returns_stored"), 3).unwrap();
    let mut owner = make_claim(
        &scope(),
        "claim_owner_elsewhere",
        "project",
        "owner",
        Some("ana"),
        10,
        (ClaimKind::Fact, ClaimPolarity::Affirmative),
    );
    owner.slot_id = Some("slot_owner_elsewhere".to_string());
    let (started, held) = std::sync::mpsc::channel();
    let (release, released) = std::sync::mpsc::channel::<()>();
    let returned = std::thread::scope(|threads| {
        let (store, owner) = (&store, &owner);
        threads.spawn(move || {
            // An open write that holds the scope lock commits a claim the rule binds to.
            store
                .with_state_mutation(&scope(), false, || {
                    let doc = claim_doc(owner, None, false).map_err(json_error)?;
                    insert_many(&store.claims, vec![doc])?;
                    started.send(()).unwrap();
                    released.recv().unwrap();
                    Ok(())
                })
                .unwrap();
        });
        held.recv().unwrap();
        let adding = threads.spawn(move || store.add_rule(make_derived_rule_inputs()).unwrap());
        std::thread::sleep(std::time::Duration::from_millis(300));
        release.send(()).unwrap();
        adding.join().unwrap()
    });

    let stored = store
        .scan_rules(&scope(), usize::MAX, None)
        .unwrap()
        .into_iter()
        .find(|rule| rule.id == returned.id)
        .unwrap();
    assert_eq!(returned, stored);
    assert_eq!(
        stored.trigger_slot_id.as_deref(),
        Some("slot_owner_elsewhere")
    );
}

/// A rule from `project`'s `trigger_predicate` to `target_subject`'s plan.
fn plan_rule(
    id: &str,
    trigger_predicate: &str,
    target_subject: &str,
    activation: RuleActivation,
) -> RuleInput {
    let mut input = make_derived_rule_inputs();
    input.id = Some(id.to_string());
    input.trigger_predicate_key = trigger_predicate.to_string();
    input.trigger_predicate = Some(trigger_predicate.to_string());
    input.target_subject_key = target_subject.to_string();
    input.target_subject = Some(target_subject.to_string());
    input.target_predicate_key = "plan".to_string();
    input.target_predicate = Some("plan".to_string());
    input.activation = activation;
    input
}

fn stored_rule(store: &MemoryStore, id: &str) -> RuleRecord {
    store
        .scan_rules(&scope(), usize::MAX, None)
        .unwrap()
        .into_iter()
        .find(|rule| rule.id == id)
        .unwrap()
}

#[test]
fn a_derivation_adopts_its_sibling_trigger_when_an_entity_joins_their_targets() {
    let _guard = crate::TEST_STORE_MUTEX.lock().unwrap();
    let budget = make_claim(
        &scope(),
        "claim_budget",
        "project",
        "budget",
        Some("10k"),
        10,
        (ClaimKind::Fact, ClaimPolarity::Affirmative),
    );
    // The budget rule derives nothing yet, so no claim names the team and one rebind runs.
    let mut projection = plan_rule(
        "rule_budget_plan",
        "budget",
        "team",
        RuleActivation::OnChange,
    );
    projection.action = RuleAction::MarkUnsupported;
    let derivation = plan_rule(
        "rule_funding_plan",
        "funding",
        "my_team",
        RuleActivation::OnChange,
    );
    let team = EntityInput {
        id: Some("entity_team".to_string()),
        scope: scope(),
        visibility: Visibility::Private,
        policy_tags: Vec::new(),
        entity_type: "team".to_string(),
        canonical_name: "team".to_string(),
        aliases: vec!["my_team".to_string()],
        source_claim_ids: vec!["claim_budget".to_string()],
        merge_parent_ids: Vec::new(),
        split_from_id: None,
        confidence: Some(1.0),
    };
    for entity_first in [true, false] {
        let store = EvidencedStore::create(&temp_dir("sibling_trigger_entity"), 3).unwrap();
        store.append_claim(&budget, None).unwrap();
        store.add_rule(projection.clone()).unwrap();
        if entity_first {
            store.add_entity(team.clone(), None).unwrap();
            store.add_rule(derivation.clone()).unwrap();
        } else {
            store.add_rule(derivation.clone()).unwrap();
            store.add_entity(team.clone(), None).unwrap();
        }
        let budget_slot = stored_rule(&store, "rule_budget_plan").trigger_slot_id;
        assert!(budget_slot.is_some());
        let trigger = stored_rule(&store, "rule_funding_plan").trigger_slot_id;
        assert_eq!(trigger, budget_slot, "entity first: {entity_first}");
    }
}

#[test]
fn a_claim_on_a_later_slot_alias_rebinds_the_rules_the_alias_reaches() {
    let _guard = crate::TEST_STORE_MUTEX.lock().unwrap();
    let early = make_claim(
        &scope(),
        "claim_org_budget",
        "my_org",
        "budget",
        Some("10k"),
        50,
        (ClaimKind::Fact, ClaimPolarity::Affirmative),
    );
    let evidence = make_claim(
        &scope(),
        "claim_alias_evidence",
        "schema",
        "equivalence",
        Some("my_org budget = project budget"),
        5,
        (ClaimKind::Fact, ClaimPolarity::Affirmative),
    );
    for claim_first in [true, false] {
        let store = EvidencedStore::create(&temp_dir("sibling_trigger_alias"), 3).unwrap();
        store.append_claim(&evidence, None).unwrap();
        let projection = store
            .add_rule(plan_rule(
                "rule_budget_plan",
                "budget",
                "team",
                RuleActivation::ContinuousProjection,
            ))
            .unwrap();
        store
            .add_slot_alias(
                SlotAliasInput {
                    id: Some("slot_alias_org_budget".to_string()),
                    scope: scope(),
                    visibility: Visibility::Private,
                    policy_tags: Vec::new(),
                    alias_subject: "my_org".to_string(),
                    alias_predicate: "budget".to_string(),
                    canonical_slot_id: projection.trigger_slot_id.clone(),
                    target_claim_id: None,
                    source_claim_ids: vec![evidence.id.clone()],
                    valid_from_ms: Some(100),
                    valid_to_ms: None,
                },
                100,
            )
            .unwrap();
        let derivation = plan_rule(
            "rule_funding_plan",
            "funding",
            "team",
            RuleActivation::OnChange,
        );
        if claim_first {
            store.append_claim(&early, None).unwrap();
            store.add_rule(derivation).unwrap();
        } else {
            store.add_rule(derivation).unwrap();
            store.append_claim(&early, None).unwrap();
        }
        assert_eq!(
            stored_rule(&store, "rule_funding_plan").trigger_slot_id,
            projection.trigger_slot_id,
            "claim first: {claim_first}"
        );
    }
}

/// An entity named `name` whose source claim is `source_claim_id`.
fn plan_entity(id: &str, name: &str, aliases: &[&str], source_claim_id: &str) -> EntityInput {
    EntityInput {
        id: Some(id.to_string()),
        scope: scope(),
        visibility: Visibility::Private,
        policy_tags: Vec::new(),
        entity_type: "team".to_string(),
        canonical_name: name.to_string(),
        aliases: aliases.iter().map(|alias| alias.to_string()).collect(),
        source_claim_ids: vec![source_claim_id.to_string()],
        merge_parent_ids: Vec::new(),
        split_from_id: None,
        confidence: Some(1.0),
    }
}

/// A project claim of `predicate` at 10.
fn project_claim(id: &str, predicate: &str, value: &str) -> ClaimRecord {
    make_claim(
        &scope(),
        id,
        "project",
        predicate,
        Some(value),
        10,
        (ClaimKind::Fact, ClaimPolarity::Affirmative),
    )
}

#[test]
fn a_derivation_adopts_its_sibling_trigger_when_another_sibling_leaves_their_target() {
    let _guard = crate::TEST_STORE_MUTEX.lock().unwrap();
    let store = EvidencedStore::create(&temp_dir("sibling_leaves_target"), 3).unwrap();
    store
        .append_claim(&project_claim("claim_budget", "budget", "10k"), None)
        .unwrap();
    store
        .append_claim(&project_claim("claim_headcount", "headcount", "5"), None)
        .unwrap();
    store
        .add_entity(
            plan_entity("entity_team", "team", &["my_team"], "claim_budget"),
            None,
        )
        .unwrap();
    for (id, trigger, target) in [
        ("rule_budget_plan", "budget", "team"),
        ("rule_headcount_plan", "headcount", "my_team"),
    ] {
        let mut mark = plan_rule(id, trigger, target, RuleActivation::OnChange);
        mark.action = RuleAction::MarkUnsupported;
        store.add_rule(mark).unwrap();
    }
    store
        .add_rule(plan_rule(
            "rule_funding_plan",
            "funding",
            "team",
            RuleActivation::OnChange,
        ))
        .unwrap();
    let budget_slot = stored_rule(&store, "rule_budget_plan").trigger_slot_id;
    assert_ne!(
        stored_rule(&store, "rule_funding_plan").trigger_slot_id,
        budget_slot
    );

    // A second entity named "my_team" makes the headcount rule's target ambiguous.
    store
        .add_entity(
            plan_entity("entity_other", "my_team", &[], "claim_headcount"),
            None,
        )
        .unwrap();

    assert_eq!(
        stored_rule(&store, "rule_headcount_plan").target_slot_id,
        None
    );
    assert_eq!(
        stored_rule(&store, "rule_funding_plan").trigger_slot_id,
        budget_slot
    );
}

#[test]
fn a_stored_derivation_adopts_the_trigger_of_a_sibling_rule_added_later() {
    let _guard = crate::TEST_STORE_MUTEX.lock().unwrap();
    let mut mark = plan_rule(
        "rule_budget_plan",
        "budget",
        "team",
        RuleActivation::OnChange,
    );
    mark.action = RuleAction::MarkUnsupported;
    let mut mismatches = Vec::new();
    for batch in [false, true] {
        let store = EvidencedStore::create(&temp_dir("sibling_added_later"), 3).unwrap();
        store
            .append_claim(&project_claim("claim_budget", "budget", "10k"), None)
            .unwrap();
        store
            .add_rule(plan_rule(
                "rule_funding_plan",
                "funding",
                "team",
                RuleActivation::OnChange,
            ))
            .unwrap();
        if batch {
            store
                .apply_state_mutation_batch(StateMutationBatch {
                    extraction_job: None,
                    scope: scope(),
                    transaction_time_ms: 40,
                    propagation_seed: "sibling-added-later".to_string(),
                    max_rule_hops: 8,
                    claims: Vec::new(),
                    entities: Vec::new(),
                    rules: vec![mark.clone()],
                    slot_aliases: Vec::new(),
                    corrections: Vec::new(),
                })
                .unwrap();
        } else {
            store.add_rule(mark.clone()).unwrap();
        }
        let budget_slot = stored_rule(&store, "rule_budget_plan").trigger_slot_id;
        let trigger = stored_rule(&store, "rule_funding_plan").trigger_slot_id;
        if trigger != budget_slot {
            mismatches.push((batch, trigger, budget_slot));
        }
    }
    assert_eq!(mismatches, Vec::new());
}
