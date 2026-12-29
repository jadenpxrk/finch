use super::*;

#[test]
fn extractor_rules_bind_to_same_response_claim_slots() {
    let claim = |id: &str, subject: &str, predicate: &str| ExtractorClaim {
        id: Some(id.to_string()),
        text: format!("{subject} {predicate}"),
        activation: Some("active".to_string()),
        subject: Some(subject.to_string()),
        predicate: Some(predicate.to_string()),
        slot_id: None,
        object_value: Some("value".to_string()),
        claim_kind: Some("fact".to_string()),
        cardinality: None,
        polarity: Some("affirmative".to_string()),
        derived: Some(false),
        source_event_ids: vec!["event".to_string()],
        source_rule_ids: Vec::new(),
        valid_from_ms: Some(1),
        valid_to_ms: None,
        confidence: Some(1.0),
    };
    let mut parsed = ExtractorResponse {
        entities: Vec::new(),
        claims: vec![
            claim("owner_claim", "projet", "proprietaire"),
            claim("reviewer_claim", "projet", "responsable de revue"),
        ],
        rules: vec![ExtractorRule {
            id: Some("rule".to_string()),
            trigger_claim_id: Some("owner_claim".to_string()),
            trigger_subject: "wrong trigger".to_string(),
            trigger_predicate: "wrong trigger predicate".to_string(),
            trigger_slot_id: None,
            target_subject: "wrong target".to_string(),
            target_predicate: "wrong target predicate".to_string(),
            target_slot_id: None,
            target_claim_id: Some("reviewer_claim".to_string()),
            target_match: Some("exact_slot".to_string()),
            activation: Some("continuous_projection".to_string()),
            action: Some("derive_value".to_string()),
            value_template: Some("{value}".to_string()),
            value: None,
            source_event_ids: vec!["event".to_string()],
            valid_from_ms: Some(1),
            confidence: Some(1.0),
        }],
        slot_aliases: Vec::new(),
        corrections: Vec::new(),
    };

    normalize_extractor_local_rule_slots(&mut parsed);

    assert_eq!(parsed.rules[0].trigger_subject, "projet");
    assert_eq!(parsed.rules[0].trigger_predicate, "proprietaire");
    assert_eq!(parsed.rules[0].target_subject, "projet");
    assert_eq!(parsed.rules[0].target_predicate, "responsable de revue");
}

#[test]
fn extractor_rule_bindings_require_real_multilingual_claim_or_slot_anchors() {
    let root = temp_dir("verified_rule_bindings");
    let store = crate::util::create_memory_store(&root, 3).unwrap();
    let case = BenchCase {
        benchmark: BenchmarkKind::Memora.as_str().to_string(),
        case_id: "binding-case".to_string(),
        memory_stream_id: "binding-stream".to_string(),
        checkpoint_sequence: 0,
        task_type: String::new(),
        question: "誰がレビューしますか？".to_string(),
        answer: None,
        question_time_ms: Some(20),
        events: vec![BenchEvent {
            event_id: "event".to_string(),
            session_id: "session".to_string(),
            actor: "user".to_string(),
            text: "La réviseuse suit la propriétaire.".to_string(),
            event_time_ms: Some(10),
            metadata: Value::Null,
        }],
        gold_event_ids: Vec::new(),
        required_exact_tokens: Vec::new(),
        positive_evidence_terms: Vec::new(),
        negative_evidence_terms: Vec::new(),
        eval_questions: Vec::new(),
        metadata: Value::Null,
    };
    let claim = |id: &str, predicate: &str| ExtractorClaim {
        id: Some(id.to_string()),
        text: format!("projet {predicate}"),
        activation: Some("active".to_string()),
        subject: Some("projet".to_string()),
        predicate: Some(predicate.to_string()),
        slot_id: None,
        object_value: Some("ミナ".to_string()),
        claim_kind: Some("fact".to_string()),
        cardinality: None,
        polarity: Some("affirmative".to_string()),
        derived: Some(false),
        source_event_ids: vec!["event".to_string()],
        source_rule_ids: Vec::new(),
        valid_from_ms: Some(10),
        valid_to_ms: None,
        confidence: Some(1.0),
    };
    let rule = |id: &str, target_claim_id: Option<&str>| ExtractorRule {
        id: Some(id.to_string()),
        trigger_claim_id: Some("owner".to_string()),
        trigger_subject: "drifted trigger".to_string(),
        trigger_predicate: "drifted trigger field".to_string(),
        trigger_slot_id: None,
        target_subject: "drifted target".to_string(),
        target_predicate: "drifted target field".to_string(),
        target_slot_id: None,
        target_claim_id: target_claim_id.map(str::to_string),
        target_match: Some("exact_slot".to_string()),
        activation: Some("continuous_projection".to_string()),
        action: Some("derive_value".to_string()),
        value_template: Some("{value}".to_string()),
        value: None,
        source_event_ids: vec!["event".to_string()],
        valid_from_ms: Some(10),
        confidence: Some(1.0),
    };
    let mut invalid_generic_derivation = rule("invalid-generic", Some("reviewer"));
    invalid_generic_derivation.target_match = Some("any_active_slot_for_subject".to_string());
    let mut self_rule = rule("self-rule", Some("owner"));
    self_rule.target_subject = self_rule.trigger_subject.clone();
    self_rule.target_predicate = self_rule.trigger_predicate.clone();
    let shared_anchor_rule = rule("shared-anchor", Some("owner"));
    let conflicting_rule = rule("conflicting-value", Some("other"));
    let mut other = claim("other", "approbatrice");
    other.object_value = Some("ユキ".to_string());
    let mut parsed = ExtractorResponse {
        entities: Vec::new(),
        claims: vec![
            claim("owner", "propriétaire"),
            claim("reviewer", "réviseuse"),
            other,
        ],
        rules: vec![
            rule("verified", Some("reviewer")),
            rule("unverified", None),
            invalid_generic_derivation,
            self_rule,
            shared_anchor_rule,
            conflicting_rule,
        ],
        slot_aliases: Vec::new(),
        corrections: Vec::new(),
    };

    let dropped = retain_durable_rule_bindings(&store, &case, &mut parsed).unwrap();
    normalize_extractor_local_rule_slots(&mut parsed);

    assert_eq!(parsed.rules.len(), 5);
    assert_eq!(parsed.rules[0].trigger_predicate, "propriétaire");
    assert_eq!(parsed.rules[0].target_predicate, "réviseuse");
    assert_eq!(parsed.rules[1].target_claim_id, None);
    assert_eq!(parsed.rules[1].target_slot_id, None);
    assert_eq!(parsed.rules[2].target_match.as_deref(), Some("exact_slot"));
    assert_eq!(parsed.rules[2].target_predicate, "réviseuse");
    assert_eq!(parsed.rules[3].trigger_claim_id, None);
    assert_eq!(parsed.rules[3].target_claim_id, None);
    assert_eq!(parsed.rules[3].trigger_predicate, "drifted trigger field");
    assert_eq!(parsed.rules[3].target_predicate, "drifted target field");
    assert_eq!(parsed.rules[4].action.as_deref(), Some("mark_unsupported"));
    assert_eq!(parsed.rules[4].activation.as_deref(), Some("on_change"));
    assert_eq!(parsed.rules[4].target_match.as_deref(), Some("exact_slot"));
    assert_eq!(parsed.rules[4].value_template, None);
    assert_eq!(dropped.len(), 1);
    assert!(dropped
        .iter()
        .any(|(_, _, reason)| *reason == "same_claim_trigger_target"));
    let _ = fs::remove_dir_all(root);
}

#[test]
fn extractor_keeps_fixed_rule_values_when_endpoint_values_differ() {
    let root = temp_dir("fixed_rule_value_with_distinct_endpoint_values");
    let store = crate::util::create_memory_store(&root, 3).unwrap();
    let case = BenchCase {
        benchmark: BenchmarkKind::Memora.as_str().to_string(),
        case_id: "binding-case".to_string(),
        memory_stream_id: "binding-stream".to_string(),
        checkpoint_sequence: 0,
        task_type: String::new(),
        question: "次の状態は何ですか？".to_string(),
        answer: None,
        question_time_ms: Some(20),
        events: vec![BenchEvent {
            event_id: "evento".to_string(),
            session_id: "sesion".to_string(),
            actor: "user".to_string(),
            text: "La transición fija un resultado explícito.".to_string(),
            event_time_ms: Some(10),
            metadata: Value::Null,
        }],
        gold_event_ids: Vec::new(),
        required_exact_tokens: Vec::new(),
        positive_evidence_terms: Vec::new(),
        negative_evidence_terms: Vec::new(),
        eval_questions: Vec::new(),
        metadata: Value::Null,
    };
    let claim = |id: &str, predicate: &str, value: &str| ExtractorClaim {
        id: Some(id.to_string()),
        text: format!("proyecto {predicate} {value}"),
        activation: Some("active".to_string()),
        subject: Some("proyecto".to_string()),
        predicate: Some(predicate.to_string()),
        slot_id: None,
        object_value: Some(value.to_string()),
        claim_kind: Some("fact".to_string()),
        cardinality: None,
        polarity: Some("affirmative".to_string()),
        derived: Some(false),
        source_event_ids: vec!["evento".to_string()],
        source_rule_ids: Vec::new(),
        valid_from_ms: Some(10),
        valid_to_ms: None,
        confidence: Some(1.0),
    };
    let mut parsed = ExtractorResponse {
        entities: Vec::new(),
        claims: vec![
            claim("origen", "estado de origen", "azul"),
            claim("destino", "estado de destino", "verde"),
        ],
        rules: vec![ExtractorRule {
            id: Some("regla".to_string()),
            trigger_claim_id: Some("origen".to_string()),
            trigger_subject: "proyecto".to_string(),
            trigger_predicate: "estado de origen".to_string(),
            trigger_slot_id: None,
            target_subject: "proyecto".to_string(),
            target_predicate: "estado de destino".to_string(),
            target_slot_id: None,
            target_claim_id: Some("destino".to_string()),
            target_match: Some("exact_slot".to_string()),
            activation: Some("continuous_projection".to_string()),
            action: Some("derive_value".to_string()),
            value_template: Some("{value}".to_string()),
            value: Some("rojo".to_string()),
            source_event_ids: vec!["evento".to_string()],
            valid_from_ms: Some(10),
            confidence: Some(1.0),
        }],
        slot_aliases: Vec::new(),
        corrections: Vec::new(),
    };

    let dropped = retain_durable_rule_bindings(&store, &case, &mut parsed).unwrap();

    assert!(dropped.is_empty());
    assert_eq!(parsed.rules.len(), 1);
    assert_eq!(parsed.rules[0].action.as_deref(), Some("derive_value"));
    assert_eq!(
        parsed.rules[0].activation.as_deref(),
        Some("continuous_projection")
    );
    assert_eq!(parsed.rules[0].value.as_deref(), Some("rojo"));
    let _ = fs::remove_dir_all(root);
}

#[test]
fn preserved_unknown_mapping_fails_closed_only_after_a_real_change() {
    let root = temp_dir("unknown_mapping_lifecycle");
    let store = crate::util::create_memory_store(&root, 3).unwrap();
    let case = BenchCase {
        benchmark: BenchmarkKind::Memora.as_str().to_string(),
        case_id: "binding-case".to_string(),
        memory_stream_id: "binding-stream".to_string(),
        checkpoint_sequence: 0,
        task_type: String::new(),
        question: "現在の担当者は誰ですか？".to_string(),
        answer: None,
        question_time_ms: Some(40),
        events: vec![BenchEvent {
            event_id: "evento_regla".to_string(),
            session_id: "sesion".to_string(),
            actor: "user".to_string(),
            text: "La persona responsable depende de la fase del proyecto.".to_string(),
            event_time_ms: Some(10),
            metadata: Value::Null,
        }],
        gold_event_ids: Vec::new(),
        required_exact_tokens: Vec::new(),
        positive_evidence_terms: Vec::new(),
        negative_evidence_terms: Vec::new(),
        eval_questions: Vec::new(),
        metadata: Value::Null,
    };
    let extracted_claim = |id: &str, predicate: &str, value: &str| ExtractorClaim {
        id: Some(id.to_string()),
        text: format!("proyecto {predicate} {value}"),
        activation: Some("active".to_string()),
        subject: Some("proyecto".to_string()),
        predicate: Some(predicate.to_string()),
        slot_id: None,
        object_value: Some(value.to_string()),
        claim_kind: Some("fact".to_string()),
        cardinality: None,
        polarity: Some("affirmative".to_string()),
        derived: Some(false),
        source_event_ids: vec!["evento_regla".to_string()],
        source_rule_ids: Vec::new(),
        valid_from_ms: Some(10),
        valid_to_ms: None,
        confidence: Some(1.0),
    };
    let mut parsed = ExtractorResponse {
        entities: Vec::new(),
        claims: vec![
            extracted_claim("fase", "fase", "初期"),
            extracted_claim("responsable", "responsable", "Ana"),
        ],
        rules: vec![ExtractorRule {
            id: Some("regla_dependencia".to_string()),
            trigger_claim_id: Some("fase".to_string()),
            trigger_subject: "proyecto".to_string(),
            trigger_predicate: "fase".to_string(),
            trigger_slot_id: None,
            target_subject: "proyecto".to_string(),
            target_predicate: "responsable".to_string(),
            target_slot_id: None,
            target_claim_id: Some("responsable".to_string()),
            target_match: Some("exact_slot".to_string()),
            activation: Some("continuous_projection".to_string()),
            action: Some("derive_value".to_string()),
            value_template: Some("{value}".to_string()),
            value: None,
            source_event_ids: vec!["evento_regla".to_string()],
            valid_from_ms: Some(10),
            confidence: Some(1.0),
        }],
        slot_aliases: Vec::new(),
        corrections: Vec::new(),
    };

    let dropped = retain_durable_rule_bindings(&store, &case, &mut parsed).unwrap();
    normalize_extractor_local_rule_slots(&mut parsed);
    assert!(dropped.is_empty());
    let transformed = &parsed.rules[0];
    assert_eq!(transformed.activation.as_deref(), Some("on_change"));
    assert_eq!(transformed.action.as_deref(), Some("mark_unsupported"));

    let scope = scope_for_case(&case);
    let ingest = |id: &str, text: &str, at_ms: i64| {
        store
            .ingest_episode(
                finch_memory::EpisodeInput {
                    id: Some(id.to_string()),
                    scope: scope.clone(),
                    visibility: Visibility::Private,
                    policy_tags: Vec::new(),
                    source_kind: SourceKind::UserMessage,
                    actor: ActorKind::User,
                    sequence_no: at_ms,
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
                &ChunkOptions::default(),
            )
            .unwrap()
    };
    let initial_evidence = ingest(
        "episode_inicial",
        "La fase es 初期 y la responsable es Ana.",
        10,
    );
    let changed_evidence = ingest("episode_cambio", "La fase ahora es 次.", 20);
    let restored_evidence = ingest("episode_restaurado", "La responsable es Bea.", 30);
    let claim =
        |id: &str, predicate: &str, value: &str, at_ms: i64, span_id: &str, episode_id: &str| {
            finch_memory::ClaimRecord {
                id: id.to_string(),
                scope: scope.clone(),
                status: MemoryStatus::Active,
                visibility: Visibility::Private,
                policy_tags: Vec::new(),
                claim_text: format!("proyecto {predicate} {value}"),
                subject: Some("proyecto".to_string()),
                predicate: Some(predicate.to_string()),
                object_value: Some(value.to_string()),
                subject_entity_id: None,
                slot_id: None,
                slot_facet: None,
                claim_kind: ClaimKind::Fact,
                cardinality: None,
                polarity: ClaimPolarity::Affirmative,
                source_span_ids: vec![span_id.to_string()],
                source_episode_ids: vec![episode_id.to_string()],
                source_sequence_no: None,
                asserted_by: "user".to_string(),
                extractor_version: None,
                confidence: Some(1.0),
                observed_at_ms: at_ms,
                valid_from_ms: Some(at_ms),
                valid_to_ms: None,
                correction_ids: Vec::new(),
            }
        };
    let initial_span_id = initial_evidence.spans[0].id.as_str();
    let initial_episode_id = initial_evidence.episode.id.as_str();
    let initial = store
        .apply_state_mutation_batch(StateMutationBatch {
            extraction_job: None,
            scope: scope.clone(),
            transaction_time_ms: 10,
            propagation_seed: "initial".to_string(),
            max_rule_hops: 3,
            claims: vec![
                claim(
                    "fase_inicial",
                    "fase",
                    "初期",
                    10,
                    initial_span_id,
                    initial_episode_id,
                ),
                claim(
                    "responsable_inicial",
                    "responsable",
                    "Ana",
                    10,
                    initial_span_id,
                    initial_episode_id,
                ),
            ],
            entities: Vec::new(),
            rules: vec![finch_memory::RuleInput {
                id: transformed.id.clone(),
                scope: scope.clone(),
                status: MemoryStatus::Active,
                visibility: Visibility::Private,
                policy_tags: Vec::new(),
                trigger_subject_key: canonical_slot_part(&transformed.trigger_subject),
                trigger_predicate_key: canonical_slot_part(&transformed.trigger_predicate),
                target_subject_key: canonical_slot_part(&transformed.target_subject),
                target_predicate_key: canonical_slot_part(&transformed.target_predicate),
                trigger_slot_id: None,
                target_slot_id: None,
                trigger_subject: Some(transformed.trigger_subject.clone()),
                trigger_predicate: Some(transformed.trigger_predicate.clone()),
                target_subject: Some(transformed.target_subject.clone()),
                target_predicate: Some(transformed.target_predicate.clone()),
                target_match: finch_memory::RuleTargetMatch::ExactSlot,
                activation: finch_memory::RuleActivation::OnChange,
                action: RuleAction::MarkUnsupported,
                value_template: None,
                value: None,
                source_span_ids: vec![initial_span_id.to_string()],
                source_episode_ids: vec![initial_episode_id.to_string()],
                valid_from_ms: Some(10),
                valid_to_ms: None,
                confidence: Some(1.0),
            }],
            slot_aliases: Vec::new(),
            corrections: Vec::new(),
        })
        .unwrap();
    assert!(initial.derived_claims.is_empty());
    let target_slot_id = initial.rules[0].target_slot_id.clone().unwrap();

    let changed = store
        .apply_state_mutation_batch(StateMutationBatch {
            extraction_job: None,
            scope: scope.clone(),
            transaction_time_ms: 20,
            propagation_seed: "changed".to_string(),
            max_rule_hops: 3,
            claims: vec![claim(
                "fase_nueva",
                "fase",
                "次",
                20,
                &changed_evidence.spans[0].id,
                &changed_evidence.episode.id,
            )],
            entities: Vec::new(),
            rules: Vec::new(),
            slot_aliases: Vec::new(),
            corrections: Vec::new(),
        })
        .unwrap();
    assert_eq!(changed.derived_claims.len(), 1);
    assert_eq!(
        changed.derived_claims[0].slot_id.as_ref(),
        Some(&target_slot_id)
    );
    assert_eq!(changed.derived_claims[0].polarity, ClaimPolarity::Uncertain);
    let unsupported = store
        .project_answer_ready_state(
            &scope,
            &AnswerReadyStateRequest {
                projection_seed: "unsupported",
                query_text: "現在の担当者は誰ですか？",
                selections: &StateReadSelection::answer_targets(std::slice::from_ref(
                    &target_slot_id,
                )),
                claim_limit: 100,
                temporal: BiTemporalQuery::valid_at(20),
                ..Default::default()
            },
        )
        .unwrap();
    assert_eq!(
        unsupported.resolved_answer_slots()[0].support_state,
        finch_memory::AnswerSupportState::Unsupported
    );

    store
        .apply_state_mutation_batch(StateMutationBatch {
            extraction_job: None,
            scope: scope.clone(),
            transaction_time_ms: 30,
            propagation_seed: "restored".to_string(),
            max_rule_hops: 3,
            claims: vec![claim(
                "responsable_nueva",
                "responsable",
                "Bea",
                30,
                &restored_evidence.spans[0].id,
                &restored_evidence.episode.id,
            )],
            entities: Vec::new(),
            rules: Vec::new(),
            slot_aliases: Vec::new(),
            corrections: Vec::new(),
        })
        .unwrap();
    let restored = store
        .project_answer_ready_state(
            &scope,
            &AnswerReadyStateRequest {
                projection_seed: "restored",
                query_text: "現在の担当者は誰ですか？",
                selections: &StateReadSelection::answer_targets(&[target_slot_id]),
                claim_limit: 100,
                temporal: BiTemporalQuery::valid_at(30),
                ..Default::default()
            },
        )
        .unwrap();
    let resolved = restored.resolved_answer_slots();
    assert_eq!(
        resolved[0].support_state,
        finch_memory::AnswerSupportState::Supported
    );
    assert_eq!(resolved[0].current_value.as_deref(), Some("Bea"));
    let _ = fs::remove_dir_all(root);
}

#[test]
fn extractor_preserves_distinct_canonical_slots_when_a_claim_anchor_is_reused() {
    let root = temp_dir("distinct_slot_bindings_with_reused_claim_anchor");
    let store = crate::util::create_memory_store(&root, 3).unwrap();
    let case = BenchCase {
        benchmark: BenchmarkKind::Memora.as_str().to_string(),
        case_id: "binding-case".to_string(),
        memory_stream_id: "binding-stream".to_string(),
        checkpoint_sequence: 0,
        task_type: String::new(),
        question: "誰がレビューしますか？".to_string(),
        answer: None,
        question_time_ms: Some(20),
        events: vec![BenchEvent {
            event_id: "event".to_string(),
            session_id: "session".to_string(),
            actor: "user".to_string(),
            text: "La réviseuse suit la propriétaire.".to_string(),
            event_time_ms: Some(10),
            metadata: Value::Null,
        }],
        gold_event_ids: Vec::new(),
        required_exact_tokens: Vec::new(),
        positive_evidence_terms: Vec::new(),
        negative_evidence_terms: Vec::new(),
        eval_questions: Vec::new(),
        metadata: Value::Null,
    };
    let scope = scope_for_case(&case);
    for (id, predicate, value) in [
        ("owner", "propriétaire", "Mina"),
        ("reviewer", "réviseuse", "Mina"),
    ] {
        store
            .add_manual_claim(
                ManualClaimInput {
                    id: Some(id.to_string()),
                    scope: scope.clone(),
                    visibility: Visibility::Private,
                    policy_tags: Vec::new(),
                    claim_text: format!("projet {predicate} {value}"),
                    subject: Some("projet".to_string()),
                    predicate: Some(predicate.to_string()),
                    object_value: Some(value.to_string()),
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
    }
    let slots = store.scan_slots(&scope, 10, Some(20)).unwrap();
    let slot_id = |predicate: &str| {
        slots
            .iter()
            .find(|slot| slot.predicate_key == canonical_slot_part(predicate))
            .unwrap()
            .slot_key
            .clone()
    };
    let trigger_slot_id = slot_id("propriétaire");
    let target_slot_id = slot_id("réviseuse");
    let mut parsed = ExtractorResponse {
        entities: Vec::new(),
        claims: vec![ExtractorClaim {
            id: Some("reused-anchor".to_string()),
            text: "La propriétaire détermine la réviseuse.".to_string(),
            activation: Some("active".to_string()),
            subject: Some("projet".to_string()),
            predicate: Some("propriétaire".to_string()),
            slot_id: Some(trigger_slot_id.clone()),
            object_value: Some("Mina".to_string()),
            claim_kind: Some("fact".to_string()),
            cardinality: None,
            polarity: Some("affirmative".to_string()),
            derived: Some(false),
            source_event_ids: vec!["event".to_string()],
            source_rule_ids: Vec::new(),
            valid_from_ms: Some(10),
            valid_to_ms: None,
            confidence: Some(1.0),
        }],
        rules: vec![ExtractorRule {
            id: Some("rule".to_string()),
            trigger_claim_id: Some("reused-anchor".to_string()),
            trigger_subject: "projet".to_string(),
            trigger_predicate: "champ".to_string(),
            trigger_slot_id: Some(trigger_slot_id.clone()),
            target_subject: "projet".to_string(),
            target_predicate: "champ".to_string(),
            target_slot_id: Some(target_slot_id.clone()),
            target_claim_id: Some("reused-anchor".to_string()),
            target_match: Some("exact_slot".to_string()),
            activation: Some("continuous_projection".to_string()),
            action: Some("derive_value".to_string()),
            value_template: Some("{value}".to_string()),
            value: None,
            source_event_ids: vec!["event".to_string()],
            valid_from_ms: Some(10),
            confidence: Some(1.0),
        }],
        slot_aliases: Vec::new(),
        corrections: Vec::new(),
    };

    let dropped = retain_durable_rule_bindings(&store, &case, &mut parsed).unwrap();

    assert!(dropped.is_empty());
    assert_eq!(parsed.rules.len(), 1);
    assert_eq!(parsed.rules[0].trigger_claim_id, None);
    assert_eq!(parsed.rules[0].target_claim_id, None);
    assert_eq!(
        parsed.rules[0].trigger_slot_id.as_deref(),
        Some(trigger_slot_id.as_str())
    );
    assert_eq!(
        parsed.rules[0].target_slot_id.as_deref(),
        Some(target_slot_id.as_str())
    );
    let _ = fs::remove_dir_all(root);
}

#[test]
fn extractor_rules_are_written_to_memory_rule_store() {
    let _guard = BENCH_TEST_MUTEX.lock().unwrap();
    let root = temp_dir("extractor_rule_store_write");
    let cache_dir = root.join("caches").join("extractor");
    fs::create_dir_all(&cache_dir).unwrap();
    let store_dir = root.join("store");

    let config = BenchmarkRunConfig {
        benchmark: BenchmarkKind::Memora,
        input_path: root.join("ignored"),
        work_dir: store_dir.clone(),
        output_path: root.join("ignored.jsonl"),
        budgets: vec![128],
        k: 5,
        scan_limit: 32,
        embedding_dim: 3,
        embedding_cache_path: None,
        embedding_overlay_cache_path: None,
        write_policy: "raw-only".to_string(),
        rerank_command: None,
        rerank_cache_dir: None,
        query_expander_command: None,
        query_expander_cache_dir: None,
        retrieval_gap_command: None,
        retrieval_gap_cache_dir: None,
        hypothetical_answer_command: None,
        hypothetical_answer_cache_dir: None,
        source_rerank_command: None,
        source_rerank_cache_dir: None,
        state_selector_command: None,
        extractor_command: Some(r#"cat >/dev/null; printf '{"claims":[{"id":"claim_owner","text":"The project owner is Dana.","subject":"project","predicate":"Owner","object_value":"Dana","claim_kind":"fact","polarity":"affirmative","source_event_ids":["1:0"],"confidence":1.0},{"id":"claim_reviewer_slot","text":"The reviewer slot is defined by the rule.","activation":"conditional","subject":"project","predicate":"reviewer","object_value":null,"claim_kind":"constraint","polarity":"uncertain","source_event_ids":["1:0"],"confidence":1.0}],"rules":[{"id":"rule_owner_reviewer","trigger_claim_id":"claim_owner","trigger_subject":" project ","trigger_predicate":" owner ","target_subject":"project","target_predicate":"reviewer","target_claim_id":"claim_reviewer_slot","action":"derive_value","value_template":"{value}","source_event_ids":["1:0"],"valid_from_ms":0,"confidence":1.0}],"corrections":[]}'"#.to_string()),
        extractor_cache_dir: Some(cache_dir),
        lifecycle_repair: false,
        lifecycle_repair_command: None,
        limit: None,
    };
    let embeddings = EmbeddingLookup::load(&config).unwrap();
    let event = BenchEvent {
        event_id: "1:0".to_string(),
        session_id: "s1".to_string(),
        actor: "user".to_string(),
        text: "The project owner is Dana.\nThe reviewer follows owner.".to_string(),
        event_time_ms: Some(10),
        metadata: Value::Null,
    };
    let case = BenchCase {
        benchmark: BenchmarkKind::Memora.as_str().to_string(),
        case_id: "case-rule-store".to_string(),
        memory_stream_id: "case-rule-store".to_string(),
        checkpoint_sequence: 0,
        task_type: "remembering".to_string(),
        question: "Who is the reviewer?".to_string(),
        answer: None,
        question_time_ms: Some(20),
        events: vec![event],
        gold_event_ids: Vec::new(),
        required_exact_tokens: Vec::new(),
        positive_evidence_terms: Vec::new(),
        negative_evidence_terms: Vec::new(),
        eval_questions: Vec::new(),
        metadata: Value::Null,
    };
    let store =
        crate::util::create_memory_store(&store_dir.join(safe_id(&case.case_id)), 3).unwrap();
    let ingest = ingest_case(&store, &case, &embeddings).unwrap();
    let rows = apply_extractor(&store, &case, &config, &ingest).unwrap();

    let rule_row = rows
        .iter()
        .find(|row| row["external_record_id"] == "rule_owner_reviewer")
        .unwrap();

    let expected_span_ids = ingest
        .span_ids_by_event_id
        .get("1:0")
        .cloned()
        .unwrap_or_default();
    let rules = store
        .rules_for_trigger_slot(
            &crate::util::scope_for_case(&case),
            " project ",
            " owner ",
            10,
            None,
        )
        .unwrap();
    assert_eq!(rules.len(), 1);
    assert_eq!(rule_row["generated_record_id"], rules[0].id);
    assert_eq!(rules[0].action, RuleAction::DeriveValue);
    assert_eq!(rules[0].trigger_subject_key, "project");
    assert_eq!(rules[0].trigger_predicate_key, "owner");
    assert_eq!(
        rule_row["trigger_binding_status"],
        serde_json::json!(finch_memory::RuleBindingStatus::Bound)
    );
    assert_eq!(
        rule_row["target_binding_status"],
        serde_json::json!(finch_memory::RuleBindingStatus::Bound)
    );
    let expected_episode = format!("ep_{}", crate::safe_id("1:0"));
    assert_eq!(rules[0].source_span_ids, expected_span_ids);
    assert!(rules[0].source_episode_ids.contains(&expected_episode));

    let _ = std::fs::remove_dir_all(root);
}

#[test]
fn extractor_drops_claims_and_rules_without_source_events() {
    let _guard = BENCH_TEST_MUTEX.lock().unwrap();
    let root = temp_dir("extractor_empty_source_events");
    let cache_dir = root.join("caches").join("extractor");
    fs::create_dir_all(&cache_dir).unwrap();
    let store_dir = root.join("store");

    let config = BenchmarkRunConfig {
        benchmark: BenchmarkKind::Memora,
        input_path: root.join("ignored"),
        work_dir: store_dir.clone(),
        output_path: root.join("ignored.jsonl"),
        budgets: vec![128],
        k: 5,
        scan_limit: 32,
        embedding_dim: 3,
        embedding_cache_path: None,
        embedding_overlay_cache_path: None,
        write_policy: "raw-only".to_string(),
        rerank_command: None,
        rerank_cache_dir: None,
        query_expander_command: None,
        query_expander_cache_dir: None,
        retrieval_gap_command: None,
        retrieval_gap_cache_dir: None,
        hypothetical_answer_command: None,
        hypothetical_answer_cache_dir: None,
        source_rerank_command: None,
        source_rerank_cache_dir: None,
        state_selector_command: None,
        extractor_command: Some(r#"cat >/dev/null; printf '{"claims":[{"id":"claim_without_source","text":"The project owner is Dana.","subject":"project","predicate":"owner","object_value":"Dana","claim_kind":"fact","polarity":"affirmative","derived":false,"source_event_ids":[],"valid_from_ms":10,"valid_to_ms":null,"confidence":1.0}],"rules":[{"id":"rule_without_source","trigger_subject":"project","trigger_predicate":"owner","target_subject":"project","target_predicate":"reviewer","action":"derive_value","value_template":"{value}","value":null,"source_event_ids":[],"valid_from_ms":0,"confidence":1.0}],"corrections":[]}'"#.to_string()),
        extractor_cache_dir: Some(cache_dir),
        lifecycle_repair: false,
        lifecycle_repair_command: None,
        limit: None,
    };
    let embeddings = EmbeddingLookup::load(&config).unwrap();
    let case = BenchCase {
        benchmark: BenchmarkKind::Memora.as_str().to_string(),
        case_id: "case-empty-source".to_string(),
        memory_stream_id: "case-empty-source".to_string(),
        checkpoint_sequence: 0,
        task_type: "remembering".to_string(),
        question: "Who owns the project?".to_string(),
        answer: None,
        question_time_ms: Some(20),
        events: vec![BenchEvent {
            event_id: "1:0".to_string(),
            session_id: "s1".to_string(),
            actor: "user".to_string(),
            text: "The project owner is Dana.".to_string(),
            event_time_ms: Some(10),
            metadata: Value::Null,
        }],
        gold_event_ids: Vec::new(),
        required_exact_tokens: Vec::new(),
        positive_evidence_terms: Vec::new(),
        negative_evidence_terms: Vec::new(),
        eval_questions: Vec::new(),
        metadata: Value::Null,
    };
    let store =
        crate::util::create_memory_store(&store_dir.join(safe_id(&case.case_id)), 3).unwrap();
    let ingest = ingest_case(&store, &case, &embeddings).unwrap();
    let rows = apply_extractor(&store, &case, &config, &ingest).unwrap();

    assert!(rows.iter().any(|row| {
        row["generated_record_type"] == "dropped_claim"
            && row["drop_reason"] == "empty_source_event_ids"
    }));
    assert!(rows.iter().any(|row| {
        row["generated_record_type"] == "dropped_rule"
            && row["drop_reason"] == "missing_source_event_ids"
    }));
    assert!(store
        .scan_claims(&crate::util::scope_for_case(&case), 10, None)
        .unwrap()
        .is_empty());
    assert!(store
        .scan_rules(&crate::util::scope_for_case(&case), 10, None)
        .unwrap()
        .is_empty());

    let _ = std::fs::remove_dir_all(root);
}

#[test]
fn assistant_only_extractions_do_not_mutate_shared_state() {
    let _guard = BENCH_TEST_MUTEX.lock().unwrap();
    let root = temp_dir("assistant_only_shared_state");
    let store_dir = root.join("store");
    let config = BenchmarkRunConfig {
        benchmark: BenchmarkKind::Memora,
        input_path: root.join("unused"),
        work_dir: root.join("work"),
        output_path: root.join("unused.jsonl"),
        budgets: vec![128],
        k: 5,
        scan_limit: 32,
        embedding_dim: 3,
        embedding_cache_path: None,
        embedding_overlay_cache_path: None,
        write_policy: "raw-only".to_string(),
        rerank_command: None,
        rerank_cache_dir: None,
        query_expander_command: None,
        query_expander_cache_dir: None,
        retrieval_gap_command: None,
        retrieval_gap_cache_dir: None,
        hypothetical_answer_command: None,
        hypothetical_answer_cache_dir: None,
        source_rerank_command: None,
        source_rerank_cache_dir: None,
        state_selector_command: None,
        extractor_command: None,
        extractor_cache_dir: None,
        lifecycle_repair: false,
        lifecycle_repair_command: None,
        limit: None,
    };
    let embeddings = EmbeddingLookup::load(&config).unwrap();
    let case = BenchCase {
        benchmark: BenchmarkKind::Memora.as_str().to_string(),
        case_id: "assistant-only-shared-state".to_string(),
        memory_stream_id: "assistant-only-shared-state".to_string(),
        checkpoint_sequence: 0,
        task_type: String::new(),
        question: "¿Quién es responsable del proyecto?".to_string(),
        answer: None,
        question_time_ms: Some(20),
        events: vec![
            BenchEvent {
                event_id: "usuario".to_string(),
                session_id: "sesion".to_string(),
                actor: "user".to_string(),
                text: "프로젝트 소유자는 민지입니다.".to_string(),
                event_time_ms: Some(10),
                metadata: Value::Null,
            },
            BenchEvent {
                event_id: "asistente".to_string(),
                session_id: "sesion".to_string(),
                actor: "assistant".to_string(),
                text: "El propietario del proyecto podría ser Luis.".to_string(),
                event_time_ms: Some(11),
                metadata: Value::Null,
            },
        ],
        gold_event_ids: Vec::new(),
        required_exact_tokens: Vec::new(),
        positive_evidence_terms: Vec::new(),
        negative_evidence_terms: Vec::new(),
        eval_questions: Vec::new(),
        metadata: Value::Null,
    };
    let store =
        crate::util::create_memory_store(&store_dir.join(safe_id(&case.case_id)), 3).unwrap();
    let ingest = ingest_case(&store, &case, &embeddings).unwrap();
    let rows = apply_prepared_extractor(
        &store,
        &case,
        &ingest,
        PreparedExtractor {
            response: json!({
                "claims": [
                    {
                        "id": "claim_user",
                        "text": "프로젝트 소유자는 민지입니다.",
                        "subject": "프로젝트",
                        "predicate": "소유자",
                        "object_value": "민지",
                        "claim_kind": "fact",
                        "polarity": "affirmative",
                        "derived": false,
                        "activation": "active",
                        "source_event_ids": ["usuario"],
                        "valid_from_ms": 10,
                        "valid_to_ms": null,
                        "confidence": 1.0
                    },
                    {
                        "id": "claim_assistant",
                        "text": "El propietario del proyecto podría ser Luis.",
                        "subject": "프로젝트",
                        "predicate": "소유자",
                        "object_value": "Luis",
                        "claim_kind": "fact",
                        "polarity": "affirmative",
                        "derived": false,
                        "activation": "active",
                        "source_event_ids": ["asistente"],
                        "valid_from_ms": 11,
                        "valid_to_ms": null,
                        "confidence": 1.0
                    }
                ],
                "entities": [{
                    "id": "entity_assistant",
                    "entity_type": "project",
                    "canonical_name": "프로젝트",
                    "aliases": ["proyecto"],
                    "source_event_ids": ["asistente"],
                    "confidence": 1.0
                }],
                "rules": [{
                    "id": "rule_assistant",
                    "trigger_claim_id": "claim_assistant",
                    "trigger_subject": "프로젝트",
                    "trigger_predicate": "소유자",
                    "trigger_slot_id": null,
                    "target_subject": "프로젝트",
                    "target_predicate": "검토자",
                    "target_slot_id": null,
                    "target_claim_id": null,
                    "target_match": "exact_slot",
                    "activation": "on_change",
                    "action": "mark_unsupported",
                    "value_template": null,
                    "value": null,
                    "source_event_ids": ["asistente"],
                    "valid_from_ms": 11,
                    "confidence": 1.0
                }],
                "slot_aliases": [{
                    "id": "alias_assistant",
                    "alias_subject": "proyecto",
                    "alias_predicate": "propietario",
                    "source_claim_id": "claim_assistant",
                    "target_claim_id": "claim_user",
                    "target_slot_id": null,
                    "source_event_ids": ["asistente"],
                    "valid_from_ms": 11,
                    "valid_to_ms": null
                }],
                "corrections": [{
                    "id": "correction_assistant",
                    "operation": "retract",
                    "target_type": "claim",
                    "target_ids": ["claim_user"],
                    "target_selector": null,
                    "target_subject": "프로젝트",
                    "target_predicate": "소유자",
                    "target_slot_id": null,
                    "new_value": null,
                    "source_event_ids": ["asistente"],
                    "effective_at_ms": 11,
                    "reason": null
                }]
            }),
            cache_hit: false,
            latency_ms: 0,
            cache_key: "assistant-only".to_string(),
            request_hash: 1,
        },
    )
    .unwrap();

    for record_type in [
        "dropped_claim",
        "dropped_entity",
        "dropped_rule",
        "dropped_slot_alias",
        "dropped_correction",
    ] {
        assert!(rows.iter().any(|row| {
            row["generated_record_type"] == record_type
                && row["drop_reason"] == "advisory_only_source"
        }));
    }
    let claims = store
        .scan_current_claims(&scope_for_case(&case), 10, Some(20))
        .unwrap();
    assert_eq!(claims.len(), 1);
    assert_eq!(claims[0].object_value.as_deref(), Some("민지"));
    assert!(store
        .scan_rules(&scope_for_case(&case), 10, Some(20))
        .unwrap()
        .is_empty());
    assert!(store
        .scan_corrections(&scope_for_case(&case), 10)
        .unwrap()
        .is_empty());

    let _ = std::fs::remove_dir_all(root);
}

#[test]
fn canonical_slot_normalizes_exact_subject_predicate_variants() {
    assert_eq!(canonical_slot_part("Owner"), "owner");
    assert_eq!(canonical_slot_part(" owner "), "owner");
    assert_eq!(canonical_slot_part("project---owner"), "project owner");
    assert_eq!(canonical_slot_part("project \t owner"), "project owner");

    assert_eq!(
        finch_memory::CanonicalSlot::new("Project Alpha", " owner ").predicate_key,
        finch_memory::CanonicalSlot::new("project alpha", "Owner").predicate_key
    );
}

#[test]
fn canonical_slot_keeps_unrelated_slots_separate() {
    assert_ne!(
        finch_memory::CanonicalSlot::new("Project Alpha", "owner"),
        finch_memory::CanonicalSlot::new("Project Alpha", "reviewer")
    );
    assert_ne!(
        finch_memory::CanonicalSlot::new("Project Alpha", "owner"),
        finch_memory::CanonicalSlot::new("Project Beta", "owner")
    );
}

#[test]
fn extractor_merges_compatible_duplicate_correction_ids() {
    let _guard = BENCH_TEST_MUTEX.lock().unwrap();
    let root = temp_dir("extractor_duplicate_correction");
    let store = crate::util::create_memory_store(&root.join("store"), 3).unwrap();
    let case = BenchCase {
        benchmark: BenchmarkKind::Memora.as_str().to_string(),
        case_id: "duplicate-correction-case".to_string(),
        memory_stream_id: "duplicate-correction-stream".to_string(),
        checkpoint_sequence: 1,
        task_type: String::new(),
        question: "Quels outils restent enregistrés ?".to_string(),
        answer: None,
        question_time_ms: Some(30),
        events: vec![BenchEvent {
            event_id: "remove".to_string(),
            session_id: "session_remove".to_string(),
            actor: "user".to_string(),
            text: "Supprimez les deux outils enregistrés.".to_string(),
            event_time_ms: Some(20),
            metadata: json!({}),
        }],
        gold_event_ids: Vec::new(),
        required_exact_tokens: Vec::new(),
        positive_evidence_terms: Vec::new(),
        negative_evidence_terms: Vec::new(),
        eval_questions: Vec::new(),
        metadata: json!({}),
    };
    let scope = scope_for_case(&case);
    for (id, value, observed_at_ms) in [
        ("claim_first", "premier", 10),
        ("claim_second", "deuxième", 11),
    ] {
        store
            .add_manual_claim(
                ManualClaimInput {
                    id: Some(id.to_string()),
                    scope: scope.clone(),
                    visibility: Visibility::Private,
                    policy_tags: Vec::new(),
                    claim_text: format!("L'outil {value} est enregistré."),
                    subject: Some("outils".to_string()),
                    predicate: Some("enregistrés".to_string()),
                    object_value: Some(value.to_string()),
                    claim_kind: ClaimKind::Relationship,
                    cardinality: None,
                    polarity: ClaimPolarity::Affirmative,
                    source_span_ids: Vec::new(),
                    source_episode_ids: Vec::new(),
                    asserted_by: "user".to_string(),
                    confidence: Some(1.0),
                    observed_at_ms,
                    valid_from_ms: Some(observed_at_ms),
                    valid_to_ms: None,
                },
                None,
            )
            .unwrap();
    }
    let embeddings = EmbeddingLookup::load(&BenchmarkRunConfig {
        benchmark: BenchmarkKind::Memora,
        input_path: root.join("unused"),
        work_dir: root.join("work"),
        output_path: root.join("unused.jsonl"),
        budgets: vec![512],
        k: 5,
        scan_limit: 32,
        embedding_dim: 3,
        embedding_cache_path: None,
        embedding_overlay_cache_path: None,
        write_policy: "raw-only".to_string(),
        rerank_command: None,
        rerank_cache_dir: None,
        query_expander_command: None,
        query_expander_cache_dir: None,
        retrieval_gap_command: None,
        retrieval_gap_cache_dir: None,
        hypothetical_answer_command: None,
        hypothetical_answer_cache_dir: None,
        source_rerank_command: None,
        source_rerank_cache_dir: None,
        state_selector_command: None,
        extractor_command: None,
        extractor_cache_dir: None,
        lifecycle_repair: false,
        lifecycle_repair_command: None,
        limit: None,
    })
    .unwrap();
    let ingest = ingest_case(&store, &case, &embeddings).unwrap();
    let rows = apply_prepared_extractor(
        &store,
        &case,
        &ingest,
        PreparedExtractor {
            response: json!({
                "claims": [],
                "rules": [],
                "corrections": [
                    {"id":"remove_tools","operation":"retract","target_type":"claim","target_ids":["claim_first"],"target_subject":"outils","target_predicate":"enregistrés","source_event_ids":["remove"],"effective_at_ms":20},
                    {"id":"remove_tools","operation":"retract","target_type":"claim","target_ids":["claim_second"],"target_subject":"outils","target_predicate":"enregistrés","source_event_ids":["remove"],"effective_at_ms":20}
                ],
                "entities": [],
                "slot_aliases": []
            }),
            cache_hit: false,
            latency_ms: 0,
            cache_key: "duplicate_correction".to_string(),
            request_hash: 1,
        },
    )
    .unwrap();

    assert!(rows
        .iter()
        .any(|row| row["generated_record_type"] == "merged_correction"));
    let current = store.scan_current_claims(&scope, 10, Some(30)).unwrap();
    assert_eq!(current.len(), 2);
    assert!(current
        .iter()
        .all(|claim| claim.status == MemoryStatus::Retracted));
    let _ = fs::remove_dir_all(root);
}
