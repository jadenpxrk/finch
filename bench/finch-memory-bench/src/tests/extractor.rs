use super::*;
use finch_memory::{SlotSurfaceAlias, SlotTemporalState, StateRecordKind};

#[test]
fn extraction_and_slot_binding_keep_record_discovery_separate() {
    let case = BenchCase {
        benchmark: BenchmarkKind::Memora.as_str().to_string(),
        case_id: "catalog-case".to_string(),
        memory_stream_id: "catalog-stream".to_string(),
        checkpoint_sequence: 1,
        task_type: String::new(),
        question: "ignored by extraction".to_string(),
        answer: None,
        question_time_ms: Some(20),
        events: vec![BenchEvent {
            event_id: "evento".to_string(),
            session_id: "sesión".to_string(),
            actor: "user".to_string(),
            text: "La persona responsable ahora es Bea.".to_string(),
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
    let slot = CanonicalSlotBindingContext {
        slot_id: "slot_responsable".to_string(),
        subject: "proyecto".to_string(),
        predicate: "responsable".to_string(),
        cardinality: None,
        subject_entity_id: Some("entity_project".to_string()),
        entity_type: Some("project".to_string()),
        canonical_entity_name: Some("Proyecto Aurora".to_string()),
        entity_aliases: vec!["Aurora".to_string(), "オーロラ".to_string()],
        slot_aliases: vec![SlotSurfaceAlias {
            subject: "オーロラ".to_string(),
            predicate: "責任者".to_string(),
        }],
        temporal_state: vec![SlotTemporalState {
            state_kind: StateRecordKind::Current,
            state_text: "La responsable es Ana.".to_string(),
            observed_at_ms: 10,
            valid_from_ms: Some(10),
            valid_to_ms: None,
        }],
        dependency_trigger_slot_ids: vec!["slot_region".to_string()],
        dependency_target_slot_ids: vec!["slot_revisor".to_string()],
    };

    let extraction = extractor_request(&case);
    assert_eq!(extraction["phase"], "extract_records");
    assert!(extraction.get("known_slots").is_none());
    assert!(extraction["response_schema"].get("entities").is_none());
    assert!(extraction["response_schema"].get("slot_aliases").is_none());
    assert_eq!(
        extraction["response_schema"]["supports_identity_extraction"],
        true
    );

    let mut response = json!({
        "claims": [{
            "id": "owner",
            "subject": "proyecto",
            "predicate": "responsable",
            "object_value": "Bea"
        }],
        "rules": [{
            "trigger_claim_id": "owner",
            "trigger_subject": "proyecto",
            "trigger_predicate": "responsable",
            "target_claim_id": null,
            "target_subject": "informe",
            "target_predicate": "revisor"
        }],
        "corrections": []
    });
    let binding = slot_binding_request(&response, std::slice::from_ref(&slot)).unwrap();
    assert_eq!(binding["phase"], "bind_slots");
    assert_eq!(binding["known_slots"][0]["slot_id"], "slot_responsable");
    assert_eq!(binding["known_slots"][0]["subject"], "proyecto");
    assert_eq!(binding["known_slots"][0]["predicate"], "responsable");
    assert_eq!(
        binding["known_slots"][0]["canonical_entity_name"],
        "Proyecto Aurora"
    );
    assert_eq!(binding["known_slots"][0]["entity_aliases"][1], "オーロラ");
    assert_eq!(
        binding["known_slots"][0]["dependency_target_slot_ids"][0],
        "slot_revisor"
    );
    assert!(binding["candidates"][0].get("object_value").is_none());
    let mut response_with_prefilled_slot = response.clone();
    response_with_prefilled_slot["claims"][0]["slot_id"] = json!("slot_fabricated");
    let prefilled_binding =
        slot_binding_request(&response_with_prefilled_slot, std::slice::from_ref(&slot))
            .expect("an extractor-supplied slot identity still requires canonical binding");
    assert!(prefilled_binding["candidates"]
        .as_array()
        .unwrap()
        .iter()
        .any(|candidate| candidate["candidate_id"] == "claim:0"));
    assert_eq!(
        apply_slot_binding_response(
            &mut response_with_prefilled_slot,
            &prefilled_binding,
            &json!({
                "bindings": [{"candidate_id": "claim:0", "slot_id": "slot_responsable"}]
            }),
        )
        .unwrap(),
        1
    );
    assert_eq!(
        response_with_prefilled_slot["claims"][0]["slot_id"], "slot_responsable",
        "an untrusted extractor slot cannot bypass canonical binding"
    );
    let mut response_with_unknown_slot = response.clone();
    assert_eq!(
        apply_slot_binding_response(
            &mut response_with_unknown_slot,
            &binding,
            &json!({
                "bindings": [{"candidate_id": "claim:0", "slot_id": "slot_unknown"}]
            }),
        )
        .unwrap(),
        0
    );
    assert!(response_with_unknown_slot["claims"][0]
        .get("slot_id")
        .is_none());
    assert_eq!(
        apply_slot_binding_response(
            &mut response,
            &binding,
            &json!({
                "bindings": [{"candidate_id": "claim:0", "slot_id": "slot_responsable"}]
            }),
        )
        .unwrap(),
        1
    );
    assert_eq!(response["claims"][0]["slot_id"], "slot_responsable");
    assert_eq!(response["rules"][0]["trigger_slot_id"], "slot_responsable");

    let identity = identity_extractor_request(&case, &response);
    assert_eq!(identity["phase"], "extract_identity_records");
    assert!(identity["response_schema"].get("claims").is_none());
    assert!(identity["response_schema"].get("rules").is_none());
    assert!(identity["response_schema"].get("corrections").is_none());
    assert_eq!(identity["claim_endpoints"][0]["claim_id"], "owner");

    let serialized = format!("{extraction}{identity}{binding}");
    for forbidden in ["gold_answer", "task_type", "entity_values", "question_id"] {
        assert!(!serialized.contains(forbidden));
    }
}

#[test]
fn slot_binding_does_not_collapse_distinct_rule_fields_without_alias_evidence() {
    let mut response = json!({
        "claims": [
            {"id": "marco", "subject": "proyecto", "predicate": "framework"},
            {"id": "pruebas", "subject": "proyecto", "predicate": "test_framework"}
        ],
        "rules": [{
            "trigger_claim_id": "marco",
            "trigger_subject": "proyecto",
            "trigger_predicate": "framework",
            "target_claim_id": "pruebas",
            "target_subject": "proyecto",
            "target_predicate": "test_framework",
            "target_match": "exact_slot"
        }]
    });
    let request = json!({
        "candidates": [
            {"candidate_id": "claim:0", "subject": "proyecto", "predicate": "framework"},
            {"candidate_id": "claim:1", "subject": "proyecto", "predicate": "test_framework"},
            {"candidate_id": "rule:0:trigger", "subject": "proyecto", "predicate": "framework"},
            {"candidate_id": "rule:0:target", "subject": "proyecto", "predicate": "test_framework"}
        ],
        "known_slots": [{
            "slot_id": "slot_marco",
            "subject": "proyecto",
            "subject_key": "proyecto",
            "predicate": "framework",
            "predicate_key": "framework",
            "canonical_entity_name": "proyecto",
            "entity_aliases": [],
            "slot_aliases": []
        }]
    });
    let binding = json!({
        "bindings": [
            {"candidate_id": "claim:0", "slot_id": "slot_marco"},
            {"candidate_id": "claim:1", "slot_id": "slot_marco"},
            {"candidate_id": "rule:0:trigger", "slot_id": "slot_marco"},
            {"candidate_id": "rule:0:target", "slot_id": null}
        ]
    });

    assert_eq!(
        apply_slot_binding_response(&mut response, &request, &binding).unwrap(),
        2
    );
    assert_eq!(response["claims"][0]["slot_id"], "slot_marco");
    assert!(response["claims"][1]["slot_id"].is_null());
    assert_eq!(response["rules"][0]["trigger_slot_id"], "slot_marco");
    assert!(response["rules"][0]["target_slot_id"].is_null());
    assert_eq!(response["rules"][0]["trigger_predicate"], "framework");
    assert_eq!(response["rules"][0]["target_predicate"], "test_framework");
}

#[test]
fn slot_binding_accepts_distinct_surfaces_proven_as_slot_aliases() {
    let mut response = json!({
        "claims": [
            {"id": "principal", "subject": "proyecto", "predicate": "responsable"},
            {"id": "alias", "subject": "プロジェクト", "predicate": "責任者"}
        ],
        "rules": [{
            "trigger_claim_id": "principal",
            "trigger_subject": "proyecto",
            "trigger_predicate": "responsable",
            "target_claim_id": "alias",
            "target_subject": "プロジェクト",
            "target_predicate": "責任者",
            "target_match": "exact_slot"
        }]
    });
    let request = json!({
        "candidates": [
            {"candidate_id": "claim:0", "subject": "proyecto", "predicate": "responsable"},
            {"candidate_id": "claim:1", "subject": "プロジェクト", "predicate": "責任者"},
            {"candidate_id": "rule:0:trigger", "subject": "proyecto", "predicate": "responsable"},
            {"candidate_id": "rule:0:target", "subject": "プロジェクト", "predicate": "責任者"}
        ],
        "known_slots": [{
            "slot_id": "slot_responsable",
            "subject": "proyecto",
            "subject_key": "proyecto",
            "predicate": "responsable",
            "predicate_key": "responsable",
            "canonical_entity_name": "proyecto",
            "entity_aliases": [],
            "slot_aliases": [{"subject": "プロジェクト", "predicate": "責任者"}]
        }]
    });
    let binding = json!({
        "bindings": [
            {"candidate_id": "claim:0", "slot_id": "slot_responsable"},
            {"candidate_id": "claim:1", "slot_id": "slot_responsable"},
            {"candidate_id": "rule:0:trigger", "slot_id": "slot_responsable"},
            {"candidate_id": "rule:0:target", "slot_id": "slot_responsable"}
        ]
    });

    assert_eq!(
        apply_slot_binding_response(&mut response, &request, &binding).unwrap(),
        4
    );
    assert_eq!(response["claims"][1]["slot_id"], "slot_responsable");
    assert_eq!(response["rules"][0]["target_slot_id"], "slot_responsable");
}

#[test]
fn state_and_identity_extraction_use_independent_cached_phases() {
    let _guard = BENCH_TEST_MUTEX.lock().unwrap();
    let root = temp_dir("split_state_identity_extraction");
    let store = crate::util::create_memory_store(&root.join("store"), 3).unwrap();
    let case = BenchCase {
        benchmark: BenchmarkKind::Memora.as_str().to_string(),
        case_id: "identity-case".to_string(),
        memory_stream_id: "identity-stream".to_string(),
        checkpoint_sequence: 0,
        task_type: String::new(),
        question: "ignored".to_string(),
        answer: None,
        question_time_ms: Some(20),
        events: vec![BenchEvent {
            event_id: "evento_identidad".to_string(),
            session_id: "sesion_identidad".to_string(),
            actor: "user".to_string(),
            text: "El Proyecto Aurora, tambien llamado オーロラ, tiene a Bea como responsable."
                .to_string(),
            event_time_ms: Some(10),
            metadata: json!({}),
        }],
        gold_event_ids: Vec::new(),
        required_exact_tokens: Vec::new(),
        positive_evidence_terms: Vec::new(),
        negative_evidence_terms: Vec::new(),
        eval_questions: Vec::new(),
        metadata: json!({}),
    };
    let command = r#"payload=$(cat); if printf '%s' "$payload" | grep -q 'extract_identity_records'; then printf '%s' '{"entities":[{"id":"aurora","entity_type":"project","canonical_name":"Proyecto Aurora","aliases":["オーロラ"],"source_event_ids":["evento_identidad"],"confidence":1.0}],"slot_aliases":[]}'; elif printf '%s' "$payload" | grep -q 'extract_records'; then printf '%s' '{"supports_slot_binding":true,"supports_identity_extraction":true,"claims":[{"id":"responsable","text":"Bea es responsable.","activation":"active","subject":"Proyecto Aurora","predicate":"responsable","object_value":"Bea","claim_kind":"fact","polarity":"affirmative","derived":false,"source_event_ids":["evento_identidad"],"valid_from_ms":10,"valid_to_ms":null,"confidence":1.0}],"rules":[],"corrections":[]}'; else exit 9; fi"#;
    let cache_dir = root.join("cache");
    let config = BenchmarkRunConfig {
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
        extractor_command: Some(command.to_string()),
        extractor_cache_dir: Some(cache_dir.clone()),
        lifecycle_repair: false,
        lifecycle_repair_command: None,
        limit: None,
    };

    let embeddings = EmbeddingLookup::load(&config).unwrap();
    let ingest = ingest_case(&store, &case, &embeddings).unwrap();
    let prepared = prepare_extractor(&store, &case, &config, None)
        .unwrap()
        .unwrap();
    assert_eq!(prepared.response["claims"].as_array().unwrap().len(), 1);
    assert_eq!(prepared.response["entities"].as_array().unwrap().len(), 1);
    assert_eq!(prepared.response["entities"][0]["aliases"][0], "オーロラ");
    let cache_names = fs::read_dir(cache_dir)
        .unwrap()
        .map(|entry| entry.unwrap().file_name().to_string_lossy().into_owned())
        .collect::<Vec<_>>();
    assert!(cache_names
        .iter()
        .any(|name| name.starts_with(EXTRACTOR_PROMPT_VERSION)));
    assert!(cache_names
        .iter()
        .any(|name| name.starts_with(IDENTITY_EXTRACTOR_PROMPT_VERSION)));
    let rows = apply_prepared_extractor(&store, &case, &ingest, prepared).unwrap();
    assert!(rows
        .iter()
        .any(|row| row["generated_record_type"] == "claim"));
    assert!(rows
        .iter()
        .any(|row| row["generated_record_type"] == "entity"));
    let scope = scope_for_case(&case);
    let current = store.scan_current_claims(&scope, 10, Some(20)).unwrap();
    assert!(current.iter().any(|claim| {
        claim.subject.as_deref() == Some("Proyecto Aurora")
            && claim.predicate.as_deref() == Some("responsable")
            && claim.object_value.as_deref() == Some("Bea")
    }));
    let entities = store.scan_entities(&scope, 10).unwrap();
    assert!(entities.iter().any(|entity| {
        entity.canonical_name == "Proyecto Aurora"
            && entity.aliases.iter().any(|alias| alias == "オーロラ")
    }));
    let _ = fs::remove_dir_all(root);
}

#[test]
fn direct_rule_endpoint_bindings_outrank_a_reused_claim_anchor() {
    let mut response = json!({
        "claims": [{
            "id": "ancrage",
            "subject": "projet",
            "predicate": "propriétaire"
        }],
        "rules": [{
            "trigger_claim_id": "ancrage",
            "trigger_subject": "projet",
            "trigger_predicate": "propriétaire",
            "target_claim_id": "ancrage",
            "target_subject": "projet",
            "target_predicate": "réviseuse"
        }],
        "corrections": []
    });
    let request = json!({
        "candidates": [
            {"candidate_id": "claim:0"},
            {"candidate_id": "rule:0:trigger"},
            {"candidate_id": "rule:0:target"}
        ],
        "known_slots": [
            {"slot_id": "slot_propriétaire"},
            {"slot_id": "slot_réviseuse"}
        ]
    });
    let binding = json!({
        "bindings": [
            {"candidate_id": "claim:0", "slot_id": "slot_propriétaire"},
            {"candidate_id": "rule:0:trigger", "slot_id": "slot_propriétaire"},
            {"candidate_id": "rule:0:target", "slot_id": "slot_réviseuse"}
        ]
    });

    assert_eq!(
        apply_slot_binding_response(&mut response, &request, &binding).unwrap(),
        3
    );
    assert_eq!(response["rules"][0]["trigger_slot_id"], "slot_propriétaire");
    assert_eq!(response["rules"][0]["target_slot_id"], "slot_réviseuse");
}

#[test]
fn dependency_rule_repair_drops_only_its_post_binding_self_loops() {
    let mut response = json!({
        "rules": [
            {
                "id": "primary_rule",
                "trigger_slot_id": "slot_shared",
                "target_slot_id": "slot_shared",
                "trigger_subject": "servicio",
                "trigger_predicate": "estado",
                "target_subject": "servicio",
                "target_predicate": "estado"
            },
            {
                "id": "dependency_repair_01_same_slot",
                "trigger_slot_id": "slot_shared",
                "target_slot_id": "slot_shared",
                "trigger_subject": "서비스",
                "trigger_predicate": "상태",
                "target_subject": "service",
                "target_predicate": "status"
            },
            {
                "id": "dependency_repair_02_distinct",
                "trigger_slot_id": "slot_source",
                "target_slot_id": "slot_target",
                "trigger_subject": "배포",
                "trigger_predicate": "지역",
                "target_subject": "도구",
                "target_predicate": "구성"
            }
        ]
    });

    assert_eq!(drop_dependency_rule_repair_self_loops(&mut response), 1);
    assert_eq!(response["rules"].as_array().unwrap().len(), 2);
    assert_eq!(response["rules"][0]["id"], "primary_rule");
    assert_eq!(response["rules"][1]["id"], "dependency_repair_02_distinct");
}

#[test]
fn dependency_rule_repair_drops_only_unproven_slot_bindings() {
    let mut response = json!({
        "rules": [
            {
                "id": "primary_rule",
                "trigger_slot_id": "slot_unrelated",
                "target_slot_id": "slot_unrelated"
            },
            {
                "id": "dependency_repair_proven",
                "trigger_slot_id": "slot_region",
                "target_slot_id": "slot_config"
            },
            {
                "id": "dependency_repair_unproven",
                "trigger_slot_id": "slot_region",
                "target_slot_id": "slot_unrelated"
            }
        ]
    });
    let request = json!({
        "candidates": [
            {"candidate_id":"rule:0:trigger","subject":"ignored","predicate":"ignored"},
            {"candidate_id":"rule:0:target","subject":"ignored","predicate":"ignored"},
            {"candidate_id":"rule:1:trigger","subject":"배포","predicate":"지역"},
            {"candidate_id":"rule:1:target","subject":"도구","predicate":"설정"},
            {"candidate_id":"rule:2:trigger","subject":"배포","predicate":"지역"},
            {"candidate_id":"rule:2:target","subject":"도구","predicate":"설정"}
        ],
        "known_slots": [
            {"slot_id":"slot_region","subject":"배포","predicate":"지역","entity_aliases":[],"slot_aliases":[]},
            {"slot_id":"slot_config","subject":"도구","predicate":"설정","entity_aliases":[],"slot_aliases":[]},
            {"slot_id":"slot_unrelated","subject":"계정","predicate":"상태","entity_aliases":[],"slot_aliases":[]}
        ]
    });

    assert_eq!(
        drop_dependency_rule_repair_unproven_bindings(&mut response, &request),
        1
    );
    let rules = response["rules"].as_array().unwrap();
    assert_eq!(rules.len(), 2);
    assert_eq!(rules[0]["id"], "primary_rule");
    assert_eq!(rules[1]["id"], "dependency_repair_proven");
}

#[test]
fn unanchored_rule_bindings_require_canonical_surface_or_alias_evidence() {
    let mut response = json!({
        "claims": [],
        "rules": [
            {
                "trigger_claim_id": null,
                "trigger_subject": "utilisateur",
                "trigger_predicate": "réduire les notifications",
                "target_claim_id": null,
                "target_subject": "utilisateur",
                "target_predicate": "mode de concentration",
                "target_match": "exact_slot"
            },
            {
                "trigger_claim_id": null,
                "trigger_subject": "projet",
                "trigger_predicate": "payment_vendor",
                "target_claim_id": null,
                "target_subject": "projet",
                "target_predicate": "billing_contact",
                "target_match": "exact_slot"
            },
            {
                "trigger_claim_id": null,
                "trigger_subject": "プロジェクト",
                "trigger_predicate": "責任者",
                "target_claim_id": null,
                "target_subject": "プロジェクト",
                "target_predicate": "承認者",
                "target_match": "exact_slot"
            },
            {
                "trigger_claim_id": null,
                "trigger_subject": "utilisateur",
                "trigger_predicate": "étatDeSanté",
                "target_claim_id": null,
                "target_subject": "utilisateur",
                "target_predicate": "traitement",
                "target_match": "exact_slot"
            }
        ],
        "corrections": []
    });
    let request = json!({
        "candidates": [
            {"candidate_id":"rule:0:trigger","subject":"utilisateur","predicate":"réduire les notifications"},
            {"candidate_id":"rule:0:target","subject":"utilisateur","predicate":"mode de concentration"},
            {"candidate_id":"rule:1:trigger","subject":"projet","predicate":"payment_vendor"},
            {"candidate_id":"rule:1:target","subject":"projet","predicate":"billing_contact"},
            {"candidate_id":"rule:2:trigger","subject":"プロジェクト","predicate":"責任者"},
            {"candidate_id":"rule:2:target","subject":"プロジェクト","predicate":"承認者"},
            {"candidate_id":"rule:3:trigger","subject":"utilisateur","predicate":"étatDeSanté"},
            {"candidate_id":"rule:3:target","subject":"utilisateur","predicate":"traitement"}
        ],
        "known_slots": [
            {
                "slot_id":"slot_memorial",
                "subject":"utilisateur",
                "predicate":"date du mémorial",
                "canonical_entity_name":"utilisateur",
                "entity_aliases":[],
                "slot_aliases":[]
            },
            {
                "slot_id":"slot_vendor",
                "subject":"projet",
                "predicate":"payment vendor",
                "canonical_entity_name":"projet",
                "entity_aliases":[],
                "slot_aliases":[]
            },
            {
                "slot_id":"slot_owner",
                "subject":"project",
                "predicate":"owner",
                "canonical_entity_name":"project",
                "entity_aliases":[],
                "slot_aliases":[{"subject":"プロジェクト","predicate":"責任者"}]
            },
            {
                "slot_id":"slot_health",
                "subject":"utilisateur",
                "predicate":"état de santé",
                "canonical_entity_name":"utilisateur",
                "entity_aliases":[],
                "slot_aliases":[]
            }
        ]
    });
    let binding = json!({
        "bindings": [
            {"candidate_id":"rule:0:trigger","slot_id":"slot_memorial"},
            {"candidate_id":"rule:0:target","slot_id":null},
            {"candidate_id":"rule:1:trigger","slot_id":"slot_vendor"},
            {"candidate_id":"rule:1:target","slot_id":null},
            {"candidate_id":"rule:2:trigger","slot_id":"slot_owner"},
            {"candidate_id":"rule:2:target","slot_id":null},
            {"candidate_id":"rule:3:trigger","slot_id":"slot_health"},
            {"candidate_id":"rule:3:target","slot_id":null}
        ]
    });

    assert_eq!(
        apply_slot_binding_response(&mut response, &request, &binding).unwrap(),
        3
    );
    assert!(response["rules"][0].get("trigger_slot_id").is_none());
    assert_eq!(response["rules"][1]["trigger_slot_id"], "slot_vendor");
    assert_eq!(response["rules"][2]["trigger_slot_id"], "slot_owner");
    assert_eq!(response["rules"][3]["trigger_slot_id"], "slot_health");
}

#[test]
fn extractor_normalizes_unsupported_rule_to_on_change() {
    let _guard = BENCH_TEST_MUTEX.lock().unwrap();
    let root = temp_dir("extractor_invalid_rule");
    let store = crate::util::create_memory_store(&root.join("store"), 3).unwrap();
    let case = BenchCase {
        benchmark: BenchmarkKind::Memora.as_str().to_string(),
        case_id: "invalid-rule-case".to_string(),
        memory_stream_id: "invalid-rule-stream".to_string(),
        checkpoint_sequence: 0,
        task_type: String::new(),
        question: "誰が担当しますか？".to_string(),
        answer: None,
        question_time_ms: Some(20),
        events: vec![BenchEvent {
            event_id: "evento".to_string(),
            session_id: "sesión".to_string(),
            actor: "user".to_string(),
            text: "La responsable depende de la propietaria.".to_string(),
            event_time_ms: Some(10),
            metadata: json!({}),
        }],
        gold_event_ids: Vec::new(),
        required_exact_tokens: Vec::new(),
        positive_evidence_terms: Vec::new(),
        negative_evidence_terms: Vec::new(),
        eval_questions: Vec::new(),
        metadata: json!({}),
    };
    let embeddings = EmbeddingLookup {
        dim: 3,
        vectors: Some(EmbeddingVectors::Memory(BTreeMap::from([
            (text_hash(&case.events[0].text), vec![0.0, 0.0, 1.0]),
            (text_hash("La propietaria es Ana."), vec![1.0, 0.0, 0.0]),
            (text_hash("La responsable es Bea."), vec![0.0, 1.0, 0.0]),
        ]))),
        overlay: None,
    };
    let ingest = ingest_case(&store, &case, &embeddings).unwrap();

    let rows = apply_prepared_extractor_with_embeddings(
        &store,
        &case,
        &ingest,
        Some(&embeddings),
        PreparedExtractor {
            response: json!({
                "claims": [
                    {"id":"owner","text":"La propietaria es Ana.","subject":"proyecto","predicate":"propietaria","object_value":"Ana","claim_kind":"fact","polarity":"affirmative","source_event_ids":["evento"],"valid_from_ms":10,"confidence":1.0},
                    {"id":"reviewer","text":"La responsable es Bea.","subject":"proyecto","predicate":"responsable","object_value":"Bea","claim_kind":"fact","polarity":"affirmative","source_event_ids":["evento"],"valid_from_ms":10,"confidence":1.0}
                ],
                "rules": [{"id":"invalid","trigger_claim_id":"owner","trigger_subject":"proyecto","trigger_predicate":"propietaria","target_claim_id":"reviewer","target_subject":"proyecto","target_predicate":"responsable","target_match":"exact_slot","activation":"continuous_projection","action":"mark_unsupported","value_template":null,"value":null,"source_event_ids":["evento"],"valid_from_ms":10,"confidence":1.0}],
                "corrections": [],
                "entities": [],
                "slot_aliases": []
            }),
            cache_hit: false,
            latency_ms: 0,
            cache_key: "invalid_rule".to_string(),
            request_hash: 1,
        },
    )
    .unwrap();

    assert!(rows
        .iter()
        .any(|row| row["generated_record_type"] == "rule"));
    assert_eq!(
        store
            .scan_current_claims(&scope_for_case(&case), 10, Some(20))
            .unwrap()
            .len(),
        2
    );
    let rules = store
        .scan_rules(&scope_for_case(&case), 10, Some(20))
        .unwrap();
    assert_eq!(rules.len(), 1);
    assert_eq!(rules[0].activation, finch_memory::RuleActivation::OnChange);
    assert_eq!(rules[0].action, finch_memory::RuleAction::MarkUnsupported);
    assert_eq!(
        store
            .query_claim_slot_ids(
                &scope_for_case(&case),
                vec![1.0, 0.0, 0.0],
                1,
                case.question_time_ms,
            )
            .unwrap()
            .len(),
        1
    );
    let _ = fs::remove_dir_all(root);
}

#[test]
fn extractor_deletion_binds_persisted_slot_and_tombstones_repeated_claim() {
    let _guard = BENCH_TEST_MUTEX.lock().unwrap();
    let root = temp_dir("extractor_persisted_deletion_target");
    let store = crate::util::create_memory_store(&root.join("store"), 3).unwrap();
    let case = BenchCase {
        benchmark: BenchmarkKind::Memora.as_str().to_string(),
        case_id: "persisted-deletion-case".to_string(),
        memory_stream_id: "persisted-deletion-stream".to_string(),
        checkpoint_sequence: 1,
        task_type: String::new(),
        question: "現在の担当者は誰ですか？".to_string(),
        answer: None,
        question_time_ms: Some(30),
        events: vec![BenchEvent {
            event_id: "evento_borrado".to_string(),
            session_id: "sesión_borrado".to_string(),
            actor: "user".to_string(),
            text: "La asignación anterior de Ana fue eliminada.".to_string(),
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
    store
        .add_manual_claim(
            ManualClaimInput {
                id: Some("owner_prior".to_string()),
                scope: scope.clone(),
                visibility: Visibility::Private,
                policy_tags: Vec::new(),
                claim_text: "La responsable es Ana.".to_string(),
                subject: Some("proyecto".to_string()),
                predicate: Some("responsable".to_string()),
                object_value: Some("Ana".to_string()),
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
                "claims": [{
                    "id": "owner_repeated",
                    "text": "La responsable era Ana.",
                    "subject": "proyecto",
                    "predicate": "responsable",
                    "object_value": "Ana",
                    "claim_kind": "fact",
                    "polarity": "affirmative",
                    "source_event_ids": ["evento_borrado"],
                    "valid_from_ms": 20,
                    "confidence": 1.0
                }],
                "rules": [],
                "corrections": [{
                    "id": "owner_deleted",
                    "operation": "tombstone",
                    "target_type": "claim",
                    "target_ids": ["owner_repeated"],
                    "target_subject": "proyecto",
                    "target_predicate": "responsable",
                    "source_event_ids": ["evento_borrado"],
                    "effective_at_ms": 20
                }],
                "entities": [],
                "slot_aliases": []
            }),
            cache_hit: false,
            latency_ms: 0,
            cache_key: "persisted_deletion".to_string(),
            request_hash: 7,
        },
    )
    .unwrap();

    assert!(!rows
        .iter()
        .any(|row| row["generated_record_type"] == "suppressed_claim"));
    assert!(rows
        .iter()
        .any(|row| row["generated_record_type"] == "correction"));
    let current = store.scan_current_claims(&scope, 10, Some(30)).unwrap();
    assert_eq!(current.len(), 1);
    assert_eq!(current[0].status, MemoryStatus::Tombstoned);
    assert_eq!(store.scan_claims(&scope, 10, None).unwrap().len(), 2);
    let _ = fs::remove_dir_all(root);
}

#[test]
fn extractor_structured_deletion_binds_a_same_batch_grounded_slot() {
    let _guard = BENCH_TEST_MUTEX.lock().unwrap();
    let root = temp_dir("extractor_same_batch_deletion_target");
    let store = crate::util::create_memory_store(&root.join("store"), 3).unwrap();
    let case = BenchCase {
        benchmark: BenchmarkKind::Memora.as_str().to_string(),
        case_id: "same-batch-deletion-case".to_string(),
        memory_stream_id: "same-batch-deletion-stream".to_string(),
        checkpoint_sequence: 1,
        task_type: String::new(),
        question: "현재 수면 일정이 있습니까?".to_string(),
        answer: None,
        question_time_ms: Some(30),
        events: vec![BenchEvent {
            event_id: "삭제_이벤트".to_string(),
            session_id: "삭제_세션".to_string(),
            actor: "user".to_string(),
            text: "이전 수면 일정을 기억에서 삭제해 주세요.".to_string(),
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
                "claims": [{
                    "id": "수면_일정",
                    "text": "사용자의 수면 일정은 교대 근무에 따라 달라졌습니다.",
                    "subject": "사용자",
                    "predicate": "수면 일정",
                    "object_value": "교대 근무에 따라 달라짐",
                    "claim_kind": "fact",
                    "polarity": "affirmative",
                    "source_event_ids": ["삭제_이벤트"],
                    "valid_from_ms": 20,
                    "confidence": 1.0
                }],
                "rules": [],
                "corrections": [{
                    "id": "수면_일정_삭제",
                    "operation": "tombstone",
                    "target_type": "claim",
                    "target_ids": [],
                    "target_subject": "사용자",
                    "target_predicate": "수면 일정",
                    "source_event_ids": ["삭제_이벤트"],
                    "effective_at_ms": 20
                }],
                "entities": [],
                "slot_aliases": []
            }),
            cache_hit: false,
            latency_ms: 0,
            cache_key: "same_batch_deletion".to_string(),
            request_hash: 8,
        },
    )
    .unwrap();

    assert!(rows
        .iter()
        .any(|row| row["generated_record_type"] == "correction"));
    assert!(!rows
        .iter()
        .any(|row| row["generated_record_type"] == "dropped_correction"));
    let current = store.scan_current_claims(&scope, 10, Some(30)).unwrap();
    assert_eq!(current.len(), 1);
    assert_eq!(current[0].status, MemoryStatus::Tombstoned);
    let state = store
        .scan_state_records(
            &scope,
            StateRecordScan {
                limit: 10,
                temporal: BiTemporalQuery::valid_at(30),
            },
        )
        .unwrap();
    assert!(state
        .iter()
        .any(|record| record.state_kind == finch_memory::StateRecordKind::Tombstone));
    assert!(!state
        .iter()
        .any(|record| record.state_kind == finch_memory::StateRecordKind::Current));

    let _ = fs::remove_dir_all(root);
}

#[test]
fn extractor_persists_explicit_multilingual_slot_aliases() {
    let _guard = BENCH_TEST_MUTEX.lock().unwrap();
    let root = temp_dir("extractor_slot_alias");
    let store = crate::util::create_memory_store(&root.join("store"), 3).unwrap();
    let mut case = BenchCase {
        benchmark: BenchmarkKind::Memora.as_str().to_string(),
        case_id: "slot_alias_case".to_string(),
        memory_stream_id: "slot_alias_stream".to_string(),
        checkpoint_sequence: 0,
        task_type: String::new(),
        question: "¿Quién es el responsable?".to_string(),
        answer: None,
        question_time_ms: Some(30),
        events: Vec::new(),
        gold_event_ids: Vec::new(),
        required_exact_tokens: Vec::new(),
        positive_evidence_terms: Vec::new(),
        negative_evidence_terms: Vec::new(),
        eval_questions: Vec::new(),
        metadata: json!({}),
    };
    let scope = scope_for_case(&case);
    let ingest_event = |store: &MemoryStore, event_id: &str, text: &str, at: i64| {
        let episode_id = format!("ep_{}", safe_id(event_id));
        let ingested = store
            .ingest_episode(
                finch_memory::EpisodeInput {
                    id: Some(episode_id),
                    scope: scope.clone(),
                    visibility: Visibility::Private,
                    policy_tags: Vec::new(),
                    source_kind: finch_memory::SourceKind::UserMessage,
                    actor: finch_memory::ActorKind::User,
                    sequence_no: at,
                    event_time_ms: Some(at),
                    valid_from_ms: Some(at),
                    valid_to_ms: None,
                    raw_text: text.to_string(),
                    blob_ref: None,
                    mime_type: Some("text/plain".to_string()),
                    causal_parent_ids: Vec::new(),
                    metadata_json: None,
                },
                at,
                &finch_memory::ChunkOptions::default(),
            )
            .unwrap();
        IngestCaseOutput {
            span_ids_by_event_id: BTreeMap::from([(
                event_id.to_string(),
                ingested.spans.iter().map(|span| span.id.clone()).collect(),
            )]),
        }
    };
    let first_ingest = ingest_event(
        &store,
        "evento_alias",
        "Encargado y responsable principal nombran el mismo campo.",
        10,
    );
    case.events = vec![BenchEvent {
        event_id: "evento_alias".to_string(),
        session_id: "sesión_1".to_string(),
        actor: "user".to_string(),
        text: "Encargado y responsable principal nombran el mismo campo.".to_string(),
        event_time_ms: Some(10),
        metadata: json!({}),
    }];
    let rows = apply_prepared_extractor(
        &store,
        &case,
        &first_ingest,
        PreparedExtractor {
            response: json!({
                "claims": [
                    {"id":"claim_target","text":"El responsable principal es Ana.","subject":"servicio","predicate":"responsable principal","object_value":"Ana","claim_kind":"fact","polarity":"affirmative","source_event_ids":["evento_alias"],"valid_from_ms":10,"confidence":1.0},
                    {"id":"claim_equivalence","text":"Encargado y responsable principal nombran el mismo campo.","subject":"esquema","predicate":"equivalencia","object_value":"encargado = responsable principal","claim_kind":"fact","polarity":"affirmative","source_event_ids":["evento_alias"],"valid_from_ms":10,"confidence":1.0}
                ],
                "slot_aliases": [
                    {"id":"alias_encargado","alias_subject":"servicio","alias_predicate":"encargado","source_claim_id":"claim_equivalence","target_claim_id":"claim_target","target_slot_id":null,"source_event_ids":["evento_alias"],"valid_from_ms":10,"valid_to_ms":null},
                    {"id":"alias_sin_fuente","alias_subject":"servicio","alias_predicate":"dueño","source_claim_id":null,"target_claim_id":"claim_target","target_slot_id":null,"source_event_ids":["evento_alias"],"valid_from_ms":10,"valid_to_ms":null}
                ],
                "rules": [],
                "corrections": [],
                "entities": []
            }),
            cache_hit: false,
            latency_ms: 0,
            cache_key: "slot_alias_first".to_string(),
            request_hash: 1,
        },
    )
    .unwrap();
    assert!(rows
        .iter()
        .any(|row| row["generated_record_type"] == "slot_alias"));
    assert!(rows.iter().any(|row| {
        row["generated_record_type"] == "dropped_slot_alias"
            && row["drop_reason"] == "missing_source_claim"
    }));
    let aliases = store.scan_slot_aliases(&scope, 10, Some(10)).unwrap();
    assert_eq!(aliases.len(), 1);
    let known_slot_id = aliases[0].canonical_slot_id.clone();

    let second_ingest = ingest_event(
        &store,
        "evento_actualización",
        "La persona a cargo ahora es Bea.",
        20,
    );
    case.events = vec![BenchEvent {
        event_id: "evento_actualización".to_string(),
        session_id: "sesión_2".to_string(),
        actor: "user".to_string(),
        text: "La persona a cargo ahora es Bea.".to_string(),
        event_time_ms: Some(20),
        metadata: json!({}),
    }];
    apply_prepared_extractor(
        &store,
        &case,
        &second_ingest,
        PreparedExtractor {
            response: json!({
                "claims": [{"id":"claim_update","text":"La persona a cargo ahora es Bea.","subject":"servicio","predicate":"persona a cargo","slot_id":known_slot_id,"object_value":"Bea","claim_kind":"fact","polarity":"affirmative","source_event_ids":["evento_actualización"],"valid_from_ms":20,"confidence":1.0}],
                "slot_aliases": [],
                "rules": [],
                "corrections": [],
                "entities": []
            }),
            cache_hit: false,
            latency_ms: 0,
            cache_key: "slot_alias_second".to_string(),
            request_hash: 2,
        },
    )
    .unwrap();
    let current = store.scan_current_claims(&scope, 20, Some(20)).unwrap();
    let update = current
        .iter()
        .find(|claim| claim.object_value.as_deref() == Some("Bea"))
        .unwrap();
    assert_eq!(
        update.slot_id.as_deref(),
        Some(aliases[0].canonical_slot_id.as_str())
    );
    assert!(!current
        .iter()
        .any(|claim| claim.object_value.as_deref() == Some("Ana")));
    let _ = fs::remove_dir_all(root);
}

#[test]
fn extractor_command_writes_audited_claims_without_question_labels() {
    let _guard = BENCH_TEST_MUTEX.lock().unwrap();
    let root = temp_dir("extractor_runner");
    let persona = root.join("weekly").join("software_engineer");
    fs::create_dir_all(persona.join("conversations")).unwrap();
    fs::write(
            persona.join("conversations/session_0001.json"),
            r#"{
                "session_id": 1,
                "date": "2025-06-01",
                "persona": "software_engineer",
                "conversation": [
                    {"turn":1,"speaker":"user","message":"Remember project Codex alpha.","share_memory":false}
                ]
            }"#,
        )
        .unwrap();
    fs::write(
        persona.join("evaluation_questions_software_engineer.json"),
        r#"{
                "persona":"software_engineer",
                "questions":{
                    "remembering":[{
                        "question_id":"q1",
                        "question":"What project should be remembered?",
                        "question_date":"2025-06-07",
                        "memory_evidence":{"fact":"project Codex alpha"},
                        "forgetting_evidence":{}
                    }]
                }
            }"#,
    )
    .unwrap();

    let run_dir = root.join("run");
    run_benchmark_artifact_dir(
            &BenchmarkRunConfig {
                benchmark: BenchmarkKind::Memora,
                input_path: root.join("weekly"),
                work_dir: root.join("ignored_work"),
                output_path: root.join("ignored.jsonl"),
                budgets: vec![4096],
                k: 5,
                scan_limit: 32,
                embedding_dim: 32,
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
                extractor_command: Some(r#"cat >/dev/null; printf '{"claims":[{"id":"claim:extracted/alpha","text":"Extracted project Codex alpha","subject":"user","predicate":"remembered_project","object_value":"Codex alpha","claim_kind":"fact","polarity":"affirmative","source_event_ids":["1:0"],"confidence":1.0},{"text":"Duplicate project Codex alpha","subject":"user","predicate":"remembered_project","object_value":"Codex alpha","claim_kind":"fact","polarity":"affirmative","source_event_ids":["1:0"],"confidence":1.0},{"text":"Duplicate project Codex alpha","subject":"user","predicate":"remembered_project","object_value":"Codex alpha","claim_kind":"fact","polarity":"affirmative","source_event_ids":["1:0"],"confidence":1.0},{"id":"claim-user-offers-discount-for-multiple-jars-and-referrals-when-orders-include-seasonal-bundles-and-repeat-customers-after-launch","text":"Extracted project Codex long id","subject":"user","predicate":"remembered_project","object_value":"Codex long id","claim_kind":"fact","polarity":"affirmative","source_event_ids":["1:0"],"confidence":1.0},{"id":"claim_unanchored","text":"Unanchored project Codex beta","subject":"user","predicate":"remembered_project","object_value":"Codex beta","claim_kind":"fact","polarity":"affirmative","source_event_ids":["made-up-event"],"confidence":1.0}],"rules":[],"corrections":[{"id":"correction:external/id","operation":"forget","target_type":"claim","target_ids":["claim:extracted/alpha"],"target_selector":null,"new_value":null,"source_event_ids":["1:0"],"effective_at_ms":1750000000000}]}'"#.to_string()),
                extractor_cache_dir: None,
                lifecycle_repair: false,
                lifecycle_repair_command: None,
                limit: None,
            },
            &run_dir,
        )
        .unwrap();

    let extractions = fs::read_to_string(run_dir.join("ingest/extractions.jsonl")).unwrap();
    assert_eq!(extractions.lines().count(), 6);
    assert!(extractions.contains(r#""generated_record_type":"claim""#));
    assert!(extractions.contains(r#""generated_record_type":"dropped_claim""#));
    assert!(extractions.contains(r#""generated_record_type":"correction""#));
    assert!(!extractions.contains(r#""generated_record_type":"dropped_correction""#));
    assert!(extractions.contains(r#""generated_record_type":"suppressed_claim""#));
    assert!(extractions.contains(r#""drop_reason":"duplicate_record_id""#));
    assert!(extractions.contains(r#""unknown_event_id":"made-up-event""#));
    assert!(extractions.contains(r#""leakage_fields_used":false"#));
    let contexts = fs::read_to_string(run_dir.join("packing/packed_contexts.jsonl")).unwrap();
    let context_row: Value = serde_json::from_str(contexts.lines().next().unwrap()).unwrap();
    let body = context_row["context"]["body"].as_str().unwrap();
    let long_id_row = extractions
        .lines()
        .map(|line| serde_json::from_str::<Value>(line).unwrap())
        .find(|row| {
            row["external_record_id"]
                .as_str()
                .is_some_and(|id| id.starts_with("claim-user-offers-discount"))
        })
        .unwrap();
    assert!(long_id_row["generated_record_id"].as_str().unwrap().len() <= 64);
    let long_id = long_id_row["generated_record_id"].as_str().unwrap();
    assert!(body.contains("### ResolvedAnswerState"));
    assert!(body.contains(&format!("source_claim_ids: {long_id}")));
    assert!(!body.contains("claim_unanchored"));
    assert!(body.contains("slot: user / remembered_project"));
    assert!(body.contains("current_value: Codex long id"));
    let traces = fs::read_to_string(run_dir.join("packing/projection_traces.jsonl")).unwrap();
    assert_eq!(traces.lines().count(), 1);
    let trace: Value = serde_json::from_str(traces.lines().next().unwrap()).unwrap();
    assert!(!trace["projection"]["candidates"]
        .as_array()
        .unwrap()
        .is_empty());
    assert!(!trace["projection"]["slot_histories"]
        .as_array()
        .unwrap()
        .is_empty());
    assert!(trace.get("task_type").is_none());
    assert!(trace.get("question").is_none());
    assert!(trace.get("answer").is_none());
    let _ = fs::remove_dir_all(root);
}

#[test]
fn extractor_cache_is_shared_for_identical_visible_events() {
    let _guard = BENCH_TEST_MUTEX.lock().unwrap();
    let root = temp_dir("extractor_shared_cache");
    let cache_dir = root.join("caches").join("llm");
    let config = BenchmarkRunConfig {
        benchmark: BenchmarkKind::Memora,
        input_path: root.join("unused"),
        work_dir: root.join("work"),
        output_path: root.join("unused.jsonl"),
        budgets: vec![512],
        k: 5,
        scan_limit: 32,
        embedding_dim: 32,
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
        extractor_command: Some(r#"cat >/dev/null; printf '{"claims":[{"id":"claim_project","text":"Project Codex alpha is active.","subject":"project","predicate":"status","object_value":"active","claim_kind":"fact","polarity":"affirmative","source_event_ids":["event_1"],"confidence":1.0}],"rules":[],"corrections":[]}'"#.to_string()),
        extractor_cache_dir: Some(cache_dir),
        lifecycle_repair: false,
        lifecycle_repair_command: None,
        limit: None,
    };
    let embeddings = EmbeddingLookup::load(&config).unwrap();
    let event = BenchEvent {
        event_id: "event_1".to_string(),
        session_id: "session_1".to_string(),
        actor: "user".to_string(),
        text: "Remember that project Codex alpha is active.".to_string(),
        event_time_ms: Some(10),
        metadata: Value::Null,
    };
    let case = |case_id: &str, question: &str| BenchCase {
        benchmark: BenchmarkKind::Memora.as_str().to_string(),
        case_id: case_id.to_string(),
        memory_stream_id: case_id.to_string(),
        checkpoint_sequence: 0,
        task_type: "remembering".to_string(),
        question: question.to_string(),
        answer: None,
        question_time_ms: Some(20),
        events: vec![event.clone()],
        gold_event_ids: Vec::new(),
        required_exact_tokens: Vec::new(),
        positive_evidence_terms: Vec::new(),
        negative_evidence_terms: Vec::new(),
        eval_questions: Vec::new(),
        metadata: Value::Null,
    };

    let first = run_bench_case_output(
        &case("case_one", "What project is active?"),
        &config,
        &embeddings,
    )
    .unwrap();
    let second = run_bench_case_output(
        &case("case_two", "Which project should I remember?"),
        &config,
        &embeddings,
    )
    .unwrap();
    let first_key = first.extraction_rows[0]["cache_key"].as_str().unwrap();
    let second_key = second.extraction_rows[0]["cache_key"].as_str().unwrap();
    assert_eq!(first_key, second_key);
    assert_eq!(first.extraction_rows[0]["cache_hit"], false);
    assert_eq!(second.extraction_rows[0]["cache_hit"], true);
    assert!(!first_key.contains("case_one"));
    assert!(!second_key.contains("case_two"));
    let _ = fs::remove_dir_all(root);
}

#[test]
fn memory_stream_replays_checkpoints_once_and_preserves_dependency_state() {
    let _guard = BENCH_TEST_MUTEX.lock().unwrap();
    let root = temp_dir("persistent_memory_stream");
    let cache_dir = root.join("caches").join("llm");
    let command = r#"payload=$(cat); if printf '%s' "$payload" | grep -q 'event_after'; then printf '%s' "$payload" | grep -q 'known_rules\|known_state\|maintenance_triggers' && exit 10; printf '%s' '{"entities":[],"claims":[{"id":"owner","text":"La propriétaire du projet est Béa.","subject":"le projet","predicate":"propriétaire","object_value":"Béa","claim_kind":"fact","polarity":"affirmative","derived":false,"source_event_ids":["event_after"],"valid_from_ms":20,"valid_to_ms":null,"confidence":1.0}],"rules":[],"corrections":[]}'; else printf '%s' '{"entities":[{"id":"project","entity_type":"project","canonical_name":"projet","aliases":["le projet"],"source_event_ids":["event_before"],"confidence":1.0}],"claims":[{"id":"owner","text":"La propriétaire du projet est Ana.","subject":"projet","predicate":"propriétaire","object_value":"Ana","claim_kind":"fact","polarity":"affirmative","derived":false,"source_event_ids":["event_before"],"valid_from_ms":10,"valid_to_ms":null,"confidence":1.0},{"id":"reviewer","text":"La réviseuse du projet est Ana.","subject":"projet","predicate":"réviseuse","object_value":"Ana","claim_kind":"fact","polarity":"affirmative","derived":false,"source_event_ids":["event_before"],"valid_from_ms":10,"valid_to_ms":null,"confidence":1.0}],"rules":[{"id":"reviewer_follows_owner","trigger_claim_id":"owner","trigger_subject":"projet","trigger_predicate":"propriétaire","target_subject":"projet","target_predicate":"réviseuse","target_claim_id":"reviewer","target_match":"exact_slot","action":"derive_value","value_template":"{value}","value":null,"source_event_ids":["event_before"],"valid_from_ms":10,"confidence":1.0}],"corrections":[]}'; fi"#;
    let config = BenchmarkRunConfig {
        benchmark: BenchmarkKind::Memora,
        input_path: root.join("unused"),
        work_dir: root.join("work"),
        output_path: root.join("unused.jsonl"),
        budgets: vec![1024],
        k: 5,
        scan_limit: 32,
        embedding_dim: 32,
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
        extractor_command: Some(command.to_string()),
        extractor_cache_dir: Some(cache_dir),
        lifecycle_repair: false,
        lifecycle_repair_command: None,
        limit: None,
    };
    let before_event = BenchEvent {
        event_id: "event_before".to_string(),
        session_id: "session_before".to_string(),
        actor: "user".to_string(),
        text: "La propriétaire du projet est Ana; la réviseuse suit cette valeur.".to_string(),
        event_time_ms: Some(10),
        metadata: Value::Null,
    };
    let after_event = BenchEvent {
        event_id: "event_after".to_string(),
        session_id: "session_after".to_string(),
        actor: "user".to_string(),
        text: "La propriétaire du projet est maintenant Béa.".to_string(),
        event_time_ms: Some(20),
        metadata: Value::Null,
    };
    let make_case = |case_id: &str,
                     checkpoint_sequence: usize,
                     events: Vec<BenchEvent>,
                     question_time_ms: i64| BenchCase {
        benchmark: BenchmarkKind::Memora.as_str().to_string(),
        case_id: case_id.to_string(),
        memory_stream_id: "project_stream".to_string(),
        checkpoint_sequence,
        task_type: "remembering".to_string(),
        question: "Qui est la réviseuse du projet ?".to_string(),
        answer: None,
        question_time_ms: Some(question_time_ms),
        events,
        gold_event_ids: Vec::new(),
        required_exact_tokens: Vec::new(),
        positive_evidence_terms: Vec::new(),
        negative_evidence_terms: Vec::new(),
        eval_questions: Vec::new(),
        metadata: Value::Null,
    };
    let before = make_case("before", 0, vec![before_event.clone()], 10);
    let after = make_case("after", 1, vec![before_event, after_event], 20);
    let embeddings = EmbeddingLookup::load(&config).unwrap();

    let outputs =
        crate::runner::run_bench_stream_outputs(&[&before, &after], &config, &embeddings).unwrap();

    assert_eq!(outputs.len(), 2);
    assert_eq!(
        outputs[0]
            .extraction_rows
            .iter()
            .filter(|row| row["generated_record_type"] == "rule")
            .count(),
        1
    );
    assert!(outputs[1]
        .extraction_rows
        .iter()
        .any(|row| row["generated_record_type"] == "derived_claim"));
    assert!(!outputs[1]
        .extraction_rows
        .iter()
        .any(|row| row["generated_record_type"] == "rule"));
    let after_context = &outputs[1].contexts[0].context.body;
    assert!(after_context.contains("### ResolvedAnswerState"));
    assert!(after_context.contains("state_kind: derived"));
    assert!(after_context.contains("Béa"));
    assert_eq!(
        fs::read_dir(root.join("caches").join("llm"))
            .unwrap()
            .filter_map(Result::ok)
            .count(),
        2
    );
    let _ = fs::remove_dir_all(root);
}

#[test]
fn core_rule_engine_applies_prior_rule_to_multilingual_slot_updates() {
    let _guard = BENCH_TEST_MUTEX.lock().unwrap();
    let root = temp_dir("core_rule_engine");
    let script = root.join("extractor.py");
    fs::write(
        &script,
        r#"import json
import sys

request = json.load(sys.stdin)
event = request["events"][-1]
if event["event_id"] == "event_rule":
    response = {
        "entities": [{"id": "project", "entity_type": "project", "canonical_name": "projet", "aliases": [], "source_event_ids": ["event_rule"], "confidence": 1.0}],
        "claims": [
            {"id": "owner", "text": "La propriétaire est Ana.", "activation": "active", "subject": "projet", "predicate": "propriétaire", "slot_id": None, "object_value": "Ana", "claim_kind": "fact", "polarity": "affirmative", "derived": False, "source_event_ids": ["event_rule"], "source_rule_ids": [], "valid_from_ms": 10, "valid_to_ms": None, "confidence": 1.0},
            {"id": "reviewer", "text": "La réviseuse est Ana.", "activation": "active", "subject": "projet", "predicate": "réviseuse", "slot_id": None, "object_value": "Ana", "claim_kind": "fact", "polarity": "affirmative", "derived": False, "source_event_ids": ["event_rule"], "source_rule_ids": [], "valid_from_ms": 10, "valid_to_ms": None, "confidence": 1.0}
        ],
        "rules": [{"id": "reviewer_follows_owner", "trigger_claim_id": None, "trigger_subject": "projet", "trigger_predicate": "propriétaire", "trigger_slot_id": None, "target_subject": "projet", "target_predicate": "réviseuse", "target_slot_id": None, "target_claim_id": None, "target_match": "exact_slot", "action": "derive_value", "value_template": "{value}", "value": None, "source_event_ids": ["event_rule"], "valid_from_ms": 10, "confidence": 1.0}],
        "corrections": []
    }
else:
    value = "ミナ" if event["event_id"] == "event_after" else "ユキ"
    response = {
        "entities": [],
        "claims": [{"id": "owner_after", "text": event["text"], "activation": "active", "subject": "projet", "predicate": "propriétaire", "slot_id": None, "object_value": value, "claim_kind": "fact", "polarity": "affirmative", "derived": False, "source_event_ids": [event["event_id"]], "source_rule_ids": [], "valid_from_ms": event["event_time_ms"], "valid_to_ms": None, "confidence": 1.0}],
        "rules": [],
        "corrections": []
    }
json.dump(response, sys.stdout, ensure_ascii=False)
"#,
    )
    .unwrap();
    let config = BenchmarkRunConfig {
        benchmark: BenchmarkKind::Memora,
        input_path: root.join("unused"),
        work_dir: root.join("work"),
        output_path: root.join("unused.jsonl"),
        budgets: vec![1024],
        k: 5,
        scan_limit: 32,
        embedding_dim: 32,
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
        extractor_command: Some(format!("python3 {}", script.display())),
        extractor_cache_dir: Some(root.join("cache")),
        lifecycle_repair: false,
        lifecycle_repair_command: None,
        limit: None,
    };
    let event_rule = BenchEvent {
        event_id: "event_rule".to_string(),
        session_id: "session_rule".to_string(),
        actor: "user".to_string(),
        text: "La réviseuse suit toujours la propriétaire du projet.".to_string(),
        event_time_ms: Some(10),
        metadata: Value::Null,
    };
    let event_after = BenchEvent {
        event_id: "event_after".to_string(),
        session_id: "session_after".to_string(),
        actor: "user".to_string(),
        text: "プロジェクトの所有者はミナです。".to_string(),
        event_time_ms: Some(20),
        metadata: Value::Null,
    };
    let event_unknown = BenchEvent {
        event_id: "event_unknown".to_string(),
        session_id: "session_unknown".to_string(),
        actor: "user".to_string(),
        text: "プロジェクトの所有者はユキです。".to_string(),
        event_time_ms: Some(30),
        metadata: Value::Null,
    };
    let make_case = |case_id: &str,
                     checkpoint_sequence: usize,
                     events: Vec<BenchEvent>,
                     question_time_ms: i64| BenchCase {
        benchmark: BenchmarkKind::Memora.as_str().to_string(),
        case_id: case_id.to_string(),
        memory_stream_id: "transition_stream".to_string(),
        checkpoint_sequence,
        task_type: "remembering".to_string(),
        question: "Qui est la réviseuse du projet ?".to_string(),
        answer: None,
        question_time_ms: Some(question_time_ms),
        events,
        gold_event_ids: Vec::new(),
        required_exact_tokens: Vec::new(),
        positive_evidence_terms: Vec::new(),
        negative_evidence_terms: Vec::new(),
        eval_questions: Vec::new(),
        metadata: Value::Null,
    };
    let before = make_case("before", 0, vec![event_rule.clone()], 10);
    let after = make_case(
        "after",
        1,
        vec![event_rule.clone(), event_after.clone()],
        20,
    );
    let unknown = make_case(
        "unknown",
        2,
        vec![event_rule, event_after, event_unknown],
        30,
    );
    let embeddings = EmbeddingLookup::load(&config).unwrap();

    let outputs =
        crate::runner::run_bench_stream_outputs(&[&before, &after, &unknown], &config, &embeddings)
            .unwrap();

    assert!(!outputs.iter().any(|output| output
        .extraction_rows
        .iter()
        .any(|row| row["generated_record_type"] == "transition_writer")));
    assert!(outputs[1]
        .extraction_rows
        .iter()
        .any(|row| row["generated_record_type"] == "derived_claim"));
    assert!(outputs[1].contexts[0]
        .context
        .body
        .contains("### ResolvedAnswerState"));
    assert!(outputs[1].contexts[0]
        .context
        .body
        .contains("state_kind: derived"));
    assert!(outputs[1].contexts[0].context.body.contains("ミナ"));
    assert!(outputs[2]
        .extraction_rows
        .iter()
        .any(|row| row["generated_record_type"] == "derived_claim"));
    assert!(outputs[2].contexts[0].context.body.contains("ユキ"));
    let _ = fs::remove_dir_all(root);
}

#[test]
fn memory_stream_extracts_ordered_bounded_event_batches() {
    let _guard = BENCH_TEST_MUTEX.lock().unwrap();
    let root = temp_dir("session_granular_extraction");
    let cache_dir = root.join("caches").join("llm");
    let command = r#"payload=$(cat); if printf '%s' "$payload" | grep -q 'bind_slots'; then printf '%s' '{"bindings":[]}'; elif printf '%s' "$payload" | grep -Eq 'secret_case_id|secret_task_type'; then exit 8; elif printf '%s' "$payload" | grep -q 'event_claim'; then printf '%s' '{"supports_slot_binding":true,"entities":[],"claims":[{"id":"owner_after","text":"La propriétaire est ミナ.","activation":"active","subject":"project_local_first","predicate":"owner","object_value":"ミナ","claim_kind":"fact","polarity":"affirmative","derived":false,"source_event_ids":["event_claim"],"valid_from_ms":2,"valid_to_ms":null,"confidence":1.0}],"rules":[],"corrections":[]}'; elif printf '%s' "$payload" | grep -q 'event_rule'; then printf '%s' '{"supports_slot_binding":true,"entities":[{"id":"project_local_first","entity_type":"project","canonical_name":"project","aliases":[],"source_event_ids":["event_rule"],"confidence":1.0}],"claims":[{"id":"owner_before","text":"The project owner is Ana.","activation":"active","subject":"project_local_first","predicate":"owner","object_value":"Ana","claim_kind":"fact","polarity":"affirmative","derived":false,"source_event_ids":["event_rule"],"valid_from_ms":null,"valid_to_ms":null,"confidence":1.0},{"id":"reviewer_slot","text":"The reviewer slot is rule-defined.","activation":"conditional","subject":"project_local_first","predicate":"reviewer","object_value":null,"claim_kind":"constraint","polarity":"uncertain","derived":false,"source_event_ids":["event_rule"],"valid_from_ms":null,"valid_to_ms":null,"confidence":1.0}],"rules":[{"id":"rule_owner_reviewer","trigger_claim_id":"owner_before","trigger_subject":"project_local_first","trigger_predicate":"owner","target_subject":"project_local_first","target_predicate":"reviewer","target_claim_id":"reviewer_slot","target_match":"exact_slot","action":"derive_value","value_template":"{value}","value":null,"source_event_ids":["event_rule"],"valid_from_ms":null,"confidence":1.0}],"corrections":[]}'; else exit 9; fi"#;
    let config = BenchmarkRunConfig {
        benchmark: BenchmarkKind::Memora,
        input_path: root.join("unused"),
        work_dir: root.join("work"),
        output_path: root.join("unused.jsonl"),
        budgets: vec![1024],
        k: 5,
        scan_limit: 32,
        embedding_dim: 32,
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
        extractor_command: Some(command.to_string()),
        extractor_cache_dir: Some(cache_dir.clone()),
        lifecycle_repair: false,
        lifecycle_repair_command: None,
        limit: None,
    };
    let mut events = vec![BenchEvent {
        event_id: "event_rule".to_string(),
        session_id: "session_rule".to_string(),
        actor: "user".to_string(),
        text: "The reviewer follows the project owner.".to_string(),
        event_time_ms: None,
        metadata: Value::Null,
    }];
    events.extend((0..31).map(|index| BenchEvent {
        event_id: format!("event_filler_{index}"),
        session_id: format!("session_filler_{index}"),
        actor: "user".to_string(),
        text: format!("Unrelated visible event {index}."),
        event_time_ms: None,
        metadata: Value::Null,
    }));
    events.push(BenchEvent {
        event_id: "event_claim".to_string(),
        session_id: "session_claim".to_string(),
        actor: "user".to_string(),
        text: "プロジェクトの所有者はミナです。".to_string(),
        event_time_ms: None,
        metadata: Value::Null,
    });
    let case = BenchCase {
        benchmark: BenchmarkKind::Memora.as_str().to_string(),
        case_id: "secret_case_id".to_string(),
        memory_stream_id: "session-granular".to_string(),
        checkpoint_sequence: 0,
        task_type: "secret_task_type".to_string(),
        question: "プロジェクトのレビュアーは誰ですか？".to_string(),
        answer: None,
        question_time_ms: Some(30),
        events,
        gold_event_ids: Vec::new(),
        required_exact_tokens: Vec::new(),
        positive_evidence_terms: Vec::new(),
        negative_evidence_terms: Vec::new(),
        eval_questions: Vec::new(),
        metadata: Value::Null,
    };
    let embeddings = EmbeddingLookup::load(&config).unwrap();

    let outputs = crate::runner::run_bench_stream_outputs(&[&case], &config, &embeddings).unwrap();

    assert_eq!(outputs.len(), 1);
    assert_eq!(
        outputs[0]
            .extraction_rows
            .iter()
            .filter(|row| row["generated_record_type"] == "rule")
            .count(),
        1
    );
    assert!(
        outputs[0]
            .extraction_rows
            .iter()
            .any(|row| row["generated_record_type"] == "derived_claim"),
        "extraction rows: {:?}",
        outputs[0].extraction_rows
    );
    assert_eq!(
        outputs[0]
            .extraction_rows
            .iter()
            .filter(|row| row["generated_record_type"] == "derived_claim")
            .count(),
        1
    );
    assert_eq!(
        fs::read_dir(&cache_dir)
            .unwrap()
            .filter_map(Result::ok)
            .count(),
        3
    );
    assert!(fs::read_dir(&cache_dir)
        .unwrap()
        .filter_map(Result::ok)
        .filter_map(|entry| fs::read_to_string(entry.path()).ok())
        .filter_map(|raw| serde_json::from_str::<Value>(&raw).ok())
        .any(|cached| cached["request"]["known_slots"]
            .as_array()
            .is_some_and(|slots| !slots.is_empty())));
    let _ = fs::remove_dir_all(root);
}

#[test]
fn state_selector_uses_only_question_and_scoped_slot_catalog() {
    let _guard = BENCH_TEST_MUTEX.lock().unwrap();
    let root = temp_dir("state_selector_contract");
    let store = crate::util::create_memory_store(&root.join("store"), 3).unwrap();
    let case = BenchCase {
        benchmark: BenchmarkKind::Memora.as_str().to_string(),
        case_id: "secret_case_id".to_string(),
        memory_stream_id: "selector_stream".to_string(),
        checkpoint_sequence: 0,
        task_type: "secret_task_type".to_string(),
        question: "Quel est le contact de facturation actuel ?".to_string(),
        answer: None,
        question_time_ms: Some(20),
        events: Vec::new(),
        gold_event_ids: Vec::new(),
        required_exact_tokens: Vec::new(),
        positive_evidence_terms: Vec::new(),
        negative_evidence_terms: Vec::new(),
        eval_questions: Vec::new(),
        metadata: json!({"secret_metadata": true}),
    };
    let case_scope = scope_for_case(&case);
    let evidence = store
        .ingest_episode(
            finch_memory::EpisodeInput {
                id: Some("episode_billing".to_string()),
                scope: case_scope.clone(),
                visibility: Visibility::Private,
                policy_tags: Vec::new(),
                source_kind: finch_memory::SourceKind::UserMessage,
                actor: finch_memory::ActorKind::User,
                sequence_no: 1,
                event_time_ms: Some(10),
                valid_from_ms: Some(10),
                valid_to_ms: None,
                raw_text: "Le contact de facturation est Mina.".to_string(),
                blob_ref: None,
                mime_type: Some("text/plain".to_string()),
                causal_parent_ids: Vec::new(),
                metadata_json: None,
            },
            10,
            &finch_memory::ChunkOptions::default(),
        )
        .unwrap();
    let claim = finch_memory::create_manual_claim(ManualClaimInput {
        id: Some("claim_billing_contact".to_string()),
        scope: case_scope,
        visibility: Visibility::Private,
        policy_tags: Vec::new(),
        claim_text: "Le contact de facturation est Mina.".to_string(),
        subject: Some("compte".to_string()),
        predicate: Some("contact de facturation".to_string()),
        object_value: Some("Mina".to_string()),
        claim_kind: ClaimKind::Fact,
        cardinality: None,
        polarity: ClaimPolarity::Affirmative,
        source_span_ids: vec![evidence.spans[0].id.clone()],
        source_episode_ids: vec![evidence.episode.id],
        asserted_by: "test".to_string(),
        confidence: Some(1.0),
        observed_at_ms: 10,
        valid_from_ms: Some(10),
        valid_to_ms: None,
    });
    store.append_claim(&claim, None).unwrap();
    let slot_id = store
        .scan_claims(&scope_for_case(&case), 10, None)
        .unwrap()
        .into_iter()
        .find(|stored| stored.id == claim.id)
        .unwrap()
        .slot_id
        .unwrap();
    store
        .add_slot_alias(
            finch_memory::SlotAliasInput {
                id: Some("slot_alias_billing_contact".to_string()),
                scope: scope_for_case(&case),
                visibility: Visibility::Private,
                policy_tags: Vec::new(),
                alias_subject: "abonnement".to_string(),
                alias_predicate: "personne de facturation".to_string(),
                canonical_slot_id: Some(slot_id),
                target_claim_id: None,
                source_claim_ids: vec![claim.id.clone()],
                valid_from_ms: Some(10),
                valid_to_ms: None,
            },
            10,
        )
        .unwrap();
    let config = BenchmarkRunConfig {
        benchmark: BenchmarkKind::Memora,
        input_path: root.join("unused"),
        work_dir: root.join("work"),
        output_path: root.join("unused.jsonl"),
        budgets: vec![1024],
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
        state_selector_command: Some(
            r#"payload=$(cat); if printf '%s' "$payload" | grep -Eq 'secret_case_id|secret_task_type|secret_metadata'; then exit 8; fi; if ! printf '%s' "$payload" | grep -q 'personne de facturation'; then exit 9; fi; slot=$(printf '%s' "$payload" | jq -r '.slots[0].slot_id'); printf '{"selections":[{"slot_id":"%s","view":"timeline","role":"answer_target"}]}' "$slot""#.to_string(),
        ),
        extractor_command: None,
        extractor_cache_dir: Some(root.join("cache")),
        lifecycle_repair: false,
        lifecycle_repair_command: None,
        limit: None,
    };

    let selected = select_state_slots(&store, &case, &config, &[]).unwrap();
    assert_eq!(selected.len(), 1);
    assert!(selected[0].slot_id.starts_with("slot_"));
    assert_eq!(selected[0].view, StateReadView::Timeline);
    assert_eq!(selected[0].role, StateReadRole::AnswerTarget);
    let _ = fs::remove_dir_all(root);
}

#[test]
fn structured_state_targets_preserve_their_view_and_vector_coverage() {
    let target = StateReadSelection {
        slot_id: "slot_facturation".to_string(),
        view: StateReadView::Timeline,
        role: StateReadRole::AnswerTarget,
    };
    let coverage = StateReadSelection {
        slot_id: "slot_履歴".to_string(),
        view: StateReadView::Current,
        role: StateReadRole::Supporting,
    };

    let (targets, coverage_slots) = partition_state_selections(
        vec![target.clone()],
        vec![
            StateReadSelection {
                slot_id: target.slot_id.clone(),
                view: StateReadView::Current,
                role: StateReadRole::Supporting,
            },
            coverage.clone(),
        ],
        true,
    );

    assert_eq!(targets, vec![target]);
    assert_eq!(coverage_slots, vec![coverage]);
}

#[test]
fn state_selector_candidates_keep_direct_dependency_neighbors() {
    let slot = |trigger_ids: &[&str], target_ids: &[&str]| {
        json!({
            "dependency_trigger_slot_ids": trigger_ids,
            "dependency_target_slot_ids": target_ids,
        })
    };
    let mut slots = BTreeMap::from([
        (
            "slot_창고".to_string(),
            slot(&["slot_región"], &["slot_facturation"]),
        ),
        ("slot_región".to_string(), slot(&[], &[])),
        ("slot_facturation".to_string(), slot(&[], &[])),
        ("slot_sin_relación".to_string(), slot(&[], &[])),
    ]);

    retain_state_selector_candidate_neighborhood(&mut slots, &["slot_창고".to_string()]);

    assert_eq!(
        slots.keys().cloned().collect::<Vec<_>>(),
        vec![
            "slot_facturation".to_string(),
            "slot_región".to_string(),
            "slot_창고".to_string(),
        ]
    );
}

#[test]
fn state_selector_candidates_keep_same_subject_lifecycle_slots() {
    let slot = |subject: &str, kinds: &[&str]| {
        json!({
            "subject": subject,
            "state_kinds": kinds,
            "dependency_trigger_slot_ids": [],
            "dependency_target_slot_ids": [],
        })
    };
    let mut slots = BTreeMap::from([
        (
            "slot_atelier_horaire".to_string(),
            slot("atelier", &["current"]),
        ),
        (
            "slot_atelier_contacto".to_string(),
            slot("atelier", &["tombstone"]),
        ),
        (
            "slot_atelier_backup".to_string(),
            slot("atelier", &["derived"]),
        ),
        (
            "slot_bureau_contacto".to_string(),
            slot("bureau", &["tombstone"]),
        ),
        ("slot_sin_relación".to_string(), slot("otro", &["current"])),
    ]);

    retain_state_selector_candidate_neighborhood(&mut slots, &["slot_atelier_horaire".to_string()]);

    assert_eq!(
        slots.keys().cloned().collect::<Vec<_>>(),
        vec![
            "slot_atelier_backup".to_string(),
            "slot_atelier_contacto".to_string(),
            "slot_atelier_horaire".to_string(),
        ]
    );
}

#[test]
fn state_selector_unknown_candidates_preserve_the_full_fallback_catalog() {
    let mut slots = BTreeMap::from([
        ("slot_設定".to_string(), json!({})),
        ("slot_estado".to_string(), json!({})),
    ]);

    retain_state_selector_candidate_neighborhood(&mut slots, &["slot_desconocido".to_string()]);

    assert_eq!(slots.len(), 2);
}

#[test]
fn selector_fast_path_honors_disable_values() {
    assert!(selector_fast_path_enabled(None));
    assert!(selector_fast_path_enabled(Some("1")));
    assert!(selector_fast_path_enabled(Some("true")));
    assert!(!selector_fast_path_enabled(Some("0")));
    assert!(!selector_fast_path_enabled(Some(" 0 ")));
    assert!(!selector_fast_path_enabled(Some("false")));
    assert!(!selector_fast_path_enabled(Some("FALSE")));
    assert!(!selector_fast_path_enabled(Some("no")));
}

#[test]
fn vector_state_becomes_the_target_when_structured_selection_is_empty() {
    let target = StateReadSelection {
        slot_id: "slot_現在".to_string(),
        view: StateReadView::Current,
        role: StateReadRole::Supporting,
    };

    let (targets, coverage) =
        partition_state_selections(Vec::new(), vec![target.clone(), target.clone()], true);

    assert_eq!(
        targets,
        vec![StateReadSelection {
            role: StateReadRole::AnswerTarget,
            ..target.clone()
        }]
    );
    assert!(coverage.is_empty());

    let (no_targets, fallback_coverage) =
        partition_state_selections(Vec::new(), vec![target.clone(), target.clone()], false);
    assert!(no_targets.is_empty());
    assert_eq!(fallback_coverage, vec![target]);
}

#[test]
fn structured_supporting_slots_do_not_become_answer_targets() {
    let answer_target = StateReadSelection {
        slot_id: "slot_responsable".to_string(),
        view: StateReadView::Current,
        role: StateReadRole::AnswerTarget,
    };
    let dependency = StateReadSelection {
        slot_id: "slot_région".to_string(),
        view: StateReadView::Timeline,
        role: StateReadRole::Supporting,
    };

    let (targets, coverage) = partition_state_selections(
        vec![answer_target.clone(), dependency.clone()],
        vec![dependency.clone()],
        true,
    );

    assert_eq!(targets, vec![answer_target]);
    assert_eq!(coverage, vec![dependency]);
}

fn lifecycle_repair_event(event_id: &str, actor: &str, text: &str, at_ms: i64) -> BenchEvent {
    BenchEvent {
        event_id: event_id.to_string(),
        session_id: format!("sesión_{event_id}"),
        actor: actor.to_string(),
        text: text.to_string(),
        event_time_ms: Some(at_ms),
        metadata: json!({}),
    }
}

fn lifecycle_repair_case(
    checkpoint_sequence: usize,
    question_time_ms: i64,
    events: Vec<BenchEvent>,
) -> BenchCase {
    BenchCase {
        benchmark: BenchmarkKind::Memora.as_str().to_string(),
        case_id: "secret_case_id".to_string(),
        memory_stream_id: "lifecycle-repair-stream".to_string(),
        checkpoint_sequence,
        task_type: "secret_task_type".to_string(),
        question: "secret_question_text".to_string(),
        answer: Some("secret_answer_text".to_string()),
        question_time_ms: Some(question_time_ms),
        events,
        gold_event_ids: vec!["secret_gold_event".to_string()],
        required_exact_tokens: Vec::new(),
        positive_evidence_terms: Vec::new(),
        negative_evidence_terms: Vec::new(),
        eval_questions: Vec::new(),
        metadata: json!({"secret_metadata": true}),
    }
}

fn lifecycle_repair_config(
    root: &Path,
    extractor_command: Option<String>,
    lifecycle_repair: bool,
    lifecycle_repair_command: Option<String>,
) -> BenchmarkRunConfig {
    BenchmarkRunConfig {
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
        extractor_command,
        extractor_cache_dir: Some(root.join("cache")),
        lifecycle_repair,
        lifecycle_repair_command,
        limit: None,
    }
}

/// Seeds a dependency rule whose trigger slot still carries only the value asserted with the rule.
///
/// The seeding event states the trigger slot in two languages, so the stored catalog carries an
/// evidence-backed alias surface for the same canonical slot.
fn seed_dependency_rule(
    store: &MemoryStore,
    embeddings: &EmbeddingLookup,
    rule: Value,
    target_claim: Value,
) -> BenchCase {
    let case = lifecycle_repair_case(
        0,
        10,
        vec![lifecycle_repair_event(
            "evento_regla",
            "user",
            "복약은 사용자의 건강 상태에 따라 달라집니다. El estado de salud es recuperación.",
            10,
        )],
    );
    let ingest = ingest_case(store, &case, embeddings).unwrap();
    apply_prepared_extractor(
        store,
        &case,
        &ingest,
        PreparedExtractor {
            response: json!({
                "claims": [
                    {"id":"salud","text":"El estado de salud es recuperación.","subject":"usuario","predicate":"estado de salud","object_value":"recuperación","claim_kind":"fact","polarity":"affirmative","source_event_ids":["evento_regla"],"valid_from_ms":10,"confidence":1.0},
                    target_claim
                ],
                "rules": [rule],
                "corrections": [],
                "entities": [],
                "slot_aliases": [{"id":"alias_salud","alias_subject":"사용자","alias_predicate":"건강 상태","source_claim_id":"salud","target_claim_id":"salud","source_event_ids":["evento_regla"],"valid_from_ms":10}]
            }),
            cache_hit: false,
            latency_ms: 0,
            cache_key: "lifecycle_repair_seed".to_string(),
            request_hash: 11,
        },
    )
    .unwrap();
    case
}

fn seed_waiting_on_change_rule(store: &MemoryStore, embeddings: &EmbeddingLookup) -> BenchCase {
    seed_dependency_rule(
        store,
        embeddings,
        json!({"id":"medicacion_depende_salud","trigger_claim_id":"salud","trigger_subject":"usuario","trigger_predicate":"estado de salud","target_claim_id":"medicacion","target_subject":"usuario","target_predicate":"medicación","target_match":"exact_slot","activation":"on_change","action":"mark_unsupported","value_template":null,"value":null,"source_event_ids":["evento_regla"],"valid_from_ms":10,"confidence":1.0}),
        json!({"id":"medicacion","text":"La medicación actual es Almeda.","subject":"usuario","predicate":"medicación","object_value":"Almeda","claim_kind":"fact","polarity":"affirmative","source_event_ids":["evento_regla"],"valid_from_ms":10,"confidence":1.0}),
    )
}

fn lifecycle_repair_update_case() -> BenchCase {
    lifecycle_repair_case(
        1,
        30,
        vec![
            lifecycle_repair_event(
                "evento_cubierto",
                "user",
                "La reunión semanal se movió al martes.",
                20,
            ),
            lifecycle_repair_event(
                "evento_no_cubierto",
                "user",
                "건강 상태가 완치로 바뀌었습니다.",
                30,
            ),
        ],
    )
}

const LIFECYCLE_REPAIR_PRIMARY_RESPONSE: &str = r#"{"claims":[{"id":"estado","text":"La reunión semanal es el martes.","activation":"active","subject":"equipo","predicate":"día de reunión","object_value":"martes","claim_kind":"fact","polarity":"affirmative","derived":false,"source_event_ids":["evento_cubierto"],"valid_from_ms":20,"valid_to_ms":null,"confidence":1.0}],"rules":[],"corrections":[]}"#;

#[test]
fn lifecycle_repair_is_skipped_without_explicit_configuration() {
    let _guard = BENCH_TEST_MUTEX.lock().unwrap();
    let root = temp_dir("lifecycle_repair_unconfigured");
    let store = crate::util::create_memory_store(&root.join("store"), 3).unwrap();
    let config = lifecycle_repair_config(
        &root,
        Some(format!(
            "cat >/dev/null; printf '%s' '{LIFECYCLE_REPAIR_PRIMARY_RESPONSE}'"
        )),
        false,
        None,
    );
    let embeddings = EmbeddingLookup::load(&config).unwrap();
    seed_waiting_on_change_rule(&store, &embeddings);
    let case = lifecycle_repair_update_case();
    ingest_case(&store, &case, &embeddings).unwrap();

    let prepared = prepare_extractor(&store, &case, &config, None)
        .unwrap()
        .unwrap();

    assert_eq!(prepared.response["claims"].as_array().unwrap().len(), 1);
    assert_eq!(
        prepared.cache_key,
        format!(
            "{}_{}_events_{:016x}",
            EXTRACTOR_PROMPT_VERSION, case.benchmark, prepared.request_hash
        )
    );
    assert!(fs::read_dir(root.join("cache"))
        .unwrap()
        .filter_map(Result::ok)
        .all(|entry| !entry
            .file_name()
            .to_string_lossy()
            .starts_with(LIFECYCLE_REPAIR_PROMPT_VERSION)));
    assert!(
        lifecycle_repair_plan(&store, &case, &prepared.response)
            .unwrap()
            .is_some(),
        "the structural repair trigger holds; only configuration suppressed the call"
    );
    let _ = fs::remove_dir_all(root);
}

#[test]
fn lifecycle_repair_needs_both_uncovered_evidence_and_a_repairable_trigger() {
    let _guard = BENCH_TEST_MUTEX.lock().unwrap();
    let root = temp_dir("lifecycle_repair_trigger_conditions");
    let store = crate::util::create_memory_store(&root.join("store"), 3).unwrap();
    let config = lifecycle_repair_config(&root, None, true, None);
    let embeddings = EmbeddingLookup::load(&config).unwrap();
    let case = lifecycle_repair_update_case();
    let primary_response: Value = serde_json::from_str(LIFECYCLE_REPAIR_PRIMARY_RESPONSE).unwrap();

    assert!(
        lifecycle_repair_plan(&store, &case, &primary_response)
            .unwrap()
            .is_none(),
        "uncovered evidence without any rule must not request repair"
    );

    seed_waiting_on_change_rule(&store, &embeddings);
    ingest_case(&store, &case, &embeddings).unwrap();
    let mut covered_response = primary_response.clone();
    covered_response["claims"]
        .as_array_mut()
        .unwrap()
        .push(json!({
            "id": "salud_cubierta",
            "text": "건강 상태가 완치로 바뀌었습니다.",
            "subject": "usuario",
            "predicate": "estado de salud",
            "object_value": "완치",
            "source_event_ids": ["evento_no_cubierto"],
            "valid_from_ms": 30
        }));
    assert!(
        lifecycle_repair_plan(&store, &case, &covered_response)
            .unwrap()
            .is_none(),
        "a primary response covering every user event must not request repair"
    );

    let plan = lifecycle_repair_plan(&store, &case, &primary_response)
        .unwrap()
        .expect("a repairable trigger plus an uncovered event requests repair");
    assert_eq!(plan.request["phase"], "repair_lifecycle_state");
    assert_eq!(plan.request["events"].as_array().unwrap().len(), 1);
    assert_eq!(plan.request["events"][0]["event_id"], "evento_no_cubierto");
    let repairable = plan.authority["repairable_trigger_slots"]
        .as_array()
        .unwrap();
    assert_eq!(repairable.len(), 1);
    assert_eq!(repairable[0]["subject"], "usuario");
    assert_eq!(repairable[0]["predicate"], "estado de salud");
    assert_eq!(repairable[0]["current_value"], "recuperación");
    let candidates = plan.authority["event_slot_candidates"].as_array().unwrap();
    assert_eq!(candidates.len(), 1);
    assert_eq!(candidates[0]["event_id"], "evento_no_cubierto");
    assert_eq!(
        candidates[0]["slot_ids"].as_array().unwrap(),
        &vec![repairable[0]["slot_id"].clone()]
    );
    for (label, document) in [
        ("repair request", &plan.request),
        ("repair authority", &plan.authority),
    ] {
        let serialized = document.to_string();
        for forbidden in [
            "secret_case_id",
            "secret_task_type",
            "secret_question_text",
            "secret_answer_text",
            "secret_gold_event",
            "secret_metadata",
            "eval_questions",
            "entity_values",
        ] {
            assert!(
                !serialized.contains(forbidden),
                "{label} leaked {forbidden}"
            );
        }
    }
    let _ = fs::remove_dir_all(root);
}

/// Repair extraction reports source surfaces; canonical slot identity stays on the Finch side.
#[test]
fn lifecycle_repair_extraction_never_exposes_a_selectable_slot_catalog() {
    let _guard = BENCH_TEST_MUTEX.lock().unwrap();
    let root = temp_dir("lifecycle_repair_surface_only_request");
    let store = crate::util::create_memory_store(&root.join("store"), 3).unwrap();
    let config = lifecycle_repair_config(&root, None, true, None);
    let embeddings = EmbeddingLookup::load(&config).unwrap();
    seed_waiting_on_change_rule(&store, &embeddings);
    let case = lifecycle_repair_update_case();
    ingest_case(&store, &case, &embeddings).unwrap();
    let primary_response: Value = serde_json::from_str(LIFECYCLE_REPAIR_PRIMARY_RESPONSE).unwrap();

    let plan = lifecycle_repair_plan(&store, &case, &primary_response)
        .unwrap()
        .expect("a fully uncovered multilingual event requests repair");

    assert_eq!(
        plan.request
            .as_object()
            .unwrap()
            .keys()
            .map(String::as_str)
            .collect::<BTreeSet<_>>(),
        BTreeSet::from(["phase", "events", "response_schema"]),
        "the repair model sees visible events and an output shape, nothing else"
    );
    let serialized = plan.request.to_string();
    for forbidden in [
        "slot_id",
        "target_slot_id",
        "repairable_trigger_slots",
        "event_slot_candidates",
    ] {
        assert!(
            !serialized.contains(forbidden),
            "repair request exposed {forbidden}: {serialized}"
        );
    }
    let authorized = plan.authority["event_slot_candidates"][0]["slot_ids"]
        .as_array()
        .unwrap()
        .iter()
        .map(|slot_id| slot_id.as_str().unwrap().to_string())
        .collect::<BTreeSet<_>>();
    assert!(!authorized.is_empty());
    for slot_id in &authorized {
        assert!(
            !serialized.contains(slot_id.as_str()),
            "repair request exposed canonical slot {slot_id}"
        );
    }
    assert_eq!(
        plan.known_slots
            .iter()
            .map(|context| context.slot_id.clone())
            .collect::<BTreeSet<_>>(),
        authorized,
        "binding candidates are limited to the authorized repairable trigger slots"
    );
    assert!(
        plan.known_slots.iter().any(|context| context
            .slot_aliases
            .iter()
            .any(|alias| alias.predicate == "건강 상태" && alias.subject == "사용자")),
        "the restricted catalog keeps the canonical slot's evidence-backed alias surfaces"
    );
    let _ = fs::remove_dir_all(root);
}

#[test]
fn lifecycle_repair_ignores_continuous_projection_rules() {
    let _guard = BENCH_TEST_MUTEX.lock().unwrap();
    let root = temp_dir("lifecycle_repair_continuous_projection");
    let store = crate::util::create_memory_store(&root.join("store"), 3).unwrap();
    let config = lifecycle_repair_config(&root, None, true, None);
    let embeddings = EmbeddingLookup::load(&config).unwrap();
    seed_dependency_rule(
        &store,
        &embeddings,
        json!({"id":"cuidado_sigue_salud","trigger_claim_id":"salud","trigger_subject":"usuario","trigger_predicate":"estado de salud","target_claim_id":"cuidado","target_subject":"usuario","target_predicate":"programa de cuidado","target_match":"exact_slot","activation":"continuous_projection","action":"derive_value","value_template":"programa {value}","value":null,"source_event_ids":["evento_regla"],"valid_from_ms":10,"confidence":1.0}),
        json!({"id":"cuidado","text":"El programa de cuidado es programa recuperación.","subject":"usuario","predicate":"programa de cuidado","object_value":"programa recuperación","claim_kind":"fact","polarity":"affirmative","source_event_ids":["evento_regla"],"valid_from_ms":10,"confidence":1.0}),
    );
    let case = lifecycle_repair_update_case();
    ingest_case(&store, &case, &embeddings).unwrap();
    let primary_response: Value = serde_json::from_str(LIFECYCLE_REPAIR_PRIMARY_RESPONSE).unwrap();

    assert!(!store
        .scan_rules(&scope_for_case(&case), 10, Some(30))
        .unwrap()
        .is_empty());
    assert!(
        repairable_trigger_slots(&store, &case).unwrap().is_empty(),
        "a continuous-projection rule reprojects its target without a repair pass"
    );
    assert!(lifecycle_repair_plan(&store, &case, &primary_response)
        .unwrap()
        .is_none());
    let _ = fs::remove_dir_all(root);
}

/// Event eligibility follows the typed shared-state source authority, not a benchmark actor list.
#[test]
fn lifecycle_repair_admits_every_state_bearing_actor_and_no_assistant_only_event() {
    let _guard = BENCH_TEST_MUTEX.lock().unwrap();
    let root = temp_dir("lifecycle_repair_source_authority");
    let store = crate::util::create_memory_store(&root.join("store"), 3).unwrap();
    let config = lifecycle_repair_config(&root, None, true, None);
    let embeddings = EmbeddingLookup::load(&config).unwrap();
    seed_waiting_on_change_rule(&store, &embeddings);
    let primary_response: Value = serde_json::from_str(LIFECYCLE_REPAIR_PRIMARY_RESPONSE).unwrap();

    for actor in [
        "user",
        "tool",
        "system",
        "external",
        "assistant",
        "ai_agent",
    ] {
        let mut case = lifecycle_repair_update_case();
        for event in &mut case.events {
            event.actor = actor.to_string();
        }
        let plan = lifecycle_repair_plan(&store, &case, &primary_response).unwrap();
        let state_bearing = matches!(
            finch_memory::shared_state_evidence_role([actor_kind(actor)]),
            finch_memory::SharedStateEvidenceRole::StateBearing
        );
        assert_eq!(
            plan.is_some(),
            state_bearing,
            "{actor} events must follow the typed shared-state source authority"
        );
        let Some(plan) = plan else { continue };
        let cited = plan.authority["event_slot_candidates"]
            .as_array()
            .unwrap()
            .iter()
            .map(|candidate| candidate["event_id"].as_str().unwrap())
            .collect::<BTreeSet<_>>();
        assert_eq!(cited, BTreeSet::from(["evento_no_cubierto"]));
        assert_eq!(
            plan.request["events"]
                .as_array()
                .unwrap()
                .iter()
                .map(|event| event["event_id"].as_str().unwrap())
                .collect::<BTreeSet<_>>(),
            cited,
            "only authorized events reach the repair model"
        );
    }
    let _ = fs::remove_dir_all(root);
}

/// A repair authority that authorizes one event for one slot and offers a second slot to no event.
fn lifecycle_repair_authority() -> Value {
    json!({
        "events": [{"event_id": "evento_no_cubierto"}, {"event_id": "evento_cubierto"}],
        "repairable_trigger_slots": [
            {"slot_id": "slot_salud", "current_value": "recuperación", "current_state_text": "El estado de salud es recuperación."},
            {"slot_id": "slot_ajeno", "current_value": "martes", "current_state_text": "La reunión semanal es el martes."}
        ],
        "event_slot_candidates": [{"event_id": "evento_no_cubierto", "slot_ids": ["slot_salud"]}]
    })
}

#[test]
fn lifecycle_repair_namespaces_records_and_rejects_forbidden_output() {
    let repair = |response: Value| PreparedLifecycleRepair {
        authority: lifecycle_repair_authority(),
        response,
        cache_hit: false,
        latency_ms: 0,
        request_hash: 0x0123_4567_89ab_cdef,
    };
    let mut primary = json!({
        "claims": [{"id": "estado", "text": "La reunión semanal es el martes."}],
        "corrections": []
    });

    assert_eq!(
        merge_lifecycle_repair_response(
            &mut primary,
            &repair(json!({
                "claims": [{
                    "id": "estado",
                    "text": "건강 상태가 완치로 바뀌었습니다.",
                    "subject": "usuario",
                    "predicate": "estado de salud",
                    "slot_id": "slot_salud",
                    "object_value": "완치",
                    "source_event_ids": ["evento_no_cubierto", "evento_cubierto"]
                }],
                "corrections": [{
                    "id": "estado",
                    "operation": "mark_stale",
                    "target_type": "claim",
                    "target_ids": ["estado", "otro"],
                    "target_slot_id": null,
                    "source_event_ids": ["evento_no_cubierto"]
                }]
            })),
        )
        .unwrap(),
        2
    );

    let claims = primary["claims"].as_array().unwrap();
    assert_eq!(claims.len(), 2);
    assert_eq!(claims[0]["id"], "estado");
    let repair_claim_id = claims[1]["id"].as_str().unwrap().to_string();
    assert!(repair_claim_id.starts_with("repair_0123456789abcdef_"));
    assert_ne!(repair_claim_id, "estado");
    assert_eq!(claims[1]["slot_id"], "slot_salud");
    assert_eq!(
        claims[1]["source_event_ids"].as_array().unwrap(),
        &vec![Value::String("evento_no_cubierto".to_string())],
        "an event the request never paired with this slot is dropped from the record"
    );
    let correction = &primary["corrections"][0];
    assert_ne!(correction["id"].as_str().unwrap(), "estado");
    assert_eq!(correction["target_ids"][0], Value::String(repair_claim_id));
    assert_eq!(correction["target_ids"].as_array().unwrap().len(), 1);

    for forbidden in [
        json!({"claims": [], "corrections": [], "rules": [{"id": "r"}]}),
        json!({"claims": [], "corrections": [], "entities": [{"id": "e", "entity_type": "t", "canonical_name": "n"}]}),
        json!({"claims": [], "corrections": [], "answer": "no"}),
    ] {
        assert!(merge_lifecycle_repair_response(&mut primary, &repair(forbidden)).is_err());
    }
}

/// The structured frontier, not the binder, decides which event may repair which slot.
#[test]
fn lifecycle_repair_drops_records_outside_the_authorized_event_slot_frontier() {
    let authority = lifecycle_repair_authority();
    let authorized_claim = json!({
        "id": "autorizado",
        "text": "건강 상태가 완치로 바뀌었습니다.",
        "subject": "usuario",
        "predicate": "estado de salud",
        "slot_id": "slot_salud",
        "object_value": "완치",
        "source_event_ids": ["evento_no_cubierto", "evento_cubierto"]
    });
    let unauthorized = json!({
        "claims": [

            {"id": "otro_sujeto", "text": "다른 슬롯.", "subject": "equipo", "predicate": "día de reunión", "slot_id": "slot_ajeno", "object_value": "miércoles", "source_event_ids": ["evento_no_cubierto"]},

            {"id": "otro_evento", "text": "다른 이벤트.", "subject": "usuario", "predicate": "estado de salud", "slot_id": "slot_salud", "object_value": "완치", "source_event_ids": ["evento_cubierto"]},

            {"id": "slot_inventado", "text": "존재하지 않는 슬롯.", "subject": "usuario", "predicate": "estado de salud", "slot_id": "slot_desconocido", "object_value": "완치", "source_event_ids": ["evento_no_cubierto"]},

            {"id": "sin_slot", "text": "슬롯 없음.", "subject": "usuario", "predicate": "estado de salud", "slot_id": null, "object_value": "완치", "source_event_ids": ["evento_no_cubierto"]}
        ],
        "corrections": [
            {"id": "correccion_ajena", "operation": "mark_stale", "target_type": "claim", "target_ids": [], "target_slot_id": "slot_ajeno", "source_event_ids": ["evento_no_cubierto"]},
            {"id": "correccion_evento", "operation": "mark_stale", "target_type": "claim", "target_ids": [], "target_slot_id": "slot_salud", "source_event_ids": ["evento_cubierto"]}
        ]
    });

    let candidates = lifecycle_repair_slot_candidates(&authority, &unauthorized);
    assert!(
        candidates.is_empty(),
        "an unauthorized pair must never become a candidate: {candidates:?}"
    );

    let mut primary = json!({"claims": [], "corrections": []});
    assert_eq!(
        merge_lifecycle_repair_response(
            &mut primary,
            &PreparedLifecycleRepair {
                authority: authority.clone(),
                response: unauthorized,
                cache_hit: false,
                latency_ms: 0,
                request_hash: 1,
            },
        )
        .unwrap(),
        0,
        "unauthorized combinations are dropped, not rebound: {primary}"
    );
    assert!(primary["claims"].as_array().unwrap().is_empty());
    assert!(primary["corrections"].as_array().unwrap().is_empty());

    let orphan_correction = json!({
        "claims": [{"id": "otro_evento", "text": "다른 이벤트.", "subject": "usuario", "predicate": "estado de salud", "slot_id": "slot_salud", "object_value": "완치", "source_event_ids": ["evento_cubierto"]}],
        "corrections": [{"id": "huérfana", "operation": "retract", "target_type": "claim", "target_ids": ["otro_evento"], "target_slot_id": null, "source_event_ids": ["evento_no_cubierto"]}]
    });
    let mut primary = json!({"claims": [], "corrections": []});
    assert_eq!(
        merge_lifecycle_repair_response(
            &mut primary,
            &PreparedLifecycleRepair {
                authority: authority.clone(),
                response: orphan_correction,
                cache_hit: false,
                latency_ms: 0,
                request_hash: 2,
            },
        )
        .unwrap(),
        0
    );

    let candidates = lifecycle_repair_slot_candidates(
        &authority,
        &json!({"claims": [authorized_claim], "corrections": []}),
    );
    assert_eq!(candidates.len(), 1);
    assert_eq!(candidates[0]["candidate_id"], "claim:0");
    assert_eq!(candidates[0]["repair_slot"]["slot_id"], "slot_salud");
    assert_eq!(
        candidates[0]["record"]["source_event_ids"],
        json!(["evento_no_cubierto"]),
        "the decision must not see provenance for an unauthorized event-slot pair"
    );
    assert_eq!(
        candidates[0]["evidence_events"][0]["event_id"],
        "evento_no_cubierto"
    );
}

/// Exact canonical identity wins over an ambiguous surface shared by multiple entities.
#[test]
fn lifecycle_repair_partial_coverage_fails_closed_on_ambiguous_subject_surfaces() {
    let slot =
        |slot_id: &str, entity_id: &str, predicate: &str| finch_memory::RepairableTriggerSlot {
            slot_id: slot_id.to_string(),
            subject_key: "servicio compartido".to_string(),
            predicate_key: predicate.to_string(),
            subject_entity_id: Some(entity_id.to_string()),
            subject: Some("Servicio compartido".to_string()),
            predicate: Some(predicate.to_string()),
            current_value: Some("activo".to_string()),
            current_state_text: format!("Servicio compartido / {predicate}: activo"),
            current_valid_from_ms: Some(10),
            current_observed_at_ms: 10,
        };
    let repairable = vec![
        slot("slot_a_estado", "entidad_a", "estado"),
        slot("slot_a_dueño", "entidad_a", "dueño"),
        slot("slot_b_nivel", "entidad_b", "nivel"),
    ];

    let exact = json!({
        "slot_id": "slot_a_estado",
        "subject": "Servicio compartido",
        "predicate": "estado"
    });
    assert_eq!(
        uncovered_same_subject_slot_ids(&[&exact], &repairable),
        vec!["slot_a_dueño".to_string()],
        "an exact entity-bound record may open sibling slots only on that entity"
    );

    let surface_only = json!({
        "subject": "Servicio compartido",
        "predicate": "estado"
    });
    assert!(
        uncovered_same_subject_slot_ids(&[&surface_only], &repairable).is_empty(),
        "a shared surface without canonical identity must not choose either entity"
    );
}

/// An authorized slot without prior direct state has nothing for a transition to supersede.
#[test]
fn lifecycle_repair_candidates_still_require_prior_slot_state() {
    let authority = json!({
        "events": [{"event_id": "evento_no_cubierto"}],
        "repairable_trigger_slots": [{"slot_id": "slot_vacío", "current_value": null, "current_state_text": ""}],
        "event_slot_candidates": [{"event_id": "evento_no_cubierto", "slot_ids": ["slot_vacío"]}]
    });
    let response = json!({
        "claims": [{
            "id": "sin_estado_previo",
            "text": "건강 상태가 완치로 바뀌었습니다.",
            "subject": "usuario",
            "predicate": "estado de salud",
            "slot_id": "slot_vacío",
            "object_value": "완치",
            "source_event_ids": ["evento_no_cubierto"]
        }],
        "corrections": []
    });

    assert!(lifecycle_repair_slot_candidates(&authority, &response).is_empty());
}

/// Canonical slot identity comes from the binder, never from the repair payload.
#[test]
fn lifecycle_repair_clears_payload_slot_identity_before_binding() {
    let authority = lifecycle_repair_authority();
    let known_slots = vec![repair_binding_context(
        "slot_salud",
        "usuario",
        "estado de salud",
    )];
    let mut response = json!({
        "claims": [{
            "id": "fabricado",
            "text": "건강 상태가 완치로 바뀌었습니다.",
            "subject": "사용자",
            "predicate": "건강 상태",
            "slot_id": "slot_inventado",
            "object_value": "완치",
            "source_event_ids": ["evento_no_cubierto"]
        }],
        "corrections": [{
            "id": "ajena",
            "operation": "mark_stale",
            "target_type": "claim",
            "target_ids": [],
            "target_subject": "사용자",
            "target_predicate": "건강 상태",
            "target_slot_id": "slot_ajeno",
            "source_event_ids": ["evento_no_cubierto"]
        }]
    });

    clear_repair_slot_references(&mut response);

    assert!(response["claims"][0].get("slot_id").is_none());
    assert!(response["corrections"][0].get("target_slot_id").is_none());
    assert!(
        lifecycle_repair_slot_candidates(&authority, &response).is_empty(),
        "an unbound record can never become a candidate"
    );
    let mut primary = json!({"claims": [], "corrections": []});
    assert_eq!(
        merge_lifecycle_repair_response(
            &mut primary,
            &PreparedLifecycleRepair {
                authority: authority.clone(),
                response: response.clone(),
                cache_hit: false,
                latency_ms: 0,
                request_hash: 3,
            },
        )
        .unwrap(),
        0,
        "a fabricated slot cannot bypass binding: {primary}"
    );

    let binding_request = slot_binding_request(&response, &known_slots)
        .expect("surface candidates and a restricted catalog request binding");
    assert!(
        binding_request["candidates"]
            .as_array()
            .unwrap()
            .iter()
            .all(|candidate| candidate.get("slot_id").is_none()),
        "the binder sees surfaces only: {binding_request}"
    );
    assert_eq!(
        apply_slot_binding_response(
            &mut response,
            &binding_request,
            &json!({"bindings": [
                {"candidate_id": "claim:0", "slot_id": "slot_salud"},
                {"candidate_id": "correction:0:target", "slot_id": "slot_salud"}
            ]}),
        )
        .unwrap(),
        2
    );
    assert_eq!(
        lifecycle_repair_slot_candidates(&authority, &response)
            .iter()
            .map(|candidate| candidate["candidate_id"].as_str().unwrap().to_string())
            .collect::<BTreeSet<_>>(),
        BTreeSet::from(["claim:0".to_string(), "correction:0".to_string()])
    );
}

/// Unmatched and ambiguous binder answers leave a candidate unbound, and unbound records are dropped.
#[test]
fn lifecycle_repair_drops_unbound_and_ambiguous_candidates() {
    let authority = lifecycle_repair_authority();
    let known_slots = vec![repair_binding_context(
        "slot_salud",
        "usuario",
        "estado de salud",
    )];
    let surface_claim = |id: &str, predicate: &str| {
        json!({
            "id": id,
            "text": "상태가 바뀌었습니다.",
            "subject": "사용자",
            "predicate": predicate,
            "object_value": "완치",
            "source_event_ids": ["evento_no_cubierto"]
        })
    };
    let mut response = json!({
        "claims": [surface_claim("ambigua", "건강 상태"), surface_claim("desconocida", "다른 속성")],
        "corrections": []
    });
    let binding_request = slot_binding_request(&response, &known_slots).unwrap();

    assert_eq!(
        apply_slot_binding_response(
            &mut response,
            &binding_request,
            &json!({"bindings": [
                {"candidate_id": "claim:0", "slot_id": null},
                {"candidate_id": "claim:1", "slot_id": "slot_fuera_del_catálogo"}
            ]}),
        )
        .unwrap(),
        0
    );

    assert!(lifecycle_repair_slot_candidates(&authority, &response).is_empty());
    let mut primary = json!({"claims": [], "corrections": []});
    assert_eq!(
        merge_lifecycle_repair_response(
            &mut primary,
            &PreparedLifecycleRepair {
                authority,
                response,
                cache_hit: false,
                latency_ms: 0,
                request_hash: 4,
            },
        )
        .unwrap(),
        0,
        "ambiguous and unmatched candidates produce no repair record: {primary}"
    );
}

/// A partially covered event keeps its own subset even when another event widens the catalog.
#[test]
fn lifecycle_repair_rejects_a_partially_covered_event_bound_outside_its_subset() {
    let authority = json!({
        "events": [{"event_id": "evento_parcial"}, {"event_id": "evento_no_cubierto"}],
        "repairable_trigger_slots": [
            {"slot_id": "slot_salud", "current_value": "recuperación", "current_state_text": "El estado de salud es recuperación."},
            {"slot_id": "slot_herramienta", "current_value": "Tablero", "current_state_text": "La herramienta principal es Tablero."}
        ],
        "event_slot_candidates": [
            {"event_id": "evento_parcial", "slot_ids": ["slot_salud"]},
            {"event_id": "evento_no_cubierto", "slot_ids": ["slot_salud", "slot_herramienta"]}
        ]
    });
    let bound_claim = |event_id: &str, slot_id: &str| {
        json!({
            "claims": [{
                "id": "herramienta",
                "text": "주요 도구가 바뀌었습니다.",
                "subject": "equipo",
                "predicate": "herramienta principal",
                "slot_id": slot_id,
                "object_value": "Panel",
                "source_event_ids": [event_id]
            }],
            "corrections": []
        })
    };

    assert!(
        lifecycle_repair_slot_candidates(
            &authority,
            &bound_claim("evento_parcial", "slot_herramienta")
        )
        .is_empty(),
        "a partially covered event may not reach a slot outside its own subset"
    );
    let mut primary = json!({"claims": [], "corrections": []});
    assert_eq!(
        merge_lifecycle_repair_response(
            &mut primary,
            &PreparedLifecycleRepair {
                authority: authority.clone(),
                response: bound_claim("evento_parcial", "slot_herramienta"),
                cache_hit: false,
                latency_ms: 0,
                request_hash: 5,
            },
        )
        .unwrap(),
        0
    );
    assert_eq!(
        lifecycle_repair_slot_candidates(
            &authority,
            &bound_claim("evento_no_cubierto", "slot_herramienta")
        )
        .len(),
        1,
        "the same binding stands for the event the frontier authorized"
    );
}

/// A canonical binding context for one repairable trigger slot.
fn repair_binding_context(
    slot_id: &str,
    subject: &str,
    predicate: &str,
) -> CanonicalSlotBindingContext {
    CanonicalSlotBindingContext {
        slot_id: slot_id.to_string(),
        subject: subject.to_string(),
        predicate: predicate.to_string(),
        cardinality: None,
        subject_entity_id: None,
        entity_type: None,
        canonical_entity_name: None,
        entity_aliases: Vec::new(),
        slot_aliases: vec![SlotSurfaceAlias {
            subject: "사용자".to_string(),
            predicate: "건강 상태".to_string(),
        }],
        temporal_state: Vec::new(),
        dependency_trigger_slot_ids: Vec::new(),
        dependency_target_slot_ids: Vec::new(),
    }
}

/// A recovered source-surface change reaches its canonical slot only through the shared binder.
#[test]
fn lifecycle_repair_binds_a_multilingual_source_surface_change_to_its_canonical_slot() {
    let _guard = BENCH_TEST_MUTEX.lock().unwrap();
    let root = temp_dir("lifecycle_repair_uncovered_trigger");
    let store = crate::util::create_memory_store(&root.join("store"), 3).unwrap();
    let script = root.join("extractor.py");
    fs::write(
        &script,
        r#"import json
import sys

request = json.load(sys.stdin)
phase = request.get("phase")
if phase == "repair_lifecycle_state":
    assert "repairable_trigger_slots" not in request, request
    assert "event_slot_candidates" not in request, request
    event = request["events"][0]
    def surface(record_id, subject, predicate, value, event_ids):
        return {
            "id": record_id,
            "text": event["text"],
            "subject": subject,
            "predicate": predicate,
            "object_value": value,
            "claim_kind": "fact",
            "polarity": "affirmative",
            "source_event_ids": event_ids,
            "valid_from_ms": event["event_time_ms"],
            "valid_to_ms": None,
            "confidence": 1.0
        }
    response = {
        "claims": [
            surface("estado", "사용자", "건강 상태", "완치", [event["event_id"]]),
            surface("estado", "사용자", "건강 상태", "inventado", ["evento_cubierto"]),
            surface("atributo_incorrecto", "사용자", "건강 상태", "sistema de diseño", [event["event_id"]]),
            surface("fuera_del_catálogo", "equipo", "día de reunión", "miércoles", [event["event_id"]])
        ],
        "corrections": []
    }
elif phase == "verify_lifecycle_repair":
    # Exercise recovery: the first gate misses the true transition and over-accepts the other.
    response = {"decisions": [
        {
            "candidate_id": candidate["candidate_id"],
            "accepted": candidate["record"]["object_value"] == "sistema de diseño"
        }
        for candidate in request["candidates"]
    ]}
elif phase == "recover_lifecycle_repair_grounding":
    response = {"decisions": []}
    for candidate in request["candidates"]:
        accepted = candidate["record"]["object_value"] == "완치"
        response["decisions"].append({
            "candidate_id": candidate["candidate_id"],
            "relationship": "same_attribute" if accepted else "unrelated_or_ambiguous",
            "stored_attribute_quote": candidate["repair_slot"]["current_state_text"] if accepted else "",
            "evidence_attribute_quote": candidate["evidence_events"][0]["text"] if accepted else ""
        })
elif phase == "confirm_lifecycle_repair_slot":
    # The slot-centered gate keeps only the value actually stated for the stored attribute.
    response = {"decisions": [
        {
            "candidate_id": candidate["candidate_id"],
            "accepted": candidate["record"]["object_value"] == "완치"
        }
        for candidate in request["candidates"]
    ]}
elif phase == "bind_slots":
    bindings = []
    for candidate in request["candidates"]:
        surface = (candidate["subject"], candidate["predicate"])
        bound = None
        for slot in request["known_slots"]:
            surfaces = [(slot["subject"], slot["predicate"])]
            surfaces.extend(
                (alias["subject"], alias["predicate"]) for alias in slot["slot_aliases"]
            )
            if surface in surfaces:
                bound = slot["slot_id"]
                break
        bindings.append({"candidate_id": candidate["candidate_id"], "slot_id": bound})
    response = {"bindings": bindings}
elif phase == "extract_records":
    response = {
        "supports_slot_binding": True,
        "claims": [{
            "id": "estado",
            "text": "La reunión semanal es el martes.",
            "activation": "active",
            "subject": "equipo",
            "predicate": "día de reunión",
            "object_value": "martes",
            "claim_kind": "fact",
            "polarity": "affirmative",
            "derived": False,
            "source_event_ids": ["evento_cubierto"],
            "valid_from_ms": 20,
            "valid_to_ms": None,
            "confidence": 1.0
        }],
        "rules": [],
        "corrections": []
    }
else:
    raise SystemExit(9)
json.dump(response, sys.stdout, ensure_ascii=False)
"#,
    )
    .unwrap();
    let command = format!("python3 {}", script.display());
    let config = lifecycle_repair_config(&root, Some(command.clone()), true, Some(command));
    let embeddings = EmbeddingLookup::load(&config).unwrap();
    seed_waiting_on_change_rule(&store, &embeddings);
    let case = lifecycle_repair_update_case();
    let ingest = ingest_case(&store, &case, &embeddings).unwrap();
    let health_slot = repairable_slot_id(&store, &case, "estado de salud");
    assert!(
        !store
            .scan_state_records(
                &scope_for_case(&case),
                StateRecordScan {
                    limit: 32,
                    temporal: BiTemporalQuery::valid_at(20)
                }
            )
            .unwrap()
            .iter()
            .any(|record| record.state_kind == StateRecordKind::Unsupported),
        "the dependent slot is supported until the trigger changes"
    );

    let prepared = prepare_extractor(&store, &case, &config, None)
        .unwrap()
        .unwrap();

    let merged_claims = prepared.response["claims"].as_array().unwrap();
    assert_eq!(merged_claims.len(), 2);
    assert_eq!(merged_claims[0]["id"], "estado");
    assert!(merged_claims[1]["id"]
        .as_str()
        .unwrap()
        .starts_with("repair_"));
    assert_eq!(merged_claims[1]["object_value"], "완치");

    let cached = fs::read_dir(root.join("cache"))
        .unwrap()
        .filter_map(Result::ok)
        .map(|entry| {
            (
                entry.file_name().to_string_lossy().into_owned(),
                serde_json::from_str::<Value>(&fs::read_to_string(entry.path()).unwrap()).unwrap(),
            )
        })
        .collect::<Vec<_>>();
    let repair_entries = cached
        .iter()
        .filter(|(name, _)| name.starts_with(LIFECYCLE_REPAIR_PROMPT_VERSION))
        .collect::<Vec<_>>();
    assert_eq!(repair_entries.len(), 1);
    let repair_request = &repair_entries[0].1["request"];
    assert_eq!(repair_request["events"].as_array().unwrap().len(), 1);
    assert_eq!(
        repair_request["events"][0]["event_id"],
        "evento_no_cubierto"
    );
    assert!(
        !repair_request.to_string().contains(health_slot.as_str()),
        "the repair model never saw the canonical slot it repaired"
    );
    let binder_entries = cached
        .iter()
        .filter(|(name, _)| name.starts_with(LIFECYCLE_REPAIR_BINDER_PROMPT_VERSION))
        .collect::<Vec<_>>();
    assert_eq!(binder_entries.len(), 1);
    let binding_request = &binder_entries[0].1["request"];
    assert_eq!(binding_request["phase"], "bind_slots");
    assert_eq!(
        binding_request["known_slots"]
            .as_array()
            .unwrap()
            .iter()
            .map(|slot| slot["slot_id"].as_str().unwrap())
            .collect::<BTreeSet<_>>(),
        BTreeSet::from([health_slot.as_str()]),
        "repair binding sees only the repairable trigger slots this pass authorized"
    );
    assert!(
        binding_request["candidates"]
            .as_array()
            .unwrap()
            .iter()
            .all(|candidate| candidate.get("slot_id").is_none()),
        "repair candidates reach the binder as source surfaces: {binding_request}"
    );
    assert_eq!(
        merged_claims[1]["slot_id"].as_str(),
        Some(health_slot.as_str()),
        "the repaired claim keeps its catalog-proven slot binding"
    );
    let general_binder_entries = cached
        .iter()
        .filter(|(name, _)| name.starts_with(SLOT_BINDER_PROMPT_VERSION))
        .collect::<Vec<_>>();
    assert_eq!(general_binder_entries.len(), 1);
    assert_eq!(
        general_binder_entries[0].1["request"]["candidates"]
            .as_array()
            .unwrap()
            .iter()
            .map(|candidate| candidate["candidate_id"].as_str().unwrap())
            .collect::<BTreeSet<_>>(),
        BTreeSet::from(["claim:0"]),
        "the wider catalog cannot move a record the repair pass already bound"
    );
    let confirmation_entries = cached
        .iter()
        .filter(|(name, _)| name.starts_with(LIFECYCLE_REPAIR_SLOT_CONFIRMER_PROMPT_VERSION))
        .collect::<Vec<_>>();
    assert_eq!(
        confirmation_entries.len(),
        1,
        "one slot-centered pass settles the first-gate accepts: {confirmation_entries:?}"
    );
    let confirmation_request = &confirmation_entries[0].1["request"];
    assert_eq!(
        confirmation_request["phase"],
        "confirm_lifecycle_repair_slot"
    );
    let candidates = confirmation_request["candidates"].as_array().unwrap();
    assert_eq!(candidates.len(), 2, "{confirmation_request}");
    for candidate in candidates {
        assert_eq!(
            candidate["repair_slot"]["slot_id"].as_str(),
            Some(health_slot.as_str()),
            "the decision reasons from the stored slot each candidate bound to"
        );
    }
    assert_eq!(
        candidates
            .iter()
            .map(|candidate| candidate["candidate_id"].as_str().unwrap())
            .collect::<BTreeSet<_>>(),
        BTreeSet::from(["claim:0", "claim:2"]),
        "an unbound record and an unauthorized event never produce a decision"
    );
    let recovery_entries = cached
        .iter()
        .filter(|(name, _)| name.starts_with(LIFECYCLE_REPAIR_GROUNDED_RECOVERY_PROMPT_VERSION))
        .collect::<Vec<_>>();
    assert_eq!(recovery_entries.len(), 1);
    assert_eq!(
        recovery_entries[0].1["request"]["candidates"]
            .as_array()
            .unwrap()
            .iter()
            .map(|candidate| candidate["candidate_id"].as_str().unwrap())
            .collect::<BTreeSet<_>>(),
        BTreeSet::from(["claim:0"]),
        "recovery sees only the true transition the first gate missed"
    );

    let rows = apply_prepared_extractor(&store, &case, &ingest, prepared).unwrap();

    let claim_ids = rows
        .iter()
        .filter(|row| row["generated_record_type"] == "claim")
        .map(|row| row["generated_record_id"].as_str().unwrap().to_string())
        .collect::<BTreeSet<_>>();
    assert_eq!(claim_ids.len(), 2, "rows: {rows:?}");
    assert!(!rows.iter().any(|row| {
        row["external_record_id"]
            .as_str()
            .is_some_and(|id| id.contains("atributo_incorrecto"))
    }));
    assert!(rows
        .iter()
        .any(|row| row["generated_record_type"] == "derived_claim"));
    let scope = scope_for_case(&case);
    let current = store.scan_current_claims(&scope, 32, Some(30)).unwrap();
    let recovered = current
        .iter()
        .find(|claim| claim.object_value.as_deref() == Some("완치"))
        .expect("repair claim reached durable state");
    assert_eq!(
        recovered.slot_id.as_deref(),
        Some(health_slot.as_str()),
        "the recovered Korean surface landed on the canonical slot the Spanish state already holds"
    );
    assert_eq!(recovered.predicate.as_deref(), Some("estado de salud"));
    let states = store
        .scan_state_records(
            &scope,
            StateRecordScan {
                limit: 32,
                temporal: BiTemporalQuery::valid_at(30),
            },
        )
        .unwrap();
    assert!(
        states.iter().any(|record| {
            record.state_kind == StateRecordKind::Unsupported
                && record.predicate.as_deref() == Some("medicación")
        }),
        "dependent slot must lose support after the recovered trigger change: {states:?}"
    );
    let repairable = repairable_trigger_slots(&store, &case).unwrap();
    assert_eq!(
        repairable
            .iter()
            .map(|slot| slot.current_value.as_deref())
            .collect::<Vec<_>>(),
        vec![Some("완치")],
        "a recovered trigger change moves the comparison baseline instead of closing the trigger"
    );
    let _ = fs::remove_dir_all(root);
}

#[test]
fn lifecycle_repair_grounded_recovery_uses_only_first_gate_rejects_and_exact_excerpts() {
    let authority = json!({
        "events": [{
            "event_id": "evento_no_cubierto",
            "text": "健康状態が回復に変わりました。"
        }],
        "repairable_trigger_slots": [{
            "slot_id": "slot_salud",
            "current_value": "en tratamiento",
            "current_state_text": "El estado de salud es en tratamiento."
        }],
        "event_slot_candidates": [{
            "event_id": "evento_no_cubierto",
            "slot_ids": ["slot_salud"]
        }]
    });
    let response = json!({
        "claims": [
            {
                "id": "aceptada",
                "subject": "usuario",
                "predicate": "estado de salud",
                "slot_id": "slot_salud",
                "object_value": "estable",
                "source_event_ids": ["evento_no_cubierto"]
            },
            {
                "id": "recuperable",
                "subject": "利用者",
                "predicate": "健康状態",
                "slot_id": "slot_salud",
                "object_value": "回復",
                "source_event_ids": ["evento_no_cubierto"]
            }
        ],
        "corrections": []
    });
    let verification = lifecycle_repair_verification_request(&authority, &response);
    let recovery = lifecycle_repair_grounded_recovery_request(
        &verification,
        &HashSet::from(["claim:0".to_string()]),
    )
    .unwrap();
    assert_eq!(recovery["phase"], "recover_lifecycle_repair_grounding");
    assert_eq!(recovery["candidates"].as_array().unwrap().len(), 1);
    assert_eq!(recovery["candidates"][0]["candidate_id"], "claim:1");

    let grounded = json!({"decisions": [{
        "candidate_id": "claim:1",
        "relationship": "same_attribute",
        "stored_attribute_quote": "estado de salud",
        "evidence_attribute_quote": "健康状態"
    }]});
    assert_eq!(
        grounded_lifecycle_repair_recoveries(&recovery, &grounded).unwrap(),
        HashSet::from(["claim:1".to_string()])
    );

    for ungrounded in [
        json!({"decisions": [{
            "candidate_id": "claim:1", "relationship": "same_attribute",
            "stored_attribute_quote": "situación médica",
            "evidence_attribute_quote": "健康状態"
        }]}),
        json!({"decisions": [{
            "candidate_id": "claim:1", "relationship": "same_attribute",
            "stored_attribute_quote": "estado de salud",
            "evidence_attribute_quote": "病状"
        }]}),
    ] {
        assert!(
            grounded_lifecycle_repair_recoveries(&recovery, &ungrounded)
                .unwrap()
                .is_empty(),
            "invented excerpts must not recover a candidate: {ungrounded}"
        );
    }
}

#[test]
fn lifecycle_repair_grounded_recovery_fails_closed_on_unusable_decisions() {
    let verification = json!({
        "candidates": [{
            "candidate_id": "claim:0",
            "repair_slot": {"current_state_text": "El estado es activo."},
            "evidence_events": [{"text": "状態が停止に変わりました。"}]
        }]
    });
    let recovery =
        lifecycle_repair_grounded_recovery_request(&verification, &HashSet::new()).unwrap();
    for unusable in [
        json!({}),
        json!({"decisions": [{"candidate_id": "claim:7", "relationship": "unrelated_or_ambiguous"}]}),
        json!({"decisions": [
            {"candidate_id": "claim:0", "relationship": "unrelated_or_ambiguous"},
            {"candidate_id": "claim:0", "relationship": "unrelated_or_ambiguous"}
        ]}),
        json!({"decisions": [{"candidate_id": "claim:0", "relationship": "otro"}]}),
        json!({"decisions": [{
            "candidate_id": "claim:0", "relationship": "same_attribute",
            "stored_attribute_quote": "", "evidence_attribute_quote": "状態"
        }]}),
    ] {
        assert!(
            grounded_lifecycle_repair_recoveries(&recovery, &unusable).is_err(),
            "unusable decisions must fail closed: {unusable}"
        );
    }
}

/// The slot-centered gate sees only candidates accepted by the candidate-centered gate.
#[test]
fn lifecycle_repair_slot_confirmation_reviews_only_first_gate_accepts() {
    let bound_claim = |id: &str, predicate: &str, value: &str| {
        json!({
            "id": id,
            "text": "상태가 바뀌었습니다.",
            "subject": "사용자",
            "predicate": predicate,
            "slot_id": "slot_salud",
            "object_value": value,
            "source_event_ids": ["evento_no_cubierto"]
        })
    };
    let verification = lifecycle_repair_verification_request(
        &lifecycle_repair_authority(),
        &json!({
            "claims": [
                bound_claim("verdadero", "건강 상태", "완치"),
                bound_claim("no_relacionado", "구독 등급", "프리미엄")
            ],
            "corrections": []
        }),
    );
    assert_eq!(verification["candidates"].as_array().unwrap().len(), 2);

    let confirmation = lifecycle_repair_slot_confirmation_request(
        &verification,
        &HashSet::from(["claim:0".to_string()]),
    )
    .unwrap();

    assert_eq!(confirmation["phase"], "confirm_lifecycle_repair_slot");
    let requested = confirmation["candidates"].as_array().unwrap();
    assert_eq!(
        requested.len(),
        1,
        "the second gate excludes a first-gate rejection: {confirmation}"
    );
    assert_eq!(
        requested[0]
            .as_object()
            .unwrap()
            .keys()
            .map(String::as_str)
            .collect::<BTreeSet<_>>(),
        BTreeSet::from([
            "candidate_id",
            "record_type",
            "repair_slot",
            "record",
            "evidence_events"
        ]),
        "the slot-centered request carries nothing beyond the candidate and its own slot"
    );
    assert_eq!(requested[0]["candidate_id"], "claim:0");
    assert_eq!(requested[0]["record_type"], "claim");
    assert_eq!(requested[0]["record"]["id"], "verdadero");
    assert_eq!(requested[0]["repair_slot"]["slot_id"], "slot_salud");
    assert_eq!(
        requested[0]["repair_slot"]["current_value"], "recuperación",
        "the decision reads the state the slot currently holds"
    );
    assert_eq!(
        requested[0]["evidence_events"][0]["event_id"],
        "evento_no_cubierto"
    );
    let serialized = confirmation.to_string();
    for withheld in ["no_relacionado", "구독 등급", "slot_ajeno"] {
        assert!(
            !serialized.contains(withheld),
            "another candidate and an unoffered slot stay out of the request: {serialized}"
        );
    }

    assert!(
        lifecycle_repair_slot_confirmation_request(&verification, &HashSet::new()).is_none(),
        "no first-gate accept means no second model call"
    );
}

/// The slot-centered decision fails closed on every unusable answer.
#[test]
fn lifecycle_repair_slot_confirmation_fails_closed_on_unusable_decisions() {
    let verification = lifecycle_repair_verification_request(
        &lifecycle_repair_authority(),
        &json!({
            "claims": [{
                "id": "verdadero",
                "text": "건강 상태가 완치로 바뀌었습니다.",
                "subject": "사용자",
                "predicate": "건강 상태",
                "slot_id": "slot_salud",
                "object_value": "완치",
                "source_event_ids": ["evento_no_cubierto"]
            }],
            "corrections": []
        }),
    );
    let confirmation = lifecycle_repair_slot_confirmation_request(
        &verification,
        &HashSet::from(["claim:0".to_string()]),
    )
    .unwrap();

    for unusable in [
        json!({}),
        json!({"decisions": {"claim:0": true}}),
        json!({"decisions": [{"accepted": true}]}),
        json!({"decisions": [{"candidate_id": "claim:7", "accepted": true}]}),
        json!({"decisions": [
            {"candidate_id": "claim:0", "accepted": true},
            {"candidate_id": "claim:0", "accepted": false}
        ]}),
        json!({"decisions": [{"candidate_id": "claim:0", "accepted": "sí"}]}),
    ] {
        assert!(
            confirmed_lifecycle_repair_slot_candidates(&confirmation, &unusable).is_err(),
            "an unusable confirmation answer must not confirm anything: {unusable}"
        );
    }
    assert!(
        confirmed_lifecycle_repair_slot_candidates(&confirmation, &json!({"decisions": []}))
            .unwrap()
            .is_empty(),
        "a candidate the answer never decided is never confirmed"
    );
    assert_eq!(
        confirmed_lifecycle_repair_slot_candidates(
            &confirmation,
            &json!({"decisions": [{"candidate_id": "claim:0", "accepted": true}]})
        )
        .unwrap(),
        HashSet::from(["claim:0".to_string()])
    );
}

/// A same-entity transition bound to an unrelated stored slot is dropped by its own decision.
///
/// Both records state a change, which is the reading that let an unrelated property reach a stored
/// slot. The slot-centered decision, taken from the stored attribute outward, drops it.
#[test]
fn lifecycle_repair_slot_confirmation_rejects_an_unrelated_same_entity_transition() {
    let _guard = BENCH_TEST_MUTEX.lock().unwrap();
    let root = temp_dir("lifecycle_repair_slot_confirmation");
    let store = crate::util::create_memory_store(&root.join("store"), 3).unwrap();
    let script = root.join("extractor.py");
    fs::write(
        &script,
        r##"import json
import sys

request = json.load(sys.stdin)
phase = request.get("phase")
if phase == "extract_records":
    response = {
        "supports_slot_binding": True,
        "claims": [{
            "id": "estado",
            "text": "La reunión semanal es el martes.",
            "activation": "active",
            "subject": "equipo",
            "predicate": "día de reunión",
            "object_value": "martes",
            "claim_kind": "fact",
            "polarity": "affirmative",
            "derived": False,
            "source_event_ids": ["evento_cubierto"],
            "valid_from_ms": 20,
            "valid_to_ms": None,
            "confidence": 1.0
        }],
        "rules": [],
        "corrections": []
    }
elif phase == "repair_lifecycle_state":
    event = request["events"][0]
    def surface(record_id, predicate, value):
        return {
            "id": record_id,
            "text": event["text"],
            "subject": "사용자",
            "predicate": predicate,
            "object_value": value,
            "claim_kind": "fact",
            "polarity": "affirmative",
            "source_event_ids": [event["event_id"]],
            "valid_from_ms": event["event_time_ms"],
            "valid_to_ms": None,
            "confidence": 1.0
        }
    response = {
        "claims": [
            surface("salud", "건강 상태", "완치"),
            surface("suscripción", "구독 등급", "프리미엄")
        ],
        "corrections": []
    }
elif phase == "bind_slots":
    bindings = []
    for candidate in request["candidates"]:
        endpoint = (candidate["subject"], candidate["predicate"])
        bound = None
        for slot in request["known_slots"]:
            surfaces = [(slot["subject"], slot["predicate"])]
            surfaces.extend(
                (alias["subject"], alias["predicate"]) for alias in slot["slot_aliases"]
            )
            # The unrelated attribute is deliberately over-bound onto the stored health slot.
            over_bound = (
                candidate["predicate"] == "구독 등급"
                and slot["predicate"] == "estado de salud"
            )
            if endpoint in surfaces or over_bound:
                bound = slot["slot_id"]
                break
        bindings.append({"candidate_id": candidate["candidate_id"], "slot_id": bound})
    response = {"bindings": bindings}
elif phase == "verify_lifecycle_repair":
    # Exercise the second gate by allowing both bound candidates through the first gate.
    response = {"decisions": [
        {"candidate_id": candidate["candidate_id"], "accepted": True}
        for candidate in request["candidates"]
    ]}
elif phase == "confirm_lifecycle_repair_slot":
    # Stands in for the model: the stored slot holds one attribute, named per source language.
    stored_attribute = {"estado de salud", "건강 상태"}
    response = {"decisions": []}
    for candidate in request["candidates"]:
        assert candidate["repair_slot"]["current_value"], candidate
        response["decisions"].append({
            "candidate_id": candidate["candidate_id"],
            "accepted": candidate["record"]["predicate"] in stored_attribute
        })
else:
    raise SystemExit(9)
json.dump(response, sys.stdout, ensure_ascii=False)
"##,
    )
    .unwrap();
    let command = format!("python3 {}", script.display());
    let config = lifecycle_repair_config(&root, Some(command.clone()), true, Some(command));
    let embeddings = EmbeddingLookup::load(&config).unwrap();
    seed_waiting_on_change_rule(&store, &embeddings);
    let case = lifecycle_repair_case(
        1,
        30,
        vec![
            lifecycle_repair_event(
                "evento_cubierto",
                "user",
                "La reunión semanal se movió al martes.",
                20,
            ),
            lifecycle_repair_event(
                "evento_no_cubierto",
                "user",
                "건강 상태가 완치로 바뀌었고 구독 등급도 프리미엄으로 바뀌었습니다.",
                30,
            ),
        ],
    );
    let ingest = ingest_case(&store, &case, &embeddings).unwrap();
    let health_slot = repairable_slot_id(&store, &case, "estado de salud");

    let prepared = prepare_extractor(&store, &case, &config, None)
        .unwrap()
        .unwrap();

    let merged_claims = prepared.response["claims"].as_array().unwrap();
    assert_eq!(
        merged_claims
            .iter()
            .map(|claim| claim["object_value"].as_str().unwrap_or_default())
            .collect::<Vec<_>>(),
        vec!["martes", "완치"],
        "only the transition that changes the stored slot survives: {merged_claims:?}"
    );
    assert_eq!(
        merged_claims[1]["slot_id"].as_str(),
        Some(health_slot.as_str())
    );

    let confirmation_requests =
        cached_requests(&root, LIFECYCLE_REPAIR_SLOT_CONFIRMER_PROMPT_VERSION);
    assert_eq!(
        confirmation_requests.len(),
        1,
        "one slot-centered pass reviews both first-gate accepts: {confirmation_requests:?}"
    );
    let confirmation_request = &confirmation_requests[0];
    assert_eq!(
        confirmation_request["phase"],
        "confirm_lifecycle_repair_slot"
    );
    let candidates = confirmation_request["candidates"].as_array().unwrap();
    assert_eq!(candidates.len(), 2, "{confirmation_request}");
    for candidate in candidates {
        assert_eq!(
            candidate["repair_slot"]["slot_id"].as_str(),
            Some(health_slot.as_str())
        );
        assert_eq!(candidate["repair_slot"]["current_value"], "recuperación");
        assert_eq!(
            candidate["evidence_events"]
                .as_array()
                .unwrap()
                .iter()
                .map(|event| event["event_id"].as_str().unwrap())
                .collect::<Vec<_>>(),
            vec!["evento_no_cubierto"],
            "a decision sees only the visible events its candidate cites"
        );
    }
    assert_eq!(
        candidates
            .iter()
            .map(|candidate| candidate["candidate_id"].as_str().unwrap())
            .collect::<BTreeSet<_>>(),
        BTreeSet::from(["claim:0", "claim:1"])
    );

    apply_prepared_extractor(&store, &case, &ingest, prepared).unwrap();

    let scope = scope_for_case(&case);
    let current = store.scan_current_claims(&scope, 32, Some(30)).unwrap();
    assert!(
        current.iter().any(|claim| {
            claim.slot_id.as_deref() == Some(health_slot.as_str())
                && claim.object_value.as_deref() == Some("완치")
        }),
        "the true multilingual same-slot transition still reaches durable state: {current:?}"
    );
    assert!(
        !current
            .iter()
            .any(|claim| claim.object_value.as_deref() == Some("프리미엄")),
        "the unrelated transition never mutated the stored slot: {current:?}"
    );
    let _ = fs::remove_dir_all(root);
}

/// A pass that produced no candidate ends without spending a slot-confirmation call.
#[test]
fn lifecycle_repair_skips_slot_confirmation_without_candidates() {
    let _guard = BENCH_TEST_MUTEX.lock().unwrap();
    let root = temp_dir("lifecycle_repair_no_candidates");
    let store = crate::util::create_memory_store(&root.join("store"), 3).unwrap();
    let script = root.join("extractor.py");
    fs::write(
        &script,
        format!(
            r##"import json
import sys

request = json.load(sys.stdin)
phase = request.get("phase")
if phase == "extract_records":
    response = json.loads(r'{LIFECYCLE_REPAIR_PRIMARY_RESPONSE}')
    response["supports_slot_binding"] = True
elif phase == "repair_lifecycle_state":
    event = request["events"][0]
    response = {{"claims": [{{
        "id": "otro_atributo",
        "text": event["text"],
        "subject": "사용자",
        "predicate": "다른 속성",
        "object_value": "완치",
        "claim_kind": "fact",
        "polarity": "affirmative",
        "source_event_ids": [event["event_id"]],
        "valid_from_ms": event["event_time_ms"],
        "valid_to_ms": None,
        "confidence": 1.0
    }}], "corrections": []}}
elif phase == "bind_slots":
    bindings = []
    for candidate in request["candidates"]:
        endpoint = (candidate["subject"], candidate["predicate"])
        bound = None
        for slot in request["known_slots"]:
            surfaces = [(slot["subject"], slot["predicate"])]
            surfaces.extend(
                (alias["subject"], alias["predicate"]) for alias in slot["slot_aliases"]
            )
            if endpoint in surfaces:
                bound = slot["slot_id"]
                break
        bindings.append({{"candidate_id": candidate["candidate_id"], "slot_id": bound}})
    response = {{"bindings": bindings}}
elif phase == "confirm_lifecycle_repair_slot":
    raise SystemExit("a pass without candidates must not ask for a decision")
else:
    raise SystemExit(9)
json.dump(response, sys.stdout, ensure_ascii=False)
"##
        ),
    )
    .unwrap();
    let command = format!("python3 {}", script.display());
    let config = lifecycle_repair_config(&root, Some(command.clone()), true, Some(command));
    let embeddings = EmbeddingLookup::load(&config).unwrap();
    seed_waiting_on_change_rule(&store, &embeddings);
    let case = lifecycle_repair_update_case();
    ingest_case(&store, &case, &embeddings).unwrap();

    let prepared = prepare_extractor(&store, &case, &config, None)
        .unwrap()
        .unwrap();

    assert_eq!(
        prepared.response["claims"].as_array().unwrap().len(),
        1,
        "an unbound repair record never merges: {}",
        prepared.response
    );
    assert!(
        cached_requests(&root, LIFECYCLE_REPAIR_SLOT_CONFIRMER_PROMPT_VERSION).is_empty(),
        "no slot-centered request is made when the pass produced no candidate"
    );
    let _ = fs::remove_dir_all(root);
}

/// The cached requests written by the phase with this prompt version, in candidate order.
fn cached_requests(root: &Path, prompt_version: &str) -> Vec<Value> {
    let mut requests = fs::read_dir(root.join("cache"))
        .unwrap()
        .filter_map(Result::ok)
        .filter(|entry| {
            entry
                .file_name()
                .to_string_lossy()
                .starts_with(prompt_version)
        })
        .map(|entry| {
            let mut cached =
                serde_json::from_str::<Value>(&fs::read_to_string(entry.path()).unwrap()).unwrap();
            cached["request"].take()
        })
        .collect::<Vec<_>>();
    requests.sort_by_key(|request| request["candidates"][0]["candidate_id"].to_string());
    requests
}

#[test]
fn lifecycle_repair_cache_only_run_reports_a_precise_cache_miss() {
    let _guard = BENCH_TEST_MUTEX.lock().unwrap();
    let root = temp_dir("lifecycle_repair_cache_only");
    let store = crate::util::create_memory_store(&root.join("store"), 3).unwrap();
    let config = lifecycle_repair_config(
        &root,
        Some(format!(
            "cat >/dev/null; printf '%s' '{LIFECYCLE_REPAIR_PRIMARY_RESPONSE}'"
        )),
        true,
        None,
    );
    let embeddings = EmbeddingLookup::load(&config).unwrap();
    seed_waiting_on_change_rule(&store, &embeddings);
    let case = lifecycle_repair_update_case();
    ingest_case(&store, &case, &embeddings).unwrap();

    let Err(err) = prepare_extractor(&store, &case, &config, None) else {
        panic!("configured repair without a cached response must fail");
    };

    assert!(
        err.to_string().contains("lifecycle repair cache miss"),
        "unexpected error: {err}"
    );
    let _ = fs::remove_dir_all(root);
}

/// Seeds an active `on_change` rule whose trigger slot carries directly asserted current state.
fn seed_on_change_trigger(
    store: &MemoryStore,
    embeddings: &EmbeddingLookup,
    event_id: &str,
    subject: &str,
    trigger: (&str, &str),
    target: (&str, &str),
) {
    let case = lifecycle_repair_case(
        0,
        10,
        vec![lifecycle_repair_event(
            event_id,
            "user",
            "依存関係のある設定を記録します。",
            10,
        )],
    );
    let ingest = ingest_case(store, &case, embeddings).unwrap();
    let (trigger_predicate, trigger_value) = trigger;
    let (target_predicate, target_value) = target;
    apply_prepared_extractor(
        store,
        &case,
        &ingest,
        PreparedExtractor {
            response: json!({
                "claims": [
                    {"id": format!("disparador_{event_id}"), "text": format!("{subject} / {trigger_predicate}: {trigger_value}"), "subject": subject, "predicate": trigger_predicate, "object_value": trigger_value, "claim_kind": "fact", "polarity": "affirmative", "source_event_ids": [event_id], "valid_from_ms": 10, "confidence": 1.0},
                    {"id": format!("dependiente_{event_id}"), "text": format!("{subject} / {target_predicate}: {target_value}"), "subject": subject, "predicate": target_predicate, "object_value": target_value, "claim_kind": "fact", "polarity": "affirmative", "source_event_ids": [event_id], "valid_from_ms": 10, "confidence": 1.0}
                ],
                "rules": [{"id": format!("regla_{event_id}"), "trigger_claim_id": format!("disparador_{event_id}"), "trigger_subject": subject, "trigger_predicate": trigger_predicate, "target_claim_id": format!("dependiente_{event_id}"), "target_subject": subject, "target_predicate": target_predicate, "target_match": "exact_slot", "activation": "on_change", "action": "mark_unsupported", "value_template": null, "value": null, "source_event_ids": [event_id], "valid_from_ms": 10, "confidence": 1.0}],
                "corrections": [],
                "entities": [],
                "slot_aliases": []
            }),
            cache_hit: false,
            latency_ms: 0,
            cache_key: format!("seed_{event_id}"),
            request_hash: 21,
        },
    )
    .unwrap();
}

/// The slot IDs a repair pass authorizes for one event.
fn authorized_slot_ids(authority: &Value, event_id: &str) -> BTreeSet<String> {
    authority["event_slot_candidates"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|candidate| candidate["event_id"] == event_id)
        .flat_map(|candidate| candidate["slot_ids"].as_array().unwrap())
        .map(|slot_id| slot_id.as_str().unwrap().to_string())
        .collect()
}

/// The repairable trigger slot whose predicate matches, as the seeded catalog exposes it.
fn repairable_slot_id(store: &MemoryStore, case: &BenchCase, predicate: &str) -> String {
    repairable_trigger_slots(store, case)
        .unwrap()
        .into_iter()
        .find(|slot| slot.predicate.as_deref() == Some(predicate))
        .unwrap_or_else(|| panic!("no repairable trigger slot for {predicate}"))
        .slot_id
}

/// `on_change` rules apply to every proven transition, so one repaired change cannot be the last.
#[test]
fn lifecycle_repair_keeps_a_trigger_repairable_after_an_earlier_transition() {
    let _guard = BENCH_TEST_MUTEX.lock().unwrap();
    let root = temp_dir("lifecycle_repair_repeated_transition");
    let store = crate::util::create_memory_store(&root.join("store"), 3).unwrap();
    let config = lifecycle_repair_config(&root, None, true, None);
    let embeddings = EmbeddingLookup::load(&config).unwrap();
    seed_waiting_on_change_rule(&store, &embeddings);

    let first_change = lifecycle_repair_case(
        1,
        20,
        vec![lifecycle_repair_event(
            "evento_primera_transición",
            "user",
            "건강 상태가 회복으로 바뀌었습니다.",
            20,
        )],
    );
    let ingest = ingest_case(&store, &first_change, &embeddings).unwrap();
    apply_prepared_extractor(
        &store,
        &first_change,
        &ingest,
        PreparedExtractor {
            response: json!({
                "claims": [{"id":"salud_primera","text":"건강 상태가 회복으로 바뀌었습니다.","subject":"usuario","predicate":"estado de salud","object_value":"회복","claim_kind":"fact","polarity":"affirmative","source_event_ids":["evento_primera_transición"],"valid_from_ms":20,"confidence":1.0}],
                "rules": [],
                "corrections": [],
                "entities": [],
                "slot_aliases": []
            }),
            cache_hit: false,
            latency_ms: 0,
            cache_key: "lifecycle_repair_first_transition".to_string(),
            request_hash: 31,
        },
    )
    .unwrap();

    let case = lifecycle_repair_update_case();
    let repairable = repairable_trigger_slots(&store, &case).unwrap();
    assert_eq!(repairable.len(), 1);
    assert_eq!(
        repairable[0].current_value.as_deref(),
        Some("회복"),
        "the comparison baseline moves to the newest directly asserted state"
    );

    let primary_response: Value = serde_json::from_str(LIFECYCLE_REPAIR_PRIMARY_RESPONSE).unwrap();
    let plan = lifecycle_repair_plan(&store, &case, &primary_response)
        .unwrap()
        .expect("a second omitted transition on the same trigger stays repairable");
    assert_eq!(
        authorized_slot_ids(&plan.authority, "evento_no_cubierto"),
        BTreeSet::from([repairable[0].slot_id.clone()])
    );
    let _ = fs::remove_dir_all(root);
}

/// A multi-fact event that primary extraction captured only in part keeps a bounded frontier.
#[test]
fn lifecycle_repair_offers_a_partially_captured_event_only_uncovered_same_subject_slots() {
    let _guard = BENCH_TEST_MUTEX.lock().unwrap();
    let root = temp_dir("lifecycle_repair_partial_coverage");
    let store = crate::util::create_memory_store(&root.join("store"), 3).unwrap();
    let config = lifecycle_repair_config(&root, None, true, None);
    let embeddings = EmbeddingLookup::load(&config).unwrap();
    seed_on_change_trigger(
        &store,
        &embeddings,
        "evento_regla_persona",
        "usuario",
        ("estado de salud", "recuperación"),
        ("medicación", "Almeda"),
    );
    seed_on_change_trigger(
        &store,
        &embeddings,
        "evento_regla_equipo",
        "equipo",
        ("herramienta principal", "Tablero"),
        ("acceso", "completo"),
    );

    let case = lifecycle_repair_case(
        2,
        30,
        vec![lifecycle_repair_event(
            "evento_parcial",
            "user",
            "회의는 화요일로 옮겼고 건강 상태는 완치로 바뀌었습니다.",
            30,
        )],
    );
    let health_slot = repairable_slot_id(&store, &case, "estado de salud");
    let tool_slot = repairable_slot_id(&store, &case, "herramienta principal");
    assert_ne!(health_slot, tool_slot);

    let partial = json!({
        "claims": [{"id":"reunión","text":"회의는 화요일입니다.","subject":"usuario","predicate":"día de reunión","object_value":"martes","claim_kind":"fact","polarity":"affirmative","source_event_ids":["evento_parcial"],"valid_from_ms":30,"confidence":1.0}],
        "rules": [],
        "corrections": []
    });
    let plan = lifecycle_repair_plan(&store, &case, &partial)
        .unwrap()
        .expect("a partially captured event may still repair its own subject");
    assert_eq!(
        authorized_slot_ids(&plan.authority, "evento_parcial"),
        BTreeSet::from([health_slot.clone()]),
        "an unrelated subject's trigger slot must stay out of the frontier"
    );
    assert_eq!(
        plan.known_slots
            .iter()
            .map(|context| context.slot_id.clone())
            .collect::<BTreeSet<_>>(),
        BTreeSet::from([health_slot.clone()]),
        "binding cannot even offer a slot this event may not repair"
    );

    let mut covered = partial.clone();
    covered["claims"].as_array_mut().unwrap().push(json!({
        "id":"salud","text":"건강 상태가 완치로 바뀌었습니다.","subject":" Usuario ","predicate":"Estado  de Salud","object_value":"완치","source_event_ids":["evento_parcial"],"valid_from_ms":30
    }));
    assert!(
        lifecycle_repair_plan(&store, &case, &covered)
            .unwrap()
            .is_none(),
        "a slot the event already covered must not be repaired again"
    );

    let mut bound = partial.clone();
    bound["claims"].as_array_mut().unwrap().push(json!({
        "id":"salud","text":"건강 상태가 완치로 바뀌었습니다.","subject":"사용자","predicate":"건강 상태","slot_id":health_slot,"object_value":"완치","source_event_ids":["evento_parcial"],"valid_from_ms":30
    }));
    assert!(lifecycle_repair_plan(&store, &case, &bound)
        .unwrap()
        .is_none());

    let corrected = json!({
        "claims": [],
        "rules": [],
        "corrections": [{"id":"retirada","operation":"retract","target_type":"claim","target_ids":[],"target_subject":"equipo","target_predicate":"acceso","source_event_ids":["evento_parcial"],"effective_at_ms":30}]
    });
    let plan = lifecycle_repair_plan(&store, &case, &corrected)
        .unwrap()
        .expect("a correction's subject opens that subject's uncovered trigger slots");
    assert_eq!(
        authorized_slot_ids(&plan.authority, "evento_parcial"),
        BTreeSet::from([tool_slot])
    );
    let _ = fs::remove_dir_all(root);
}

/// Only claims and corrections prove that an event's state changes were captured.
#[test]
fn lifecycle_repair_treats_primary_entities_aliases_and_rules_as_no_lifecycle_coverage() {
    let _guard = BENCH_TEST_MUTEX.lock().unwrap();
    let root = temp_dir("lifecycle_repair_non_state_coverage");
    let store = crate::util::create_memory_store(&root.join("store"), 3).unwrap();
    let config = lifecycle_repair_config(&root, None, true, None);
    let embeddings = EmbeddingLookup::load(&config).unwrap();
    seed_on_change_trigger(
        &store,
        &embeddings,
        "evento_regla_persona",
        "usuario",
        ("estado de salud", "recuperación"),
        ("medicación", "Almeda"),
    );
    seed_on_change_trigger(
        &store,
        &embeddings,
        "evento_regla_equipo",
        "equipo",
        ("herramienta principal", "Tablero"),
        ("acceso", "completo"),
    );

    let case = lifecycle_repair_case(
        2,
        30,
        vec![lifecycle_repair_event(
            "evento_solo_identidad",
            "user",
            "健康状態が完治に変わりました。",
            30,
        )],
    );
    let every_slot = repairable_trigger_slots(&store, &case)
        .unwrap()
        .into_iter()
        .map(|slot| slot.slot_id)
        .collect::<BTreeSet<_>>();
    assert_eq!(every_slot.len(), 2);

    let identity_only = json!({
        "claims": [],
        "rules": [{"id":"regla","trigger_subject":"usuario","trigger_predicate":"estado de salud","target_subject":"usuario","target_predicate":"medicación","activation":"on_change","action":"mark_unsupported","source_event_ids":["evento_solo_identidad"]}],
        "corrections": [],
        "entities": [{"id":"entidad","entity_type":"person","canonical_name":"사용자","aliases":["usuario"],"source_event_ids":["evento_solo_identidad"]}],
        "slot_aliases": [{"id":"alias","alias_subject":"사용자","alias_predicate":"건강 상태","source_event_ids":["evento_solo_identidad"]}]
    });
    let plan = lifecycle_repair_plan(&store, &case, &identity_only)
        .unwrap()
        .expect("entities, aliases, and rules do not capture a state change");
    assert_eq!(
        authorized_slot_ids(&plan.authority, "evento_solo_identidad"),
        every_slot
    );
    let _ = fs::remove_dir_all(root);
}

#[test]
fn dependency_rule_repair_only_reviews_rule_uncovered_grounded_endpoints() {
    let root = temp_dir("dependency_rule_repair_request");
    let store = crate::util::create_memory_store(&root.join("store"), 3).unwrap();
    let case = lifecycle_repair_case(
        0,
        20,
        vec![
            lifecycle_repair_event(
                "evento_dependencia",
                "user",
                "배포 지역이 바뀌면 도구 설정을 다시 확인해야 합니다.",
                10,
            ),
            lifecycle_repair_event(
                "evento_con_regla",
                "user",
                "El calendario depende del turno.",
                20,
            ),
        ],
    );
    let primary = json!({
        "claims": [
            {"id":"region","subject":"배포","predicate":"지역","object_value":"동부","activation":"active","source_event_ids":["evento_dependencia"]},
            {"id":"configuracion","subject":"도구","predicate":"설정","object_value":"안정","activation":"active","source_event_ids":["evento_dependencia"]}
        ],
        "rules": [{
            "trigger_subject":"turno","trigger_predicate":"valor",
            "target_subject":"calendario","target_predicate":"valor",
            "activation":"on_change","action":"mark_unsupported",
            "value_template":null,"value":null,"source_event_ids":["evento_con_regla"]
        }],
        "corrections": []
    });

    let request = dependency_rule_repair_request(&store, &case, &primary)
        .unwrap()
        .expect("two known claim endpoints and uncovered evidence request rule repair");

    assert_eq!(request["phase"], "repair_dependency_rules");
    assert_eq!(request["events"].as_array().unwrap().len(), 1);
    assert_eq!(request["events"][0]["event_id"], "evento_dependencia");
    assert_eq!(request["extracted_claims"].as_array().unwrap().len(), 2);
    let serialized = request.to_string();
    for forbidden in [
        "secret_case_id",
        "secret_task_type",
        "secret_question_text",
        "secret_answer_text",
        "secret_gold_event",
        "secret_metadata",
        "entity_values",
        "evidence_session_indices",
    ] {
        assert!(
            !serialized.contains(forbidden),
            "request leaked {forbidden}"
        );
    }

    let mut covered = primary.clone();
    covered["rules"]
        .as_array_mut()
        .unwrap()
        .push(json!({"source_event_ids":["evento_dependencia"]}));
    assert!(dependency_rule_repair_request(&store, &case, &covered)
        .unwrap()
        .is_none());
    let disabled = lifecycle_repair_config(&root, None, false, None);
    assert!(
        prepare_dependency_rule_repair(&store, &case, &disabled, &primary)
            .unwrap()
            .is_none(),
        "neither the repair flag nor a repair command is configured"
    );
    assert!(
        !disabled.extractor_cache_dir.as_ref().unwrap().exists(),
        "the disabled gate reached no cache and no command"
    );
    let _ = fs::remove_dir_all(root);
}

#[test]
fn dependency_rule_repair_runs_with_only_a_repair_command_configured() {
    let root = temp_dir("dependency_rule_repair_command_only");
    let store = crate::util::create_memory_store(&root.join("store"), 3).unwrap();
    let script = root.join("repair.py");
    fs::write(
        &script,
        r#"import json
import sys

request = json.load(sys.stdin)
phase = request.get("phase")
if phase == "repair_dependency_rules":
    response = {"rules":[
        {
            "id":"regla_configuracion","trigger_claim_id":"region","trigger_slot_id":None,
            "trigger_subject":"배포","trigger_predicate":"지역",
            "target_claim_id":"configuracion","target_slot_id":None,
            "target_subject":"도구","target_predicate":"설정","target_match":"exact_slot",
            "activation":"on_change","action":"mark_unsupported","value_template":None,"value":None,
            "source_event_ids":["evento_dependencia"],"valid_from_ms":10,"confidence":1.0
        },
        {
            "id":"regla_sin_destino","trigger_claim_id":"region","trigger_slot_id":None,
            "trigger_subject":"배포","trigger_predicate":"지역",
            "target_claim_id":None,"target_slot_id":None,
            "target_subject":"도구","target_predicate":"otro","target_match":"exact_slot",
            "activation":"on_change","action":"mark_unsupported","value_template":None,"value":None,
            "source_event_ids":["evento_dependencia"],"valid_from_ms":10,"confidence":1.0
        }
    ]}
elif phase == "verify_dependency_rule_repair":
    response = {"decisions":[{"candidate_id":c["candidate_id"],"accepted":True} for c in request["candidates"]]}
else:
    raise SystemExit(9)
json.dump(response, sys.stdout, ensure_ascii=False)
"#,
    )
    .unwrap();
    let case = lifecycle_repair_case(
        0,
        20,
        vec![lifecycle_repair_event(
            "evento_dependencia",
            "user",
            "배포 지역이 바뀌면 도구 설정을 다시 확인해야 합니다.",
            10,
        )],
    );
    let primary = json!({
        "claims": [
            {"id":"region","subject":"배포","predicate":"지역","object_value":"동부","activation":"active","source_event_ids":["evento_dependencia"]},
            {"id":"configuracion","subject":"도구","predicate":"설정","object_value":"안정","activation":"active","source_event_ids":["evento_dependencia"]}
        ],
        "rules": [],
        "corrections": []
    });
    let command_only = lifecycle_repair_config(
        &root,
        None,
        false,
        Some(format!("python3 {}", script.display())),
    );
    assert!(
        !command_only.lifecycle_repair,
        "the repair command alone must enable the phase"
    );

    let repair = prepare_dependency_rule_repair(&store, &case, &command_only, &primary)
        .unwrap()
        .expect("a configured repair command enables dependency rule repair");

    let rules = repair.response["rules"].as_array().unwrap();
    assert_eq!(
        rules.len(),
        1,
        "only the grounded rule survives verification"
    );
    assert_eq!(rules[0]["id"], "regla_configuracion");
    assert_eq!(rules[0]["trigger_claim_id"], "region");
    assert_eq!(rules[0]["target_claim_id"], "configuracion");
    assert_eq!(rules[0]["target_match"], "exact_slot");
    assert!(!repair.cache_hit);

    let mut merged = primary.clone();
    assert_eq!(
        merge_dependency_rule_repair_response(&mut merged, &repair).unwrap(),
        1
    );
    assert!(merged["rules"][0]["id"]
        .as_str()
        .unwrap()
        .starts_with("dependency_repair_"));
    let _ = fs::remove_dir_all(root);
}

#[test]
fn dependency_rule_repair_merges_only_known_exact_slot_rules() {
    let repair = PreparedDependencyRuleRepair {
        request: json!({
            "events": [{"event_id":"evento_dependencia"}],
            "extracted_claims": [
                {"claim_id":"region"},
                {"claim_id":"configuracion"}
            ],
            "known_slots": [{"slot_id":"slot_existente"}]
        }),
        response: json!({
            "rules": [
                {
                    "id":"dependencia",
                    "trigger_claim_id":"region","trigger_slot_id":"slot_existente",
                    "trigger_subject":"배포","trigger_predicate":"지역",
                    "target_claim_id":"configuracion","target_slot_id":null,
                    "target_subject":"도구","target_predicate":"설정",
                    "target_match":"exact_slot","activation":"continuous_projection",
                    "action":"mark_unsupported","value_template":"{value}","value":"inventado",
                    "source_event_ids":["evento_dependencia","evento_desconocido"],
                    "valid_from_ms":10,"confidence":1.0
                },
                {
                    "id":"sin_destino",
                    "trigger_claim_id":"region","trigger_slot_id":null,
                    "trigger_subject":"배포","trigger_predicate":"지역",
                    "target_claim_id":"desconocido","target_slot_id":null,
                    "target_subject":"도구","target_predicate":"otro",
                    "target_match":"exact_slot","activation":"on_change",
                    "action":"mark_unsupported","value_template":null,"value":null,
                    "source_event_ids":["evento_dependencia"],
                    "valid_from_ms":10,"confidence":1.0
                }
            ]
        }),
        cache_hit: false,
        latency_ms: 0,
        request_hash: 0x1234,
    };
    let mut primary = json!({"claims":[],"rules":[],"corrections":[]});

    assert_eq!(
        merge_dependency_rule_repair_response(&mut primary, &repair).unwrap(),
        1
    );
    let rule = &primary["rules"][0];
    assert!(rule["id"]
        .as_str()
        .unwrap()
        .starts_with("dependency_repair_"));
    assert_eq!(rule["trigger_claim_id"], "region");
    assert!(rule["trigger_slot_id"].is_null());
    assert_eq!(rule["target_claim_id"], "configuracion");
    assert_eq!(rule["target_match"], "exact_slot");
    assert_eq!(rule["activation"], "on_change");
    assert_eq!(rule["action"], "mark_unsupported");
    assert!(rule["value_template"].is_null());
    assert!(rule["value"].is_null());
    assert_eq!(rule["source_event_ids"], json!(["evento_dependencia"]));
}

#[test]
fn dependency_rule_repair_rejects_cross_event_endpoints_and_semantic_self_loops() {
    let request = json!({
        "events": [
            {"event_id":"evento_a","text":"가시적인 규칙 증거"},
            {"event_id":"evento_b","text":"다른 기록"}
        ],
        "extracted_claims": [
            {"claim_id":"origen","subject":"배포","predicate":"지역","object_value":"동부","source_event_ids":["evento_a"]},
            {"claim_id":"destino_ajeno","subject":"도구","predicate":"설정","object_value":"안정","source_event_ids":["evento_b"]},
            {"claim_id":"mismo_otro_id","subject":"배포","predicate":"지역","object_value":"서부","source_event_ids":["evento_a"]}
        ],
        "known_slots": []
    });
    let rule = |target_claim_id: &str| {
        json!({
            "trigger_claim_id":"origen","trigger_slot_id":null,
            "trigger_subject":"배포","trigger_predicate":"지역",
            "target_claim_id":target_claim_id,"target_slot_id":null,
            "target_subject":"도구","target_predicate":"설정",
            "target_match":"exact_slot","activation":"on_change",
            "action":"mark_unsupported","value_template":null,"value":null,
            "source_event_ids":["evento_a"],"valid_from_ms":10,"confidence":1.0
        })
    };
    let response = json!({"rules":[rule("destino_ajeno"),rule("mismo_otro_id")]});

    let verification = dependency_rule_repair_verification_request(&request, &response).unwrap();

    assert!(verification["candidates"].as_array().unwrap().is_empty());
}

#[test]
fn dependency_rule_repair_persists_and_applies_an_explicit_multilingual_rule() {
    let _guard = BENCH_TEST_MUTEX.lock().unwrap();
    let root = temp_dir("dependency_rule_repair_end_to_end");
    let store = crate::util::create_memory_store(&root.join("store"), 3).unwrap();
    let script = root.join("extractor.py");
    fs::write(
        &script,
        r#"import json
import sys

request = json.load(sys.stdin)
phase = request.get("phase")
event_ids = {event["event_id"] for event in request.get("events", [])}
if phase == "extract_records":
    if "evento_dependencia" in event_ids:
        claims = [
            {"id":"region","text":"배포 지역은 동부입니다.","activation":"active","subject":"배포","predicate":"지역","object_value":"동부","claim_kind":"fact","polarity":"affirmative","derived":False,"source_event_ids":["evento_dependencia"],"valid_from_ms":10,"valid_to_ms":None,"confidence":1.0},
            {"id":"configuracion","text":"도구 설정은 안정 상태입니다.","activation":"active","subject":"도구","predicate":"설정","object_value":"안정","claim_kind":"fact","polarity":"affirmative","derived":False,"source_event_ids":["evento_dependencia"],"valid_from_ms":10,"valid_to_ms":None,"confidence":1.0}
        ]
    else:
        claims = [
            {"id":"region_nueva","text":"배포 지역은 서부로 바뀌었습니다.","activation":"active","subject":"배포","predicate":"지역","object_value":"서부","claim_kind":"fact","polarity":"affirmative","derived":False,"source_event_ids":["evento_cambio"],"valid_from_ms":20,"valid_to_ms":None,"confidence":1.0},
            {"id":"estado_equipo","text":"El equipo sigue activo.","activation":"active","subject":"equipo","predicate":"estado","object_value":"activo","claim_kind":"fact","polarity":"affirmative","derived":False,"source_event_ids":["evento_estado"],"valid_from_ms":20,"valid_to_ms":None,"confidence":1.0}
        ]
    response = {"claims":claims,"rules":[],"corrections":[]}
elif phase == "repair_dependency_rules":
    if "evento_dependencia" in event_ids:
        response = {"rules":[{
            "id":"regla_configuracion","trigger_claim_id":"region","trigger_slot_id":None,
            "trigger_subject":"배포","trigger_predicate":"지역",
            "target_claim_id":"configuracion","target_slot_id":None,
            "target_subject":"도구","target_predicate":"설정","target_match":"exact_slot",
            "activation":"on_change","action":"mark_unsupported","value_template":None,"value":None,
            "source_event_ids":["evento_dependencia"],"valid_from_ms":10,"confidence":1.0
        }]}
    else:
        response = {"rules":[]}
elif phase == "verify_dependency_rule_repair":
    response = {"decisions":[{"candidate_id":c["candidate_id"],"accepted":True} for c in request["candidates"]]}
else:
    raise SystemExit(9)
json.dump(response, sys.stdout, ensure_ascii=False)
"#,
    )
    .unwrap();
    let command = format!("python3 {}", script.display());
    let config = lifecycle_repair_config(&root, Some(command.clone()), true, Some(command));
    let embeddings = EmbeddingLookup::load(&config).unwrap();

    let initial = lifecycle_repair_case(
        0,
        10,
        vec![lifecycle_repair_event(
            "evento_dependencia",
            "user",
            "배포 지역이 바뀌면 도구 설정을 다시 확인해야 합니다. 현재 지역은 동부이고 설정은 안정 상태입니다.",
            10,
        )],
    );
    let initial_ingest = ingest_case(&store, &initial, &embeddings).unwrap();
    let initial_prepared = prepare_extractor(&store, &initial, &config, None)
        .unwrap()
        .unwrap();
    let initial_rows =
        apply_prepared_extractor(&store, &initial, &initial_ingest, initial_prepared).unwrap();
    assert!(initial_rows
        .iter()
        .any(|row| row["generated_record_type"] == "rule"));

    let update = lifecycle_repair_case(
        1,
        20,
        vec![
            lifecycle_repair_event(
                "evento_cambio",
                "user",
                "배포 지역은 서부로 바뀌었습니다.",
                20,
            ),
            lifecycle_repair_event("evento_estado", "user", "El equipo sigue activo.", 20),
        ],
    );
    let update_ingest = ingest_case(&store, &update, &embeddings).unwrap();
    let update_prepared = prepare_extractor(&store, &update, &config, None)
        .unwrap()
        .unwrap();
    apply_prepared_extractor(&store, &update, &update_ingest, update_prepared).unwrap();

    let states = store
        .scan_state_records(
            &scope_for_case(&update),
            StateRecordScan {
                limit: 64,
                temporal: BiTemporalQuery::valid_at(20),
            },
        )
        .unwrap();
    assert!(states.iter().any(|record| {
        record.state_kind == StateRecordKind::Unsupported
            && record.subject.as_deref() == Some("도구")
            && record.predicate.as_deref() == Some("설정")
    }));
    let _ = fs::remove_dir_all(root);
}

fn correction_target_event(event_id: &str, actor: &str, text: &str, at_ms: i64) -> BenchEvent {
    BenchEvent {
        event_id: event_id.to_string(),
        session_id: format!("sesión_{event_id}"),
        actor: actor.to_string(),
        text: text.to_string(),
        event_time_ms: Some(at_ms),
        metadata: json!({"secret_metadata_key": "secret_metadata_value"}),
    }
}

/// Invented multilingual product case whose hidden scoring fields carry recognizable values.
fn correction_target_case(events: Vec<BenchEvent>) -> BenchCase {
    BenchCase {
        benchmark: BenchmarkKind::Memora.as_str().to_string(),
        case_id: "secret_case_id".to_string(),
        memory_stream_id: "correction-target-stream".to_string(),
        checkpoint_sequence: 1,
        task_type: "secret_task_type".to_string(),
        question: "secret_question_text".to_string(),
        answer: Some("secret_answer_text".to_string()),
        question_time_ms: Some(50),
        events,
        gold_event_ids: vec!["secret_gold_event".to_string()],
        required_exact_tokens: Vec::new(),
        positive_evidence_terms: Vec::new(),
        negative_evidence_terms: Vec::new(),
        eval_questions: Vec::new(),
        metadata: json!({"secret_metadata_key": "secret_metadata_value"}),
    }
}

fn correction_target_slot(
    slot_id: &str,
    subject: &str,
    predicate: &str,
) -> CanonicalSlotBindingContext {
    CanonicalSlotBindingContext {
        slot_id: slot_id.to_string(),
        subject: subject.to_string(),
        predicate: predicate.to_string(),
        cardinality: None,
        subject_entity_id: None,
        entity_type: None,
        canonical_entity_name: None,
        entity_aliases: Vec::new(),
        slot_aliases: Vec::new(),
        temporal_state: vec![SlotTemporalState {
            state_kind: StateRecordKind::Current,
            state_text: format!("{subject} {predicate}"),
            observed_at_ms: 10,
            valid_from_ms: Some(10),
            valid_to_ms: None,
        }],
        dependency_trigger_slot_ids: Vec::new(),
        dependency_target_slot_ids: Vec::new(),
    }
}

/// One unbound destructive correction whose source surfaces no catalog slot proves.
fn correction_target_fixture() -> (BenchCase, Vec<CanonicalSlotBindingContext>, Value) {
    let case = correction_target_case(vec![correction_target_event(
        "evento_borrado",
        "user",
        "勤務先の記録は削除してください。",
        40,
    )]);
    let slots = vec![correction_target_slot(
        "slot_empleador",
        "usuaria",
        "empleador",
    )];
    let response = json!({
        "claims": [],
        "rules": [],
        "corrections": [{
            "id": "borrado_empleo",
            "operation": "tombstone",
            "target_type": "claim",
            "target_ids": [],
            "target_selector": null,
            "target_subject": "ユーザー",
            "target_predicate": "勤務先",
            "new_value": null,
            "source_event_ids": ["evento_borrado"],
            "effective_at_ms": 40,
            "reason": "ユーザーが削除を要求"
        }]
    });
    (case, slots, response)
}

#[test]
fn correction_target_resolution_admits_only_unbound_grounded_destructive_corrections() {
    let case = correction_target_case(vec![
        correction_target_event(
            "evento_borrado",
            "user",
            "勤務先の記録は削除してください。",
            40,
        ),
        correction_target_event("evento_reunión", "user", "La reunión sigue el martes.", 30),
        correction_target_event(
            "evento_asistente",
            "assistant",
            "¿Desea borrar el empleador?",
            35,
        ),
    ]);
    let slots = vec![
        correction_target_slot("slot_empleador", "usuaria", "empleador"),
        correction_target_slot("slot_reunión", "equipo", "día de reunión"),
    ];
    let response = json!({
        "claims": [
            {
                "id": "reunión",
                "text": "La reunión del equipo es el martes.",
                "subject": "equipo",
                "predicate": "día de reunión",
                "object_value": "martes",
                "source_event_ids": ["evento_reunión"]
            },
            {
                "id": "contacto",
                "text": "팀 연락처는 미정입니다.",
                "subject": "팀",
                "predicate": "연락처",
                "object_value": "미정",
                "source_event_ids": ["evento_borrado"]
            },
            {
                "id": "presupuesto",
                "text": "승인되면 팀 예산은 확정됩니다.",
                "activation": "conditional",
                "subject": "팀",
                "predicate": "예산",
                "object_value": "확정",
                "source_event_ids": ["evento_borrado"]
            }
        ],
        "rules": [],
        "corrections": [
            {"operation":"tombstone","target_type":"claim","target_ids":[],"target_subject":"ユーザー","target_predicate":"勤務先","target_slot_id":"slot_empleador","source_event_ids":["evento_borrado"]},
            {"operation":"assert","target_type":"claim","target_ids":[],"target_subject":"ユーザー","target_predicate":"勤務先","source_event_ids":["evento_borrado"]},
            {"operation":"tombstone","target_type":"claim","target_ids":[],"target_subject":"ユーザー","target_predicate":"勤務先","new_value":null,"source_event_ids":["evento_borrado"],"reason":"ユーザーが削除を要求"},
            {"operation":"retract","target_type":"claim","target_ids":[],"target_subject":"ユーザー","target_predicate":"勤務先","source_event_ids":["evento_desconocido"]},
            {"operation":"retract","target_type":"claim","target_ids":[],"target_subject":"ユーザー","target_predicate":null,"source_event_ids":["evento_borrado"]},
            {"operation":"forget","target_type":"claim","target_ids":[],"target_subject":"equipo","target_predicate":"día de reunión","source_event_ids":["evento_reunión"]},
            {"operation":"retract","target_type":"claim","target_ids":["reunión"],"target_subject":"ユーザー","target_predicate":"勤務先","source_event_ids":["evento_borrado"]},
            {"operation":"tombstone","target_type":"claim","target_ids":[],"target_subject":"ユーザー","target_predicate":"勤務先","source_event_ids":["evento_asistente"]},
            {"operation":"forget","target_type":"claim","target_ids":[],"target_subject":"팀","target_predicate":"연락처","source_event_ids":["evento_borrado"]},
            {"operation":"retract","target_type":"claim","target_ids":[],"target_subject":"팀","target_predicate":"예산","source_event_ids":["evento_borrado"]},
            {"operation":"retract","target_type":"claim","target_ids":[],"target_subject":"ユーザー","target_predicate":"勤務先","source_event_ids":["evento_borrado","evento_desconocido"]}
        ]
    });

    let request = correction_target_resolution_request(&case, &slots, &response)
        .expect("an unbound destructive correction with drifted surfaces needs resolution");

    assert_eq!(request["phase"], "resolve_correction_targets");
    let candidates = request["candidates"].as_array().unwrap();
    assert_eq!(
        candidates
            .iter()
            .map(|candidate| candidate["candidate_id"].as_str().unwrap())
            .collect::<Vec<_>>(),
        vec!["correction:2", "correction:9"],
        "only unbound, source-grounded destructive corrections may enter: {request}"
    );
    assert_eq!(
        candidates[1]["correction"]["target_predicate"], "예산",
        "a conditional claim is dropped before core, so its endpoint is still unresolved"
    );
    let candidate = &candidates[0];
    assert_eq!(
        candidate["evidence_events"]
            .as_array()
            .unwrap()
            .iter()
            .map(|event| event["event_id"].as_str().unwrap())
            .collect::<Vec<_>>(),
        vec!["evento_borrado"],
        "a candidate carries only the visible events it cites"
    );
    assert_eq!(
        candidate["slot_candidates"]
            .as_array()
            .unwrap()
            .iter()
            .map(|slot| slot["slot_id"].as_str().unwrap())
            .collect::<BTreeSet<_>>(),
        BTreeSet::from(["slot_empleador", "slot_reunión"])
    );
    assert_eq!(candidate["correction"]["operation"], "tombstone");
    assert_eq!(candidate["correction"]["target_subject"], "ユーザー");
    assert_eq!(candidate["correction"]["reason"], "ユーザーが削除を要求");
    assert!(
        candidate["correction"].get("new_value").is_none(),
        "an absent value never enters the request: {candidate}"
    );
    assert!(candidate["correction"].get("target_selector").is_none());
    assert!(candidate["correction"].get("source_event_ids").is_none());

    let serialized = request.to_string();
    for hidden in [
        "secret_case_id",
        "secret_task_type",
        "secret_question_text",
        "secret_answer_text",
        "secret_gold_event",
        "secret_metadata_key",
        "secret_metadata_value",
        "evento_reunión",
        "evento_asistente",
    ] {
        assert!(!serialized.contains(hidden), "request leaked {hidden}");
    }
    for scoring_field in ["confidence", "object_value", "score", "benchmark"] {
        assert!(
            !serialized.contains(scoring_field),
            "request carries {scoring_field}"
        );
    }

    assert!(
        correction_target_resolution_request(&case, &[], &response).is_none(),
        "without an existing catalog there is nothing to resolve against"
    );
}

#[test]
fn correction_target_resolution_fails_closed_on_unusable_resolver_output() {
    let (case, slots, response) = correction_target_fixture();
    let request = correction_target_resolution_request(&case, &slots, &response).unwrap();

    for unusable in [
        json!({}),
        json!({"resolutions": "slot_empleador"}),
        json!({"resolutions": [{"candidate_id": "correction:0", "slot_id": null}]}),
        json!({"resolutions": [{"candidate_id": "correction:0"}]}),
        json!({"resolutions": [{"candidate_id": "correction:0", "slot_id": 7}]}),
        json!({"resolutions": [{"candidate_id": "correction:9", "slot_id": "slot_empleador"}]}),
        json!({"resolutions": [{"candidate_id": "correction:0", "slot_id": "slot_inventado"}]}),
        json!({"resolutions": [
            {"candidate_id": "correction:0", "slot_id": "slot_empleador"},
            {"candidate_id": "correction:0", "slot_id": "slot_empleador"}
        ]}),
    ] {
        let mut unchanged = response.clone();
        assert_eq!(
            apply_correction_target_resolution_response(&mut unchanged, &request, &unusable),
            0,
            "unusable output was applied: {unusable}"
        );
        assert_eq!(
            unchanged, response,
            "unusable output changed the response: {unusable}"
        );
        assert!(unchanged["corrections"][0].get("target_slot_id").is_none());
    }

    let mut resolved = response.clone();
    assert_eq!(
        apply_correction_target_resolution_response(
            &mut resolved,
            &request,
            &json!({"resolutions": [{"candidate_id": "correction:0", "slot_id": "slot_empleador"}]}),
        ),
        1
    );
    assert_eq!(
        resolved["corrections"][0]["target_slot_id"],
        "slot_empleador"
    );
}

#[test]
fn correction_target_resolution_cannot_reach_another_candidates_slot_or_rewrite_a_record() {
    let request = json!({
        "phase": "resolve_correction_targets",
        "candidates": [
            {
                "candidate_id": "correction:0",
                "correction": {"operation":"tombstone","target_subject":"ユーザー","target_predicate":"勤務先"},
                "evidence_events": [{"event_id":"evento_borrado","actor":"user","text":"勤務先の記録は削除してください。"}],
                "slot_candidates": [{"slot_id":"slot_empleador","subject":"usuaria","predicate":"empleador"}]
            },
            {
                "candidate_id": "correction:1",
                "correction": {"operation":"forget","target_subject":"팀","target_predicate":"연락처"},
                "evidence_events": [{"event_id":"evento_contacto","actor":"user","text":"팀 연락처는 잊어 주세요."}],
                "slot_candidates": [{"slot_id":"slot_contacto","subject":"equipo","predicate":"contacto"}]
            }
        ]
    });
    let response = json!({
        "claims": [],
        "rules": [],
        "corrections": [
            {"id":"borrado_empleo","operation":"tombstone","target_type":"claim","target_ids":[],"target_selector":"empleador anterior","target_subject":"ユーザー","target_predicate":"勤務先","new_value":null,"source_event_ids":["evento_borrado"],"effective_at_ms":40,"reason":"ユーザーが削除を要求"},
            {"id":"olvido_contacto","operation":"forget","target_type":"claim","target_ids":[],"target_selector":null,"target_subject":"팀","target_predicate":"연락처","new_value":null,"source_event_ids":["evento_contacto"],"effective_at_ms":45,"reason":null}
        ]
    });

    let mut crossed = response.clone();
    assert_eq!(
        apply_correction_target_resolution_response(
            &mut crossed,
            &request,
            &json!({"resolutions": [
                {"candidate_id": "correction:0", "slot_id": "slot_contacto"},
                {"candidate_id": "correction:1", "slot_id": "slot_empleador"}
            ]}),
        ),
        0,
        "a candidate may only use a slot from its own catalog"
    );
    assert_eq!(crossed, response);

    let mut resolved = response.clone();
    assert_eq!(
        apply_correction_target_resolution_response(
            &mut resolved,
            &request,
            &json!({"resolutions": [
                {"candidate_id": "correction:0", "slot_id": "slot_empleador"},
                {"candidate_id": "correction:1", "slot_id": "slot_contacto"}
            ]}),
        ),
        2
    );
    assert_eq!(
        resolved["corrections"][0]["target_slot_id"],
        "slot_empleador"
    );
    assert_eq!(
        resolved["corrections"][1]["target_slot_id"],
        "slot_contacto"
    );
    for (index, correction) in resolved["corrections"]
        .as_array()
        .unwrap()
        .iter()
        .enumerate()
    {
        let mut stripped = correction.clone();
        stripped.as_object_mut().unwrap().remove("target_slot_id");
        assert_eq!(
            stripped, response["corrections"][index],
            "the resolver may only assign a target slot"
        );
    }
    assert_eq!(resolved["claims"], response["claims"]);
    assert_eq!(resolved["rules"], response["rules"]);
}

struct CorrectionTargetRun {
    resolved_target_slot_id: Option<String>,
    employer_slot_id: String,
    cache_names: Vec<String>,
    rows: Vec<Value>,
    current_claims: Vec<finch_memory::ClaimRecord>,
}

/// Extracts one Japanese deletion of a Spanish employer slot, with a resolver that binds or not.
fn run_correction_target_extraction(name: &str, resolver_binds: bool) -> CorrectionTargetRun {
    let root = temp_dir(name);
    let store = crate::util::create_memory_store(&root.join("store"), 3).unwrap();
    let script = root.join("extractor.py");
    let resolved_slot = if resolver_binds {
        r#"next(s for s in candidate["slot_candidates"] if s["predicate"] == "empleador")["slot_id"]"#
    } else {
        "None"
    };
    fs::write(
        &script,
        format!(
            r#"import json
import sys

request = json.load(sys.stdin)
phase = request.get("phase")
if phase == "extract_records":
    response = {{
        "supports_slot_binding": True,
        "claims": [],
        "rules": [],
        "corrections": [{{
            "id": "borrado_empleo",
            "operation": "tombstone",
            "target_type": "claim",
            "target_ids": [],
            "target_selector": None,
            "target_subject": "ユーザー",
            "target_predicate": "勤務先",
            "new_value": None,
            "source_event_ids": ["evento_borrado"],
            "effective_at_ms": 40,
            "reason": None
        }}]
    }}
elif phase == "bind_slots":
    response = {{"bindings": [
        {{"candidate_id": candidate["candidate_id"], "slot_id": None}}
        for candidate in request["candidates"]
    ]}}
elif phase == "resolve_correction_targets":
    assert len(request["candidates"]) == 1, request
    candidate = request["candidates"][0]
    assert candidate["correction"]["operation"] == "tombstone", request
    assert [e["event_id"] for e in candidate["evidence_events"]] == ["evento_borrado"], request
    response = {{"resolutions": [
        {{"candidate_id": candidate["candidate_id"], "slot_id": {resolved_slot}}}
    ]}}
else:
    raise SystemExit(9)
json.dump(response, sys.stdout, ensure_ascii=False)
"#
        ),
    )
    .unwrap();
    let config = lifecycle_repair_config(
        &root,
        Some(format!("python3 {}", script.display())),
        false,
        None,
    );
    let embeddings = EmbeddingLookup::load(&config).unwrap();
    let case = correction_target_case(vec![correction_target_event(
        "evento_borrado",
        "user",
        "勤務先の記録は削除してください。",
        40,
    )]);
    let scope = scope_for_case(&case);
    store
        .add_manual_claim(
            ManualClaimInput {
                id: Some("empleador_previo".to_string()),
                scope: scope.clone(),
                visibility: Visibility::Private,
                policy_tags: Vec::new(),
                claim_text: "La empleadora de la usuaria es Compañía Aurora.".to_string(),
                subject: Some("usuaria".to_string()),
                predicate: Some("empleador".to_string()),
                object_value: Some("Compañía Aurora".to_string()),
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
    let employer_slot_id = store
        .scan_slots(&scope, 32, Some(50))
        .unwrap()
        .into_iter()
        .find(|slot| slot.predicate_key == "empleador")
        .expect("the seeded claim created a canonical employer slot")
        .slot_key;

    let ingest = ingest_case(&store, &case, &embeddings).unwrap();
    let prepared = prepare_extractor(&store, &case, &config, None)
        .unwrap()
        .unwrap();
    let resolved_target_slot_id = prepared.response["corrections"][0]["target_slot_id"]
        .as_str()
        .map(str::to_string);
    let cache_names = fs::read_dir(root.join("cache"))
        .unwrap()
        .map(|entry| entry.unwrap().file_name().to_string_lossy().into_owned())
        .collect::<Vec<_>>();
    let rows = apply_prepared_extractor(&store, &case, &ingest, prepared).unwrap();
    let current_claims = store.scan_current_claims(&scope, 32, Some(50)).unwrap();
    let _ = fs::remove_dir_all(root);
    CorrectionTargetRun {
        resolved_target_slot_id,
        employer_slot_id,
        cache_names,
        rows,
        current_claims,
    }
}

/// An explicit deletion survives source field-name drift only through the resolver's supplied slot.
#[test]
fn correction_target_resolver_recovers_a_drifted_multilingual_destructive_correction() {
    let _guard = BENCH_TEST_MUTEX.lock().unwrap();

    let recovered = run_correction_target_extraction("correction_target_resolved", true);
    assert_eq!(
        recovered.resolved_target_slot_id.as_deref(),
        Some(recovered.employer_slot_id.as_str()),
        "the Japanese deletion surface reached the Spanish canonical slot"
    );
    assert!(
        recovered
            .cache_names
            .iter()
            .any(|name| name.starts_with(CORRECTION_TARGET_RESOLVER_PROMPT_VERSION)),
        "the phase is accounted for in the extractor cache: {:?}",
        recovered.cache_names
    );
    assert!(recovered
        .cache_names
        .iter()
        .any(|name| name.starts_with(SLOT_BINDER_PROMPT_VERSION)));
    assert!(recovered
        .rows
        .iter()
        .any(|row| row["generated_record_type"] == "correction"));
    assert!(!recovered
        .rows
        .iter()
        .any(|row| row["generated_record_type"] == "dropped_correction"));
    assert_eq!(recovered.current_claims.len(), 1);
    assert_eq!(recovered.current_claims[0].status, MemoryStatus::Tombstoned);

    let unresolved = run_correction_target_extraction("correction_target_null", false);
    assert!(
        unresolved.resolved_target_slot_id.is_none(),
        "a null decision leaves the correction where ordinary binding left it"
    );
    assert!(unresolved.rows.iter().any(|row| {
        row["generated_record_type"] == "dropped_correction"
            && row["drop_reason"] == "unresolved_existing_target"
    }));
    assert_eq!(unresolved.current_claims.len(), 1);
    assert_eq!(unresolved.current_claims[0].status, MemoryStatus::Active);
}

#[test]
fn forget_copies_onto_each_other_slot_that_holds_the_value() {
    let mut response = json!({"corrections": [{
        "id": "x1",
        "operation": "forget",
        "target_type": "claim",
        "target_subject": "user",
        "target_predicate": "game night experience",
        "target_ids": ["c4"],
        "target_selector": "game night with neighbors",
        "source_event_ids": ["e5"],
    }]});
    let request = json!({
        "candidates": [{"candidate_id": "forget:0"}],
        "slot_candidates": [
            {"slot_id": "slot_meetup", "subject": "user", "predicate": "regular social meetup"},
            {"slot_id": "slot_own", "subject": "user", "predicate": "game night experience"},
        ],
    });
    let resolution = json!({"resolutions": [
        {"candidate_id": "forget:0", "slot_ids": ["slot_meetup", "slot_own", "slot_unknown"]},
        {"candidate_id": "forget:7", "slot_ids": ["slot_meetup"]},
    ]});

    assert_eq!(
        apply_forget_target_response(&mut response, &request, &resolution),
        1
    );

    let corrections = response["corrections"].as_array().unwrap();
    assert_eq!(corrections.len(), 2);
    assert_eq!(corrections[0]["target_predicate"], "game night experience");
    assert_eq!(corrections[1]["id"], "x1_forget_0");
    assert_eq!(corrections[1]["target_slot_id"], "slot_meetup");
    assert_eq!(corrections[1]["target_predicate"], "regular social meetup");
    assert_eq!(corrections[1]["target_ids"], json!([]));
    assert!(corrections[1]["target_selector"].is_null());
}
