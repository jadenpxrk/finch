use super::*;

#[test]
fn behavior_model_requests_do_not_include_labels() {
    let case = BenchCase {
        benchmark: "memora".to_string(),
        case_id: "secret_case_id".to_string(),
        memory_stream_id: "secret_stream_id".to_string(),
        checkpoint_sequence: 0,
        task_type: "secret_task_type".to_string(),
        question: "What should be remembered?".to_string(),
        answer: Some("secret_answer".to_string()),
        question_time_ms: Some(123),
        events: vec![BenchEvent {
            event_id: "event_1".to_string(),
            session_id: "session_1".to_string(),
            actor: "user".to_string(),
            text: "Visible memory text.".to_string(),
            event_time_ms: Some(100),
            metadata: json!({
                "has_answer": true,
                "share_memory": true,
                "operation_details": "secret_operation"
            }),
        }],
        gold_event_ids: vec!["event_1".to_string()],
        required_exact_tokens: vec!["secret_token".to_string()],
        positive_evidence_terms: vec!["secret_positive".to_string()],
        negative_evidence_terms: vec!["secret_negative".to_string()],
        eval_questions: vec![BenchEvalQuestion {
            id: "secret_eval".to_string(),
            question: "secret rubric?".to_string(),
            expected_answer: "secret_expected".to_string(),
            evaluation_type: "secret_eval_type".to_string(),
        }],
        metadata: json!({"secret_metadata": true}),
    };
    let scope = MemoryScope::new("space");
    let hit = SpanSearchHit {
        span: finch_memory::SpanRecord {
            id: "span_1".to_string(),
            scope,
            status: finch_memory::MemoryStatus::Active,
            visibility: Visibility::Private,
            policy_tags: Vec::new(),
            source_type: finch_memory::SourceType::Episode,
            source_id: "episode_1".to_string(),
            byte_start: 0,
            byte_end: 20,
            char_start: 0,
            char_end: 20,
            token_start: None,
            token_end: None,
            span_index: 0,
            text: "Candidate memory text.".to_string(),
            text_hash: "hash".to_string(),
            chunker_version: "test".to_string(),
            embedding_model: None,
            embedding_version: None,
            lexical_text: "Candidate memory text.".to_string(),
            created_at_ms: 100,
            valid_from_ms: None,
            valid_to_ms: None,
            provenance: Vec::new(),
        },
        score: 1.0,
    };
    let context = BenchPackedContextRow {
        benchmark: case.benchmark.clone(),
        case_id: case.case_id.clone(),
        mode: "hybrid".to_string(),
        budget_tokens: 64,
        question: case.question.clone(),
        question_time_ms: case.question_time_ms,
        context: CompiledMemoryContext {
            body: "### Memory span_1\nCandidate memory text.".to_string(),
            estimated_tokens: 8,
            budget: 64,
            included: vec![finch_memory::ContextItem {
                id: "span_1".to_string(),
                kind: "span".to_string(),
                estimated_tokens: 8,
                slot_ids: Vec::new(),
                source_text: Some("Candidate memory text.".to_string()),
            }],
            truncated: false,
            support: AnswerSupportContract {
                state: finch_memory::AnswerSupportState::Supported,
                source_claim_ids: Vec::new(),
                source_span_ids: vec!["span_1".to_string()],
                slots: Vec::new(),
            },
            rule_outcomes: Vec::new(),
        },
        support: AnswerSupportContract {
            state: finch_memory::AnswerSupportState::Supported,
            source_claim_ids: Vec::new(),
            source_span_ids: vec!["span_1".to_string()],
            slots: Vec::new(),
        },
        slot_rankings: None,
    };

    let extractor = extractor_request(&case).to_string();
    let rerank = rerank_request(&case, &[hit]).to_string();
    let reader_value = reader_request(&context);
    let reader_system = reader_value["system"].as_str().unwrap();
    assert!(reader_system.contains("provided memory context"));
    assert!(!reader_system.to_lowercase().contains("meme"));
    assert!(!reader_system.to_lowercase().contains("benchmark"));
    assert!(reader_value.get("phase").is_none());
    assert_eq!(
        reader_value["support_contract"]["state"],
        Value::String("supported".to_string())
    );
    assert!(reader_value.get("context_items").is_none());
    assert!(reader_value["response_schema"].get("answer").is_some());
    assert!(reader_value["response_schema"].get("emission").is_some());
    let reader = reader_value.to_string();
    for request in [extractor, rerank, reader] {
        assert!(!request.contains("secret_case_id"));
        assert!(!request.contains("secret_task_type"));
        assert!(!request.contains("secret_answer"));
        assert!(!request.contains("secret_token"));
        assert!(!request.contains("secret_positive"));
        assert!(!request.contains("secret_negative"));
        assert!(!request.contains("secret_eval"));
        assert!(!request.contains("secret_metadata"));
        assert!(!request.contains("has_answer"));
        assert!(!request.contains("share_memory"));
        assert!(!request.contains("operation_details"));
    }
}

#[test]
fn query_expander_request_contains_only_the_question_and_protocol_fields() {
    let case = BenchCase {
        benchmark: "enterpriserag".to_string(),
        case_id: "secret_question_id".to_string(),
        memory_stream_id: "secret_stream_id".to_string(),
        checkpoint_sequence: 17,
        task_type: "secret_question_type".to_string(),
        question: "How do I deploy the service?".to_string(),
        answer: Some("secret_gold_answer".to_string()),
        question_time_ms: Some(123),
        events: vec![BenchEvent {
            event_id: "secret_event_id".to_string(),
            session_id: "secret_session_id".to_string(),
            actor: "user".to_string(),
            text: "secret source text".to_string(),
            event_time_ms: Some(100),
            metadata: json!({"secret_event_metadata": true}),
        }],
        gold_event_ids: vec!["secret_gold_document_id".to_string()],
        required_exact_tokens: vec!["secret_exact_token".to_string()],
        positive_evidence_terms: vec!["secret_positive_term".to_string()],
        negative_evidence_terms: vec!["secret_negative_term".to_string()],
        eval_questions: vec![BenchEvalQuestion {
            id: "secret_eval_id".to_string(),
            question: "secret rubric".to_string(),
            expected_answer: "secret_expected_answer".to_string(),
            evaluation_type: "secret_eval_type".to_string(),
        }],
        metadata: json!({
            "expected_doc_ids": ["secret_expected_document_id"],
            "answer_facts": ["secret_answer_fact"]
        }),
    };

    let request = crate::runner::query_expander_request(&case);
    let object = request.as_object().unwrap();
    assert_eq!(object.len(), 3);
    assert_eq!(request["purpose"], "query-expansion");
    assert_eq!(request["question"], case.question);
    assert_eq!(request["max_queries"], 4);
    let serialized = request.to_string();
    for secret in [
        "secret_question_id",
        "secret_stream_id",
        "secret_question_type",
        "secret_gold_answer",
        "secret_event_id",
        "secret_session_id",
        "secret source text",
        "secret_event_metadata",
        "secret_gold_document_id",
        "secret_exact_token",
        "secret_positive_term",
        "secret_negative_term",
        "secret_eval_id",
        "secret rubric",
        "secret_expected_answer",
        "secret_eval_type",
        "secret_expected_document_id",
        "secret_answer_fact",
    ] {
        assert!(!serialized.contains(secret));
    }
}

#[test]
fn enterpriserag_retrieval_requests_contain_only_question_digests_and_protocol_fields() {
    let case = BenchCase {
        benchmark: "enterpriserag".to_string(),
        case_id: "secret_question_id".to_string(),
        memory_stream_id: "secret_stream_id".to_string(),
        checkpoint_sequence: 17,
        task_type: "secret_question_type".to_string(),
        question: "How do I deploy the service?".to_string(),
        answer: Some("secret_gold_answer".to_string()),
        question_time_ms: Some(123),
        events: vec![BenchEvent {
            event_id: "secret_event_id".to_string(),
            session_id: "secret_session_id".to_string(),
            actor: "user".to_string(),
            text: "secret unretrieved source text".to_string(),
            event_time_ms: Some(100),
            metadata: json!({"secret_event_metadata": true}),
        }],
        gold_event_ids: vec!["secret_gold_document_id".to_string()],
        required_exact_tokens: vec!["secret_exact_token".to_string()],
        positive_evidence_terms: vec!["secret_positive_term".to_string()],
        negative_evidence_terms: vec!["secret_negative_term".to_string()],
        eval_questions: vec![BenchEvalQuestion {
            id: "secret_eval_id".to_string(),
            question: "secret rubric".to_string(),
            expected_answer: "secret_expected_answer".to_string(),
            evaluation_type: "secret_eval_type".to_string(),
        }],
        metadata: json!({
            "expected_doc_ids": ["secret_expected_document_id"],
            "answer_facts": ["secret_answer_fact"]
        }),
    };
    let hit = SpanSearchHit {
        span: finch_memory::SpanRecord {
            id: "retrieved_span".to_string(),
            scope: MemoryScope::new("space"),
            status: finch_memory::MemoryStatus::Active,
            visibility: Visibility::Private,
            policy_tags: Vec::new(),
            source_type: finch_memory::SourceType::Episode,
            source_id: "retrieved_document".to_string(),
            byte_start: 0,
            byte_end: 31,
            char_start: 0,
            char_end: 31,
            token_start: None,
            token_end: None,
            span_index: 0,
            text: "Visible   retrieved\nsource text.".to_string(),
            text_hash: "hash".to_string(),
            chunker_version: "test".to_string(),
            embedding_model: None,
            embedding_version: None,
            lexical_text: "Visible retrieved source text.".to_string(),
            created_at_ms: 100,
            valid_from_ms: None,
            valid_to_ms: None,
            provenance: Vec::new(),
        },
        score: 1.0,
    };

    let request =
        crate::runner::retrieval_gap_request(&case, std::slice::from_ref(&hit), &HashMap::new(), 2);
    let object = request.as_object().unwrap();
    assert_eq!(object.len(), 5);
    assert_eq!(request["purpose"], "retrieval-gap-analysis");
    assert_eq!(request["question"], case.question);
    assert_eq!(request["max_queries"], 4);
    assert_eq!(request["round"], 2);
    assert_eq!(
        request["retrieved"],
        json!(["retrieved_document: Visible retrieved"])
    );
    let mut second_hit = hit.clone();
    second_hit.span.id = "retrieved_span_2".to_string();
    second_hit.span.span_index = 1;
    second_hit.span.text = "Second visible span.".to_string();
    let mut third_hit = second_hit.clone();
    third_hit.span.id = "retrieved_span_3".to_string();
    third_hit.span.span_index = 2;
    third_hit.span.text = "Third visible span.".to_string();
    let rerank_request =
        source_rerank_request(&case, &[hit, second_hit, third_hit], &HashMap::new());
    let rerank_object = rerank_request.as_object().unwrap();
    assert_eq!(
        rerank_object
            .keys()
            .map(String::as_str)
            .collect::<HashSet<_>>(),
        HashSet::from(["purpose", "question", "sources"])
    );
    assert_eq!(rerank_request["purpose"], "source-rerank");
    assert_eq!(rerank_request["question"], case.question);
    assert_eq!(
        rerank_request["sources"],
        json!(["retrieved_document: Visible retrieved"])
    );
    let serialized = format!("{request}{rerank_request}");
    for secret in [
        "secret_question_id",
        "secret_stream_id",
        "secret_question_type",
        "secret_gold_answer",
        "secret_event_id",
        "secret_session_id",
        "secret unretrieved source text",
        "secret_event_metadata",
        "secret_gold_document_id",
        "secret_exact_token",
        "secret_positive_term",
        "secret_negative_term",
        "secret_eval_id",
        "secret rubric",
        "secret_expected_answer",
        "secret_eval_type",
        "secret_expected_document_id",
        "secret_answer_fact",
    ] {
        assert!(!serialized.contains(secret));
    }
}

#[test]
fn enterpriserag_reader_request_contains_only_question_and_retrieved_context() {
    let context = BenchPackedContextRow {
        benchmark: "enterpriserag".to_string(),
        case_id: "secret_question_id".to_string(),
        mode: "hybrid".to_string(),
        budget_tokens: 512,
        question: "When does Project Finch launch?".to_string(),
        question_time_ms: None,
        slot_rankings: None,
        context: CompiledMemoryContext {
            body: "### Memory span_1\nsource_id: dsid_abc123\nProject Finch launches Friday."
                .to_string(),
            estimated_tokens: 16,
            budget: 512,
            included: vec![finch_memory::ContextItem {
                id: "span_1".to_string(),
                kind: "span".to_string(),
                estimated_tokens: 16,
                slot_ids: Vec::new(),
                source_text: Some("Project Finch launches Friday.".to_string()),
            }],
            truncated: false,
            support: AnswerSupportContract::default(),
            rule_outcomes: Vec::new(),
        },
        support: AnswerSupportContract::default(),
    };

    let request = reader_request(&context);
    let serialized = request.to_string();
    assert_eq!(request["benchmark"], "enterpriserag");
    assert_eq!(request["answer_protocol"], "enterpriserag-official-v1");
    assert_eq!(request["question"], "When does Project Finch launch?");
    assert!(serialized.contains("dsid_abc123"));
    assert!(serialized.contains("Project Finch launches Friday."));
    assert!(!serialized.contains("secret_question_id"));
    assert!(!serialized.contains("gold_answer"));
    assert!(!serialized.contains("expected_doc_ids"));
    assert!(!serialized.contains("answer_facts"));
}

#[test]
fn citation_failure_detects_stale_cited_context_items() {
    let context = BenchPackedContextRow {
        benchmark: "memora".to_string(),
        case_id: "case".to_string(),
        mode: "hybrid".to_string(),
        budget_tokens: 64,
        question: "q".to_string(),
        question_time_ms: None,
        context: CompiledMemoryContext {
            body: "### Memory span_old\nproject Beta is obsolete\n".to_string(),
            estimated_tokens: 8,
            budget: 64,
            included: vec![finch_memory::ContextItem {
                id: "span_old".to_string(),
                kind: "span".to_string(),
                estimated_tokens: 8,
                slot_ids: Vec::new(),
                source_text: Some("project Beta is obsolete".to_string()),
            }],
            truncated: false,
            support: AnswerSupportContract::default(),
            rule_outcomes: Vec::new(),
        },
        support: AnswerSupportContract {
            state: finch_memory::AnswerSupportState::Supported,
            source_claim_ids: Vec::new(),
            source_span_ids: vec!["span_old".to_string()],
            slots: Vec::new(),
        },
        slot_rankings: None,
    };
    let labels = BenchCase {
        benchmark: "memora".to_string(),
        case_id: "case".to_string(),
        memory_stream_id: "stream".to_string(),
        checkpoint_sequence: 0,
        task_type: "remembering".to_string(),
        question: "q".to_string(),
        answer: None,
        question_time_ms: None,
        events: Vec::new(),
        gold_event_ids: Vec::new(),
        required_exact_tokens: Vec::new(),
        positive_evidence_terms: Vec::new(),
        negative_evidence_terms: vec!["project Beta".to_string()],
        eval_questions: Vec::new(),
        metadata: Value::Null,
    };

    assert!(citation_points_to_negative_evidence(
        &context, &labels, "span_old"
    ));
    assert!(!citation_points_to_negative_evidence(
        &context, &labels, "missing"
    ));
}

/// Values that exist only in hidden `BenchCase` scoring fields, never in visible product text.
const HIDDEN_SENTINELS: [&str; 16] = [
    "sentinel_case_id",
    "sentinel_stream_id",
    "sentinel_task_type",
    "sentinel_gold_answer",
    "sentinel_gold_event",
    "sentinel_exact_token",
    "sentinel_positive_term",
    "sentinel_negative_term",
    "sentinel_eval_id",
    "sentinel_rubric",
    "sentinel_expected_answer",
    "sentinel_eval_type",
    "sentinel_metadata_key",
    "sentinel_metadata_value",
    "sentinel_entity_value",
    "sentinel_dependency",
];

/// Key names that carry scoring labels or fixture identity and never belong in a model request.
const FORBIDDEN_REQUEST_KEYS: [&str; 18] = [
    "benchmark",
    "case_id",
    "memory_stream_id",
    "checkpoint_sequence",
    "task_type",
    "question_type",
    "gold_event_ids",
    "required_exact_tokens",
    "positive_evidence_terms",
    "negative_evidence_terms",
    "eval_questions",
    "evaluation_question",
    "evaluation_type",
    "expected_answer",
    "reference_answer",
    "model_answer",
    "entity_values",
    "evidence_session_indices",
];

fn json_keys(value: &Value, out: &mut BTreeSet<String>) {
    match value {
        Value::Object(map) => {
            for (key, child) in map {
                out.insert(key.clone());
                json_keys(child, out);
            }
        }
        Value::Array(items) => items.iter().for_each(|child| json_keys(child, out)),
        _ => {}
    }
}

/// Returns the first scoring key name or hidden sentinel value found in a model-facing request.
fn scoring_field_leak(request: &Value) -> Option<String> {
    let mut keys = BTreeSet::new();
    json_keys(request, &mut keys);
    let serialized = request.to_string();
    for forbidden in FORBIDDEN_REQUEST_KEYS {
        if keys.contains(forbidden) {
            return Some(format!("forbidden key {forbidden}"));
        }
        if serialized.contains(forbidden) {
            return Some(format!("forbidden field name {forbidden}"));
        }
    }
    for sentinel in HIDDEN_SENTINELS {
        if serialized.contains(sentinel) {
            return Some(format!("hidden value {sentinel}"));
        }
    }
    if serialized.contains("sentinel_") {
        return Some("an unlisted sentinel value".to_string());
    }
    None
}

/// Fails when a model-facing request carries a scoring key name or a hidden sentinel value.
fn assert_request_hides_scoring_fields(family: &str, request: &Value) {
    if let Some(leak) = scoring_field_leak(request) {
        panic!("{family} request leaked {leak}");
    }
}

#[test]
fn the_leakage_check_rejects_leaking_requests() {
    for leaking in [
        json!({"task_type": "remembering"}),
        json!({"events": [{"text": "sentinel_gold_answer"}]}),
        json!({"slots": [{"expected_answer": "Ana"}]}),
        json!({"candidates": [{"note": "sentinel_unlisted_future_field"}]}),
    ] {
        assert!(
            scoring_field_leak(&leaking).is_some(),
            "the leakage check missed {leaking}"
        );
    }
    assert!(scoring_field_leak(&json!({
        "question": "¿Quién revisa el inventario?",
        "events": [{"event_id": "evento", "text": "倉庫の担当責任者は山田です。"}]
    }))
    .is_none());
}

fn leakage_event(event_id: &str, actor: &str, text: &str, at_ms: i64) -> BenchEvent {
    BenchEvent {
        event_id: event_id.to_string(),
        session_id: format!("sesión_{event_id}"),
        actor: actor.to_string(),
        text: text.to_string(),
        event_time_ms: Some(at_ms),
        metadata: json!({"sentinel_metadata_key": "sentinel_metadata_value"}),
    }
}

/// Invented multilingual product case. Every hidden scoring field holds a sentinel value.
fn leakage_case(
    checkpoint_sequence: usize,
    question_time_ms: i64,
    events: Vec<BenchEvent>,
) -> BenchCase {
    BenchCase {
        benchmark: BenchmarkKind::Memora.as_str().to_string(),
        case_id: "sentinel_case_id".to_string(),
        memory_stream_id: "sentinel_stream_id".to_string(),
        checkpoint_sequence,
        task_type: "sentinel_task_type".to_string(),
        question: "¿Quién revisa ahora el inventario del almacén?".to_string(),
        answer: Some("sentinel_gold_answer".to_string()),
        question_time_ms: Some(question_time_ms),
        events,
        gold_event_ids: vec!["sentinel_gold_event".to_string()],
        required_exact_tokens: vec!["sentinel_exact_token".to_string()],
        positive_evidence_terms: vec!["sentinel_positive_term".to_string()],
        negative_evidence_terms: vec!["sentinel_negative_term".to_string()],
        eval_questions: vec![BenchEvalQuestion {
            id: "sentinel_eval_id".to_string(),
            question: "sentinel_rubric".to_string(),
            expected_answer: "sentinel_expected_answer".to_string(),
            evaluation_type: "sentinel_eval_type".to_string(),
        }],
        metadata: json!({
            "sentinel_metadata_key": "sentinel_metadata_value",
            "entity": "sentinel_entity_value",
            "dependency": "sentinel_dependency",
        }),
    }
}

fn leakage_config(root: &Path, state_selector_command: Option<String>) -> BenchmarkRunConfig {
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
        state_selector_command,
        extractor_command: None,
        extractor_cache_dir: Some(root.join("cache")),
        lifecycle_repair: false,
        lifecycle_repair_command: None,
        limit: None,
    }
}

/// Seeds an active `on_change` dependency rule whose trigger slot still waits for later evidence.
fn seed_leakage_dependency_rule(store: &MemoryStore, embeddings: &EmbeddingLookup) {
    let rule_case = leakage_case(
        0,
        10,
        vec![leakage_event(
            "evento_regla",
            "user",
            "La revisión del inventario depende de la persona responsable del almacén.",
            10,
        )],
    );
    let ingest = ingest_case(store, &rule_case, embeddings).unwrap();
    apply_prepared_extractor(
        store,
        &rule_case,
        &ingest,
        PreparedExtractor {
            response: json!({
                "claims": [
                    {"id":"responsable","text":"La persona responsable del almacén es Ana.","subject":"almacén","predicate":"persona responsable","object_value":"Ana","claim_kind":"fact","polarity":"affirmative","source_event_ids":["evento_regla"],"valid_from_ms":10,"confidence":1.0},
                    {"id":"inventario","text":"La revisión del inventario la hace Ana.","subject":"almacén","predicate":"revisión de inventario","object_value":"Ana","claim_kind":"fact","polarity":"affirmative","source_event_ids":["evento_regla"],"valid_from_ms":10,"confidence":1.0}
                ],
                "rules": [{"id":"inventario_depende_responsable","trigger_claim_id":"responsable","trigger_subject":"almacén","trigger_predicate":"persona responsable","target_claim_id":"inventario","target_subject":"almacén","target_predicate":"revisión de inventario","target_match":"exact_slot","activation":"on_change","action":"mark_unsupported","value_template":null,"value":null,"source_event_ids":["evento_regla"],"valid_from_ms":10,"confidence":1.0}],
                "corrections": [],
                "entities": [],
                "slot_aliases": []
            }),
            cache_hit: false,
            latency_ms: 0,
            cache_key: "leakage_seed".to_string(),
            request_hash: 1,
        },
    )
    .unwrap();
}

fn leakage_packed_context(case: &BenchCase, span_id: &str, text: &str) -> BenchPackedContextRow {
    BenchPackedContextRow {
        benchmark: case.benchmark.clone(),
        case_id: case.case_id.clone(),
        mode: "hybrid".to_string(),
        budget_tokens: 512,
        question: case.question.clone(),
        question_time_ms: case.question_time_ms,
        context: CompiledMemoryContext {
            body: format!("### Memory {span_id}\n{text}"),
            estimated_tokens: 8,
            budget: 512,
            included: vec![finch_memory::ContextItem {
                id: span_id.to_string(),
                kind: "span".to_string(),
                estimated_tokens: 8,
                slot_ids: Vec::new(),
                source_text: Some(text.to_string()),
            }],
            truncated: false,
            support: AnswerSupportContract {
                state: finch_memory::AnswerSupportState::Supported,
                source_claim_ids: Vec::new(),
                source_span_ids: vec![span_id.to_string()],
                slots: Vec::new(),
            },
            rule_outcomes: Vec::new(),
        },
        support: AnswerSupportContract {
            state: finch_memory::AnswerSupportState::Supported,
            source_claim_ids: Vec::new(),
            source_span_ids: vec![span_id.to_string()],
            slots: Vec::new(),
        },
        slot_rankings: None,
    }
}

/// Every model-facing request family must hide the case's scoring fields.
///
/// Judge and official export requests are post-answer scoring boundaries and are excluded by
/// design; they legitimately join gold labels after Finch has already answered.
#[test]
fn every_behavior_request_family_hides_hidden_scoring_fields() {
    let _guard = BENCH_TEST_MUTEX.lock().unwrap();
    let root = temp_dir("behavior_request_leakage");
    let store = crate::util::create_memory_store(&root.join("store"), 3).unwrap();
    let capture = root.join("state_selector_request.json");
    let config = leakage_config(
        &root,
        Some(format!(
            "cat > '{}'; printf '%s' '{{\"selections\":[]}}'",
            capture.display()
        )),
    );
    let embeddings = EmbeddingLookup::load(&config).unwrap();
    seed_leakage_dependency_rule(&store, &embeddings);

    let case = leakage_case(
        1,
        30,
        vec![
            leakage_event(
                "evento_cubierto",
                "user",
                "La reunión del almacén se movió al martes por la mañana.",
                20,
            ),
            leakage_event(
                "evento_no_cubierto",
                "user",
                "倉庫の担当責任者は山田に変わりました。",
                30,
            ),
        ],
    );
    let ingest = ingest_case(&store, &case, &embeddings).unwrap();

    let primary = json!({
        "claims": [{"id":"reunion","text":"La reunión del almacén es el martes.","activation":"active","subject":"almacén","predicate":"día de reunión","object_value":"martes","claim_kind":"fact","polarity":"affirmative","derived":false,"source_event_ids":["evento_cubierto"],"valid_from_ms":20,"valid_to_ms":null,"confidence":1.0}],
        "rules": [],
        "corrections": []
    });

    let dependency_primary = json!({
        "claims": [
            {"id":"reunion","subject":"almacén","predicate":"día de reunión","object_value":"martes","activation":"active","source_event_ids":["evento_cubierto"]},
            {"id":"turno","subject":"almacén","predicate":"turno","object_value":"mañana","activation":"active","source_event_ids":["evento_cubierto"]}
        ],
        "rules": [],
        "corrections": []
    });

    let extraction = extractor_request(&case);
    assert_eq!(extraction["phase"], "extract_records");
    assert_request_hides_scoring_fields("primary extractor", &extraction);

    let identity = identity_extractor_request(&case, &primary);
    assert_eq!(identity["phase"], "extract_identity_records");
    assert_request_hides_scoring_fields("identity extractor", &identity);

    let known_slots = store
        .canonical_slot_binding_contexts(&scope_for_case(&case), 1_024, case.question_time_ms)
        .unwrap();
    assert!(!known_slots.is_empty(), "seeded slots are needed to bind");
    let binding = slot_binding_request(&dependency_primary, &known_slots)
        .expect("grounded endpoints and known slots request slot binding");
    assert_eq!(binding["phase"], "bind_slots");
    assert_request_hides_scoring_fields("slot binder", &binding);

    let unbound_correction = json!({
        "claims": [],
        "corrections": [{
            "id": "borrado_responsable",
            "operation": "tombstone",
            "target_type": "claim",
            "target_ids": [],
            "target_subject": "倉庫",
            "target_predicate": "担当責任者",
            "source_event_ids": ["evento_no_cubierto"],
            "effective_at_ms": 30
        }]
    });
    let correction_targets =
        correction_target_resolution_request(&case, &known_slots, &unbound_correction)
            .expect("an unbound destructive correction and an existing catalog request resolution");
    assert_eq!(correction_targets["phase"], "resolve_correction_targets");
    assert_request_hides_scoring_fields("correction target resolver", &correction_targets);

    let hits = store
        .keyword_search_spans(&scope_for_case(&case), &case.question, 5, 32, None)
        .unwrap();
    assert!(!hits.is_empty(), "reranking needs retrieved candidates");
    let rerank = rerank_request(&case, &hits);
    assert!(!rerank["candidates"].as_array().unwrap().is_empty());
    assert_request_hides_scoring_fields("reranker", &rerank);

    let selected = select_state_slots(&store, &case, &config, &[]).unwrap();
    assert!(selected.is_empty(), "the stub selector selects nothing");
    let captured: Value =
        serde_json::from_str(&fs::read_to_string(&capture).unwrap()).expect("captured request");
    assert!(!captured["slots"].as_array().unwrap().is_empty());
    assert_request_hides_scoring_fields("state selector", &captured);

    let repair = lifecycle_repair_plan(&store, &case, &primary)
        .unwrap()
        .expect("an uncovered user event plus a waiting trigger requests lifecycle repair");
    assert_eq!(repair.request["phase"], "repair_lifecycle_state");
    assert_request_hides_scoring_fields("lifecycle repair", &repair.request);
    assert_request_hides_scoring_fields("lifecycle repair authority", &repair.authority);

    let repairable_slot_id = repair.authority["repairable_trigger_slots"][0]["slot_id"]
        .as_str()
        .expect("repairable trigger slot id")
        .to_string();
    let repair_binding = slot_binding_request(
        &json!({
            "claims": [{"id":"responsable_nuevo","subject":"倉庫","predicate":"担当責任者","object_value":"山田","source_event_ids":["evento_no_cubierto"]}],
            "corrections": []
        }),
        &repair.known_slots,
    )
    .expect("repair surfaces and a restricted catalog request binding");
    assert_eq!(repair_binding["phase"], "bind_slots");
    assert_request_hides_scoring_fields("lifecycle repair slot binder", &repair_binding);

    let repair_response = json!({
        "claims": [{"id":"responsable_nuevo","text":"倉庫の担当責任者は山田です。","subject":"倉庫","predicate":"担当責任者","slot_id":repairable_slot_id,"object_value":"山田","source_event_ids":["evento_no_cubierto"],"valid_from_ms":30,"confidence":1.0}],
        "corrections": []
    });
    let repair_verification =
        lifecycle_repair_verification_request(&repair.authority, &repair_response);
    let repair_candidates = repair_verification["candidates"].as_array().unwrap();
    assert!(!repair_candidates.is_empty());

    let visible_event_ids = case
        .events
        .iter()
        .map(|event| event.event_id.as_str())
        .collect::<HashSet<_>>();
    let accepted = repair_candidates
        .iter()
        .filter_map(|candidate| candidate["candidate_id"].as_str().map(str::to_string))
        .collect::<HashSet<_>>();
    let repair_confirmation =
        lifecycle_repair_slot_confirmation_request(&repair_verification, &accepted)
            .expect("accepted candidates request slot confirmation");
    assert_eq!(
        repair_confirmation["phase"],
        "confirm_lifecycle_repair_slot"
    );
    assert_request_hides_scoring_fields("lifecycle repair slot confirmation", &repair_confirmation);
    let candidates = repair_confirmation["candidates"].as_array().unwrap();
    for candidate in candidates {
        assert_eq!(
            candidate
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
            "only accepted candidates, their bound state, and evidence reach the decision"
        );
        assert_eq!(
            candidate["repair_slot"]["slot_id"].as_str(),
            Some(repairable_slot_id.as_str())
        );
        for event in candidate["evidence_events"].as_array().unwrap() {
            assert!(
                visible_event_ids.contains(event["event_id"].as_str().unwrap()),
                "a decision may only see events visible in this case: {event}"
            );
        }
    }

    let dependency_repair = dependency_rule_repair_request(&store, &case, &dependency_primary)
        .unwrap()
        .expect("two grounded endpoints on rule-uncovered evidence request rule repair");
    assert_eq!(dependency_repair["phase"], "repair_dependency_rules");
    assert_request_hides_scoring_fields("dependency-rule repair", &dependency_repair);

    let dependency_repair_response = json!({
        "rules": [{
            "id":"reunion_depende_turno",
            "trigger_claim_id":"turno","trigger_slot_id":null,
            "trigger_subject":"almacén","trigger_predicate":"turno",
            "target_claim_id":"reunion","target_slot_id":null,
            "target_subject":"almacén","target_predicate":"día de reunión",
            "target_match":"exact_slot","activation":"on_change","action":"mark_unsupported",
            "value_template":null,"value":null,
            "source_event_ids":["evento_cubierto"],"valid_from_ms":20,"confidence":1.0
        }]
    });
    let dependency_verification = dependency_rule_repair_verification_request(
        &dependency_repair,
        &dependency_repair_response,
    )
    .unwrap();
    assert_eq!(
        dependency_verification["phase"],
        "verify_dependency_rule_repair"
    );
    assert!(!dependency_verification["candidates"]
        .as_array()
        .unwrap()
        .is_empty());
    assert_request_hides_scoring_fields(
        "dependency-rule repair verifier",
        &dependency_verification,
    );

    let span_id = ingest
        .span_ids_by_event_id
        .get("evento_no_cubierto")
        .and_then(|ids| ids.first())
        .expect("ingested span")
        .clone();
    let context = leakage_packed_context(&case, &span_id, "倉庫の担当責任者は山田に変わりました。");
    let reader = reader_request(&context);
    assert!(reader.get("system").is_some());
    assert!(reader.get("support_contract").is_some());
    assert_request_hides_scoring_fields("reader", &reader);

    let _ = fs::remove_dir_all(root);
}
