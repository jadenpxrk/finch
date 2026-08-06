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
