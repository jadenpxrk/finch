use super::*;

#[test]
fn extractor_rules_materialize_multi_hop_derived_state_without_labels() {
    let _guard = BENCH_TEST_MUTEX.lock().unwrap();
    let root = temp_dir("extractor_rule_runner");
    let persona = root.join("weekly").join("software_engineer");
    fs::create_dir_all(persona.join("conversations")).unwrap();
    fs::write(
        persona.join("conversations/session_0001.json"),
        r#"{
            "session_id": 1,
            "date": "2025-06-01",
            "persona": "software_engineer",
            "conversation": [
                {"turn":1,"speaker":"user","message":"If the source project status changes, mirror project status follows it.","share_memory":false},
                {"turn":2,"speaker":"user","message":"If the mirror project status changes, downstream project status follows it.","share_memory":false},
                {"turn":3,"speaker":"user","message":"The source project status is green.","share_memory":false}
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
                    "question":"What is the mirror project status?",
                    "question_date":"2025-06-07",
                    "memory_evidence":{"fact":"mirror project status follows it"},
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
            budgets: vec![512],
            k: 5,
            scan_limit: 32,
            embedding_dim: 32,
            embedding_cache_path: None,
            write_policy: "raw-only".to_string(),
            rerank_command: None,
            rerank_cache_dir: None,
            state_selector_command: None,
            extractor_command: Some(r#"cat >/dev/null; printf '{"claims":[{"id":"claim_source_status","text":"The source project status is green.","subject":"source_project","predicate":"status","object_value":"green","claim_kind":"fact","polarity":"affirmative","derived":false,"source_event_ids":["1:2"],"confidence":1.0},{"id":"claim_mirror_slot","text":"The mirror status is rule-defined.","activation":"conditional","subject":"mirror_project","predicate":"status","object_value":null,"claim_kind":"constraint","polarity":"uncertain","derived":false,"source_event_ids":["1:0"],"confidence":1.0},{"id":"claim_downstream_slot","text":"The downstream status is rule-defined.","activation":"conditional","subject":"downstream_project","predicate":"status","object_value":null,"claim_kind":"constraint","polarity":"uncertain","derived":false,"source_event_ids":["1:1"],"confidence":1.0}],"rules":[{"id":"rule_status_mirror","trigger_claim_id":"claim_source_status","trigger_subject":"source_project","trigger_predicate":"status","target_subject":"mirror_project","target_predicate":"status","target_claim_id":"claim_mirror_slot","action":"derive_value","value_template":"{value}","source_event_ids":["1:0"],"valid_from_ms":0,"confidence":1.0},{"id":"rule_status_downstream","trigger_claim_id":"claim_mirror_slot","trigger_subject":"mirror_project","trigger_predicate":"status","target_subject":"downstream_project","target_predicate":"status","target_claim_id":"claim_downstream_slot","action":"derive_value","value_template":"{value}","source_event_ids":["1:1"],"valid_from_ms":0,"confidence":1.0}],"corrections":[]}'"#.to_string()),
            extractor_cache_dir: None,
            lifecycle_repair: false,
            lifecycle_repair_command: None,
            limit: None,
        },
        &run_dir,
    )
    .unwrap();

    let extractions = fs::read_to_string(run_dir.join("ingest/extractions.jsonl")).unwrap();
    assert!(extractions.contains(r#""generated_record_type":"derived_claim""#));
    assert!(extractions.contains(r#""external_rule_id":"rule_status_mirror""#));
    assert!(extractions.contains(r#""external_rule_id":"rule_status_downstream""#));
    assert!(extractions.contains(r#""rule_hop":2"#));
    assert!(extractions.contains(r#""leakage_fields_used":false"#));
    let contexts = fs::read_to_string(run_dir.join("packing/packed_contexts.jsonl")).unwrap();
    let context_row: Value = serde_json::from_str(contexts.lines().next().unwrap()).unwrap();
    let body = context_row["context"]["body"].as_str().unwrap();
    assert!(body.contains("### ResolvedAnswerState"));
    assert!(body.contains("state_kind: derived"));
    assert!(body.contains("slot: mirror_project / status"));
    assert!(body.contains("slot: downstream_project / status"));
    assert!(body.contains("value: green"));
    let _ = fs::remove_dir_all(root);
}

#[test]
fn extractor_rule_resolver_matches_canonical_trigger_slots() {
    let _guard = BENCH_TEST_MUTEX.lock().unwrap();
    let root = temp_dir("extractor_rule_canonical_runner");
    let persona = root.join("weekly").join("software_engineer");
    fs::create_dir_all(persona.join("conversations")).unwrap();
    fs::write(
        persona.join("conversations/session_0001.json"),
        r#"{
            "session_id": 1,
            "date": "2025-06-01",
            "persona": "software_engineer",
            "conversation": [
                {"turn":1,"speaker":"user","message":"When the project owner changes, the reviewer follows the owner.","share_memory":false},
                {"turn":2,"speaker":"user","message":"Eli reviews the project for now.","share_memory":false},
                {"turn":3,"speaker":"user","message":"The project owner is Dana.","share_memory":false}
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
                    "question":"Who reviews the project?",
                    "question_date":"2025-06-07",
                    "memory_evidence":{"fact":"reviewer follows the owner"},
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
            budgets: vec![512],
            k: 5,
            scan_limit: 32,
            embedding_dim: 32,
            embedding_cache_path: None,
            write_policy: "raw-only".to_string(),
            rerank_command: None,
            rerank_cache_dir: None,
            state_selector_command: None,
            extractor_command: Some(r#"cat >/dev/null; printf '{"claims":[{"id":"claim_old_reviewer","text":"Eli reviews the project for now.","subject":"project","predicate":"Reviewer","object_value":"Eli","claim_kind":"fact","polarity":"affirmative","derived":false,"source_event_ids":["1:1"],"valid_from_ms":10,"confidence":1.0},{"id":"claim_project_owner","text":"The project owner is Dana.","subject":"project","predicate":"Owner","object_value":"Dana","claim_kind":"fact","polarity":"affirmative","derived":false,"source_event_ids":["1:2"],"valid_from_ms":20,"confidence":1.0}],"rules":[{"id":"rule_reviewer_follows_owner","trigger_claim_id":"claim_project_owner","trigger_subject":" project ","trigger_predicate":" owner ","target_subject":"project","target_predicate":"reviewer","target_claim_id":"claim_old_reviewer","action":"derive_value","value_template":"{value}","source_event_ids":["1:0"],"valid_from_ms":0,"confidence":1.0},{"id":"rule_reviewer_needs_reconfirm","trigger_claim_id":"claim_project_owner","trigger_subject":"project","trigger_predicate":"owner","target_subject":"project","target_predicate":"reviewer","target_claim_id":"claim_old_reviewer","action":"mark_unsupported","value_template":null,"value":null,"source_event_ids":["1:0"],"valid_from_ms":0,"confidence":1.0},{"id":"rule_unknown_source","trigger_subject":"project","trigger_predicate":"owner","target_subject":"project","target_predicate":"approver","action":"derive_value","value_template":"{value}","source_event_ids":["missing-event"],"valid_from_ms":0,"confidence":1.0}],"corrections":[]}'"#.to_string()),
            extractor_cache_dir: None,
            lifecycle_repair: false,
            lifecycle_repair_command: None,
            limit: None,
        },
        &run_dir,
    )
    .unwrap();

    let extractions = fs::read_to_string(run_dir.join("ingest/extractions.jsonl")).unwrap();
    assert!(extractions.contains(r#""generated_record_type":"rule""#));
    assert!(extractions.contains(r#""canonical_trigger_predicate":"owner""#));
    assert!(extractions.contains(r#""generated_record_type":"dropped_rule""#));
    assert!(extractions.contains(r#""unknown_event_id":"missing-event""#));
    assert!(extractions.contains(r#""generated_record_type":"derived_claim""#));
    assert!(extractions.contains(r#""external_rule_id":"rule_reviewer_follows_owner""#));
    let contexts = fs::read_to_string(run_dir.join("packing/packed_contexts.jsonl")).unwrap();
    let context_row: Value = serde_json::from_str(contexts.lines().next().unwrap()).unwrap();
    let body = context_row["context"]["body"].as_str().unwrap();
    assert!(body.contains("### ResolvedAnswerState"));
    assert!(body.contains("state_kind: derived"));
    assert!(!body.contains("### UnsupportedState"));
    assert!(body.contains("slot: project / Reviewer"));
    assert!(body.contains("value: Dana"));
    assert!(!body.contains("value: Eli"));
    assert!(body.contains("Eli reviews the project for now."));
    let _ = fs::remove_dir_all(root);
}

#[test]
fn extractor_rule_resolver_keeps_later_supported_target_on_initial_rule_ingest() {
    let _guard = BENCH_TEST_MUTEX.lock().unwrap();
    let root = temp_dir("extractor_rule_mark_unsupported_fallback_runner");
    let persona = root.join("weekly").join("software_engineer");
    fs::create_dir_all(persona.join("conversations")).unwrap();
    fs::write(
        persona.join("conversations/session_0001.json"),
        r#"{
            "session_id": 1,
            "date": "2025-06-01",
            "persona": "software_engineer",
            "conversation": [
                {"turn":1,"speaker":"user","message":"Approver follows reviewer changes.","share_memory":false},
                {"turn":2,"speaker":"user","message":"The project reviewer is noted.","share_memory":false},
                {"turn":3,"speaker":"user","message":"The approver is Eli.","share_memory":false},
                {"turn":4,"speaker":"user","message":"The project owner changed.","share_memory":false}
            ]
        }"#,
    )
    .unwrap();
    fs::write(
        persona.join("evaluation_questions_software_engineer.json"),
        r#"{
            "persona":"software_engineer",
            "questions":{
                "remembering":[
                    {"question_id":"q1","question":"Who is the approver?","question_date":"2025-06-07","memory_evidence":{"fact":"approver follows reviewer"},"forgetting_evidence":{}}
                ]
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
            budgets: vec![512],
            k: 5,
            scan_limit: 32,
            embedding_dim: 32,
            embedding_cache_path: None,
            write_policy: "raw-only".to_string(),
            rerank_command: None,
            rerank_cache_dir: None,
            state_selector_command: None,
            extractor_command: Some(r#"cat >/dev/null; printf '{"claims":[{"id":"claim_reviewer","text":"The project reviewer is noted.","subject":"project","predicate":"reviewer","claim_kind":"fact","polarity":"affirmative","derived":false,"source_event_ids":["1:2"],"confidence":1.0},{"id":"claim_approver","text":"The approver is Eli.","subject":"project","predicate":"approver","object_value":"Eli","claim_kind":"fact","polarity":"affirmative","derived":false,"source_event_ids":["1:3"],"confidence":1.0}],"rules":[{"id":"rule_derive_no_value","trigger_claim_id":"claim_reviewer","trigger_subject":" project ","trigger_predicate":" reviewer ","target_subject":"project","target_predicate":"approver","target_claim_id":"claim_approver","action":"derive_value","value_template":"{value}","source_event_ids":["1:0"],"valid_from_ms":0,"confidence":1.0},{"id":"rule_mark_unsupported","trigger_claim_id":"claim_reviewer","trigger_subject":"project","trigger_predicate":"reviewer","target_subject":"project","target_predicate":"approver","target_claim_id":"claim_approver","action":"mark_unsupported","value_template":null,"value":null,"source_event_ids":["1:0"],"valid_from_ms":0,"confidence":1.0}],"corrections":[]}'"#.to_string()),
            extractor_cache_dir: None,
            lifecycle_repair: false,
            lifecycle_repair_command: None,
            limit: None,
        },
        &run_dir,
    )
    .unwrap();

    let extractions = fs::read_to_string(run_dir.join("ingest/extractions.jsonl")).unwrap();
    assert!(!extractions.contains(r#""generated_record_type":"derived_claim""#));
    assert!(!extractions.contains(r#""external_rule_id":"rule_derive_no_value""#));

    let contexts = fs::read_to_string(run_dir.join("packing/packed_contexts.jsonl")).unwrap();
    let context_row: Value = serde_json::from_str(contexts.lines().next().unwrap()).unwrap();
    let body = context_row["context"]["body"].as_str().unwrap();
    assert!(!body.contains("support_state: unsupported"));
    assert!(body.contains("value: Eli"));
    let _ = fs::remove_dir_all(root);
}

#[test]
fn extractor_rule_resolver_does_not_unsupported_without_active_target() {
    let _guard = BENCH_TEST_MUTEX.lock().unwrap();
    let root = temp_dir("extractor_rule_no_target_unsupported_skip_runner");
    let persona = root.join("weekly").join("software_engineer");
    fs::create_dir_all(persona.join("conversations")).unwrap();
    fs::write(
        persona.join("conversations/session_0001.json"),
        r#"{
            "session_id": 1,
            "date": "2025-06-01",
            "persona": "software_engineer",
            "conversation": [
                {"turn":1,"speaker":"user","message":"Approver follows reviewer changes.","share_memory":false},
                {"turn":2,"speaker":"user","message":"The project reviewer is now Morgan.","share_memory":false}
            ]
        }"#,
    )
    .unwrap();
    fs::write(
        persona.join("evaluation_questions_software_engineer.json"),
        r#"{
            "persona":"software_engineer",
            "questions":{
                "remembering":[
                    {"question_id":"q1","question":"Who is the approver?","question_date":"2025-06-07","memory_evidence":{"fact":"approver follows reviewer"},"forgetting_evidence":{}}
                ]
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
            budgets: vec![512],
            k: 5,
            scan_limit: 32,
            embedding_dim: 32,
            embedding_cache_path: None,
            write_policy: "raw-only".to_string(),
            rerank_command: None,
            rerank_cache_dir: None,
            state_selector_command: None,
            extractor_command: Some(r#"cat >/dev/null; printf '{"claims":[{"id":"claim_reviewer","text":"The project reviewer is now Morgan.","subject":"project","predicate":"reviewer","object_value":"Morgan","claim_kind":"fact","polarity":"affirmative","derived":false,"source_event_ids":["1:1"],"confidence":1.0},{"id":"claim_approver_slot","text":"The approver slot is rule-defined.","activation":"conditional","subject":"project","predicate":"approver","object_value":null,"claim_kind":"constraint","polarity":"uncertain","derived":false,"source_event_ids":["1:0"],"confidence":1.0}],"rules":[{"id":"rule_mark_unsupported","trigger_claim_id":"claim_reviewer","trigger_subject":"project","trigger_predicate":"reviewer","target_subject":"project","target_predicate":"approver","target_claim_id":"claim_approver_slot","action":"mark_unsupported","value_template":null,"value":null,"source_event_ids":["1:0"],"valid_from_ms":0,"confidence":1.0}],"corrections":[]}'"#.to_string()),
            extractor_cache_dir: None,
            lifecycle_repair: false,
            lifecycle_repair_command: None,
            limit: None,
        },
        &run_dir,
    )
    .unwrap();

    let extractions = fs::read_to_string(run_dir.join("ingest/extractions.jsonl")).unwrap();
    assert!(extractions.contains(r#""generated_record_type":"claim""#));
    assert!(!extractions.contains(r#""generated_record_type":"derived_claim""#));
    let _ = fs::remove_dir_all(root);
}

#[test]
fn extractor_rule_resolver_marks_dependent_slot_unsupported_after_change() {
    let _guard = BENCH_TEST_MUTEX.lock().unwrap();
    let root = temp_dir("extractor_rule_invalidates_dependent_runner");
    let persona = root.join("weekly").join("software_engineer");
    fs::create_dir_all(persona.join("conversations")).unwrap();
    fs::write(
        persona.join("conversations/session_0001.json"),
        r#"{
            "session_id": 1,
            "date": "2025-06-01",
            "persona": "software_engineer",
            "conversation": [
                {"turn":1,"speaker":"user","message":"When the payment vendor changes, the billing contact must be reconfirmed.","share_memory":false},
                {"turn":2,"speaker":"user","message":"The payment vendor is Legacy Pay.","share_memory":false},
                {"turn":3,"speaker":"user","message":"Morgan handles billing for the current vendor.","share_memory":false},
                {"turn":4,"speaker":"user","message":"The payment vendor changed to Northstar Pay.","share_memory":false}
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
                    "question":"Who is the current billing contact?",
                    "question_date":"2025-06-07",
                    "memory_evidence":{"fact":"billing contact must be reconfirmed"},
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
            budgets: vec![512],
            k: 5,
            scan_limit: 32,
            embedding_dim: 32,
            embedding_cache_path: None,
            write_policy: "raw-only".to_string(),
            rerank_command: None,
            rerank_cache_dir: None,
            state_selector_command: None,
            extractor_command: Some(r#"cat >/dev/null; printf '{"claims":[{"id":"claim_payment_vendor_prior","text":"The payment vendor is Legacy Pay.","subject":"account","predicate":"payment_vendor","object_value":"Legacy Pay","claim_kind":"fact","polarity":"affirmative","derived":false,"source_event_ids":["1:1"],"valid_from_ms":5,"confidence":1.0},{"id":"claim_billing_contact_old","text":"Morgan handles billing for the current vendor.","subject":"account","predicate":"Billing Contact","object_value":"Morgan","claim_kind":"fact","polarity":"affirmative","derived":false,"source_event_ids":["1:2"],"valid_from_ms":10,"confidence":1.0},{"id":"claim_payment_vendor_new","text":"The payment vendor changed to Northstar Pay.","subject":"account","predicate":"payment_vendor","object_value":"Northstar Pay","claim_kind":"fact","polarity":"affirmative","derived":false,"source_event_ids":["1:3"],"valid_from_ms":20,"confidence":1.0}],"rules":[{"id":"rule_billing_contact_depends_on_vendor","trigger_claim_id":"claim_payment_vendor_new","trigger_subject":"account","trigger_predicate":"payment_vendor","target_subject":"account","target_predicate":"billing_contact","target_claim_id":"claim_billing_contact_old","activation":"on_change","action":"mark_unsupported","value_template":null,"value":null,"source_event_ids":["1:0"],"valid_from_ms":0,"confidence":1.0}],"corrections":[]}'"#.to_string()),
            extractor_cache_dir: None,
            lifecycle_repair: false,
            lifecycle_repair_command: None,
            limit: None,
        },
        &run_dir,
    )
    .unwrap();

    let extractions = fs::read_to_string(run_dir.join("ingest/extractions.jsonl")).unwrap();
    assert!(extractions.contains(r#""generated_record_type":"derived_claim""#));
    assert!(extractions.contains(r#""external_rule_id":"rule_billing_contact_depends_on_vendor""#));
    let contexts = fs::read_to_string(run_dir.join("packing/packed_contexts.jsonl")).unwrap();
    let context_row: Value = serde_json::from_str(contexts.lines().next().unwrap()).unwrap();
    let body = context_row["context"]["body"].as_str().unwrap();
    assert!(body.contains("### ResolvedAnswerState"));
    assert!(body.contains("state_kind: unsupported"));
    assert!(body.contains("support_state: unsupported"));
    assert!(body.contains("slot: account / Billing Contact"));
    assert!(!body.contains("value: Morgan"));
    assert!(body.contains("Morgan handles billing for the current vendor."));
    let _ = fs::remove_dir_all(root);
}

#[test]
fn extractor_rule_resolver_marks_dependent_slot_unsupported_with_structured_generic_target() {
    let _guard = BENCH_TEST_MUTEX.lock().unwrap();
    let root = temp_dir("extractor_rule_invalidates_dependent_runner_generic");
    let persona = root.join("weekly").join("software_engineer");
    fs::create_dir_all(persona.join("conversations")).unwrap();
    fs::write(
        persona.join("conversations/session_0001.json"),
        r#"{
            "session_id": 1,
            "date": "2025-06-01",
            "persona": "software_engineer",
            "conversation": [
                {"turn":1,"speaker":"user","message":"When the payment vendor changes, the billing contact must be reconfirmed.","share_memory":false},
                {"turn":2,"speaker":"user","message":"The payment vendor is Legacy Pay.","share_memory":false},
                {"turn":3,"speaker":"user","message":"Morgan handles billing for the current vendor.","share_memory":false},
                {"turn":4,"speaker":"user","message":"The payment vendor changed to Northstar Pay.","share_memory":false}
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
                    "question":"Who is the current billing contact?",
                    "question_date":"2025-06-07",
                    "memory_evidence":{"fact":"billing contact must be reconfirmed"},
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
            budgets: vec![512],
            k: 5,
            scan_limit: 32,
            embedding_dim: 32,
            embedding_cache_path: None,
            write_policy: "raw-only".to_string(),
            rerank_command: None,
            rerank_cache_dir: None,
            state_selector_command: None,
            extractor_command: Some(r#"cat >/dev/null; printf '{"claims":[{"id":"claim_payment_vendor_prior","text":"The payment vendor is Legacy Pay.","subject":"account","predicate":"payment_vendor","object_value":"Legacy Pay","claim_kind":"fact","polarity":"affirmative","derived":false,"source_event_ids":["1:1"],"valid_from_ms":5,"confidence":1.0},{"id":"claim_billing_contact_old","text":"Morgan handles billing for the current vendor.","subject":"account","predicate":"Billing Contact","object_value":"Morgan","claim_kind":"fact","polarity":"affirmative","derived":false,"source_event_ids":["1:2"],"valid_from_ms":10,"confidence":1.0},{"id":"claim_payment_vendor_new","text":"The payment vendor changed to Northstar Pay.","subject":"account","predicate":"payment_vendor","object_value":"Northstar Pay","claim_kind":"fact","polarity":"affirmative","derived":false,"source_event_ids":["1:3"],"valid_from_ms":20,"confidence":1.0}],"rules":[{"id":"rule_billing_contact_depends_on_vendor","trigger_claim_id":"claim_payment_vendor_new","trigger_subject":"account","trigger_predicate":"payment_vendor","target_subject":"account","target_predicate":"vendor_dependent_slot","target_claim_id":"claim_billing_contact_old","target_match":"any_active_slot_for_subject","activation":"on_change","action":"mark_unsupported","value_template":null,"value":null,"source_event_ids":["1:0"],"valid_from_ms":0,"confidence":1.0}],"corrections":[]}'"#.to_string()),
            extractor_cache_dir: None,
            lifecycle_repair: false,
            lifecycle_repair_command: None,
            limit: None,
        },
        &run_dir,
    )
    .unwrap();

    let contexts = fs::read_to_string(run_dir.join("packing/packed_contexts.jsonl")).unwrap();
    let context_row: Value = serde_json::from_str(contexts.lines().next().unwrap()).unwrap();
    let body = context_row["context"]["body"].as_str().unwrap();
    assert!(body.contains("### ResolvedAnswerState"));
    assert!(body.contains("state_kind: unsupported"));
    assert!(body.contains("slot: account / Billing Contact"));
    assert!(body.contains("support_state: unsupported"));
    assert!(!body.contains("value: Morgan"));
    assert!(body.contains("Morgan handles billing for the current vendor."));
    assert!(body.contains("### Memory"));
    let _ = fs::remove_dir_all(root);
}

#[test]
fn extractor_rules_materialize_unsupported_state_without_labels() {
    let _guard = BENCH_TEST_MUTEX.lock().unwrap();
    let root = temp_dir("extractor_unsupported_rule_runner");
    let persona = root.join("weekly").join("software_engineer");
    fs::create_dir_all(persona.join("conversations")).unwrap();
    fs::write(
        persona.join("conversations/session_0001.json"),
        r#"{
            "session_id": 1,
            "date": "2025-06-01",
            "persona": "software_engineer",
            "conversation": [
                {"turn":1,"speaker":"user","message":"If the source project owner changes, the mirror project reviewer must be reconfirmed.","share_memory":false},
                {"turn":2,"speaker":"user","message":"The source project owner is Ana.","share_memory":false},
                {"turn":3,"speaker":"user","message":"The mirror project reviewer is Morgan.","share_memory":false}
            ]
        }"#,
    )
    .unwrap();
    fs::write(
        persona.join("conversations/session_0002.json"),
        r#"{
            "session_id": 2,
            "date": "2025-06-02",
            "persona": "software_engineer",
            "conversation": [
                {"turn":1,"speaker":"user","message":"The source project owner changed to Dana.","share_memory":false}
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
                    "question":"Who is the mirror project reviewer?",
                    "question_date":"2025-06-07",
                    "memory_evidence":{"fact":"reviewer must be reconfirmed"},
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
            budgets: vec![512],
            k: 5,
            scan_limit: 32,
            embedding_dim: 32,
            embedding_cache_path: None,
            write_policy: "raw-only".to_string(),
            rerank_command: None,
            rerank_cache_dir: None,
            state_selector_command: None,
            extractor_command: Some(r#"cat >/dev/null; printf '{"claims":[{"id":"claim_source_owner_prior","text":"The source project owner is Ana.","subject":"source_project","predicate":"owner","object_value":"Ana","claim_kind":"fact","polarity":"affirmative","derived":false,"source_event_ids":["1:1"],"valid_from_ms":10,"confidence":1.0},{"id":"claim_source_owner","text":"The source project owner changed to Dana.","subject":"source_project","predicate":"owner","object_value":"Dana","claim_kind":"fact","polarity":"affirmative","derived":false,"source_event_ids":["2:0"],"valid_from_ms":20,"confidence":1.0},{"id":"claim_reviewed_mirror","text":"The mirror project reviewer is Morgan.","subject":"mirror_project","predicate":"reviewer","object_value":"Morgan","claim_kind":"fact","polarity":"affirmative","derived":false,"source_event_ids":["1:2"],"valid_from_ms":10,"confidence":1.0}],"rules":[{"id":"rule_reviewer_unsupported","trigger_claim_id":"claim_source_owner","trigger_subject":"source_project","trigger_predicate":"owner","target_subject":"mirror_project","target_predicate":"reviewer","target_claim_id":"claim_reviewed_mirror","activation":"on_change","action":"mark_unsupported","value_template":null,"value":null,"source_event_ids":["1:0"],"valid_from_ms":0,"confidence":1.0}],"corrections":[]}'"#.to_string()),
            extractor_cache_dir: None,
            lifecycle_repair: false,
            lifecycle_repair_command: None,
            limit: None,
        },
        &run_dir,
    )
    .unwrap();

    let extractions = fs::read_to_string(run_dir.join("ingest/extractions.jsonl")).unwrap();
    assert!(extractions.contains(r#""generated_record_type":"derived_claim""#));
    assert!(extractions.contains(r#""generated_record_type":"rule""#));
    assert!(extractions.contains(r#""rule_id":"rule_"#));
    let contexts = fs::read_to_string(run_dir.join("packing/packed_contexts.jsonl")).unwrap();
    let context_row: Value = serde_json::from_str(contexts.lines().next().unwrap()).unwrap();
    let body = context_row["context"]["body"].as_str().unwrap();
    assert!(body.contains("### ResolvedAnswerState"));
    assert!(body.contains("state_kind: unsupported"));
    assert!(body.contains("slot: mirror_project / reviewer"));
    assert!(body.contains("support_state: unsupported"));
    let _ = fs::remove_dir_all(root);
}

#[test]
fn extractor_rule_resolver_does_not_loop_on_cycles() {
    let _guard = BENCH_TEST_MUTEX.lock().unwrap();
    let root = temp_dir("extractor_rule_cycle_runner");
    let persona = root.join("weekly").join("software_engineer");
    fs::create_dir_all(persona.join("conversations")).unwrap();
    fs::write(
        persona.join("conversations/session_0001.json"),
        r#"{
            "session_id": 1,
            "date": "2025-06-01",
            "persona": "software_engineer",
            "conversation": [
                {"turn":1,"speaker":"user","message":"Mirror status follows source status, and source status follows mirror status only when explicitly restated.","share_memory":false},
                {"turn":2,"speaker":"user","message":"The source status is green.","share_memory":false}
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
                    "question":"What is the mirror status?",
                    "question_date":"2025-06-07",
                    "memory_evidence":{"fact":"mirror status follows source status"},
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
            budgets: vec![512],
            k: 5,
            scan_limit: 32,
            embedding_dim: 32,
            embedding_cache_path: None,
            write_policy: "raw-only".to_string(),
            rerank_command: None,
            rerank_cache_dir: None,
            state_selector_command: None,
            extractor_command: Some(r#"cat >/dev/null; printf '{"claims":[{"id":"claim_source_status","text":"The source status is green.","subject":"source","predicate":"status","object_value":"green","claim_kind":"fact","polarity":"affirmative","derived":false,"source_event_ids":["1:1"],"valid_from_ms":10,"confidence":1.0},{"id":"claim_mirror_slot","text":"The mirror status is rule-defined.","activation":"conditional","subject":"mirror","predicate":"status","object_value":null,"claim_kind":"constraint","polarity":"uncertain","derived":false,"source_event_ids":["1:0"],"valid_from_ms":0,"confidence":1.0}],"rules":[{"id":"rule_source_to_mirror","trigger_claim_id":"claim_source_status","trigger_subject":"source","trigger_predicate":"status","target_subject":"mirror","target_predicate":"status","target_claim_id":"claim_mirror_slot","action":"derive_value","value_template":"{value}","source_event_ids":["1:0"],"valid_from_ms":0,"confidence":1.0},{"id":"rule_mirror_to_source","trigger_claim_id":"claim_mirror_slot","trigger_subject":"mirror","trigger_predicate":"status","target_subject":"source","target_predicate":"status","target_claim_id":"claim_source_status","action":"derive_value","value_template":"{value}","source_event_ids":["1:0"],"valid_from_ms":0,"confidence":1.0}],"corrections":[]}'"#.to_string()),
            extractor_cache_dir: None,
            lifecycle_repair: false,
            lifecycle_repair_command: None,
            limit: None,
        },
        &run_dir,
    )
    .unwrap();

    let extractions = fs::read_to_string(run_dir.join("ingest/extractions.jsonl")).unwrap();
    assert_eq!(
        extractions
            .matches(r#""generated_record_type":"derived_claim""#)
            .count(),
        1
    );
    let contexts = fs::read_to_string(run_dir.join("packing/packed_contexts.jsonl")).unwrap();
    let context_row: Value = serde_json::from_str(contexts.lines().next().unwrap()).unwrap();
    let body = context_row["context"]["body"].as_str().unwrap();
    assert!(body.contains("### ResolvedAnswerState"));
    assert!(body.contains("state_kind: derived"));
    assert!(body.contains("slot: mirror / status"));
    assert!(body.contains("value: green"));
    let _ = fs::remove_dir_all(root);
}

#[test]
fn valued_conditional_claim_named_as_a_dependency_target_stays_a_current_assertion() {
    let _guard = BENCH_TEST_MUTEX.lock().unwrap();
    let root = temp_dir("extractor_valued_conditional_dependency_target_runner");
    let persona = root.join("weekly").join("software_engineer");
    fs::create_dir_all(persona.join("conversations")).unwrap();
    fs::write(
        persona.join("conversations/session_0001.json"),
        r#"{
            "session_id": 1,
            "date": "2025-06-01",
            "persona": "software_engineer",
            "conversation": [
                {"turn":1,"speaker":"user","message":"Vivo en un piso; eso depende de mi estado civil. Si cambia, mi tipo de vivienda pasará a casa.","share_memory":false},
                {"turn":2,"speaker":"user","message":"Mi estado civil es soltero.","share_memory":false}
            ]
        }"#,
    )
    .unwrap();
    fs::write(
        persona.join("evaluation_questions_software_engineer.json"),
        r#"{
            "persona":"software_engineer",
            "questions":{
                "remembering":[
                    {"question_id":"q1","question":"¿Dónde vivo?","question_date":"2025-06-07","memory_evidence":{"fact":"piso"},"forgetting_evidence":{}}
                ]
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
            budgets: vec![512],
            k: 5,
            scan_limit: 32,
            embedding_dim: 32,
            embedding_cache_path: None,
            write_policy: "raw-only".to_string(),
            rerank_command: None,
            rerank_cache_dir: None,
            state_selector_command: None,
            extractor_command: Some(r#"cat >/dev/null; printf '{"claims":[{"id":"claim_estado","text":"Mi estado civil es soltero.","subject":"usuario","predicate":"estado civil","object_value":"soltero","claim_kind":"fact","polarity":"affirmative","derived":false,"source_event_ids":["1:1"],"confidence":1.0},{"id":"claim_vivienda","text":"Vivo en un piso.","activation":"conditional","subject":"usuario","predicate":"tipo de vivienda","object_value":"piso","claim_kind":"fact","polarity":"affirmative","derived":false,"source_event_ids":["1:0"],"confidence":1.0},{"id":"claim_vivienda_futura","text":"Mi tipo de vivienda pasará a casa.","activation":"conditional","subject":"usuario","predicate":"tipo de vivienda","object_value":"casa","claim_kind":"fact","polarity":"affirmative","derived":false,"source_event_ids":["1:0"],"confidence":1.0}],"rules":[{"id":"rule_dependencia","trigger_claim_id":"claim_estado","trigger_subject":"usuario","trigger_predicate":"estado civil","target_subject":"usuario","target_predicate":"tipo de vivienda","target_claim_id":"claim_vivienda","action":"mark_unsupported","activation":"on_change","value_template":null,"value":null,"source_event_ids":["1:0"],"valid_from_ms":0,"confidence":1.0},{"id":"rule_resultado","trigger_claim_id":"claim_estado","trigger_subject":"usuario","trigger_predicate":"estado civil","target_subject":"usuario","target_predicate":"tipo de vivienda","target_claim_id":"claim_vivienda_futura","action":"derive_value","activation":"on_change","value_template":null,"value":"casa","source_event_ids":["1:0"],"valid_from_ms":0,"confidence":1.0}],"corrections":[]}'"#.to_string()),
            extractor_cache_dir: None,
            lifecycle_repair: false,
            lifecycle_repair_command: None,
            limit: None,
        },
        &run_dir,
    )
    .unwrap();

    let extractions = fs::read_to_string(run_dir.join("ingest/extractions.jsonl")).unwrap();
    let rows = extractions
        .lines()
        .map(|line| serde_json::from_str::<serde_json::Value>(line).unwrap())
        .collect::<Vec<_>>();
    let row_for = |external_id: &str| {
        rows.iter()
            .find(|row| row["external_record_id"] == external_id)
            .unwrap_or_else(|| panic!("row for {external_id}"))
    };
    assert_eq!(row_for("claim_vivienda")["generated_record_type"], "claim");
    assert_eq!(
        row_for("claim_vivienda_futura")["generated_record_type"],
        "dropped_claim"
    );
    assert_eq!(
        row_for("claim_vivienda_futura")["drop_reason"],
        "conditional_not_current"
    );
    let _ = fs::remove_dir_all(root);
}
