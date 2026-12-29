use super::*;

#[test]
fn enterpriserag_loader_keeps_gold_out_of_behavior_inputs() {
    let root = temp_dir("enterpriserag_loader");
    let sources = root.join("generated_data").join("sources").join("slack");
    fs::create_dir_all(&sources).unwrap();
    fs::write(
        root.join("questions.jsonl"),
        serde_json::to_vec(&json!({
            "question_id": "qst_0001",
            "question": "When does Project Finch launch?",
            "question_type": "basic",
            "gold_answer": "secret Friday answer",
            "expected_doc_ids": ["dsid_abc123"]
        }))
        .unwrap(),
    )
    .unwrap();
    fs::write(
        sources.join("launch-plan.json"),
        serde_json::to_vec(&json!({
            "dataset_doc_uuid": "dsid_abc123",
            "title_field_name": "subject",
            "content_field_names": ["body"],
            "subject": "Launch plan",
            "body": "Project Finch launches Friday."
        }))
        .unwrap(),
    )
    .unwrap();

    let cases = load_enterpriserag_cases_limited(&root, None).unwrap();
    assert_eq!(cases.len(), 1);
    assert_eq!(cases[0].benchmark, "enterpriserag");
    assert_eq!(cases[0].case_id, "qst_0001");
    assert_eq!(cases[0].question, "When does Project Finch launch?");
    assert_eq!(cases[0].gold_event_ids, vec!["dsid_abc123"]);
    assert!(cases[0].answer.is_none());
    assert!(cases[0].events.is_empty());
    assert!(!serde_json::to_string(&cases[0].metadata)
        .unwrap()
        .contains("secret Friday answer"));

    let source_root = enterpriserag_sources_dir(&root).unwrap();
    let paths = collect_enterpriserag_document_paths(&root).unwrap();
    assert_eq!(paths.len(), 1);
    let document = load_enterpriserag_document(&source_root, &paths[0])
        .unwrap()
        .unwrap();
    assert_eq!(document.document_id, "dsid_abc123");
    assert_eq!(document.source_type, "slack");
    assert_eq!(
        document.text,
        "Launch plan\n\nProject Finch launches Friday."
    );
    let _ = fs::remove_dir_all(root);
}

#[test]
fn failed_command_cache_is_retried() {
    let dir = temp_dir("failed_command_cache");
    let cache_dir = dir.join("cache");
    fs::create_dir_all(&cache_dir).unwrap();
    fs::write(
        cache_dir.join("retry.json"),
        serde_json::to_string(&json!({
            "response": null,
            "error": "transient server error"
        }))
        .unwrap(),
    )
    .unwrap();

    let (response, cache_hit, _) = read_or_run_cached_command(
        &cache_dir,
        "retry",
        "judge",
        "judge-v1",
        &json!({"question": "ok?"}),
        Some(r#"cat >/dev/null; printf '{"answer":"yes"}'"#),
        "missing command",
    )
    .unwrap();

    assert!(!cache_hit);
    assert_eq!(response["answer"], "yes");
    let cached = fs::read_to_string(cache_dir.join("retry.json")).unwrap();
    assert!(cached.contains(r#""error": null"#) || cached.contains(r#""error":null"#));
    let _ = fs::remove_dir_all(dir);
}

#[test]
fn command_gets_case_phase_and_ordinal_without_request_change() {
    let dir = temp_dir("command_case_env");
    let cache_dir = dir.join("cache");
    fs::create_dir_all(&cache_dir).unwrap();
    let command = r#"cat >/dev/null; printf '{"case":"%s","stream":"%s","phase":"%s","ordinal":"%s"}' "$FINCH_BENCH_CASE_ID" "$FINCH_BENCH_STREAM_ID" "$FINCH_BENCH_PHASE" "$FINCH_BENCH_CALL_ORDINAL""#;
    let call = |key: &str, request: &Value| {
        read_or_run_cached_command(
            &cache_dir,
            key,
            "extractor",
            "v1",
            request,
            Some(command),
            "",
        )
        .unwrap()
    };
    let first_request = json!({"events": ["a"]});
    let (first, ..) = {
        let _case = enter_command_case("env-case", Some("env-stream"), None);
        call("first", &first_request)
    };
    let (_, hit, _) = {
        let _case = enter_command_case("env-case", Some("env-stream"), None);
        call("first", &first_request)
    };
    let (third, ..) = {
        let _case = enter_command_case("env-case", Some("env-stream"), None);
        call("third", &json!({"events": ["b"]}))
    };
    let (outside, ..) = call("outside", &json!({"events": ["c"]}));

    assert_eq!(
        first,
        json!({"case": "env-case", "stream": "env-stream", "phase": "extractor", "ordinal": "0"})
    );

    assert!(hit);
    assert_eq!(third["ordinal"], "2");
    assert_eq!(outside["case"], "");
    let cached = read_json(&cache_dir.join("first.json")).unwrap();
    assert_eq!(cached["request"], first_request);
    assert_eq!(cached["cache_key"], "first");
    let _ = fs::remove_dir_all(dir);
}

#[test]
fn meme_local_rows_do_not_carry_task_labels() {
    let mut case = BenchCase {
        benchmark: "meme".to_string(),
        case_id: "case".to_string(),
        memory_stream_id: "stream".to_string(),
        checkpoint_sequence: 0,
        task_type: "Cas".to_string(),
        question: "q".to_string(),
        answer: None,
        question_time_ms: None,
        events: Vec::new(),
        gold_event_ids: Vec::new(),
        required_exact_tokens: Vec::new(),
        positive_evidence_terms: Vec::new(),
        negative_evidence_terms: Vec::new(),
        eval_questions: Vec::new(),
        metadata: Value::Null,
    };
    assert_eq!(local_task_type(&case), "");

    case.benchmark = "memora".to_string();
    assert_eq!(local_task_type(&case), "Cas");

    case.benchmark = "memorystress".to_string();
    assert_eq!(local_task_type(&case), "");
}

#[test]
fn longmemeval_loader_maps_turn_gold() {
    let dir = temp_dir("lme");
    let path = dir.join("lme.json");
    fs::write(
        &path,
        r#"[{
                "question_id":"q1",
                "question_type":"single-session-user",
                "question":"What is ticket ABC-123?",
                "answer":"done",
                "question_date":"2025-01-02",
                "haystack_session_ids":["s1"],
                "haystack_dates":["2025-01-01"],
                "haystack_sessions":[[
                    {"role":"user","content":"Ticket ABC-123 is done.","has_answer":true}
                ]],
                "answer_session_ids":["s1"]
            }]"#,
    )
    .unwrap();

    let cases = load_longmemeval_cases_limited(&path, None).unwrap();

    assert_eq!(cases.len(), 1);
    assert_eq!(cases[0].events.len(), 1);
    assert_eq!(cases[0].gold_event_ids, vec!["s1:0:0"]);
    assert!(cases[0].events[0].metadata.get("has_answer").is_none());
    assert!(cases[0]
        .required_exact_tokens
        .contains(&"ABC-123".to_string()));
    let _ = fs::remove_dir_all(dir);
}

#[test]
fn longmemeval_loader_uses_turn_gold_not_whole_session() {
    let dir = temp_dir("lme_turn_gold");
    let path = dir.join("lme.json");
    fs::write(
        &path,
        r#"[{
                "question_id":"q1",
                "question_type":"single-session-user",
                "question":"What is ticket ABC-123?",
                "answer":"done",
                "haystack_session_ids":["s1"],
                "haystack_dates":["2025-01-01"],
                "haystack_sessions":[[
                    {"role":"user","content":"Chatter before the answer.","has_answer":false},
                    {"role":"user","content":"Ticket ABC-123 is done.","has_answer":true},
                    {"role":"assistant","content":"Chatter after the answer.","has_answer":false}
                ]],
                "answer_session_ids":["s1"]
            }]"#,
    )
    .unwrap();

    let cases = load_longmemeval_cases_limited(&path, None).unwrap();

    assert_eq!(cases[0].events.len(), 3);
    assert_eq!(cases[0].gold_event_ids, vec!["s1:0:1"]);
    let _ = fs::remove_dir_all(dir);
}

#[test]
fn longmemeval_loader_honors_limit() {
    let dir = temp_dir("lme_limit");
    let path = dir.join("lme.json");
    fs::write(
        &path,
        r#"[{
                "question_id":"q1",
                "question_type":"single-session-user",
                "question":"What is ticket ABC-123?",
                "answer":"done",
                "haystack_session_ids":["s1"],
                "haystack_dates":["2025-01-01"],
                "haystack_sessions":[[
                    {"role":"user","content":"Ticket ABC-123 is done.","has_answer":true}
                ]],
                "answer_session_ids":["s1"]
            },{
                "question_id":"q2",
                "question_type":"single-session-user",
                "question":"What is ticket XYZ-999?",
                "answer":"done",
                "haystack_session_ids":["s2"],
                "haystack_dates":["2025-01-01"],
                "haystack_sessions":[[
                    {"role":"user","content":"Ticket XYZ-999 is done.","has_answer":true}
                ]],
                "answer_session_ids":["s2"]
            }]"#,
    )
    .unwrap();

    let cases = load_longmemeval_cases_limited(&path, Some(1)).unwrap();

    assert_eq!(cases.len(), 1);
    assert_eq!(cases[0].case_id, "q1");
    let _ = fs::remove_dir_all(dir);
}

#[test]
fn meme_loader_keeps_scoring_fields_separate_from_opaque_memory_ids() {
    let dir = temp_dir("meme");
    fs::write(
        dir.join("episode_001.json"),
        r#"{
            "episode_id": 7,
            "domain": "software",
            "root": "project",
            "root_change": {"before":"alpha","after":"beta"},
            "has_2hop": true,
            "chain_entities": ["project", "repo"],
            "dependency_edges_used": [{"source":"project","target":"repo","hop":1}],
            "evidence_session_indices": [1],
            "sessions": [
                {
                    "session_id": "s0",
                    "timestamp": "2025/01/01 (Wed) 09:00",
                    "type": "filler",
                    "conversation": [
                        {"role":"user","content":"Noise before the useful session."}
                    ]
                },
                {
                    "session_id": "s1",
                    "timestamp": "2025/01/02 (Thu) 09:00",
                    "type": "evidence",
                    "conversation": [
                        {"role":"user","content":"Project beta uses repo comet-42."}
                    ]
                }
            ],
            "before_questions": {
                "timestamp": "2025/01/01 (Wed) 10:00",
                "position_after_session": 0,
                "questions": [
                    {
                        "task_type": "Ex",
                        "entity": ["project"],
                        "entity_values": {"project": "alpha"},
                        "question": "What project is active?",
                        "expected_answer": "alpha"
                    }
                ]
            },
            "after_questions": {
                "timestamp": "2025/01/02 (Thu) 10:00",
                "position_after_session": 1,
                "questions": [
                    {
                        "task_type": "Cas",
                        "entity": ["repo"],
                        "entity_values": {"repo": "comet-42"},
                        "question": "Which repo is attached?",
                        "gold_answer": "comet-42",
                        "hop": 1
                    }
                ]
            }
        }"#,
    )
    .unwrap();

    let cases = load_meme_cases_limited(&dir, None).unwrap();

    assert_eq!(cases.len(), 2);
    assert_eq!(cases[0].benchmark, "meme");
    assert_eq!(scope_for_case(&cases[0]).space_id, "memory");
    assert_eq!(cases[0].task_type, "Ex");
    assert_eq!(cases[0].answer.as_deref(), Some("alpha"));
    assert_eq!(cases[0].events.len(), 1);
    assert_eq!(cases[0].memory_stream_id, "stream_0000");
    assert_eq!(cases[0].events[0].event_id, "event_0000_0000");
    assert_eq!(cases[0].events[0].session_id, "session_0000");
    assert!(cases[0].events[0].metadata.is_null());
    assert!(cases[0].gold_event_ids.is_empty());
    assert_eq!(cases[1].task_type, "Cas");
    assert_eq!(cases[1].answer.as_deref(), Some("comet-42"));
    assert_eq!(cases[1].events.len(), 2);
    assert_eq!(cases[1].memory_stream_id, "stream_0000");
    assert_eq!(cases[1].events[1].event_id, "event_0001_0000");
    assert_eq!(cases[1].events[1].session_id, "session_0001");
    assert!(cases[1].events[1].metadata.is_null());
    assert_eq!(cases[1].gold_event_ids, vec!["event_0001_0000".to_string()]);
    assert!(cases[1].required_exact_tokens.is_empty());
    assert!(cases[1].positive_evidence_terms.is_empty());
    assert!(cases[1].metadata.is_null());
    let extraction_request = extractor_request(&cases[1]);
    let request_events = extraction_request["events"].as_array().unwrap();
    assert!(request_events.iter().all(|event| {
        event["event_id"]
            .as_str()
            .is_some_and(|id| !id.contains("episode_7"))
            && event["session_id"].as_str() != Some("s1")
    }));
    assert!(request_events
        .iter()
        .any(|event| event["event_id"] == "event_0001_0000"));

    let limited = load_meme_cases_limited(&dir, Some(1)).unwrap();
    assert_eq!(limited.len(), 1);
    let _ = fs::remove_dir_all(dir);
}

#[test]
fn meme_loader_accepts_public_array_file() {
    let dir = temp_dir("meme_array");
    let path = dir.join("meme_nofiller.json");
    fs::write(
        &path,
        r#"[
        {
            "episode_id": 7,
            "sessions": [
                {
                    "session_id": "s1",
                    "timestamp": "2025/01/02 (Thu) 09:00",
                    "conversation": [
                        {"role":"user","content":"Project beta uses repo comet-42."}
                    ]
                }
            ],
            "before_questions": {
                "timestamp": "2025/01/02 (Thu) 10:00",
                "position_after_session": 0,
                "questions": [
                    {
                        "task_type": "Cas",
                        "entity_values": {"repo": "comet-42"},
                        "question": "Which repo is attached?",
                        "gold_answer": "comet-42"
                    }
                ]
            }
        }
    ]"#,
    )
    .unwrap();

    let cases = load_meme_cases_limited(&path, None).unwrap();

    assert_eq!(cases.len(), 1);
    assert_eq!(
        cases[0].case_id,
        "meme_nofiller.json:episode_7:before_questions:0"
    );
    assert_eq!(cases[0].answer.as_deref(), Some("comet-42"));
    assert_eq!(cases[0].events.len(), 1);
    let _ = fs::remove_dir_all(dir);
}

#[test]
fn summarize_judgment_rows_omits_meme_local_metrics() {
    let rows = vec![BenchJudgeOutputRow {
        benchmark: BenchmarkKind::Meme.as_str().to_string(),
        case_id: "case_tr".to_string(),
        task_type: "Tr".to_string(),
        mode: "hybrid".to_string(),
        budget_tokens: 4096,
        eval_question_id: Some("answer_correctness".to_string()),
        evaluation_type: Some("Tr".to_string()),
        expected_answer: Some("a, b".to_string()),
        judge_profile: "external-command-v1".to_string(),
        prompt_version: "judge-v1".to_string(),
        cache_key: "a".to_string(),
        cache_hit: false,
        latency_ms: 4,
        judge_answer: Some("yes".to_string()),
        correct: true,
        raw_response: json!({"answer":"yes"}),
    }];

    let metrics = summarize_judgment_rows(&rows);
    assert!(metrics.get("meme").is_none());
}

#[test]
fn summarize_judgment_rows_reports_longmemeval_by_mode() {
    let row = |mode: &str, correct: bool| BenchJudgeOutputRow {
        benchmark: BenchmarkKind::LongMemEval.as_str().to_string(),
        case_id: format!("{mode}_case"),
        task_type: "single-session-user".to_string(),
        mode: mode.to_string(),
        budget_tokens: 4096,
        eval_question_id: Some("answer_correctness".to_string()),
        evaluation_type: Some("answer_correctness".to_string()),
        expected_answer: Some("yes".to_string()),
        judge_profile: "external-command-v1".to_string(),
        prompt_version: "judge-v1".to_string(),
        cache_key: mode.to_string(),
        cache_hit: false,
        latency_ms: 1,
        judge_answer: Some(if correct { "yes" } else { "no" }.to_string()),
        correct,
        raw_response: json!({"answer": if correct { "yes" } else { "no" }}),
    };
    let rows = vec![
        row("hybrid", true),
        row("hybrid", false),
        row("vector", true),
    ];

    let metrics = summarize_judgment_rows(&rows);

    assert_eq!(metrics["longmemeval"]["rows"], 3);
    assert!((metrics["longmemeval"]["accuracy"].as_f64().unwrap() - 2.0 / 3.0).abs() < 1e-6);
    assert_eq!(
        metrics["longmemeval"]["by_mode"]["hybrid"]["accuracy"].as_f64(),
        Some(0.5)
    );
    assert_eq!(
        metrics["longmemeval"]["by_mode"]["vector"]["accuracy"].as_f64(),
        Some(1.0)
    );
}

#[test]
fn report_renders_longmemeval_judgment_by_mode() {
    let dir = temp_dir("lme_report_by_mode");
    let config = BenchmarkRunConfig {
        benchmark: BenchmarkKind::LongMemEval,
        input_path: dir.join("input.json"),
        work_dir: dir.join("work"),
        output_path: dir.join("retrieval.jsonl"),
        budgets: vec![4096],
        k: 20,
        scan_limit: 1000,
        embedding_dim: 256,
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
    let metrics = json!({
        "row_count": 2,
        "case_count": 1,
        "retrieval": {"by_mode_at_reference_budget": {}},
        "judgments": {
            "longmemeval": {
                "by_mode": {
                    "hybrid": {"rows": 1, "accuracy": 1.0},
                    "vector": {"rows": 1, "accuracy": 0.0}
                }
            }
        }
    });
    let path = dir.join("report.md");

    write_report(&path, &config, &metrics).unwrap();
    let report = fs::read_to_string(&path).unwrap();

    assert!(report.contains("## LongMemEval Judgment By Mode"));
    assert!(report.contains("| hybrid | 1 | 1.0000 |"));
    assert!(report.contains("| vector | 1 | 0.0000 |"));
    let _ = fs::remove_dir_all(dir);
}

#[test]
fn report_renders_memora_judgment_by_mode() {
    let dir = temp_dir("memora_report_by_mode");
    let config = BenchmarkRunConfig {
        benchmark: BenchmarkKind::Memora,
        input_path: dir.join("input"),
        work_dir: dir.join("work"),
        output_path: dir.join("retrieval.jsonl"),
        budgets: vec![4096],
        k: 20,
        scan_limit: 1000,
        embedding_dim: 256,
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
    let metrics = json!({
        "row_count": 2,
        "case_count": 1,
        "retrieval": {"by_mode_at_reference_budget": {}},
        "judgments": {
            "memora": {
                "by_mode": {
                    "vector": {
                        "rows": 1,
                        "fama": 0.4,
                        "mpa": 0.5,
                        "faa": 0.9,
                        "subquestion_accuracy": 0.6
                    }
                }
            }
        }
    });
    let path = dir.join("report.md");

    write_report(&path, &config, &metrics).unwrap();
    let report = fs::read_to_string(&path).unwrap();

    assert!(report.contains("## Memora Judgment By Mode"));
    assert!(report.contains("| vector | 1 | 0.4000 | 0.5000 | 0.9000 | 0.6000 |"));
    let _ = fs::remove_dir_all(dir);
}

#[test]
fn summarize_judgment_rows_reports_memora_by_mode() {
    let row = |mode: &str, eval_type: &str, correct: bool| BenchJudgeOutputRow {
        benchmark: BenchmarkKind::Memora.as_str().to_string(),
        case_id: "case".to_string(),
        task_type: "remembering".to_string(),
        mode: mode.to_string(),
        budget_tokens: 4096,
        eval_question_id: Some(eval_type.to_string()),
        evaluation_type: Some(eval_type.to_string()),
        expected_answer: Some("yes".to_string()),
        judge_profile: "external-command-v1".to_string(),
        prompt_version: "judge-v1".to_string(),
        cache_key: format!("{mode}-{eval_type}"),
        cache_hit: false,
        latency_ms: 1,
        judge_answer: Some(if correct { "yes" } else { "no" }.to_string()),
        correct,
        raw_response: json!({"answer": if correct { "yes" } else { "no" }}),
    };
    let rows = vec![
        row("hybrid", "memory_presence", true),
        row("hybrid", "forgetting_absence", false),
        row("vector", "memory_presence", false),
        row("vector", "forgetting_absence", true),
    ];

    let metrics = summarize_judgment_rows(&rows);

    assert_eq!(
        metrics["memora"]["by_mode"]["hybrid"]["mpa"].as_f64(),
        Some(1.0)
    );
    assert_eq!(
        metrics["memora"]["by_mode"]["hybrid"]["faa"].as_f64(),
        Some(0.0)
    );
    assert_eq!(
        metrics["memora"]["by_mode"]["vector"]["fama"].as_f64(),
        Some(0.0)
    );
}

#[test]
fn memora_loader_maps_memory_and_forgetting_terms() {
    let root = temp_dir("memora");
    let persona = root.join("weekly").join("software_engineer");
    fs::create_dir_all(persona.join("conversations")).unwrap();
    fs::write(
            persona.join("conversations/session_0001.json"),
            r#"{
                "session_id": 1,
                "session_type": "memory_update",
                "operation": "set preference",
                "date": "2025-06-01",
                "persona": "software_engineer",
                "conversation": [
                    {"turn":1,"speaker":"user","message":"Remember project Codex alpha.","share_memory":true}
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
                        "question":"What project?",
                        "question_date":"2025-06-07",
                        "memory_evidence":{"fact":"project Codex alpha"},
                        "forgetting_evidence":{"old":"project Beta"},
                        "evaluation":{"evaluation_questions":[
                            {
                                "evaluation_question_id":"q1_memory",
                                "evaluation_question":"Does the response mention project Codex alpha?",
                                "expected_answer":"yes",
                                "evaluation_type":"memory_presence"
                            }
                        ]}
                    }]
                }
            }"#,
        )
        .unwrap();

    let cases = load_memora_cases(&root.join("weekly")).unwrap();

    assert_eq!(cases.len(), 1);
    assert_eq!(cases[0].events.len(), 1);
    assert_eq!(cases[0].gold_event_ids, vec!["1:0"]);
    assert!(cases[0].events[0].metadata.get("share_memory").is_none());
    assert_eq!(
        cases[0].positive_evidence_terms,
        vec!["project Codex alpha"]
    );
    assert_eq!(cases[0].negative_evidence_terms, vec!["project Beta"]);
    assert_eq!(cases[0].eval_questions.len(), 1);
    assert_eq!(
        cases[0].eval_questions[0].evaluation_type,
        "memory_presence"
    );
    let _ = fs::remove_dir_all(root);
}

fn memorystress_fixture() -> &'static str {
    r#"{
        "version": "1.0",
        "facts": [{
            "fact_id": "F001",
            "content": "SECRET_FACT_CATALOG rust is favorite",
            "category": "preference"
        }],
        "contradiction_chains": [{
            "chain_id": "C001",
            "original_fact_id": "F001",
            "final_ground_truth": "SECRET_CHAIN_TRUTH"
        }],
        "sessions": [
            {
                "session_id": "S0001",
                "phase": 1,
                "simulated_date": "2024-01-01T00:00:00",
                "agent_id": "agent_a",
                "planted_fact_ids": ["F001"],
                "turns": [
                    {"role": "user", "content": "I switched the editor to Helix."},
                    {"role": "assistant", "content": "Noted."}
                ]
            },
            {
                "session_id": "S0002",
                "phase": 2,
                "simulated_date": "2024-02-01T00:00:00",
                "agent_id": "agent_b",
                "planted_fact_ids": ["F002"],
                "turns": [
                    {"role": "user", "content": "The deploy window moved to Friday."}
                ]
            },
            {
                "session_id": "S0003",
                "phase": 3,
                "simulated_date": "2024-03-01T00:00:00",
                "agent_id": "agent_a",
                "planted_fact_ids": ["F003"],
                "turns": [
                    {"role": "user", "content": "We added a second cluster in eu-west."}
                ]
            }
        ],
        "questions": [
            {
                "question_id": "Q001",
                "question": "Which editor is in use?",
                "answer": "Helix",
                "answer_detail": "SECRET_GRADER_DETAIL",
                "phase_asked": 1,
                "question_type": "preference_recall",
                "target_fact_ids": ["F001"],
                "agent_scope": "agent_a",
                "cold_start": false
            },
            {
                "question_id": "Q002",
                "question": "When is deploy?",
                "answer": "Friday",
                "phase_asked": 2,
                "question_type": "fact_recall",
                "target_fact_ids": ["F002"]
            },
            {
                "question_id": "Q003",
                "question": "Which editor is still in use after the year?",
                "answer": "Helix",
                "phase_asked": 4,
                "question_type": "cold_start_recall",
                "target_fact_ids": ["F001"],
                "cold_start": true
            }
        ]
    }"#
}

#[test]
fn memorystress_loader_uses_one_stream_and_phase_checkpoints() {
    let dir = temp_dir("memorystress_loader");
    let path = dir.join("memorystress_v1.json");
    fs::write(&path, memorystress_fixture()).unwrap();

    let cases = load_memorystress_cases_limited(&path, None).unwrap();

    assert_eq!(cases.len(), 3);
    assert!(cases
        .iter()
        .all(|case| case.benchmark == "memorystress" && case.memory_stream_id == "stream_0000"));
    assert_eq!(cases[0].case_id, "Q001");
    assert_eq!(cases[0].checkpoint_sequence, 0);
    assert_eq!(cases[0].task_type, "preference_recall");
    assert_eq!(cases[0].events.len(), 2);
    assert_eq!(
        cases[0].gold_event_ids,
        vec!["event_0000_0000", "event_0000_0001"]
    );
    assert_eq!(cases[1].checkpoint_sequence, 1);
    assert_eq!(cases[1].events.len(), 3);
    assert_eq!(cases[1].gold_event_ids, vec!["event_0001_0000"]);
    assert_eq!(cases[2].checkpoint_sequence, 3);
    assert_eq!(cases[2].events.len(), 4);
    assert_eq!(
        cases[2].gold_event_ids,
        vec!["event_0000_0000", "event_0000_0001"]
    );
    assert!(cases.iter().all(|case| case.metadata.is_null()));
    assert!(cases
        .iter()
        .all(|case| case.required_exact_tokens.is_empty()));
    assert!(cases
        .iter()
        .all(|case| case.events.iter().all(|event| event.metadata.is_null())));
    assert!(cases.iter().all(|case| {
        let blob = format!("{:?}{:?}", case.events, case.question);
        !blob.contains("SECRET_FACT_CATALOG")
            && !blob.contains("SECRET_CHAIN_TRUTH")
            && !blob.contains("SECRET_GRADER_DETAIL")
            && !blob.contains("S0001")
            && !blob.contains("agent_a")
            && !blob.contains("F001")
    }));
    let extraction = extractor_request(&cases[2]).to_string();
    assert!(extraction.contains("event_0000_0000"));
    assert!(!extraction.contains("SECRET_FACT_CATALOG"));
    assert!(!extraction.contains("preference_recall"));
    assert!(!extraction.contains("cold_start"));
    assert!(!extraction.contains("Q003"));

    let limited = load_memorystress_cases_limited(&path, Some(1)).unwrap();
    assert_eq!(limited.len(), 1);
    assert_eq!(limited[0].case_id, "Q001");
    let _ = fs::remove_dir_all(dir);
}

#[test]
fn memorystress_judge_request_does_not_route_on_question_type() {
    let mut case = BenchCase {
        benchmark: BenchmarkKind::MemoryStress.as_str().to_string(),
        case_id: "Q001".to_string(),
        memory_stream_id: "stream_0000".to_string(),
        checkpoint_sequence: 0,
        task_type: "contradiction_resolution".to_string(),
        question: "What is current?".to_string(),
        answer: Some("B".to_string()),
        question_time_ms: None,
        events: Vec::new(),
        gold_event_ids: Vec::new(),
        required_exact_tokens: Vec::new(),
        positive_evidence_terms: Vec::new(),
        negative_evidence_terms: Vec::new(),
        eval_questions: Vec::new(),
        metadata: Value::Null,
    };
    let context = BenchPackedContextRow {
        benchmark: case.benchmark.clone(),
        case_id: case.case_id.clone(),
        mode: "vector".to_string(),
        budget_tokens: 4096,
        question: case.question.clone(),
        question_time_ms: None,
        context: CompiledMemoryContext {
            body: "### Memory span_1\nVisible.".to_string(),
            estimated_tokens: 4,
            budget: 4096,
            included: vec![finch_memory::ContextItem {
                id: "span_1".to_string(),
                kind: "span".to_string(),
                estimated_tokens: 4,
                slot_ids: Vec::new(),
                source_text: Some("Visible.".to_string()),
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
    let answer = BenchReaderOutputRow {
        benchmark: case.benchmark.clone(),
        case_id: case.case_id.clone(),
        mode: "vector".to_string(),
        budget_tokens: 4096,
        reader_profile: "external-command-v1".to_string(),
        prompt_version: "reader-v7-uniform-official-prompt".to_string(),
        cache_key: "k".to_string(),
        cache_hit: false,
        latency_ms: 1,
        answer: "B".to_string(),
        citations: Vec::new(),
        invalid_citations: Vec::new(),
        citation_id_valid_rate: 1.0,
        confidence: None,
        support: AnswerSupportContract::default(),
        raw_response: json!({}),
    };
    let eval = BenchEvalQuestion {
        id: "answer_correctness".to_string(),
        question: "Is the model answer correct for the reference answer?".to_string(),
        expected_answer: "yes".to_string(),
        evaluation_type: "phase_1".to_string(),
    };

    let request = judge_request(&context, &case, &answer, &eval);
    let encoded = request.to_string();
    assert_eq!(request["benchmark"], "memorystress");
    assert!(request.get("question_type").is_none());
    assert!(request.get("task_type").is_none());
    assert!(!encoded.contains("contradiction_resolution"));
    assert!(!encoded.contains("phase_1"));
    assert_eq!(request["reference_answer"], "B");

    case.benchmark = "meme".to_string();
    assert_eq!(local_task_type(&case), "");
}

#[test]
fn summarize_judgment_rows_reports_memorystress_by_type_and_phase() {
    let row = |task: &str, phase: &str, correct: bool| BenchJudgeOutputRow {
        benchmark: BenchmarkKind::MemoryStress.as_str().to_string(),
        case_id: format!("{task}_{phase}"),
        task_type: task.to_string(),
        mode: "vector".to_string(),
        budget_tokens: 4096,
        eval_question_id: Some("answer_correctness".to_string()),
        evaluation_type: Some(phase.to_string()),
        expected_answer: Some("yes".to_string()),
        judge_profile: "external-command-v1".to_string(),
        prompt_version: "judge-v1".to_string(),
        cache_key: format!("{task}_{phase}"),
        cache_hit: false,
        latency_ms: 1,
        judge_answer: Some(if correct { "yes" } else { "no" }.to_string()),
        correct,
        raw_response: json!({"correct": correct}),
    };
    let rows = vec![
        row("fact_recall", "phase_1", true),
        row("fact_recall", "phase_3", false),
        row("contradiction_resolution", "phase_3", true),
    ];

    let metrics = summarize_judgment_rows(&rows);

    assert_eq!(metrics["memorystress"]["rows"], 3);
    assert!((metrics["memorystress"]["accuracy"].as_f64().unwrap() - 2.0 / 3.0).abs() < 1e-6);
    assert_eq!(
        metrics["memorystress"]["by_task_type"]["fact_recall"]["accuracy"].as_f64(),
        Some(0.5)
    );
    assert_eq!(
        metrics["memorystress"]["by_phase"]["phase_3"]["accuracy"].as_f64(),
        Some(0.5)
    );
}

#[test]
fn report_renders_memorystress_judgment_tables() {
    let dir = temp_dir("memorystress_report");
    let config = BenchmarkRunConfig {
        benchmark: BenchmarkKind::MemoryStress,
        input_path: dir.join("input.json"),
        work_dir: dir.join("work"),
        output_path: dir.join("retrieval.jsonl"),
        budgets: vec![4096],
        k: 5,
        scan_limit: 1000,
        embedding_dim: 256,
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
    let metrics = json!({
        "row_count": 2,
        "case_count": 2,
        "retrieval": {"by_mode_at_reference_budget": {}},
        "judgments": {
            "memorystress": {
                "by_mode": {
                    "vector": {"rows": 2, "accuracy": 0.5}
                },
                "by_task_type": {
                    "fact_recall": {"rows": 1, "accuracy": 1.0}
                },
                "by_phase": {
                    "phase_1": {"rows": 1, "accuracy": 0.0}
                }
            }
        }
    });
    let path = dir.join("report.md");

    write_report(&path, &config, &metrics).unwrap();
    let report = fs::read_to_string(&path).unwrap();

    assert!(report.contains("## MemoryStress Judgment By Mode"));
    assert!(report.contains("## MemoryStress Question Type"));
    assert!(report.contains("## MemoryStress Phase"));
    assert!(report.contains("| vector | 2 | 0.5000 |"));
    let _ = fs::remove_dir_all(dir);
}
