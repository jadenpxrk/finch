use super::*;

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
        write_policy: "raw-only".to_string(),
        rerank_command: None,
        rerank_cache_dir: None,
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
        write_policy: "raw-only".to_string(),
        rerank_command: None,
        rerank_cache_dir: None,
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
