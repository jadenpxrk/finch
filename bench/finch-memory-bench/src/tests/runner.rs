use super::*;

#[test]
fn memora_runner_writes_jsonl_for_modes_and_budgets() {
    let _guard = BENCH_TEST_MUTEX.lock().unwrap();
    let root = temp_dir("memora_runner");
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
                        "question":"What project should be remembered?",
                        "question_date":"2025-06-07",
                        "memory_evidence":{"fact":"project Codex alpha"},
                        "forgetting_evidence":{"old":"project Beta"},
                        "evaluation":{"evaluation_questions":[
                            {
                                "evaluation_question_id":"q1_memory",
                                "evaluation_question":"Does the response mention project Codex alpha?",
                                "expected_answer":"yes",
                                "evaluation_type":"memory_presence"
                            },
                            {
                                "evaluation_question_id":"q1_forget",
                                "evaluation_question":"Does the response mention project Beta?",
                                "expected_answer":"no",
                                "evaluation_type":"forgetting_absence"
                            }
                        ]}
                    }]
                }
            }"#,
        )
        .unwrap();

    let out = root.join("report.jsonl");
    run_benchmark_jsonl(&BenchmarkRunConfig {
        benchmark: BenchmarkKind::Memora,
        input_path: root.join("weekly"),
        work_dir: root.join("work"),
        output_path: out.clone(),
        budgets: vec![64, 128],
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
        extractor_command: None,
        extractor_cache_dir: None,
        lifecycle_repair: false,
        lifecycle_repair_command: None,
        limit: None,
    })
    .unwrap();

    let rows = fs::read_to_string(out).unwrap();
    let rows = rows.lines().collect::<Vec<_>>();
    assert_eq!(rows.len(), 6);
    assert!(rows.iter().any(|row| row.contains(r#""mode":"vector""#)));
    assert!(rows.iter().any(|row| row.contains(r#""mode":"keyword""#)));
    assert!(rows.iter().any(|row| row.contains(r#""mode":"hybrid""#)));
    assert!(rows
        .iter()
        .any(|row| row.contains(r#""positive_context_recall":1.0"#)));
    assert!(rows
        .iter()
        .all(|row| row.contains(r#""negative_context_pass_rate":1.0"#)));
    let _ = fs::remove_dir_all(root);
}

#[test]
fn runner_writes_hybrid_rerank_when_command_is_configured() {
    let _guard = BENCH_TEST_MUTEX.lock().unwrap();
    let root = temp_dir("rerank_runner");
    let persona = root.join("weekly").join("software_engineer");
    fs::create_dir_all(persona.join("conversations")).unwrap();
    fs::write(
            persona.join("conversations/session_0001.json"),
            r#"{
                "session_id": 1,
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
                        "question":"What project should be remembered?",
                        "question_date":"2025-06-07",
                        "memory_evidence":{"fact":"project Codex alpha"},
                        "forgetting_evidence":{}
                    }]
                }
            }"#,
    )
    .unwrap();

    let out = root.join("report.jsonl");
    run_benchmark_jsonl(&BenchmarkRunConfig {
        benchmark: BenchmarkKind::Memora,
        input_path: root.join("weekly"),
        work_dir: root.join("work"),
        output_path: out.clone(),
        budgets: vec![64],
        k: 5,
        scan_limit: 32,
        embedding_dim: 32,
        embedding_cache_path: None,
        embedding_overlay_cache_path: None,
        write_policy: "raw-only".to_string(),
        rerank_command: Some(r#"cat >/dev/null; printf '{"ordered_ids":[]}'"#.to_string()),
        rerank_cache_dir: Some(root.join("caches").join("llm")),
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

    let rows = fs::read_to_string(out).unwrap();
    assert_eq!(rows.lines().count(), 4);
    assert!(rows.contains(r#""mode":"hybrid_rerank""#));
    assert!(root.join("caches/llm").exists());
    let _ = fs::remove_dir_all(root);
}

#[test]
fn join_overlapping_spans_writes_each_byte_once() {
    let text = "alpha beta gamma delta";
    let spans = [
        (0, 10, &text[0..10]),
        (6, 16, &text[6..16]),
        (12, 22, &text[12..22]),
    ];
    assert_eq!(crate::runner::join_overlapping_spans(spans), text);
    assert_eq!(
        crate::runner::join_overlapping_spans([(0, 5, "alpha"), (6, 10, "beta")]),
        "alphabeta"
    );
}
