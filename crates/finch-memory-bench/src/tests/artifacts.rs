use super::*;

#[test]
fn failed_retrieve_preserves_published_artifacts_and_stage_status() {
    let _guard = BENCH_TEST_MUTEX.lock().unwrap();
    let root = temp_dir("failed_retrieve_is_transactional");
    let input = root.join("meme_nofiller.json");
    fs::write(
        &input,
        r#"[{
            "episode_id": 1,
            "sessions": [{
                "session_id": "s1",
                "timestamp": "2025/01/02 (Thu) 09:00",
                "conversation": [{"role":"user","content":"The project owner is Ana."}]
            }],
            "before_questions": {
                "timestamp": "2025/01/02 (Thu) 10:00",
                "position_after_session": 0,
                "questions": [{
                    "task_type": "ER",
                    "entity_values": {"owner": "Ana"},
                    "question": "Who owns the project?",
                    "gold_answer": "Ana"
                }]
            }
        }]"#,
    )
    .unwrap();
    let run_dir = root.join("run");
    prepare_benchmark_artifact_dir(
        &BenchmarkRunConfig {
            benchmark: BenchmarkKind::Meme,
            input_path: input,
            work_dir: root.join("unused-work"),
            output_path: root.join("unused.jsonl"),
            budgets: vec![256],
            k: 5,
            scan_limit: 32,
            embedding_dim: 32,
            embedding_cache_path: None,
            write_policy: "raw-only".to_string(),
            rerank_command: None,
            rerank_cache_dir: None,
            state_selector_command: None,
            extractor_command: Some("false".to_string()),
            extractor_cache_dir: None,
            lifecycle_repair: false,
            lifecycle_repair_command: None,
            limit: None,
        },
        &run_dir,
    )
    .unwrap();

    let rows = run_dir.join("retrieval/retrieval_rows.jsonl");
    let contexts = run_dir.join("packing/packed_contexts.jsonl");
    let extractions = run_dir.join("ingest/extractions.jsonl");
    fs::write(&rows, "published rows\n").unwrap();
    fs::write(&contexts, "published contexts\n").unwrap();
    fs::write(&extractions, "published extractions\n").unwrap();

    assert!(retrieve_benchmark_artifact_dir(&run_dir).is_err());
    assert_eq!(fs::read_to_string(rows).unwrap(), "published rows\n");
    assert_eq!(
        fs::read_to_string(contexts).unwrap(),
        "published contexts\n"
    );
    assert_eq!(
        fs::read_to_string(extractions).unwrap(),
        "published extractions\n"
    );
    let stage = read_json(&run_dir.join("stages/retrieve.json")).unwrap();
    assert_eq!(stage["status"], "failed");
    let _ = fs::remove_dir_all(root);
}

#[test]
fn oracle_write_policies_are_rejected() {
    let mut config = BenchmarkRunConfig {
        benchmark: BenchmarkKind::Memora,
        input_path: PathBuf::from("unused"),
        work_dir: PathBuf::from("unused"),
        output_path: PathBuf::from("unused"),
        budgets: vec![512],
        k: 5,
        scan_limit: 32,
        embedding_dim: 32,
        embedding_cache_path: None,
        write_policy: "oracle-mutation".to_string(),
        rerank_command: None,
        rerank_cache_dir: None,
        state_selector_command: None,
        extractor_command: None,
        extractor_cache_dir: None,
        lifecycle_repair: false,
        lifecycle_repair_command: None,
        limit: None,
    };
    assert!(validate_write_policy(&config).is_err());
    config.write_policy = "oracle-share-memory".to_string();
    assert!(validate_write_policy(&config).is_err());
}

#[test]
fn memora_runner_writes_staged_artifacts() {
    let _guard = BENCH_TEST_MUTEX.lock().unwrap();
    let root = temp_dir("memora_artifacts");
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
            extractor_command: None,
            extractor_cache_dir: None,
            lifecycle_repair: false,
            lifecycle_repair_command: None,
            limit: None,
        },
        &run_dir,
    )
    .unwrap();

    assert!(run_dir.join("manifest.json").exists());
    assert!(run_dir.join("config.json").exists());
    assert!(run_dir.join("dataset_manifest.json").exists());
    assert!(run_dir.join("retrieval/retrieval_rows.jsonl").exists());
    assert!(run_dir.join("ingest/embedding_inputs.jsonl").exists());
    let embedding_inputs =
        fs::read_to_string(run_dir.join("ingest/embedding_inputs.jsonl")).unwrap();
    for line in embedding_inputs.lines() {
        let row: Value = serde_json::from_str(line).unwrap();
        assert!(row.get("text_hash").is_some());
        assert!(row.get("text").is_some());
        assert!(row.get("input_kind").is_none());
        assert!(row.get("benchmark").is_none());
        assert!(row.get("case_id").is_none());
        assert!(row.get("source_event_id").is_none());
    }
    assert!(!run_dir.join("ingest/oracle_mutations.jsonl").exists());
    assert!(run_dir.join("packing/packed_contexts.jsonl").exists());
    assert!(run_dir.join("packing/projection_traces.jsonl").exists());
    assert!(run_dir.join("retrieval/retrieval_metrics.json").exists());
    assert!(run_dir.join("packing/context_metrics.json").exists());
    assert!(run_dir.join("ingest/ingest_metrics.json").exists());
    assert!(run_dir.join("scores/metrics_overall.json").exists());
    assert!(run_dir
        .join("failures/retrieval_missing_gold.jsonl")
        .exists());
    assert!(run_dir.join("failures/stale_context_hits.jsonl").exists());
    assert!(run_dir.join("failures/exact_token_misses.jsonl").exists());
    assert!(run_dir.join("failures/context_truncated.jsonl").exists());
    assert!(run_dir.join("reports/report.md").exists());
    assert!(!run_dir.join("work").exists());
    let contexts = fs::read_to_string(run_dir.join("packing/packed_contexts.jsonl")).unwrap();
    assert_eq!(contexts.lines().count(), 3);
    assert!(contexts.contains("Remember project Codex alpha."));
    assert!(!contexts.contains("claim_oracle"));
    for line in contexts.lines() {
        let row: Value = serde_json::from_str(line).unwrap();
        assert!(row.get("task_type").is_none());
        assert!(row.get("projection").is_none());
    }

    let reader_command = reader_command(&root);
    answer_benchmark_artifact_dir(&run_dir, Some(&reader_command), None, 1).unwrap();
    assert!(run_dir.join("answers/reader_requests.jsonl").exists());
    assert!(run_dir.join("answers/reader_outputs.jsonl").exists());
    assert!(run_dir.join("answers/reader_metrics.json").exists());
    let answers = fs::read_to_string(run_dir.join("answers/reader_outputs.jsonl")).unwrap();
    assert_eq!(answers.lines().count(), 3);
    assert!(answers.contains(r#""cache_hit":false"#));
    assert!(answers.contains(r#""invalid_citations":[]"#));
    assert!(!answers.contains("_reader_validation"));
    assert!(!answers.contains("_reader_repair_passes"));
    assert!(!answers.contains("validated_emission"));
    for line in answers.lines() {
        let row: Value = serde_json::from_str(line).unwrap();
        assert!(row.get("task_type").is_none());
    }
    let citation_failures =
        fs::read_to_string(run_dir.join("failures/citation_failures.jsonl")).unwrap();
    assert!(!citation_failures.contains("outside_packed_context"));

    answer_benchmark_artifact_dir(&run_dir, None, None, 1).unwrap();
    let cached_answers = fs::read_to_string(run_dir.join("answers/reader_outputs.jsonl")).unwrap();
    assert!(cached_answers.contains(r#""cache_hit":true"#));

    judge_benchmark_artifact_dir(
        &run_dir,
        Some(r#"cat >/dev/null; printf '{"answer":"yes"}'"#),
    )
    .unwrap();
    assert!(run_dir.join("judgments/judge_requests.jsonl").exists());
    assert!(run_dir.join("judgments/judge_outputs.jsonl").exists());
    assert!(run_dir.join("judgments/judgment_metrics.json").exists());
    let judgments = fs::read_to_string(run_dir.join("judgments/judge_outputs.jsonl")).unwrap();
    assert_eq!(judgments.lines().count(), 6);
    assert!(judgments.contains(r#""cache_hit":false"#));
    let judgment_metrics =
        fs::read_to_string(run_dir.join("judgments/judgment_metrics.json")).unwrap();
    assert!(judgment_metrics.contains(r#""fama": 0.5"#));

    judge_benchmark_artifact_dir(&run_dir, None).unwrap();
    let cached_judgments =
        fs::read_to_string(run_dir.join("judgments/judge_outputs.jsonl")).unwrap();
    assert!(cached_judgments.contains(r#""cache_hit":true"#));
    let _ = fs::remove_dir_all(root);
}

#[test]
fn answer_contexts_uses_parallel_worker_path_and_preserves_input_order() {
    let _guard = BENCH_TEST_MUTEX.lock().unwrap();
    let root = temp_dir("answer_contexts_parallel");
    let run_dir = root.join("run");
    fs::create_dir_all(run_dir.join("packing")).unwrap();
    fs::create_dir_all(run_dir.join("answers")).unwrap();
    fs::create_dir_all(run_dir.join("caches/llm")).unwrap();

    let input_dir = root.join("weekly").join("software_engineer");
    fs::create_dir_all(input_dir.join("conversations")).unwrap();
    fs::write(
        input_dir.join("conversations/session_0001.json"),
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
        input_dir.join("evaluation_questions_software_engineer.json"),
        r#"{
                "persona":"software_engineer",
                "questions":{
                    "remembering":[{
                        "question_id":"case_b",
                        "question":"What project should be remembered?",
                        "question_date":"2025-06-07",
                        "memory_evidence":{},
                        "forgetting_evidence":{},
                        "evaluation":{"evaluation_questions":[]}
                    },{
                        "question_id":"case_a",
                        "question":"What project should be remembered?",
                        "question_date":"2025-06-07",
                        "memory_evidence":{},
                        "forgetting_evidence":{},
                        "evaluation":{"evaluation_questions":[]}
                    }]
                }
            }"#,
    )
    .unwrap();

    let first = json!({
        "benchmark":"memora",
        "case_id":"software_engineer:case_b",
        "mode":"vector",
        "budget_tokens":512,
        "question":"question two",
        "question_time_ms":2,
        "context":{
            "body":"### Memory one\nb",
            "estimated_tokens":4,
            "budget":512,
            "included":[{"id":"memory_b","kind":"span","estimated_tokens":4,"source_text":"b"}],
            "truncated":false,
            "support":{"state":"supported","source_claim_ids":[],"source_span_ids":["memory_b"],"slots":[]}
        },
        "support":{"state":"supported","source_claim_ids":[],"source_span_ids":["memory_b"],"slots":[]}
    });
    let second = json!({
        "benchmark":"memora",
        "case_id":"software_engineer:case_a",
        "mode":"vector",
        "budget_tokens":512,
        "question":"question one",
        "question_time_ms":1,
        "context":{
            "body":"### Memory two\na",
            "estimated_tokens":4,
            "budget":512,
            "included":[{"id":"memory_a","kind":"span","estimated_tokens":4,"source_text":"a"}],
            "truncated":false,
            "support":{"state":"supported","source_claim_ids":[],"source_span_ids":["memory_a"],"slots":[]}
        },
        "support":{"state":"supported","source_claim_ids":[],"source_span_ids":["memory_a"],"slots":[]}
    });
    fs::write(
        run_dir.join("packing/packed_contexts.jsonl"),
        format!(
            "{}\n{}\n",
            serde_json::to_string(&first).unwrap(),
            serde_json::to_string(&second).unwrap()
        ),
    )
    .unwrap();
    fs::write(
        run_dir.join("config.json"),
        serde_json::to_string(&json!({
            "benchmark": "memora",
            "input_path": root.join("weekly"),
            "work_dir": run_dir.join("work"),
            "output_path": run_dir.join("retrieval/retrieval_rows.jsonl"),
            "budgets": [512],
            "k": 5,
            "scan_limit": 100,
            "embedding_dim": 3,
            "embedding_cache_path": null,
            "write_policy": "raw-only",
            "rerank_command": null,
            "rerank_cache_dir": null,
            "extractor_command": null,
            "extractor_cache_dir": run_dir.join("caches/llm"),
            "limit": null,
        }))
        .unwrap(),
    )
    .unwrap();

    let reader_command = reader_command(&root);
    answer_benchmark_artifact_dir(&run_dir, Some(&reader_command), Some("vector"), 2).unwrap();

    let answer_lines = fs::read_to_string(run_dir.join("answers/reader_outputs.jsonl")).unwrap();
    let answers = answer_lines
        .lines()
        .filter_map(|line| serde_json::from_str::<Value>(line).ok())
        .collect::<Vec<_>>();
    assert_eq!(answers.len(), 2);
    assert_eq!(answers[0]["case_id"], "software_engineer:case_b");
    assert_eq!(answers[1]["case_id"], "software_engineer:case_a");
    assert_eq!(answers[0]["answer"], "question two");
    assert_eq!(answers[1]["answer"], "question one");
    let _ = fs::remove_dir_all(root);
}
