use super::*;

fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(Path::parent)
        .unwrap()
        .to_path_buf()
}

fn write_meme_export_contract_run(
    root: &Path,
    k: usize,
    embedding_profile: &str,
    limit: Option<usize>,
) {
    let run_dir = root.join("run");
    fs::create_dir_all(run_dir.join("answers")).unwrap();
    fs::write(run_dir.join("answers/reader_requests.jsonl"), "").unwrap();
    fs::write(
        run_dir.join("config.json"),
        serde_json::to_string(&json!({
            "benchmark": "meme",
            "input_path": "unused",
            "budgets": [4096],
            "k": k,
            "scan_limit": 1000,
            "embedding_profile": embedding_profile,
            "embedding_dim": 1536,
            "embedding_cache_path": null,
            "write_policy": "raw-only",
            "rerank_command": null,
            "extractor_command": null,
            "limit": limit,
        }))
        .unwrap(),
    )
    .unwrap();
}

fn write_meme_state_rule_fixture_case(run_dir: &Path) -> String {
    let input_path = run_dir.join("state_rule_input.json");
    fs::write(
        &input_path,
        serde_json::to_string_pretty(&json!({
            "episode_id": 1,
            "sessions": [{
                "session_id": "s1",
                "timestamp": "2025/01/01 (Wed) 09:00",
                "conversation": [{
                    "role": "user",
                    "content": "The project owner is Dana."
                }]
            }],
            "before_questions": {
                "timestamp": "2025/01/01 (Wed) 10:00",
                "position_after_session": 0,
                "questions": [{
                    "task_type": "remembering",
                    "question": "What is the project owner?",
                    "expected_answer": "Dana"
                }]
            },
        }))
        .unwrap(),
    )
    .unwrap();
    format!(
        "{}:episode_1:before_questions:0",
        input_path.file_name().unwrap().to_string_lossy()
    )
}

fn write_state_rule_capture_disabled_run(run_dir: &Path) {
    fs::create_dir_all(run_dir.join("answers")).unwrap();
    fs::create_dir_all(run_dir.join("stages")).unwrap();
    fs::create_dir_all(run_dir.join("ingest")).unwrap();
    fs::create_dir_all(run_dir.join("packing")).unwrap();
    fs::write(run_dir.join("answers/reader_requests.jsonl"), "").unwrap();
    fs::write(
        run_dir.join("answers/reader_outputs.jsonl"),
        serde_json::to_string(&json!({
            "benchmark": "meme",
            "mode": "vector",
            "budget_tokens": 4096,
            "case_id": "meme_pl:episode_pl_001:before_questions:0",
            "answer": "stub",
            "raw_response": {
                "_openai_model": "gpt-4.1-mini",
                "_meme_answer_protocol": "official-unified-v1",
            },
        }))
        .unwrap()
            + "\n",
    )
    .unwrap();
    fs::write(
        run_dir.join("config.json"),
        serde_json::to_string(&json!({
            "benchmark": "meme",
            "input_path": "unused",
            "budgets": [4096],
            "k": 5,
            "scan_limit": 1000,
            "embedding_profile": "imported-jsonl-v1",
            "embedding_dim": 1536,
            "embedding_cache_path": null,
            "write_policy": "raw-only",
            "rerank_command": null,
            "extractor_command": null,
            "limit": null,
        }))
        .unwrap(),
    )
    .unwrap();
    fs::write(
        run_dir.join("stages/retrieve.json"),
        serde_json::to_string(&json!({
            "stage": "retrieve",
            "status": "complete",
            "details": {
                "extractor_profile": null,
            },
        }))
        .unwrap(),
    )
    .unwrap();
    fs::write(run_dir.join("ingest/extractions.jsonl"), "").unwrap();
    fs::write(run_dir.join("packing/packed_contexts.jsonl"), "").unwrap();
}

fn write_state_rule_capture_enabled_run(run_dir: &Path) {
    fs::create_dir_all(run_dir.join("answers")).unwrap();
    fs::create_dir_all(run_dir.join("stages")).unwrap();
    fs::create_dir_all(run_dir.join("ingest")).unwrap();
    fs::create_dir_all(run_dir.join("packing")).unwrap();
    fs::write(run_dir.join("answers/reader_requests.jsonl"), "").unwrap();
    let case_id = write_meme_state_rule_fixture_case(run_dir);
    fs::write(
        run_dir.join("answers/reader_outputs.jsonl"),
        serde_json::to_string(&json!({
            "benchmark": "meme",
            "mode": "vector",
            "budget_tokens": 4096,
            "case_id": case_id,
            "answer": "stub",
            "raw_response": {
                "_openai_model": "gpt-4.1-mini",
                "_meme_answer_protocol": "official-unified-v1",
            },
        }))
        .unwrap()
            + "\n",
    )
    .unwrap();
    fs::write(
        run_dir.join("config.json"),
        serde_json::to_string(&json!({
            "benchmark": "meme",
            "input_path": run_dir.join("state_rule_input.json").to_string_lossy().to_string(),
            "budgets": [4096],
            "k": 5,
            "scan_limit": 1000,
            "embedding_profile": "imported-jsonl-v1",
            "embedding_dim": 1536,
            "embedding_cache_path": null,
            "write_policy": "raw-only",
            "rerank_command": null,
            "extractor_command": "python3 bench/tools/finch_memory_openai_command.py extractor --model gpt-4.1-mini",
            "limit": null,
        }))
        .unwrap(),
    )
    .unwrap();
    fs::write(
        run_dir.join("stages/retrieve.json"),
        serde_json::to_string(&json!({
            "stage": "retrieve",
            "status": "complete",
            "details": {
                "extractor_profile": "external-command-v1",
            },
        }))
        .unwrap(),
    )
    .unwrap();
    fs::write(
        run_dir.join("ingest/extractions.jsonl"),
        serde_json::to_string(&json!({
            "generated_record_type": "rule",
            "case_id": case_id,
        }))
        .unwrap()
            + "\n",
    )
    .unwrap();
    fs::write(
        run_dir.join("packing/packed_contexts.jsonl"),
        serde_json::to_string(&json!({
            "benchmark": "meme",
            "case_id": case_id,
            "mode": "vector",
            "budget_tokens": 4096,
            "question": "What is the project owner?",
            "context": {
                "body": "### Memory\nThe project owner is Dana.",
                "estimated_tokens": 13,
                "budget": 512,
                "included": [{
                    "id": "event_1",
                    "kind": "span",
                    "estimated_tokens": 13,
                    "source_text": "The project owner is Dana.",
                }],
                "truncated": false,
                "support": {
                    "state": "supported",
                    "source_claim_ids": [],
                    "source_span_ids": ["event_1"],
                    "slots": []
                }
            },
            "support": {
                "state": "supported",
                "source_claim_ids": [],
                "source_span_ids": ["event_1"],
                "slots": []
            }
        }))
        .unwrap()
            + "\n",
    )
    .unwrap();
}

fn write_normal_non_state_rule_run(run_dir: &Path) {
    fs::create_dir_all(run_dir.join("answers")).unwrap();
    fs::create_dir_all(run_dir.join("ingest")).unwrap();
    fs::create_dir_all(run_dir.join("packing")).unwrap();
    fs::write(run_dir.join("answers/reader_requests.jsonl"), "").unwrap();
    fs::write(
        run_dir.join("answers/reader_outputs.jsonl"),
        serde_json::to_string(&json!({
            "benchmark": "meme",
            "mode": "vector",
            "budget_tokens": 4096,
            "case_id": "meme_pl:episode_pl_001:before_questions:0",
            "answer": "stub",
            "raw_response": {
                "_openai_model": "gpt-4.1-mini",
                "_meme_answer_protocol": "official-unified-v1",
            },
        }))
        .unwrap()
            + "\n",
    )
    .unwrap();
    fs::write(
        run_dir.join("config.json"),
        serde_json::to_string(&json!({
            "benchmark": "meme",
            "input_path": "unused",
            "budgets": [4096],
            "k": 5,
            "scan_limit": 1000,
            "embedding_profile": "imported-jsonl-v1",
            "embedding_dim": 1536,
            "embedding_cache_path": null,
            "write_policy": "raw-only",
            "rerank_command": null,
            "extractor_command": null,
            "limit": null,
        }))
        .unwrap(),
    )
    .unwrap();
    fs::write(run_dir.join("ingest/extractions.jsonl"), "").unwrap();
    fs::write(run_dir.join("packing/packed_contexts.jsonl"), "").unwrap();
}

fn meme_export_status(root: &Path, extra_args: &[&str]) -> std::process::Output {
    let mut command = Command::new("python3");
    command
        .arg(repo_root().join("bench/tools/finch_memory_meme_official.py"))
        .arg("export")
        .arg("--run-dir")
        .arg(root.join("run"))
        .arg("--out-dir")
        .arg(root.join("out"))
        .arg("--meme-public-dir")
        .arg(root.join("missing-meme-public"))
        .arg("--mode")
        .arg("vector");
    for arg in extra_args {
        command.arg(arg);
    }
    command.output().unwrap()
}

fn meme_export_status_for_run_dir(run_dir: &Path, extra_args: &[&str]) -> std::process::Output {
    let mut command = Command::new("python3");
    command
        .arg(repo_root().join("bench/tools/finch_memory_meme_official.py"))
        .arg("export")
        .arg("--run-dir")
        .arg(run_dir)
        .arg("--out-dir")
        .arg(run_dir.join("out"))
        .arg("--meme-public-dir")
        .arg(run_dir.join("missing-meme-public"))
        .arg("--mode")
        .arg("vector");
    for arg in extra_args {
        command.arg(arg);
    }
    command.output().unwrap()
}

fn meme_official_preflight_status(run_dir: &Path) -> std::process::Output {
    let mut command = Command::new("python3");
    command
        .arg(repo_root().join("bench/tools/finch_memory_meme_official.py"))
        .arg("preflight")
        .arg("--run-dir")
        .arg(run_dir);
    command.output().unwrap()
}

#[test]
fn official_meme_export_rejects_non_headline_contracts() {
    let root = temp_dir("meme_export_contract");

    write_meme_export_contract_run(&root, 20, "imported-jsonl-v1", None);
    let wrong_k = meme_export_status(&root, &[]);
    assert!(!wrong_k.status.success());
    assert!(String::from_utf8_lossy(&wrong_k.stderr).contains("source run k must be 5"));

    write_meme_export_contract_run(&root, 5, "hash-local-v1", None);
    let hashlocal = meme_export_status(&root, &[]);
    assert!(!hashlocal.status.success());
    assert!(String::from_utf8_lossy(&hashlocal.stderr).contains("embedding_profile"));

    write_meme_export_contract_run(&root, 5, "imported-jsonl-v1", None);
    let wrong_mode = meme_export_status(&root, &["--mode", "keyword"]);
    assert!(!wrong_mode.status.success());
    assert!(String::from_utf8_lossy(&wrong_mode.stderr).contains("mode must be vector"));

    let smoke = meme_export_status(&root, &["--max-episodes", "1"]);
    assert!(!smoke.status.success());
    assert!(String::from_utf8_lossy(&smoke.stderr).contains("--max-episodes"));

    write_meme_export_contract_run(&root, 5, "imported-jsonl-v1", Some(1));
    let limited = meme_export_status(&root, &[]);
    assert!(!limited.status.success());
    assert!(String::from_utf8_lossy(&limited.stderr).contains("full 100 episodes"));

    let _ = fs::remove_dir_all(root);
}

#[test]
fn official_meme_export_rejects_state_rule_capture_runs_without_extractor_artifacts() {
    let root = temp_dir("state-rule-capture-official-export-guard");
    let run_dir = root.join("state-rule-capture-run");
    write_state_rule_capture_disabled_run(&run_dir);
    let output = meme_export_status_for_run_dir(&run_dir, &[]);
    assert!(!output.status.success());
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(stderr.contains(
        "official MEME preflight refused: state-rule run has no extractor artifacts; rerun prepare with --extractor-command ..."
    ));
    let _ = fs::remove_dir_all(root);
}

#[test]
fn official_meme_preflight_rejects_bad_state_rule_runs_allows_normal_runs() {
    let root = temp_dir("state-rule-capture-official-preflight");
    let run_dir = root.join("state-rule-capture-run");
    write_state_rule_capture_disabled_run(&run_dir);
    let bad = meme_official_preflight_status(&run_dir);
    assert!(!bad.status.success());
    let stderr = String::from_utf8_lossy(&bad.stderr);
    assert!(stderr.contains(
        "official MEME preflight refused: state-rule run has no extractor artifacts; rerun prepare with --extractor-command ..."
    ));

    let normal_dir = root.join("normal-meme-run");
    write_normal_non_state_rule_run(&normal_dir);
    let normal = meme_official_preflight_status(&normal_dir);
    assert!(normal.status.success());
    let normal_out = String::from_utf8_lossy(&normal.stdout);
    assert!(normal_out.contains("official MEME preflight passed"));

    let _ = fs::remove_dir_all(root);
}

#[test]
fn answer_benchmark_artifact_dir_enforces_state_rule_preflight() {
    let root = temp_dir("state-rule-capture-official-answer-guard");
    let bad_state_rule_run = root.join("state-rule-capture-bad");
    write_state_rule_capture_disabled_run(&bad_state_rule_run);
    let err = answer_benchmark_artifact_dir(&bad_state_rule_run, None, None, 1);
    assert!(err.is_err(), "{err:?}");
    let err = err.unwrap_err();
    assert!(err.to_string().contains("official MEME preflight refused"));

    let valid_state_rule_run = root.join("state-rule-capture-valid");
    write_state_rule_capture_enabled_run(&valid_state_rule_run);
    let packed = read_context_rows(
        &valid_state_rule_run
            .join("packing")
            .join("packed_contexts.jsonl"),
    );
    assert!(packed.is_ok(), "read_context_rows failed: {packed:?}");
    let reader_command = reader_command(&root);
    let valid =
        answer_benchmark_artifact_dir(&valid_state_rule_run, Some(&reader_command), None, 1);
    assert!(valid.is_ok(), "{valid:?}");
    let _ = fs::remove_dir_all(root);
}

#[test]
fn official_meme_preflight_passes_valid_state_rule_runs_with_extractor_artifacts() {
    let root = temp_dir("state-rule-capture-official-preflight-pass");
    let run_dir = root.join("state-rule-capture-pass");
    write_state_rule_capture_enabled_run(&run_dir);
    let output = meme_official_preflight_status(&run_dir);
    assert!(output.status.success(), "{:?}", output);
    let stdout = String::from_utf8_lossy(&output.stdout);
    assert!(stdout.contains("official MEME preflight passed"));
    let _ = fs::remove_dir_all(root);
}

#[test]
fn runner_uses_imported_embedding_cache() {
    let _guard = BENCH_TEST_MUTEX.lock().unwrap();
    let root = temp_dir("imported_embeddings");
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
    let cache = root.join("embeddings.jsonl");
    fs::write(
            &cache,
            format!(
                "{{\"text_hash\":\"{}\",\"vector\":[1.0,0.0]}}\n{{\"text_hash\":\"{}\",\"vector\":[1.0,0.0]}}\n",
                text_hash("What project should be remembered?"),
                text_hash("Remember project Codex alpha.")
            ),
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
        embedding_dim: 999,
        embedding_cache_path: Some(cache),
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
    assert_eq!(rows.lines().count(), 3);
    assert!(rows.contains(r#""recall_at_k":1.0"#));
    let _ = fs::remove_dir_all(root);
}
