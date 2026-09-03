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
            hybrid_source: false,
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
        hybrid_source: false,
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
            hybrid_source: false,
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

const CACHE_IDENTITY_PURPOSE: &str = "reader";
const CACHE_IDENTITY_PROMPT_VERSION: &str = "cache-identity-test-v1";
const CACHE_IDENTITY_MISS_MESSAGE: &str = "reader cache miss; pass --reader-command to fill cache";

/// Product-general multilingual request; no benchmark entity, answer, or question ID.
fn cache_identity_request() -> Value {
    json!({
        "question": "¿Quién es el responsable del inventario?",
        "context": "### Memory span_1\n倉庫の担当者は山田です。\n",
    })
}

/// Deterministic local stub. No network and no paid call.
fn cache_identity_command(answer: &str) -> String {
    format!("cat >/dev/null; printf '%s' '{{\"answer\":\"{answer}\"}}'")
}

fn read_or_run_cache_identity(
    cache_dir: &Path,
    cache_key: &str,
    request: &Value,
    command: Option<&str>,
) -> ZResult<(Value, bool, u128)> {
    read_or_run_cached_command(
        cache_dir,
        cache_key,
        CACHE_IDENTITY_PURPOSE,
        CACHE_IDENTITY_PROMPT_VERSION,
        request,
        command,
        CACHE_IDENTITY_MISS_MESSAGE,
    )
}

#[test]
fn valid_cache_replays_without_running_the_command() {
    let _guard = BENCH_TEST_MUTEX.lock().unwrap();
    let root = temp_dir("cache_identity_valid");
    let cache_dir = root.join("caches/llm");
    fs::create_dir_all(&cache_dir).unwrap();
    let request = cache_identity_request();

    let (filled, cache_hit, _) = read_or_run_cache_identity(
        &cache_dir,
        "cache_identity_valid",
        &request,
        Some(&cache_identity_command("respuesta")),
    )
    .unwrap();
    assert!(!cache_hit);
    assert_eq!(filled["answer"], "respuesta");

    let (replayed, cache_hit, _) =
        read_or_run_cache_identity(&cache_dir, "cache_identity_valid", &request, None).unwrap();
    assert!(cache_hit, "an unmodified cache document must still hit");
    assert_eq!(replayed["answer"], "respuesta");

    let document = read_json(&cache_dir.join("cache_identity_valid.json")).unwrap();
    assert_eq!(document["cache_key"], "cache_identity_valid");
    assert_eq!(document["purpose"], CACHE_IDENTITY_PURPOSE);
    assert_eq!(document["prompt_version"], CACHE_IDENTITY_PROMPT_VERSION);
    assert_eq!(
        document["request_hash"],
        Value::String(format!("{:016x}", value_hash(&request)))
    );
    assert_eq!(document["request"], request);
    let _ = fs::remove_dir_all(root);
}

#[test]
fn tampered_cache_identity_cannot_return_a_response() {
    let _guard = BENCH_TEST_MUTEX.lock().unwrap();
    let root = temp_dir("cache_identity_tampered");
    let cache_dir = root.join("caches/llm");
    fs::create_dir_all(&cache_dir).unwrap();
    let request = cache_identity_request();
    let cache_key = "cache_identity_tampered";
    let path = cache_dir.join(format!("{cache_key}.json"));

    read_or_run_cache_identity(
        &cache_dir,
        cache_key,
        &request,
        Some(&cache_identity_command("respuesta")),
    )
    .unwrap();
    let valid = read_json(&path).unwrap();

    for (field, tampered) in [
        ("cache_key", json!("otra_clave")),
        ("purpose", json!("judge")),
        ("prompt_version", json!("otra-version-v9")),
        ("request_hash", json!("0000000000000000")),
        ("request", json!({"question": "otra pregunta"})),
    ] {
        let mut document = valid.clone();
        document[field] = tampered;
        document["response"] = json!({"answer": "respuesta_ajena"});
        write_json(&path, &document).unwrap();

        let err = read_or_run_cache_identity(&cache_dir, cache_key, &request, None).unwrap_err();
        assert_eq!(
            err.code(),
            finch_types::StatusCode::InvalidArgument,
            "tampered {field} must fail with invalid argument"
        );
        assert!(
            err.message().contains("cache identity mismatch"),
            "tampered {field} produced {err}"
        );
        assert!(
            !err.message().contains("respuesta_ajena"),
            "tampered {field} leaked the cached response"
        );
        assert!(
            path.exists(),
            "tampered {field} must not delete the cache file"
        );
    }

    // Missing identity fields are rejected the same way as wrong ones.
    for field in [
        "cache_key",
        "purpose",
        "prompt_version",
        "request_hash",
        "request",
    ] {
        let mut document = valid.clone();
        document.as_object_mut().unwrap().remove(field);
        write_json(&path, &document).unwrap();
        let err = read_or_run_cache_identity(&cache_dir, cache_key, &request, None).unwrap_err();
        assert!(
            err.message().contains("cache identity mismatch"),
            "missing {field} produced {err}"
        );
    }
    let _ = fs::remove_dir_all(root);
}

#[test]
fn tampered_cache_is_regenerated_when_a_command_is_available() {
    let _guard = BENCH_TEST_MUTEX.lock().unwrap();
    let root = temp_dir("cache_identity_regenerate");
    let cache_dir = root.join("caches/llm");
    fs::create_dir_all(&cache_dir).unwrap();
    let request = cache_identity_request();
    let cache_key = "cache_identity_regenerate";
    let path = cache_dir.join(format!("{cache_key}.json"));

    read_or_run_cache_identity(
        &cache_dir,
        cache_key,
        &request,
        Some(&cache_identity_command("respuesta")),
    )
    .unwrap();
    let mut stale = read_json(&path).unwrap();
    stale["request"] = json!({"question": "otra pregunta"});
    stale["response"] = json!({"answer": "respuesta_ajena"});
    write_json(&path, &stale).unwrap();

    let (regenerated, cache_hit, _) = read_or_run_cache_identity(
        &cache_dir,
        cache_key,
        &request,
        Some(&cache_identity_command("respuesta_nueva")),
    )
    .unwrap();
    assert!(
        !cache_hit,
        "a mismatched document must be treated as a miss"
    );
    assert_eq!(regenerated["answer"], "respuesta_nueva");

    let rewritten = read_json(&path).unwrap();
    assert_eq!(rewritten["request"], request);
    assert_eq!(
        rewritten["request_hash"],
        Value::String(format!("{:016x}", value_hash(&request)))
    );
    assert_eq!(rewritten["response"]["answer"], "respuesta_nueva");

    let (replayed, cache_hit, _) =
        read_or_run_cache_identity(&cache_dir, cache_key, &request, None).unwrap();
    assert!(cache_hit);
    assert_eq!(replayed["answer"], "respuesta_nueva");
    let _ = fs::remove_dir_all(root);
}

#[test]
fn cached_error_rows_stay_a_plain_cache_miss() {
    let _guard = BENCH_TEST_MUTEX.lock().unwrap();
    let root = temp_dir("cache_identity_error_row");
    let cache_dir = root.join("caches/llm");
    fs::create_dir_all(&cache_dir).unwrap();
    let request = cache_identity_request();
    let cache_key = "cache_identity_error_row";
    let path = cache_dir.join(format!("{cache_key}.json"));

    read_or_run_cache_identity(
        &cache_dir,
        cache_key,
        &request,
        Some(&cache_identity_command("respuesta")),
    )
    .unwrap();
    let mut document = read_json(&path).unwrap();
    document["error"] = json!("command failed");
    write_json(&path, &document).unwrap();

    let err = read_or_run_cache_identity(&cache_dir, cache_key, &request, None).unwrap_err();
    assert_eq!(err.message(), CACHE_IDENTITY_MISS_MESSAGE);

    let (rerun, cache_hit, _) = read_or_run_cache_identity(
        &cache_dir,
        cache_key,
        &request,
        Some(&cache_identity_command("respuesta_nueva")),
    )
    .unwrap();
    assert!(!cache_hit);
    assert_eq!(rerun["answer"], "respuesta_nueva");
    let _ = fs::remove_dir_all(root);
}

/// The cache namespace of the removed selective official-reader prompt fork. Answers cached under
/// it were produced by a different prompt protocol and must never replay as uniform answers.
const REMOVED_SELECTIVE_READER_PROMPT_VERSION: &str = "reader-v6-selective-negative-authority";

/// Product-shaped multilingual packed context. No benchmark entity, answer, or question ID.
fn uniform_reader_context() -> BenchPackedContextRow {
    let support = AnswerSupportContract {
        state: finch_memory::AnswerSupportState::Supported,
        source_claim_ids: Vec::new(),
        source_span_ids: vec!["span_1".to_string()],
        slots: Vec::new(),
    };
    BenchPackedContextRow {
        benchmark: BenchmarkKind::Memora.as_str().to_string(),
        case_id: "caso_uniforme".to_string(),
        mode: "hybrid".to_string(),
        budget_tokens: 256,
        question: "¿Quién revisa ahora el inventario?".to_string(),
        question_time_ms: Some(30),
        context: CompiledMemoryContext {
            body: "### Memory span_1\n倉庫の担当責任者は山田です。".to_string(),
            estimated_tokens: 8,
            budget: 256,
            included: vec![finch_memory::ContextItem {
                id: "span_1".to_string(),
                kind: "span".to_string(),
                estimated_tokens: 8,
                slot_ids: Vec::new(),
                source_text: Some("倉庫の担当責任者は山田です。".to_string()),
            }],
            truncated: false,
            support: support.clone(),
            rule_outcomes: Vec::new(),
        },
        support,
        slot_rankings: None,
    }
}

#[test]
fn reader_cache_keys_leave_the_removed_selective_prompt_namespace() {
    let _guard = BENCH_TEST_MUTEX.lock().unwrap();
    let root = temp_dir("reader_prompt_namespace");
    let cache_dir = root.join("caches/llm");
    fs::create_dir_all(&cache_dir).unwrap();
    let context = uniform_reader_context();
    let request = reader_request(&context);
    let request_hash = value_hash(&request);
    let cache_key = reader_cache_key(&context, request_hash);

    assert_ne!(
        READER_PROMPT_VERSION, REMOVED_SELECTIVE_READER_PROMPT_VERSION,
        "the uniform prompt needs its own cache protocol version"
    );
    assert!(cache_key.starts_with(READER_PROMPT_VERSION));
    assert!(!cache_key.starts_with(REMOVED_SELECTIVE_READER_PROMPT_VERSION));

    // An answer the removed fork cached lives under a different key, so it is a plain miss.
    let selective_key = cache_key.replacen(
        READER_PROMPT_VERSION,
        REMOVED_SELECTIVE_READER_PROMPT_VERSION,
        1,
    );
    assert_ne!(selective_key, cache_key);
    let selective_document = json!({
        "cache_key": selective_key,
        "purpose": "reader",
        "prompt_version": REMOVED_SELECTIVE_READER_PROMPT_VERSION,
        "request_hash": format!("{request_hash:016x}"),
        "request": request,
        "response": {"answer": "respuesta del protocolo retirado"},
    });
    write_json(
        &cache_dir.join(format!("{selective_key}.json")),
        &selective_document,
    )
    .unwrap();
    let err = read_or_run_reader(&cache_dir, &cache_key, &request, None).unwrap_err();
    assert_eq!(
        err.message(),
        "reader cache miss; pass --reader-command to fill cache"
    );

    // Renaming that document into the uniform namespace still fails the cache identity check.
    let mut renamed = selective_document;
    renamed["cache_key"] = json!(cache_key);
    write_json(&cache_dir.join(format!("{cache_key}.json")), &renamed).unwrap();
    let err = read_or_run_reader(&cache_dir, &cache_key, &request, None).unwrap_err();
    assert!(
        err.message().contains("cache identity mismatch"),
        "unexpected error: {err}"
    );
    assert!(!err.message().contains("respuesta del protocolo retirado"));
    let _ = fs::remove_dir_all(root);
}
