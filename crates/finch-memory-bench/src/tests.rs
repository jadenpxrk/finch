use super::*;
use crate::runner::{
    apply_extractor, canonical_slot_part, extractor_request, ingest_case, local_task_type,
    rerank_request, run_bench_case_output, validate_write_policy,
};
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Mutex;

static BENCH_TEST_MUTEX: Mutex<()> = Mutex::new(());

fn temp_dir(name: &str) -> PathBuf {
    static COUNTER: AtomicU64 = AtomicU64::new(0);
    let n = COUNTER.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!(
        "finch_memory_bench_{name}_{}_{}",
        std::process::id(),
        n
    ));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    dir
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
fn meme_local_rows_do_not_carry_task_labels() {
    let mut case = BenchCase {
        benchmark: "meme".to_string(),
        case_id: "case".to_string(),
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
fn meme_loader_maps_episode_questions_and_metadata() {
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
    assert_eq!(cases[0].task_type, "Ex");
    assert_eq!(cases[0].answer.as_deref(), Some("alpha"));
    assert_eq!(cases[0].events.len(), 1);
    assert!(cases[0].gold_event_ids.is_empty());
    assert_eq!(cases[1].task_type, "Cas");
    assert_eq!(cases[1].answer.as_deref(), Some("comet-42"));
    assert_eq!(cases[1].events.len(), 2);
    assert_eq!(cases[1].gold_event_ids, vec!["episode_7:s1:0".to_string()]);
    assert!(cases[1].required_exact_tokens.is_empty());
    assert!(cases[1].positive_evidence_terms.is_empty());
    assert!(cases[1].metadata.is_null());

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
        extractor_command: None,
        extractor_cache_dir: None,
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
        extractor_command: None,
        extractor_cache_dir: None,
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
        write_policy: "raw-only".to_string(),
        rerank_command: None,
        rerank_cache_dir: None,
        extractor_command: None,
        extractor_cache_dir: None,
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
        write_policy: "raw-only".to_string(),
        rerank_command: Some(r#"cat >/dev/null; printf '{"ordered_ids":[]}'"#.to_string()),
        rerank_cache_dir: Some(root.join("caches").join("llm")),
        extractor_command: None,
        extractor_cache_dir: None,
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
                write_policy: "raw-only".to_string(),
                rerank_command: None,
                rerank_cache_dir: None,
                extractor_command: Some(r#"cat >/dev/null; printf '{"claims":[{"id":"claim:extracted/alpha","text":"Extracted project Codex alpha","subject":"user","predicate":"remembered_project","object_value":"Codex alpha","claim_kind":"fact","polarity":"affirmative","source_event_ids":["1:0"],"confidence":1.0},{"text":"Duplicate project Codex alpha","subject":"user","predicate":"remembered_project","object_value":"Codex alpha","claim_kind":"fact","polarity":"affirmative","source_event_ids":["1:0"],"confidence":1.0},{"text":"Duplicate project Codex alpha","subject":"user","predicate":"remembered_project","object_value":"Codex alpha","claim_kind":"fact","polarity":"affirmative","source_event_ids":["1:0"],"confidence":1.0},{"id":"claim-user-offers-discount-for-multiple-jars-and-referrals-when-orders-include-seasonal-bundles-and-repeat-customers-after-launch","text":"Extracted project Codex long id","subject":"user","predicate":"remembered_project","object_value":"Codex long id","claim_kind":"fact","polarity":"affirmative","source_event_ids":["1:0"],"confidence":1.0},{"id":"claim_unanchored","text":"Unanchored project Codex beta","subject":"user","predicate":"remembered_project","object_value":"Codex beta","claim_kind":"fact","polarity":"affirmative","source_event_ids":["made-up-event"],"confidence":1.0}],"rules":[],"corrections":[{"id":"correction:external/id","operation":"forget","target_type":"claim","target_ids":["missing:external/id"],"effective_at_ms":1750000000000}]}'"#.to_string()),
                extractor_cache_dir: None,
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
    assert!(extractions.contains(r#""drop_reason":"duplicate_record_id""#));
    assert!(extractions.contains(r#""unknown_event_id":"made-up-event""#));
    assert!(extractions.contains(r#""leakage_fields_used":false"#));
    let contexts = fs::read_to_string(run_dir.join("packing/packed_contexts.jsonl")).unwrap();
    let context_row: Value = serde_json::from_str(contexts.lines().next().unwrap()).unwrap();
    let body = context_row["context"]["body"].as_str().unwrap();
    assert!(extractions.contains(r#""generated_record_id":"claim_extracted_alpha""#));
    assert!(extractions.contains(r#""generated_record_id":"correction_external_id""#));
    let long_id_row = extractions
        .lines()
        .map(|line| serde_json::from_str::<Value>(line).unwrap())
        .find(|row| {
            row["generated_record_id"]
                .as_str()
                .is_some_and(|id| id.starts_with("claim_user_offers_discount"))
        })
        .unwrap();
    assert!(long_id_row["generated_record_id"].as_str().unwrap().len() <= 64);
    let long_id = long_id_row["generated_record_id"].as_str().unwrap();
    assert!(body.contains(&format!("### CurrentState {long_id}")));
    assert!(body.contains("Extracted project Codex long id"));
    assert!(!body.contains("claim_unanchored"));
    assert!(body.contains(r#"subject: Some("user")"#));
    assert!(body.contains(r#"predicate: Some("remembered_project")"#));
    assert!(body.contains(r#"object: Some("Codex long id")"#));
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
        write_policy: "raw-only".to_string(),
        rerank_command: None,
        rerank_cache_dir: None,
        extractor_command: Some(r#"cat >/dev/null; printf '{"claims":[{"id":"claim_project","text":"Project Codex alpha is active.","subject":"project","predicate":"status","object_value":"active","claim_kind":"fact","polarity":"affirmative","source_event_ids":["event_1"],"confidence":1.0}],"rules":[],"corrections":[]}'"#.to_string()),
        extractor_cache_dir: Some(cache_dir),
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
fn extractor_rules_are_written_to_memory_rule_store() {
    let _guard = BENCH_TEST_MUTEX.lock().unwrap();
    let root = temp_dir("extractor_rule_store_write");
    let cache_dir = root.join("caches").join("extractor");
    fs::create_dir_all(&cache_dir).unwrap();
    let store_dir = root.join("store");

    let config = BenchmarkRunConfig {
        benchmark: BenchmarkKind::Memora,
        input_path: root.join("ignored"),
        work_dir: store_dir.clone(),
        output_path: root.join("ignored.jsonl"),
        budgets: vec![128],
        k: 5,
        scan_limit: 32,
        embedding_dim: 3,
        embedding_cache_path: None,
        write_policy: "raw-only".to_string(),
        rerank_command: None,
        rerank_cache_dir: None,
        extractor_command: Some(r#"cat >/dev/null; printf '{\"claims\":[{\"id\":\"claim_owner\",\"text\":\"The project owner is Dana.\",\"subject\":\"project\",\"predicate\":\"Owner\",\"object_value\":\"Dana\",\"claim_kind\":\"fact\",\"polarity\":\"affirmative\",\"source_event_ids\":[\"1:0\"],\"confidence\":1.0}],\"rules\":[{\"id\":\"rule_owner_reviewer\",\"trigger_subject\":\" project \",\"trigger_predicate\":\" owner \",\"target_subject\":\"project\",\"target_predicate\":\"reviewer\",\"action\":\"derive_value\",\"value_template\":\"{value}\",\"source_event_ids\":[\"1:0\"],\"valid_from_ms\":0,\"confidence\":1.0}],\"corrections\":[]}'\"#.to_string()),
        extractor_cache_dir: Some(cache_dir),
        limit: None,
    };
    let embeddings = EmbeddingLookup::load(&config).unwrap();
    let event = BenchEvent {
        event_id: "1:0".to_string(),
        session_id: "s1".to_string(),
        actor: "user".to_string(),
        text: "The project owner is Dana.\nThe reviewer follows owner.".to_string(),
        event_time_ms: Some(10),
        metadata: Value::Null,
    };
    let case = BenchCase {
        benchmark: BenchmarkKind::Memora.as_str().to_string(),
        case_id: "case-rule-store".to_string(),
        task_type: "remembering".to_string(),
        question: "Who is the reviewer?".to_string(),
        answer: None,
        question_time_ms: Some(20),
        events: vec![event],
        gold_event_ids: Vec::new(),
        required_exact_tokens: Vec::new(),
        positive_evidence_terms: Vec::new(),
        negative_evidence_terms: Vec::new(),
        eval_questions: Vec::new(),
        metadata: Value::Null,
    };
    let store = MemoryStore::create(
        &store_dir.join(safe_id(&case.case_id)),
        3,
        CollectionOptions::default(),
    )
    .unwrap();
    let ingest = ingest_case(&store, &case, &embeddings).unwrap();
    let rows = apply_extractor(&store, &case, &config, &ingest).unwrap();

    let had_rule_row = rows
        .iter()
        .any(|row| row["generated_record_type"] == "rule");
    assert!(had_rule_row);

    let expected_span_ids = ingest
        .span_ids_by_event_id
        .get("1:0")
        .cloned()
        .unwrap_or_default();
    let rules = store
        .rules_for_trigger_slot(
            &crate::util::scope_for_case(&case),
            " project ",
            " owner ",
            10,
            None,
        )
        .unwrap();
    assert_eq!(rules.len(), 1);
    assert_eq!(rules[0].id, format!("rule_owner_reviewer"));
    assert_eq!(rules[0].action, RuleAction::DeriveValue);
    assert_eq!(rules[0].trigger_subject_key, "project");
    assert_eq!(rules[0].trigger_predicate_key, "owner");
    let expected_episode = format!("ep_{}", crate::safe_id("1:0"));
    assert_eq!(rules[0].source_span_ids, expected_span_ids);
    assert!(rules[0].source_episode_ids.contains(&expected_episode));

    let _ = std::fs::remove_dir_all(root);
}

#[test]
fn extractor_drops_claims_and_rules_without_source_events() {
    let _guard = BENCH_TEST_MUTEX.lock().unwrap();
    let root = temp_dir("extractor_empty_source_events");
    let cache_dir = root.join("caches").join("extractor");
    fs::create_dir_all(&cache_dir).unwrap();
    let store_dir = root.join("store");

    let config = BenchmarkRunConfig {
        benchmark: BenchmarkKind::Memora,
        input_path: root.join("ignored"),
        work_dir: store_dir.clone(),
        output_path: root.join("ignored.jsonl"),
        budgets: vec![128],
        k: 5,
        scan_limit: 32,
        embedding_dim: 3,
        embedding_cache_path: None,
        write_policy: "raw-only".to_string(),
        rerank_command: None,
        rerank_cache_dir: None,
        extractor_command: Some(r#"cat >/dev/null; printf '{"claims":[{"id":"claim_without_source","text":"The project owner is Dana.","subject":"project","predicate":"owner","object_value":"Dana","claim_kind":"fact","polarity":"affirmative","derived":false,"source_event_ids":[],"valid_from_ms":10,"valid_to_ms":null,"confidence":1.0}],"rules":[{"id":"rule_without_source","trigger_subject":"project","trigger_predicate":"owner","target_subject":"project","target_predicate":"reviewer","action":"derive_value","value_template":"{value}","value":null,"source_event_ids":[],"valid_from_ms":0,"confidence":1.0}],"corrections":[]}'"#.to_string()),
        extractor_cache_dir: Some(cache_dir),
        limit: None,
    };
    let embeddings = EmbeddingLookup::load(&config).unwrap();
    let case = BenchCase {
        benchmark: BenchmarkKind::Memora.as_str().to_string(),
        case_id: "case-empty-source".to_string(),
        task_type: "remembering".to_string(),
        question: "Who owns the project?".to_string(),
        answer: None,
        question_time_ms: Some(20),
        events: vec![BenchEvent {
            event_id: "1:0".to_string(),
            session_id: "s1".to_string(),
            actor: "user".to_string(),
            text: "The project owner is Dana.".to_string(),
            event_time_ms: Some(10),
            metadata: Value::Null,
        }],
        gold_event_ids: Vec::new(),
        required_exact_tokens: Vec::new(),
        positive_evidence_terms: Vec::new(),
        negative_evidence_terms: Vec::new(),
        eval_questions: Vec::new(),
        metadata: Value::Null,
    };
    let store = MemoryStore::create(
        &store_dir.join(safe_id(&case.case_id)),
        3,
        CollectionOptions::default(),
    )
    .unwrap();
    let ingest = ingest_case(&store, &case, &embeddings).unwrap();
    let rows = apply_extractor(&store, &case, &config, &ingest).unwrap();

    assert!(rows.iter().any(|row| {
        row["generated_record_type"] == "dropped_claim"
            && row["drop_reason"] == "empty_source_event_ids"
    }));
    assert!(rows.iter().any(|row| {
        row["generated_record_type"] == "dropped_rule"
            && row["drop_reason"] == "missing_source_event_ids"
    }));
    assert!(store
        .scan_claims(&crate::util::scope_for_case(&case), 10, None)
        .unwrap()
        .is_empty());
    assert!(store
        .scan_rules(&crate::util::scope_for_case(&case), 10, None)
        .unwrap()
        .is_empty());

    let _ = std::fs::remove_dir_all(root);
}

#[test]
fn canonical_slot_normalizes_exact_subject_predicate_variants() {
    assert_eq!(canonical_slot_part("Owner"), "owner");
    assert_eq!(canonical_slot_part(" owner "), "owner");
    assert_eq!(canonical_slot_part("project---owner"), "project owner");
    assert_eq!(canonical_slot_part("project \t owner"), "project owner");

    assert_eq!(
        finch_memory::CanonicalSlot::new("Project Alpha", " owner ").predicate_key,
        finch_memory::CanonicalSlot::new("project alpha", "Owner").predicate_key
    );
}

#[test]
fn canonical_slot_keeps_unrelated_slots_separate() {
    assert_ne!(
        finch_memory::CanonicalSlot::new("Project Alpha", "owner"),
        finch_memory::CanonicalSlot::new("Project Alpha", "reviewer")
    );
    assert_ne!(
        finch_memory::CanonicalSlot::new("Project Alpha", "owner"),
        finch_memory::CanonicalSlot::new("Project Beta", "owner")
    );
}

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
            extractor_command: Some(r#"cat >/dev/null; printf '{"claims":[{"id":"claim_source_status","text":"The source project status is green.","subject":"source_project","predicate":"status","object_value":"green","claim_kind":"fact","polarity":"affirmative","derived":false,"source_event_ids":["1:2"],"confidence":1.0}],"rules":[{"id":"rule_status_mirror","trigger_subject":"source_project","trigger_predicate":"status","target_subject":"mirror_project","target_predicate":"status","action":"derive_value","value_template":"{value}","source_event_ids":["1:0"],"valid_from_ms":0,"confidence":1.0},{"id":"rule_status_downstream","trigger_subject":"mirror_project","trigger_predicate":"status","target_subject":"downstream_project","target_predicate":"status","action":"derive_value","value_template":"{value}","source_event_ids":["1:1"],"valid_from_ms":0,"confidence":1.0}],"corrections":[]}'"#.to_string()),
            extractor_cache_dir: None,
            limit: None,
        },
        &run_dir,
    )
    .unwrap();

    let extractions = fs::read_to_string(run_dir.join("ingest/extractions.jsonl")).unwrap();
    assert!(extractions.contains(r#""generated_record_type":"derived_claim""#));
    assert!(extractions.contains(r#""rule_id":"rule_status_mirror""#));
    assert!(extractions.contains(r#""rule_id":"rule_status_downstream""#));
    assert!(extractions.contains(r#""rule_hop":2"#));
    assert!(extractions.contains(r#""leakage_fields_used":false"#));
    let contexts = fs::read_to_string(run_dir.join("packing/packed_contexts.jsonl")).unwrap();
    let context_row: Value = serde_json::from_str(contexts.lines().next().unwrap()).unwrap();
    let body = context_row["context"]["body"].as_str().unwrap();
    assert!(body.contains("### DerivedState derived_"));
    assert!(body.contains(r#"subject: Some("mirror_project")"#));
    assert!(body.contains(r#"subject: Some("downstream_project")"#));
    assert!(body.contains(r#"predicate: Some("status")"#));
    assert!(body.contains(r#"object: Some("green")"#));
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
            extractor_command: Some(r#"cat >/dev/null; printf '{"claims":[{"id":"claim_old_reviewer","text":"Eli reviews the project for now.","subject":"project","predicate":"Reviewer","object_value":"Eli","claim_kind":"fact","polarity":"affirmative","derived":false,"source_event_ids":["1:1"],"valid_from_ms":10,"confidence":1.0},{"id":"claim_project_owner","text":"The project owner is Dana.","subject":"project","predicate":"Owner","object_value":"Dana","claim_kind":"fact","polarity":"affirmative","derived":false,"source_event_ids":["1:2"],"valid_from_ms":20,"confidence":1.0}],"rules":[{"id":"rule_reviewer_follows_owner","trigger_subject":" project ","trigger_predicate":" owner ","target_subject":"project","target_predicate":"reviewer","action":"derive_value","value_template":"{value}","source_event_ids":["1:0"],"valid_from_ms":0,"confidence":1.0},{"id":"rule_reviewer_needs_reconfirm","trigger_subject":"project","trigger_predicate":"owner","target_subject":"project","target_predicate":"reviewer","action":"mark_unsupported","value_template":null,"value":null,"source_event_ids":["1:0"],"valid_from_ms":0,"confidence":1.0},{"id":"rule_unknown_source","trigger_subject":"project","trigger_predicate":"owner","target_subject":"project","target_predicate":"approver","action":"derive_value","value_template":"{value}","source_event_ids":["missing-event"],"valid_from_ms":0,"confidence":1.0}],"corrections":[]}'"#.to_string()),
            extractor_cache_dir: None,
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
    assert!(extractions.contains(r#""rule_id":"rule_reviewer_follows_owner""#));
    let contexts = fs::read_to_string(run_dir.join("packing/packed_contexts.jsonl")).unwrap();
    let context_row: Value = serde_json::from_str(contexts.lines().next().unwrap()).unwrap();
    let body = context_row["context"]["body"].as_str().unwrap();
    assert!(body.contains("### DerivedState derived_"));
    assert!(!body.contains("### UnsupportedState"));
    assert!(body.contains(r#"predicate: Some("reviewer")"#));
    assert!(body.contains(r#"object: Some("Dana")"#));
    assert!(!body.contains(r#"object: Some("Eli")"#));
    assert!(body.contains("Eli reviews the project for now."));
    let _ = fs::remove_dir_all(root);
}

#[test]
fn extractor_rule_resolver_falls_back_to_mark_unsupported_on_mixed_rules() {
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
            extractor_command: Some(r#"cat >/dev/null; printf '{"claims":[{"id":"claim_reviewer","text":"The project reviewer is noted.","subject":"project","predicate":"reviewer","claim_kind":"fact","polarity":"affirmative","derived":false,"source_event_ids":["1:2"],"confidence":1.0},{"id":"claim_approver","text":"The approver is Eli.","subject":"project","predicate":"approver","object_value":"Eli","claim_kind":"fact","polarity":"affirmative","derived":false,"source_event_ids":["1:3"],"confidence":1.0}],"rules":[{"id":"rule_derive_no_value","trigger_subject":" project ","trigger_predicate":" reviewer ","target_subject":"project","target_predicate":"approver","action":"derive_value","value_template":"{value}","source_event_ids":["1:0"],"valid_from_ms":0,"confidence":1.0},{"id":"rule_mark_unsupported","trigger_subject":"project","trigger_predicate":"reviewer","target_subject":"project","target_predicate":"approver","action":"mark_unsupported","value_template":null,"value":null,"source_event_ids":["1:0"],"valid_from_ms":0,"confidence":1.0}],"corrections":[]}'"#.to_string()),
            extractor_cache_dir: None,
            limit: None,
        },
        &run_dir,
    )
    .unwrap();

    let extractions = fs::read_to_string(run_dir.join("ingest/extractions.jsonl")).unwrap();
    assert!(extractions.contains(r#""generated_record_type":"derived_claim""#));
    assert!(extractions.contains(r#""rule_id":"rule_mark_unsupported""#));
    assert!(!extractions.contains(r#""rule_id":"rule_derive_no_value""#));

    let contexts = fs::read_to_string(run_dir.join("packing/packed_contexts.jsonl")).unwrap();
    let context_row: Value = serde_json::from_str(contexts.lines().next().unwrap()).unwrap();
    let body = context_row["context"]["body"].as_str().unwrap();
    assert!(body.contains("### UnsupportedState derived_"));
    assert!(body.contains(r#"predicate: Some("approver")"#));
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
            extractor_command: Some(r#"cat >/dev/null; printf '{"claims":[{"id":"claim_reviewer","text":"The project reviewer is now Morgan.","subject":"project","predicate":"reviewer","object_value":"Morgan","claim_kind":"fact","polarity":"affirmative","derived":false,"source_event_ids":["1:1"],"confidence":1.0}],"rules":[{"id":"rule_mark_unsupported","trigger_subject":"project","trigger_predicate":"reviewer","target_subject":"project","target_predicate":"approver","action":"mark_unsupported","value_template":null,"value":null,"source_event_ids":["1:0"],"valid_from_ms":0,"confidence":1.0}],"corrections":[]}'"#.to_string()),
            extractor_cache_dir: None,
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
                {"turn":2,"speaker":"user","message":"Morgan handles billing for the current vendor.","share_memory":false},
                {"turn":3,"speaker":"user","message":"The payment vendor changed to Northstar Pay.","share_memory":false}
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
            extractor_command: Some(r#"cat >/dev/null; printf '{"claims":[{"id":"claim_billing_contact_old","text":"Morgan handles billing for the current vendor.","subject":"account","predicate":"Billing Contact","object_value":"Morgan","claim_kind":"fact","polarity":"affirmative","derived":false,"source_event_ids":["1:1"],"valid_from_ms":10,"confidence":1.0},{"id":"claim_payment_vendor_new","text":"The payment vendor changed to Northstar Pay.","subject":"account","predicate":"payment_vendor","object_value":"Northstar Pay","claim_kind":"fact","polarity":"affirmative","derived":false,"source_event_ids":["1:2"],"valid_from_ms":20,"confidence":1.0}],"rules":[{"id":"rule_billing_contact_depends_on_vendor","trigger_subject":"account","trigger_predicate":"payment_vendor","target_subject":"account","target_predicate":"billing_contact","action":"mark_unsupported","value_template":null,"value":null,"source_event_ids":["1:0"],"valid_from_ms":0,"confidence":1.0}],"corrections":[]}'"#.to_string()),
            extractor_cache_dir: None,
            limit: None,
        },
        &run_dir,
    )
    .unwrap();

    let extractions = fs::read_to_string(run_dir.join("ingest/extractions.jsonl")).unwrap();
    assert!(extractions.contains(r#""generated_record_type":"derived_claim""#));
    assert!(extractions.contains(r#""rule_id":"rule_billing_contact_depends_on_vendor""#));
    let contexts = fs::read_to_string(run_dir.join("packing/packed_contexts.jsonl")).unwrap();
    let context_row: Value = serde_json::from_str(contexts.lines().next().unwrap()).unwrap();
    let body = context_row["context"]["body"].as_str().unwrap();
    assert!(body.contains("### UnsupportedState derived_"));
    assert!(body.contains("no current supported value"));
    assert!(body.contains(r#"subject: Some("account")"#));
    assert!(!body.contains(r#"object: Some("Morgan")"#));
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
                {"turn":2,"speaker":"user","message":"Morgan handles billing for the current vendor.","share_memory":false},
                {"turn":3,"speaker":"user","message":"The payment vendor changed to Northstar Pay.","share_memory":false}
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
            extractor_command: Some(r#"cat >/dev/null; printf '{"claims":[{"id":"claim_billing_contact_old","text":"Morgan handles billing for the current vendor.","subject":"account","predicate":"Billing Contact","object_value":"Morgan","claim_kind":"fact","polarity":"affirmative","derived":false,"source_event_ids":["1:1"],"valid_from_ms":10,"confidence":1.0},{"id":"claim_payment_vendor_new","text":"The payment vendor changed to Northstar Pay.","subject":"account","predicate":"payment_vendor","object_value":"Northstar Pay","claim_kind":"fact","polarity":"affirmative","derived":false,"source_event_ids":["1:2"],"valid_from_ms":20,"confidence":1.0}],"rules":[{"id":"rule_billing_contact_depends_on_vendor","trigger_subject":"account","trigger_predicate":"payment_vendor","target_subject":"account","target_predicate":"vendor_dependent_slot","target_match":"any_active_slot_for_subject","action":"mark_unsupported","value_template":null,"value":null,"source_event_ids":["1:0"],"valid_from_ms":0,"confidence":1.0}],"corrections":[]}'"#.to_string()),
            extractor_cache_dir: None,
            limit: None,
        },
        &run_dir,
    )
    .unwrap();

    let contexts = fs::read_to_string(run_dir.join("packing/packed_contexts.jsonl")).unwrap();
    let context_row: Value = serde_json::from_str(contexts.lines().next().unwrap()).unwrap();
    let body = context_row["context"]["body"].as_str().unwrap();
    assert!(body.contains("### UnsupportedState derived_"));
    assert!(body.contains(r#"subject: Some("account")"#));
    assert!(body.contains("no current supported value"));
    assert!(!body.contains(r#"object: Some("Morgan")"#));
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
                {"turn":2,"speaker":"user","message":"The source project owner is Dana.","share_memory":false}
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
            extractor_command: Some(r#"cat >/dev/null; printf '{"claims":[{"id":"claim_source_owner","text":"The source project owner is Dana.","subject":"source_project","predicate":"owner","object_value":"Dana","claim_kind":"fact","polarity":"affirmative","derived":false,"source_event_ids":["1:1"],"confidence":1.0},{"id":"claim_reviewed_mirror","text":"The mirror project reviewer is Morgan.","subject":"mirror_project","predicate":"reviewer","object_value":"Morgan","claim_kind":"fact","polarity":"affirmative","derived":false,"source_event_ids":["1:1"],"confidence":1.0}],"rules":[{"id":"rule_reviewer_unsupported","trigger_subject":"source_project","trigger_predicate":"owner","target_subject":"mirror_project","target_predicate":"reviewer","action":"mark_unsupported","value_template":null,"value":null,"source_event_ids":["1:0"],"valid_from_ms":0,"confidence":1.0}],"corrections":[]}'"#.to_string()),
            extractor_cache_dir: None,
            limit: None,
        },
        &run_dir,
    )
    .unwrap();

    let extractions = fs::read_to_string(run_dir.join("ingest/extractions.jsonl")).unwrap();
    assert!(extractions.contains(r#""generated_record_type":"derived_claim""#));
    assert!(extractions.contains(r#""rule_id":"rule_reviewer_unsupported""#));
    let contexts = fs::read_to_string(run_dir.join("packing/packed_contexts.jsonl")).unwrap();
    let context_row: Value = serde_json::from_str(contexts.lines().next().unwrap()).unwrap();
    let body = context_row["context"]["body"].as_str().unwrap();
    assert!(body.contains("### UnsupportedState derived_"));
    assert!(body.contains(r#"subject: Some("mirror_project")"#));
    assert!(body.contains(r#"predicate: Some("reviewer")"#));
    assert!(body.contains("no current supported value"));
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
            extractor_command: Some(r#"cat >/dev/null; printf '{"claims":[{"id":"claim_source_status","text":"The source status is green.","subject":"source","predicate":"status","object_value":"green","claim_kind":"fact","polarity":"affirmative","derived":false,"source_event_ids":["1:1"],"valid_from_ms":10,"confidence":1.0}],"rules":[{"id":"rule_source_to_mirror","trigger_subject":"source","trigger_predicate":"status","target_subject":"mirror","target_predicate":"status","action":"derive_value","value_template":"{value}","source_event_ids":["1:0"],"valid_from_ms":0,"confidence":1.0},{"id":"rule_mirror_to_source","trigger_subject":"mirror","trigger_predicate":"status","target_subject":"source","target_predicate":"status","action":"derive_value","value_template":"{value}","source_event_ids":["1:0"],"valid_from_ms":0,"confidence":1.0}],"corrections":[]}'"#.to_string()),
            extractor_cache_dir: None,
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
    assert!(extractions.contains(r#""rule_id":"rule_source_to_mirror""#));
    assert!(!extractions.contains(r#""rule_id":"rule_mirror_to_source""#));
    let contexts = fs::read_to_string(run_dir.join("packing/packed_contexts.jsonl")).unwrap();
    let context_row: Value = serde_json::from_str(contexts.lines().next().unwrap()).unwrap();
    let body = context_row["context"]["body"].as_str().unwrap();
    assert!(body.contains("### DerivedState derived_"));
    assert!(body.contains(r#"subject: Some("mirror")"#));
    assert!(body.contains(r#"object: Some("green")"#));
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
        extractor_command: None,
        extractor_cache_dir: None,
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
            extractor_command: None,
            extractor_cache_dir: None,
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
    }

    answer_benchmark_artifact_dir(
            &run_dir,
            Some(
                r#"cat >/dev/null; printf '{"answer":"ok","citations":["missing"],"confidence":"high"}'"#,
            ),
            None,
            1,
        )
        .unwrap();
    assert!(run_dir.join("answers/reader_requests.jsonl").exists());
    assert!(run_dir.join("answers/reader_outputs.jsonl").exists());
    assert!(run_dir.join("answers/reader_metrics.json").exists());
    let answers = fs::read_to_string(run_dir.join("answers/reader_outputs.jsonl")).unwrap();
    assert_eq!(answers.lines().count(), 3);
    assert!(answers.contains(r#""cache_hit":false"#));
    assert!(answers.contains(r#""invalid_citations":["missing"]"#));
    for line in answers.lines() {
        let row: Value = serde_json::from_str(line).unwrap();
        assert!(row.get("task_type").is_none());
    }
    let citation_failures =
        fs::read_to_string(run_dir.join("failures/citation_failures.jsonl")).unwrap();
    assert!(citation_failures.contains(r#""invalid_citations":["missing"]"#));
    assert!(citation_failures.contains(r#""task_type":"remembering""#));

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
            "included":[{"id":"memory_b","kind":"span","estimated_tokens":4}],
            "truncated":false,
        }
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
            "included":[{"id":"memory_a","kind":"span","estimated_tokens":4}],
            "truncated":false,
        }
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

    answer_benchmark_artifact_dir(
        &run_dir,
        Some(
            r#"python3 -c 'import sys, json; req = json.load(sys.stdin); print(json.dumps({"answer": req["question"], "citations": [], "confidence": "high"}))'"#,
        ),
        Some("vector"),
        2,
    )
    .unwrap();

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

#[test]
fn behavior_model_requests_do_not_include_labels() {
    let case = BenchCase {
        benchmark: "memora".to_string(),
        case_id: "secret_case_id".to_string(),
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
            }],
            truncated: false,
        },
    };

    let extractor = extractor_request(&case).to_string();
    let rerank = rerank_request(&case, &[hit]).to_string();
    let reader_value = reader_request(&context);
    let reader_system = reader_value["system"].as_str().unwrap();
    assert!(reader_system.contains("Obey UnsupportedState and TombstoneState"));
    assert!(reader_system.contains("do not reveal deleted or tombstoned values as current"));
    assert!(!reader_system.to_lowercase().contains("meme"));
    assert!(!reader_system.to_lowercase().contains("benchmark"));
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
            }],
            truncated: false,
        },
    };
    let labels = BenchCase {
        benchmark: "memora".to_string(),
        case_id: "case".to_string(),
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
            "extractor_command": "python3 tools/finch_memory_openai_command.py extractor --model gpt-4.1-mini",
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
                }],
                "truncated": false,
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
        .arg(repo_root().join("tools/finch_memory_meme_official.py"))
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
        .arg(repo_root().join("tools/finch_memory_meme_official.py"))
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
        .arg(repo_root().join("tools/finch_memory_meme_official.py"))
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
    let valid = answer_benchmark_artifact_dir(
        &valid_state_rule_run,
        Some(r#"cat >/dev/null; printf '{"answer":"ok","citations":[],"confidence":"high"}'"#),
        None,
        1,
    );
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
        write_policy: "raw-only".to_string(),
        rerank_command: None,
        rerank_cache_dir: None,
        extractor_command: None,
        extractor_cache_dir: None,
        limit: None,
    })
    .unwrap();

    let rows = fs::read_to_string(out).unwrap();
    assert_eq!(rows.lines().count(), 3);
    assert!(rows.contains(r#""recall_at_k":1.0"#));
    let _ = fs::remove_dir_all(root);
}
