use super::*;
use crate::runner::SessionLexicalIndex;
use finch_types::CollectionOptions;

fn synthetic_event(event_id: &str, session_id: &str, text: &str) -> BenchEvent {
    BenchEvent {
        event_id: event_id.to_string(),
        session_id: session_id.to_string(),
        actor: "user".to_string(),
        text: text.to_string(),
        event_time_ms: Some(1),
        metadata: Value::Null,
    }
}

fn synthetic_case(events: Vec<BenchEvent>) -> BenchCase {
    BenchCase {
        benchmark: BenchmarkKind::LongMemEval.as_str().to_string(),
        case_id: "hybrid-source-case".to_string(),
        memory_stream_id: "hybrid-source-case".to_string(),
        checkpoint_sequence: 0,
        task_type: "multi-session".to_string(),
        question: "kestrel failover".to_string(),
        answer: None,
        question_time_ms: Some(10),
        events,
        gold_event_ids: Vec::new(),
        required_exact_tokens: Vec::new(),
        positive_evidence_terms: Vec::new(),
        negative_evidence_terms: Vec::new(),
        eval_questions: Vec::new(),
        metadata: Value::Null,
    }
}

fn dummy_ingest(case: &BenchCase) -> IngestCaseOutput {
    let mut span_ids_by_event_id = BTreeMap::new();
    for event in &case.events {
        span_ids_by_event_id.insert(
            event.event_id.clone(),
            vec![format!("span_{}", event.event_id)],
        );
    }
    IngestCaseOutput {
        span_ids_by_event_id,
    }
}

fn ranked_session_ids(index: &SessionLexicalIndex, query: &str, max_df_ratio: f32) -> Vec<String> {
    index
        .search(query, 10, max_df_ratio)
        .into_iter()
        .map(|(ordinal, _)| index.sources[ordinal as usize].session_id.clone())
        .collect()
}

fn longmemeval_two_session_json() -> &'static str {
    r#"[{
        "question_id":"q_kestrel",
        "question_type":"multi-session",
        "question":"kestrel failover",
        "answer":"runbook",
        "question_date":"2025-01-02",
        "haystack_session_ids":["s_noise","s_kestrel"],
        "haystack_dates":["2025-01-01","2025-01-01"],
        "haystack_sessions":[
            [{"role":"user","content":"Quarterly finance summary. Revenue grew while the deployment budget stayed flat.","has_answer":false}],
            [{"role":"user","content":"Kestrel deployment runbook. The kestrel rollout freezes traffic during failover.","has_answer":true}]
        ],
        "answer_session_ids":["s_kestrel"]
    }]"#
}

fn lme_config(root: &Path, hybrid_source: bool, budgets: Vec<usize>) -> BenchmarkRunConfig {
    BenchmarkRunConfig {
        benchmark: BenchmarkKind::LongMemEval,
        input_path: root.join("lme.json"),
        work_dir: root.join("work"),
        output_path: root.join("retrieval_rows.jsonl"),
        budgets,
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
        hybrid_source,
        limit: None,
    }
}

#[test]
fn bm25_ranks_exact_term_matches_first() {
    let case = synthetic_case(vec![
        synthetic_event(
            "e_alpha",
            "doc_alpha",
            "Kestrel deployment runbook. The kestrel rollout freezes traffic during failover.",
        ),
        synthetic_event(
            "e_beta",
            "doc_beta",
            "Quarterly finance summary. Revenue grew while the deployment budget stayed flat.",
        ),
        synthetic_event(
            "e_gamma",
            "doc_gamma",
            "Weekly team notes. The team discussed hiring, onboarding, and the offsite.",
        ),
        synthetic_event("e_empty", "doc_empty", ""),
    ]);
    let index = SessionLexicalIndex::build(&case, &dummy_ingest(&case));
    assert_eq!(index.sources.len(), 4);
    assert_eq!(index.sources[3].doc_len, 0);

    let hits = ranked_session_ids(&index, "kestrel failover", 1.0);
    assert_eq!(hits[0], "doc_alpha");

    let hits = ranked_session_ids(&index, "finance revenue budget", 1.0);
    assert_eq!(hits[0], "doc_beta");
}

#[test]
fn bm25_skips_terms_above_max_df_ratio() {
    let case = synthetic_case(vec![
        synthetic_event(
            "e_alpha",
            "doc_alpha",
            "Kestrel deployment runbook. The kestrel rollout freezes traffic during failover.",
        ),
        synthetic_event(
            "e_beta",
            "doc_beta",
            "Quarterly finance summary. Revenue grew while the deployment budget stayed flat.",
        ),
        synthetic_event(
            "e_gamma",
            "doc_gamma",
            "Weekly team notes. The team discussed hiring, onboarding, and the offsite.",
        ),
    ]);
    let index = SessionLexicalIndex::build(&case, &dummy_ingest(&case));
    let hits = index.search("the", 10, 0.5);
    assert!(hits.is_empty());
}

#[test]
fn session_registry_follows_first_appearance_and_event_order() {
    let _guard = BENCH_TEST_MUTEX.lock().unwrap();
    let root = temp_dir("hybrid_source_registry");
    let case = synthetic_case(vec![
        synthetic_event("e1", "s1", "alpha first turn in session one"),
        synthetic_event("e2", "s2", "beta only turn in session two"),
        synthetic_event("e3", "s1", "alpha later turn still session one"),
    ]);
    let config = lme_config(&root, false, vec![64]);
    let embeddings = EmbeddingLookup::load(&config).unwrap();
    let store = MemoryStore::create(
        &root.join("store"),
        embeddings.dim,
        CollectionOptions::default(),
    )
    .unwrap();
    let ingest = ingest_case(&store, &case, &embeddings).unwrap();
    let index = SessionLexicalIndex::build(&case, &ingest);

    assert_eq!(
        index
            .sources
            .iter()
            .map(|source| source.session_id.as_str())
            .collect::<Vec<_>>(),
        vec!["s1", "s2"]
    );
    let s1_expected = ingest
        .span_ids_by_event_id
        .get("e1")
        .into_iter()
        .flatten()
        .chain(ingest.span_ids_by_event_id.get("e3").into_iter().flatten())
        .cloned()
        .collect::<Vec<_>>();
    let s2_expected = ingest
        .span_ids_by_event_id
        .get("e2")
        .cloned()
        .unwrap_or_default();
    assert!(!s1_expected.is_empty());
    assert!(!s2_expected.is_empty());
    assert_eq!(index.sources[0].span_ids, s1_expected);
    assert_eq!(index.sources[1].span_ids, s2_expected);
    for (position, span_id) in s1_expected.iter().enumerate() {
        assert_eq!(index.session_by_span_id.get(span_id), Some(&(0, position)));
    }
    for (position, span_id) in s2_expected.iter().enumerate() {
        assert_eq!(index.session_by_span_id.get(span_id), Some(&(1, position)));
    }
    let _ = fs::remove_dir_all(root);
}

#[test]
fn hybrid_source_mode_retrieves_lexical_session_span() {
    let _guard = BENCH_TEST_MUTEX.lock().unwrap();
    let root = temp_dir("hybrid_source_on");
    fs::write(root.join("lme.json"), longmemeval_two_session_json()).unwrap();
    let run_dir = root.join("run");
    run_benchmark_artifact_dir(&lme_config(&root, true, vec![256]), &run_dir).unwrap();

    let rows = fs::read_to_string(run_dir.join("retrieval/retrieval_rows.jsonl")).unwrap();
    let row_lines = rows.lines().collect::<Vec<_>>();
    assert!(row_lines
        .iter()
        .any(|row| row.contains(r#""mode":"hybrid_source""#)));
    assert!(row_lines
        .iter()
        .any(|row| row.contains(r#""mode":"vector""#)));
    assert!(row_lines
        .iter()
        .any(|row| row.contains(r#""mode":"keyword""#)));
    assert!(row_lines
        .iter()
        .any(|row| row.contains(r#""mode":"hybrid""#)));
    assert_eq!(row_lines.len(), 4);

    let contexts = fs::read_to_string(run_dir.join("packing/packed_contexts.jsonl")).unwrap();
    let hybrid_source_context = contexts
        .lines()
        .map(|line| serde_json::from_str::<Value>(line).unwrap())
        .find(|row| row["mode"] == "hybrid_source")
        .unwrap();
    let body = hybrid_source_context["context"]["body"]
        .as_str()
        .unwrap()
        .to_lowercase();
    assert!(body.contains("kestrel"));
    let _ = fs::remove_dir_all(root);
}

#[test]
fn hybrid_source_off_does_not_emit_mode_or_change_row_count() {
    let _guard = BENCH_TEST_MUTEX.lock().unwrap();
    let root = temp_dir("hybrid_source_off");
    fs::write(root.join("lme.json"), longmemeval_two_session_json()).unwrap();
    let out = root.join("retrieval_rows.jsonl");
    let budgets = vec![64, 128];
    run_benchmark_jsonl(&lme_config(&root, false, budgets.clone())).unwrap();

    let rows = fs::read_to_string(&out).unwrap();
    let row_lines = rows.lines().collect::<Vec<_>>();
    assert!(row_lines
        .iter()
        .all(|row| !row.contains(r#""mode":"hybrid_source""#)));
    assert_eq!(row_lines.len(), 3 * budgets.len());
    assert!(row_lines
        .iter()
        .any(|row| row.contains(r#""mode":"vector""#)));
    assert!(row_lines
        .iter()
        .any(|row| row.contains(r#""mode":"keyword""#)));
    assert!(row_lines
        .iter()
        .any(|row| row.contains(r#""mode":"hybrid""#)));
    let _ = fs::remove_dir_all(root);
}
