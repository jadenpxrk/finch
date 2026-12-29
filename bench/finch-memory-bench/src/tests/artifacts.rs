use super::*;

fn write_binary_embedding_cache(path: &Path, records: &[(&str, Vec<f32>)]) {
    let dimensions = records.first().map_or(0, |(_, vector)| vector.len());
    assert!(dimensions > 0);
    let mut vectors = Vec::new();
    let mut hashes = Vec::new();
    for (text, vector) in records {
        assert_eq!(vector.len(), dimensions);
        vectors.extend(vector.iter().flat_map(|value| value.to_le_bytes()));
        hashes.extend(
            u64::from_str_radix(&text_hash(text), 16)
                .unwrap()
                .to_le_bytes(),
        );
    }
    fs::write(path, vectors).unwrap();
    fs::write(embedding_cache_sidecar_path(path, ".hashes"), hashes).unwrap();
    fs::write(
        embedding_cache_sidecar_path(path, ".meta.json"),
        serde_json::to_vec(&json!({
            "format": "finch-embedding-f32le-v1",
            "model": "text-embedding-3-large",
            "dimensions": dimensions
        }))
        .unwrap(),
    )
    .unwrap();
}

#[test]
fn enterpriserag_embedding_cache_is_looked_up_from_disk() {
    let root = temp_dir("enterpriserag_disk_embeddings");
    let cache = root.join("embeddings.jsonl");
    let text = "Project Finch launches Friday.";
    fs::write(
        &cache,
        format!(
            "{}\n",
            json!({"text_hash": text_hash(text), "vector": [0.1, 0.2, 0.3]})
        ),
    )
    .unwrap();
    let lookup = EmbeddingLookup::load(&BenchmarkRunConfig {
        benchmark: BenchmarkKind::EnterpriseRag,
        input_path: root.join("dataset"),
        work_dir: root.join("work"),
        output_path: root.join("rows.jsonl"),
        budgets: vec![512],
        k: 5,
        scan_limit: 32,
        embedding_dim: 32,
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

    assert_eq!(lookup.dim, 3);
    assert_eq!(lookup.embed(text).unwrap(), vec![0.1, 0.2, 0.3]);
    assert!(lookup
        .embed("missing")
        .unwrap_err()
        .message()
        .contains("missing embedding"));
    let _ = fs::remove_dir_all(root);
}

#[test]
fn enterpriserag_binary_embedding_cache_is_looked_up_from_disk() {
    let root = temp_dir("enterpriserag_binary_embeddings");
    let cache = root.join("embeddings.f32");
    let text = "Project Finch launches Friday.";
    let vector = [0.1_f32, 0.2, 0.3];
    let vector_bytes: Vec<u8> = vector
        .iter()
        .flat_map(|value| value.to_le_bytes())
        .collect();
    fs::write(&cache, vector_bytes).unwrap();
    fs::write(
        embedding_cache_sidecar_path(&cache, ".hashes"),
        u64::from_str_radix(&text_hash(text), 16)
            .unwrap()
            .to_le_bytes(),
    )
    .unwrap();
    fs::write(
        embedding_cache_sidecar_path(&cache, ".meta.json"),
        serde_json::to_vec(&json!({
            "format": "finch-embedding-f32le-v1",
            "model": "text-embedding-3-large",
            "dimensions": 3
        }))
        .unwrap(),
    )
    .unwrap();

    let lookup = EmbeddingLookup::load(&BenchmarkRunConfig {
        benchmark: BenchmarkKind::EnterpriseRag,
        input_path: root.join("dataset"),
        work_dir: root.join("work"),
        output_path: root.join("rows.jsonl"),
        budgets: vec![512],
        k: 5,
        scan_limit: 32,
        embedding_dim: 32,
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

    assert_eq!(lookup.dim, 3);
    assert_eq!(lookup.embed(text).unwrap(), vector);
    assert!(lookup
        .embed("missing")
        .unwrap_err()
        .message()
        .contains("missing embedding"));
    let _ = fs::remove_dir_all(root);
}

#[test]
fn enterpriserag_embedding_overlay_falls_back_after_primary_and_checks_dimensions() {
    let root = temp_dir("enterpriserag_embedding_overlay");
    let primary = root.join("primary.f32");
    write_binary_embedding_cache(&primary, &[("shared text", vec![1.0, 0.0, 0.0])]);
    let overlay = root.join("overlay.f32");
    write_binary_embedding_cache(
        &overlay,
        &[
            ("shared text", vec![0.0, 1.0, 0.0]),
            ("overlay text", vec![0.0, 0.0, 1.0]),
        ],
    );
    let config = BenchmarkRunConfig {
        benchmark: BenchmarkKind::EnterpriseRag,
        input_path: root.join("dataset"),
        work_dir: root.join("work"),
        output_path: root.join("rows.jsonl"),
        budgets: vec![512],
        k: 5,
        scan_limit: 32,
        embedding_dim: 3,
        embedding_cache_path: Some(primary.clone()),
        embedding_overlay_cache_path: Some(overlay),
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
    let lookup = EmbeddingLookup::load(&config).unwrap();
    assert_eq!(lookup.embed("shared text").unwrap(), vec![1.0, 0.0, 0.0]);
    assert_eq!(lookup.embed("overlay text").unwrap(), vec![0.0, 0.0, 1.0]);

    let mismatched_overlay = root.join("mismatched-overlay.f32");
    write_binary_embedding_cache(&mismatched_overlay, &[("overlay text", vec![1.0, 0.0])]);
    let result = EmbeddingLookup::load(&BenchmarkRunConfig {
        embedding_overlay_cache_path: Some(mismatched_overlay),
        ..config
    });
    let error = match result {
        Ok(_) => panic!("mismatched overlay dimension must fail"),
        Err(error) => error,
    };
    assert!(error.message().contains("does not match primary dimension"));
    let _ = fs::remove_dir_all(root);
}

#[test]
fn enterpriserag_search_batch_returns_lexical_source_spans() {
    let _guard = BENCH_TEST_MUTEX.lock().unwrap();
    let root = temp_dir("enterpriserag_search_batch");
    let dataset = root.join("dataset");
    let sources = dataset.join("generated_data").join("sources").join("slack");
    fs::create_dir_all(&sources).unwrap();
    fs::write(
        dataset.join("questions.jsonl"),
        serde_json::to_vec(&json!({
            "question_id": "fixture-question",
            "question": "What is the migration schedule?"
        }))
        .unwrap(),
    )
    .unwrap();
    fs::write(
        sources.join("migration.json"),
        serde_json::to_vec(&json!({
            "dataset_doc_uuid": "source-migration",
            "title_field_name": "subject",
            "content_field_names": ["body"],
            "subject": "Migration schedule",
            "body": format!(
                "{}\nThe database migration begins after the quarterly maintenance window.",
                "General office procedures and visitor registration.\n".repeat(200)
            )
        }))
        .unwrap(),
    )
    .unwrap();
    fs::write(
        sources.join("handbook.json"),
        serde_json::to_vec(&json!({
            "dataset_doc_uuid": "source-handbook",
            "title_field_name": "subject",
            "content_field_names": ["body"],
            "subject": "Office handbook",
            "body": "The supply cabinet is beside the kitchen."
        }))
        .unwrap(),
    )
    .unwrap();

    let run_dir = root.join("run");
    run_benchmark_artifact_dir(
        &BenchmarkRunConfig {
            benchmark: BenchmarkKind::EnterpriseRag,
            input_path: dataset,
            work_dir: root.join("ignored-work"),
            output_path: root.join("ignored.jsonl"),
            budgets: vec![512],
            k: 5,
            scan_limit: 32,
            embedding_dim: 3,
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
        },
        &run_dir,
    )
    .unwrap();
    let queries = root.join("queries.jsonl");
    fs::write(
        &queries,
        format!(
            "{}\n",
            json!({"id": "search-1", "query": "quarterly maintenance migration"})
        ),
    )
    .unwrap();
    let output = root.join("search-results.jsonl");
    run_enterpriserag_search_batch(&run_dir, &queries, &output, 1, 2).unwrap();

    let rows = fs::read_to_string(output).unwrap();
    let row: Value = serde_json::from_str(rows.trim()).unwrap();
    assert_eq!(row["id"], "search-1");
    assert_eq!(row["results"][0]["source_id"], "source-migration");
    assert!(row["results"][0]["spans"][0]["memory_id"].is_string());
    assert!(row["results"][0]["spans"][0]["text"]
        .as_str()
        .unwrap()
        .contains("database migration"));

    let single =
        run_enterpriserag_search_one(&run_dir, "quarterly maintenance migration", 1, 2).unwrap();
    assert!(single.contains("## source-migration (directory: slack)"));
    assert!(single.contains("database migration"));
    assert_eq!(
        run_enterpriserag_search_one(&run_dir, "", 1, 2).unwrap(),
        "No results.\n"
    );

    let directory = run_enterpriserag_list_directory(&run_dir, "slack", 50).unwrap();
    assert_eq!(directory.lines().count(), 2);
    assert!(directory.contains("source-handbook\tOffice handbook"));
    assert!(directory.contains("source-migration\tMigration schedule"));
    assert_eq!(
        run_enterpriserag_list_directory(&run_dir, "slack", 1)
            .unwrap()
            .lines()
            .count(),
        1
    );
    let _ = fs::remove_dir_all(root);
}

#[test]
fn enterpriserag_static_corpus_runs_through_retrieval_and_answer_protocol() {
    let _guard = BENCH_TEST_MUTEX.lock().unwrap();
    let root = temp_dir("enterpriserag_artifacts");
    let dataset = root.join("dataset");
    let sources = dataset.join("generated_data").join("sources").join("slack");
    let other_sources = dataset
        .join("generated_data")
        .join("sources")
        .join("notion");
    fs::create_dir_all(&sources).unwrap();
    fs::create_dir_all(&other_sources).unwrap();
    fs::write(
        dataset.join("questions.jsonl"),
        serde_json::to_vec(&json!({
            "question_id": "qst_0001",
            "question_type": "basic",
            "question": "When does Project Finch launch?",
            "expected_doc_ids": ["dsid_abc123"],
            "gold_answer": "secret Friday answer",
            "answer_facts": ["secret launch fact"]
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
    fs::write(
        other_sources.join("office-guide.json"),
        serde_json::to_vec(&json!({
            "dataset_doc_uuid": "dsid_irrelevant",
            "title_field_name": "subject",
            "content_field_names": ["body"],
            "subject": "Office guide",
            "body": "The cafeteria serves lunch."
        }))
        .unwrap(),
    )
    .unwrap();

    let expander_calls = root.join("query-expander-calls.txt");
    let expander = root.join("query-expander.py");
    fs::write(
        &expander,
        format!(
            r#"import json
import pathlib
import sys

request = json.load(sys.stdin)
assert set(request) == {{"purpose", "question", "max_queries"}}
assert request["purpose"] == "query-expansion"
assert request["question"] == "When does Project Finch launch?"
assert request["max_queries"] == 4
with pathlib.Path({calls:?}).open("a", encoding="utf-8") as output:
    output.write("called\n")
print(json.dumps({{"queries": ["launch plan"]}}))
"#,
            calls = expander_calls.display().to_string(),
        ),
    )
    .unwrap();
    let query_expander_command = format!("python3 {}", expander.display());
    let gap_calls = root.join("retrieval-gap-calls.txt");
    let gap = root.join("retrieval-gap.py");
    fs::write(
        &gap,
        format!(
            r#"import json
import pathlib
import sys

request = json.load(sys.stdin)
assert set(request) == {{"purpose", "question", "retrieved", "max_queries", "round"}}
assert request["purpose"] == "retrieval-gap-analysis"
assert request["question"] == "When does Project Finch launch?"
assert request["max_queries"] == 4
assert request["round"] in [1, 2]
assert isinstance(request["retrieved"], list)
assert all(isinstance(item, str) for item in request["retrieved"])
assert any(item.startswith("dsid_abc123: ") for item in request["retrieved"])
serialized = json.dumps(request)
for forbidden in ["secret Friday answer", "secret launch fact", "basic", "qst_0001"]:
    assert forbidden not in serialized
with pathlib.Path({calls:?}).open("a", encoding="utf-8") as output:
    output.write("called\n")
queries = ["launch plan"] if request["round"] == 1 else []
print(json.dumps({{"queries": queries}}))
"#,
            calls = gap_calls.display().to_string(),
        ),
    )
    .unwrap();
    let retrieval_gap_command = format!("python3 {}", gap.display());
    let hypothetical_answer_calls = root.join("hypothetical-answer-calls.txt");
    let hypothetical_answer = root.join("hypothetical-answer.py");
    fs::write(
        &hypothetical_answer,
        format!(
            r#"import json
import pathlib
import sys

request = json.load(sys.stdin)
assert set(request) == {{"purpose", "question"}}
assert request["purpose"] == "hypothetical-answer"
assert request["question"] == "When does Project Finch launch?"
with pathlib.Path({calls:?}).open("a", encoding="utf-8") as output:
    output.write("called\n")
print(json.dumps({{"passage": "The launch schedule says Project Finch launches Friday."}}))
"#,
            calls = hypothetical_answer_calls.display().to_string(),
        ),
    )
    .unwrap();
    let hypothetical_answer_command = format!("python3 {}", hypothetical_answer.display());
    let source_rerank_calls = root.join("source-rerank-calls.txt");
    let source_rerank = root.join("source-rerank.py");
    fs::write(
        &source_rerank,
        format!(
            r#"import json
import pathlib
import sys

request = json.load(sys.stdin)
assert set(request) == {{"purpose", "question", "sources"}}
assert request["purpose"] == "source-rerank"
assert request["question"] == "When does Project Finch launch?"
assert isinstance(request["sources"], list)
assert all(isinstance(item, str) for item in request["sources"])
assert any(item.startswith("dsid_abc123: ") for item in request["sources"])
assert any(item.startswith("dsid_irrelevant: ") for item in request["sources"])
serialized = json.dumps(request)
for forbidden in ["secret Friday answer", "secret launch fact", "basic", "qst_0001"]:
    assert forbidden not in serialized
with pathlib.Path({calls:?}).open("a", encoding="utf-8") as output:
    output.write("called\n")
print(json.dumps({{"selected": ["dsid_abc123"]}}))
"#,
            calls = source_rerank_calls.display().to_string(),
        ),
    )
    .unwrap();
    let source_rerank_command = format!("python3 {}", source_rerank.display());
    let primary_cache = root.join("primary-embeddings.f32");
    write_binary_embedding_cache(
        &primary_cache,
        &[
            (
                "Launch plan\n\nProject Finch launches Friday.",
                vec![1.0, 0.0, 0.0],
            ),
            (
                "Office guide\n\nThe cafeteria serves lunch.",
                vec![1.0, 0.0, 0.0],
            ),
            ("When does Project Finch launch?", vec![1.0, 0.0, 0.0]),
        ],
    );
    let overlay_cache = root.join("expansion-embeddings.f32");
    write_binary_embedding_cache(
        &overlay_cache,
        &[
            ("launch plan", vec![1.0, 0.0, 0.0]),
            (
                "The launch schedule says Project Finch launches Friday.",
                vec![1.0, 0.0, 0.0],
            ),
        ],
    );

    let run_dir = root.join("run");
    run_benchmark_artifact_dir(
        &BenchmarkRunConfig {
            benchmark: BenchmarkKind::EnterpriseRag,
            input_path: dataset,
            work_dir: root.join("ignored_work"),
            output_path: root.join("ignored.jsonl"),
            budgets: vec![512],
            k: 5,
            scan_limit: 32,
            embedding_dim: 3,
            embedding_cache_path: Some(primary_cache),
            embedding_overlay_cache_path: Some(overlay_cache.clone()),
            write_policy: "raw-only".to_string(),
            rerank_command: None,
            rerank_cache_dir: None,
            query_expander_command: Some(query_expander_command.clone()),
            query_expander_cache_dir: None,
            retrieval_gap_command: Some(retrieval_gap_command.clone()),
            retrieval_gap_cache_dir: None,
            hypothetical_answer_command: Some(hypothetical_answer_command.clone()),
            hypothetical_answer_cache_dir: None,
            source_rerank_command: Some(source_rerank_command.clone()),
            source_rerank_cache_dir: None,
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

    let contexts = fs::read_to_string(run_dir.join("packing/packed_contexts.jsonl")).unwrap();
    assert_eq!(contexts.lines().count(), 1);
    assert_eq!(
        serde_json::from_str::<Value>(contexts.lines().next().unwrap()).unwrap()["mode"],
        "hybrid_rerank_prune"
    );
    assert!(contexts.contains("source_id: dsid_abc123"));
    assert!(contexts.contains("Project Finch launches Friday."));
    assert!(!contexts.contains("secret Friday answer"));
    assert!(!contexts.contains("secret launch fact"));
    assert!(run_dir
        .join("work/enterpriserag-vector-corpus.complete.json")
        .is_file());
    assert_eq!(
        read_json(&run_dir.join("config.json")).unwrap()["query_expander_command"],
        query_expander_command
    );
    assert_eq!(
        read_json(&run_dir.join("config.json")).unwrap()["retrieval_gap_command"],
        retrieval_gap_command
    );
    assert_eq!(
        config_from_run_dir(&run_dir).unwrap().retrieval_gap_command,
        Some(retrieval_gap_command)
    );
    assert_eq!(
        read_json(&run_dir.join("config.json")).unwrap()["hypothetical_answer_command"],
        hypothetical_answer_command
    );
    assert_eq!(
        config_from_run_dir(&run_dir)
            .unwrap()
            .hypothetical_answer_command,
        Some(hypothetical_answer_command)
    );
    assert_eq!(
        read_json(&run_dir.join("config.json")).unwrap()["source_rerank_command"],
        source_rerank_command
    );
    assert_eq!(
        config_from_run_dir(&run_dir).unwrap().source_rerank_command,
        Some(source_rerank_command)
    );
    assert_eq!(
        read_json(&run_dir.join("config.json")).unwrap()["embedding_overlay_cache_path"],
        overlay_cache.display().to_string()
    );
    assert_eq!(
        config_from_run_dir(&run_dir)
            .unwrap()
            .embedding_overlay_cache_path,
        Some(overlay_cache)
    );
    let query_expander_cache = fs::read_dir(run_dir.join("caches/llm"))
        .unwrap()
        .filter_map(Result::ok)
        .map(|entry| entry.path())
        .find(|path| {
            read_json(path)
                .ok()
                .is_some_and(|cache| cache["purpose"] == "query-expander")
        })
        .expect("query expander cache file");
    let cached_expansion = read_json(&query_expander_cache).unwrap();
    assert_eq!(
        cached_expansion["prompt_version"],
        QUERY_EXPANDER_PROMPT_VERSION
    );
    assert_eq!(cached_expansion["request"]["purpose"], "query-expansion");
    assert_eq!(
        fs::read_to_string(&expander_calls).unwrap().lines().count(),
        1
    );
    let retrieval_gap_cache = fs::read_dir(run_dir.join("caches/llm"))
        .unwrap()
        .filter_map(Result::ok)
        .map(|entry| entry.path())
        .find(|path| {
            read_json(path)
                .ok()
                .is_some_and(|cache| cache["purpose"] == "retrieval-gap")
        })
        .expect("retrieval gap cache file");
    let cached_gap = read_json(&retrieval_gap_cache).unwrap();
    assert_eq!(cached_gap["prompt_version"], RETRIEVAL_GAP_PROMPT_VERSION);
    assert_eq!(cached_gap["request"]["purpose"], "retrieval-gap-analysis");
    assert_eq!(fs::read_to_string(&gap_calls).unwrap().lines().count(), 1);
    let source_rerank_cache = fs::read_dir(run_dir.join("caches/llm"))
        .unwrap()
        .filter_map(Result::ok)
        .map(|entry| entry.path())
        .find(|path| {
            read_json(path)
                .ok()
                .is_some_and(|cache| cache["purpose"] == "source-rerank")
        })
        .expect("source rerank cache file");
    let cached_source_rerank = read_json(&source_rerank_cache).unwrap();
    assert_eq!(
        cached_source_rerank["prompt_version"],
        SOURCE_RERANK_PROMPT_VERSION
    );
    assert_eq!(cached_source_rerank["request"]["purpose"], "source-rerank");
    assert_eq!(
        fs::read_to_string(&source_rerank_calls)
            .unwrap()
            .lines()
            .count(),
        1
    );

    retrieve_benchmark_artifact_dir(&run_dir).unwrap();
    let reused_contexts =
        fs::read_to_string(run_dir.join("packing/packed_contexts.jsonl")).unwrap();
    assert_eq!(reused_contexts.lines().count(), 1);
    assert_eq!(
        fs::read_to_string(&expander_calls).unwrap().lines().count(),
        1
    );
    assert_eq!(fs::read_to_string(&gap_calls).unwrap().lines().count(), 1);
    assert_eq!(
        fs::read_to_string(&source_rerank_calls)
            .unwrap()
            .lines()
            .count(),
        1
    );

    let reader = root.join("reader.py");
    fs::write(
        &reader,
        r#"import json
import sys

request = json.load(sys.stdin)
assert request["benchmark"] == "enterpriserag"
assert request["answer_protocol"] == "enterpriserag-official-v1"
assert "secret Friday answer" not in json.dumps(request)
print(json.dumps({
    "answer": "Friday",
    "document_ids": ["dsid_abc123"],
    "citations": [],
    "confidence": "high",
    "_finch_answer_protocol": "enterpriserag-official-v1",
}))
"#,
    )
    .unwrap();
    let reader_command = format!("python3 {}", reader.display());
    answer_benchmark_artifact_dir(
        &run_dir,
        Some(&reader_command),
        Some("hybrid_rerank_prune"),
        1,
    )
    .unwrap();

    let requests = fs::read_to_string(run_dir.join("answers/reader_requests.jsonl")).unwrap();
    assert_eq!(requests.lines().count(), 1);
    assert!(requests.contains("enterpriserag-official-v1"));
    assert!(!requests.contains("secret Friday answer"));
    assert!(!requests.contains("secret launch fact"));
    let outputs = fs::read_to_string(run_dir.join("answers/reader_outputs.jsonl")).unwrap();
    assert_eq!(outputs.lines().count(), 1);
    assert!(outputs.contains("dsid_abc123"));
    assert!(outputs.contains("enterpriserag-official-v1"));
    let _ = fs::remove_dir_all(root);
}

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
        embedding_overlay_cache_path: None,
        write_policy: "oracle-mutation".to_string(),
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
