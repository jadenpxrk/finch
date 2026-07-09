use super::*;

pub(crate) fn canonical_slot_part(value: &str) -> String {
    finch_memory::canonical_slot_part(value)
}

const STATE_RULE_MARKERS: [&str; 4] = ["state-rule", "state_rule", "state capture", "statecapture"];
const PRE_FLIGHT_ERROR: &str = "official MEME preflight refused: state-rule run has no extractor artifacts; rerun prepare with --extractor-command ...";

pub fn load_benchmark_cases(kind: BenchmarkKind, input: &Path) -> ZResult<Vec<BenchCase>> {
    load_benchmark_cases_limited(kind, input, None)
}

fn has_state_rule_marker(value: &Value) -> bool {
    let text = match value {
        Value::String(text) => text.clone(),
        _ => match serde_json::to_string(value) {
            Ok(text) => text,
            Err(_) => return false,
        },
    };
    let text = text.to_lowercase();
    STATE_RULE_MARKERS
        .iter()
        .any(|marker| text.contains(marker))
}

fn source_run_uses_state_rule_capture(run_dir: &Path, config: &Value) -> bool {
    let run_dir_name = run_dir
        .file_name()
        .and_then(|name| name.to_str())
        .unwrap_or_default()
        .to_lowercase();
    if STATE_RULE_MARKERS
        .iter()
        .any(|marker| run_dir_name.contains(marker))
    {
        return true;
    }
    if has_state_rule_marker(config.get("run_mechanism").unwrap_or(&Value::Null)) {
        return true;
    }
    if has_state_rule_marker(config.get("mechanism").unwrap_or(&Value::Null)) {
        return true;
    }
    if let Ok(manifest) = read_json(&run_dir.join("manifest.json")) {
        if has_state_rule_marker(&manifest) {
            return true;
        }
    }
    false
}

fn has_state_rule_artifact_marker(
    extractions_path: &Path,
    packed_context_path: &Path,
) -> ZResult<bool> {
    let extractions_text = fs::read_to_string(extractions_path).map_err(Status::from)?;
    for line in extractions_text.lines() {
        let line = line.trim();
        if line.is_empty() {
            continue;
        }
        let row: Value = serde_json::from_str(line).unwrap_or_else(|_err| Value::Null);
        if row.is_null() {
            return Err(Status::invalid_argument(PRE_FLIGHT_ERROR.to_string()));
        }
        if matches!(
            row.get("generated_record_type").and_then(Value::as_str),
            Some("rule" | "derived_claim" | "CurrentState" | "UnsupportedState" | "SetState")
        ) {
            return Ok(true);
        }
    }
    if packed_context_path.exists() {
        let packed_text = fs::read_to_string(packed_context_path).map_err(Status::from)?;
        for line in packed_text.lines() {
            let line = line.trim();
            if line.is_empty() {
                continue;
            }
            let row: Value = serde_json::from_str(line).unwrap_or_else(|_err| Value::Null);
            if row.is_null() {
                return Err(Status::invalid_argument(PRE_FLIGHT_ERROR.to_string()));
            }
            if let Some(body) = row
                .get("context")
                .and_then(|value| value.get("body"))
                .and_then(Value::as_str)
            {
                if body.contains("DerivedState")
                    || body.contains("UnsupportedState")
                    || body.contains("SetState")
                    || body.contains("CurrentState")
                    || body.contains("TombstoneState")
                {
                    return Ok(true);
                }
            }
            if row
                .get("context")
                .and_then(|value| value.get("body"))
                .and_then(Value::as_str)
                .is_none()
            {
                return Err(Status::invalid_argument(PRE_FLIGHT_ERROR.to_string()));
            }
        }
    }
    Ok(false)
}

fn preflight_official_state_rule_requirements(run_dir: &Path) -> ZResult<()> {
    let config = config_from_run_dir(run_dir)?;
    if config.benchmark != BenchmarkKind::Meme {
        return Ok(());
    }
    let raw_config = read_json(&run_dir.join("config.json"))?;
    if !source_run_uses_state_rule_capture(run_dir, &raw_config) {
        return Ok(());
    }

    let mut extractor_profile = None;
    let retrieve_stage = run_dir.join("stages").join("retrieve.json");
    if retrieve_stage.exists() {
        let stage = read_json(&retrieve_stage)?;
        if let Some(profile) = stage
            .get("details")
            .and_then(Value::as_object)
            .and_then(|details| details.get("extractor_profile"))
            .and_then(Value::as_str)
        {
            extractor_profile = Some(profile.to_string());
        }
    }

    if config.extractor_command.is_none() && extractor_profile.is_none() {
        return Err(Status::invalid_argument(PRE_FLIGHT_ERROR.to_string()));
    }

    let extraction_path = run_dir.join("ingest").join("extractions.jsonl");
    if !extraction_path.exists() {
        return Err(Status::invalid_argument(PRE_FLIGHT_ERROR.to_string()));
    }
    let packed_path = run_dir.join("packing").join("packed_contexts.jsonl");
    let extraction_text = fs::read_to_string(&extraction_path).map_err(Status::from)?;
    let has_extraction_rows = extraction_text.lines().any(|line| !line.trim().is_empty());
    if !has_extraction_rows {
        return Err(Status::invalid_argument(PRE_FLIGHT_ERROR.to_string()));
    }

    if !has_state_rule_artifact_marker(&extraction_path, &packed_path)? {
        return Err(Status::invalid_argument(PRE_FLIGHT_ERROR.to_string()));
    }
    Ok(())
}

pub fn run_benchmark_jsonl(config: &BenchmarkRunConfig) -> ZResult<()> {
    validate_write_policy(config)?;
    let cases = load_benchmark_cases_limited(config.benchmark, &config.input_path, config.limit)?;
    let embeddings = EmbeddingLookup::load(config)?;
    if let Some(parent) = config.output_path.parent() {
        fs::create_dir_all(parent).map_err(Status::from)?;
    }
    fs::create_dir_all(&config.work_dir).map_err(Status::from)?;
    let file = File::create(&config.output_path).map_err(Status::from)?;
    let mut writer = BufWriter::new(file);
    let total = cases.len();
    for (idx, case) in cases.iter().enumerate() {
        if idx == 0 || (idx + 1) % 25 == 0 || idx + 1 == total {
            eprintln!(
                "running {} case {}/{}",
                config.benchmark.as_str(),
                idx + 1,
                total
            );
        }
        let output = run_bench_case_output(case, config, &embeddings)?;
        for row in output.rows {
            serde_json::to_writer(&mut writer, &row)
                .map_err(|err| Status::internal(err.to_string()))?;
            writer.write_all(b"\n").map_err(Status::from)?;
        }
    }
    writer.flush().map_err(Status::from)
}

pub(crate) fn run_benchmark_artifact_jsonl(
    config: &BenchmarkRunConfig,
    contexts_path: &Path,
    extractions_path: &Path,
) -> ZResult<()> {
    validate_write_policy(config)?;
    let cases = load_benchmark_cases_limited(config.benchmark, &config.input_path, config.limit)?;
    let embeddings = EmbeddingLookup::load(config)?;
    if let Some(parent) = config.output_path.parent() {
        fs::create_dir_all(parent).map_err(Status::from)?;
    }
    if let Some(parent) = contexts_path.parent() {
        fs::create_dir_all(parent).map_err(Status::from)?;
    }
    if let Some(parent) = extractions_path.parent() {
        fs::create_dir_all(parent).map_err(Status::from)?;
    }
    fs::create_dir_all(&config.work_dir).map_err(Status::from)?;

    let rows_file = File::create(&config.output_path).map_err(Status::from)?;
    let contexts_file = File::create(contexts_path).map_err(Status::from)?;
    let extractions_file = File::create(extractions_path).map_err(Status::from)?;
    let mut rows_writer = BufWriter::new(rows_file);
    let mut contexts_writer = BufWriter::new(contexts_file);
    let mut extractions_writer = BufWriter::new(extractions_file);
    let total = cases.len();
    for (idx, case) in cases.iter().enumerate() {
        if idx == 0 || (idx + 1) % 25 == 0 || idx + 1 == total {
            eprintln!(
                "running {} case {}/{}",
                config.benchmark.as_str(),
                idx + 1,
                total
            );
        }
        let output = run_bench_case_output(case, config, &embeddings)?;
        for row in output.rows {
            serde_json::to_writer(&mut rows_writer, &row)
                .map_err(|err| Status::internal(err.to_string()))?;
            rows_writer.write_all(b"\n").map_err(Status::from)?;
        }
        for context in output.contexts {
            serde_json::to_writer(&mut contexts_writer, &context)
                .map_err(|err| Status::internal(err.to_string()))?;
            contexts_writer.write_all(b"\n").map_err(Status::from)?;
        }
        for row in output.extraction_rows {
            serde_json::to_writer(&mut extractions_writer, &row)
                .map_err(|err| Status::internal(err.to_string()))?;
            extractions_writer.write_all(b"\n").map_err(Status::from)?;
        }
    }
    rows_writer.flush().map_err(Status::from)?;
    contexts_writer.flush().map_err(Status::from)?;
    extractions_writer.flush().map_err(Status::from)
}

pub fn run_benchmark_artifact_dir(config: &BenchmarkRunConfig, run_dir: &Path) -> ZResult<()> {
    prepare_benchmark_artifact_dir(config, run_dir)?;
    retrieve_benchmark_artifact_dir(run_dir)?;
    score_benchmark_artifact_dir(run_dir)
}

pub fn prepare_benchmark_artifact_dir(config: &BenchmarkRunConfig, run_dir: &Path) -> ZResult<()> {
    let mut staged = config.clone();
    staged.output_path = run_dir.join("retrieval").join("retrieval_rows.jsonl");
    staged.work_dir = run_dir.join("work");
    staged.rerank_cache_dir = Some(run_dir.join("caches").join("llm"));
    staged.extractor_cache_dir = Some(run_dir.join("caches").join("llm"));

    fs::create_dir_all(run_dir).map_err(Status::from)?;
    for dir in [
        "stages",
        "retrieval",
        "packing",
        "ingest",
        "answers",
        "judgments",
        "scores",
        "reports",
        "failures",
        "caches/llm",
    ] {
        fs::create_dir_all(run_dir.join(dir)).map_err(Status::from)?;
    }

    let dataset_manifest = dataset_manifest(&staged.input_path)?;
    let config_json = config_json(&staged);
    let config_hash = value_hash(&config_json);
    write_json(&run_dir.join("config.json"), &config_json)?;
    write_json(&run_dir.join("dataset_manifest.json"), &dataset_manifest)?;
    write_embedding_inputs(
        &staged,
        &run_dir.join("ingest").join("embedding_inputs.jsonl"),
    )?;
    write_stage_manifest(
        run_dir,
        "prepare",
        "complete",
        &json!({
            "config_hash": format!("{:016x}", config_hash),
            "dataset_hash": dataset_manifest["fnv1a64"],
        }),
    )?;
    write_json(
        &run_dir.join("manifest.json"),
        &json!({
            "run_id": format!("{}-{}", staged.benchmark.as_str(), now_ms()),
            "harness": "finch-memory-bench-v1",
            "finch_memory_schema": "v1",
            "benchmark": staged.benchmark.as_str(),
            "config_hash": format!("{:016x}", config_hash),
            "dataset": dataset_manifest,
            "artifacts": {
                "retrieval_rows": "retrieval/retrieval_rows.jsonl",
                "packed_contexts": "packing/packed_contexts.jsonl",
                "retrieval_metrics": "retrieval/retrieval_metrics.json",
                "context_metrics": "packing/context_metrics.json",
                "embedding_inputs": "ingest/embedding_inputs.jsonl",
                "extractions": "ingest/extractions.jsonl",
                "ingest_metrics": "ingest/ingest_metrics.json",
                "reader_requests": "answers/reader_requests.jsonl",
                "reader_outputs": "answers/reader_outputs.jsonl",
                "reader_metrics": "answers/reader_metrics.json",
                "judge_requests": "judgments/judge_requests.jsonl",
                "judge_outputs": "judgments/judge_outputs.jsonl",
                "judgment_metrics": "judgments/judgment_metrics.json",
                "overall_metrics": "scores/metrics_overall.json",
                "report": "reports/report.md",
                "failures": {
                    "retrieval_missing_gold": "failures/retrieval_missing_gold.jsonl",
                    "stale_context_hits": "failures/stale_context_hits.jsonl",
                    "exact_token_misses": "failures/exact_token_misses.jsonl",
                    "context_truncated": "failures/context_truncated.jsonl",
                    "citation_failures": "failures/citation_failures.jsonl"
                }
            }
        }),
    )
}

pub fn retrieve_benchmark_artifact_dir(run_dir: &Path) -> ZResult<()> {
    let mut staged = config_from_run_dir(run_dir)?;
    staged.output_path = run_dir.join("retrieval").join("retrieval_rows.jsonl");
    staged.work_dir = run_dir.join("work");
    staged.rerank_cache_dir = Some(run_dir.join("caches").join("llm"));
    staged.extractor_cache_dir = Some(run_dir.join("caches").join("llm"));
    let contexts_path = run_dir.join("packing").join("packed_contexts.jsonl");
    let extractions_path = run_dir.join("ingest").join("extractions.jsonl");
    let started_at_ms = now_ms();
    run_benchmark_artifact_jsonl(&staged, &contexts_path, &extractions_path)?;
    let finished_at_ms = now_ms();
    let _ = fs::remove_dir_all(&staged.work_dir);
    let embedding_cache_hash = staged
        .embedding_cache_path
        .as_ref()
        .map(|path| hash_path(path).map(|hash| format!("{hash:016x}")))
        .transpose()?;
    write_stage_manifest(
        run_dir,
        "retrieve",
        "complete",
        &json!({
            "started_at_ms": started_at_ms,
            "finished_at_ms": finished_at_ms,
            "duration_ms": finished_at_ms.saturating_sub(started_at_ms),
            "rows_path": "retrieval/retrieval_rows.jsonl",
            "packed_contexts_path": "packing/packed_contexts.jsonl",
            "extractions_path": "ingest/extractions.jsonl",
            "rows_hash": format!("{:016x}", hash_path(&staged.output_path)?),
            "packed_contexts_hash": format!("{:016x}", hash_path(&contexts_path)?),
            "extractions_hash": format!("{:016x}", hash_path(&extractions_path)?),
            "embedding_profile": embedding_profile(&staged),
            "embedding_cache_path": staged
                .embedding_cache_path
                .as_ref()
                .map(|path| path.display().to_string()),
            "embedding_cache_hash": embedding_cache_hash,
            "write_policy": &staged.write_policy,
            "rerank_profile": if staged.rerank_command.is_some() { Some("external-command-v1") } else { None },
            "extractor_profile": if staged.extractor_command.is_some() { Some("external-command-v1") } else { None },
        }),
    )
}

pub fn score_benchmark_artifact_dir(run_dir: &Path) -> ZResult<()> {
    let staged = config_from_run_dir(run_dir)?;
    let rows_path = run_dir.join("retrieval").join("retrieval_rows.jsonl");
    let rows = read_rows(&rows_path)?;
    let mut metrics = summarize_rows(&rows);

    let judge_path = run_dir.join("judgments").join("judge_outputs.jsonl");
    if judge_path.exists() {
        let judge_rows = read_judgment_rows(&judge_path)?;
        let judgment_metrics = summarize_judgment_rows(&judge_rows);
        if let Some(root) = metrics.as_object_mut() {
            root.insert("judgments".to_string(), judgment_metrics.clone());
            if let Some(meme) = judgment_metrics.get("meme") {
                root.insert("meme".to_string(), meme.clone());
            }
        }
    }

    write_failure_files(run_dir, &rows)?;
    write_json(
        &run_dir.join("retrieval").join("retrieval_metrics.json"),
        &metrics["retrieval"],
    )?;
    write_json(
        &run_dir.join("packing").join("context_metrics.json"),
        &metrics["context"],
    )?;
    write_json(
        &run_dir.join("ingest").join("ingest_metrics.json"),
        &metrics["ingest"],
    )?;
    write_json(
        &run_dir.join("scores").join("metrics_overall.json"),
        &metrics,
    )?;
    write_report(
        &run_dir.join("reports").join("report.md"),
        &staged,
        &metrics,
    )?;
    let judge_rows_hash = if judge_path.exists() {
        Some(format!("{:016x}", hash_path(&judge_path)?))
    } else {
        None
    };
    write_stage_manifest(
        run_dir,
        "score",
        "complete",
        &json!({
            "rows_hash": format!("{:016x}", hash_path(&rows_path)?),
            "judge_rows_hash": judge_rows_hash,
            "metrics_path": "scores/metrics_overall.json",
            "failures_dir": "failures",
        }),
    )
}

pub fn answer_benchmark_artifact_dir(
    run_dir: &Path,
    reader_command: Option<&str>,
    answer_mode: Option<&str>,
    answer_workers: usize,
) -> ZResult<()> {
    preflight_official_state_rule_requirements(run_dir)?;
    let contexts_path = run_dir.join("packing").join("packed_contexts.jsonl");
    let contexts = read_context_rows(&contexts_path)?
        .into_iter()
        .filter(|context| answer_mode.map_or(true, |mode| context.mode == mode))
        .collect::<Vec<_>>();
    let cache_dir = run_dir.join("caches").join("llm");
    let answers_dir = run_dir.join("answers");
    fs::create_dir_all(&cache_dir).map_err(Status::from)?;
    fs::create_dir_all(&answers_dir).map_err(Status::from)?;

    let requests_path = answers_dir.join("reader_requests.jsonl");
    let outputs_path = answers_dir.join("reader_outputs.jsonl");
    let answered = answer_contexts(
        &contexts,
        &cache_dir,
        reader_command,
        answer_workers.max(1).min(contexts.len().max(1)),
    )?;
    let mut rows = Vec::with_capacity(answered.len());
    let mut requests = BufWriter::new(File::create(&requests_path).map_err(Status::from)?);
    let mut outputs = BufWriter::new(File::create(&outputs_path).map_err(Status::from)?);
    for (_, request_row, row) in answered {
        serde_json::to_writer(&mut requests, &request_row)
            .map_err(|err| Status::internal(err.to_string()))?;
        requests.write_all(b"\n").map_err(Status::from)?;
        serde_json::to_writer(&mut outputs, &row)
            .map_err(|err| Status::internal(err.to_string()))?;
        outputs.write_all(b"\n").map_err(Status::from)?;
        rows.push(row);
    }
    requests.flush().map_err(Status::from)?;
    outputs.flush().map_err(Status::from)?;
    write_json(
        &answers_dir.join("reader_metrics.json"),
        &summarize_answer_rows(&rows),
    )?;
    let labels_by_case = case_labels_by_id(run_dir)?;
    write_citation_failure_file(run_dir, &contexts, &labels_by_case, &rows)?;
    write_stage_manifest(
        run_dir,
        "answer",
        "complete",
        &json!({
            "packed_contexts_hash": format!("{:016x}", hash_path(&contexts_path)?),
            "reader_profile": "external-command-v1",
            "prompt_version": READER_PROMPT_VERSION,
            "requests_path": "answers/reader_requests.jsonl",
            "outputs_path": "answers/reader_outputs.jsonl",
            "metrics_path": "answers/reader_metrics.json",
            "citation_failures_path": "failures/citation_failures.jsonl",
        }),
    )
}

type AnsweredContext = (usize, Value, BenchReaderOutputRow);

fn answer_contexts(
    contexts: &[BenchPackedContextRow],
    cache_dir: &Path,
    reader_command: Option<&str>,
    workers: usize,
) -> ZResult<Vec<AnsweredContext>> {
    if workers <= 1 || contexts.len() <= 1 {
        let mut out = Vec::with_capacity(contexts.len());
        for (idx, context) in contexts.iter().enumerate() {
            out.push(answer_one_context(idx, context, cache_dir, reader_command)?);
        }
        return Ok(out);
    }

    let (tx, rx) = std::sync::mpsc::channel();
    let chunk_size = contexts.len().div_ceil(workers);
    let indexed = contexts.iter().enumerate().collect::<Vec<_>>();
    std::thread::scope(|scope| {
        for chunk in indexed.chunks(chunk_size) {
            let tx = tx.clone();
            scope.spawn(move || {
                for (idx, context) in chunk {
                    let _ = tx.send(answer_one_context(*idx, context, cache_dir, reader_command));
                }
            });
        }
    });
    drop(tx);

    let mut out = Vec::with_capacity(contexts.len());
    for result in rx {
        out.push(result?);
    }
    out.sort_by_key(|(idx, _, _)| *idx);
    Ok(out)
}

fn answer_one_context(
    idx: usize,
    context: &BenchPackedContextRow,
    cache_dir: &Path,
    reader_command: Option<&str>,
) -> ZResult<AnsweredContext> {
    let request = reader_request(context);
    let request_hash = value_hash(&request);
    let cache_key = reader_cache_key(context, request_hash);
    let request_row = json!({
        "cache_key": cache_key,
        "request_hash": format!("{:016x}", request_hash),
        "request": request,
    });
    let (response, cache_hit, latency_ms) =
        read_or_run_reader(cache_dir, &cache_key, &request, reader_command)?;
    let answer = string_field(&response, "answer")
        .ok_or_else(|| Status::internal("reader response missing answer"))?;
    let citations = string_array_field(&response, "citations");
    let invalid_citations = invalid_citations(context, &citations);
    let citation_id_valid_rate = ratio(
        citations.len().saturating_sub(invalid_citations.len()),
        citations.len(),
    );
    let row = BenchReaderOutputRow {
        benchmark: context.benchmark.clone(),
        case_id: context.case_id.clone(),
        mode: context.mode.clone(),
        budget_tokens: context.budget_tokens,
        reader_profile: "external-command-v1".to_string(),
        prompt_version: READER_PROMPT_VERSION.to_string(),
        cache_key,
        cache_hit,
        latency_ms,
        answer,
        citations,
        invalid_citations,
        citation_id_valid_rate,
        confidence: string_field(&response, "confidence"),
        raw_response: response,
    };
    Ok((idx, request_row, row))
}

pub fn judge_benchmark_artifact_dir(run_dir: &Path, judge_command: Option<&str>) -> ZResult<()> {
    preflight_official_state_rule_requirements(run_dir)?;
    let contexts = read_context_rows(&run_dir.join("packing").join("packed_contexts.jsonl"))?;
    let labels_by_case = case_labels_by_id(run_dir)?;
    let answers_path = run_dir.join("answers").join("reader_outputs.jsonl");
    let answers = read_answer_rows(&answers_path)?;
    if answers
        .iter()
        .any(|answer| answer.benchmark == BenchmarkKind::Meme.as_str())
    {
        return Err(Status::invalid_argument(
            "MEME local judge is removed; export answers and run the official MEME evaluator",
        ));
    }
    let contexts_by_key = contexts
        .iter()
        .map(|context| (answer_key(context), context))
        .collect::<BTreeMap<_, _>>();

    let cache_dir = run_dir.join("caches").join("llm");
    let judgments_dir = run_dir.join("judgments");
    fs::create_dir_all(&cache_dir).map_err(Status::from)?;
    fs::create_dir_all(&judgments_dir).map_err(Status::from)?;

    let requests_path = judgments_dir.join("judge_requests.jsonl");
    let outputs_path = judgments_dir.join("judge_outputs.jsonl");
    let mut requests = BufWriter::new(File::create(&requests_path).map_err(Status::from)?);
    let mut outputs = BufWriter::new(File::create(&outputs_path).map_err(Status::from)?);
    let mut rows = Vec::new();

    for answer in &answers {
        let context = contexts_by_key
            .get(&answer_key_from_answer(answer))
            .ok_or_else(|| Status::internal("answer row missing packed context"))?;
        let labels = labels_by_case
            .get(&answer.case_id)
            .ok_or_else(|| Status::internal("answer row missing scoring labels"))?;
        let evals = if context.benchmark == BenchmarkKind::Memora.as_str() {
            labels.eval_questions.clone()
        } else if context.benchmark == BenchmarkKind::Meme.as_str() {
            vec![BenchEvalQuestion {
                id: "answer_correctness".to_string(),
                question: "Is the model answer correct for this MEME question?".to_string(),
                expected_answer: labels.answer.clone().unwrap_or_default(),
                evaluation_type: labels.task_type.clone(),
            }]
        } else {
            vec![BenchEvalQuestion {
                id: "answer_correctness".to_string(),
                question: "Is the model answer correct for the reference answer?".to_string(),
                expected_answer: "yes".to_string(),
                evaluation_type: "answer_correctness".to_string(),
            }]
        };

        for eval in evals {
            let request = judge_request(context, labels, answer, &eval);
            let request_hash = value_hash(&request);
            let cache_key = judge_cache_key(answer, &eval, request_hash);
            serde_json::to_writer(
                &mut requests,
                &json!({
                    "cache_key": cache_key,
                    "request_hash": format!("{:016x}", request_hash),
                    "request": request,
                }),
            )
            .map_err(|err| Status::internal(err.to_string()))?;
            requests.write_all(b"\n").map_err(Status::from)?;

            let (response, cache_hit, latency_ms) =
                read_or_run_judge(&cache_dir, &cache_key, &request, judge_command)?;
            let judge_answer = judge_answer(&response);
            let correct = judge_correct(context, &eval, &response);
            let row = BenchJudgeOutputRow {
                benchmark: answer.benchmark.clone(),
                case_id: answer.case_id.clone(),
                task_type: labels.task_type.clone(),
                mode: answer.mode.clone(),
                budget_tokens: answer.budget_tokens,
                eval_question_id: Some(eval.id),
                evaluation_type: Some(eval.evaluation_type),
                expected_answer: Some(eval.expected_answer),
                judge_profile: "external-command-v1".to_string(),
                prompt_version: JUDGE_PROMPT_VERSION.to_string(),
                cache_key,
                cache_hit,
                latency_ms,
                judge_answer,
                correct,
                raw_response: response,
            };
            serde_json::to_writer(&mut outputs, &row)
                .map_err(|err| Status::internal(err.to_string()))?;
            outputs.write_all(b"\n").map_err(Status::from)?;
            rows.push(row);
        }
    }

    requests.flush().map_err(Status::from)?;
    outputs.flush().map_err(Status::from)?;
    write_json(
        &judgments_dir.join("judgment_metrics.json"),
        &summarize_judgment_rows(&rows),
    )?;
    write_stage_manifest(
        run_dir,
        "judge",
        "complete",
        &json!({
            "answers_hash": format!("{:016x}", hash_path(&answers_path)?),
            "judge_profile": "external-command-v1",
            "prompt_version": JUDGE_PROMPT_VERSION,
            "requests_path": "judgments/judge_requests.jsonl",
            "outputs_path": "judgments/judge_outputs.jsonl",
            "metrics_path": "judgments/judgment_metrics.json",
        }),
    )
}

pub fn diff_benchmark_artifact_dirs(
    base_dir: &Path,
    candidate_dir: &Path,
    output: &Path,
) -> ZResult<()> {
    let base = read_json(&base_dir.join("scores").join("metrics_overall.json"))?;
    let candidate = read_json(&candidate_dir.join("scores").join("metrics_overall.json"))?;
    let mut file = File::create(output).map_err(Status::from)?;
    writeln!(file, "# Finch Memory Benchmark Diff").map_err(Status::from)?;
    writeln!(file).map_err(Status::from)?;
    writeln!(
        file,
        "| Mode | Recall Delta | MRR Delta | NDCG Delta | Stale Hit Delta |"
    )
    .map_err(Status::from)?;
    writeln!(file, "|---|---:|---:|---:|---:|").map_err(Status::from)?;
    let base_modes = &base["retrieval"]["by_mode_at_reference_budget"];
    let cand_modes = &candidate["retrieval"]["by_mode_at_reference_budget"];
    let mut modes = BTreeSet::new();
    if let Some(map) = base_modes.as_object() {
        modes.extend(map.keys().cloned());
    }
    if let Some(map) = cand_modes.as_object() {
        modes.extend(map.keys().cloned());
    }
    for mode in modes {
        writeln!(
            file,
            "| {} | {:.4} | {:.4} | {:.4} | {:.4} |",
            mode,
            metric_delta(cand_modes, base_modes, &mode, "recall_at_k"),
            metric_delta(cand_modes, base_modes, &mode, "mrr"),
            metric_delta(cand_modes, base_modes, &mode, "ndcg_at_k"),
            metric_delta(cand_modes, base_modes, &mode, "stale_context_hit_rate"),
        )
        .map_err(Status::from)?;
    }
    Ok(())
}

pub fn run_bench_case(
    case: &BenchCase,
    config: &BenchmarkRunConfig,
) -> ZResult<Vec<BenchJsonlRow>> {
    let embeddings = EmbeddingLookup::load(config)?;
    Ok(run_bench_case_output(case, config, &embeddings)?.rows)
}

pub(crate) fn run_bench_case_output(
    case: &BenchCase,
    config: &BenchmarkRunConfig,
    embeddings: &EmbeddingLookup,
) -> ZResult<BenchCaseOutput> {
    let case_dir = config.work_dir.join(safe_id(&case.case_id));
    let _ = fs::remove_dir_all(&case_dir);
    let store = MemoryStore::create(&case_dir, embeddings.dim, CollectionOptions::default())?;

    let ingest_started = Instant::now();
    let ingest = ingest_case(&store, case, embeddings)?;
    let extraction_rows = apply_extractor(&store, case, config, &ingest)?;
    let gold_span_ids = gold_span_ids_for_case(case, &ingest);
    let ingest_ms = ingest_started.elapsed().as_millis();
    let query_embedding = embeddings.embed(&case.question)?;
    let at_ms = case.question_time_ms;
    let vector_started = Instant::now();
    let vector_hits = store.query_spans(
        &scope_for_case(case),
        query_embedding.clone(),
        config.k,
        at_ms,
    )?;
    let vector_query_ms = vector_started.elapsed().as_millis();

    let keyword_started = Instant::now();
    let keyword_hits = store.keyword_search_spans(
        &scope_for_case(case),
        &case.question,
        config.k,
        config.scan_limit,
        at_ms,
    )?;
    let keyword_query_ms = keyword_started.elapsed().as_millis();

    let hybrid_started = Instant::now();
    let hybrid_hits = store.hybrid_search_spans(
        &scope_for_case(case),
        query_embedding,
        &case.question,
        config.k,
        config.scan_limit,
        at_ms,
    )?;
    let hybrid_query_ms = hybrid_started.elapsed().as_millis();

    let baseline = evaluate_retrieval_baseline(
        &vector_hits,
        &keyword_hits,
        &hybrid_hits,
        &gold_span_ids,
        &case.required_exact_tokens,
        &Vec::new(),
        config.k,
    );

    let reranked_hits = if config.rerank_command.is_some() {
        Some(rerank_hits(case, config, &hybrid_hits)?)
    } else {
        None
    };
    let mut modes = vec![
        ("vector", vector_hits, vector_query_ms, baseline.vector),
        ("keyword", keyword_hits, keyword_query_ms, baseline.keyword),
        ("hybrid", hybrid_hits, hybrid_query_ms, baseline.hybrid),
    ];
    if let Some(hits) = reranked_hits {
        let retrieval = evaluate_span_hits_with_admission(
            &hits,
            &gold_span_ids,
            &case.required_exact_tokens,
            &[],
            config.k,
        );
        modes.push(("hybrid_rerank", hits, hybrid_query_ms, retrieval));
    }

    let mut rows = Vec::new();
    let mut contexts = Vec::new();
    for (mode, hits, query_ms, retrieval) in modes {
        let completed = store.complete_span_evidence(
            &scope_for_case(case),
            &hits,
            1,
            1,
            config.scan_limit,
            at_ms,
        )?;
        let state_projection = if packs_claims(config) {
            Some(store.project_answer_ready_state(
                &case.case_id,
                &scope_for_case(case),
                &case.question,
                &completed,
                256,
                256,
                at_ms,
            )?)
        } else {
            None
        };
        for &budget in &config.budgets {
            let pack_started = Instant::now();
            let context_options = ContextOptions {
                token_budget: budget,
                include_provenance: true,
            };
            let packed = if let Some(state_projection) = &state_projection {
                if state_projection.claims.is_empty() && state_projection.corrections.is_empty() {
                    build_context(&completed, context_options)
                } else {
                build_query_state_context_with_entities(
                    &[],
                    &state_projection.claims,
                    &state_projection.entities,
                    &state_projection.corrections,
                    &[],
                    &completed,
                    context_options,
                )
                }
            } else {
                build_context(&completed, context_options)
            };
            let pack_ms = pack_started.elapsed().as_millis();
            let context_metrics = score_context(case, &packed);
            contexts.push(BenchPackedContextRow {
                benchmark: case.benchmark.clone(),
                case_id: case.case_id.clone(),
                mode: mode.to_string(),
                budget_tokens: budget,
                question: case.question.clone(),
                question_time_ms: case.question_time_ms,
                context: packed,
            });
            rows.push(BenchJsonlRow {
                benchmark: case.benchmark.clone(),
                case_id: case.case_id.clone(),
                task_type: local_task_type(case),
                mode: mode.to_string(),
                budget_tokens: budget,
                span_count: case.events.len(),
                gold_span_count: gold_span_ids.len(),
                retrieval,
                hybrid_vs_vector: (mode == "hybrid").then_some(baseline.hybrid_vs_vector),
                hybrid_vs_keyword: (mode == "hybrid").then_some(baseline.hybrid_vs_keyword),
                context: context_metrics,
                latency: LatencyMetrics {
                    ingest_ms,
                    query_ms,
                    pack_ms,
                },
            });
        }
    }
    drop(store);
    let _ = fs::remove_dir_all(&case_dir);
    Ok(BenchCaseOutput {
        rows,
        contexts,
        extraction_rows,
    })
}

pub(crate) fn local_task_type(case: &BenchCase) -> String {
    if case.benchmark == BenchmarkKind::Meme.as_str() {
        String::new()
    } else {
        case.task_type.clone()
    }
}

pub(crate) fn ingest_case(
    store: &MemoryStore,
    case: &BenchCase,
    embeddings: &EmbeddingLookup,
) -> ZResult<IngestCaseOutput> {
    let mut span_ids_by_event_id = BTreeMap::new();
    let mut ingested_records = Vec::new();
    for (i, event) in case.events.iter().enumerate() {
        let input = episode_input_for_event(case, event, i);
        let ingested = ingest_episode(
            input,
            event.event_time_ms.unwrap_or(i as i64),
            &ChunkOptions::default(),
        );
        let mut span_embeddings = Vec::with_capacity(ingested.spans.len());
        let mut event_span_ids = Vec::with_capacity(ingested.spans.len());
        for span in &ingested.spans {
            let embedding = embeddings.embed(&span.text)?;
            span_embeddings.push(embedding);
            event_span_ids.push(span.id.clone());
        }
        span_ids_by_event_id.insert(event.event_id.clone(), event_span_ids);
        ingested_records.push((ingested, span_embeddings));
    }
    store.append_ingested_episodes_with_embeddings(&ingested_records)?;
    Ok(IngestCaseOutput {
        span_ids_by_event_id,
    })
}

pub(crate) fn gold_span_ids_for_case(case: &BenchCase, ingest: &IngestCaseOutput) -> Vec<String> {
    let gold_event_ids = case.gold_event_ids.iter().collect::<HashSet<_>>();
    let mut out = Vec::new();
    for event_id in gold_event_ids {
        if let Some(span_ids) = ingest.span_ids_by_event_id.get(event_id) {
            out.extend(span_ids.iter().cloned());
        }
    }
    out.sort();
    out.dedup();
    out
}

pub(crate) fn apply_extractor(
    store: &MemoryStore,
    case: &BenchCase,
    config: &BenchmarkRunConfig,
    ingest: &IngestCaseOutput,
) -> ZResult<Vec<Value>> {
    let Some(command) = config.extractor_command.as_deref() else {
        return Ok(Vec::new());
    };
    let cache_dir = config
        .extractor_cache_dir
        .as_ref()
        .ok_or_else(|| Status::invalid_argument("extractor cache directory is not configured"))?;
    fs::create_dir_all(cache_dir).map_err(Status::from)?;
    let request = extractor_request(case);
    let request_hash = value_hash(&request);
    let cache_key = format!(
        "{}_{}_events_{:016x}",
        EXTRACTOR_PROMPT_VERSION, case.benchmark, request_hash
    );
    let (response, cache_hit, latency_ms) = read_or_run_cached_command(
        cache_dir,
        &cache_key,
        "extractor",
        EXTRACTOR_PROMPT_VERSION,
        &request,
        Some(command),
        "extractor cache miss; pass --extractor-command to fill cache",
    )?;
    let parsed = serde_json::from_value::<ExtractorResponse>(response.clone())
        .map_err(|err| Status::invalid_argument(format!("invalid extractor response: {err}")))?;
    let mut rows = Vec::new();
    let mut claim_records = Vec::new();
    let mut generated_rule_ids = HashSet::new();
    let mut generated_claim_ids = HashSet::new();
    for claim in parsed.claims {
        if claim.source_event_ids.is_empty() {
            rows.push(json!({
                "benchmark": &case.benchmark,
                "case_id": &case.case_id,
                "extractor_profile": "external-command-v1",
                "prompt_version": EXTRACTOR_PROMPT_VERSION,
                "cache_key": cache_key,
                "cache_hit": cache_hit,
                "latency_ms": latency_ms,
                "generated_record_type": "dropped_claim",
                "generated_record_id": claim.id,
                "drop_reason": "empty_source_event_ids",
                "leakage_fields_used": false,
            }));
            continue;
        }
        if let Some(event_id) = first_unknown_event_id(ingest, &claim.source_event_ids) {
            rows.push(json!({
                "benchmark": &case.benchmark,
                "case_id": &case.case_id,
                "extractor_profile": "external-command-v1",
                "prompt_version": EXTRACTOR_PROMPT_VERSION,
                "cache_key": cache_key,
                "cache_hit": cache_hit,
                "latency_ms": latency_ms,
                "generated_record_type": "dropped_claim",
                "generated_record_id": claim.id,
                "drop_reason": "unknown_source_event_id",
                "unknown_event_id": event_id,
                "leakage_fields_used": false,
            }));
            continue;
        }
        let source_span_ids = source_span_ids_for_events(ingest, &claim.source_event_ids)?;
        let input = ManualClaimInput {
            id: claim.id.as_deref().map(safe_id),
            scope: scope_for_case(case),
            visibility: Visibility::Private,
            policy_tags: Vec::new(),
            claim_text: claim.text.clone(),
            subject: claim.subject.clone(),
            predicate: claim.predicate.clone(),
            object_value: claim.object_value.clone(),
            claim_kind: parse_claim_kind(claim.claim_kind.as_deref())?,
            polarity: parse_claim_polarity(claim.polarity.as_deref())?,
            source_span_ids,
            source_episode_ids: claim
                .source_event_ids
                .iter()
                .map(|event_id| format!("ep_{}", safe_id(event_id)))
                .collect(),
            asserted_by: if claim.derived.unwrap_or(false) {
                "extractor_derived".to_string()
            } else {
                "extractor".to_string()
            },
            confidence: claim.confidence,
            observed_at_ms: claim
                .valid_from_ms
                .unwrap_or_else(|| case.question_time_ms.unwrap_or(0)),
            valid_from_ms: claim.valid_from_ms,
            valid_to_ms: claim.valid_to_ms,
        };
        let record = finch_memory::create_manual_claim(input);
        if !generated_claim_ids.insert(record.id.clone()) {
            rows.push(json!({
                "benchmark": &case.benchmark,
                "case_id": &case.case_id,
                "extractor_profile": "external-command-v1",
                "prompt_version": EXTRACTOR_PROMPT_VERSION,
                "cache_key": cache_key,
                "cache_hit": cache_hit,
                "latency_ms": latency_ms,
                "generated_record_type": "dropped_claim",
                "generated_record_id": record.id,
                "drop_reason": "duplicate_record_id",
                "source_event_ids": claim.source_event_ids,
                "leakage_fields_used": false,
            }));
            continue;
        }
        store.append_claim(&record, None)?;
        claim_records.push(record.clone());
        rows.push(json!({
            "benchmark": &case.benchmark,
            "case_id": &case.case_id,
            "extractor_profile": "external-command-v1",
            "prompt_version": EXTRACTOR_PROMPT_VERSION,
            "cache_key": cache_key,
            "cache_hit": cache_hit,
            "latency_ms": latency_ms,
            "generated_record_type": "claim",
            "generated_record_id": record.id,
            "source_event_ids": claim.source_event_ids,
            "leakage_fields_used": false,
        }));
    }
    let known_claim_ids = claim_records
        .iter()
        .map(|claim| claim.id.clone())
        .collect::<HashSet<_>>();
    for rule in parsed.rules {
        if rule.source_event_ids.is_empty() {
            rows.push(json!({
                "benchmark": &case.benchmark,
                "case_id": &case.case_id,
                "extractor_profile": "external-command-v1",
                "prompt_version": EXTRACTOR_PROMPT_VERSION,
                "cache_key": cache_key,
                "cache_hit": cache_hit,
                "latency_ms": latency_ms,
                "generated_record_type": "dropped_rule",
                "generated_record_id": rule.id,
                "drop_reason": "missing_source_event_ids",
                "leakage_fields_used": false,
            }));
            continue;
        }
        if let Some(event_id) = first_unknown_event_id(ingest, &rule.source_event_ids) {
            rows.push(json!({
                "benchmark": &case.benchmark,
                "case_id": &case.case_id,
                "extractor_profile": "external-command-v1",
                "prompt_version": EXTRACTOR_PROMPT_VERSION,
                "cache_key": cache_key,
                "cache_hit": cache_hit,
                "latency_ms": latency_ms,
                "generated_record_type": "dropped_rule",
                "generated_record_id": rule.id,
                "drop_reason": "unknown_source_event_id",
                "unknown_event_id": event_id,
                "leakage_fields_used": false,
            }));
            continue;
        }
        let rule_id = rule.id.as_deref().map(safe_id);
        if let Some(rule_id) = rule_id.as_deref() {
            if !generated_rule_ids.insert(rule_id.to_string()) {
                rows.push(json!({
                    "benchmark": &case.benchmark,
                    "case_id": &case.case_id,
                    "extractor_profile": "external-command-v1",
                    "prompt_version": EXTRACTOR_PROMPT_VERSION,
                    "cache_key": cache_key,
                    "cache_hit": cache_hit,
                    "latency_ms": latency_ms,
                    "generated_record_type": "dropped_rule",
                    "generated_record_id": rule_id,
                    "drop_reason": "duplicate_rule_id",
                    "source_event_ids": rule.source_event_ids,
                    "leakage_fields_used": false,
                }));
                continue;
            }
        }
        let source_span_ids = source_span_ids_for_events(ingest, &rule.source_event_ids)?;
        let source_episode_ids = rule
            .source_event_ids
            .iter()
            .map(|event_id| format!("ep_{}", safe_id(event_id)))
            .collect();
        let parsed_action = parse_rule_action(rule.action.as_deref().unwrap_or("derive_value"))?;
        let target_match = parse_rule_target_match(rule.target_match.as_deref())?;
        let record = store.add_rule(finch_memory::RuleInput {
            id: rule_id,
            scope: scope_for_case(case),
            status: MemoryStatus::Active,
            visibility: Visibility::Private,
            policy_tags: Vec::new(),
            trigger_subject_key: canonical_slot_part(&rule.trigger_subject),
            trigger_predicate_key: canonical_slot_part(&rule.trigger_predicate),
            target_subject_key: canonical_slot_part(&rule.target_subject),
            target_predicate_key: canonical_slot_part(&rule.target_predicate),
            trigger_subject: Some(rule.trigger_subject.clone()),
            trigger_predicate: Some(rule.trigger_predicate.clone()),
            target_subject: Some(rule.target_subject.clone()),
            target_predicate: Some(rule.target_predicate.clone()),
            target_match,
            action: parsed_action,
            value_template: rule.value_template.clone(),
            value: rule.value.clone(),
            source_span_ids,
            source_episode_ids,
            valid_from_ms: rule.valid_from_ms,
            valid_to_ms: None,
            confidence: rule.confidence,
        })?;
        rows.push(json!({
            "benchmark": &case.benchmark,
            "case_id": &case.case_id,
            "extractor_profile": "external-command-v1",
            "prompt_version": EXTRACTOR_PROMPT_VERSION,
            "cache_key": cache_key,
            "cache_hit": cache_hit,
            "latency_ms": latency_ms,
            "generated_record_type": "rule",
            "generated_record_id": record.id,
            "canonical_trigger_subject": record.trigger_subject_key,
            "canonical_trigger_predicate": record.trigger_predicate_key,
            "canonical_target_subject": record.target_subject_key,
            "canonical_target_predicate": record.target_predicate_key,
            "source_event_ids": rule.source_event_ids,
            "source_span_ids": record.source_span_ids,
            "leakage_fields_used": false,
        }));
    }
    for application in store.resolve_rules_for_changed_claims(
        &case.case_id,
        &claim_records,
        &known_claim_ids,
        MAX_RULE_MATERIALIZATION_HOPS,
    )? {
        store.append_claim(&application.claim, None)?;
        rows.push(json!({
            "benchmark": &case.benchmark,
            "case_id": &case.case_id,
            "extractor_profile": "external-command-v1",
            "prompt_version": EXTRACTOR_PROMPT_VERSION,
            "cache_key": cache_key,
            "cache_hit": cache_hit,
            "latency_ms": latency_ms,
            "generated_record_type": "derived_claim",
            "generated_record_id": application.claim.id,
            "rule_id": application.rule_id,
            "rule_hop": application.hop,
            "leakage_fields_used": false,
        }));
    }
    for correction in parsed.corrections {
        let operation = parse_correction_operation(&correction.operation)?;
        let input = CorrectionInput {
            id: correction.id.as_deref().map(safe_id),
            scope: scope_for_case(case),
            visibility: Visibility::Private,
            policy_tags: Vec::new(),
            operation,
            target_type: correction.target_type.clone(),
            target_ids: correction
                .target_ids
                .iter()
                .map(|target_id| safe_id(target_id))
                .collect(),
            target_selector: correction.target_selector.clone(),
            new_value: None,
            reason: correction.reason.clone(),
            actor: ActorKind::System,
            authority: CorrectionAuthority::System,
            effective_at_ms: correction.effective_at_ms.or(case.question_time_ms),
            applies_valid_from_ms: None,
            applies_valid_to_ms: None,
            cascade_policy: None,
            metadata_json: Some(json!({"extractor_cache_key": cache_key}).to_string()),
        };
        let record = finch_memory::add_correction(input, correction.effective_at_ms.unwrap_or(0));
        store.add_correction(&record)?;
        rows.push(json!({
            "benchmark": &case.benchmark,
            "case_id": &case.case_id,
            "extractor_profile": "external-command-v1",
            "prompt_version": EXTRACTOR_PROMPT_VERSION,
            "cache_key": cache_key,
            "cache_hit": cache_hit,
            "latency_ms": latency_ms,
            "generated_record_type": "correction",
            "generated_record_id": record.id,
            "target_type": correction.target_type,
            "operation": correction.operation,
            "leakage_fields_used": false,
        }));
    }
    Ok(rows)
}

pub(crate) fn extractor_request(case: &BenchCase) -> Value {
    json!({
        "events": case.events.iter().map(|event| {
            json!({
                "event_id": &event.event_id,
                "session_id": &event.session_id,
                "actor": &event.actor,
                "text": &event.text,
                "event_time_ms": event.event_time_ms,
            })
        }).collect::<Vec<_>>(),
        "response_schema": {
            "claims": [{
                "id": "optional",
                "text": "claim text",
                "subject": "optional stable entity or object",
                "predicate": "optional stable relation or attribute",
                "object_value": "optional current value",
                "claim_kind": "optional preference|fact|event|relationship|constraint|task_state|other",
                "polarity": "optional affirmative|negative|uncertain",
                "derived": "optional boolean, true only when materialized from explicit dependency evidence",
                "source_event_ids": ["event id"],
                "valid_from_ms": "optional integer",
                "valid_to_ms": "optional integer",
                "confidence": "optional number"
            }],
            "rules": [{
                "id": "optional",
                "trigger_subject": "source entity slot subject",
                "trigger_predicate": "source entity slot predicate",
                "target_subject": "dependent entity slot subject",
                "target_predicate": "dependent entity slot predicate",
                "target_match": "optional exact_slot|any_active_slot_for_subject; default exact_slot",
                "action": "derive_value|mark_unsupported",
                "value_template": "optional template using {value}",
                "value": "optional literal value",
                "source_event_ids": ["event id"],
                "valid_from_ms": "optional integer",
                "confidence": "optional number"
            }],
            "corrections": [{
                "id": "optional",
                "operation": "retract|replace|tombstone|restore|forget|mark_stale",
                "target_type": "claim|span",
                "target_ids": ["optional ids"],
                "target_selector": "optional selector",
                "effective_at_ms": "optional integer",
                "reason": "optional string"
            }]
        }
    })
}

fn parse_rule_action(value: &str) -> ZResult<RuleAction> {
    match value {
        "derive_value" => Ok(RuleAction::DeriveValue),
        "mark_unsupported" => Ok(RuleAction::MarkUnsupported),
        other => Err(Status::invalid_argument(format!(
            "unknown rule action `{other}`"
        ))),
    }
}

pub(crate) fn source_span_ids_for_events(
    ingest: &IngestCaseOutput,
    event_ids: &[String],
) -> ZResult<Vec<String>> {
    let mut ids = Vec::new();
    for event_id in event_ids {
        let span_ids = ingest.span_ids_by_event_id.get(event_id).ok_or_else(|| {
            Status::invalid_argument(format!(
                "extractor response references unknown event_id {event_id}"
            ))
        })?;
        ids.extend(span_ids.iter().cloned());
    }
    ids.sort();
    ids.dedup();
    Ok(ids)
}

fn first_unknown_event_id<'a>(
    ingest: &IngestCaseOutput,
    event_ids: &'a [String],
) -> Option<&'a str> {
    event_ids
        .iter()
        .find(|event_id| !ingest.span_ids_by_event_id.contains_key(*event_id))
        .map(String::as_str)
}

pub(crate) fn parse_correction_operation(value: &str) -> ZResult<CorrectionOperation> {
    match value {
        "assert" => Ok(CorrectionOperation::Assert),
        "retract" => Ok(CorrectionOperation::Retract),
        "replace" => Ok(CorrectionOperation::Replace),
        "tombstone" => Ok(CorrectionOperation::Tombstone),
        "restore" => Ok(CorrectionOperation::Restore),
        "forget" => Ok(CorrectionOperation::Forget),
        "merge" => Ok(CorrectionOperation::Merge),
        "split" => Ok(CorrectionOperation::Split),
        "mark_stale" => Ok(CorrectionOperation::MarkStale),
        other => Err(Status::invalid_argument(format!(
            "unknown extractor correction operation: {other}"
        ))),
    }
}

pub(crate) fn parse_rule_target_match(value: Option<&str>) -> ZResult<finch_memory::RuleTargetMatch> {
    match value.unwrap_or("exact_slot") {
        "exact_slot" | "" => Ok(finch_memory::RuleTargetMatch::ExactSlot),
        "any_active_slot_for_subject" => {
            Ok(finch_memory::RuleTargetMatch::AnyActiveSlotForSubject)
        }
        other => Err(Status::invalid_argument(format!(
            "unknown extractor rule target_match: {other}"
        ))),
    }
}

pub(crate) fn parse_claim_kind(value: Option<&str>) -> ZResult<ClaimKind> {
    match value.unwrap_or("other") {
        "preference" => Ok(ClaimKind::Preference),
        "fact" => Ok(ClaimKind::Fact),
        "event" => Ok(ClaimKind::Event),
        "relationship" => Ok(ClaimKind::Relationship),
        "constraint" => Ok(ClaimKind::Constraint),
        "task_state" => Ok(ClaimKind::TaskState),
        "other" | "" => Ok(ClaimKind::Other),
        other => Err(Status::invalid_argument(format!(
            "unknown extractor claim kind: {other}"
        ))),
    }
}

pub(crate) fn parse_claim_polarity(value: Option<&str>) -> ZResult<ClaimPolarity> {
    match value.unwrap_or("affirmative") {
        "affirmative" | "" => Ok(ClaimPolarity::Affirmative),
        "negative" => Ok(ClaimPolarity::Negative),
        "uncertain" => Ok(ClaimPolarity::Uncertain),
        other => Err(Status::invalid_argument(format!(
            "unknown extractor claim polarity: {other}"
        ))),
    }
}

pub(crate) fn rerank_hits(
    case: &BenchCase,
    config: &BenchmarkRunConfig,
    hits: &[SpanSearchHit],
) -> ZResult<Vec<SpanSearchHit>> {
    let Some(command) = config.rerank_command.as_deref() else {
        return Ok(hits.to_vec());
    };
    let cache_dir = config
        .rerank_cache_dir
        .as_ref()
        .ok_or_else(|| Status::invalid_argument("rerank cache directory is not configured"))?;
    fs::create_dir_all(cache_dir).map_err(Status::from)?;
    let request = rerank_request(case, hits);
    let request_hash = value_hash(&request);
    let cache_key = format!(
        "{}_{}_{}_{:016x}",
        RERANK_PROMPT_VERSION,
        case.benchmark,
        safe_id(&case.case_id),
        request_hash
    );
    let (response, _, _) = read_or_run_cached_command(
        cache_dir,
        &cache_key,
        "reranker",
        RERANK_PROMPT_VERSION,
        &request,
        Some(command),
        "reranker cache miss; pass --rerank-command to fill cache",
    )?;
    apply_rerank_response(hits, &response)
}

pub(crate) fn rerank_request(case: &BenchCase, hits: &[SpanSearchHit]) -> Value {
    json!({
        "question": &case.question,
        "candidates": hits.iter().map(|hit| {
            json!({
                "id": &hit.span.id,
                "text": &hit.span.text,
                "score": hit.score,
                "source_id": &hit.span.source_id,
                "span_index": hit.span.span_index,
            })
        }).collect::<Vec<_>>(),
        "response_schema": {
            "ordered_ids": ["span_id"],
            "scores": {"span_id": "number"}
        }
    })
}

pub(crate) fn apply_rerank_response(
    hits: &[SpanSearchHit],
    response: &Value,
) -> ZResult<Vec<SpanSearchHit>> {
    if let Some(ids) = response.get("ordered_ids").and_then(Value::as_array) {
        let ordered_ids = ids
            .iter()
            .filter_map(Value::as_str)
            .map(str::to_string)
            .collect::<Vec<_>>();
        return Ok(order_hits_by_ids(hits, &ordered_ids));
    }
    if let Some(scores) = response.get("scores").and_then(Value::as_object) {
        let mut out = hits.to_vec();
        out.sort_by(|a, b| {
            score_for_id(scores, &b.span.id)
                .partial_cmp(&score_for_id(scores, &a.span.id))
                .unwrap_or(std::cmp::Ordering::Equal)
                .then_with(|| a.span.id.cmp(&b.span.id))
        });
        return Ok(out);
    }
    Err(Status::invalid_argument(
        "reranker response must contain ordered_ids or scores",
    ))
}

pub(crate) fn order_hits_by_ids(
    hits: &[SpanSearchHit],
    ordered_ids: &[String],
) -> Vec<SpanSearchHit> {
    let mut used = HashSet::new();
    let mut out = Vec::with_capacity(hits.len());
    for id in ordered_ids {
        if let Some(hit) = hits.iter().find(|hit| hit.span.id == *id) {
            if used.insert(hit.span.id.clone()) {
                out.push(hit.clone());
            }
        }
    }
    for hit in hits {
        if used.insert(hit.span.id.clone()) {
            out.push(hit.clone());
        }
    }
    out
}

pub(crate) fn score_for_id(scores: &serde_json::Map<String, Value>, id: &str) -> f64 {
    scores
        .get(id)
        .and_then(Value::as_f64)
        .unwrap_or(f64::NEG_INFINITY)
}

pub(crate) fn validate_write_policy(config: &BenchmarkRunConfig) -> ZResult<()> {
    match config.write_policy.as_str() {
        "raw-only" => Ok(()),
        other => Err(Status::invalid_argument(format!(
            "unknown write policy: {other}"
        ))),
    }
}

pub(crate) fn packs_claims(config: &BenchmarkRunConfig) -> bool {
    config.extractor_command.is_some()
}

pub(crate) fn episode_input_for_event(
    case: &BenchCase,
    event: &BenchEvent,
    index: usize,
) -> EpisodeInput {
    EpisodeInput {
        id: Some(format!("ep_{}", safe_id(&event.event_id))),
        scope: scope_for_case(case),
        visibility: Visibility::Private,
        policy_tags: Vec::new(),
        source_kind: SourceKind::UserMessage,
        actor: actor_kind(&event.actor),
        sequence_no: index as i64,
        event_time_ms: event.event_time_ms,
        valid_from_ms: event.event_time_ms,
        valid_to_ms: None,
        raw_text: event.text.clone(),
        blob_ref: None,
        mime_type: Some("text/plain".to_string()),
        causal_parent_ids: Vec::new(),
        metadata_json: Some(event.metadata.to_string()),
    }
}
