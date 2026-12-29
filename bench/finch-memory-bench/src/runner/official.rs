use super::*;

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
        let row: Value = serde_json::from_str(line).unwrap_or(Value::Null);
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
            let row: Value = serde_json::from_str(line).unwrap_or(Value::Null);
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
    let mut completed = 0usize;
    let all_outputs = if config.benchmark == BenchmarkKind::EnterpriseRag {
        vec![run_enterpriserag_outputs(&cases, config, &embeddings)?]
    } else {
        run_memory_streams_concurrently(&cases, config, &embeddings)?
    };
    for stream_outputs in all_outputs {
        for output in stream_outputs {
            completed += 1;
            report_case_progress(config, completed, total);
            for row in output.rows {
                write_jsonl_row(&mut writer, &row)?;
            }
        }
    }
    writer.flush().map_err(Status::from)
}

fn report_case_progress(config: &BenchmarkRunConfig, completed: usize, total: usize) {
    if completed == 1 || completed.is_multiple_of(25) || completed == total {
        eprintln!(
            "running {} case {}/{}",
            config.benchmark.as_str(),
            completed,
            total
        );
    }
}

fn write_jsonl_row<T: Serialize>(writer: &mut BufWriter<File>, row: &T) -> ZResult<()> {
    serde_json::to_writer(&mut *writer, row).map_err(|err| Status::internal(err.to_string()))?;
    writer.write_all(b"\n").map_err(Status::from)
}

pub(crate) fn run_benchmark_artifact_jsonl(
    config: &BenchmarkRunConfig,
    contexts_path: &Path,
    projection_traces_path: &Path,
    extractions_path: &Path,
) -> ZResult<()> {
    validate_write_policy(config)?;
    let cases = load_benchmark_cases_limited(config.benchmark, &config.input_path, config.limit)?;
    let embeddings = EmbeddingLookup::load(config)?;
    for path in [
        config.output_path.as_path(),
        contexts_path,
        projection_traces_path,
        extractions_path,
    ] {
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent).map_err(Status::from)?;
        }
    }
    fs::create_dir_all(&config.work_dir).map_err(Status::from)?;

    let rows_staging_path = staging_path(&config.output_path)?;
    let contexts_staging_path = staging_path(contexts_path)?;
    let projection_traces_staging_path = staging_path(projection_traces_path)?;
    let extractions_staging_path = staging_path(extractions_path)?;
    let mut writers = ArtifactWriters::create(
        &rows_staging_path,
        &contexts_staging_path,
        &projection_traces_staging_path,
        &extractions_staging_path,
    )?;
    let total = cases.len();
    let mut completed = 0usize;
    let all_outputs = if config.benchmark == BenchmarkKind::EnterpriseRag {
        vec![run_enterpriserag_outputs(&cases, config, &embeddings)?]
    } else {
        run_memory_streams_concurrently(&cases, config, &embeddings)?
    };
    for stream_outputs in all_outputs {
        for output in stream_outputs {
            completed += 1;
            report_case_progress(config, completed, total);
            writers.write_output(output)?;
        }
    }
    writers.finish()?;
    fs::rename(rows_staging_path, &config.output_path).map_err(Status::from)?;
    fs::rename(contexts_staging_path, contexts_path).map_err(Status::from)?;
    fs::rename(projection_traces_staging_path, projection_traces_path).map_err(Status::from)?;
    fs::rename(extractions_staging_path, extractions_path).map_err(Status::from)
}

struct ArtifactWriters {
    rows: BufWriter<File>,
    contexts: BufWriter<File>,
    projection_traces: BufWriter<File>,
    extractions: BufWriter<File>,
}

impl ArtifactWriters {
    fn create(
        rows_path: &Path,
        contexts_path: &Path,
        projection_traces_path: &Path,
        extractions_path: &Path,
    ) -> ZResult<Self> {
        let rows_file = File::create(rows_path).map_err(Status::from)?;
        let contexts_file = File::create(contexts_path).map_err(Status::from)?;
        let projection_traces_file = File::create(projection_traces_path).map_err(Status::from)?;
        let extractions_file = File::create(extractions_path).map_err(Status::from)?;
        Ok(Self {
            rows: BufWriter::new(rows_file),
            contexts: BufWriter::new(contexts_file),
            projection_traces: BufWriter::new(projection_traces_file),
            extractions: BufWriter::new(extractions_file),
        })
    }

    fn write_output(&mut self, output: BenchCaseOutput) -> ZResult<()> {
        for row in output.rows {
            write_jsonl_row(&mut self.rows, &row)?;
        }
        for context in output.contexts {
            write_jsonl_row(&mut self.contexts, &context)?;
        }
        for trace in output.projection_traces {
            write_jsonl_row(&mut self.projection_traces, &trace)?;
        }
        for row in output.extraction_rows {
            write_jsonl_row(&mut self.extractions, &row)?;
        }
        Ok(())
    }

    fn finish(self) -> ZResult<()> {
        let Self {
            mut rows,
            mut contexts,
            mut projection_traces,
            mut extractions,
        } = self;
        rows.flush().map_err(Status::from)?;
        contexts.flush().map_err(Status::from)?;
        projection_traces.flush().map_err(Status::from)?;
        extractions.flush().map_err(Status::from)?;
        drop(rows);
        drop(contexts);
        drop(projection_traces);
        drop(extractions);
        Ok(())
    }
}

fn staging_path(path: &Path) -> ZResult<PathBuf> {
    let file_name = path
        .file_name()
        .ok_or_else(|| Status::invalid_argument("artifact output path has no file name"))?;
    let mut staging_name = file_name.to_os_string();
    staging_name.push(".partial");
    Ok(path.with_file_name(staging_name))
}

pub fn run_benchmark_artifact_dir(config: &BenchmarkRunConfig, run_dir: &Path) -> ZResult<()> {
    prepare_benchmark_artifact_dir(config, run_dir)?;
    retrieve_benchmark_artifact_dir(run_dir)?;
    score_benchmark_artifact_dir(run_dir)
}

fn stage_run_dir_paths(staged: &mut BenchmarkRunConfig, run_dir: &Path) {
    staged.output_path = run_dir.join("retrieval").join("retrieval_rows.jsonl");
    staged.work_dir = run_dir.join("work");
    staged.rerank_cache_dir = Some(run_dir.join("caches").join("llm"));
    staged.query_expander_cache_dir = Some(run_dir.join("caches").join("llm"));
    staged.retrieval_gap_cache_dir = Some(run_dir.join("caches").join("llm"));
    staged.hypothetical_answer_cache_dir = Some(run_dir.join("caches").join("llm"));
    staged.source_rerank_cache_dir = Some(run_dir.join("caches").join("llm"));
    staged.extractor_cache_dir = Some(run_dir.join("caches").join("llm"));
}

pub fn prepare_benchmark_artifact_dir(config: &BenchmarkRunConfig, run_dir: &Path) -> ZResult<()> {
    let mut staged = config.clone();
    stage_run_dir_paths(&mut staged, run_dir);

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
        &run_manifest(&staged, config_hash, &dataset_manifest),
    )
}

fn run_manifest(staged: &BenchmarkRunConfig, config_hash: u64, dataset_manifest: &Value) -> Value {
    json!({
        "run_id": format!("{}-{}", staged.benchmark.as_str(), now_ms()),
        "harness": "finch-memory-bench-v1",
        "finch_memory_schema": "v1",
        "benchmark": staged.benchmark.as_str(),
        "config_hash": format!("{:016x}", config_hash),
        "dataset": dataset_manifest,
        "artifacts": {
            "retrieval_rows": "retrieval/retrieval_rows.jsonl",
            "packed_contexts": "packing/packed_contexts.jsonl",
            "projection_traces": "packing/projection_traces.jsonl",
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
    })
}

pub fn retrieve_benchmark_artifact_dir(run_dir: &Path) -> ZResult<()> {
    let mut staged = config_from_run_dir(run_dir)?;
    stage_run_dir_paths(&mut staged, run_dir);
    let contexts_path = run_dir.join("packing").join("packed_contexts.jsonl");
    let projection_traces_path = run_dir.join("packing").join("projection_traces.jsonl");
    let extractions_path = run_dir.join("ingest").join("extractions.jsonl");
    let started_at_ms = now_ms();
    write_stage_manifest(
        run_dir,
        "retrieve",
        "running",
        &json!({ "started_at_ms": started_at_ms }),
    )?;
    if let Err(error) = run_benchmark_artifact_jsonl(
        &staged,
        &contexts_path,
        &projection_traces_path,
        &extractions_path,
    ) {
        let finished_at_ms = now_ms();
        let _ = write_stage_manifest(
            run_dir,
            "retrieve",
            "failed",
            &json!({
                "started_at_ms": started_at_ms,
                "finished_at_ms": finished_at_ms,
                "duration_ms": finished_at_ms.saturating_sub(started_at_ms),
                "error": error.to_string(),
            }),
        );
        return Err(error);
    }
    let finished_at_ms = now_ms();
    if staged.benchmark != BenchmarkKind::EnterpriseRag {
        let _ = fs::remove_dir_all(&staged.work_dir);
    }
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
            "projection_traces_path": "packing/projection_traces.jsonl",
            "extractions_path": "ingest/extractions.jsonl",
            "rows_hash": format!("{:016x}", hash_path(&staged.output_path)?),
            "packed_contexts_hash": format!("{:016x}", hash_path(&contexts_path)?),
            "projection_traces_hash": format!("{:016x}", hash_path(&projection_traces_path)?),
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
        .filter(|context| answer_mode.is_none_or(|mode| context.mode == mode))
        .collect::<Vec<_>>();
    if contexts
        .iter()
        .any(|context| context.benchmark == BenchmarkKind::EnterpriseRag.as_str())
    {
        if answer_mode.is_none() {
            return Err(Status::invalid_argument(
                "EnterpriseRAG answer requires --answer-mode so each question has one answer",
            ));
        }
        let unique_cases = contexts
            .iter()
            .map(|context| context.case_id.as_str())
            .collect::<BTreeSet<_>>();
        if contexts.len() != unique_cases.len() {
            return Err(Status::invalid_argument(
                "EnterpriseRAG answer requires exactly one configured token budget",
            ));
        }
    }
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
    let mut seen = BTreeMap::<&str, usize>::new();
    let ordinals = contexts
        .iter()
        .map(|context| {
            let next = seen.entry(context.case_id.as_str()).or_insert(0);
            *next += 1;
            *next - 1
        })
        .collect::<Vec<_>>();
    let ordinals = &ordinals;
    if workers <= 1 || contexts.len() <= 1 {
        let mut out = Vec::with_capacity(contexts.len());
        for (idx, context) in contexts.iter().enumerate() {
            out.push(answer_one_context(
                idx,
                context,
                cache_dir,
                reader_command,
                ordinals[idx],
            )?);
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
                    let _ = tx.send(answer_one_context(
                        *idx,
                        context,
                        cache_dir,
                        reader_command,
                        ordinals[*idx],
                    ));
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
    ordinal: usize,
) -> ZResult<AnsweredContext> {
    let _command_case = enter_command_case(&context.case_id, None, Some(ordinal));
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
        support: context.context.support.clone(),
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
        .any(|answer| matches!(answer.benchmark.as_str(), "meme" | "enterpriserag"))
    {
        return Err(Status::invalid_argument(
            "local judge is unavailable for MEME and EnterpriseRAG; export answers and run the official evaluator",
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
        let target = JudgeTarget {
            context,
            labels,
            answer,
        };
        for eval in judge_eval_questions(context, labels) {
            let row = judge_one_eval(&target, eval, &cache_dir, judge_command, &mut requests)?;
            write_jsonl_row(&mut outputs, &row)?;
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

fn judge_eval_questions(
    context: &BenchPackedContextRow,
    labels: &BenchCase,
) -> Vec<BenchEvalQuestion> {
    if context.benchmark == BenchmarkKind::Memora.as_str() {
        labels.eval_questions.clone()
    } else if context.benchmark == BenchmarkKind::Meme.as_str() {
        vec![BenchEvalQuestion {
            id: "answer_correctness".to_string(),
            question: "Is the model answer correct for this MEME question?".to_string(),
            expected_answer: labels.answer.clone().unwrap_or_default(),
            evaluation_type: labels.task_type.clone(),
        }]
    } else if context.benchmark == BenchmarkKind::MemoryStress.as_str() {
        vec![BenchEvalQuestion {
            id: "answer_correctness".to_string(),
            question: "Is the model answer correct for the reference answer?".to_string(),
            expected_answer: "yes".to_string(),
            evaluation_type: format!("phase_{}", labels.checkpoint_sequence + 1),
        }]
    } else {
        vec![BenchEvalQuestion {
            id: "answer_correctness".to_string(),
            question: "Is the model answer correct for the reference answer?".to_string(),
            expected_answer: "yes".to_string(),
            evaluation_type: "answer_correctness".to_string(),
        }]
    }
}

struct JudgeTarget<'a> {
    context: &'a BenchPackedContextRow,
    labels: &'a BenchCase,
    answer: &'a BenchReaderOutputRow,
}

fn judge_one_eval(
    target: &JudgeTarget,
    eval: BenchEvalQuestion,
    cache_dir: &Path,
    judge_command: Option<&str>,
    requests: &mut BufWriter<File>,
) -> ZResult<BenchJudgeOutputRow> {
    let JudgeTarget {
        context,
        labels,
        answer,
    } = *target;
    let request = judge_request(context, labels, answer, &eval);
    let request_hash = value_hash(&request);
    let cache_key = judge_cache_key(answer, &eval, request_hash);
    write_jsonl_row(
        requests,
        &json!({
            "cache_key": cache_key,
            "request_hash": format!("{:016x}", request_hash),
            "request": request,
        }),
    )?;

    let (response, cache_hit, latency_ms) =
        read_or_run_judge(cache_dir, &cache_key, &request, judge_command)?;
    let judge_answer = judge_answer(&response);
    let correct = judge_correct(context, &eval, &response);
    Ok(BenchJudgeOutputRow {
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
    })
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
