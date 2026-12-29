use super::*;

mod metrics;
mod model;

use crate::runner::episode_input_for_event;
pub(crate) use metrics::*;
pub(crate) use model::*;

pub(crate) fn score_context(
    case: &BenchCase,
    packed: &CompiledMemoryContext,
) -> ContextBenchMetrics {
    let positive_hits = case
        .positive_evidence_terms
        .iter()
        .filter(|term| contains_folded(&packed.body, term))
        .count();
    let negative_hits = case
        .negative_evidence_terms
        .iter()
        .filter(|term| contains_folded(&packed.body, term))
        .count();
    ContextBenchMetrics {
        packed_tokens: packed.estimated_tokens,
        included_items: packed.included.len(),
        truncated: packed.truncated,
        positive_context_recall: ratio(positive_hits, case.positive_evidence_terms.len()),
        negative_context_pass_rate: if case.negative_evidence_terms.is_empty() {
            1.0
        } else {
            1.0 - ratio(negative_hits, case.negative_evidence_terms.len())
        },
        stale_context_hit_count: negative_hits,
    }
}

pub(crate) fn read_rows(path: &Path) -> ZResult<Vec<BenchJsonlRow>> {
    let text = fs::read_to_string(path).map_err(Status::from)?;
    text.lines()
        .filter(|line| !line.trim().is_empty())
        .map(|line| serde_json::from_str(line).map_err(|err| Status::internal(err.to_string())))
        .collect()
}

pub(crate) fn read_context_rows(path: &Path) -> ZResult<Vec<BenchPackedContextRow>> {
    let text = fs::read_to_string(path).map_err(Status::from)?;
    text.lines()
        .filter(|line| !line.trim().is_empty())
        .map(|line| serde_json::from_str(line).map_err(|err| Status::internal(err.to_string())))
        .collect()
}

pub(crate) fn read_answer_rows(path: &Path) -> ZResult<Vec<BenchReaderOutputRow>> {
    let text = fs::read_to_string(path).map_err(Status::from)?;
    text.lines()
        .filter(|line| !line.trim().is_empty())
        .map(|line| serde_json::from_str(line).map_err(|err| Status::internal(err.to_string())))
        .collect()
}

pub(crate) fn read_judgment_rows(path: &Path) -> ZResult<Vec<BenchJudgeOutputRow>> {
    let text = fs::read_to_string(path).map_err(Status::from)?;
    text.lines()
        .filter(|line| !line.trim().is_empty())
        .map(|line| serde_json::from_str(line).map_err(|err| Status::internal(err.to_string())))
        .collect()
}

pub(crate) fn case_labels_by_id(run_dir: &Path) -> ZResult<BTreeMap<String, BenchCase>> {
    let config = config_from_run_dir(run_dir)?;
    Ok(
        load_benchmark_cases_limited(config.benchmark, &config.input_path, config.limit)?
            .into_iter()
            .map(|case| (case.case_id.clone(), case))
            .collect(),
    )
}

pub(crate) fn read_embedding_cache(path: &Path) -> ZResult<(usize, BTreeMap<String, Vec<f32>>)> {
    let text = fs::read_to_string(path).map_err(Status::from)?;
    let mut dim = None;
    let mut out = BTreeMap::new();
    for (line_no, line) in text.lines().enumerate() {
        if line.trim().is_empty() {
            continue;
        }
        let value: Value = serde_json::from_str(line).map_err(|err| {
            Status::invalid_argument(format!(
                "invalid embedding cache JSON at line {}: {err}",
                line_no + 1
            ))
        })?;
        let key = embedding_cache_key(&value, line_no + 1)?;
        let vector = embedding_vector(&value, line_no + 1)?;
        if let Some(expected) = dim {
            if vector.len() != expected {
                return Err(Status::invalid_argument(format!(
                    "embedding cache line {} has dimension {}, expected {}",
                    line_no + 1,
                    vector.len(),
                    expected
                )));
            }
        } else {
            dim = Some(vector.len());
        }
        if let Some(existing) = out.insert(key, vector.clone()) {
            if existing != vector {
                return Err(Status::invalid_argument(format!(
                    "embedding cache line {} duplicates a text hash with a different vector",
                    line_no + 1
                )));
            }
        }
    }
    let dim = dim.ok_or_else(|| Status::invalid_argument("embedding cache is empty"))?;
    Ok((dim, out))
}

pub(crate) fn embedding_cache_key(value: &Value, line_no: usize) -> ZResult<String> {
    string_field(value, "text_hash")
        .or_else(|| string_field(value, "normalized_text_hash"))
        .or_else(|| string_field(value, "text").map(|text| text_hash(&text)))
        .ok_or_else(|| {
            Status::invalid_argument(format!(
                "embedding cache line {line_no} missing text_hash or text"
            ))
        })
}

pub(crate) fn embedding_vector(value: &Value, line_no: usize) -> ZResult<Vec<f32>> {
    let values = value
        .get("vector")
        .and_then(Value::as_array)
        .ok_or_else(|| {
            Status::invalid_argument(format!("embedding cache line {line_no} missing vector"))
        })?;
    if values.is_empty() {
        return Err(Status::invalid_argument(format!(
            "embedding cache line {line_no} has empty vector"
        )));
    }
    values
        .iter()
        .map(|value| {
            let number = value.as_f64().ok_or_else(|| {
                Status::invalid_argument(format!(
                    "embedding cache line {line_no} vector must be numeric"
                ))
            })?;
            if !number.is_finite() {
                return Err(Status::invalid_argument(format!(
                    "embedding cache line {line_no} vector contains non-finite value"
                )));
            }
            Ok(number as f32)
        })
        .collect()
}

pub(crate) fn write_embedding_inputs(config: &BenchmarkRunConfig, path: &Path) -> ZResult<()> {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent).map_err(Status::from)?;
    }
    let cases = load_benchmark_cases_limited(config.benchmark, &config.input_path, config.limit)?;
    let mut seen = BTreeSet::new();
    let mut writer = BufWriter::new(File::create(path).map_err(Status::from)?);
    if config.benchmark == BenchmarkKind::EnterpriseRag {
        for case in &cases {
            write_embedding_input(&mut writer, &mut seen, &case.question)?;
        }
        let sources = enterpriserag_sources_dir(&config.input_path)?;
        for document_path in collect_enterpriserag_document_paths(&config.input_path)? {
            let Some(document) = load_enterpriserag_document(&sources, &document_path)? else {
                continue;
            };
            let ingested = ingest_episode(
                EpisodeInput {
                    id: Some(document.document_id),
                    scope: MemoryScope::new("memory"),
                    visibility: Visibility::Shared,
                    policy_tags: Vec::new(),
                    source_kind: SourceKind::Import,
                    actor: ActorKind::External,
                    sequence_no: 0,
                    event_time_ms: None,
                    valid_from_ms: None,
                    valid_to_ms: None,
                    raw_text: document.text,
                    blob_ref: None,
                    mime_type: Some("text/plain".to_string()),
                    causal_parent_ids: Vec::new(),
                    metadata_json: None,
                },
                0,
                &ChunkOptions::default(),
            );
            for span in ingested.spans {
                write_embedding_input(&mut writer, &mut seen, &span.text)?;
            }
        }
        return writer.flush().map_err(Status::from);
    }
    for case in &cases {
        write_embedding_input(&mut writer, &mut seen, &case.question)?;
        for (i, event) in case.events.iter().enumerate() {
            let input = episode_input_for_event(case, event, i);
            let ingested = ingest_episode(
                input,
                event.event_time_ms.unwrap_or(i as i64),
                &ChunkOptions::default(),
            );
            for span in ingested.spans {
                write_embedding_input(&mut writer, &mut seen, &span.text)?;
            }
        }
    }
    writer.flush().map_err(Status::from)
}

pub(crate) fn write_embedding_input(
    writer: &mut BufWriter<File>,
    seen: &mut BTreeSet<String>,
    text: &str,
) -> ZResult<()> {
    let hash = text_hash(text);
    if !seen.insert(hash.clone()) {
        return Ok(());
    }
    serde_json::to_writer(
        &mut *writer,
        &json!({
            "text_hash": hash,
            "text": text,
        }),
    )
    .map_err(|err| Status::internal(err.to_string()))?;
    writer.write_all(b"\n").map_err(Status::from)
}

pub(crate) fn dataset_manifest(path: &Path) -> ZResult<Value> {
    let metadata = fs::metadata(path).map_err(Status::from)?;
    Ok(json!({
        "path": path.display().to_string(),
        "kind": if metadata.is_dir() { "directory" } else { "file" },
        "size_bytes": metadata.len(),
        "fnv1a64": format!("{:016x}", hash_path(path)?),
    }))
}

pub(crate) fn now_ms() -> u128 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_millis()
}

pub(crate) fn hash_path(path: &Path) -> ZResult<u64> {
    if fs::metadata(path).map_err(Status::from)?.is_dir() {
        let mut files = Vec::new();
        collect_files(path, &mut files)?;
        files.sort();
        let mut hash = 0xcbf29ce484222325u64;
        for file in files {
            let rel = file
                .strip_prefix(path)
                .unwrap_or(&file)
                .display()
                .to_string();
            update_fnv1a(&mut hash, rel.as_bytes());
            update_fnv1a(&mut hash, b"\0");
            hash_file_into(&file, &mut hash)?;
        }
        Ok(hash)
    } else {
        let mut hash = 0xcbf29ce484222325u64;
        hash_file_into(path, &mut hash)?;
        Ok(hash)
    }
}

pub(crate) fn collect_files(path: &Path, out: &mut Vec<PathBuf>) -> ZResult<()> {
    for entry in fs::read_dir(path).map_err(Status::from)? {
        let path = entry.map_err(Status::from)?.path();
        if path.is_dir() {
            collect_files(&path, out)?;
        } else if path.is_file() {
            out.push(path);
        }
    }
    Ok(())
}

pub(crate) fn hash_file_into(path: &Path, hash: &mut u64) -> ZResult<()> {
    let mut reader = BufReader::new(File::open(path).map_err(Status::from)?);
    let mut buf = [0u8; 64 * 1024];
    loop {
        let n = reader.read(&mut buf).map_err(Status::from)?;
        if n == 0 {
            return Ok(());
        }
        update_fnv1a(hash, &buf[..n]);
    }
}

pub(crate) fn update_fnv1a(hash: &mut u64, bytes: &[u8]) {
    for byte in bytes {
        *hash ^= u64::from(*byte);
        *hash = hash.wrapping_mul(0x100000001b3);
    }
}

pub(crate) fn write_json(path: &Path, value: &Value) -> ZResult<()> {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent).map_err(Status::from)?;
    }
    let mut file = File::create(path).map_err(Status::from)?;
    serde_json::to_writer_pretty(&mut file, value)
        .map_err(|err| Status::internal(err.to_string()))?;
    file.write_all(b"\n").map_err(Status::from)
}

pub(crate) fn write_report(
    path: &Path,
    config: &BenchmarkRunConfig,
    metrics: &Value,
) -> ZResult<()> {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent).map_err(Status::from)?;
    }
    let mut file = File::create(path).map_err(Status::from)?;
    write_report_retrieval(&mut file, config, metrics)?;
    if config.benchmark == BenchmarkKind::LongMemEval {
        if let Some(modes) = metrics["judgments"]["longmemeval"]["by_mode"].as_object() {
            write_accuracy_table(&mut file, "LongMemEval Judgment By Mode", "Mode", modes)?;
        }
    }
    if config.benchmark == BenchmarkKind::Memora {
        if let Some(modes) = metrics["memora"]["by_mode"]
            .as_object()
            .or_else(|| metrics["judgments"]["memora"]["by_mode"].as_object())
        {
            write_memora_by_mode_table(&mut file, modes)?;
        }
    }
    if config.benchmark == BenchmarkKind::Meme {
        if let Some(modes) = metrics["meme"]["by_mode"]
            .as_object()
            .or_else(|| metrics["judgments"]["meme"]["by_mode"].as_object())
        {
            write_accuracy_table(&mut file, "MEME Judgment By Mode", "Mode", modes)?;
        }
        if let Some(tasks) = metrics["meme"]["by_task_type"].as_object() {
            write_accuracy_table(&mut file, "MEME Task Breakdown", "Task", tasks)?;
        }
    }
    if config.benchmark == BenchmarkKind::MemoryStress {
        write_memorystress_report_sections(&mut file, &metrics["judgments"]["memorystress"])?;
    }
    Ok(())
}

fn write_report_retrieval(
    file: &mut File,
    config: &BenchmarkRunConfig,
    metrics: &Value,
) -> ZResult<()> {
    writeln!(file, "# Finch Memory Benchmark Report").map_err(Status::from)?;
    writeln!(file).map_err(Status::from)?;
    writeln!(file, "- Benchmark: `{}`", config.benchmark.as_str()).map_err(Status::from)?;
    writeln!(file, "- Rows: {}", metrics["row_count"]).map_err(Status::from)?;
    writeln!(file, "- Cases: {}", metrics["case_count"]).map_err(Status::from)?;
    writeln!(file, "- Embedding profile: `{}`", embedding_profile(config)).map_err(Status::from)?;
    writeln!(file).map_err(Status::from)?;
    writeln!(file, "## Retrieval At Reference Budget").map_err(Status::from)?;
    writeln!(file).map_err(Status::from)?;
    writeln!(
        file,
        "| Mode | Recall | MRR | NDCG | Exact Miss | Query p95 |"
    )
    .map_err(Status::from)?;
    writeln!(file, "|---|---:|---:|---:|---:|---:|").map_err(Status::from)?;
    let Some(modes) = metrics["retrieval"]["by_mode_at_reference_budget"].as_object() else {
        return Ok(());
    };
    for (mode, row) in modes {
        writeln!(
            file,
            "| {} | {:.4} | {:.4} | {:.4} | {:.4} | {} ms |",
            mode,
            row["recall_at_k"].as_f64().unwrap_or(0.0),
            row["mrr"].as_f64().unwrap_or(0.0),
            row["ndcg_at_k"].as_f64().unwrap_or(0.0),
            row["exact_token_miss_rate"].as_f64().unwrap_or(0.0),
            row["query_ms_p95"].as_u64().unwrap_or(0)
        )
        .map_err(Status::from)?;
    }
    Ok(())
}

fn write_memorystress_report_sections(file: &mut File, judgments: &Value) -> ZResult<()> {
    if let Some(modes) = judgments["by_mode"].as_object() {
        write_accuracy_table(file, "MemoryStress Judgment By Mode", "Mode", modes)?;
    }
    if let Some(tasks) = judgments["by_task_type"].as_object() {
        write_accuracy_table(file, "MemoryStress Question Type", "Type", tasks)?;
    }
    if let Some(phases) = judgments["by_phase"].as_object() {
        write_accuracy_table(file, "MemoryStress Phase", "Phase", phases)?;
    }
    Ok(())
}

fn write_memora_by_mode_table(
    file: &mut File,
    modes: &serde_json::Map<String, Value>,
) -> ZResult<()> {
    writeln!(file).map_err(Status::from)?;
    writeln!(file, "## Memora Judgment By Mode").map_err(Status::from)?;
    writeln!(file).map_err(Status::from)?;
    writeln!(
        file,
        "| Mode | Rows | FAMA | MPA | FAA | Subquestion Accuracy |"
    )
    .map_err(Status::from)?;
    writeln!(file, "|---|---:|---:|---:|---:|---:|").map_err(Status::from)?;
    for (mode, row) in modes {
        writeln!(
            file,
            "| {} | {} | {:.4} | {:.4} | {:.4} | {:.4} |",
            mode,
            row["rows"].as_u64().unwrap_or(0),
            row["fama"].as_f64().unwrap_or(0.0),
            row["mpa"].as_f64().unwrap_or(0.0),
            row["faa"].as_f64().unwrap_or(0.0),
            row["subquestion_accuracy"].as_f64().unwrap_or(0.0)
        )
        .map_err(Status::from)?;
    }
    Ok(())
}

fn write_accuracy_table(
    file: &mut File,
    title: &str,
    label: &str,
    groups: &serde_json::Map<String, Value>,
) -> ZResult<()> {
    writeln!(file).map_err(Status::from)?;
    writeln!(file, "## {title}").map_err(Status::from)?;
    writeln!(file).map_err(Status::from)?;
    writeln!(file, "| {label} | Rows | Accuracy |").map_err(Status::from)?;
    writeln!(file, "|---|---:|---:|").map_err(Status::from)?;
    for (group, row) in groups {
        writeln!(
            file,
            "| {} | {} | {:.4} |",
            group,
            row["rows"].as_u64().unwrap_or(0),
            row["accuracy"].as_f64().unwrap_or(0.0)
        )
        .map_err(Status::from)?;
    }
    Ok(())
}

pub(crate) fn read_json(path: &Path) -> ZResult<Value> {
    let file = File::open(path).map_err(Status::from)?;
    serde_json::from_reader(file).map_err(|err| Status::internal(err.to_string()))
}
