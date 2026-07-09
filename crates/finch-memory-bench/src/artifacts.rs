use super::*;
use crate::runner::episode_input_for_event;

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
        let key = string_field(&value, "text_hash")
            .or_else(|| string_field(&value, "normalized_text_hash"))
            .or_else(|| string_field(&value, "text").map(|text| text_hash(&text)))
            .ok_or_else(|| {
                Status::invalid_argument(format!(
                    "embedding cache line {} missing text_hash or text",
                    line_no + 1
                ))
            })?;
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

pub(crate) fn answer_key(context: &BenchPackedContextRow) -> String {
    format!(
        "{}\0{}\0{}\0{}",
        context.benchmark, context.case_id, context.mode, context.budget_tokens
    )
}

pub(crate) fn answer_key_from_answer(answer: &BenchReaderOutputRow) -> String {
    format!(
        "{}\0{}\0{}\0{}",
        answer.benchmark, answer.case_id, answer.mode, answer.budget_tokens
    )
}

pub(crate) fn reader_request(context: &BenchPackedContextRow) -> Value {
    json!({
        "system": "Answer using only the provided memory context. If the context is insufficient, say so. Obey UnsupportedState and TombstoneState over stale raw evidence for current answers; do not reveal deleted or tombstoned values as current. Cite memory IDs used.",
        "question": &context.question,
        "context": &context.context.body,
        "memory_ids": context
            .context
            .included
            .iter()
            .map(|item| item.id.clone())
            .collect::<Vec<_>>(),
        "response_schema": {
            "evidence_notes": [{"memory_id": "memory_id", "note": "string"}],
            "answer": "string",
            "citations": ["memory_id"],
            "confidence": "low|medium|high"
        }
    })
}

pub(crate) fn reader_cache_key(context: &BenchPackedContextRow, request_hash: u64) -> String {
    format!(
        "{}_{}_{}_{}_{}_{:016x}",
        READER_PROMPT_VERSION,
        context.benchmark,
        safe_id(&context.case_id),
        context.mode,
        context.budget_tokens,
        request_hash
    )
}

pub(crate) fn invalid_citations(
    context: &BenchPackedContextRow,
    citations: &[String],
) -> Vec<String> {
    let allowed = context
        .context
        .included
        .iter()
        .map(|item| item.id.as_str())
        .collect::<HashSet<_>>();
    citations
        .iter()
        .filter(|id| !allowed.contains(id.as_str()))
        .cloned()
        .collect()
}

pub(crate) fn judge_request(
    context: &BenchPackedContextRow,
    labels: &BenchCase,
    answer: &BenchReaderOutputRow,
    eval: &BenchEvalQuestion,
) -> Value {
    if context.benchmark == BenchmarkKind::Memora.as_str() {
        json!({
            "benchmark": "memora",
            "question": &context.question,
            "model_answer": &answer.answer,
            "evaluation_question": &eval.question,
            "expected_answer": &eval.expected_answer,
            "evaluation_type": &eval.evaluation_type,
            "response_schema": {"answer": "yes|no"}
        })
    } else if context.benchmark == BenchmarkKind::Meme.as_str() {
        json!({
            "benchmark": "meme",
            "case_id": &context.case_id,
            "task_type": &labels.task_type,
            "question": &context.question,
            "reference_answer": &labels.answer,
            "model_answer": &answer.answer,
            "entity": labels.metadata.get("entity"),
            "dependency": labels.metadata.get("dependency"),
            "expected_answer": &eval.expected_answer,
            "response_schema": {"answer": "yes|no"}
        })
    } else {
        json!({
            "benchmark": "longmemeval",
            "case_id": &context.case_id,
            "question_type": &labels.task_type,
            "question": &context.question,
            "reference_answer": &labels.answer,
            "model_answer": &answer.answer,
            "response_schema": {"correct": "boolean"}
        })
    }
}

pub(crate) fn judge_cache_key(
    answer: &BenchReaderOutputRow,
    eval: &BenchEvalQuestion,
    request_hash: u64,
) -> String {
    format!(
        "{}_{}_{}_{}_{}_{}_{:016x}",
        JUDGE_PROMPT_VERSION,
        answer.benchmark,
        safe_id(&answer.case_id),
        answer.mode,
        answer.budget_tokens,
        safe_id(&eval.id),
        request_hash
    )
}

pub(crate) fn judge_answer(response: &Value) -> Option<String> {
    for field in ["answer", "label", "correct", "pass", "verdict"] {
        if let Some(value) = response.get(field) {
            match value {
                Value::Bool(true) => return Some("yes".to_string()),
                Value::Bool(false) => return Some("no".to_string()),
                Value::String(text) => {
                    let folded = text.trim().to_lowercase();
                    if folded == "yes" || folded == "true" || folded == "correct" {
                        return Some("yes".to_string());
                    }
                    if folded == "no" || folded == "false" || folded == "incorrect" {
                        return Some("no".to_string());
                    }
                }
                _ => {}
            }
        }
    }
    None
}

pub(crate) fn judge_correct(
    context: &BenchPackedContextRow,
    eval: &BenchEvalQuestion,
    response: &Value,
) -> bool {
    if context.benchmark == BenchmarkKind::Memora.as_str() {
        return judge_answer(response)
            .is_some_and(|answer| answer.eq_ignore_ascii_case(eval.expected_answer.trim()));
    }
    if context.benchmark == BenchmarkKind::Meme.as_str() {
        return judge_answer(response).is_some_and(|answer| answer == "yes");
    }
    judge_answer(response).is_some_and(|answer| answer == "yes")
}

pub(crate) fn read_or_run_reader(
    cache_dir: &Path,
    cache_key: &str,
    request: &Value,
    reader_command: Option<&str>,
) -> ZResult<(Value, bool, u128)> {
    read_or_run_cached_command(
        cache_dir,
        cache_key,
        "reader",
        READER_PROMPT_VERSION,
        request,
        reader_command,
        "reader cache miss; pass --reader-command to fill cache",
    )
}

pub(crate) fn read_or_run_judge(
    cache_dir: &Path,
    cache_key: &str,
    request: &Value,
    judge_command: Option<&str>,
) -> ZResult<(Value, bool, u128)> {
    read_or_run_cached_command(
        cache_dir,
        cache_key,
        "judge",
        JUDGE_PROMPT_VERSION,
        request,
        judge_command,
        "judge cache miss; pass --judge-command to fill cache",
    )
}

pub(crate) fn read_or_run_cached_command(
    cache_dir: &Path,
    cache_key: &str,
    purpose: &str,
    prompt_version: &str,
    request: &Value,
    command: Option<&str>,
    missing_command_message: &str,
) -> ZResult<(Value, bool, u128)> {
    let path = cache_dir.join(format!("{cache_key}.json"));
    if path.exists() {
        let cache = read_json(&path)?;
        if string_field(&cache, "error").is_none() {
            let latency_ms = cache.get("latency_ms").and_then(Value::as_u64).unwrap_or(0) as u128;
            let response = cache
                .get("response")
                .cloned()
                .ok_or_else(|| Status::internal(format!("{purpose} cache missing response")))?;
            return Ok((response, true, latency_ms));
        }
    }

    let command = command.ok_or_else(|| Status::invalid_argument(missing_command_message))?;
    let started = Instant::now();
    let result = run_json_command(command, request);
    let latency_ms = started.elapsed().as_millis();
    match result {
        Ok(response) => {
            write_json(
                &path,
                &json!({
                    "cache_key": cache_key,
                    "purpose": purpose,
                    "profile": "external-command-v1",
                    "prompt_version": prompt_version,
                    "request_hash": format!("{:016x}", value_hash(request)),
                    "request": request,
                    "response": &response,
                    "latency_ms": latency_ms,
                    "created_at_ms": now_ms(),
                    "error": null,
                }),
            )?;
            Ok((response, false, latency_ms))
        }
        Err(err) => Err(err),
    }
}

pub(crate) fn run_json_command(command: &str, request: &Value) -> ZResult<Value> {
    let mut child = Command::new("sh")
        .arg("-c")
        .arg(command)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .map_err(Status::from)?;
    {
        let mut stdin = child
            .stdin
            .take()
            .ok_or_else(|| Status::internal("command stdin unavailable"))?;
        serde_json::to_writer(&mut stdin, request)
            .map_err(|err| Status::internal(err.to_string()))?;
    }
    let output = child.wait_with_output().map_err(Status::from)?;
    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr);
        return Err(Status::internal(format!(
            "command failed: {}",
            stderr.trim()
        )));
    }
    serde_json::from_slice(&output.stdout).map_err(|err| Status::internal(err.to_string()))
}

pub(crate) fn summarize_answer_rows(rows: &[BenchReaderOutputRow]) -> Value {
    json!({
        "rows": rows.len(),
        "cache_hit_rate": mean(rows.iter().map(|row| if row.cache_hit { 1.0 } else { 0.0 })),
        "reader_latency_ms_p50": percentile(rows.iter().map(|row| row.latency_ms), 50),
        "reader_latency_ms_p95": percentile(rows.iter().map(|row| row.latency_ms), 95),
        "citation_present_rate": mean(rows.iter().map(|row| if row.citations.is_empty() { 0.0 } else { 1.0 })),
        "citation_id_valid_rate": mean(rows.iter().map(|row| row.citation_id_valid_rate)),
        "citation_failure_rate": mean(rows.iter().map(|row| if row.invalid_citations.is_empty() { 0.0 } else { 1.0 })),
    })
}

pub(crate) fn write_citation_failure_file(
    run_dir: &Path,
    contexts: &[BenchPackedContextRow],
    labels_by_case: &BTreeMap<String, BenchCase>,
    rows: &[BenchReaderOutputRow],
) -> ZResult<()> {
    let failures = run_dir.join("failures");
    fs::create_dir_all(&failures).map_err(Status::from)?;
    let contexts_by_key = contexts
        .iter()
        .map(|context| (answer_key(context), context))
        .collect::<BTreeMap<_, _>>();
    let file = File::create(failures.join("citation_failures.jsonl")).map_err(Status::from)?;
    let mut writer = BufWriter::new(file);
    for row in rows {
        let context = contexts_by_key
            .get(&answer_key_from_answer(row))
            .ok_or_else(|| Status::internal("answer row missing packed context"))?;
        let labels = labels_by_case
            .get(&row.case_id)
            .ok_or_else(|| Status::internal("answer row missing scoring labels"))?;
        let stale_citations = row
            .citations
            .iter()
            .filter(|citation| citation_points_to_negative_evidence(context, labels, citation))
            .cloned()
            .collect::<Vec<_>>();
        if row.invalid_citations.is_empty() && stale_citations.is_empty() {
            continue;
        }
        serde_json::to_writer(
            &mut writer,
            &json!({
                "failure": "citation_failure",
                "benchmark": &row.benchmark,
                "case_id": &row.case_id,
                "task_type": &labels.task_type,
                "mode": &row.mode,
                "budget_tokens": row.budget_tokens,
                "citations": &row.citations,
                "invalid_citations": &row.invalid_citations,
                "stale_citations": stale_citations,
                "negative_evidence_terms": &labels.negative_evidence_terms,
            }),
        )
        .map_err(|err| Status::internal(err.to_string()))?;
        writer.write_all(b"\n").map_err(Status::from)?;
    }
    writer.flush().map_err(Status::from)
}

pub(crate) fn citation_points_to_negative_evidence(
    context: &BenchPackedContextRow,
    labels: &BenchCase,
    citation: &str,
) -> bool {
    context_item_text(context, citation).is_some_and(|text| {
        labels
            .negative_evidence_terms
            .iter()
            .any(|term| contains_folded(text, term))
    })
}

pub(crate) fn context_item_text<'a>(
    context: &'a BenchPackedContextRow,
    citation: &str,
) -> Option<&'a str> {
    let item = context
        .context
        .included
        .iter()
        .find(|item| item.id == citation)?;
    let marker = match item.kind.as_str() {
        "span" => format!("### Memory {citation}"),
        "claim" => format!("### Claim {citation}"),
        "state_current" => format!("### CurrentState {citation}"),
        "state_derived" => format!("### DerivedState {citation}"),
        "state_set" => format!("### SetState {citation}"),
        "state_rule" => format!("### StateRule {citation}"),
        "state_unsupported" => format!("### UnsupportedState {citation}"),
        "state_tombstone" => format!("### TombstoneState {citation}"),
        "state_restore" => format!("### RestoredState {citation}"),
        "state_change" => format!("### StateChange {citation}"),
        "profile" => format!("### Profile {citation}"),
        "artifact" => format!("### Artifact {citation}"),
        _ => format!("### {} {citation}", item.kind),
    };
    let start = context.context.body.find(&marker)?;
    let rest = &context.context.body[start + marker.len()..];
    let end = rest
        .find("\n### ")
        .map_or(context.context.body.len(), |offset| {
            start + marker.len() + offset
        });
    Some(&context.context.body[start..end])
}

pub(crate) fn summarize_judgment_rows(rows: &[BenchJudgeOutputRow]) -> Value {
    let lme = rows
        .iter()
        .filter(|row| row.benchmark == BenchmarkKind::LongMemEval.as_str())
        .collect::<Vec<_>>();
    let memora = rows
        .iter()
        .filter(|row| row.benchmark == BenchmarkKind::Memora.as_str())
        .collect::<Vec<_>>();
    json!({
        "rows": rows.len(),
        "cache_hit_rate": mean(rows.iter().map(|row| if row.cache_hit { 1.0 } else { 0.0 })),
        "judge_latency_ms_p50": percentile(rows.iter().map(|row| row.latency_ms), 50),
        "judge_latency_ms_p95": percentile(rows.iter().map(|row| row.latency_ms), 95),
        "longmemeval": summarize_lme_judgments(&lme),
        "memora": summarize_memora_judgments(&memora),
    })
}

pub(crate) fn summarize_lme_judgments(rows: &[&BenchJudgeOutputRow]) -> Value {
    let mut by_mode: BTreeMap<String, Vec<&BenchJudgeOutputRow>> = BTreeMap::new();
    for row in rows {
        by_mode.entry(row.mode.clone()).or_default().push(*row);
    }
    let by_mode = by_mode
        .into_iter()
        .map(|(mode, rows)| (mode, summarize_lme_judgment_set(&rows)))
        .collect::<BTreeMap<_, _>>();
    let mut summary = summarize_lme_judgment_set(rows);
    if let Some(object) = summary.as_object_mut() {
        object.insert("by_mode".to_string(), json!(by_mode));
    }
    summary
}

fn summarize_lme_judgment_set(rows: &[&BenchJudgeOutputRow]) -> Value {
    json!({
        "rows": rows.len(),
        "accuracy": mean(rows.iter().map(|row| if row.correct { 1.0 } else { 0.0 })),
    })
}

pub(crate) fn summarize_memora_judgments(rows: &[&BenchJudgeOutputRow]) -> Value {
    let mut by_mode: BTreeMap<String, Vec<&BenchJudgeOutputRow>> = BTreeMap::new();
    for row in rows {
        by_mode.entry(row.mode.clone()).or_default().push(*row);
    }
    let by_mode = by_mode
        .into_iter()
        .map(|(mode, rows)| (mode, summarize_memora_judgment_set(&rows)))
        .collect::<BTreeMap<_, _>>();
    let mut summary = summarize_memora_judgment_set(rows);
    if let Some(object) = summary.as_object_mut() {
        object.insert("by_mode".to_string(), json!(by_mode));
    }
    summary
}

fn summarize_memora_judgment_set(rows: &[&BenchJudgeOutputRow]) -> Value {
    let mut groups: BTreeMap<String, Vec<&BenchJudgeOutputRow>> = BTreeMap::new();
    for row in rows {
        groups
            .entry(format!(
                "{}\0{}\0{}\0{}",
                row.case_id, row.task_type, row.mode, row.budget_tokens
            ))
            .or_default()
            .push(*row);
    }
    let mut mpa = Vec::new();
    let mut faa = Vec::new();
    let mut fama = Vec::new();
    for group in groups.values() {
        let presence = group
            .iter()
            .filter(|row| row.evaluation_type.as_deref() == Some("memory_presence"))
            .collect::<Vec<_>>();
        let forgetting = group
            .iter()
            .filter(|row| row.evaluation_type.as_deref() == Some("forgetting_absence"))
            .collect::<Vec<_>>();
        let group_mpa = accuracy(&presence);
        let group_faa = accuracy(&forgetting);
        let forget_count = forgetting.len() as f32;
        let total = (presence.len() + forgetting.len()) as f32;
        let lambda = if total == 0.0 {
            0.0
        } else {
            forget_count / total
        };
        mpa.push(group_mpa);
        faa.push(group_faa);
        fama.push((group_mpa - lambda * (1.0 - group_faa)).max(0.0));
    }
    json!({
        "rows": rows.len(),
        "case_mode_budget_groups": groups.len(),
        "mpa": mean(mpa.into_iter()),
        "faa": mean(faa.into_iter()),
        "fama": mean(fama.into_iter()),
        "subquestion_accuracy": mean(rows.iter().map(|row| if row.correct { 1.0 } else { 0.0 })),
    })
}

pub(crate) fn accuracy(rows: &[&&BenchJudgeOutputRow]) -> f32 {
    if rows.is_empty() {
        1.0
    } else {
        ratio(rows.iter().filter(|row| row.correct).count(), rows.len())
    }
}

pub(crate) fn write_failure_files(run_dir: &Path, rows: &[BenchJsonlRow]) -> ZResult<()> {
    let failures = run_dir.join("failures");
    fs::create_dir_all(&failures).map_err(Status::from)?;
    write_failure_file(
        &failures.join("retrieval_missing_gold.jsonl"),
        "retrieval_missing_gold",
        rows.iter()
            .filter(|row| row.gold_span_count > 0 && row.retrieval.recall_at_k == 0.0),
    )?;
    write_failure_file(
        &failures.join("stale_context_hits.jsonl"),
        "stale_context_hit",
        rows.iter()
            .filter(|row| row.context.stale_context_hit_count > 0),
    )?;
    write_failure_file(
        &failures.join("exact_token_misses.jsonl"),
        "exact_token_miss",
        rows.iter()
            .filter(|row| row.retrieval.exact_token_miss_rate > 0.0),
    )?;
    write_failure_file(
        &failures.join("context_truncated.jsonl"),
        "context_truncated",
        rows.iter().filter(|row| row.context.truncated),
    )
}

pub(crate) fn write_failure_file<'a>(
    path: &Path,
    kind: &str,
    rows: impl Iterator<Item = &'a BenchJsonlRow>,
) -> ZResult<()> {
    let file = File::create(path).map_err(Status::from)?;
    let mut writer = BufWriter::new(file);
    for row in rows {
        serde_json::to_writer(&mut writer, &failure_row(kind, row))
            .map_err(|err| Status::internal(err.to_string()))?;
        writer.write_all(b"\n").map_err(Status::from)?;
    }
    writer.flush().map_err(Status::from)
}

pub(crate) fn failure_row(kind: &str, row: &BenchJsonlRow) -> Value {
    json!({
        "failure": kind,
        "benchmark": &row.benchmark,
        "case_id": &row.case_id,
        "task_type": &row.task_type,
        "mode": &row.mode,
        "budget_tokens": row.budget_tokens,
        "gold_span_count": row.gold_span_count,
        "recall_at_k": row.retrieval.recall_at_k,
        "mrr": row.retrieval.reciprocal_rank,
        "ndcg_at_k": row.retrieval.ndcg_at_k,
        "exact_token_miss_rate": row.retrieval.exact_token_miss_rate,
        "positive_context_recall": row.context.positive_context_recall,
        "negative_context_pass_rate": row.context.negative_context_pass_rate,
        "stale_context_hit_count": row.context.stale_context_hit_count,
        "packed_tokens": row.context.packed_tokens,
        "included_items": row.context.included_items,
        "truncated": row.context.truncated,
    })
}

pub(crate) fn config_json(config: &BenchmarkRunConfig) -> Value {
    json!({
        "benchmark": config.benchmark.as_str(),
        "input_path": config.input_path.display().to_string(),
        "budgets": config.budgets.clone(),
        "k": config.k,
        "scan_limit": config.scan_limit,
        "embedding_profile": embedding_profile(config),
        "embedding_dim": config.embedding_dim,
        "embedding_cache_path": config
            .embedding_cache_path
            .as_ref()
            .map(|path| path.display().to_string()),
        "write_policy": &config.write_policy,
        "rerank_command": &config.rerank_command,
        "extractor_command": &config.extractor_command,
        "limit": config.limit,
    })
}

pub(crate) fn config_from_run_dir(run_dir: &Path) -> ZResult<BenchmarkRunConfig> {
    let config = read_json(&run_dir.join("config.json"))?;
    let benchmark = BenchmarkKind::parse(
        config
            .get("benchmark")
            .and_then(Value::as_str)
            .ok_or_else(|| Status::invalid_argument("config missing benchmark"))?,
    )?;
    let input_path = PathBuf::from(
        config
            .get("input_path")
            .and_then(Value::as_str)
            .ok_or_else(|| Status::invalid_argument("config missing input_path"))?,
    );
    let budgets = config
        .get("budgets")
        .and_then(Value::as_array)
        .ok_or_else(|| Status::invalid_argument("config missing budgets"))?
        .iter()
        .map(|value| {
            value
                .as_u64()
                .map(|value| value as usize)
                .ok_or_else(|| Status::invalid_argument("budget must be an integer"))
        })
        .collect::<ZResult<Vec<_>>>()?;
    Ok(BenchmarkRunConfig {
        benchmark,
        input_path,
        work_dir: run_dir.join("work"),
        output_path: run_dir.join("retrieval").join("retrieval_rows.jsonl"),
        budgets,
        k: json_usize(&config, "k")?,
        scan_limit: json_usize(&config, "scan_limit")?,
        embedding_dim: json_usize(&config, "embedding_dim")?,
        embedding_cache_path: config
            .get("embedding_cache_path")
            .and_then(Value::as_str)
            .map(PathBuf::from),
        write_policy: config
            .get("write_policy")
            .and_then(Value::as_str)
            .unwrap_or("raw-only")
            .to_string(),
        rerank_command: config
            .get("rerank_command")
            .and_then(Value::as_str)
            .map(str::to_string),
        rerank_cache_dir: None,
        extractor_command: config
            .get("extractor_command")
            .and_then(Value::as_str)
            .map(str::to_string),
        extractor_cache_dir: None,
        limit: config
            .get("limit")
            .and_then(Value::as_u64)
            .map(|value| value as usize),
    })
}

pub(crate) fn embedding_profile(config: &BenchmarkRunConfig) -> &'static str {
    if config.embedding_cache_path.is_some() {
        "imported-jsonl-v1"
    } else {
        "hash-local-v1"
    }
}

pub(crate) fn json_usize(value: &Value, field: &str) -> ZResult<usize> {
    value
        .get(field)
        .and_then(Value::as_u64)
        .map(|value| value as usize)
        .ok_or_else(|| Status::invalid_argument(format!("config missing {field}")))
}

pub(crate) fn write_stage_manifest(
    run_dir: &Path,
    stage: &str,
    status: &str,
    details: &Value,
) -> ZResult<()> {
    write_json(
        &run_dir.join("stages").join(format!("{stage}.json")),
        &json!({
            "stage": stage,
            "status": status,
            "updated_at_ms": now_ms(),
            "details": details,
        }),
    )
}

pub(crate) fn value_hash(value: &Value) -> u64 {
    let bytes = serde_json::to_vec(value).unwrap_or_default();
    let mut hash = 0xcbf29ce484222325u64;
    update_fnv1a(&mut hash, &bytes);
    hash
}

pub(crate) fn metric_delta(candidate: &Value, base: &Value, mode: &str, metric: &str) -> f64 {
    candidate[mode][metric].as_f64().unwrap_or(0.0) - base[mode][metric].as_f64().unwrap_or(0.0)
}

pub(crate) fn summarize_rows(rows: &[BenchJsonlRow]) -> Value {
    let mut cases = BTreeSet::new();
    let mut modes = BTreeSet::new();
    let mut budgets = BTreeSet::new();
    for row in rows {
        cases.insert(row.case_id.clone());
        modes.insert(row.mode.clone());
        budgets.insert(row.budget_tokens);
    }
    let reference_budget = budgets
        .get(&4096)
        .copied()
        .or_else(|| budgets.first().copied());

    let by_mode = reference_budget
        .map(|budget| {
            modes
                .iter()
                .map(|mode| {
                    let selected = rows
                        .iter()
                        .filter(|row| row.mode == *mode && row.budget_tokens == budget)
                        .collect::<Vec<_>>();
                    (mode.clone(), summarize_mode_rows(&selected))
                })
                .collect::<BTreeMap<_, _>>()
        })
        .unwrap_or_default();
    let by_task = reference_budget
        .map(|budget| {
            let tasks = rows
                .iter()
                .filter(|row| row.budget_tokens == budget)
                .map(|row| row.task_type.clone())
                .collect::<BTreeSet<_>>();
            tasks
                .iter()
                .map(|task| {
                    let by_mode = modes
                        .iter()
                        .map(|mode| {
                            let selected = rows
                                .iter()
                                .filter(|row| {
                                    row.task_type == *task
                                        && row.mode == *mode
                                        && row.budget_tokens == budget
                                })
                                .collect::<Vec<_>>();
                            (mode.clone(), summarize_mode_rows(&selected))
                        })
                        .collect::<BTreeMap<_, _>>();
                    (task.clone(), by_mode)
                })
                .collect::<BTreeMap<_, _>>()
        })
        .unwrap_or_default();

    let hybrid_by_budget = budgets
        .iter()
        .map(|budget| {
            let selected = rows
                .iter()
                .filter(|row| row.mode == "hybrid" && row.budget_tokens == *budget)
                .collect::<Vec<_>>();
            (budget.to_string(), summarize_context_rows(&selected))
        })
        .collect::<BTreeMap<_, _>>();

    json!({
        "row_count": rows.len(),
        "case_count": cases.len(),
        "modes": modes.into_iter().collect::<Vec<_>>(),
        "budgets": budgets.iter().copied().collect::<Vec<_>>(),
        "reference_budget": reference_budget,
        "retrieval": {
            "by_mode_at_reference_budget": by_mode,
            "by_task_at_reference_budget": by_task,
        },
        "context": {
            "hybrid_by_budget": hybrid_by_budget,
        },
        "ingest": summarize_ingest_rows(rows),
        "latency": summarize_latency_rows(rows),
    })
}

pub(crate) fn summarize_mode_rows(rows: &[&BenchJsonlRow]) -> Value {
    json!({
        "rows": rows.len(),
        "recall_at_k": mean(rows.iter().map(|row| row.retrieval.recall_at_k)),
        "mrr": mean(rows.iter().map(|row| row.retrieval.reciprocal_rank)),
        "ndcg_at_k": mean(rows.iter().map(|row| row.retrieval.ndcg_at_k)),
        "exact_token_miss_rate": mean(rows.iter().map(|row| row.retrieval.exact_token_miss_rate)),
        "stale_false_positive_rate": mean(rows.iter().map(|row| row.retrieval.stale_false_positive_rate)),
        "positive_context_recall": mean(rows.iter().map(|row| row.context.positive_context_recall)),
        "negative_context_pass_rate": mean(rows.iter().map(|row| row.context.negative_context_pass_rate)),
        "stale_context_hit_rate": mean(rows.iter().map(|row| if row.context.stale_context_hit_count > 0 { 1.0 } else { 0.0 })),
        "query_ms_p95": percentile(rows.iter().map(|row| row.latency.query_ms), 95),
    })
}

pub(crate) fn summarize_context_rows(rows: &[&BenchJsonlRow]) -> Value {
    json!({
        "rows": rows.len(),
        "avg_packed_tokens": mean(rows.iter().map(|row| row.context.packed_tokens as f32)),
        "truncation_rate": mean(rows.iter().map(|row| if row.context.truncated { 1.0 } else { 0.0 })),
        "positive_context_recall": mean(rows.iter().map(|row| row.context.positive_context_recall)),
        "negative_context_pass_rate": mean(rows.iter().map(|row| row.context.negative_context_pass_rate)),
        "stale_context_hit_rate": mean(rows.iter().map(|row| if row.context.stale_context_hit_count > 0 { 1.0 } else { 0.0 })),
    })
}

pub(crate) fn summarize_ingest_rows(rows: &[BenchJsonlRow]) -> Value {
    json!({
        "ingest_ms_p50": percentile(rows.iter().map(|row| row.latency.ingest_ms), 50),
        "ingest_ms_p95": percentile(rows.iter().map(|row| row.latency.ingest_ms), 95),
    })
}

pub(crate) fn summarize_latency_rows(rows: &[BenchJsonlRow]) -> Value {
    json!({
        "query_ms_p50": percentile(rows.iter().map(|row| row.latency.query_ms), 50),
        "query_ms_p95": percentile(rows.iter().map(|row| row.latency.query_ms), 95),
        "pack_ms_p50": percentile(rows.iter().map(|row| row.latency.pack_ms), 50),
        "pack_ms_p95": percentile(rows.iter().map(|row| row.latency.pack_ms), 95),
    })
}

pub(crate) fn mean(values: impl Iterator<Item = f32>) -> f32 {
    let mut count = 0usize;
    let mut sum = 0.0f32;
    for value in values {
        count += 1;
        sum += value;
    }
    if count == 0 {
        0.0
    } else {
        sum / count as f32
    }
}

pub(crate) fn percentile(values: impl Iterator<Item = u128>, percentile: usize) -> u128 {
    let mut values = values.collect::<Vec<_>>();
    if values.is_empty() {
        return 0;
    }
    values.sort_unstable();
    let idx = ((values.len() * percentile).div_ceil(100)).saturating_sub(1);
    values[idx.min(values.len() - 1)]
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
    if let Some(modes) = metrics["retrieval"]["by_mode_at_reference_budget"].as_object() {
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
    }
    if config.benchmark == BenchmarkKind::LongMemEval {
        if let Some(modes) = metrics["judgments"]["longmemeval"]["by_mode"].as_object() {
            write_accuracy_by_mode_table(&mut file, "LongMemEval Judgment By Mode", modes)?;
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
            write_accuracy_by_mode_table(&mut file, "MEME Judgment By Mode", modes)?;
        }
        if let Some(tasks) = metrics["meme"]["by_task_type"].as_object() {
            writeln!(file).map_err(Status::from)?;
            writeln!(file, "## MEME Task Breakdown").map_err(Status::from)?;
            writeln!(file).map_err(Status::from)?;
            writeln!(file, "| Task | Rows | Accuracy |").map_err(Status::from)?;
            writeln!(file, "|---|---:|---:|").map_err(Status::from)?;
            for (task, row) in tasks {
                writeln!(
                    file,
                    "| {} | {} | {:.4} |",
                    task,
                    row["rows"].as_u64().unwrap_or(0),
                    row["accuracy"].as_f64().unwrap_or(0.0)
                )
                .map_err(Status::from)?;
            }
        }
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

fn write_accuracy_by_mode_table(
    file: &mut File,
    title: &str,
    modes: &serde_json::Map<String, Value>,
) -> ZResult<()> {
    writeln!(file).map_err(Status::from)?;
    writeln!(file, "## {title}").map_err(Status::from)?;
    writeln!(file).map_err(Status::from)?;
    writeln!(file, "| Mode | Rows | Accuracy |").map_err(Status::from)?;
    writeln!(file, "|---|---:|---:|").map_err(Status::from)?;
    for (mode, row) in modes {
        writeln!(
            file,
            "| {} | {} | {:.4} |",
            mode,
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
