use super::*;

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
    if context.benchmark == BenchmarkKind::EnterpriseRag.as_str() {
        return json!({
            "benchmark": "enterpriserag",
            "answer_protocol": "enterpriserag-official-v1",
            "question": &context.question,
            "context": &context.context.body,
            "memory_ids": context
                .context
                .included
                .iter()
                .map(|item| item.id.clone())
                .collect::<Vec<_>>(),
            "response_schema": {
                "answer": "string",
                "document_ids": ["dsid_..."],
                "citations": ["memory_id"],
                "confidence": "low|medium|high",
                "_finch_answer_protocol": "enterpriserag-official-v1"
            }
        });
    }
    json!({
        "system": "Answer using only the provided memory context. Emit grounded claims only when the structured support contract permits an answer; otherwise emit a structured refusal. Obey UnsupportedState and TombstoneState over stale raw evidence for current answers. Every answer claim must cite a verbatim quote from an included raw span.",
        "question": &context.question,
        "context": &context.context.body,
        "support_contract": &context.context.support,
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
            "confidence": "low|medium|high",
            "emission": {
                "disposition": "answer|refuse",
                "claims": [{
                    "text": "string",
                    "slot_id": "canonical slot ID or null",
                    "evidence": [{"span_id": "raw span ID", "quote": "verbatim source quote"}]
                }]
            }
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
    } else if context.benchmark == BenchmarkKind::MemoryStress.as_str() {
        json!({
            "benchmark": "memorystress",
            "case_id": &context.case_id,
            "question": &context.question,
            "reference_answer": &labels.answer,
            "model_answer": &answer.answer,
            "response_schema": {"correct": "boolean"}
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
        let Some(value) = response.get(field) else {
            continue;
        };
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

/// Outcome of inspecting one cache document against the call that wants to replay it.
enum CachedRow {
    /// The document belongs to this call and carries a response.
    Hit { response: Value, latency_ms: u128 },
    /// The document belongs to this call but records a failed run.
    ErrorRow,
    /// The document does not identify this call; its response must never be replayed.
    IdentityMismatch(String),
}

/// Verifies that a cache document was written by exactly this call before it may be replayed.
///
/// The file name alone does not bind a cached response to a request, so every identity field
/// written by the cache write path is re-checked here, including the full stored request.
fn classify_cached_row(
    cache: &Value,
    cache_key: &str,
    purpose: &str,
    prompt_version: &str,
    request: &Value,
) -> ZResult<CachedRow> {
    let request_hash = format!("{:016x}", value_hash(request));
    for (field, expected) in [
        ("cache_key", cache_key),
        ("purpose", purpose),
        ("prompt_version", prompt_version),
        ("request_hash", request_hash.as_str()),
    ] {
        match string_field(cache, field) {
            Some(found) if found == expected => {}
            Some(found) => {
                return Ok(CachedRow::IdentityMismatch(format!(
                    "cached {field} {found:?} does not match {expected:?}"
                )))
            }
            None => {
                return Ok(CachedRow::IdentityMismatch(format!(
                    "cached document has no {field}"
                )))
            }
        }
    }
    match cache.get("request") {
        Some(cached_request) if cached_request == request => {}
        Some(_) => {
            return Ok(CachedRow::IdentityMismatch(
                "cached request differs from the current request".to_string(),
            ))
        }
        None => {
            return Ok(CachedRow::IdentityMismatch(
                "cached document has no request".to_string(),
            ))
        }
    }
    if string_field(cache, "error").is_some() {
        return Ok(CachedRow::ErrorRow);
    }
    let response = cache
        .get("response")
        .cloned()
        .ok_or_else(|| Status::internal(format!("{purpose} cache missing response")))?;
    Ok(CachedRow::Hit {
        response,
        latency_ms: cache.get("latency_ms").and_then(Value::as_u64).unwrap_or(0) as u128,
    })
}

/// The benchmark case that the external commands of one thread serve.
struct CommandCase {
    case_id: String,
    stream_id: Option<String>,
    ordinal: Option<usize>,
}

thread_local! {
    static COMMAND_CASE: std::cell::RefCell<Option<CommandCase>> =
        const { std::cell::RefCell::new(None) };
}

/// Calls made so far for each (case id, purpose), cache hits included, so an ordinal does not
/// depend on the cache contents.
static CALL_ORDINALS: std::sync::Mutex<BTreeMap<(String, String), usize>> =
    std::sync::Mutex::new(BTreeMap::new());

const COMMAND_CASE_ENV: [&str; 4] = [
    "FINCH_BENCH_CASE_ID",
    "FINCH_BENCH_STREAM_ID",
    "FINCH_BENCH_PHASE",
    "FINCH_BENCH_CALL_ORDINAL",
];

/// Restores the previous command case of the thread when it drops.
pub(crate) struct CommandCaseGuard(Option<CommandCase>);

impl Drop for CommandCaseGuard {
    fn drop(&mut self) {
        let previous = self.0.take();
        COMMAND_CASE.with(|current| *current.borrow_mut() = previous);
    }
}

/// Names the case for the commands this thread runs until the guard drops. A command then gets
/// the case, the purpose as its phase, and the call ordinal in `COMMAND_CASE_ENV`. `ordinal`
/// fixes the ordinal when calls of one case run on several threads.
pub(crate) fn enter_command_case(
    case_id: &str,
    stream_id: Option<&str>,
    ordinal: Option<usize>,
) -> CommandCaseGuard {
    let case = CommandCase {
        case_id: case_id.to_string(),
        stream_id: stream_id.map(str::to_string),
        ordinal,
    };
    CommandCaseGuard(COMMAND_CASE.with(|current| current.borrow_mut().replace(case)))
}

fn command_case_env(purpose: &str) -> ZResult<Vec<(&'static str, String)>> {
    COMMAND_CASE.with(|current| {
        let current = current.borrow();
        let Some(case) = current.as_ref() else {
            return Ok(Vec::new());
        };
        let ordinal = match case.ordinal {
            Some(ordinal) => ordinal,
            None => {
                let mut ordinals = CALL_ORDINALS
                    .lock()
                    .map_err(|_| Status::internal("command call ordinals poisoned"))?;
                let next = ordinals
                    .entry((case.case_id.clone(), purpose.to_string()))
                    .or_insert(0);
                *next += 1;
                *next - 1
            }
        };
        let mut env = vec![
            (COMMAND_CASE_ENV[0], case.case_id.clone()),
            (COMMAND_CASE_ENV[2], purpose.to_string()),
            (COMMAND_CASE_ENV[3], ordinal.to_string()),
        ];
        if let Some(stream_id) = &case.stream_id {
            env.push((COMMAND_CASE_ENV[1], stream_id.clone()));
        }
        Ok(env)
    })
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
    let env = command_case_env(purpose)?;
    let path = cache_dir.join(format!("{cache_key}.json"));
    if path.exists() {
        let cache = read_json(&path)?;
        match classify_cached_row(&cache, cache_key, purpose, prompt_version, request)? {
            CachedRow::Hit {
                response,
                latency_ms,
            } => return Ok((response, true, latency_ms)),
            CachedRow::ErrorRow => {}
            CachedRow::IdentityMismatch(reason) if command.is_none() => {
                return Err(Status::invalid_argument(format!(
                    "{purpose} cache identity mismatch at {}: {reason}; \
                     the cached response was not used. Rerun with the command that fills this \
                     cache to regenerate it, or remove the file yourself",
                    path.display()
                )))
            }

            CachedRow::IdentityMismatch(_) => {}
        }
    }

    let command = command.ok_or_else(|| Status::invalid_argument(missing_command_message))?;
    let started = Instant::now();
    let result = run_json_command(command, request, &env);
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

pub(crate) fn run_json_command(
    command: &str,
    request: &Value,
    env: &[(&str, String)],
) -> ZResult<Value> {
    let mut child = Command::new("sh");

    for name in COMMAND_CASE_ENV {
        child.env_remove(name);
    }
    let mut child = child
        .envs(env.iter().map(|(name, value)| (name, value)))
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
