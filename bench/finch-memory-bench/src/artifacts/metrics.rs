use super::*;

pub(crate) fn summarize_judgment_rows(rows: &[BenchJudgeOutputRow]) -> Value {
    let lme = rows
        .iter()
        .filter(|row| row.benchmark == BenchmarkKind::LongMemEval.as_str())
        .collect::<Vec<_>>();
    let memora = rows
        .iter()
        .filter(|row| row.benchmark == BenchmarkKind::Memora.as_str())
        .collect::<Vec<_>>();
    let memorystress = rows
        .iter()
        .filter(|row| row.benchmark == BenchmarkKind::MemoryStress.as_str())
        .collect::<Vec<_>>();
    json!({
        "rows": rows.len(),
        "cache_hit_rate": mean(rows.iter().map(|row| if row.cache_hit { 1.0 } else { 0.0 })),
        "judge_latency_ms_p50": percentile(rows.iter().map(|row| row.latency_ms), 50),
        "judge_latency_ms_p95": percentile(rows.iter().map(|row| row.latency_ms), 95),
        "longmemeval": summarize_lme_judgments(&lme),
        "memora": summarize_memora_judgments(&memora),
        "memorystress": summarize_memorystress_judgments(&memorystress),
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

pub(crate) fn summarize_memorystress_judgments(rows: &[&BenchJudgeOutputRow]) -> Value {
    let mut by_mode: BTreeMap<String, Vec<&BenchJudgeOutputRow>> = BTreeMap::new();
    let mut by_task: BTreeMap<String, Vec<&BenchJudgeOutputRow>> = BTreeMap::new();
    let mut by_phase: BTreeMap<String, Vec<&BenchJudgeOutputRow>> = BTreeMap::new();
    for row in rows {
        by_mode.entry(row.mode.clone()).or_default().push(*row);
        by_task.entry(row.task_type.clone()).or_default().push(*row);
        let phase = row
            .evaluation_type
            .clone()
            .filter(|value| !value.is_empty())
            .unwrap_or_else(|| "phase_unknown".to_string());
        by_phase.entry(phase).or_default().push(*row);
    }
    let by_mode = by_mode
        .into_iter()
        .map(|(mode, rows)| (mode, summarize_lme_judgment_set(&rows)))
        .collect::<BTreeMap<_, _>>();
    let by_task_type = by_task
        .into_iter()
        .map(|(task, rows)| (task, summarize_lme_judgment_set(&rows)))
        .collect::<BTreeMap<_, _>>();
    let by_phase = by_phase
        .into_iter()
        .map(|(phase, rows)| (phase, summarize_lme_judgment_set(&rows)))
        .collect::<BTreeMap<_, _>>();
    let mut summary = summarize_lme_judgment_set(rows);
    if let Some(object) = summary.as_object_mut() {
        object.insert("by_mode".to_string(), json!(by_mode));
        object.insert("by_task_type".to_string(), json!(by_task_type));
        object.insert("by_phase".to_string(), json!(by_phase));
    }
    summary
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
        "embedding_overlay_cache_path": config
            .embedding_overlay_cache_path
            .as_ref()
            .map(|path| path.display().to_string()),
        "write_policy": &config.write_policy,
        "rerank_command": &config.rerank_command,
        "query_expander_command": &config.query_expander_command,
        "retrieval_gap_command": &config.retrieval_gap_command,
        "hypothetical_answer_command": &config.hypothetical_answer_command,
        "source_rerank_command": &config.source_rerank_command,
        "state_selector_command": &config.state_selector_command,
        "extractor_command": &config.extractor_command,
        "lifecycle_repair": config.lifecycle_repair,
        "lifecycle_repair_command": &config.lifecycle_repair_command,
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
        embedding_cache_path: config_string(&config, "embedding_cache_path").map(PathBuf::from),
        embedding_overlay_cache_path: config_string(&config, "embedding_overlay_cache_path")
            .map(PathBuf::from),
        write_policy: config
            .get("write_policy")
            .and_then(Value::as_str)
            .unwrap_or("raw-only")
            .to_string(),
        rerank_command: config_string(&config, "rerank_command"),
        rerank_cache_dir: None,
        query_expander_command: config_string(&config, "query_expander_command"),
        query_expander_cache_dir: None,
        retrieval_gap_command: config_string(&config, "retrieval_gap_command"),
        retrieval_gap_cache_dir: None,
        hypothetical_answer_command: config_string(&config, "hypothetical_answer_command"),
        hypothetical_answer_cache_dir: None,
        source_rerank_command: config_string(&config, "source_rerank_command"),
        source_rerank_cache_dir: None,
        state_selector_command: config_string(&config, "state_selector_command"),
        extractor_command: config_string(&config, "extractor_command"),
        extractor_cache_dir: None,
        lifecycle_repair: config
            .get("lifecycle_repair")
            .and_then(Value::as_bool)
            .unwrap_or(false),
        lifecycle_repair_command: config_string(&config, "lifecycle_repair_command"),
        limit: config
            .get("limit")
            .and_then(Value::as_u64)
            .map(|value| value as usize),
    })
}

fn config_string(config: &Value, field: &str) -> Option<String> {
    config
        .get(field)
        .and_then(Value::as_str)
        .map(str::to_string)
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
        .map(|budget| summarize_modes_at_budget(rows, &modes, budget, None))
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
                    let by_mode = summarize_modes_at_budget(rows, &modes, budget, Some(task));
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

fn summarize_modes_at_budget(
    rows: &[BenchJsonlRow],
    modes: &BTreeSet<String>,
    budget: usize,
    task: Option<&String>,
) -> BTreeMap<String, Value> {
    modes
        .iter()
        .map(|mode| {
            let selected = rows
                .iter()
                .filter(|row| task.is_none_or(|task| row.task_type == *task))
                .filter(|row| row.mode == *mode && row.budget_tokens == budget)
                .collect::<Vec<_>>();
            (mode.clone(), summarize_mode_rows(&selected))
        })
        .collect()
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
