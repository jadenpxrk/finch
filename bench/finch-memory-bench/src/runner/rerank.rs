use super::*;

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
