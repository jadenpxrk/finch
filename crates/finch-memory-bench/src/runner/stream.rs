use super::*;

pub fn run_bench_case(
    case: &BenchCase,
    config: &BenchmarkRunConfig,
) -> ZResult<Vec<BenchJsonlRow>> {
    let embeddings = EmbeddingLookup::load(config)?;
    Ok(run_bench_case_output(case, config, &embeddings)?.rows)
}

fn group_cases_by_memory_stream(cases: &[BenchCase]) -> Vec<Vec<&BenchCase>> {
    let mut group_index = BTreeMap::<&str, usize>::new();
    let mut groups = Vec::<Vec<&BenchCase>>::new();
    for case in cases {
        let index = match group_index.get(case.memory_stream_id.as_str()) {
            Some(index) => *index,
            None => {
                let index = groups.len();
                group_index.insert(case.memory_stream_id.as_str(), index);
                groups.push(Vec::new());
                index
            }
        };
        groups[index].push(case);
    }
    groups
}

pub(super) fn run_memory_streams_concurrently(
    cases: &[BenchCase],
    config: &BenchmarkRunConfig,
    embeddings: &EmbeddingLookup,
) -> ZResult<Vec<Vec<BenchCaseOutput>>> {
    let streams = group_cases_by_memory_stream(cases);
    if streams.is_empty() {
        return Ok(Vec::new());
    }
    let workers = stream_worker_count().min(streams.len());
    if workers <= 1 {
        return streams
            .iter()
            .map(|stream| run_bench_stream_outputs(stream, config, embeddings))
            .collect();
    }

    let next = std::sync::atomic::AtomicUsize::new(0);
    let completed = std::sync::atomic::AtomicUsize::new(0);
    let (sender, receiver) = std::sync::mpsc::channel();
    std::thread::scope(|scope| {
        for _ in 0..workers {
            let sender = sender.clone();
            let next = &next;
            let completed = &completed;
            let streams = &streams;
            scope.spawn(move || loop {
                let index = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                if index >= streams.len() {
                    break;
                }
                let result = run_bench_stream_outputs(&streams[index], config, embeddings);
                let done = completed.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
                eprintln!("completed memory stream {done}/{}", streams.len());
                if sender.send((index, result)).is_err() {
                    break;
                }
            });
        }
        drop(sender);
        let mut results = std::iter::repeat_with(|| None)
            .take(streams.len())
            .collect::<Vec<_>>();
        for _ in 0..streams.len() {
            let (index, result) = receiver
                .recv()
                .map_err(|err| Status::internal(err.to_string()))?;
            results[index] = Some(result?);
        }
        results
            .into_iter()
            .map(|result| {
                result.ok_or_else(|| Status::internal("memory stream worker returned no result"))
            })
            .collect()
    })
}

fn stream_worker_count() -> usize {
    std::env::var("FINCH_MEMORY_STREAM_WORKERS")
        .ok()
        .and_then(|value| value.parse::<usize>().ok())
        .filter(|workers| *workers > 0)
        .unwrap_or(4)
}

pub(crate) fn run_bench_case_output(
    case: &BenchCase,
    config: &BenchmarkRunConfig,
    embeddings: &EmbeddingLookup,
) -> ZResult<BenchCaseOutput> {
    let mut outputs = run_bench_stream_outputs(&[case], config, embeddings)?;
    outputs
        .pop()
        .ok_or_else(|| Status::internal("memory stream produced no benchmark output"))
}

pub(crate) fn run_bench_stream_outputs(
    cases: &[&BenchCase],
    config: &BenchmarkRunConfig,
    embeddings: &EmbeddingLookup,
) -> ZResult<Vec<BenchCaseOutput>> {
    let Some(first) = cases.first() else {
        return Ok(Vec::new());
    };
    if cases
        .iter()
        .any(|case| case.memory_stream_id != first.memory_stream_id)
    {
        return Err(Status::invalid_argument(
            "memory stream contains cases from different stream IDs",
        ));
    }

    let stream_dir = config.work_dir.join(safe_id(&first.memory_stream_id));
    let _ = fs::remove_dir_all(&stream_dir);
    let store = MemoryStore::create(&stream_dir, embeddings.dim, CollectionOptions::default())?;
    let mut ordered = cases.to_vec();
    ordered.sort_by_key(|case| case.checkpoint_sequence);
    let mut ingest = IngestCaseOutput::default();
    let mut outputs = Vec::with_capacity(cases.len());
    let mut start = 0usize;

    while start < ordered.len() {
        let sequence = ordered[start].checkpoint_sequence;
        let mut end = start + 1;
        while end < ordered.len() && ordered[end].checkpoint_sequence == sequence {
            end += 1;
        }
        let checkpoint = &ordered[start..end];
        let representative = checkpoint[0];
        let visible_event_ids = representative
            .events
            .iter()
            .map(|event| event.event_id.as_str())
            .collect::<Vec<_>>();
        if checkpoint.iter().any(|case| {
            case.events
                .iter()
                .map(|event| event.event_id.as_str())
                .ne(visible_event_ids.iter().copied())
        }) {
            return Err(Status::invalid_argument(
                "cases in the same memory checkpoint expose different event histories",
            ));
        }

        let ingest_started = Instant::now();
        let session_cases = delta_session_cases(representative, &ingest);
        let source_sequence_by_event_id = representative
            .events
            .iter()
            .enumerate()
            .map(|(sequence_no, event)| (event.event_id.clone(), sequence_no))
            .collect::<HashMap<_, _>>();
        let mut extraction_rows = Vec::new();
        for session_case in &session_cases {
            let session_ingest = ingest_case_with_source_sequences(
                &store,
                session_case,
                embeddings,
                &source_sequence_by_event_id,
            )?;
            ingest
                .span_ids_by_event_id
                .extend(session_ingest.span_ids_by_event_id);
        }
        for extraction_case in extractor_batch_cases(&session_cases) {
            if let Some(prepared) = prepare_extractor(&store, &extraction_case, config)? {
                extraction_rows.extend(apply_prepared_extractor_with_embeddings(
                    &store,
                    &extraction_case,
                    &ingest,
                    Some(embeddings),
                    prepared,
                )?);
            }
        }
        let ingest_ms = ingest_started.elapsed().as_millis();

        for (index, case) in checkpoint.iter().enumerate() {
            let rows = if index == 0 {
                std::mem::take(&mut extraction_rows)
            } else {
                Vec::new()
            };
            outputs.push(run_bench_case_query_output(
                &store,
                case,
                config,
                embeddings,
                &ingest,
                if index == 0 { ingest_ms } else { 0 },
                rows,
            )?);
        }
        start = end;
    }

    drop(store);
    let _ = fs::remove_dir_all(&stream_dir);
    Ok(outputs)
}

fn delta_session_cases(case: &BenchCase, ingest: &IngestCaseOutput) -> Vec<BenchCase> {
    let mut group_indexes = HashMap::<String, usize>::new();
    let mut groups = Vec::<BenchCase>::new();
    for (event_index, event) in case
        .events
        .iter()
        .enumerate()
        .filter(|(_, event)| !ingest.span_ids_by_event_id.contains_key(&event.event_id))
    {
        let session_key = if event.session_id.trim().is_empty() {
            format!("event:{}", event.event_id)
        } else {
            event.session_id.clone()
        };
        let index = match group_indexes.get(&session_key) {
            Some(index) => *index,
            None => {
                let index = groups.len();
                let mut session_case = case.clone();
                session_case.events.clear();
                groups.push(session_case);
                group_indexes.insert(session_key, index);
                index
            }
        };
        let mut event = event.clone();
        if event.event_time_ms.is_none() {
            event.event_time_ms = Some(i64::try_from(event_index + 1).unwrap_or(i64::MAX));
        }
        groups[index].events.push(event);
    }
    groups
}

fn extractor_batch_cases(session_cases: &[BenchCase]) -> Vec<BenchCase> {
    let mut batches = Vec::new();
    let mut current = None::<BenchCase>;
    for session_case in session_cases {
        let current_events = current.as_ref().map_or(0, |case| case.events.len());
        if current_events > 0
            && current_events.saturating_add(session_case.events.len())
                > MAX_EXTRACTOR_EVENTS_PER_BATCH
        {
            batches.push(current.take().expect("non-empty extraction batch"));
        }
        let batch = current.get_or_insert_with(|| {
            let mut batch = session_case.clone();
            batch.events.clear();
            batch
        });
        batch.events.extend(session_case.events.iter().cloned());
    }
    if let Some(batch) = current {
        batches.push(batch);
    }
    batches
}

pub(crate) fn select_state_slots(
    store: &MemoryStore,
    case: &BenchCase,
    config: &BenchmarkRunConfig,
    candidate_slot_ids: &[MemoryId],
) -> ZResult<Vec<StateReadSelection>> {
    let Some(command) = config.state_selector_command.as_deref() else {
        return Ok(Vec::new());
    };
    let cache_dir = config.extractor_cache_dir.as_ref().ok_or_else(|| {
        Status::invalid_argument("state selector cache directory is not configured")
    })?;
    fs::create_dir_all(cache_dir).map_err(Status::from)?;

    let scope = scope_for_case(case);
    let mut slots = BTreeMap::<String, Value>::new();
    for context in store.canonical_slot_binding_contexts(&scope, 1_024, case.question_time_ms)? {
        let slot_id = context.slot_id.clone();
        let state_kinds = context
            .temporal_state
            .iter()
            .map(|state| state.state_kind.as_str().to_string())
            .collect::<BTreeSet<_>>();
        let descriptions = context
            .temporal_state
            .iter()
            .map(|state| state.state_text.clone())
            .collect::<BTreeSet<_>>();
        let mut value = serde_json::to_value(context).map_err(|err| {
            Status::internal(format!("failed to serialize canonical slot context: {err}"))
        })?;
        value["state_kinds"] = json!(state_kinds);
        value["descriptions"] = json!(descriptions);
        slots.insert(slot_id, value);
    }
    for record in store.scan_state_records(&scope, 1_024, case.question_time_ms)? {
        let Some(slot_id) = record.slot_id.as_ref() else {
            continue;
        };
        let entry = slots.entry(slot_id.clone()).or_insert_with(|| {
            json!({
                "slot_id": slot_id,
                "state_kind": record.state_kind.as_str(),
                "state_kinds": [],
                "subject": record.subject,
                "subject_entity_id": record.subject_entity_id,
                "predicate": record.predicate,
                "descriptions": [],
                "dependency_trigger_slot_ids": [],
                "dependency_target_slot_ids": [],
            })
        });
        push_unique_json_string(entry, "state_kinds", record.state_kind.as_str());
        push_unique_json_string(entry, "descriptions", &record.state_text);
    }
    for rule in store.scan_rules(&scope, 1_024, case.question_time_ms)? {
        if let (Some(trigger_slot_id), Some(target_slot_id)) = (
            rule.trigger_slot_id.as_deref(),
            rule.target_slot_id.as_deref(),
        ) {
            if let Some(trigger) = slots.get_mut(trigger_slot_id) {
                push_unique_json_string(trigger, "dependency_target_slot_ids", target_slot_id);
            }
            if let Some(target) = slots.get_mut(target_slot_id) {
                push_unique_json_string(target, "dependency_trigger_slot_ids", trigger_slot_id);
            }
        }
    }
    retain_state_selector_candidate_neighborhood(&mut slots, candidate_slot_ids);
    if slots.is_empty() {
        return Ok(Vec::new());
    }

    let request = json!({
        "question": &case.question,
        "question_time_ms": case.question_time_ms,
        "slots": slots.values().collect::<Vec<_>>(),
    });
    let request_hash = value_hash(&request);
    let cache_key = format!("{STATE_SELECTOR_PROMPT_VERSION}_{request_hash:016x}");
    let (response, _, _) = read_or_run_cached_command(
        cache_dir,
        &cache_key,
        "state_selector",
        STATE_SELECTOR_PROMPT_VERSION,
        &request,
        Some(command),
        "state selector cache miss; pass --state-selector-command to fill cache",
    )?;
    let response = serde_json::from_value::<StateSelectorResponse>(response).map_err(|err| {
        Status::invalid_argument(format!("invalid state selector response: {err}"))
    })?;
    let mut selections = response.selections;
    selections.extend(
        response
            .selected_slot_ids
            .into_iter()
            .map(|slot_id| StateReadSelection {
                slot_id,
                view: StateReadView::Current,
                role: StateReadRole::AnswerTarget,
            }),
    );
    let mut seen = HashSet::new();
    Ok(selections
        .into_iter()
        .filter(|selection| {
            slots.contains_key(&selection.slot_id) && seen.insert(selection.slot_id.clone())
        })
        .take(8)
        .collect())
}

pub(crate) fn retain_state_selector_candidate_neighborhood(
    slots: &mut BTreeMap<String, Value>,
    candidate_slot_ids: &[MemoryId],
) {
    if candidate_slot_ids.is_empty() {
        return;
    }
    let seeds = candidate_slot_ids
        .iter()
        .filter(|slot_id| slots.contains_key(slot_id.as_str()))
        .cloned()
        .collect::<HashSet<_>>();
    if seeds.is_empty() {
        return;
    }

    let mut keep = seeds.clone();
    for slot_id in &seeds {
        let Some(slot) = slots.get(slot_id) else {
            continue;
        };
        for field in ["dependency_trigger_slot_ids", "dependency_target_slot_ids"] {
            keep.extend(
                slot.get(field)
                    .and_then(Value::as_array)
                    .into_iter()
                    .flatten()
                    .filter_map(Value::as_str)
                    .map(str::to_string),
            );
        }
    }
    let seed_slots = seeds
        .iter()
        .filter_map(|slot_id| slots.get(slot_id))
        .cloned()
        .collect::<Vec<_>>();
    for (slot_id, slot) in slots.iter() {
        if keep.contains(slot_id) || !slot_has_lifecycle_kind(slot) {
            continue;
        }
        if seed_slots
            .iter()
            .any(|seed| slots_share_subject(seed, slot))
        {
            keep.insert(slot_id.clone());
        }
    }
    slots.retain(|slot_id, _| keep.contains(slot_id));
}

fn slot_has_lifecycle_kind(slot: &Value) -> bool {
    let singular = slot.get("state_kind").and_then(Value::as_str);
    let mut kinds = slot
        .get("state_kinds")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
        .filter_map(Value::as_str)
        .chain(singular);
    kinds.any(|kind| matches!(kind, "derived" | "tombstone" | "unsupported"))
}

fn slots_share_subject(left: &Value, right: &Value) -> bool {
    let left_entity = json_string_field(left, "subject_entity_id");
    let right_entity = json_string_field(right, "subject_entity_id");
    if let (Some(left_entity), Some(right_entity)) = (left_entity, right_entity) {
        if left_entity == right_entity {
            return true;
        }
    }
    match (
        json_string_field(left, "subject"),
        json_string_field(right, "subject"),
    ) {
        (Some(left_subject), Some(right_subject)) => left_subject == right_subject,
        _ => false,
    }
}

fn json_string_field<'a>(value: &'a Value, field: &str) -> Option<&'a str> {
    value
        .get(field)
        .and_then(Value::as_str)
        .filter(|value| !value.is_empty())
}

fn push_unique_json_string(value: &mut Value, field: &str, item: &str) {
    let Some(items) = value.get_mut(field).and_then(Value::as_array_mut) else {
        return;
    };
    if !items.iter().any(|existing| existing.as_str() == Some(item)) {
        items.push(Value::String(item.to_string()));
    }
}

pub(crate) fn partition_state_selections(
    structured: Vec<StateReadSelection>,
    vector: Vec<StateReadSelection>,
) -> (Vec<StateReadSelection>, Vec<StateReadSelection>) {
    let mut seen_targets = HashSet::new();
    let mut targets = structured
        .iter()
        .filter(|selection| matches!(selection.role, StateReadRole::AnswerTarget))
        .filter(|selection| seen_targets.insert(selection.slot_id.clone()))
        .cloned()
        .collect::<Vec<_>>();
    if targets.is_empty() {
        targets = vector
            .iter()
            .filter(|selection| seen_targets.insert(selection.slot_id.clone()))
            .cloned()
            .map(|mut selection| {
                selection.role = StateReadRole::AnswerTarget;
                selection
            })
            .collect();
    }

    let target_slot_ids = targets
        .iter()
        .map(|selection| selection.slot_id.as_str())
        .collect::<HashSet<_>>();
    let mut seen_coverage = HashSet::new();
    let coverage = structured
        .into_iter()
        .filter(|selection| matches!(selection.role, StateReadRole::Supporting))
        .chain(vector)
        .filter(|selection| {
            !target_slot_ids.contains(selection.slot_id.as_str())
                && seen_coverage.insert(selection.slot_id.clone())
        })
        .map(|mut selection| {
            selection.role = StateReadRole::Supporting;
            selection
        })
        .collect();
    (targets, coverage)
}

fn run_bench_case_query_output(
    store: &MemoryStore,
    case: &BenchCase,
    config: &BenchmarkRunConfig,
    embeddings: &EmbeddingLookup,
    ingest: &IngestCaseOutput,
    ingest_ms: u128,
    extraction_rows: Vec<Value>,
) -> ZResult<BenchCaseOutput> {
    let gold_span_ids = gold_span_ids_for_case(case, &ingest);
    let query_embedding = embeddings.embed(&case.question)?;
    let at_ms = case.question_time_ms;
    let slot_rankings = if packs_claims(config) {
        Some(store.query_current_state_slot_rankings(
            &scope_for_case(case),
            query_embedding.clone(),
            &case.question,
            config
                .k
                .saturating_mul(STATE_SELECTOR_CANDIDATE_MULTIPLIER)
                .max(config.k),
            at_ms,
        )?)
    } else {
        None
    };
    let ranked_state_slot_ids = slot_rankings
        .as_ref()
        .map(|rankings| rankings.fused.clone())
        .unwrap_or_default();
    let slot_rankings_diag = slot_rankings.as_ref().map(|rankings| {
        serde_json::json!({
            "vector_top": rankings.vector.first(),
            "lexical_top": rankings.lexical.first(),
            "modalities_agree": !rankings.vector.is_empty()
                && rankings.vector.first() == rankings.lexical.first(),
            "fused_top": rankings.fused.iter().take(5).collect::<Vec<_>>(),
        })
    });
    #[allow(unused_mut)]
    let mut slot_rankings_diag = slot_rankings_diag;
    let vector_state_selections = ranked_state_slot_ids
        .iter()
        .take(config.k)
        .cloned()
        .map(|slot_id| StateReadSelection {
            slot_id,
            view: StateReadView::Current,
            role: StateReadRole::Supporting,
        })
        .collect::<Vec<_>>();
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
        query_embedding.clone(),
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
    // Fast path: when both retrieval modalities name the same top slot and that slot has at
    // most one temporal state (so no read-view choice exists), the selection is already
    // determined and the model call adds nothing.
    let fast_path_enabled = std::env::var("FINCH_MEMORY_SELECTOR_FAST_PATH")
        .map(|value| value != "0")
        .unwrap_or(true);
    let fast_path_selection = if packs_claims(config) && fast_path_enabled {
        slot_rankings
            .as_ref()
            .and_then(|rankings| {
                let top = rankings.vector.first()?;
                if rankings.lexical.first() != Some(top) {
                    return None;
                }
                let unambiguous = store
                    .slot_state_version_count(&scope_for_case(case), top, case.question_time_ms)
                    .is_ok_and(|versions| versions <= 1);
                unambiguous.then(|| {
                    vec![StateReadSelection {
                        slot_id: top.clone(),
                        view: StateReadView::Current,
                        role: StateReadRole::AnswerTarget,
                    }]
                })
            })
    } else {
        None
    };
    let fast_path_taken = fast_path_selection.is_some();
    let structured_state_selections = if let Some(selection) = fast_path_selection {
        selection
    } else if packs_claims(config) {
        select_state_slots(store, case, config, &ranked_state_slot_ids)?
    } else {
        Vec::new()
    };
    let (target_state_selections, coverage_state_selections) =
        partition_state_selections(structured_state_selections, vector_state_selections);
    let state_selections = target_state_selections
        .iter()
        .chain(&coverage_state_selections)
        .cloned()
        .collect::<Vec<_>>();
    let preferred_state_slot_ids = state_selections
        .iter()
        .map(|selection| selection.slot_id.clone())
        .collect::<Vec<_>>();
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
    if case.benchmark == BenchmarkKind::LongMemEval.as_str() && config.hybrid_source {
        let index = SessionLexicalIndex::build(case, ingest);
        let started = Instant::now();
        let hits = query_hybrid_source_spans(
            store,
            &scope_for_case(case),
            query_embedding,
            &case.question,
            &index,
            HybridSourceOptions::for_k(config.k),
            at_ms,
        )?;
        let retrieval = evaluate_span_hits_with_admission(
            &hits,
            &gold_span_ids,
            &case.required_exact_tokens,
            &[],
            config.k,
        );
        modes.push((
            "hybrid_source",
            hits,
            started.elapsed().as_millis(),
            retrieval,
        ));
    }
    let mut rows = Vec::new();
    let mut contexts = Vec::new();
    let mut projection_traces = Vec::new();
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
            Some(
                store.project_answer_ready_state_for_target_and_coverage_selections(
                    &format!("{}:{}", case.memory_stream_id, case.checkpoint_sequence),
                    &scope_for_case(case),
                    &case.question,
                    &completed,
                    &target_state_selections,
                    &coverage_state_selections,
                    256,
                    256,
                    at_ms,
                )?,
            )
        } else {
            None
        };
        let projection_trace = if mode == "vector" {
            state_projection
                .as_ref()
                .map(|projection| {
                    store.explain_answer_ready_state_for_target_slots(
                        &scope_for_case(case),
                        &case.question,
                        &completed,
                        &preferred_state_slot_ids,
                        &target_state_selections
                            .iter()
                            .map(|selection| selection.slot_id.clone())
                            .collect::<Vec<_>>(),
                        256,
                        at_ms,
                        projection,
                    )
                })
                .transpose()?
        } else {
            None
        };
        let context_hits = if let Some(state_projection) = state_projection.as_ref() {
            store.hydrate_answer_ready_state_evidence(
                &scope_for_case(case),
                state_projection,
                &completed,
            )?
        } else {
            completed.clone()
        };
        for &budget in &config.budgets {
            let pack_started = Instant::now();
            let context_options = ContextOptions {
                token_budget: budget,
                include_provenance: true,
            };
            let packed = if let Some(state_projection) = &state_projection {
                if state_projection.claims.is_empty()
                    && state_projection.set_states.is_empty()
                    && state_projection.corrections.is_empty()
                {
                    build_context(&context_hits, context_options)
                } else {
                    build_answer_ready_state_context(
                        &[],
                        state_projection,
                        &[],
                        &context_hits,
                        context_options,
                    )
                }
            } else {
                build_context(&context_hits, context_options)
            };
            if let Some(projection) = projection_trace.as_ref() {
                let mut packed_item_ids = packed
                    .included
                    .iter()
                    .map(|item| item.id.clone())
                    .collect::<Vec<_>>();
                let mut packed_slot_ids = packed
                    .included
                    .iter()
                    .flat_map(|item| item.slot_ids.iter().cloned())
                    .collect::<Vec<_>>();
                let packed_id_set = packed_item_ids
                    .iter()
                    .map(String::as_str)
                    .collect::<HashSet<_>>();
                let mut projected_item_ids = projection
                    .projected_claim_ids
                    .iter()
                    .chain(projection.projected_set_state_ids.iter())
                    .chain(projection.projected_rule_ids.iter())
                    .cloned()
                    .collect::<Vec<_>>();
                projected_item_ids.sort();
                projected_item_ids.dedup();
                let omitted_projected_item_ids = projected_item_ids
                    .into_iter()
                    .filter(|id| !packed_id_set.contains(id.as_str()))
                    .collect::<Vec<_>>();
                packed_item_ids.sort();
                packed_item_ids.dedup();
                packed_slot_ids.sort();
                packed_slot_ids.dedup();
                projection_traces.push(BenchProjectionTraceRow {
                    benchmark: case.benchmark.clone(),
                    case_id: case.case_id.clone(),
                    mode: mode.to_string(),
                    budget_tokens: budget,
                    question_time_ms: case.question_time_ms,
                    projection: projection.clone(),
                    packed_item_ids,
                    packed_slot_ids,
                    omitted_projected_item_ids,
                });
            }
            let pack_ms = pack_started.elapsed().as_millis();
            let context_metrics = score_context(case, &packed);
            contexts.push(BenchPackedContextRow {
                benchmark: case.benchmark.clone(),
                case_id: case.case_id.clone(),
                mode: mode.to_string(),
                budget_tokens: budget,
                question: case.question.clone(),
                question_time_ms: case.question_time_ms,
                support: packed.support.clone(),
                context: packed,
                slot_rankings: (mode == "vector")
                    .then(|| {
                        slot_rankings_diag.clone().map(|mut diag| {
                            diag["fast_path"] = serde_json::json!(fast_path_taken);
                            diag
                        })
                    })
                    .flatten(),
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
    Ok(BenchCaseOutput {
        rows,
        contexts,
        projection_traces,
        extraction_rows,
    })
}

pub(crate) fn local_task_type(case: &BenchCase) -> String {
    if case.benchmark == BenchmarkKind::Meme.as_str()
        || case.benchmark == BenchmarkKind::MemoryStress.as_str()
    {
        String::new()
    } else {
        case.task_type.clone()
    }
}

#[cfg(test)]
pub(crate) fn ingest_case(
    store: &MemoryStore,
    case: &BenchCase,
    embeddings: &EmbeddingLookup,
) -> ZResult<IngestCaseOutput> {
    let source_sequence_by_event_id = case
        .events
        .iter()
        .enumerate()
        .map(|(sequence_no, event)| (event.event_id.clone(), sequence_no))
        .collect::<HashMap<_, _>>();
    ingest_case_with_source_sequences(store, case, embeddings, &source_sequence_by_event_id)
}

fn ingest_case_with_source_sequences(
    store: &MemoryStore,
    case: &BenchCase,
    embeddings: &EmbeddingLookup,
    source_sequence_by_event_id: &HashMap<String, usize>,
) -> ZResult<IngestCaseOutput> {
    let mut span_ids_by_event_id = BTreeMap::new();
    let mut ingested_records = Vec::new();
    for (i, event) in case.events.iter().enumerate() {
        let sequence_no = source_sequence_by_event_id
            .get(&event.event_id)
            .copied()
            .unwrap_or(i);
        let input = episode_input_for_event(case, event, sequence_no);
        let ingested = ingest_episode(
            input,
            event.event_time_ms.unwrap_or(sequence_no as i64),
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
