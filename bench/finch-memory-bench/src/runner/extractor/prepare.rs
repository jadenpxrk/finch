use super::*;

pub(crate) struct PreparedExtractor {
    pub(crate) response: Value,
    pub(crate) cache_hit: bool,
    pub(crate) latency_ms: u128,
    pub(crate) cache_key: String,
    pub(crate) request_hash: u64,
}

pub(crate) fn prepare_extractor(
    store: &MemoryStore,
    case: &BenchCase,
    config: &BenchmarkRunConfig,
    embeddings: Option<&EmbeddingLookup>,
) -> ZResult<Option<PreparedExtractor>> {
    let Some(command) = config.extractor_command.as_deref() else {
        return Ok(None);
    };
    let _command_case = enter_command_case(&case.case_id, Some(&case.memory_stream_id), None);
    let cache_dir = config
        .extractor_cache_dir
        .as_ref()
        .ok_or_else(|| Status::invalid_argument("extractor cache directory is not configured"))?;
    fs::create_dir_all(cache_dir).map_err(Status::from)?;
    let catalog_at_ms = extractor_catalog_at_ms(case);
    let search_k = slot_search_k();
    let known_slots = match (search_k, embeddings) {
        (Some(k), Some(embeddings)) => {
            searched_slot_contexts(store, case, embeddings, k, catalog_at_ms)?
        }
        _ => store.canonical_slot_binding_contexts(
            &scope_for_case(case),
            usize::MAX,
            catalog_at_ms,
        )?,
    };
    let request = extractor_request_with_catalog(case, &known_slots);
    let request_hash = value_hash(&request);
    let cache_key = format!(
        "{}_{}_events_{:016x}",
        EXTRACTOR_PROMPT_VERSION, case.benchmark, request_hash
    );
    let (mut response, mut cache_hit, mut latency_ms) = read_or_run_cached_command(
        cache_dir,
        &cache_key,
        "extractor",
        EXTRACTOR_PROMPT_VERSION,
        &request,
        Some(command),
        "extractor cache miss; pass --extractor-command to fill cache",
    )?;
    let primary_response = response.clone();
    let lifecycle_repair = prepare_lifecycle_repair(store, case, config, &response)?;
    if let Some(repair) = lifecycle_repair.as_ref() {
        cache_hit &= repair.cache_hit;
        latency_ms += repair.latency_ms;
    }
    if let Some(repair) = prepare_dependency_rule_repair(store, case, config, &primary_response)? {
        merge_dependency_rule_repair_response(&mut response, &repair)?;
        cache_hit &= repair.cache_hit;
        latency_ms += repair.latency_ms;
    }

    if response["supports_identity_extraction"].as_bool() == Some(true)
        && std::env::var_os("FINCH_MEMORY_SKIP_IDENTITY").is_none()
    {
        let (hit, latency) = run_identity_extractor(cache_dir, command, case, &mut response)?;
        cache_hit &= hit;
        latency_ms += latency;
    }

    if search_k.is_some() || response["supports_slot_binding"].as_bool() == Some(true) {
        let (hit, latency) =
            run_slot_binder(cache_dir, command, case, &known_slots, &mut response)?;
        cache_hit &= hit;
        latency_ms += latency;
    }
    drop_dependency_rule_repair_self_loops(&mut response);
    if let Some(repair) = lifecycle_repair.as_ref() {
        merge_lifecycle_repair_response(&mut response, repair)?;
    }

    let (correction_target_cache_hit, correction_target_latency_ms) =
        resolve_unbound_correction_targets(
            cache_dir,
            Some(command),
            case,
            &known_slots,
            &mut response,
        )?;
    cache_hit &= correction_target_cache_hit;
    latency_ms += correction_target_latency_ms;
    let (forget_target_cache_hit, forget_target_latency_ms) =
        expand_forget_targets(cache_dir, Some(command), case, &known_slots, &mut response)?;
    cache_hit &= forget_target_cache_hit;
    latency_ms += forget_target_latency_ms;
    Ok(Some(PreparedExtractor {
        response,
        cache_hit,
        latency_ms,
        cache_key,
        request_hash,
    }))
}

/// FINCH_MEMORY_SLOT_SEARCH_K turns on search-first matching: each event of the batch finds its
/// k nearest slots, and only those slots go to the extractor and the binder.
fn slot_search_k() -> Option<usize> {
    std::env::var("FINCH_MEMORY_SLOT_SEARCH_K")
        .ok()?
        .parse()
        .ok()
        .filter(|k| *k > 0)
}

/// Gives each claim candidate the events it came from, so the binder can tell whether a short
/// name ("Kestrel") is the same thing as a longer one in the catalog ("Kestrel Cloud").
fn attach_binding_evidence(binding_request: &mut Value, case: &BenchCase, response: &Value) {
    let events = case
        .events
        .iter()
        .map(|event| (event.event_id.as_str(), event))
        .collect::<HashMap<_, _>>();
    let claims = response["claims"].as_array().cloned().unwrap_or_default();
    for candidate in binding_request["candidates"]
        .as_array_mut()
        .into_iter()
        .flatten()
    {
        let Some(index) = candidate["candidate_id"]
            .as_str()
            .and_then(|id| id.strip_prefix("claim:"))
            .and_then(|index| index.parse::<usize>().ok())
        else {
            continue;
        };
        let evidence = claims
            .get(index)
            .map(cited_source_event_ids)
            .unwrap_or_default()
            .iter()
            .filter_map(|event_id| events.get(event_id.as_str()))
            .map(|event| Value::String(event.text.clone()))
            .collect::<Vec<_>>();
        candidate["evidence_events"] = Value::Array(evidence);
    }
}

/// Clears a claim binding whose subject shares no word with any name of the bound slot's
/// subject. The apply step rewrites a bound claim to the slot's own surface, so a binder slip
/// ("user / employer" bound to "Mike / employer") would otherwise move a fact to another person.
fn drop_cross_subject_claim_bindings(
    response: &mut Value,
    known_slots: &[CanonicalSlotBindingContext],
) {
    let slots = known_slots
        .iter()
        .map(|slot| (slot.slot_id.as_str(), slot))
        .collect::<HashMap<_, _>>();
    for claim in response
        .get_mut("claims")
        .and_then(Value::as_array_mut)
        .into_iter()
        .flatten()
    {
        let Some(slot) = claim["slot_id"].as_str().and_then(|id| slots.get(id)) else {
            continue;
        };
        let words = |text: &str| {
            canonical_slot_part(text)
                .split(' ')
                .filter(|word| !word.is_empty())
                .map(str::to_string)
                .collect::<HashSet<_>>()
        };
        let claim_words = words(claim["subject"].as_str().unwrap_or_default());
        let shares_name = std::iter::once(slot.subject.as_str())
            .chain(slot.canonical_entity_name.as_deref())
            .chain(slot.entity_aliases.iter().map(String::as_str))
            .chain(slot.slot_aliases.iter().map(|alias| alias.subject.as_str()))
            .any(|name| !words(name).is_disjoint(&claim_words));
        if !shares_name {
            claim["slot_id"] = Value::Null;
        }
    }
}

fn searched_slot_contexts(
    store: &MemoryStore,
    case: &BenchCase,
    embeddings: &EmbeddingLookup,
    k: usize,
    at_ms: Option<i64>,
) -> ZResult<Vec<CanonicalSlotBindingContext>> {
    let scope = scope_for_case(case);
    let mut slot_ids = BTreeSet::new();
    for event in &case.events {
        let embedding = embeddings.embed(&event.text)?;
        let rankings =
            store.query_current_state_slot_rankings(&scope, embedding, &event.text, k, at_ms)?;
        slot_ids.extend(rankings.fused);
    }
    if slot_ids.is_empty() {
        return Ok(Vec::new());
    }
    Ok(store
        .canonical_slot_binding_contexts(&scope, usize::MAX, at_ms)?
        .into_iter()
        .filter(|slot| slot_ids.contains(&slot.slot_id))
        .collect())
}

fn run_identity_extractor(
    cache_dir: &Path,
    command: &str,
    case: &BenchCase,
    response: &mut Value,
) -> ZResult<(bool, u128)> {
    let identity_request = identity_extractor_request(case, response);
    let identity_request_hash = value_hash(&identity_request);
    let identity_cache_key = format!(
        "{}_{}_entities_{:016x}",
        IDENTITY_EXTRACTOR_PROMPT_VERSION, case.benchmark, identity_request_hash
    );
    let (identity_response, identity_cache_hit, identity_latency_ms) = read_or_run_cached_command(
        cache_dir,
        &identity_cache_key,
        "identity-extractor",
        IDENTITY_EXTRACTOR_PROMPT_VERSION,
        &identity_request,
        Some(command),
        "identity extractor cache miss; pass --extractor-command to fill cache",
    )?;
    merge_identity_response(response, &identity_response)?;
    Ok((identity_cache_hit, identity_latency_ms))
}

fn run_slot_binder(
    cache_dir: &Path,
    command: &str,
    case: &BenchCase,
    known_slots: &[CanonicalSlotBindingContext],
    response: &mut Value,
) -> ZResult<(bool, u128)> {
    let Some(mut binding_request) = slot_binding_request(response, known_slots) else {
        return Ok((true, 0));
    };
    if slot_search_k().is_some() {
        attach_binding_evidence(&mut binding_request, case, response);
    }
    let binding_request_hash = value_hash(&binding_request);
    let binding_cache_key = format!(
        "{}_{}_slots_{:016x}",
        SLOT_BINDER_PROMPT_VERSION, case.benchmark, binding_request_hash
    );
    let (binding_response, binding_cache_hit, binding_latency_ms) = read_or_run_cached_command(
        cache_dir,
        &binding_cache_key,
        "slot-binder",
        SLOT_BINDER_PROMPT_VERSION,
        &binding_request,
        Some(command),
        "slot binder cache miss; pass --extractor-command to fill cache",
    )?;
    apply_slot_binding_response(response, &binding_request, &binding_response)?;
    drop_dependency_rule_repair_unproven_bindings(response, &binding_request);
    if slot_search_k().is_some() {
        drop_cross_subject_claim_bindings(response, known_slots);
    }
    Ok((binding_cache_hit, binding_latency_ms))
}

fn merge_identity_response(state_response: &mut Value, identity_response: &Value) -> ZResult<()> {
    for field in ["entities", "slot_aliases"] {
        let records = identity_response[field].as_array().ok_or_else(|| {
            Status::invalid_argument(format!("identity extractor response has no {field}"))
        })?;
        state_response[field] = Value::Array(records.clone());
    }
    Ok(())
}
