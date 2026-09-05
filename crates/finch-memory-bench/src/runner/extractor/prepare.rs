use super::*;

pub(crate) struct PreparedExtractor {
    pub(crate) response: Value,
    pub(crate) cache_hit: bool,
    pub(crate) latency_ms: u128,
    pub(crate) cache_key: String,
    pub(crate) request_hash: u64,
    pub(crate) prompt_version: &'static str,
}

pub(crate) fn prepare_extractor(
    store: &MemoryStore,
    case: &BenchCase,
    config: &BenchmarkRunConfig,
) -> ZResult<Option<PreparedExtractor>> {
    let Some(command) = config.extractor_command.as_deref() else {
        return Ok(None);
    };
    let cache_dir = config
        .extractor_cache_dir
        .as_ref()
        .ok_or_else(|| Status::invalid_argument("extractor cache directory is not configured"))?;
    fs::create_dir_all(cache_dir).map_err(Status::from)?;
    let catalog_at_ms = extractor_catalog_at_ms(case);
    let scope = scope_for_case(case);
    let known_slots = store.canonical_slot_binding_contexts(&scope, usize::MAX, catalog_at_ms)?;
    let ontology = store
        .ontology(&scope)?
        .map(|ontology| {
            serde_json::to_value(ontology)
                .map_err(|err| Status::internal(format!("ontology is not serializable: {err}")))
        })
        .transpose()?;
    let mut request = extractor_request_with_catalog(case, &known_slots);
    attach_ontology(&mut request, ontology.as_ref());
    let prompt_version = extractor_prompt_version(&request);
    let request_hash = value_hash(&request);
    let cache_key = format!(
        "{}_{}_events_{:016x}",
        prompt_version, case.benchmark, request_hash
    );
    let (mut response, mut cache_hit, mut latency_ms) = read_or_run_cached_command(
        cache_dir,
        &cache_key,
        "extractor",
        prompt_version,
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
    if response["supports_identity_extraction"].as_bool() == Some(true) {
        let identity_request = identity_extractor_request(case, &response);
        let identity_request_hash = value_hash(&identity_request);
        let identity_cache_key = format!(
            "{}_{}_entities_{:016x}",
            IDENTITY_EXTRACTOR_PROMPT_VERSION, case.benchmark, identity_request_hash
        );
        let (identity_response, identity_cache_hit, identity_latency_ms) =
            read_or_run_cached_command(
                cache_dir,
                &identity_cache_key,
                "identity-extractor",
                IDENTITY_EXTRACTOR_PROMPT_VERSION,
                &identity_request,
                Some(command),
                "identity extractor cache miss; pass --extractor-command to fill cache",
            )?;
        merge_identity_response(&mut response, &identity_response)?;
        cache_hit &= identity_cache_hit;
        latency_ms += identity_latency_ms;
    }
    if response["supports_slot_binding"].as_bool() == Some(true) {
        if let Some(binding_request) = slot_binding_request(&response, &known_slots) {
            let binding_request_hash = value_hash(&binding_request);
            let binding_cache_key = format!(
                "{}_{}_slots_{:016x}",
                SLOT_BINDER_PROMPT_VERSION, case.benchmark, binding_request_hash
            );
            let (binding_response, binding_cache_hit, binding_latency_ms) =
                read_or_run_cached_command(
                    cache_dir,
                    &binding_cache_key,
                    "slot-binder",
                    SLOT_BINDER_PROMPT_VERSION,
                    &binding_request,
                    Some(command),
                    "slot binder cache miss; pass --extractor-command to fill cache",
                )?;
            apply_slot_binding_response(&mut response, &binding_request, &binding_response)?;
            drop_dependency_rule_repair_unproven_bindings(&mut response, &binding_request);
            cache_hit &= binding_cache_hit;
            latency_ms += binding_latency_ms;
        }
    }
    drop_dependency_rule_repair_self_loops(&mut response);
    if let Some(repair) = lifecycle_repair.as_ref() {
        // Repair candidates were bound against a narrower, event-authorized catalog. Merge them
        // after the ordinary binder so its wider catalog cannot move those trusted bindings.
        merge_lifecycle_repair_response(&mut response, repair)?;
    }
    // Explicit destructive corrections the binder left unbound get one narrow, source-grounded
    // pass at the existing catalog before the response becomes correction records.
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
    Ok(Some(PreparedExtractor {
        response,
        cache_hit,
        latency_ms,
        cache_key,
        request_hash,
        prompt_version,
    }))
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
