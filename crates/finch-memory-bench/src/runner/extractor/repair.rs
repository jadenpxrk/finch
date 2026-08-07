use super::*;

pub(crate) const LIFECYCLE_REPAIR_PHASE: &str = "repair_lifecycle_state";

pub(crate) struct PreparedLifecycleRepair {
    pub(crate) request: Value,
    pub(crate) response: Value,
    pub(crate) cache_hit: bool,
    pub(crate) latency_ms: u128,
    pub(crate) request_hash: u64,
}

pub(crate) fn lifecycle_repair_is_configured(config: &BenchmarkRunConfig) -> bool {
    config.lifecycle_repair || config.lifecycle_repair_command.is_some()
}

/// Runs the selective lifecycle-repair phase for one extraction unit.
///
/// The phase only runs when it is explicitly configured, when the primary response left visible
/// user events completely uncovered, and when the case scope has an active `on_change` dependency
/// rule whose trigger slot is still waiting for post-rule evidence.
pub(crate) fn prepare_lifecycle_repair(
    store: &MemoryStore,
    case: &BenchCase,
    config: &BenchmarkRunConfig,
    primary_response: &Value,
) -> ZResult<Option<PreparedLifecycleRepair>> {
    if !lifecycle_repair_is_configured(config) {
        return Ok(None);
    }
    let cache_dir = config.extractor_cache_dir.as_ref().ok_or_else(|| {
        Status::invalid_argument("lifecycle repair cache directory is not configured")
    })?;
    let Some(request) = lifecycle_repair_request(store, case, primary_response)? else {
        return Ok(None);
    };
    fs::create_dir_all(cache_dir).map_err(Status::from)?;
    let request_hash = value_hash(&request);
    let cache_key = format!(
        "{}_{}_repair_{:016x}",
        LIFECYCLE_REPAIR_PROMPT_VERSION, case.benchmark, request_hash
    );
    let (response, mut cache_hit, mut latency_ms) = read_or_run_cached_command(
        cache_dir,
        &cache_key,
        "lifecycle-repair",
        LIFECYCLE_REPAIR_PROMPT_VERSION,
        &request,
        config.lifecycle_repair_command.as_deref(),
        "lifecycle repair cache miss; pass --lifecycle-repair-command to fill cache",
    )?;
    let (response, verifier_cache_hit, verifier_latency_ms) =
        verify_lifecycle_repair_response(cache_dir, config, &request, &response)?;
    cache_hit &= verifier_cache_hit;
    latency_ms += verifier_latency_ms;
    Ok(Some(PreparedLifecycleRepair {
        request,
        response,
        cache_hit,
        latency_ms,
        request_hash,
    }))
}

fn verify_lifecycle_repair_response(
    cache_dir: &Path,
    config: &BenchmarkRunConfig,
    repair_request: &Value,
    repair_response: &Value,
) -> ZResult<(Value, bool, u128)> {
    let verification_request =
        lifecycle_repair_verification_request(repair_request, repair_response);
    let Some(candidates) = verification_request["candidates"].as_array() else {
        return Ok((json!({"claims": [], "corrections": []}), true, 0));
    };
    if candidates.is_empty() {
        return Ok((json!({"claims": [], "corrections": []}), true, 0));
    }

    let request_hash = value_hash(&verification_request);
    let cache_key = format!(
        "{}_{}_{:016x}",
        LIFECYCLE_REPAIR_VERIFIER_PROMPT_VERSION, LIFECYCLE_REPAIR_PHASE, request_hash
    );
    let (verification_response, cache_hit, latency_ms) = read_or_run_cached_command(
        cache_dir,
        &cache_key,
        "lifecycle-repair-verifier",
        LIFECYCLE_REPAIR_VERIFIER_PROMPT_VERSION,
        &verification_request,
        config.lifecycle_repair_command.as_deref(),
        "lifecycle repair verifier cache miss; pass --lifecycle-repair-command to fill cache",
    )?;
    let accepted =
        accepted_lifecycle_repair_candidates(&verification_request, &verification_response)?;
    let mut filtered = repair_response.clone();
    for field in ["claims", "corrections"] {
        let records = repair_response[field]
            .as_array()
            .into_iter()
            .flatten()
            .enumerate()
            .filter(|(index, _)| {
                accepted.contains(&format!("{}:{index}", &field[..field.len() - 1]))
            })
            .map(|(_, record)| record.clone())
            .collect::<Vec<_>>();
        filtered[field] = Value::Array(records);
    }
    Ok((filtered, cache_hit, latency_ms))
}

fn lifecycle_repair_verification_request(repair_request: &Value, repair_response: &Value) -> Value {
    let events = repair_request["events"]
        .as_array()
        .into_iter()
        .flatten()
        .filter_map(|event| event["event_id"].as_str().map(|event_id| (event_id, event)))
        .collect::<HashMap<_, _>>();
    let slots = repair_request["waiting_trigger_slots"]
        .as_array()
        .into_iter()
        .flatten()
        .filter_map(|slot| slot["slot_id"].as_str().map(|slot_id| (slot_id, slot)))
        .collect::<HashMap<_, _>>();
    let claim_slots = repair_response["claims"]
        .as_array()
        .into_iter()
        .flatten()
        .filter_map(|claim| Some((claim["id"].as_str()?, claim["slot_id"].as_str()?)))
        .collect::<HashMap<_, _>>();

    let mut candidates = Vec::new();
    for field in ["claims", "corrections"] {
        for (index, record) in repair_response[field]
            .as_array()
            .into_iter()
            .flatten()
            .enumerate()
        {
            let slot_id = if field == "claims" {
                record["slot_id"].as_str()
            } else {
                record["target_slot_id"].as_str().or_else(|| {
                    record["target_ids"]
                        .as_array()
                        .into_iter()
                        .flatten()
                        .filter_map(Value::as_str)
                        .find_map(|target_id| claim_slots.get(target_id).copied())
                })
            };
            let Some(slot) = slot_id.and_then(|slot_id| slots.get(slot_id).copied()) else {
                continue;
            };
            if slot["current_value"].is_null() && slot["current_state_text"].is_null() {
                continue;
            }
            let evidence_events = record["source_event_ids"]
                .as_array()
                .into_iter()
                .flatten()
                .filter_map(Value::as_str)
                .filter_map(|event_id| events.get(event_id).copied())
                .cloned()
                .collect::<Vec<_>>();
            if evidence_events.is_empty() {
                continue;
            }
            candidates.push(json!({
                "candidate_id": format!("{}:{index}", &field[..field.len() - 1]),
                "record_type": &field[..field.len() - 1],
                "record": record,
                "waiting_slot": slot,
                "evidence_events": evidence_events,
            }));
        }
    }
    json!({
        "phase": "verify_lifecycle_repair",
        "candidates": candidates,
        "response_schema": {
            "decisions": [{
                "candidate_id": "candidate_id from this request",
                "accepted": "boolean"
            }]
        }
    })
}

fn accepted_lifecycle_repair_candidates(
    verification_request: &Value,
    verification_response: &Value,
) -> ZResult<HashSet<String>> {
    let known = verification_request["candidates"]
        .as_array()
        .into_iter()
        .flatten()
        .filter_map(|candidate| candidate["candidate_id"].as_str())
        .collect::<HashSet<_>>();
    let decisions = verification_response["decisions"]
        .as_array()
        .ok_or_else(|| {
            Status::invalid_argument("lifecycle repair verifier response has no decisions")
        })?;
    let mut seen = HashSet::new();
    let mut accepted = HashSet::new();
    for decision in decisions {
        let candidate_id = decision["candidate_id"].as_str().ok_or_else(|| {
            Status::invalid_argument("lifecycle repair verifier decision has no candidate_id")
        })?;
        if !known.contains(candidate_id) {
            return Err(Status::invalid_argument(format!(
                "lifecycle repair verifier returned unknown candidate {candidate_id}"
            )));
        }
        if !seen.insert(candidate_id) {
            return Err(Status::invalid_argument(format!(
                "lifecycle repair verifier returned duplicate candidate {candidate_id}"
            )));
        }
        if decision["accepted"].as_bool().ok_or_else(|| {
            Status::invalid_argument("lifecycle repair verifier decision has no boolean accepted")
        })? {
            accepted.insert(candidate_id.to_string());
        }
    }
    Ok(accepted)
}

/// Builds the repair request, or `None` when the structural trigger does not hold.
pub(crate) fn lifecycle_repair_request(
    store: &MemoryStore,
    case: &BenchCase,
    primary_response: &Value,
) -> ZResult<Option<Value>> {
    let uncovered = uncovered_visible_user_events(case, primary_response);
    if uncovered.is_empty() {
        return Ok(None);
    }
    let waiting = waiting_trigger_slots(store, case)?;
    if waiting.is_empty() {
        return Ok(None);
    }
    Ok(Some(json!({
        "phase": LIFECYCLE_REPAIR_PHASE,
        "events": uncovered.iter().map(|event| {
            json!({
                "event_id": &event.event_id,
                "session_id": &event.session_id,
                "actor": &event.actor,
                "text": &event.text,
                "event_time_ms": event.event_time_ms,
            })
        }).collect::<Vec<_>>(),
        "waiting_trigger_slots": waiting,
        "response_schema": {
            "claims": [{
                "id": "optional",
                "text": "claim text",
                "subject": "stable entity or object",
                "predicate": "stable relation or attribute",
                "slot_id": "exact slot_id from waiting_trigger_slots, or null",
                "object_value": "current value",
                "claim_kind": "optional preference|fact|event|relationship|constraint|task_state|other",
                "polarity": "optional affirmative|negative|uncertain",
                "source_event_ids": ["event id from this request"],
                "valid_from_ms": "optional integer",
                "valid_to_ms": "optional integer",
                "confidence": "optional number"
            }],
            "corrections": [{
                "id": "optional",
                "operation": "retract|replace|tombstone|restore|forget|mark_stale",
                "target_type": "claim|span",
                "target_ids": ["optional ids from this response"],
                "target_subject": "structured target subject",
                "target_predicate": "structured target predicate",
                "target_slot_id": "exact slot_id from waiting_trigger_slots, or null",
                "new_value": "replacement value for replace, otherwise null",
                "source_event_ids": ["event id from this request"],
                "effective_at_ms": "optional integer",
                "reason": "optional string"
            }]
        }
    })))
}

/// Visible user events whose IDs no primary record cites.
pub(crate) fn uncovered_visible_user_events<'a>(
    case: &'a BenchCase,
    primary_response: &Value,
) -> Vec<&'a BenchEvent> {
    let covered = ["claims", "rules", "corrections", "entities", "slot_aliases"]
        .into_iter()
        .flat_map(|field| primary_response[field].as_array().into_iter().flatten())
        .flat_map(|record| record["source_event_ids"].as_array().into_iter().flatten())
        .filter_map(Value::as_str)
        .collect::<HashSet<_>>();
    case.events
        .iter()
        .filter(|event| matches!(actor_kind(&event.actor), ActorKind::User))
        .filter(|event| !covered.contains(event.event_id.as_str()))
        .collect()
}

/// Trigger slots of active `on_change` rules that have not received a trigger claim newer than the
/// rule itself. Continuous-projection rules never wait.
pub(crate) fn waiting_trigger_slots(store: &MemoryStore, case: &BenchCase) -> ZResult<Vec<Value>> {
    let scope = scope_for_case(case);
    let at_ms = extractor_catalog_at_ms(case);
    let rules = store
        .scan_rules(&scope, usize::MAX, at_ms)?
        .into_iter()
        .filter(|rule| matches!(rule.activation, finch_memory::RuleActivation::OnChange))
        .collect::<Vec<_>>();
    if rules.is_empty() {
        return Ok(Vec::new());
    }
    let slots = store
        .scan_slots(&scope, usize::MAX, at_ms)?
        .into_iter()
        .map(|slot| (slot.slot_key.clone(), slot))
        .collect::<HashMap<_, _>>();
    let mut current_claims = HashMap::new();
    for claim in store.scan_current_claims(&scope, usize::MAX, at_ms)? {
        let Some(slot_id) = claim.slot_id.clone() else {
            continue;
        };
        current_claims
            .entry(slot_id)
            .and_modify(|current: &mut finch_memory::ClaimRecord| {
                if (claim_state_time_ms(&claim), &claim.id)
                    > (claim_state_time_ms(current), &current.id)
                {
                    *current = claim.clone();
                }
            })
            .or_insert(claim);
    }

    let mut waiting = BTreeMap::<String, Value>::new();
    for rule in &rules {
        let Some(slot_id) = rule.trigger_slot_id.as_deref() else {
            continue;
        };
        if waiting.contains_key(slot_id) {
            continue;
        }
        let Some(slot) = slots.get(slot_id) else {
            continue;
        };
        let current = current_claims.get(slot_id);
        let has_post_rule_evidence = current.is_some_and(|claim| {
            claim_state_time_ms(claim) > rule.valid_from_ms.unwrap_or(i64::MIN)
        });
        if has_post_rule_evidence {
            continue;
        }
        waiting.insert(
            slot_id.to_string(),
            json!({
                "slot_id": slot_id,
                "subject": slot.subject.clone().unwrap_or_else(|| slot.subject_key.clone()),
                "predicate": slot.predicate.clone().unwrap_or_else(|| slot.predicate_key.clone()),
                "current_value": current.and_then(|claim| claim.object_value.clone()),
                "current_state_text": current.map(|claim| claim.claim_text.clone()),
                "current_valid_from_ms": current.and_then(|claim| claim.valid_from_ms),
                "current_observed_at_ms": current.map(|claim| claim.observed_at_ms),
            }),
        );
    }
    Ok(waiting.into_values().collect())
}

/// Merges accepted repair claims/corrections into the primary response, returning the merged count.
pub(crate) fn merge_lifecycle_repair_response(
    primary_response: &mut Value,
    repair: &PreparedLifecycleRepair,
) -> ZResult<usize> {
    if !primary_response.is_object() {
        return Err(Status::invalid_argument(
            "extractor response must be an object to merge lifecycle repair records",
        ));
    }
    let parsed =
        serde_json::from_value::<ExtractorResponse>(repair.response.clone()).map_err(|err| {
            Status::invalid_argument(format!("invalid lifecycle repair response: {err}"))
        })?;
    if !parsed.entities.is_empty() || !parsed.slot_aliases.is_empty() || !parsed.rules.is_empty() {
        return Err(Status::invalid_argument(
            "lifecycle repair response may only emit claims and corrections",
        ));
    }
    for field in ["answer", "answers", "citations", "benchmark", "case_id"] {
        if !repair.response[field].is_null() {
            return Err(Status::invalid_argument(format!(
                "lifecycle repair response must not emit {field}"
            )));
        }
    }

    let waiting_slot_ids = repair.request["waiting_trigger_slots"]
        .as_array()
        .into_iter()
        .flatten()
        .filter_map(|slot| slot["slot_id"].as_str())
        .collect::<HashSet<_>>();
    let repair_event_ids = repair.request["events"]
        .as_array()
        .into_iter()
        .flatten()
        .filter_map(|event| event["event_id"].as_str())
        .collect::<HashSet<_>>();
    let namespace = format!("repair_{:016x}_", repair.request_hash);
    let mut used_identities = primary_record_identities(primary_response);

    let mut repair_claim_ids = HashMap::<String, String>::new();
    let mut merged_claims = Vec::new();
    for (index, claim) in repair
        .response
        .get("claims")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
        .enumerate()
    {
        let mut claim = claim.clone();
        let external_id = claim["id"].as_str().map(str::to_string);
        let namespaced_id = namespaced_repair_id(
            &namespace,
            index,
            external_id.as_deref(),
            &mut used_identities,
        );
        if let Some(external_id) = external_id.filter(|id| !id.trim().is_empty()) {
            repair_claim_ids.insert(external_id, namespaced_id.clone());
        }
        claim["id"] = Value::String(namespaced_id);
        retain_repair_source_event_ids(&mut claim, &repair_event_ids);
        retain_known_slot_reference(&mut claim, "slot_id", &waiting_slot_ids);
        merged_claims.push(claim);
    }

    let mut merged_corrections = Vec::new();
    for (index, correction) in repair
        .response
        .get("corrections")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
        .enumerate()
    {
        let mut correction = correction.clone();
        let namespaced_id = namespaced_repair_id(
            &namespace,
            index,
            correction["id"].as_str(),
            &mut used_identities,
        );
        correction["id"] = Value::String(namespaced_id);
        if let Some(target_ids) = correction["target_ids"].as_array() {
            let namespaced_targets = target_ids
                .iter()
                .filter_map(Value::as_str)
                .filter_map(|target_id| repair_claim_ids.get(target_id).cloned())
                .map(Value::String)
                .collect::<Vec<_>>();
            correction["target_ids"] = Value::Array(namespaced_targets);
        }
        retain_repair_source_event_ids(&mut correction, &repair_event_ids);
        retain_known_slot_reference(&mut correction, "target_slot_id", &waiting_slot_ids);
        merged_corrections.push(correction);
    }

    let merged = merged_claims.len() + merged_corrections.len();
    extend_response_records(primary_response, "claims", merged_claims);
    extend_response_records(primary_response, "corrections", merged_corrections);
    Ok(merged)
}

fn primary_record_identities(primary_response: &Value) -> HashSet<String> {
    ["claims", "corrections", "rules", "entities", "slot_aliases"]
        .into_iter()
        .flat_map(|field| primary_response[field].as_array().into_iter().flatten())
        .flat_map(|record| {
            record["id"]
                .as_str()
                .into_iter()
                .chain(record["text"].as_str())
                .map(safe_id)
                .collect::<Vec<_>>()
        })
        .collect()
}

pub(super) fn namespaced_repair_id(
    namespace: &str,
    index: usize,
    external_id: Option<&str>,
    used_identities: &mut HashSet<String>,
) -> String {
    let external_id = external_id.map(str::trim).unwrap_or_default();
    let mut candidate = if external_id.is_empty() {
        format!("{namespace}{index}")
    } else {
        format!("{namespace}{index}_{external_id}")
    };
    let mut attempt = 0usize;
    while !used_identities.insert(safe_id(&candidate)) {
        attempt += 1;
        candidate = format!("{namespace}{index}_{attempt}_{external_id}");
    }
    candidate
}

fn retain_known_slot_reference(record: &mut Value, field: &str, known_slot_ids: &HashSet<&str>) {
    let bound = record[field]
        .as_str()
        .is_some_and(|slot_id| known_slot_ids.contains(slot_id));
    if !bound && !record[field].is_null() {
        record[field] = Value::Null;
    }
}

pub(super) fn retain_repair_source_event_ids(record: &mut Value, repair_event_ids: &HashSet<&str>) {
    let source_event_ids = record["source_event_ids"]
        .as_array()
        .into_iter()
        .flatten()
        .filter_map(Value::as_str)
        .filter(|event_id| repair_event_ids.contains(*event_id))
        .map(|event_id| Value::String(event_id.to_string()))
        .collect::<Vec<_>>();
    record["source_event_ids"] = Value::Array(source_event_ids);
}

pub(super) fn extend_response_records(
    primary_response: &mut Value,
    field: &str,
    records: Vec<Value>,
) {
    if records.is_empty() {
        return;
    }
    if !primary_response[field].is_array() {
        primary_response[field] = Value::Array(Vec::new());
    }
    if let Some(existing) = primary_response[field].as_array_mut() {
        existing.extend(records);
    }
}

fn claim_state_time_ms(claim: &finch_memory::ClaimRecord) -> i64 {
    claim.valid_from_ms.unwrap_or(claim.observed_at_ms)
}
