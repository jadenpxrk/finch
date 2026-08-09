use super::*;

pub(crate) const LIFECYCLE_REPAIR_PHASE: &str = "repair_lifecycle_state";
const LIFECYCLE_REPAIR_VERIFIER_PHASE: &str = "verify_lifecycle_repair";
const LIFECYCLE_REPAIR_GROUNDED_RECOVERY_PHASE: &str = "recover_lifecycle_repair_grounding";
const LIFECYCLE_REPAIR_SLOT_CONFIRMER_PHASE: &str = "confirm_lifecycle_repair_slot";

pub(crate) struct PreparedLifecycleRepair {
    /// Event/slot authority for this pass. Held by Finch and never sent to a model.
    pub(crate) authority: Value,
    pub(crate) response: Value,
    pub(crate) cache_hit: bool,
    pub(crate) latency_ms: u128,
    pub(crate) request_hash: u64,
}

/// One lifecycle-repair pass: what a model may see, and the canonical authority it may not.
pub(crate) struct LifecycleRepairPlan {
    /// Source-surface repair request. Carries visible events only, never canonical slot identity.
    pub(crate) request: Value,
    /// The events, repairable trigger slots, and event-slot pairs this pass may bind.
    pub(crate) authority: Value,
    /// Canonical binding contexts restricted to the repairable trigger slots this pass authorized.
    pub(crate) known_slots: Vec<CanonicalSlotBindingContext>,
}

/// One state-bearing event and the repairable trigger slots that event is allowed to repair.
struct EventRepairFrontier<'a> {
    event: &'a BenchEvent,
    slot_ids: Vec<String>,
}

pub(crate) fn lifecycle_repair_is_configured(config: &BenchmarkRunConfig) -> bool {
    config.lifecycle_repair || config.lifecycle_repair_command.is_some()
}

/// Runs the bounded lifecycle-repair phase for one extraction unit.
///
/// The phase only runs when it is explicitly configured and when at least one state-bearing event
/// may still repair a trigger slot of an active `on_change` dependency rule. The repair model only
/// reports source surfaces; canonical identity is decided afterwards by the shared slot binder,
/// and the authorized event-slot subset is enforced on the bound result.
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
    let Some(plan) = lifecycle_repair_plan(store, case, primary_response)? else {
        return Ok(None);
    };
    fs::create_dir_all(cache_dir).map_err(Status::from)?;
    let request_hash = value_hash(&plan.request);
    let cache_key = format!(
        "{}_{}_repair_{:016x}",
        LIFECYCLE_REPAIR_PROMPT_VERSION, case.benchmark, request_hash
    );
    let (mut response, mut cache_hit, mut latency_ms) = read_or_run_cached_command(
        cache_dir,
        &cache_key,
        "lifecycle-repair",
        LIFECYCLE_REPAIR_PROMPT_VERSION,
        &plan.request,
        config.lifecycle_repair_command.as_deref(),
        "lifecycle repair cache miss; pass --lifecycle-repair-command to fill cache",
    )?;
    clear_repair_slot_references(&mut response);
    let (binding_cache_hit, binding_latency_ms) = bind_lifecycle_repair_candidates(
        cache_dir,
        config,
        case,
        &plan.known_slots,
        &mut response,
    )?;
    cache_hit &= binding_cache_hit;
    latency_ms += binding_latency_ms;
    let (response, verifier_cache_hit, verifier_latency_ms) =
        verify_lifecycle_repair_response(cache_dir, config, &plan.authority, &response)?;
    cache_hit &= verifier_cache_hit;
    latency_ms += verifier_latency_ms;
    Ok(Some(PreparedLifecycleRepair {
        authority: plan.authority,
        response,
        cache_hit,
        latency_ms,
        request_hash,
    }))
}

/// Drops every slot identity a repair payload carries before canonical binding runs.
///
/// Repair extraction reports source surfaces only, so a `slot_id` or `target_slot_id` in the
/// payload was never authorized by Finch. Stale cache entries and hand-written or external
/// responses are cleared here too, so the binder is the only writer of canonical slot identity.
pub(crate) fn clear_repair_slot_references(repair_response: &mut Value) {
    let Some(response) = repair_response.as_object_mut() else {
        return;
    };
    for field in ["claims", "corrections"] {
        for record in response
            .get_mut(field)
            .and_then(Value::as_array_mut)
            .into_iter()
            .flatten()
        {
            let Some(record) = record.as_object_mut() else {
                continue;
            };
            record.remove("slot_id");
            record.remove("target_slot_id");
        }
    }
}

/// Binds repair surface candidates to canonical slots through the shared slot binder.
///
/// The catalog is restricted to the repairable trigger slots this pass authorized, so a candidate
/// can only reach a slot some later transition may actually repair. Candidates the binder leaves
/// unmatched or ambiguous stay unbound, and every downstream stage drops them.
fn bind_lifecycle_repair_candidates(
    cache_dir: &Path,
    config: &BenchmarkRunConfig,
    case: &BenchCase,
    known_slots: &[CanonicalSlotBindingContext],
    repair_response: &mut Value,
) -> ZResult<(bool, u128)> {
    let Some(binding_request) = slot_binding_request(repair_response, known_slots) else {
        return Ok((true, 0));
    };
    let request_hash = value_hash(&binding_request);
    let cache_key = format!(
        "{}_{}_repair_slots_{:016x}",
        LIFECYCLE_REPAIR_BINDER_PROMPT_VERSION, case.benchmark, request_hash
    );
    let (binding_response, cache_hit, latency_ms) = read_or_run_cached_command(
        cache_dir,
        &cache_key,
        "lifecycle-repair-slot-binder",
        LIFECYCLE_REPAIR_BINDER_PROMPT_VERSION,
        &binding_request,
        config.lifecycle_repair_command.as_deref(),
        "lifecycle repair slot binding cache miss; pass --lifecycle-repair-command to fill cache",
    )?;
    apply_slot_binding_response(repair_response, &binding_request, &binding_response)?;
    Ok((cache_hit, latency_ms))
}

/// Runs the candidate-centered verifier, then confirms its accepts from the stored slot outward.
fn verify_lifecycle_repair_response(
    cache_dir: &Path,
    config: &BenchmarkRunConfig,
    authority: &Value,
    repair_response: &Value,
) -> ZResult<(Value, bool, u128)> {
    let verification_request = lifecycle_repair_verification_request(authority, repair_response);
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
    let (verification_response, mut cache_hit, mut latency_ms) = read_or_run_cached_command(
        cache_dir,
        &cache_key,
        "lifecycle-repair-verifier",
        LIFECYCLE_REPAIR_VERIFIER_PROMPT_VERSION,
        &verification_request,
        config.lifecycle_repair_command.as_deref(),
        "lifecycle repair verifier cache miss; pass --lifecycle-repair-command to fill cache",
    )?;
    let mut accepted =
        accepted_lifecycle_repair_candidates(&verification_request, &verification_response)?;
    let (recovery_cache_hit, recovery_latency_ms) = recover_grounded_lifecycle_repair_candidates(
        cache_dir,
        config,
        &verification_request,
        &mut accepted,
    )?;
    cache_hit &= recovery_cache_hit;
    latency_ms += recovery_latency_ms;
    let (confirmation_cache_hit, confirmation_latency_ms) =
        confirm_lifecycle_repair_slots(cache_dir, config, &verification_request, &mut accepted)?;
    cache_hit &= confirmation_cache_hit;
    latency_ms += confirmation_latency_ms;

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

/// Gives first-gate rejects one source-grounded recovery attempt before final confirmation.
fn recover_grounded_lifecycle_repair_candidates(
    cache_dir: &Path,
    config: &BenchmarkRunConfig,
    verification_request: &Value,
    accepted: &mut HashSet<String>,
) -> ZResult<(bool, u128)> {
    let Some(recovery_request) =
        lifecycle_repair_grounded_recovery_request(verification_request, accepted)
    else {
        return Ok((true, 0));
    };
    let request_hash = value_hash(&recovery_request);
    let cache_key = format!(
        "{}_{}_{:016x}",
        LIFECYCLE_REPAIR_GROUNDED_RECOVERY_PROMPT_VERSION,
        LIFECYCLE_REPAIR_GROUNDED_RECOVERY_PHASE,
        request_hash
    );
    let (recovery_response, cache_hit, latency_ms) = read_or_run_cached_command(
        cache_dir,
        &cache_key,
        "lifecycle-repair-grounded-recovery",
        LIFECYCLE_REPAIR_GROUNDED_RECOVERY_PROMPT_VERSION,
        &recovery_request,
        config.lifecycle_repair_command.as_deref(),
        "lifecycle repair grounded recovery cache miss; pass --lifecycle-repair-command to fill cache",
    )?;
    accepted.extend(grounded_lifecycle_repair_recoveries(
        &recovery_request,
        &recovery_response,
    )?);
    Ok((cache_hit, latency_ms))
}

/// Narrows first-gate accepts to the records a slot-centered decision also accepted.
fn confirm_lifecycle_repair_slots(
    cache_dir: &Path,
    config: &BenchmarkRunConfig,
    verification_request: &Value,
    accepted: &mut HashSet<String>,
) -> ZResult<(bool, u128)> {
    let Some(confirmation_request) =
        lifecycle_repair_slot_confirmation_request(verification_request, accepted)
    else {
        return Ok((true, 0));
    };
    let request_hash = value_hash(&confirmation_request);
    let cache_key = format!(
        "{}_{}_{:016x}",
        LIFECYCLE_REPAIR_SLOT_CONFIRMER_PROMPT_VERSION,
        LIFECYCLE_REPAIR_SLOT_CONFIRMER_PHASE,
        request_hash
    );
    let (confirmation_response, cache_hit, latency_ms) = read_or_run_cached_command(
        cache_dir,
        &cache_key,
        "lifecycle-repair-slot-confirmer",
        LIFECYCLE_REPAIR_SLOT_CONFIRMER_PROMPT_VERSION,
        &confirmation_request,
        config.lifecycle_repair_command.as_deref(),
        "lifecycle repair slot confirmation cache miss; pass --lifecycle-repair-command to fill cache",
    )?;
    let confirmed =
        confirmed_lifecycle_repair_slot_candidates(&confirmation_request, &confirmation_response)?;
    accepted.retain(|candidate_id| confirmed.contains(candidate_id));
    Ok((cache_hit, latency_ms))
}

/// Builds the verifier request from bound records that cite an authorized event-slot pair.
///
/// A record that never bound, that bound outside the citing event's authorized subset, or that
/// bound to a slot without prior state never becomes a candidate, so no decision can accept it.
pub(crate) fn lifecycle_repair_verification_request(
    authority: &Value,
    repair_response: &Value,
) -> Value {
    let events = authority["events"]
        .as_array()
        .into_iter()
        .flatten()
        .filter_map(|event| event["event_id"].as_str().map(|event_id| (event_id, event)))
        .collect::<HashMap<_, _>>();
    let slots = authority["repairable_trigger_slots"]
        .as_array()
        .into_iter()
        .flatten()
        .filter_map(|slot| slot["slot_id"].as_str().map(|slot_id| (slot_id, slot)))
        .collect::<HashMap<_, _>>();
    let authorized_pairs = authorized_event_slot_pairs(authority);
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
            let Some(slot_id) = repair_record_slot_id(record, &claim_slots) else {
                continue;
            };
            let Some(slot) = slots.get(slot_id).copied() else {
                continue;
            };
            if !slot_has_prior_state(slot) {
                continue;
            }
            let source_event_ids = authorized_source_event_ids(record, slot_id, &authorized_pairs);
            if source_event_ids.is_empty() {
                continue;
            }
            let evidence_events = source_event_ids
                .iter()
                .filter_map(|event_id| events.get(*event_id).copied())
                .cloned()
                .collect::<Vec<_>>();
            if evidence_events.is_empty() {
                continue;
            }
            let mut authorized_record = record.clone();
            authorized_record["source_event_ids"] = source_event_id_array(source_event_ids);
            candidates.push(json!({
                "candidate_id": format!("{}:{index}", &field[..field.len() - 1]),
                "record_type": &field[..field.len() - 1],
                "record": authorized_record,
                "repair_slot": slot,
                "evidence_events": evidence_events,
            }));
        }
    }
    json!({
        "phase": LIFECYCLE_REPAIR_VERIFIER_PHASE,
        "candidates": candidates,
        "response_schema": {
            "decisions": [{
                "candidate_id": "candidate_id from this request",
                "accepted": "boolean"
            }]
        }
    })
}

/// Builds a slot-centered request for the candidates the first gate accepted.
pub(crate) fn lifecycle_repair_slot_confirmation_request(
    verification_request: &Value,
    accepted: &HashSet<String>,
) -> Option<Value> {
    let candidates = verification_request["candidates"]
        .as_array()
        .into_iter()
        .flatten()
        .filter(|candidate| {
            candidate["candidate_id"]
                .as_str()
                .is_some_and(|candidate_id| accepted.contains(candidate_id))
        })
        .map(|candidate| {
            json!({
                "candidate_id": candidate["candidate_id"],
                "record_type": candidate["record_type"],
                "repair_slot": candidate["repair_slot"],
                "record": candidate["record"],
                "evidence_events": candidate["evidence_events"],
            })
        })
        .collect::<Vec<_>>();
    if candidates.is_empty() {
        return None;
    }
    Some(json!({
        "phase": LIFECYCLE_REPAIR_SLOT_CONFIRMER_PHASE,
        "candidates": candidates,
        "response_schema": {
            "decisions": [{
                "candidate_id": "candidate_id from this request",
                "accepted": "boolean"
            }]
        }
    }))
}

/// Builds a recovery request containing only candidates the first verifier did not accept.
pub(crate) fn lifecycle_repair_grounded_recovery_request(
    verification_request: &Value,
    accepted: &HashSet<String>,
) -> Option<Value> {
    let candidates = verification_request["candidates"]
        .as_array()
        .into_iter()
        .flatten()
        .filter(|candidate| {
            candidate["candidate_id"]
                .as_str()
                .is_some_and(|candidate_id| !accepted.contains(candidate_id))
        })
        .cloned()
        .collect::<Vec<_>>();
    if candidates.is_empty() {
        return None;
    }
    Some(json!({
        "phase": LIFECYCLE_REPAIR_GROUNDED_RECOVERY_PHASE,
        "candidates": candidates,
        "response_schema": {
            "decisions": [{
                "candidate_id": "candidate_id from this request",
                "relationship": "same_attribute, cause_or_input, or unrelated_or_ambiguous",
                "stored_attribute_quote": "exact excerpt from repair_slot.current_state_text",
                "evidence_attribute_quote": "exact excerpt from one evidence event text"
            }]
        }
    }))
}

/// Accepts recovery decisions only when both claimed attribute excerpts are exact source slices.
pub(crate) fn grounded_lifecycle_repair_recoveries(
    recovery_request: &Value,
    recovery_response: &Value,
) -> ZResult<HashSet<String>> {
    let candidates = recovery_request["candidates"]
        .as_array()
        .into_iter()
        .flatten()
        .filter_map(|candidate| Some((candidate["candidate_id"].as_str()?, candidate)))
        .collect::<HashMap<_, _>>();
    let decisions = recovery_response["decisions"].as_array().ok_or_else(|| {
        Status::invalid_argument("lifecycle repair grounded recovery has no decisions")
    })?;
    let mut seen = HashSet::new();
    let mut recovered = HashSet::new();
    for decision in decisions {
        let candidate_id = decision["candidate_id"].as_str().ok_or_else(|| {
            Status::invalid_argument(
                "lifecycle repair grounded recovery decision has no candidate_id",
            )
        })?;
        let candidate = candidates.get(candidate_id).copied().ok_or_else(|| {
            Status::invalid_argument(format!(
                "lifecycle repair grounded recovery returned unknown candidate {candidate_id}"
            ))
        })?;
        if !seen.insert(candidate_id) {
            return Err(Status::invalid_argument(format!(
                "lifecycle repair grounded recovery returned duplicate candidate {candidate_id}"
            )));
        }
        let relationship = decision["relationship"].as_str().ok_or_else(|| {
            Status::invalid_argument(
                "lifecycle repair grounded recovery decision has no relationship",
            )
        })?;
        if !matches!(
            relationship,
            "same_attribute" | "cause_or_input" | "unrelated_or_ambiguous"
        ) {
            return Err(Status::invalid_argument(format!(
                "lifecycle repair grounded recovery returned unknown relationship {relationship}"
            )));
        }
        if relationship != "same_attribute" {
            continue;
        }
        let stored_quote = exact_nonempty_quote(decision, "stored_attribute_quote")?;
        let evidence_quote = exact_nonempty_quote(decision, "evidence_attribute_quote")?;
        let stored_text = candidate["repair_slot"]["current_state_text"]
            .as_str()
            .unwrap_or_default();
        let evidence_grounded = candidate["evidence_events"]
            .as_array()
            .into_iter()
            .flatten()
            .filter_map(|event| event["text"].as_str())
            .any(|text| text.contains(evidence_quote));
        if stored_text.contains(stored_quote) && evidence_grounded {
            recovered.insert(candidate_id.to_string());
        }
    }
    Ok(recovered)
}

fn exact_nonempty_quote<'a>(decision: &'a Value, field: &str) -> ZResult<&'a str> {
    decision[field]
        .as_str()
        .filter(|quote| !quote.trim().is_empty())
        .ok_or_else(|| {
            Status::invalid_argument(format!(
                "lifecycle repair grounded recovery decision has no non-empty {field}"
            ))
        })
}

fn accepted_lifecycle_repair_candidates(
    verification_request: &Value,
    verification_response: &Value,
) -> ZResult<HashSet<String>> {
    accepted_repair_decisions(
        verification_request,
        verification_response,
        "lifecycle repair verifier",
    )
}

/// Reads one accept decision per supplied candidate, failing closed on anything else.
///
/// A candidate the answer never decided is simply never accepted, and an unknown, repeated, or
/// non-boolean decision fails the pass instead of letting a partially understood answer through.
pub(crate) fn confirmed_lifecycle_repair_slot_candidates(
    confirmation_request: &Value,
    confirmation_response: &Value,
) -> ZResult<HashSet<String>> {
    accepted_repair_decisions(
        confirmation_request,
        confirmation_response,
        "lifecycle repair slot confirmation",
    )
}

fn accepted_repair_decisions(
    request: &Value,
    response: &Value,
    purpose: &str,
) -> ZResult<HashSet<String>> {
    let known = request["candidates"]
        .as_array()
        .into_iter()
        .flatten()
        .filter_map(|candidate| candidate["candidate_id"].as_str())
        .collect::<HashSet<_>>();
    let decisions = response["decisions"]
        .as_array()
        .ok_or_else(|| Status::invalid_argument(format!("{purpose} response has no decisions")))?;
    let mut seen = HashSet::new();
    let mut accepted = HashSet::new();
    for decision in decisions {
        let candidate_id = decision["candidate_id"].as_str().ok_or_else(|| {
            Status::invalid_argument(format!("{purpose} decision has no candidate_id"))
        })?;
        if !known.contains(candidate_id) {
            return Err(Status::invalid_argument(format!(
                "{purpose} returned unknown candidate {candidate_id}"
            )));
        }
        if !seen.insert(candidate_id) {
            return Err(Status::invalid_argument(format!(
                "{purpose} returned duplicate candidate {candidate_id}"
            )));
        }
        if decision["accepted"].as_bool().ok_or_else(|| {
            Status::invalid_argument(format!("{purpose} decision has no boolean accepted"))
        })? {
            accepted.insert(candidate_id.to_string());
        }
    }
    Ok(accepted)
}

/// Builds the repair pass, or `None` when no event may bind a repairable trigger slot.
///
/// The model-facing request carries visible events and a source-surface schema only. The canonical
/// slot catalog stays on the Finch side: the authorized event-slot subsets travel in `authority`,
/// and the binding catalog is the core canonical slot context of those same slots.
pub(crate) fn lifecycle_repair_plan(
    store: &MemoryStore,
    case: &BenchCase,
    primary_response: &Value,
) -> ZResult<Option<LifecycleRepairPlan>> {
    let repairable = repairable_trigger_slots(store, case)?;
    if repairable.is_empty() {
        return Ok(None);
    }
    let frontier = lifecycle_repair_frontier(case, primary_response, &repairable);
    if frontier.is_empty() {
        return Ok(None);
    }
    let offered = frontier
        .iter()
        .flat_map(|entry| entry.slot_ids.iter().cloned())
        .collect::<BTreeSet<_>>();
    let known_slots = store
        .canonical_slot_binding_contexts(
            &scope_for_case(case),
            usize::MAX,
            extractor_catalog_at_ms(case),
        )?
        .into_iter()
        .filter(|context| offered.contains(&context.slot_id))
        .collect::<Vec<_>>();
    // Without a canonical binding context no surface candidate can ever bind, so the pass would
    // spend a repair call on records every downstream stage would then drop.
    if known_slots.is_empty() {
        return Ok(None);
    }
    let events = frontier
        .iter()
        .map(|entry| {
            json!({
                "event_id": &entry.event.event_id,
                "session_id": &entry.event.session_id,
                "actor": &entry.event.actor,
                "text": &entry.event.text,
                "event_time_ms": entry.event.event_time_ms,
            })
        })
        .collect::<Vec<_>>();
    let request = json!({
        "phase": LIFECYCLE_REPAIR_PHASE,
        "events": events,
        "response_schema": {
            "claims": [{
                "id": "optional",
                "text": "claim text",
                "subject": "subject surface exactly as the event states it",
                "predicate": "relation or attribute surface exactly as the event states it",
                "object_value": "new value the event states",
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
                "target_subject": "changed subject surface exactly as the event states it",
                "target_predicate": "changed relation or attribute surface exactly as the event states it",
                "new_value": "replacement value for replace, otherwise null",
                "source_event_ids": ["event id from this request"],
                "effective_at_ms": "optional integer",
                "reason": "optional string"
            }]
        }
    });
    let authority = json!({
        "events": events,
        "repairable_trigger_slots": repairable
            .iter()
            .filter(|slot| offered.contains(&slot.slot_id))
            .map(|slot| {
                json!({
                    "slot_id": &slot.slot_id,
                    "subject": slot.subject.clone().unwrap_or_else(|| slot.subject_key.clone()),
                    "predicate": slot.predicate.clone().unwrap_or_else(|| slot.predicate_key.clone()),
                    "current_value": &slot.current_value,
                    "current_state_text": &slot.current_state_text,
                    "current_valid_from_ms": slot.current_valid_from_ms,
                    "current_observed_at_ms": slot.current_observed_at_ms,
                })
            })
            .collect::<Vec<_>>(),
        "event_slot_candidates": frontier.iter().map(|entry| {
            json!({
                "event_id": &entry.event.event_id,
                "slot_ids": &entry.slot_ids,
            })
        }).collect::<Vec<_>>(),
    });
    Ok(Some(LifecycleRepairPlan {
        request,
        authority,
        known_slots,
    }))
}

/// Trigger slots of active `on_change` rules that a later transition can still repair.
pub(crate) fn repairable_trigger_slots(
    store: &MemoryStore,
    case: &BenchCase,
) -> ZResult<Vec<finch_memory::RepairableTriggerSlot>> {
    store.repairable_trigger_slots(
        &scope_for_case(case),
        usize::MAX,
        extractor_catalog_at_ms(case),
    )
}

/// The event-to-slot pairs a repair pass may bind.
///
/// Only state-bearing events are eligible; assistant-only events stay advisory raw evidence.
/// Primary lifecycle coverage comes from claims and corrections, so an event whose only primary
/// records are entities, aliases, or rules is still fully uncovered and may bind any repairable
/// slot. A partially captured event stays on the canonical subjects it already asserted and never
/// revisits a slot it already covered. The frontier authorizes binding results; it is never shown
/// to the repair model.
fn lifecycle_repair_frontier<'a>(
    case: &'a BenchCase,
    primary_response: &Value,
    repairable: &[finch_memory::RepairableTriggerSlot],
) -> Vec<EventRepairFrontier<'a>> {
    let mut primary_state_records = HashMap::<&str, Vec<&Value>>::new();
    for record in ["claims", "corrections"]
        .into_iter()
        .flat_map(|field| primary_response[field].as_array().into_iter().flatten())
    {
        for event_id in record["source_event_ids"]
            .as_array()
            .into_iter()
            .flatten()
            .filter_map(Value::as_str)
        {
            primary_state_records
                .entry(event_id)
                .or_default()
                .push(record);
        }
    }

    case.events
        .iter()
        .filter(|event| {
            matches!(
                finch_memory::shared_state_evidence_role([actor_kind(&event.actor)]),
                finch_memory::SharedStateEvidenceRole::StateBearing
            )
        })
        .filter_map(|event| {
            let slot_ids = match primary_state_records.get(event.event_id.as_str()) {
                None => repairable
                    .iter()
                    .map(|slot| slot.slot_id.clone())
                    .collect::<Vec<_>>(),
                Some(records) => uncovered_same_subject_slot_ids(records, repairable),
            };
            (!slot_ids.is_empty()).then_some(EventRepairFrontier { event, slot_ids })
        })
        .collect()
}

/// Repairable slots a partially captured event may still repair.
///
/// A slot qualifies when it shares a structured canonical subject with one of the event's primary
/// records and no primary record from that event already covers it. Coverage is recognized by
/// exact slot ID first and by canonicalized subject and predicate as the pre-binding fallback.
pub(crate) fn uncovered_same_subject_slot_ids(
    records: &[&Value],
    repairable: &[finch_memory::RepairableTriggerSlot],
) -> Vec<String> {
    let ambiguous_subject_keys = repairable
        .iter()
        .fold(
            HashMap::<&str, HashSet<String>>::new(),
            |mut by_key, slot| {
                let identity = slot
                    .subject_entity_id
                    .as_deref()
                    .map(|entity_id| format!("entity\u{1f}{entity_id}"))
                    .unwrap_or_else(|| subject_identity(&slot.subject_key));
                by_key
                    .entry(slot.subject_key.as_str())
                    .or_default()
                    .insert(identity);
                by_key
            },
        )
        .into_iter()
        .filter_map(|(subject_key, identities)| (identities.len() > 1).then_some(subject_key))
        .collect::<HashSet<_>>();
    let mut subjects = HashSet::new();
    let mut covered_slot_ids = HashSet::new();
    let mut covered_slot_keys = HashSet::new();
    for record in records {
        if let Some(slot_id) = record_slot_reference(record) {
            covered_slot_ids.insert(slot_id);
            if let Some(slot) = repairable.iter().find(|slot| slot.slot_id == slot_id) {
                if let Some(entity_id) = &slot.subject_entity_id {
                    subjects.insert(format!("entity\u{1f}{entity_id}"));
                } else if !ambiguous_subject_keys.contains(slot.subject_key.as_str()) {
                    subjects.insert(subject_identity(&slot.subject_key));
                }
                continue;
            }
        }
        let Some(subject_key) = record_subject(record)
            .map(canonical_slot_part)
            .filter(|key| !key.is_empty())
        else {
            continue;
        };
        if ambiguous_subject_keys.contains(subject_key.as_str()) {
            continue;
        }
        subjects.insert(subject_identity(&subject_key));
        if let Some(predicate_key) = record_predicate(record)
            .map(canonical_slot_part)
            .filter(|key| !key.is_empty())
        {
            covered_slot_keys.insert((subject_key, predicate_key));
        }
    }

    repairable
        .iter()
        .filter(|slot| !covered_slot_ids.contains(slot.slot_id.as_str()))
        .filter(|slot| {
            !covered_slot_keys.contains(&(slot.subject_key.clone(), slot.predicate_key.clone()))
        })
        .filter(|slot| {
            slot_subject_identities(slot)
                .iter()
                .any(|identity| subjects.contains(identity))
        })
        .map(|slot| slot.slot_id.clone())
        .collect()
}

/// Structured canonical subject identities of a repairable slot.
fn slot_subject_identities(slot: &finch_memory::RepairableTriggerSlot) -> Vec<String> {
    slot.subject_entity_id
        .iter()
        .map(|entity_id| format!("entity\u{1f}{entity_id}"))
        .chain((!slot.subject_key.is_empty()).then(|| subject_identity(&slot.subject_key)))
        .collect()
}

fn subject_identity(subject_key: &str) -> String {
    format!("subject\u{1f}{subject_key}")
}

/// Claims and corrections name the same slot endpoint under record-type-specific keys.
fn record_subject(record: &Value) -> Option<&str> {
    record["subject"]
        .as_str()
        .or_else(|| record["target_subject"].as_str())
}

fn record_predicate(record: &Value) -> Option<&str> {
    record["predicate"]
        .as_str()
        .or_else(|| record["target_predicate"].as_str())
}

fn record_slot_reference(record: &Value) -> Option<&str> {
    record["slot_id"]
        .as_str()
        .or_else(|| record["target_slot_id"].as_str())
}

/// The exact canonical slot a bound repair record lands on.
///
/// A correction may reach its slot through the bound repair claims it targets, which is the only
/// indirection the repair contract allows.
fn repair_record_slot_id<'a>(
    record: &'a Value,
    claim_slots: &HashMap<&str, &'a str>,
) -> Option<&'a str> {
    record_slot_reference(record).or_else(|| {
        record["target_ids"]
            .as_array()
            .into_iter()
            .flatten()
            .filter_map(Value::as_str)
            .find_map(|target_id| claim_slots.get(target_id).copied())
    })
}

/// Whether an authorized slot still carries the prior state a proposed transition supersedes.
fn slot_has_prior_state(slot: &Value) -> bool {
    ["current_value", "current_state_text"]
        .into_iter()
        .any(|field| {
            slot[field]
                .as_str()
                .is_some_and(|text| !text.trim().is_empty())
        })
}

/// The event-slot pairs this pass authorized, read back from its own authority.
fn authorized_event_slot_pairs(authority: &Value) -> HashSet<(&str, &str)> {
    authority["event_slot_candidates"]
        .as_array()
        .into_iter()
        .flatten()
        .filter_map(|candidate| {
            let event_id = candidate["event_id"].as_str()?;
            let slot_ids = candidate["slot_ids"].as_array()?;
            Some(
                slot_ids
                    .iter()
                    .filter_map(Value::as_str)
                    .map(move |slot_id| (event_id, slot_id)),
            )
        })
        .flatten()
        .collect()
}

/// The events a record cites that this pass authorized to repair `slot_id`.
///
/// An empty result means the record bound to a slot outside the citing events' authorized subset.
fn authorized_source_event_ids<'a>(
    record: &'a Value,
    slot_id: &str,
    authorized_pairs: &HashSet<(&str, &str)>,
) -> Vec<&'a str> {
    let mut seen = HashSet::new();
    record["source_event_ids"]
        .as_array()
        .into_iter()
        .flatten()
        .filter_map(Value::as_str)
        .filter(|event_id| authorized_pairs.contains(&(*event_id, slot_id)))
        .filter(|event_id| seen.insert(*event_id))
        .collect()
}

/// Merges accepted repair claims/corrections into the primary response, returning the merged count.
///
/// A record that never bound, or whose bound slot lies outside the authorized subset of every
/// event it cites, is dropped rather than rebound.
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

    let authorized_pairs = authorized_event_slot_pairs(&repair.authority);
    let namespace = format!("repair_{:016x}_", repair.request_hash);
    let mut used_identities = primary_record_identities(primary_response);

    let mut repair_claim_ids = HashMap::<&str, String>::new();
    let mut merged_claim_slots = HashMap::<&str, &str>::new();
    let mut merged_claims = Vec::new();
    for (index, claim) in repair
        .response
        .get("claims")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
        .enumerate()
    {
        let Some(slot_id) = claim["slot_id"].as_str() else {
            continue;
        };
        let source_event_ids = authorized_source_event_ids(claim, slot_id, &authorized_pairs);
        if source_event_ids.is_empty() {
            continue;
        }
        let external_id = claim["id"].as_str().filter(|id| !id.trim().is_empty());
        let namespaced_id =
            namespaced_repair_id(&namespace, index, external_id, &mut used_identities);
        if let Some(external_id) = external_id {
            repair_claim_ids.insert(external_id, namespaced_id.clone());
            merged_claim_slots.insert(external_id, slot_id);
        }
        let mut claim = claim.clone();
        claim["id"] = Value::String(namespaced_id);
        claim["source_event_ids"] = source_event_id_array(source_event_ids);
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
        let Some(slot_id) = repair_record_slot_id(correction, &merged_claim_slots) else {
            continue;
        };
        let source_event_ids = authorized_source_event_ids(correction, slot_id, &authorized_pairs);
        if source_event_ids.is_empty() {
            continue;
        }
        let mut correction = correction.clone();
        correction["id"] = Value::String(namespaced_repair_id(
            &namespace,
            index,
            correction["id"].as_str(),
            &mut used_identities,
        ));
        if let Some(target_ids) = correction["target_ids"].as_array() {
            let namespaced_targets = target_ids
                .iter()
                .filter_map(Value::as_str)
                .filter_map(|target_id| repair_claim_ids.get(target_id).cloned())
                .map(Value::String)
                .collect::<Vec<_>>();
            correction["target_ids"] = Value::Array(namespaced_targets);
        }
        correction["source_event_ids"] = source_event_id_array(source_event_ids);
        merged_corrections.push(correction);
    }

    let merged = merged_claims.len() + merged_corrections.len();
    extend_response_records(primary_response, "claims", merged_claims);
    extend_response_records(primary_response, "corrections", merged_corrections);
    Ok(merged)
}

fn source_event_id_array(event_ids: Vec<&str>) -> Value {
    Value::Array(
        event_ids
            .into_iter()
            .map(|event_id| Value::String(event_id.to_string()))
            .collect(),
    )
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
