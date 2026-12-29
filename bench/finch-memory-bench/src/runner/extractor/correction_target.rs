use super::*;

pub(crate) const CORRECTION_TARGET_RESOLVER_PHASE: &str = "resolve_correction_targets";
const CORRECTION_CANDIDATE_PREFIX: &str = "correction:";

/// Resolves destructive corrections whose structured target ordinary slot binding left unbound.
///
/// An explicit deletion or retraction is otherwise lost whenever the source names the changed
/// field differently from the canonical slot that stores it. This pass carries only those
/// corrections, the visible events each one cites, and the existing canonical slot catalog, and it
/// may do nothing but assign one supplied slot id to the correction it came from. Core still runs
/// its target-existence check afterwards, so a null, unusable, or missing decision leaves the
/// correction exactly where ordinary binding left it.
pub(crate) fn resolve_unbound_correction_targets(
    cache_dir: &Path,
    command: Option<&str>,
    case: &BenchCase,
    known_slots: &[CanonicalSlotBindingContext],
    extractor_response: &mut Value,
) -> ZResult<(bool, u128)> {
    let Some(request) = correction_target_resolution_request(case, known_slots, extractor_response)
    else {
        return Ok((true, 0));
    };
    fs::create_dir_all(cache_dir).map_err(Status::from)?;
    let request_hash = value_hash(&request);
    let cache_key = format!(
        "{}_{}_correction_targets_{:016x}",
        CORRECTION_TARGET_RESOLVER_PROMPT_VERSION, case.benchmark, request_hash
    );
    let (response, cache_hit, latency_ms) = read_or_run_cached_command(
        cache_dir,
        &cache_key,
        "correction-target-resolver",
        CORRECTION_TARGET_RESOLVER_PROMPT_VERSION,
        &request,
        command,
        "correction target resolver cache miss; pass --extractor-command to fill cache",
    )?;
    apply_correction_target_resolution_response(extractor_response, &request, &response);
    Ok((cache_hit, latency_ms))
}

/// Builds the resolver request, or `None` when no correction needs it.
///
/// Every candidate carries its own slot catalog, so a decision is only ever valid for the
/// correction it was made for.
pub(crate) fn correction_target_resolution_request(
    case: &BenchCase,
    known_slots: &[CanonicalSlotBindingContext],
    extractor_response: &Value,
) -> Option<Value> {
    let slot_candidates = known_slots.iter().map(slot_candidate).collect::<Vec<_>>();
    if slot_candidates.is_empty() {
        return None;
    }
    let events = case
        .events
        .iter()
        .map(|event| (event.event_id.as_str(), event))
        .collect::<HashMap<_, _>>();
    let (claim_ids, claim_endpoints) = pending_claim_identity(case, extractor_response, &events);
    let context = CorrectionCandidateContext {
        case,
        events: &events,
        claim_ids: &claim_ids,
        claim_endpoints: &claim_endpoints,
        slot_candidates: &slot_candidates,
    };
    let candidates = extractor_response["corrections"]
        .as_array()
        .into_iter()
        .flatten()
        .enumerate()
        .filter_map(|(index, correction)| {
            unresolved_correction_candidate(&context, correction, index)
        })
        .collect::<Vec<_>>();
    if candidates.is_empty() {
        return None;
    }
    Some(json!({
        "phase": CORRECTION_TARGET_RESOLVER_PHASE,
        "candidates": candidates,
        "response_schema": {
            "resolutions": [{
                "candidate_id": "candidate_id from this request",
                "slot_id": "exact slot_id from that candidate's own slot_candidates, or null"
            }]
        }
    }))
}

struct CorrectionCandidateContext<'a> {
    case: &'a BenchCase,
    events: &'a HashMap<&'a str, &'a BenchEvent>,
    claim_ids: &'a HashSet<String>,
    claim_endpoints: &'a HashSet<(String, String)>,
    slot_candidates: &'a [Value],
}

/// One correction this phase may resolve, or `None` when it must not enter the phase.
///
/// The gate is structural. The operation must be one that requires an existing claim target, the
/// record must still name that target only through source surfaces, and the events it cites must
/// be visible and state bearing. An endpoint the catalog or a same-batch claim already grounds
/// stays on the deterministic core path, where one existing slot resolves without a model and
/// several are rejected as ambiguous.
fn unresolved_correction_candidate(
    context: &CorrectionCandidateContext<'_>,
    correction: &Value,
    index: usize,
) -> Option<Value> {
    let CorrectionCandidateContext {
        case,
        events,
        claim_ids,
        claim_endpoints,
        slot_candidates,
    } = *context;
    if correction["target_slot_id"]
        .as_str()
        .is_some_and(|slot_id| !slot_id.trim().is_empty())
    {
        return None;
    }
    let operation = correction["operation"].as_str()?;
    if !parse_correction_operation(operation)
        .ok()?
        .requires_existing_claim_target()
    {
        return None;
    }
    if correction["target_type"].as_str().unwrap_or("claim") != "claim" {
        return None;
    }
    let resolved_by_target_ids = correction["target_ids"]
        .as_array()
        .into_iter()
        .flatten()
        .filter_map(Value::as_str)
        .any(|target_id| claim_ids.contains(target_id));
    if resolved_by_target_ids {
        return None;
    }
    let target_subject = correction["target_subject"].as_str()?;
    let target_predicate = correction["target_predicate"].as_str()?;
    let target_endpoint = (
        canonical_slot_part(target_subject),
        canonical_slot_part(target_predicate),
    );
    if target_endpoint.0.is_empty() || target_endpoint.1.is_empty() {
        return None;
    }
    if claim_endpoints.contains(&target_endpoint) {
        return None;
    }
    let endpoint = json!({"subject": target_subject, "predicate": target_predicate});
    if slot_candidates
        .iter()
        .any(|slot| slot_catalog_supports_candidate(slot, &endpoint))
    {
        return None;
    }
    let source_event_ids = cited_source_event_ids(correction);
    if source_event_ids.is_empty()
        || source_event_ids
            .iter()
            .any(|event_id| !events.contains_key(event_id.as_str()))
        || !has_state_bearing_source(case, &source_event_ids)
    {
        return None;
    }

    let record = correction_request_record(correction, operation, target_subject, target_predicate);
    Some(json!({
        "candidate_id": format!("{CORRECTION_CANDIDATE_PREFIX}{index}"),
        "correction": record,
        "evidence_events": source_event_ids
            .iter()
            .filter_map(|event_id| events.get(event_id.as_str()).copied())
            .map(extractor_event_json)
            .collect::<Vec<_>>(),
        "slot_candidates": slot_candidates,
    }))
}

fn correction_request_record(
    correction: &Value,
    operation: &str,
    target_subject: &str,
    target_predicate: &str,
) -> Value {
    let mut record = json!({
        "operation": operation,
        "target_subject": target_subject,
        "target_predicate": target_predicate,
    });

    for field in ["target_selector", "new_value", "reason"] {
        if let Some(value) = correction[field]
            .as_str()
            .filter(|value| !value.trim().is_empty())
        {
            record[field] = Value::String(value.to_string());
        }
    }
    record
}

/// The identity, evidence-backed surfaces, and current state a resolver needs for one slot.
fn slot_candidate(slot: &CanonicalSlotBindingContext) -> Value {
    json!({
        "slot_id": &slot.slot_id,
        "subject": &slot.subject,
        "predicate": &slot.predicate,
        "entity_type": &slot.entity_type,
        "canonical_entity_name": &slot.canonical_entity_name,
        "entity_aliases": &slot.entity_aliases,
        "slot_aliases": &slot.slot_aliases,
        "temporal_state": &slot.temporal_state,
    })
}

/// The canonical slot endpoints the claims of this same batch already ground.
///
/// Core resolves a destructive correction against those pending claims on its own, so a correction
/// that names one of their endpoints must not gain a second candidate slot from this phase. Only
/// claims that survive extraction count, because a dropped claim never reaches core.
fn pending_claim_identity(
    case: &BenchCase,
    extractor_response: &Value,
    events: &HashMap<&str, &BenchEvent>,
) -> (HashSet<String>, HashSet<(String, String)>) {
    let claims = extractor_response["claims"]
        .as_array()
        .into_iter()
        .flatten()
        .filter(|claim| claim["activation"].as_str() != Some("conditional"))
        .filter(|claim| claim["derived"].as_bool() != Some(true))
        .filter(|claim| {
            claim["source_rule_ids"]
                .as_array()
                .is_none_or(Vec::is_empty)
        })
        .filter(|claim| {
            let source_event_ids = cited_source_event_ids(claim);
            !source_event_ids.is_empty()
                && source_event_ids
                    .iter()
                    .all(|event_id| events.contains_key(event_id.as_str()))
                && has_state_bearing_source(case, &source_event_ids)
        })
        .collect::<Vec<_>>();
    let claim_ids = claims
        .iter()
        .filter_map(|claim| claim["id"].as_str().map(str::to_string))
        .collect();
    let endpoints = claims
        .into_iter()
        .filter_map(|claim| {
            let subject = canonical_slot_part(claim["subject"].as_str()?);
            let predicate = canonical_slot_part(claim["predicate"].as_str()?);
            (!subject.is_empty() && !predicate.is_empty()).then_some((subject, predicate))
        })
        .collect();
    (claim_ids, endpoints)
}

pub(crate) fn cited_source_event_ids(record: &Value) -> Vec<String> {
    record["source_event_ids"]
        .as_array()
        .into_iter()
        .flatten()
        .filter_map(Value::as_str)
        .map(str::to_string)
        .collect()
}

/// Assigns at most one supplied slot id per candidate to the correction that candidate came from.
///
/// Everything else fails closed: a missing, malformed, unknown, repeated, out-of-catalog, or null
/// decision leaves the correction unbound, and a decision can never reach a slot from another
/// candidate's catalog or change any other field of the record.
pub(crate) fn apply_correction_target_resolution_response(
    extractor_response: &mut Value,
    request: &Value,
    resolution_response: &Value,
) -> usize {
    let candidates = request["candidates"]
        .as_array()
        .into_iter()
        .flatten()
        .filter_map(|candidate| Some((candidate["candidate_id"].as_str()?, candidate)))
        .collect::<HashMap<_, _>>();
    let mut resolved = HashMap::<&str, Option<&str>>::new();
    for resolution in resolution_response["resolutions"]
        .as_array()
        .into_iter()
        .flatten()
    {
        let Some((candidate_id, _)) = resolution["candidate_id"]
            .as_str()
            .and_then(|candidate_id| candidates.get_key_value(candidate_id))
        else {
            continue;
        };

        let slot_id = resolution["slot_id"].as_str();
        resolved
            .entry(candidate_id)
            .and_modify(|existing| *existing = None)
            .or_insert(slot_id);
    }

    let mut applied = 0;
    for (candidate_id, slot_id) in resolved {
        let (Some(slot_id), Some(candidate)) = (slot_id, candidates.get(candidate_id).copied())
        else {
            continue;
        };
        if !candidate_offers_slot(candidate, slot_id) {
            continue;
        }
        let Some(correction) = candidate_id
            .strip_prefix(CORRECTION_CANDIDATE_PREFIX)
            .and_then(|index| index.parse::<usize>().ok())
            .and_then(|index| {
                extractor_response
                    .get_mut("corrections")
                    .and_then(Value::as_array_mut)
                    .and_then(|corrections| corrections.get_mut(index))
            })
        else {
            continue;
        };
        if !correction_still_matches_candidate(correction, candidate) {
            continue;
        }
        correction["target_slot_id"] = Value::String(slot_id.to_string());
        applied += 1;
    }
    applied
}

fn candidate_offers_slot(candidate: &Value, slot_id: &str) -> bool {
    candidate["slot_candidates"]
        .as_array()
        .into_iter()
        .flatten()
        .any(|slot| slot["slot_id"].as_str() == Some(slot_id))
}

/// Whether the record at a candidate's index is still the unbound correction that candidate described.
fn correction_still_matches_candidate(correction: &Value, candidate: &Value) -> bool {
    if correction["target_slot_id"].as_str().is_some() {
        return false;
    }
    ["operation", "target_subject", "target_predicate"]
        .into_iter()
        .all(|field| {
            correction[field].as_str().is_some()
                && correction[field] == candidate["correction"][field]
        })
}

pub(crate) const FORGET_TARGET_RESOLVER_PHASE: &str = "resolve_forget_targets";
const FORGET_CANDIDATE_PREFIX: &str = "forget:";

/// Copies each forget onto every other stored slot whose current state holds the value it erases.
///
/// A user often restates a fact as they ask to forget it, and the extractor names the restated
/// fact differently from the slot that stored it first. One forget binds to one slot, so the first
/// value stayed current. The resolver may only name slots from the supplied catalog; each named
/// slot gets its own forget, and the original correction is left unchanged.
pub(crate) fn expand_forget_targets(
    cache_dir: &Path,
    command: Option<&str>,
    case: &BenchCase,
    known_slots: &[CanonicalSlotBindingContext],
    extractor_response: &mut Value,
) -> ZResult<(bool, u128)> {
    let Some(request) = forget_target_request(case, known_slots, extractor_response) else {
        return Ok((true, 0));
    };
    fs::create_dir_all(cache_dir).map_err(Status::from)?;
    let request_hash = value_hash(&request);
    let cache_key = format!(
        "{}_{}_forget_targets_{:016x}",
        FORGET_TARGET_RESOLVER_PROMPT_VERSION, case.benchmark, request_hash
    );
    let (response, cache_hit, latency_ms) = read_or_run_cached_command(
        cache_dir,
        &cache_key,
        "forget-target-resolver",
        FORGET_TARGET_RESOLVER_PROMPT_VERSION,
        &request,
        command,
        "forget target resolver cache miss; pass --extractor-command to fill cache",
    )?;
    apply_forget_target_response(extractor_response, &request, &response);
    Ok((cache_hit, latency_ms))
}

fn forget_target_request(
    case: &BenchCase,
    known_slots: &[CanonicalSlotBindingContext],
    extractor_response: &Value,
) -> Option<Value> {
    let slot_candidates = known_slots.iter().map(slot_candidate).collect::<Vec<_>>();
    if slot_candidates.is_empty() {
        return None;
    }
    let events = case
        .events
        .iter()
        .map(|event| (event.event_id.as_str(), event))
        .collect::<HashMap<_, _>>();
    let candidates = extractor_response["corrections"]
        .as_array()
        .into_iter()
        .flatten()
        .enumerate()
        .filter(|(_, correction)| correction["operation"].as_str() == Some("forget"))
        .filter(|(_, correction)| correction["target_type"].as_str().unwrap_or("claim") == "claim")
        .filter_map(|(index, correction)| {
            let source_event_ids = cited_source_event_ids(correction);
            let evidence = source_event_ids
                .iter()
                .map(|event_id| events.get(event_id.as_str()).copied())
                .collect::<Option<Vec<_>>>()?;
            if evidence.is_empty() {
                return None;
            }
            let record = correction_request_record(
                correction,
                "forget",
                correction["target_subject"].as_str().unwrap_or_default(),
                correction["target_predicate"].as_str().unwrap_or_default(),
            );
            Some(json!({
                "candidate_id": format!("{FORGET_CANDIDATE_PREFIX}{index}"),
                "correction": record,
                "evidence_events": evidence.into_iter().map(extractor_event_json).collect::<Vec<_>>(),
            }))
        })
        .collect::<Vec<_>>();
    if candidates.is_empty() {
        return None;
    }
    Some(json!({
        "phase": FORGET_TARGET_RESOLVER_PHASE,
        "candidates": candidates,
        "slot_candidates": slot_candidates,
        "response_schema": {
            "resolutions": [{
                "candidate_id": "candidate_id from this request",
                "slot_ids": ["exact slot_id from slot_candidates"]
            }]
        }
    }))
}

/// Appends one forget per valid named slot. Unknown candidates, unknown slots, and the slot the
/// forget already names are skipped.
pub(crate) fn apply_forget_target_response(
    extractor_response: &mut Value,
    request: &Value,
    resolution_response: &Value,
) -> usize {
    let slots = request["slot_candidates"]
        .as_array()
        .into_iter()
        .flatten()
        .filter_map(|slot| Some((slot["slot_id"].as_str()?, slot)))
        .collect::<BTreeMap<_, _>>();
    let mut added = Vec::new();
    for resolution in resolution_response["resolutions"]
        .as_array()
        .into_iter()
        .flatten()
    {
        let Some(index) = resolution["candidate_id"]
            .as_str()
            .and_then(|id| id.strip_prefix(FORGET_CANDIDATE_PREFIX))
            .and_then(|index| index.parse::<usize>().ok())
        else {
            continue;
        };
        let Some(correction) = extractor_response["corrections"].get(index) else {
            continue;
        };
        if correction["operation"].as_str() != Some("forget") {
            continue;
        }
        let own_endpoint = (
            canonical_slot_part(correction["target_subject"].as_str().unwrap_or_default()),
            canonical_slot_part(correction["target_predicate"].as_str().unwrap_or_default()),
        );
        let slot_ids = resolution["slot_ids"]
            .as_array()
            .into_iter()
            .flatten()
            .filter_map(Value::as_str)
            .collect::<BTreeSet<_>>();
        for slot_id in slot_ids {
            let Some(slot) = slots.get(slot_id) else {
                continue;
            };
            let subject = slot["subject"].as_str().unwrap_or_default();
            let predicate = slot["predicate"].as_str().unwrap_or_default();
            if correction["target_slot_id"].as_str() == Some(slot_id)
                || (canonical_slot_part(subject), canonical_slot_part(predicate)) == own_endpoint
            {
                continue;
            }
            let mut copy = correction.clone();
            copy["id"] = json!(format!(
                "{}_forget_{}",
                correction["id"].as_str().unwrap_or("forget"),
                added.len()
            ));
            copy["target_slot_id"] = json!(slot_id);
            copy["target_subject"] = json!(subject);
            copy["target_predicate"] = json!(predicate);
            copy["target_ids"] = json!([]);
            copy["target_selector"] = Value::Null;
            added.push(copy);
        }
    }
    let count = added.len();
    if let Some(corrections) = extractor_response
        .get_mut("corrections")
        .and_then(Value::as_array_mut)
    {
        corrections.extend(added);
    }
    count
}
