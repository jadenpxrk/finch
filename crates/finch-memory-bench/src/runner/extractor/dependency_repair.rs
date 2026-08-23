use super::*;

const DEPENDENCY_RULE_REPAIR_PHASE: &str = "repair_dependency_rules";
const DEPENDENCY_RULE_REPAIR_VERIFIER_PHASE: &str = "verify_dependency_rule_repair";
const DEPENDENCY_RULE_REPAIR_ID_PREFIX: &str = "dependency_repair_";

pub(crate) struct PreparedDependencyRuleRepair {
    pub(crate) request: Value,
    pub(crate) response: Value,
    pub(crate) cache_hit: bool,
    pub(crate) latency_ms: u128,
    pub(crate) request_hash: u64,
}

/// Recovers explicit dependency rules that the joint extractor omitted while preserving its
/// claims, corrections, and existing rules unchanged.
///
/// The phase shares the enablement contract of lifecycle state repair: either the repair flag or a
/// repair command turns it on, so a run configured with a command alone still repairs rules.
pub(crate) fn prepare_dependency_rule_repair(
    store: &MemoryStore,
    case: &BenchCase,
    config: &BenchmarkRunConfig,
    primary_response: &Value,
) -> ZResult<Option<PreparedDependencyRuleRepair>> {
    if !lifecycle_repair_is_configured(config) {
        return Ok(None);
    }
    let cache_dir = config.extractor_cache_dir.as_ref().ok_or_else(|| {
        Status::invalid_argument("dependency rule repair cache directory is not configured")
    })?;
    let Some(request) = dependency_rule_repair_request(store, case, primary_response)? else {
        return Ok(None);
    };

    fs::create_dir_all(cache_dir).map_err(Status::from)?;
    let request_hash = value_hash(&request);
    let cache_key = format!(
        "{}_{}_{:016x}",
        DEPENDENCY_RULE_REPAIR_PROMPT_VERSION, case.benchmark, request_hash
    );
    let (response, mut cache_hit, mut latency_ms) = read_or_run_cached_command(
        cache_dir,
        &cache_key,
        "dependency-rule-repair",
        DEPENDENCY_RULE_REPAIR_PROMPT_VERSION,
        &request,
        config.lifecycle_repair_command.as_deref(),
        "dependency rule repair cache miss; pass --lifecycle-repair-command to fill cache",
    )?;
    let (response, verifier_cache_hit, verifier_latency_ms) =
        verify_dependency_rule_repair_response(cache_dir, config, &request, &response)?;
    cache_hit &= verifier_cache_hit;
    latency_ms += verifier_latency_ms;

    Ok(Some(PreparedDependencyRuleRepair {
        request,
        response,
        cache_hit,
        latency_ms,
        request_hash,
    }))
}

pub(crate) fn dependency_rule_repair_request(
    store: &MemoryStore,
    case: &BenchCase,
    primary_response: &Value,
) -> ZResult<Option<Value>> {
    let existing_rule_events = primary_response["rules"]
        .as_array()
        .into_iter()
        .flatten()
        .flat_map(|rule| rule["source_event_ids"].as_array().into_iter().flatten())
        .filter_map(Value::as_str)
        .collect::<HashSet<_>>();
    let events = case
        .events
        .iter()
        .filter(|event| matches!(actor_kind(&event.actor), ActorKind::User))
        .filter(|event| !existing_rule_events.contains(event.event_id.as_str()))
        .map(|event| {
            json!({
                "event_id": &event.event_id,
                "session_id": &event.session_id,
                "actor": &event.actor,
                "text": &event.text,
                "event_time_ms": event.event_time_ms,
            })
        })
        .collect::<Vec<_>>();
    if events.is_empty() {
        return Ok(None);
    }

    let event_ids = events
        .iter()
        .filter_map(|event| event["event_id"].as_str())
        .collect::<HashSet<_>>();
    let claims = primary_response["claims"]
        .as_array()
        .into_iter()
        .flatten()
        .filter(|claim| {
            claim["source_event_ids"]
                .as_array()
                .into_iter()
                .flatten()
                .filter_map(Value::as_str)
                .any(|event_id| event_ids.contains(event_id))
        })
        .filter_map(|claim| {
            let id = claim["id"].as_str()?;
            let subject = claim["subject"].as_str()?;
            let predicate = claim["predicate"].as_str()?;
            if id.trim().is_empty() || subject.trim().is_empty() || predicate.trim().is_empty() {
                return None;
            }
            Some(json!({
                "claim_id": id,
                "subject": subject,
                "predicate": predicate,
                "object_value": claim["object_value"],
                "activation": claim["activation"],
                "source_event_ids": claim["source_event_ids"],
            }))
        })
        .collect::<Vec<_>>();

    if claims.len() < 2 {
        return Ok(None);
    }

    let known_slots = store
        .scan_slots(&scope_for_case(case), 1_024, extractor_catalog_at_ms(case))?
        .into_iter()
        .map(|slot| {
            json!({
                "slot_id": slot.slot_key,
                "subject": slot.subject.unwrap_or(slot.subject_key),
                "predicate": slot.predicate.unwrap_or(slot.predicate_key),
            })
        })
        .collect::<Vec<_>>();
    let existing_rules = primary_response["rules"]
        .as_array()
        .into_iter()
        .flatten()
        .map(|rule| {
            json!({
                "trigger_subject": rule["trigger_subject"],
                "trigger_predicate": rule["trigger_predicate"],
                "target_subject": rule["target_subject"],
                "target_predicate": rule["target_predicate"],
                "activation": rule["activation"],
                "action": rule["action"],
                "value_template": rule["value_template"],
                "value": rule["value"],
                "source_event_ids": rule["source_event_ids"],
            })
        })
        .collect::<Vec<_>>();

    Ok(Some(json!({
        "phase": DEPENDENCY_RULE_REPAIR_PHASE,
        "events": events,
        "extracted_claims": claims,
        "known_slots": known_slots,
        "existing_rules": existing_rules,
        "response_schema": {
            "rules": [{
                "id": "optional",
                "trigger_claim_id": "claim_id from extracted_claims, or null",
                "trigger_slot_id": "slot_id from known_slots, or null",
                "trigger_subject": "source entity slot subject",
                "trigger_predicate": "source entity slot predicate",
                "target_claim_id": "claim_id from extracted_claims, or null",
                "target_slot_id": "slot_id from known_slots, or null",
                "target_subject": "dependent entity slot subject",
                "target_predicate": "dependent entity slot predicate",
                "target_match": "exact_slot",
                "activation": "continuous_projection|on_change",
                "action": "derive_value|mark_unsupported",
                "value_template": "optional {value} only when explicitly stated",
                "value": "optional fixed value explicitly stated by the event",
                "source_event_ids": ["event id from this request"],
                "valid_from_ms": "optional integer",
                "confidence": "optional number"
            }]
        }
    })))
}

fn verify_dependency_rule_repair_response(
    cache_dir: &Path,
    config: &BenchmarkRunConfig,
    repair_request: &Value,
    repair_response: &Value,
) -> ZResult<(Value, bool, u128)> {
    let verification_request =
        dependency_rule_repair_verification_request(repair_request, repair_response)?;
    let candidates = verification_request["candidates"]
        .as_array()
        .expect("verification request always contains candidates");
    if candidates.is_empty() {
        return Ok((json!({"rules": []}), true, 0));
    }

    let request_hash = value_hash(&verification_request);
    let cache_key = format!(
        "{}_{}_{:016x}",
        DEPENDENCY_RULE_REPAIR_VERIFIER_PROMPT_VERSION, DEPENDENCY_RULE_REPAIR_PHASE, request_hash
    );
    let (verification_response, cache_hit, latency_ms) = read_or_run_cached_command(
        cache_dir,
        &cache_key,
        "dependency-rule-repair-verifier",
        DEPENDENCY_RULE_REPAIR_VERIFIER_PROMPT_VERSION,
        &verification_request,
        config.lifecycle_repair_command.as_deref(),
        "dependency rule repair verifier cache miss; pass --lifecycle-repair-command to fill cache",
    )?;
    let accepted =
        accepted_dependency_rule_candidates(&verification_request, &verification_response)?;
    let rules = repair_response["rules"]
        .as_array()
        .into_iter()
        .flatten()
        .enumerate()
        .filter(|(index, _)| accepted.contains(&format!("rule:{index}")))
        .map(|(_, rule)| rule.clone())
        .collect::<Vec<_>>();
    Ok((json!({"rules": rules}), cache_hit, latency_ms))
}

pub(crate) fn dependency_rule_repair_verification_request(
    repair_request: &Value,
    repair_response: &Value,
) -> ZResult<Value> {
    let response_rules = repair_response["rules"]
        .as_array()
        .ok_or_else(|| Status::invalid_argument("dependency rule repair response has no rules"))?;
    let events = repair_request["events"]
        .as_array()
        .into_iter()
        .flatten()
        .filter_map(|event| event["event_id"].as_str().map(|id| (id, event)))
        .collect::<HashMap<_, _>>();
    let claims = repair_request["extracted_claims"]
        .as_array()
        .into_iter()
        .flatten()
        .filter_map(|claim| claim["claim_id"].as_str().map(|id| (id, claim)))
        .collect::<HashMap<_, _>>();
    let slots = repair_request["known_slots"]
        .as_array()
        .into_iter()
        .flatten()
        .filter_map(|slot| slot["slot_id"].as_str().map(|id| (id, slot)))
        .collect::<HashMap<_, _>>();

    let mut candidates = Vec::new();
    for (index, rule) in response_rules.iter().enumerate() {
        let evidence_events = rule["source_event_ids"]
            .as_array()
            .into_iter()
            .flatten()
            .filter_map(Value::as_str)
            .filter_map(|event_id| events.get(event_id).copied())
            .cloned()
            .collect::<Vec<_>>();
        if evidence_events.is_empty() || rule["target_match"].as_str() != Some("exact_slot") {
            continue;
        }
        let source_event_ids = rule["source_event_ids"]
            .as_array()
            .into_iter()
            .flatten()
            .filter_map(Value::as_str)
            .collect::<HashSet<_>>();
        let trigger = referenced_endpoint(rule, "trigger", &claims, &slots, &source_event_ids);
        let target = referenced_endpoint(rule, "target", &claims, &slots, &source_event_ids);
        let (Some(trigger), Some(target)) = (trigger, target) else {
            continue;
        };
        if same_endpoint(&trigger, &target) {
            continue;
        }
        candidates.push(json!({
            "candidate_id": format!("rule:{index}"),
            "rule": rule,
            "trigger_endpoint": trigger,
            "target_endpoint": target,
            "evidence_events": evidence_events,
        }));
    }
    Ok(json!({
        "phase": DEPENDENCY_RULE_REPAIR_VERIFIER_PHASE,
        "candidates": candidates,
        "response_schema": {
            "decisions": [{
                "candidate_id": "candidate_id from this request",
                "accepted": "boolean"
            }]
        }
    }))
}

fn referenced_endpoint(
    rule: &Value,
    side: &str,
    claims: &HashMap<&str, &Value>,
    slots: &HashMap<&str, &Value>,
    source_event_ids: &HashSet<&str>,
) -> Option<Value> {
    let claim_field = format!("{side}_claim_id");
    let slot_field = format!("{side}_slot_id");
    if let Some(claim) = rule[&claim_field]
        .as_str()
        .and_then(|id| claims.get(id).copied())
        .filter(|claim| {
            claim["source_event_ids"]
                .as_array()
                .into_iter()
                .flatten()
                .filter_map(Value::as_str)
                .any(|event_id| source_event_ids.contains(event_id))
        })
    {
        return Some(json!({
            "reference_kind": "claim",
            "reference_id": claim["claim_id"],
            "subject": claim["subject"],
            "predicate": claim["predicate"],
            "object_value": claim["object_value"],
        }));
    }
    rule[&slot_field]
        .as_str()
        .and_then(|id| slots.get(id).copied())
        .map(|slot| {
            json!({
                "reference_kind": "slot",
                "reference_id": slot["slot_id"],
                "subject": slot["subject"],
                "predicate": slot["predicate"],
                "object_value": null,
            })
        })
}

fn same_endpoint(left: &Value, right: &Value) -> bool {
    (left["reference_kind"] == right["reference_kind"]
        && left["reference_id"] == right["reference_id"])
        || (left["subject"]
            .as_str()
            .zip(right["subject"].as_str())
            .is_some_and(|(left, right)| canonical_slot_part(left) == canonical_slot_part(right))
            && left["predicate"]
                .as_str()
                .zip(right["predicate"].as_str())
                .is_some_and(|(left, right)| {
                    canonical_slot_part(left) == canonical_slot_part(right)
                }))
}

fn accepted_dependency_rule_candidates(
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
            Status::invalid_argument("dependency rule repair verifier response has no decisions")
        })?;
    let mut seen = HashSet::new();
    let mut accepted = HashSet::new();
    for decision in decisions {
        let candidate_id = decision["candidate_id"].as_str().ok_or_else(|| {
            Status::invalid_argument("dependency rule repair verifier decision has no candidate_id")
        })?;
        if !known.contains(candidate_id) {
            return Err(Status::invalid_argument(format!(
                "dependency rule repair verifier returned unknown candidate {candidate_id}"
            )));
        }
        if !seen.insert(candidate_id) {
            return Err(Status::invalid_argument(format!(
                "dependency rule repair verifier returned duplicate candidate {candidate_id}"
            )));
        }
        if decision["accepted"].as_bool().ok_or_else(|| {
            Status::invalid_argument(
                "dependency rule repair verifier decision has no boolean accepted",
            )
        })? {
            accepted.insert(candidate_id.to_string());
        }
    }
    Ok(accepted)
}

pub(crate) fn merge_dependency_rule_repair_response(
    primary_response: &mut Value,
    repair: &PreparedDependencyRuleRepair,
) -> ZResult<usize> {
    let parsed = serde_json::from_value::<ExtractorResponse>(json!({
        "rules": repair.response["rules"],
    }))
    .map_err(|err| {
        Status::invalid_argument(format!("invalid dependency rule repair response: {err}"))
    })?;
    if !parsed.claims.is_empty()
        || !parsed.corrections.is_empty()
        || !parsed.entities.is_empty()
        || !parsed.slot_aliases.is_empty()
    {
        return Err(Status::invalid_argument(
            "dependency rule repair response may only emit rules",
        ));
    }

    let event_ids = repair.request["events"]
        .as_array()
        .into_iter()
        .flatten()
        .filter_map(|event| event["event_id"].as_str())
        .collect::<HashSet<_>>();
    let claim_ids = repair.request["extracted_claims"]
        .as_array()
        .into_iter()
        .flatten()
        .filter_map(|claim| claim["claim_id"].as_str())
        .collect::<HashSet<_>>();
    let slot_ids = repair.request["known_slots"]
        .as_array()
        .into_iter()
        .flatten()
        .filter_map(|slot| slot["slot_id"].as_str())
        .collect::<HashSet<_>>();
    let mut identities = primary_rule_identities(primary_response);
    let namespace = format!("dependency_repair_{:016x}_", repair.request_hash);
    let mut merged = Vec::new();
    for (index, rule) in repair.response["rules"]
        .as_array()
        .into_iter()
        .flatten()
        .enumerate()
    {
        let mut rule = rule.clone();
        retain_repair_source_event_ids(&mut rule, &event_ids);
        retain_known_reference(&mut rule, "trigger_claim_id", &claim_ids);
        retain_known_reference(&mut rule, "target_claim_id", &claim_ids);
        retain_known_reference(&mut rule, "trigger_slot_id", &slot_ids);
        retain_known_reference(&mut rule, "target_slot_id", &slot_ids);
        prefer_claim_reference(&mut rule, "trigger");
        prefer_claim_reference(&mut rule, "target");
        rule["target_match"] = Value::String("exact_slot".to_string());
        if rule["action"].as_str() == Some("mark_unsupported") {
            rule["activation"] = Value::String("on_change".to_string());
            rule["value_template"] = Value::Null;
            rule["value"] = Value::Null;
        }
        if rule["action"].as_str() == Some("derive_value")
            && rule["value_template"].is_null()
            && rule["value"].is_null()
        {
            continue;
        }
        if rule["source_event_ids"]
            .as_array()
            .is_none_or(Vec::is_empty)
            || !rule_side_has_reference(&rule, "trigger")
            || !rule_side_has_reference(&rule, "target")
        {
            continue;
        }
        let identity = rule_identity(&rule);
        if !identities.insert(identity) {
            continue;
        }
        rule["id"] = Value::String(namespaced_repair_id(
            &namespace,
            index,
            rule["id"].as_str(),
            &mut HashSet::new(),
        ));
        merged.push(rule);
    }
    let count = merged.len();
    extend_response_records(primary_response, "rules", merged);
    Ok(count)
}

pub(crate) fn drop_dependency_rule_repair_self_loops(response: &mut Value) -> usize {
    drop_self_loop_rules(response, true)
}

/// A rule whose trigger and target are the same slot cannot express a dependency: it is an
/// extraction error, not a record. Dropping it before the repair pass lets that pass recover the
/// dependency against the real endpoints. `repair_only` restricts the drop to repair-emitted rules.
pub(crate) fn drop_self_loop_rules(response: &mut Value, repair_only: bool) -> usize {
    let Some(rules) = response["rules"].as_array_mut() else {
        return 0;
    };
    let before = rules.len();
    rules.retain(|rule| {
        if repair_only
            && !rule["id"]
                .as_str()
                .is_some_and(|id| id.starts_with(DEPENDENCY_RULE_REPAIR_ID_PREFIX))
        {
            return true;
        }
        let same_claim = rule["trigger_claim_id"]
            .as_str()
            .is_some_and(|trigger| rule["target_claim_id"].as_str() == Some(trigger));
        let same_slot = rule["trigger_slot_id"]
            .as_str()
            .is_some_and(|trigger| rule["target_slot_id"].as_str() == Some(trigger));
        let same_surface = rule["trigger_subject"]
            .as_str()
            .zip(rule["target_subject"].as_str())
            .is_some_and(|(trigger, target)| {
                canonical_slot_part(trigger) == canonical_slot_part(target)
            })
            && rule["trigger_predicate"]
                .as_str()
                .zip(rule["target_predicate"].as_str())
                .is_some_and(|(trigger, target)| {
                    canonical_slot_part(trigger) == canonical_slot_part(target)
                });
        !(same_claim || same_slot || same_surface)
    });
    before - rules.len()
}

pub(crate) fn drop_dependency_rule_repair_unproven_bindings(
    response: &mut Value,
    binding_request: &Value,
) -> usize {
    let candidates = binding_request["candidates"]
        .as_array()
        .into_iter()
        .flatten()
        .filter_map(|candidate| candidate["candidate_id"].as_str().map(|id| (id, candidate)))
        .collect::<HashMap<_, _>>();
    let slots = binding_request["known_slots"]
        .as_array()
        .into_iter()
        .flatten()
        .filter_map(|slot| slot["slot_id"].as_str().map(|id| (id, slot)))
        .collect::<HashMap<_, _>>();
    let Some(rules) = response["rules"].as_array_mut() else {
        return 0;
    };
    let before = rules.len();
    *rules = std::mem::take(rules)
        .into_iter()
        .enumerate()
        .filter_map(|(index, rule)| {
            if !rule["id"]
                .as_str()
                .is_some_and(|id| id.starts_with(DEPENDENCY_RULE_REPAIR_ID_PREFIX))
            {
                return Some(rule);
            }
            ["trigger", "target"]
                .into_iter()
                .all(|side| {
                    let Some(slot_id) = rule[format!("{side}_slot_id")].as_str() else {
                        return true;
                    };
                    candidates
                        .get(format!("rule:{index}:{side}").as_str())
                        .zip(slots.get(slot_id))
                        .is_some_and(|(candidate, slot)| {
                            slot_catalog_supports_candidate(slot, candidate)
                        })
                })
                .then_some(rule)
        })
        .collect();
    before - rules.len()
}

fn retain_known_reference(record: &mut Value, field: &str, known: &HashSet<&str>) {
    if !record[field]
        .as_str()
        .is_some_and(|value| known.contains(value))
    {
        record[field] = Value::Null;
    }
}

fn prefer_claim_reference(record: &mut Value, side: &str) {
    if record[format!("{side}_claim_id")].is_string() {
        record[format!("{side}_slot_id")] = Value::Null;
    }
}

fn rule_side_has_reference(rule: &Value, side: &str) -> bool {
    rule[format!("{side}_claim_id")].is_string() || rule[format!("{side}_slot_id")].is_string()
}

fn primary_rule_identities(response: &Value) -> HashSet<String> {
    response["rules"]
        .as_array()
        .into_iter()
        .flatten()
        .map(rule_identity)
        .collect()
}

fn rule_identity(rule: &Value) -> String {
    [
        rule["trigger_claim_id"].as_str().unwrap_or_default(),
        rule["trigger_slot_id"].as_str().unwrap_or_default(),
        rule["trigger_subject"].as_str().unwrap_or_default(),
        rule["trigger_predicate"].as_str().unwrap_or_default(),
        rule["target_claim_id"].as_str().unwrap_or_default(),
        rule["target_slot_id"].as_str().unwrap_or_default(),
        rule["target_subject"].as_str().unwrap_or_default(),
        rule["target_predicate"].as_str().unwrap_or_default(),
        rule["activation"].as_str().unwrap_or_default(),
        rule["action"].as_str().unwrap_or_default(),
        rule["value_template"].as_str().unwrap_or_default(),
        rule["value"].as_str().unwrap_or_default(),
    ]
    .into_iter()
    .map(canonical_slot_part)
    .collect::<Vec<_>>()
    .join("\u{1f}")
}
