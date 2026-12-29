use super::*;

#[cfg_attr(not(test), allow(dead_code))]
pub(crate) fn extractor_request(case: &BenchCase) -> Value {
    extractor_request_with_catalog(case, &[])
}

/// Extraction request carrying the memory's existing slot surfaces so the extractor reuses a
/// known `subject / predicate` for an attribute that already has a slot instead of inventing a
/// new surface. Only surfaces are sent: no values, no ids, no benchmark fields.
pub(crate) fn extractor_request_with_catalog(
    case: &BenchCase,
    known_slots: &[CanonicalSlotBindingContext],
) -> Value {
    let mut surfaces = known_slots
        .iter()
        .map(|slot| (slot.subject.clone(), slot.predicate.clone()))
        .collect::<Vec<_>>();
    surfaces.sort();
    surfaces.dedup();
    let mut request = json!({
        "phase": "extract_records",
        "events": extractor_request_events(case),
        "response_schema": extractor_response_schema(),
    });
    if !surfaces.is_empty() {
        request["known_slots"] = Value::Array(
            surfaces
                .into_iter()
                .map(|(subject, predicate)| json!({"subject": subject, "predicate": predicate}))
                .collect(),
        );
    }
    request
}

fn extractor_request_events(case: &BenchCase) -> Vec<Value> {
    case.events.iter().map(extractor_event_json).collect()
}

pub(crate) fn extractor_event_json(event: &BenchEvent) -> Value {
    json!({
        "event_id": &event.event_id,
        "session_id": &event.session_id,
        "actor": &event.actor,
        "text": &event.text,
        "event_time_ms": event.event_time_ms,
    })
}

fn extractor_response_schema() -> Value {
    json!({
        "supports_slot_binding": true,
        "supports_identity_extraction": true,
        "claims": [{
            "id": "optional",
            "text": "claim text",
            "subject": "optional stable entity or object",
            "predicate": "optional stable relation or attribute",
            "object_value": "optional current value",
            "claim_kind": "optional preference|fact|event|relationship|constraint|task_state|other",
            "polarity": "optional affirmative|negative|uncertain",
            "derived": "optional boolean, true only when materialized from explicit dependency evidence",
            "activation": "active|conditional",
            "source_event_ids": ["event id"],
            "valid_from_ms": "optional integer",
            "valid_to_ms": "optional integer",
            "confidence": "optional number"
        }],
        "rules": [{
            "id": "optional",
            "trigger_claim_id": "optional claim id from this response",
            "trigger_subject": "source entity slot subject",
            "trigger_predicate": "source entity slot predicate",
            "target_claim_id": "optional claim id from this response",
            "target_subject": "dependent entity slot subject",
            "target_predicate": "dependent entity slot predicate",
            "target_match": "optional exact_slot|any_active_slot_for_subject; default exact_slot",
            "activation": "continuous_projection|on_change",
            "action": "derive_value|mark_unsupported",
            "value_template": "optional template using {value}",
            "value": "optional literal value",
            "source_event_ids": ["event id"],
            "valid_from_ms": "optional integer",
            "confidence": "optional number"
        }],
        "corrections": [{
            "id": "optional",
            "operation": "retract|replace|tombstone|restore|forget|mark_stale",
            "target_type": "claim|span",
            "target_ids": ["optional ids"],
            "target_selector": "optional selector",
            "target_subject": "optional structured target subject",
            "target_predicate": "optional structured target predicate",
            "new_value": "replacement value for replace, otherwise null",
            "source_event_ids": ["event id"],
            "effective_at_ms": "optional integer",
            "reason": "optional string"
        }]
    })
}

pub(crate) fn extractor_catalog_at_ms(case: &BenchCase) -> Option<i64> {
    case.events
        .iter()
        .filter_map(|event| event.event_time_ms)
        .max()
        .or(case.question_time_ms)
}

pub(crate) fn identity_extractor_request(case: &BenchCase, state_response: &Value) -> Value {
    let claim_endpoints = state_response["claims"]
        .as_array()
        .into_iter()
        .flatten()
        .map(|claim| {
            json!({
                "claim_id": claim["id"],
                "subject": claim["subject"],
                "predicate": claim["predicate"],
                "source_event_ids": claim["source_event_ids"],
            })
        })
        .collect::<Vec<_>>();
    json!({
        "phase": "extract_identity_records",
        "events": extractor_request_events(case),
        "claim_endpoints": claim_endpoints,
        "response_schema": {
            "entities": [{
                "id": "optional",
                "entity_type": "entity type",
                "canonical_name": "canonical visible name",
                "aliases": ["explicit visible alias"],
                "source_event_ids": ["event id"],
                "confidence": "optional number"
            }],
            "slot_aliases": [{
                "id": "optional",
                "alias_subject": "source claim subject surface",
                "alias_predicate": "source claim predicate surface",
                "source_claim_id": "claim id proving the alias surface",
                "target_claim_id": "claim id for the same canonical slot",
                "target_slot_id": null,
                "source_event_ids": ["event id"],
                "valid_from_ms": "optional integer",
                "valid_to_ms": "optional integer"
            }]
        }
    })
}

pub(crate) fn slot_binding_request(
    extractor_response: &Value,
    known_slots: &[CanonicalSlotBindingContext],
) -> Option<Value> {
    if known_slots.is_empty() {
        return None;
    }
    let candidates = slot_binding_candidates(extractor_response);
    if candidates.is_empty() {
        return None;
    }
    Some(json!({
        "phase": "bind_slots",
        "candidates": candidates,
        "known_slots": known_slots,
        "response_schema": {
            "bindings": [{
                "candidate_id": "exact candidate_id from this request",
                "slot_id": "exact equivalent slot_id from known_slots, or null",
            }]
        }
    }))
}

fn slot_binding_candidates(extractor_response: &Value) -> Vec<Value> {
    let mut candidates = Vec::new();
    for (index, claim) in extractor_response["claims"]
        .as_array()
        .into_iter()
        .flatten()
        .enumerate()
    {
        push_slot_binding_candidate(
            &mut candidates,
            format!("claim:{index}"),
            "claim",
            claim["subject"].as_str(),
            claim["predicate"].as_str(),
        );
    }
    for (index, rule) in extractor_response["rules"]
        .as_array()
        .into_iter()
        .flatten()
        .enumerate()
    {
        push_slot_binding_candidate(
            &mut candidates,
            format!("rule:{index}:trigger"),
            "rule_trigger",
            rule["trigger_subject"].as_str(),
            rule["trigger_predicate"].as_str(),
        );
        push_slot_binding_candidate(
            &mut candidates,
            format!("rule:{index}:target"),
            "rule_target",
            rule["target_subject"].as_str(),
            rule["target_predicate"].as_str(),
        );
    }
    for (index, correction) in extractor_response["corrections"]
        .as_array()
        .into_iter()
        .flatten()
        .enumerate()
    {
        push_slot_binding_candidate(
            &mut candidates,
            format!("correction:{index}:target"),
            "correction_target",
            correction["target_subject"].as_str(),
            correction["target_predicate"].as_str(),
        );
    }
    candidates
}

fn push_slot_binding_candidate(
    candidates: &mut Vec<Value>,
    candidate_id: String,
    endpoint_kind: &str,
    subject: Option<&str>,
    predicate: Option<&str>,
) {
    let (Some(subject), Some(predicate)) = (subject, predicate) else {
        return;
    };
    if subject.trim().is_empty() || predicate.trim().is_empty() {
        return;
    }
    candidates.push(json!({
        "candidate_id": candidate_id,
        "endpoint_kind": endpoint_kind,
        "subject": subject,
        "predicate": predicate,
    }));
}

pub(crate) fn apply_slot_binding_response(
    extractor_response: &mut Value,
    binding_request: &Value,
    binding_response: &Value,
) -> ZResult<usize> {
    let mut resolved = resolve_slot_bindings(binding_request, binding_response)?;

    reject_unproven_unanchored_rule_bindings(extractor_response, binding_request, &mut resolved);
    reject_unproven_same_slot_rule_bindings(extractor_response, binding_request, &mut resolved);

    let applied = write_resolved_slot_bindings(extractor_response, &resolved);
    inherit_rule_slots_from_claims(extractor_response, &resolved);
    Ok(applied)
}

fn resolve_slot_bindings(
    binding_request: &Value,
    binding_response: &Value,
) -> ZResult<HashMap<String, Option<String>>> {
    let candidates = binding_request["candidates"]
        .as_array()
        .ok_or_else(|| Status::invalid_argument("slot binding request has no candidates"))?;
    let candidate_ids = candidates
        .iter()
        .filter_map(|candidate| candidate["candidate_id"].as_str())
        .collect::<HashSet<_>>();
    let known_slot_ids = binding_request["known_slots"]
        .as_array()
        .into_iter()
        .flatten()
        .filter_map(|slot| slot["slot_id"].as_str())
        .collect::<HashSet<_>>();
    let bindings = binding_response["bindings"]
        .as_array()
        .ok_or_else(|| Status::invalid_argument("slot binder response has no bindings"))?;
    let mut resolved = HashMap::<String, Option<String>>::new();
    for binding in bindings {
        let candidate_id = binding["candidate_id"]
            .as_str()
            .ok_or_else(|| Status::invalid_argument("slot binding has no candidate_id"))?;
        if !candidate_ids.contains(candidate_id) {
            return Err(Status::invalid_argument(format!(
                "slot binding references unknown candidate {candidate_id}"
            )));
        }
        if resolved.contains_key(candidate_id) {
            return Err(Status::invalid_argument(format!(
                "slot binding repeats candidate {candidate_id}"
            )));
        }
        let slot_id = binding["slot_id"]
            .as_str()
            .filter(|slot_id| known_slot_ids.contains(*slot_id));
        resolved.insert(candidate_id.to_string(), slot_id.map(str::to_string));
    }
    Ok(resolved)
}

fn write_resolved_slot_bindings(
    extractor_response: &mut Value,
    resolved: &HashMap<String, Option<String>>,
) -> usize {
    let mut applied = 0;
    for (index, claim) in extractor_response
        .get_mut("claims")
        .and_then(Value::as_array_mut)
        .into_iter()
        .flatten()
        .enumerate()
    {
        if let Some(Some(slot_id)) = resolved.get(&format!("claim:{index}")) {
            claim["slot_id"] = Value::String(slot_id.clone());
            applied += 1;
        }
    }
    for (index, rule) in extractor_response
        .get_mut("rules")
        .and_then(Value::as_array_mut)
        .into_iter()
        .flatten()
        .enumerate()
    {
        if let Some(Some(slot_id)) = resolved.get(&format!("rule:{index}:trigger")) {
            rule["trigger_slot_id"] = Value::String(slot_id.clone());
            applied += 1;
        }
        if let Some(Some(slot_id)) = resolved.get(&format!("rule:{index}:target")) {
            rule["target_slot_id"] = Value::String(slot_id.clone());
            applied += 1;
        }
    }
    for (index, correction) in extractor_response
        .get_mut("corrections")
        .and_then(Value::as_array_mut)
        .into_iter()
        .flatten()
        .enumerate()
    {
        if let Some(Some(slot_id)) = resolved.get(&format!("correction:{index}:target")) {
            correction["target_slot_id"] = Value::String(slot_id.clone());
            applied += 1;
        }
    }
    applied
}

fn unambiguous_claim_slots(extractor_response: &Value) -> HashMap<String, String> {
    let mut claim_slots = HashMap::<String, String>::new();
    let mut ambiguous_claim_ids = HashSet::new();
    for claim in extractor_response["claims"]
        .as_array()
        .into_iter()
        .flatten()
    {
        let (Some(claim_id), Some(slot_id)) = (claim["id"].as_str(), claim["slot_id"].as_str())
        else {
            continue;
        };
        if ambiguous_claim_ids.contains(claim_id) {
            continue;
        }
        if claim_slots
            .insert(claim_id.to_string(), slot_id.to_string())
            .is_some()
        {
            claim_slots.remove(claim_id);
            ambiguous_claim_ids.insert(claim_id.to_string());
        }
    }
    claim_slots
}

fn inherit_rule_slots_from_claims(
    extractor_response: &mut Value,
    resolved: &HashMap<String, Option<String>>,
) {
    let claim_slots = unambiguous_claim_slots(extractor_response);
    for (index, rule) in extractor_response
        .get_mut("rules")
        .and_then(Value::as_array_mut)
        .into_iter()
        .flatten()
        .enumerate()
    {
        for side in ["trigger", "target"] {
            let bound_directly = resolved
                .get(&format!("rule:{index}:{side}"))
                .is_some_and(Option::is_some);
            if bound_directly {
                continue;
            }
            if let Some(slot_id) = rule[format!("{side}_claim_id")]
                .as_str()
                .and_then(|claim_id| claim_slots.get(claim_id))
            {
                rule[format!("{side}_slot_id")] = Value::String(slot_id.clone());
            }
        }
    }
}

pub(crate) struct SlotBindingCatalog<'a> {
    candidates: HashMap<&'a str, &'a Value>,
    slots: HashMap<&'a str, &'a Value>,
}

impl SlotBindingCatalog<'_> {
    pub(crate) fn supports(&self, candidate_id: &str, slot_id: &str) -> bool {
        self.candidates
            .get(candidate_id)
            .zip(self.slots.get(slot_id))
            .is_some_and(|(candidate, slot)| slot_catalog_supports_candidate(slot, candidate))
    }
}

pub(crate) fn slot_binding_catalog(binding_request: &Value) -> SlotBindingCatalog<'_> {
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
    SlotBindingCatalog { candidates, slots }
}

fn reject_unproven_unanchored_rule_bindings(
    extractor_response: &Value,
    binding_request: &Value,
    resolved: &mut HashMap<String, Option<String>>,
) {
    let catalog = slot_binding_catalog(binding_request);

    for (index, rule) in extractor_response["rules"]
        .as_array()
        .into_iter()
        .flatten()
        .enumerate()
    {
        for (side, claim_id_field) in [
            ("trigger", "trigger_claim_id"),
            ("target", "target_claim_id"),
        ] {
            if rule[claim_id_field]
                .as_str()
                .is_some_and(|claim_id| !claim_id.trim().is_empty())
            {
                continue;
            }
            let candidate_id = format!("rule:{index}:{side}");
            let Some(slot_id) = resolved.get(&candidate_id).and_then(Option::as_deref) else {
                continue;
            };
            if !catalog.supports(&candidate_id, slot_id) {
                resolved.insert(candidate_id, None);
            }
        }
    }
}

fn reject_unproven_same_slot_rule_bindings(
    extractor_response: &Value,
    binding_request: &Value,
    resolved: &mut HashMap<String, Option<String>>,
) {
    let catalog = slot_binding_catalog(binding_request);

    for (index, rule) in extractor_response["rules"]
        .as_array()
        .into_iter()
        .flatten()
        .enumerate()
    {
        if rule["target_match"].as_str() == Some("any_active_slot_for_subject") {
            continue;
        }
        let trigger_id = format!("rule:{index}:trigger");
        let target_id = format!("rule:{index}:target");
        let Some(slot_id) = resolved_rule_side_slot(
            extractor_response,
            resolved,
            &trigger_id,
            rule["trigger_claim_id"].as_str(),
        ) else {
            continue;
        };
        if resolved_rule_side_slot(
            extractor_response,
            resolved,
            &target_id,
            rule["target_claim_id"].as_str(),
        )
        .as_deref()
            != Some(slot_id.as_str())
        {
            continue;
        }
        let (Some(trigger), Some(target), Some(slot)) = (
            catalog.candidates.get(trigger_id.as_str()),
            catalog.candidates.get(target_id.as_str()),
            catalog.slots.get(slot_id.as_str()),
        ) else {
            continue;
        };
        if candidate_slot_parts(trigger) == candidate_slot_parts(target) {
            continue;
        }

        let trigger_supported = slot_catalog_supports_candidate(slot, trigger);
        let target_supported = slot_catalog_supports_candidate(slot, target);
        if !trigger_supported {
            clear_rule_side_and_claim_binding(
                extractor_response,
                resolved,
                &trigger_id,
                rule["trigger_claim_id"].as_str(),
                &slot_id,
            );
        }
        if !target_supported {
            clear_rule_side_and_claim_binding(
                extractor_response,
                resolved,
                &target_id,
                rule["target_claim_id"].as_str(),
                &slot_id,
            );
        }
    }
}

fn resolved_rule_side_slot(
    extractor_response: &Value,
    resolved: &HashMap<String, Option<String>>,
    rule_candidate_id: &str,
    claim_id: Option<&str>,
) -> Option<String> {
    if let Some(slot_id) = resolved.get(rule_candidate_id).and_then(Option::as_deref) {
        return Some(slot_id.to_string());
    }
    let claim_id = claim_id?;
    let slot_ids = extractor_response["claims"]
        .as_array()
        .into_iter()
        .flatten()
        .enumerate()
        .filter(|(_, claim)| claim["id"].as_str() == Some(claim_id))
        .filter_map(|(index, _)| {
            resolved
                .get(&format!("claim:{index}"))
                .and_then(Option::as_deref)
                .map(str::to_string)
        })
        .collect::<HashSet<_>>();
    if slot_ids.len() != 1 {
        return None;
    }
    slot_ids.into_iter().next()
}

fn candidate_slot_parts(candidate: &Value) -> Option<(String, String)> {
    let subject = canonical_slot_part(candidate["subject"].as_str()?);
    let predicate = canonical_slot_part(candidate["predicate"].as_str()?);
    (!subject.is_empty() && !predicate.is_empty()).then_some((subject, predicate))
}

fn compact_slot_part(value: &str) -> String {
    canonical_slot_part(value)
        .chars()
        .filter(|ch| !ch.is_whitespace())
        .collect()
}

pub(crate) fn slot_catalog_supports_candidate(slot: &Value, candidate: &Value) -> bool {
    let Some((subject, predicate)) = candidate_slot_parts(candidate) else {
        return false;
    };
    let canonical_predicate = canonical_slot_part(
        slot["predicate"]
            .as_str()
            .or_else(|| slot["predicate_key"].as_str())
            .unwrap_or_default(),
    );
    let canonical_subjects = slot["subject"]
        .as_str()
        .into_iter()
        .chain(slot["subject_key"].as_str())
        .chain(slot["canonical_entity_name"].as_str())
        .chain(
            slot["entity_aliases"]
                .as_array()
                .into_iter()
                .flatten()
                .filter_map(Value::as_str),
        )
        .map(canonical_slot_part)
        .collect::<HashSet<_>>();
    let predicate_matches = predicate == canonical_predicate
        || compact_slot_part(&predicate) == compact_slot_part(&canonical_predicate);
    if predicate_matches && canonical_subjects.contains(&subject) {
        return true;
    }
    slot["slot_aliases"]
        .as_array()
        .into_iter()
        .flatten()
        .any(|alias| {
            candidate_slot_parts(alias)
                .is_some_and(|parts| parts == (subject.clone(), predicate.clone()))
        })
}

fn clear_rule_side_and_claim_binding(
    extractor_response: &Value,
    resolved: &mut HashMap<String, Option<String>>,
    rule_candidate_id: &str,
    claim_id: Option<&str>,
    slot_id: &str,
) {
    resolved.insert(rule_candidate_id.to_string(), None);
    let Some(claim_id) = claim_id else {
        return;
    };
    for (index, claim) in extractor_response["claims"]
        .as_array()
        .into_iter()
        .flatten()
        .enumerate()
    {
        if claim["id"].as_str() != Some(claim_id) {
            continue;
        }
        let candidate_id = format!("claim:{index}");
        if resolved.get(&candidate_id).and_then(Option::as_deref) == Some(slot_id) {
            resolved.insert(candidate_id, None);
        }
    }
}

pub(crate) fn parse_rule_action(value: &str) -> ZResult<RuleAction> {
    match value {
        "derive_value" => Ok(RuleAction::DeriveValue),
        "mark_unsupported" => Ok(RuleAction::MarkUnsupported),
        other => Err(Status::invalid_argument(format!(
            "unknown rule action `{other}`"
        ))),
    }
}

pub(crate) fn source_span_ids_for_events(
    ingest: &IngestCaseOutput,
    event_ids: &[String],
) -> ZResult<Vec<String>> {
    let mut ids = Vec::new();
    for event_id in event_ids {
        let span_ids = ingest.span_ids_by_event_id.get(event_id).ok_or_else(|| {
            Status::invalid_argument(format!(
                "extractor response references unknown event_id {event_id}"
            ))
        })?;
        ids.extend(span_ids.iter().cloned());
    }
    ids.sort();
    ids.dedup();
    Ok(ids)
}

pub(crate) fn first_unknown_event_id<'a>(
    ingest: &IngestCaseOutput,
    event_ids: &'a [String],
) -> Option<&'a str> {
    event_ids
        .iter()
        .find(|event_id| !ingest.span_ids_by_event_id.contains_key(*event_id))
        .map(String::as_str)
}

pub(crate) fn parse_correction_operation(value: &str) -> ZResult<CorrectionOperation> {
    match value {
        "assert" => Ok(CorrectionOperation::Assert),
        "retract" => Ok(CorrectionOperation::Retract),
        "replace" => Ok(CorrectionOperation::Replace),
        "tombstone" => Ok(CorrectionOperation::Tombstone),
        "restore" => Ok(CorrectionOperation::Restore),
        "forget" => Ok(CorrectionOperation::Forget),
        "merge" => Ok(CorrectionOperation::Merge),
        "split" => Ok(CorrectionOperation::Split),
        "mark_stale" => Ok(CorrectionOperation::MarkStale),
        other => Err(Status::invalid_argument(format!(
            "unknown extractor correction operation: {other}"
        ))),
    }
}

pub(crate) fn parse_rule_target_match(
    value: Option<&str>,
) -> ZResult<finch_memory::RuleTargetMatch> {
    match value.unwrap_or("exact_slot") {
        "exact_slot" | "" => Ok(finch_memory::RuleTargetMatch::ExactSlot),
        "any_active_slot_for_subject" => Ok(finch_memory::RuleTargetMatch::AnyActiveSlotForSubject),
        other => Err(Status::invalid_argument(format!(
            "unknown extractor rule target_match: {other}"
        ))),
    }
}

pub(crate) fn parse_rule_activation(
    value: Option<&str>,
    action: RuleAction,
) -> ZResult<finch_memory::RuleActivation> {
    if matches!(action, RuleAction::MarkUnsupported) {
        return match value {
            None | Some("continuous_projection") | Some("on_change") | Some("") => {
                Ok(finch_memory::RuleActivation::OnChange)
            }
            Some(other) => Err(Status::invalid_argument(format!(
                "unknown extractor rule activation: {other}"
            ))),
        };
    }
    match value {
        None => Ok(finch_memory::RuleActivation::ContinuousProjection),
        Some("continuous_projection") => Ok(finch_memory::RuleActivation::ContinuousProjection),
        Some("on_change") | Some("") => Ok(finch_memory::RuleActivation::OnChange),
        Some(other) => Err(Status::invalid_argument(format!(
            "unknown extractor rule activation: {other}"
        ))),
    }
}

pub(crate) fn parse_claim_kind(value: Option<&str>) -> ZResult<ClaimKind> {
    match value.unwrap_or("other") {
        "preference" => Ok(ClaimKind::Preference),
        "fact" => Ok(ClaimKind::Fact),
        "event" => Ok(ClaimKind::Event),
        "relationship" => Ok(ClaimKind::Relationship),
        "constraint" => Ok(ClaimKind::Constraint),
        "task_state" => Ok(ClaimKind::TaskState),
        "other" | "" => Ok(ClaimKind::Other),
        other => Err(Status::invalid_argument(format!(
            "unknown extractor claim kind: {other}"
        ))),
    }
}

pub(crate) fn parse_slot_cardinality(
    value: Option<&str>,
) -> ZResult<Option<finch_memory::SlotCardinality>> {
    match value.map(str::trim) {
        None | Some("") => Ok(None),
        Some("single") => Ok(Some(finch_memory::SlotCardinality::Single)),
        Some("multi") => Ok(Some(finch_memory::SlotCardinality::Multi)),
        Some(other) => Err(Status::invalid_argument(format!(
            "unknown extractor slot cardinality: {other}"
        ))),
    }
}

pub(crate) fn parse_claim_polarity(value: Option<&str>) -> ZResult<ClaimPolarity> {
    match value.unwrap_or("affirmative") {
        "affirmative" | "" => Ok(ClaimPolarity::Affirmative),
        "negative" => Ok(ClaimPolarity::Negative),
        "uncertain" => Ok(ClaimPolarity::Uncertain),
        other => Err(Status::invalid_argument(format!(
            "unknown extractor claim polarity: {other}"
        ))),
    }
}
