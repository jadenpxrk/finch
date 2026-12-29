use super::*;

pub(crate) fn normalize_extractor_entity_references(
    parsed: &mut ExtractorResponse,
    ingest: &IngestCaseOutput,
) {
    let mut canonical_names = HashMap::<String, String>::new();
    let mut ambiguous_ids = HashSet::new();
    for entity in &parsed.entities {
        let Some(id) = entity.id.as_ref().filter(|id| !id.trim().is_empty()) else {
            continue;
        };
        if entity.canonical_name.trim().is_empty()
            || entity.source_event_ids.is_empty()
            || first_unknown_event_id(ingest, &entity.source_event_ids).is_some()
            || ambiguous_ids.contains(id)
        {
            continue;
        }
        match canonical_names.get(id) {
            Some(existing) if existing != &entity.canonical_name => {
                canonical_names.remove(id);
                ambiguous_ids.insert(id.clone());
            }
            Some(_) => {}
            None => {
                canonical_names.insert(id.clone(), entity.canonical_name.clone());
            }
        }
    }

    let normalize = |value: &mut String| {
        if let Some(canonical_name) = canonical_names.get(value) {
            *value = canonical_name.clone();
        }
    };
    for claim in &mut parsed.claims {
        if let Some(subject) = &mut claim.subject {
            normalize(subject);
        }
    }
    for rule in &mut parsed.rules {
        normalize(&mut rule.trigger_subject);
        normalize(&mut rule.target_subject);
    }
    for correction in &mut parsed.corrections {
        if let Some(subject) = &mut correction.target_subject {
            normalize(subject);
        }
    }
}

pub(crate) fn normalize_extractor_local_rule_slots(parsed: &mut ExtractorResponse) {
    let mut claims = HashMap::<String, (Option<String>, Option<String>)>::new();
    let mut ambiguous_ids = HashSet::new();
    for claim in &parsed.claims {
        let Some(id) = claim.id.as_ref().filter(|id| !id.trim().is_empty()) else {
            continue;
        };
        let slot = (claim.subject.clone(), claim.predicate.clone());
        match claims.get(id) {
            Some(existing) if existing != &slot => {
                claims.remove(id);
                ambiguous_ids.insert(id.clone());
            }
            Some(_) => {}
            None if !ambiguous_ids.contains(id) => {
                claims.insert(id.clone(), slot);
            }
            None => {}
        }
    }

    for rule in &mut parsed.rules {
        if let Some((Some(subject), Some(predicate))) =
            rule.trigger_claim_id.as_ref().and_then(|id| claims.get(id))
        {
            rule.trigger_subject = subject.clone();
            rule.trigger_predicate = predicate.clone();
        }
        if let Some((Some(subject), Some(predicate))) =
            rule.target_claim_id.as_ref().and_then(|id| claims.get(id))
        {
            rule.target_subject = subject.clone();
            if rule.target_match.as_deref() != Some("any_active_slot_for_subject") {
                rule.target_predicate = predicate.clone();
            }
        }
    }
}

pub(crate) type DroppedRuleBinding = (Option<String>, Vec<String>, &'static str);

pub(crate) fn retain_durable_rule_bindings(
    store: &MemoryStore,
    case: &BenchCase,
    parsed: &mut ExtractorResponse,
) -> ZResult<Vec<DroppedRuleBinding>> {
    let claims = claims_by_unique_id(&parsed.claims);

    let slots = store
        .scan_slots(&scope_for_case(case), 1_024, case.question_time_ms)?
        .into_iter()
        .map(|slot| (slot.slot_key.clone(), slot))
        .collect::<HashMap<_, _>>();
    let visible_event_ids = case
        .events
        .iter()
        .map(|event| event.event_id.as_str())
        .collect::<HashSet<_>>();
    let mut retained = Vec::with_capacity(parsed.rules.len());
    let mut dropped = Vec::new();
    for mut rule in std::mem::take(&mut parsed.rules) {
        if rule.source_event_ids.is_empty()
            || rule
                .source_event_ids
                .iter()
                .any(|event_id| !visible_event_ids.contains(event_id.as_str()))
        {
            retained.push(rule);
            continue;
        }
        let drop_reason = split_same_claim_rule(&mut rule, &slots)
            .or_else(|| demote_conflicting_projection_rule(&mut rule, &claims));
        if let Some(reason) = drop_reason {
            dropped.push((rule.id.clone(), rule.source_event_ids, reason));
            continue;
        }
        unbind_unproven_rule_sides(&mut rule, &claims, &slots);
        retained.push(rule);
    }
    parsed.rules = retained;
    Ok(dropped)
}

fn claims_by_unique_id(parsed_claims: &[ExtractorClaim]) -> HashMap<String, &ExtractorClaim> {
    let mut claims = HashMap::<String, &ExtractorClaim>::new();
    let mut ambiguous_claim_ids = HashSet::new();
    for claim in parsed_claims {
        let Some(id) = claim.id.as_ref().filter(|id| !id.trim().is_empty()) else {
            continue;
        };
        if claims.insert(id.clone(), claim).is_some() {
            claims.remove(id);
            ambiguous_claim_ids.insert(id.clone());
        }
    }
    for id in ambiguous_claim_ids {
        claims.remove(&id);
    }
    claims
}

fn rule_endpoints_match(rule: &ExtractorRule) -> bool {
    canonical_slot_part(&rule.trigger_subject) == canonical_slot_part(&rule.target_subject)
        && canonical_slot_part(&rule.trigger_predicate)
            == canonical_slot_part(&rule.target_predicate)
}

fn split_same_claim_rule(
    rule: &mut ExtractorRule,
    slots: &HashMap<String, CanonicalSlotRecord>,
) -> Option<&'static str> {
    if rule.trigger_claim_id.is_none() || rule.trigger_claim_id != rule.target_claim_id {
        return None;
    }
    let has_distinct_slot_bindings = rule
        .trigger_slot_id
        .as_ref()
        .zip(rule.target_slot_id.as_ref())
        .is_some_and(|(trigger_slot_id, target_slot_id)| {
            trigger_slot_id != target_slot_id
                && slots.contains_key(trigger_slot_id)
                && slots.contains_key(target_slot_id)
        });
    if rule_endpoints_match(rule) && !has_distinct_slot_bindings {
        return Some("same_claim_trigger_target");
    }
    rule.trigger_claim_id = None;
    rule.target_claim_id = None;
    if rule.trigger_slot_id.is_some() && rule.trigger_slot_id == rule.target_slot_id {
        rule.trigger_slot_id = None;
        rule.target_slot_id = None;
    }
    None
}

fn demote_conflicting_projection_rule(
    rule: &mut ExtractorRule,
    claims: &HashMap<String, &ExtractorClaim>,
) -> Option<&'static str> {
    let trigger_claim = rule.trigger_claim_id.as_ref().and_then(|id| claims.get(id));
    let target_claim = rule.target_claim_id.as_ref().and_then(|id| claims.get(id));
    if !(rule.activation.as_deref() == Some("continuous_projection")
        && rule.action.as_deref().unwrap_or("derive_value") == "derive_value"
        && rule.value_template.as_deref() == Some("{value}")
        && rule.value.is_none()
        && trigger_claim
            .and_then(|claim| claim.object_value.as_deref())
            .zip(target_claim.and_then(|claim| claim.object_value.as_deref()))
            .is_some_and(|(trigger, target)| trigger != target))
    {
        return None;
    }
    if rule_endpoints_match(rule) {
        return Some("derived_value_conflicts_with_bound_target");
    }
    rule.activation = Some("on_change".to_string());
    rule.action = Some("mark_unsupported".to_string());
    rule.target_match = Some("exact_slot".to_string());
    rule.value_template = None;
    None
}

fn unbind_unproven_rule_sides(
    rule: &mut ExtractorRule,
    claims: &HashMap<String, &ExtractorClaim>,
    slots: &HashMap<String, CanonicalSlotRecord>,
) {
    let trigger_bound = extractor_rule_side_is_bound(
        rule.trigger_claim_id.as_deref(),
        rule.trigger_slot_id.as_deref(),
        claims,
        slots,
    );
    let target_bound = extractor_rule_side_is_bound(
        rule.target_claim_id.as_deref(),
        rule.target_slot_id.as_deref(),
        claims,
        slots,
    );
    if rule.target_match.as_deref() == Some("any_active_slot_for_subject")
        && rule.action.as_deref().unwrap_or("derive_value") == "derive_value"
    {
        rule.target_match = Some("exact_slot".to_string());
    }
    if !trigger_bound {
        rule.trigger_claim_id = None;
        rule.trigger_slot_id = None;
    }
    if !target_bound {
        rule.target_claim_id = None;
        rule.target_slot_id = None;
    }
}

pub(crate) fn extractor_rule_side_is_bound(
    claim_id: Option<&str>,
    slot_id: Option<&str>,
    claims: &HashMap<String, &ExtractorClaim>,
    slots: &HashMap<String, CanonicalSlotRecord>,
) -> bool {
    let claim = claim_id.and_then(|id| claims.get(id).copied());
    let slot = slot_id.and_then(|id| slots.get(id));
    if claim_id.is_none() && slot_id.is_none() {
        return false;
    }
    if claim_id.is_some() && claim.is_none() || slot_id.is_some() && slot.is_none() {
        return false;
    }
    let claim_has_slot = claim.is_none_or(|claim| {
        claim
            .subject
            .as_deref()
            .is_some_and(|value| !value.trim().is_empty())
            && claim
                .predicate
                .as_deref()
                .is_some_and(|value| !value.trim().is_empty())
    });
    if !claim_has_slot {
        return false;
    }
    let (Some(claim), Some(slot)) = (claim, slot) else {
        return true;
    };
    if claim
        .slot_id
        .as_deref()
        .is_some_and(|id| id == slot.slot_key)
    {
        return true;
    }
    let slot_subject = slot.subject.as_deref().unwrap_or(&slot.subject_key);
    let slot_predicate = slot.predicate.as_deref().unwrap_or(&slot.predicate_key);
    canonical_slot_part(claim.subject.as_deref().unwrap_or_default())
        == canonical_slot_part(slot_subject)
        && canonical_slot_part(claim.predicate.as_deref().unwrap_or_default())
            == canonical_slot_part(slot_predicate)
}

pub(crate) fn normalize_extractor_slot_references(
    store: &MemoryStore,
    case: &BenchCase,
    parsed: &mut ExtractorResponse,
) -> ZResult<()> {
    let slots = store
        .scan_slots(&scope_for_case(case), 1_024, case.question_time_ms)?
        .into_iter()
        .map(|slot| (slot.slot_key.clone(), slot))
        .collect::<HashMap<_, _>>();
    let slot_parts = |slot_id: &Option<String>| {
        slot_id
            .as_ref()
            .and_then(|slot_id| slots.get(slot_id))
            .map(slot_record_parts)
    };

    for claim in &mut parsed.claims {
        if let Some((subject, predicate)) = slot_parts(&claim.slot_id) {
            claim.subject = Some(subject);
            claim.predicate = Some(predicate);
        }
    }
    for rule in &mut parsed.rules {
        if let Some((subject, predicate)) = slot_parts(&rule.trigger_slot_id) {
            rule.trigger_subject = subject;
            rule.trigger_predicate = predicate;
        }
        if let Some((subject, predicate)) = slot_parts(&rule.target_slot_id) {
            rule.target_subject = subject;
            if rule.target_match.as_deref() != Some("any_active_slot_for_subject") {
                rule.target_predicate = predicate;
            }
        }
    }
    for correction in &mut parsed.corrections {
        if let Some((subject, predicate)) = slot_parts(&correction.target_slot_id) {
            correction.target_subject = Some(subject);
            correction.target_predicate = Some(predicate);
        }
    }
    Ok(())
}

fn slot_record_parts(slot: &CanonicalSlotRecord) -> (String, String) {
    (
        slot.subject
            .clone()
            .unwrap_or_else(|| slot.subject_key.clone()),
        slot.predicate
            .clone()
            .unwrap_or_else(|| slot.predicate_key.clone()),
    )
}

pub(crate) fn corrections_share_semantics(
    left: &finch_memory::CorrectionRecord,
    right: &finch_memory::CorrectionRecord,
) -> bool {
    left.scope == right.scope
        && left.status == right.status
        && left.visibility == right.visibility
        && left.policy_tags == right.policy_tags
        && left.operation == right.operation
        && left.target_type == right.target_type
        && left.target_match == right.target_match
        && left.target_selector == right.target_selector
        && left.target_subject_key == right.target_subject_key
        && left.target_predicate_key == right.target_predicate_key
        && left.new_value == right.new_value
        && left.actor == right.actor
        && left.authority == right.authority
        && left.effective_at_ms == right.effective_at_ms
        && left.applies_valid_from_ms == right.applies_valid_from_ms
        && left.applies_valid_to_ms == right.applies_valid_to_ms
        && left.cascade_policy == right.cascade_policy
}

pub(crate) fn extracted_record_id(
    kind: &str,
    request_hash: u64,
    external_id: Option<&str>,
    index: usize,
) -> String {
    let suffix = external_id
        .filter(|value| !value.trim().is_empty())
        .map(safe_id)
        .unwrap_or_else(|| index.to_string());
    safe_id(&format!("{kind}_{request_hash:016x}_{suffix}"))
}

pub(crate) fn source_event_time(case: &BenchCase, source_event_ids: &[String]) -> Option<i64> {
    let source_ids = source_event_ids.iter().collect::<HashSet<_>>();
    case.events
        .iter()
        .filter(|event| source_ids.contains(&event.event_id))
        .filter_map(|event| event.event_time_ms)
        .max()
}
