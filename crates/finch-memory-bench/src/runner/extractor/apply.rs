use super::*;

pub(crate) fn has_state_bearing_source(case: &BenchCase, source_event_ids: &[String]) -> bool {
    matches!(
        finch_memory::shared_state_evidence_role(
            case.events
                .iter()
                .filter(|event| source_event_ids.contains(&event.event_id))
                .map(|event| actor_kind(&event.actor)),
        ),
        finch_memory::SharedStateEvidenceRole::StateBearing
    )
}

#[cfg(test)]
pub(crate) fn apply_prepared_extractor(
    store: &MemoryStore,
    case: &BenchCase,
    ingest: &IngestCaseOutput,
    prepared: PreparedExtractor,
) -> ZResult<Vec<Value>> {
    apply_prepared_extractor_with_embeddings(store, case, ingest, None, prepared)
}

pub(crate) fn apply_prepared_extractor_with_embeddings(
    store: &MemoryStore,
    case: &BenchCase,
    ingest: &IngestCaseOutput,
    embeddings: Option<&EmbeddingLookup>,
    prepared: PreparedExtractor,
) -> ZResult<Vec<Value>> {
    let PreparedExtractor {
        response,
        cache_hit,
        latency_ms,
        cache_key,
        request_hash,
    } = prepared;
    let mut parsed = serde_json::from_value::<ExtractorResponse>(response.clone())
        .map_err(|err| Status::invalid_argument(format!("invalid extractor response: {err}")))?;
    let dropped_unbound_rules = retain_durable_rule_bindings(store, case, &mut parsed)?;
    normalize_extractor_local_rule_slots(&mut parsed);
    normalize_extractor_slot_references(store, case, &mut parsed)?;
    normalize_extractor_entity_references(&mut parsed, ingest);
    let slot_aliases = std::mem::take(&mut parsed.slot_aliases);
    let mut rows = Vec::new();
    rows.extend(dropped_unbound_rules.into_iter().map(
        |(rule_id, source_event_ids, drop_reason)| {
            json!({
                "benchmark": &case.benchmark,
                "case_id": &case.case_id,
                "extractor_profile": "external-command-v1",
                "prompt_version": EXTRACTOR_PROMPT_VERSION,
                "cache_key": &cache_key,
                "cache_hit": cache_hit,
                "latency_ms": latency_ms,
                "generated_record_type": "dropped_rule",
                "generated_record_id": rule_id,
                "drop_reason": drop_reason,
                "source_event_ids": source_event_ids,
                "leakage_fields_used": false,
            })
        },
    ));
    let mut claim_records = Vec::new();
    let mut external_claim_ids = HashMap::<String, String>::new();
    let mut external_rule_ids = HashMap::<String, String>::new();
    let mut generated_rule_ids = HashSet::new();
    let mut generated_claim_ids = HashSet::new();
    let mut generated_correction_ids = HashMap::new();
    let mut entity_inputs = Vec::new();
    let mut entity_audits = Vec::new();
    let mut rule_inputs = Vec::new();
    let mut rule_audits = Vec::new();
    let mut correction_records = Vec::new();
    let mut destructive_target_claim_ids = HashSet::new();
    // A `conditional` label marks an outcome claim only when a rule names the claim as its target
    // and carries the fixed outcome value. A valued claim that a rule names as a plain dependency
    // target (no fixed value) is the slot's current assertion: the rule says the slot depends on
    // something, not that this value waits on a condition. Valueless conditional claims stay
    // endpoint placeholders and are dropped as before.
    let dependency_target_claim_ids = parsed
        .rules
        .iter()
        .filter(|rule| rule.value.as_deref().is_none_or(|value| value.trim().is_empty()))
        .filter_map(|rule| rule.target_claim_id.clone())
        .collect::<HashSet<_>>();
    for (claim_index, claim) in parsed.claims.into_iter().enumerate() {
        let asserts_dependency_target_value = claim
            .object_value
            .as_deref()
            .is_some_and(|value| !value.trim().is_empty())
            && claim
                .id
                .as_ref()
                .is_some_and(|id| dependency_target_claim_ids.contains(id));
        if claim.activation.as_deref() == Some("conditional") && !asserts_dependency_target_value {
            rows.push(json!({
                "benchmark": &case.benchmark,
                "case_id": &case.case_id,
                "extractor_profile": "external-command-v1",
                "prompt_version": EXTRACTOR_PROMPT_VERSION,
                "cache_key": cache_key,
                "cache_hit": cache_hit,
                "latency_ms": latency_ms,
                "generated_record_type": "dropped_claim",
                "generated_record_id": claim.id,
                "external_record_id": claim.id,
                "drop_reason": "conditional_not_current",
                "source_event_ids": claim.source_event_ids,
                "leakage_fields_used": false,
            }));
            continue;
        }
        if claim.source_event_ids.is_empty() {
            rows.push(json!({
                "benchmark": &case.benchmark,
                "case_id": &case.case_id,
                "extractor_profile": "external-command-v1",
                "prompt_version": EXTRACTOR_PROMPT_VERSION,
                "cache_key": cache_key,
                "cache_hit": cache_hit,
                "latency_ms": latency_ms,
                "generated_record_type": "dropped_claim",
                "generated_record_id": claim.id,
                "external_record_id": claim.id,
                "drop_reason": "empty_source_event_ids",
                "leakage_fields_used": false,
            }));
            continue;
        }
        if let Some(event_id) = first_unknown_event_id(ingest, &claim.source_event_ids) {
            rows.push(json!({
                "benchmark": &case.benchmark,
                "case_id": &case.case_id,
                "extractor_profile": "external-command-v1",
                "prompt_version": EXTRACTOR_PROMPT_VERSION,
                "cache_key": cache_key,
                "cache_hit": cache_hit,
                "latency_ms": latency_ms,
                "generated_record_type": "dropped_claim",
                "generated_record_id": claim.id,
                "external_record_id": claim.id,
                "drop_reason": "unknown_source_event_id",
                "unknown_event_id": event_id,
                "leakage_fields_used": false,
            }));
            continue;
        }
        if !has_state_bearing_source(case, &claim.source_event_ids) {
            rows.push(json!({
                "benchmark": &case.benchmark,
                "case_id": &case.case_id,
                "extractor_profile": "external-command-v1",
                "prompt_version": EXTRACTOR_PROMPT_VERSION,
                "cache_key": cache_key,
                "cache_hit": cache_hit,
                "latency_ms": latency_ms,
                "generated_record_type": "dropped_claim",
                "generated_record_id": claim.id,
                "external_record_id": claim.id,
                "drop_reason": "advisory_only_source",
                "source_event_ids": claim.source_event_ids,
                "leakage_fields_used": false,
            }));
            continue;
        }
        if claim.derived.unwrap_or(false) || !claim.source_rule_ids.is_empty() {
            rows.push(json!({
                "benchmark": &case.benchmark,
                "case_id": &case.case_id,
                "extractor_profile": "external-command-v1",
                "prompt_version": EXTRACTOR_PROMPT_VERSION,
                "cache_key": cache_key,
                "cache_hit": cache_hit,
                "latency_ms": latency_ms,
                "generated_record_type": "dropped_claim",
                "generated_record_id": claim.id,
                "external_record_id": claim.id,
                "drop_reason": "derived_state_owned_by_core",
                "source_event_ids": claim.source_event_ids,
                "source_rule_ids": claim.source_rule_ids,
                "leakage_fields_used": false,
            }));
            continue;
        }
        let source_span_ids = source_span_ids_for_events(ingest, &claim.source_event_ids)?;
        let source_episode_ids = claim
            .source_event_ids
            .iter()
            .map(|event_id| format!("ep_{}", safe_id(event_id)))
            .collect::<Vec<_>>();
        let claim_identity = claim.id.as_deref().unwrap_or(&claim.text);
        let record_id =
            extracted_record_id("claim", request_hash, Some(claim_identity), claim_index);
        let input = ManualClaimInput {
            id: Some(record_id.clone()),
            scope: scope_for_case(case),
            visibility: Visibility::Private,
            policy_tags: Vec::new(),
            claim_text: claim.text.clone(),
            subject: claim.subject.clone(),
            predicate: claim.predicate.clone(),
            object_value: claim.object_value.clone(),
            claim_kind: parse_claim_kind(claim.claim_kind.as_deref())?,
            polarity: parse_claim_polarity(claim.polarity.as_deref())?,
            source_span_ids,
            source_episode_ids,
            asserted_by: "extractor".to_string(),
            confidence: claim.confidence,
            observed_at_ms: claim
                .valid_from_ms
                .or_else(|| source_event_time(case, &claim.source_event_ids))
                .unwrap_or(0),
            valid_from_ms: claim.valid_from_ms,
            valid_to_ms: claim.valid_to_ms,
        };
        let mut record = finch_memory::create_manual_claim(input);
        // The slot binder's proposal travels with the claim; the store admits it only with
        // subject-identity evidence (see `admit_bound_claim_slots`).
        record.slot_id = claim.slot_id.clone();
        if !generated_claim_ids.insert(record.id.clone()) {
            rows.push(json!({
                "benchmark": &case.benchmark,
                "case_id": &case.case_id,
                "extractor_profile": "external-command-v1",
                "prompt_version": EXTRACTOR_PROMPT_VERSION,
                "cache_key": cache_key,
                "cache_hit": cache_hit,
                "latency_ms": latency_ms,
                "generated_record_type": "dropped_claim",
                "generated_record_id": record.id,
                "external_record_id": claim.id,
                "drop_reason": "duplicate_record_id",
                "source_event_ids": claim.source_event_ids,
                "leakage_fields_used": false,
            }));
            continue;
        }
        if let Some(external_id) = &claim.id {
            external_claim_ids.insert(external_id.clone(), record_id);
        }
        claim_records.push(record.clone());
        rows.push(json!({
            "benchmark": &case.benchmark,
            "case_id": &case.case_id,
            "extractor_profile": "external-command-v1",
            "prompt_version": EXTRACTOR_PROMPT_VERSION,
            "cache_key": cache_key,
            "cache_hit": cache_hit,
            "latency_ms": latency_ms,
            "generated_record_type": "claim",
            "generated_record_id": record.id,
            "external_record_id": claim.id,
            "source_event_ids": claim.source_event_ids,
            "source_rule_ids": claim.source_rule_ids,
            "leakage_fields_used": false,
        }));
    }
    for entity in parsed.entities {
        if entity.source_event_ids.is_empty() {
            rows.push(json!({
                "benchmark": &case.benchmark,
                "case_id": &case.case_id,
                "extractor_profile": "external-command-v1",
                "prompt_version": EXTRACTOR_PROMPT_VERSION,
                "cache_key": cache_key,
                "cache_hit": cache_hit,
                "latency_ms": latency_ms,
                "generated_record_type": "dropped_entity",
                "generated_record_id": entity.id,
                "drop_reason": "empty_source_event_ids",
                "leakage_fields_used": false,
            }));
            continue;
        }
        if let Some(event_id) = first_unknown_event_id(ingest, &entity.source_event_ids) {
            rows.push(json!({
                "benchmark": &case.benchmark,
                "case_id": &case.case_id,
                "extractor_profile": "external-command-v1",
                "prompt_version": EXTRACTOR_PROMPT_VERSION,
                "cache_key": cache_key,
                "cache_hit": cache_hit,
                "latency_ms": latency_ms,
                "generated_record_type": "dropped_entity",
                "generated_record_id": entity.id,
                "drop_reason": "unknown_source_event_id",
                "unknown_event_id": event_id,
                "leakage_fields_used": false,
            }));
            continue;
        }
        if !has_state_bearing_source(case, &entity.source_event_ids) {
            rows.push(json!({
                "benchmark": &case.benchmark,
                "case_id": &case.case_id,
                "extractor_profile": "external-command-v1",
                "prompt_version": EXTRACTOR_PROMPT_VERSION,
                "cache_key": cache_key,
                "cache_hit": cache_hit,
                "latency_ms": latency_ms,
                "generated_record_type": "dropped_entity",
                "generated_record_id": entity.id,
                "drop_reason": "advisory_only_source",
                "source_event_ids": entity.source_event_ids,
                "leakage_fields_used": false,
            }));
            continue;
        }
        let source_span_ids = source_span_ids_for_events(ingest, &entity.source_event_ids)?;
        let source_claim_ids = claim_records
            .iter()
            .filter(|claim| {
                claim
                    .source_span_ids
                    .iter()
                    .any(|span_id| source_span_ids.contains(span_id))
            })
            .map(|claim| claim.id.clone())
            .collect::<Vec<_>>();
        if source_claim_ids.is_empty() {
            rows.push(json!({
                "benchmark": &case.benchmark,
                "case_id": &case.case_id,
                "extractor_profile": "external-command-v1",
                "prompt_version": EXTRACTOR_PROMPT_VERSION,
                "cache_key": cache_key,
                "cache_hit": cache_hit,
                "latency_ms": latency_ms,
                "generated_record_type": "dropped_entity",
                "generated_record_id": entity.id,
                "drop_reason": "missing_source_claim",
                "source_event_ids": entity.source_event_ids,
                "leakage_fields_used": false,
            }));
            continue;
        }
        entity_inputs.push(EntityInput {
            id: None,
            scope: scope_for_case(case),
            visibility: Visibility::Private,
            policy_tags: Vec::new(),
            entity_type: entity.entity_type,
            canonical_name: entity.canonical_name,
            aliases: entity.aliases,
            source_claim_ids,
            merge_parent_ids: Vec::new(),
            split_from_id: None,
            confidence: entity.confidence,
        });
        entity_audits.push((entity.id, entity.source_event_ids));
    }
    for (rule_index, rule) in parsed.rules.into_iter().enumerate() {
        if rule.source_event_ids.is_empty() {
            rows.push(json!({
                "benchmark": &case.benchmark,
                "case_id": &case.case_id,
                "extractor_profile": "external-command-v1",
                "prompt_version": EXTRACTOR_PROMPT_VERSION,
                "cache_key": cache_key,
                "cache_hit": cache_hit,
                "latency_ms": latency_ms,
                "generated_record_type": "dropped_rule",
                "generated_record_id": rule.id,
                "drop_reason": "missing_source_event_ids",
                "leakage_fields_used": false,
            }));
            continue;
        }
        if let Some(event_id) = first_unknown_event_id(ingest, &rule.source_event_ids) {
            rows.push(json!({
                "benchmark": &case.benchmark,
                "case_id": &case.case_id,
                "extractor_profile": "external-command-v1",
                "prompt_version": EXTRACTOR_PROMPT_VERSION,
                "cache_key": cache_key,
                "cache_hit": cache_hit,
                "latency_ms": latency_ms,
                "generated_record_type": "dropped_rule",
                "generated_record_id": rule.id,
                "drop_reason": "unknown_source_event_id",
                "unknown_event_id": event_id,
                "leakage_fields_used": false,
            }));
            continue;
        }
        if !has_state_bearing_source(case, &rule.source_event_ids) {
            rows.push(json!({
                "benchmark": &case.benchmark,
                "case_id": &case.case_id,
                "extractor_profile": "external-command-v1",
                "prompt_version": EXTRACTOR_PROMPT_VERSION,
                "cache_key": cache_key,
                "cache_hit": cache_hit,
                "latency_ms": latency_ms,
                "generated_record_type": "dropped_rule",
                "generated_record_id": rule.id,
                "drop_reason": "advisory_only_source",
                "source_event_ids": rule.source_event_ids,
                "leakage_fields_used": false,
            }));
            continue;
        }
        let rule_id = extracted_record_id("rule", request_hash, rule.id.as_deref(), rule_index);
        if !generated_rule_ids.insert(rule_id.clone()) {
            rows.push(json!({
                "benchmark": &case.benchmark,
                "case_id": &case.case_id,
                "extractor_profile": "external-command-v1",
                "prompt_version": EXTRACTOR_PROMPT_VERSION,
                "cache_key": cache_key,
                "cache_hit": cache_hit,
                "latency_ms": latency_ms,
                "generated_record_type": "dropped_rule",
                "generated_record_id": rule_id,
                "drop_reason": "duplicate_rule_id",
                "source_event_ids": rule.source_event_ids,
                "leakage_fields_used": false,
            }));
            continue;
        }
        let source_span_ids = source_span_ids_for_events(ingest, &rule.source_event_ids)?;
        let source_episode_ids = rule
            .source_event_ids
            .iter()
            .map(|event_id| format!("ep_{}", safe_id(event_id)))
            .collect();
        let parsed_action = parse_rule_action(rule.action.as_deref().unwrap_or("derive_value"))?;
        let target_match = parse_rule_target_match(rule.target_match.as_deref())?;
        let activation = parse_rule_activation(rule.activation.as_deref(), parsed_action)?;
        rule_inputs.push(finch_memory::RuleInput {
            id: Some(rule_id),
            scope: scope_for_case(case),
            status: MemoryStatus::Active,
            visibility: Visibility::Private,
            policy_tags: Vec::new(),
            trigger_subject_key: canonical_slot_part(&rule.trigger_subject),
            trigger_predicate_key: canonical_slot_part(&rule.trigger_predicate),
            target_subject_key: canonical_slot_part(&rule.target_subject),
            target_predicate_key: canonical_slot_part(&rule.target_predicate),
            trigger_slot_id: rule.trigger_slot_id.clone(),
            target_slot_id: rule.target_slot_id.clone(),
            trigger_subject: Some(rule.trigger_subject.clone()),
            trigger_predicate: Some(rule.trigger_predicate.clone()),
            target_subject: Some(rule.target_subject.clone()),
            target_predicate: Some(rule.target_predicate.clone()),
            target_match,
            activation,
            action: parsed_action,
            value_template: rule.value_template.clone(),
            value: rule.value.clone(),
            source_span_ids,
            source_episode_ids,
            valid_from_ms: rule
                .valid_from_ms
                .or_else(|| source_event_time(case, &rule.source_event_ids)),
            valid_to_ms: None,
            confidence: rule.confidence,
        });
        rule_audits.push((rule.id, rule.source_event_ids));
    }
    for (correction_index, correction) in parsed.corrections.into_iter().enumerate() {
        if correction.source_event_ids.is_empty() {
            rows.push(json!({
                "benchmark": &case.benchmark,
                "case_id": &case.case_id,
                "extractor_profile": "external-command-v1",
                "prompt_version": EXTRACTOR_PROMPT_VERSION,
                "cache_key": cache_key,
                "cache_hit": cache_hit,
                "latency_ms": latency_ms,
                "generated_record_type": "dropped_correction",
                "generated_record_id": correction.id,
                "drop_reason": "empty_source_event_ids",
                "leakage_fields_used": false,
            }));
            continue;
        }
        if let Some(event_id) = first_unknown_event_id(ingest, &correction.source_event_ids) {
            rows.push(json!({
                "benchmark": &case.benchmark,
                "case_id": &case.case_id,
                "extractor_profile": "external-command-v1",
                "prompt_version": EXTRACTOR_PROMPT_VERSION,
                "cache_key": cache_key,
                "cache_hit": cache_hit,
                "latency_ms": latency_ms,
                "generated_record_type": "dropped_correction",
                "generated_record_id": correction.id,
                "drop_reason": "unknown_source_event_id",
                "unknown_event_id": event_id,
                "leakage_fields_used": false,
            }));
            continue;
        }
        if !has_state_bearing_source(case, &correction.source_event_ids) {
            rows.push(json!({
                "benchmark": &case.benchmark,
                "case_id": &case.case_id,
                "extractor_profile": "external-command-v1",
                "prompt_version": EXTRACTOR_PROMPT_VERSION,
                "cache_key": cache_key,
                "cache_hit": cache_hit,
                "latency_ms": latency_ms,
                "generated_record_type": "dropped_correction",
                "generated_record_id": correction.id,
                "drop_reason": "advisory_only_source",
                "source_event_ids": correction.source_event_ids,
                "leakage_fields_used": false,
            }));
            continue;
        }
        let operation = parse_correction_operation(&correction.operation)?;
        let incoming_target_ids = correction
            .target_ids
            .iter()
            .filter_map(|target_id| external_claim_ids.get(target_id).cloned())
            .collect::<Vec<_>>();
        let target_ids = incoming_target_ids.clone();
        let has_structured_target =
            correction.target_subject.is_some() && correction.target_predicate.is_some();
        if target_ids.is_empty() && correction.target_selector.is_none() && !has_structured_target {
            rows.push(json!({
                "benchmark": &case.benchmark,
                "case_id": &case.case_id,
                "extractor_profile": "external-command-v1",
                "prompt_version": EXTRACTOR_PROMPT_VERSION,
                "cache_key": cache_key,
                "cache_hit": cache_hit,
                "latency_ms": latency_ms,
                "generated_record_type": "dropped_correction",
                "generated_record_id": correction.id,
                "drop_reason": "unresolved_target",
                "source_event_ids": correction.source_event_ids,
                "leakage_fields_used": false,
            }));
            continue;
        }
        let source_span_ids = source_span_ids_for_events(ingest, &correction.source_event_ids)?;
        let effective_at_ms = correction
            .effective_at_ms
            .or_else(|| source_event_time(case, &correction.source_event_ids));
        let input = CorrectionInput {
            id: Some(extracted_record_id(
                "correction",
                request_hash,
                correction.id.as_deref(),
                correction_index,
            )),
            scope: scope_for_case(case),
            visibility: Visibility::Private,
            policy_tags: Vec::new(),
            operation,
            target_type: correction.target_type.clone(),
            target_ids,
            target_selector: correction.target_selector.clone(),
            new_value: correction.new_value.clone(),
            reason: correction.reason.clone(),
            actor: ActorKind::System,
            authority: CorrectionAuthority::System,
            effective_at_ms,
            applies_valid_from_ms: None,
            applies_valid_to_ms: None,
            cascade_policy: None,
            metadata_json: Some(
                json!({
                    "extractor_cache_key": cache_key,
                    "source_event_ids": correction.source_event_ids,
                    "source_span_ids": &source_span_ids,
                })
                .to_string(),
            ),
        };
        let mut record =
            finch_memory::add_correction(input, i64::try_from(now_ms()).unwrap_or(i64::MAX));
        record.target_match = if has_structured_target {
            CorrectionTargetMatch::CanonicalSlot
        } else {
            CorrectionTargetMatch::ClaimVersions
        };
        record.source_span_ids = source_span_ids;
        record.source_episode_ids = correction
            .source_event_ids
            .iter()
            .map(|event_id| format!("ep_{}", safe_id(event_id)))
            .collect();
        record.target_subject_key = correction
            .target_subject
            .as_deref()
            .map(canonical_slot_part)
            .filter(|value| !value.is_empty());
        record.target_predicate_key = correction
            .target_predicate
            .as_deref()
            .map(canonical_slot_part)
            .filter(|value| !value.is_empty());
        if record.target_subject_key.is_some() && record.target_predicate_key.is_some() {
            record.target_slot_id = correction.target_slot_id.clone();
        }
        if operation.requires_existing_claim_target() && record.target_type == "claim" {
            record = match store
                .resolve_correction_target_with_pending_claims(&record, &claim_records)
            {
                Ok(record) => record,
                Err(_) => {
                    rows.push(json!({
                        "benchmark": &case.benchmark,
                        "case_id": &case.case_id,
                        "extractor_profile": "external-command-v1",
                        "prompt_version": EXTRACTOR_PROMPT_VERSION,
                        "cache_key": cache_key,
                        "cache_hit": cache_hit,
                        "latency_ms": latency_ms,
                        "generated_record_type": "dropped_correction",
                        "generated_record_id": record.id,
                        "drop_reason": "unresolved_existing_target",
                        "source_event_ids": correction.source_event_ids,
                        "leakage_fields_used": false,
                    }));
                    continue;
                }
            };
            if matches!(record.target_match, CorrectionTargetMatch::ClaimVersions) {
                destructive_target_claim_ids.extend(incoming_target_ids);
            }
        }
        if let Some(existing_index) = generated_correction_ids.get(&record.id).copied() {
            let existing: &mut finch_memory::CorrectionRecord =
                &mut correction_records[existing_index];
            if corrections_share_semantics(existing, &record) {
                existing.target_ids.extend(record.target_ids);
                existing.target_ids.sort();
                existing.target_ids.dedup();
                existing.source_span_ids.extend(record.source_span_ids);
                existing.source_span_ids.sort();
                existing.source_span_ids.dedup();
                existing
                    .source_episode_ids
                    .extend(record.source_episode_ids);
                existing.source_episode_ids.sort();
                existing.source_episode_ids.dedup();
                rows.push(json!({
                    "benchmark": &case.benchmark,
                    "case_id": &case.case_id,
                    "extractor_profile": "external-command-v1",
                    "prompt_version": EXTRACTOR_PROMPT_VERSION,
                    "cache_key": cache_key,
                    "cache_hit": cache_hit,
                    "latency_ms": latency_ms,
                    "generated_record_type": "merged_correction",
                    "generated_record_id": existing.id,
                    "source_event_ids": correction.source_event_ids,
                    "leakage_fields_used": false,
                }));
            } else {
                rows.push(json!({
                    "benchmark": &case.benchmark,
                    "case_id": &case.case_id,
                    "extractor_profile": "external-command-v1",
                    "prompt_version": EXTRACTOR_PROMPT_VERSION,
                    "cache_key": cache_key,
                    "cache_hit": cache_hit,
                    "latency_ms": latency_ms,
                    "generated_record_type": "dropped_correction",
                    "generated_record_id": record.id,
                    "drop_reason": "conflicting_duplicate_record_id",
                    "source_event_ids": correction.source_event_ids,
                    "leakage_fields_used": false,
                }));
            }
            continue;
        }
        generated_correction_ids.insert(record.id.clone(), correction_records.len());
        correction_records.push(record.clone());
        rows.push(json!({
            "benchmark": &case.benchmark,
            "case_id": &case.case_id,
            "extractor_profile": "external-command-v1",
            "prompt_version": EXTRACTOR_PROMPT_VERSION,
            "cache_key": cache_key,
            "cache_hit": cache_hit,
            "latency_ms": latency_ms,
            "generated_record_type": "correction",
            "generated_record_id": record.id,
            "target_type": correction.target_type,
            "operation": correction.operation,
            "leakage_fields_used": false,
        }));
    }

    if !destructive_target_claim_ids.is_empty() {
        claim_records.retain(|claim| !destructive_target_claim_ids.contains(&claim.id));
        external_claim_ids.retain(|_, claim_id| !destructive_target_claim_ids.contains(claim_id));
        for row in &mut rows {
            let is_target_claim = row
                .get("generated_record_id")
                .and_then(Value::as_str)
                .is_some_and(|id| destructive_target_claim_ids.contains(id));
            if row.get("generated_record_type").and_then(Value::as_str) == Some("claim")
                && is_target_claim
            {
                row["generated_record_type"] = json!("suppressed_claim");
                row["drop_reason"] = json!("destructive_correction_target");
            }
        }
        let retained_claim_ids = claim_records
            .iter()
            .map(|claim| claim.id.as_str())
            .collect::<HashSet<_>>();
        let mut retained_entities = Vec::new();
        let mut retained_entity_audits = Vec::new();
        for (mut entity, audit) in entity_inputs.into_iter().zip(entity_audits) {
            entity
                .source_claim_ids
                .retain(|claim_id| retained_claim_ids.contains(claim_id.as_str()));
            if entity.source_claim_ids.is_empty() {
                rows.push(json!({
                    "benchmark": &case.benchmark,
                    "case_id": &case.case_id,
                    "extractor_profile": "external-command-v1",
                    "prompt_version": EXTRACTOR_PROMPT_VERSION,
                    "cache_key": cache_key,
                    "cache_hit": cache_hit,
                    "latency_ms": latency_ms,
                    "generated_record_type": "dropped_entity",
                    "generated_record_id": audit.0,
                    "drop_reason": "destructive_target_was_not_asserted",
                    "source_event_ids": audit.1,
                    "leakage_fields_used": false,
                }));
            } else {
                retained_entities.push(entity);
                retained_entity_audits.push(audit);
            }
        }
        entity_inputs = retained_entities;
        entity_audits = retained_entity_audits;
    }

    let mut slot_alias_inputs = Vec::new();
    let mut slot_alias_audits = Vec::new();
    let existing_slot_ids = store
        .scan_slots(&scope_for_case(case), usize::MAX, case.question_time_ms)?
        .into_iter()
        .map(|slot| slot.slot_key)
        .collect::<HashSet<_>>();
    for (alias_index, alias) in slot_aliases.into_iter().enumerate() {
        let audit_base = json!({
            "benchmark": &case.benchmark,
            "case_id": &case.case_id,
            "extractor_profile": "external-command-v1",
            "prompt_version": EXTRACTOR_PROMPT_VERSION,
            "cache_key": cache_key,
            "cache_hit": cache_hit,
            "latency_ms": latency_ms,
            "external_record_id": alias.id,
            "source_event_ids": alias.source_event_ids,
            "leakage_fields_used": false,
        });
        let drop_alias = |reason: &str, mut row: Value| {
            row["generated_record_type"] = json!("dropped_slot_alias");
            row["drop_reason"] = json!(reason);
            row
        };
        if alias.source_event_ids.is_empty() {
            rows.push(drop_alias("empty_source_event_ids", audit_base));
            continue;
        }
        if first_unknown_event_id(ingest, &alias.source_event_ids).is_some() {
            rows.push(drop_alias("unknown_source_event_id", audit_base));
            continue;
        }
        if !has_state_bearing_source(case, &alias.source_event_ids) {
            rows.push(drop_alias("advisory_only_source", audit_base));
            continue;
        }
        let Some(source_claim_id) = alias
            .source_claim_id
            .as_ref()
            .and_then(|id| external_claim_ids.get(id))
            .cloned()
        else {
            rows.push(drop_alias("missing_source_claim", audit_base));
            continue;
        };
        let target_claim_id = alias
            .target_claim_id
            .as_ref()
            .and_then(|id| external_claim_ids.get(id))
            .cloned();
        let canonical_slot_id = alias.target_slot_id.clone();
        match (&target_claim_id, &canonical_slot_id) {
            (Some(_), Some(_)) => {
                rows.push(drop_alias("conflicting_target_bindings", audit_base));
                continue;
            }
            (None, None) => {
                rows.push(drop_alias("missing_target_slot", audit_base));
                continue;
            }
            (None, Some(slot_id)) if !existing_slot_ids.contains(slot_id) => {
                rows.push(drop_alias("unknown_target_slot", audit_base));
                continue;
            }
            _ => {}
        }
        let alias_id =
            extracted_record_id("slot_alias", request_hash, alias.id.as_deref(), alias_index);
        slot_alias_inputs.push(finch_memory::SlotAliasInput {
            id: Some(alias_id),
            scope: scope_for_case(case),
            visibility: Visibility::Private,
            policy_tags: Vec::new(),
            alias_subject: alias.alias_subject,
            alias_predicate: alias.alias_predicate,
            canonical_slot_id,
            target_claim_id,
            source_claim_ids: vec![source_claim_id],
            valid_from_ms: alias
                .valid_from_ms
                .or_else(|| source_event_time(case, &alias.source_event_ids)),
            valid_to_ms: alias.valid_to_ms,
        });
        slot_alias_audits.push(audit_base);
    }

    let claim_embeddings = claim_records
        .iter()
        .filter_map(|claim| {
            embeddings
                .and_then(|embeddings| embeddings.cached_embedding(&claim.claim_text))
                .map(|embedding| (claim.id.clone(), embedding))
        })
        .collect::<HashMap<_, _>>();
    let mutation = store.apply_state_mutation_batch_with_claim_embeddings(
        StateMutationBatch {
            scope: scope_for_case(case),
            transaction_time_ms: i64::try_from(now_ms()).unwrap_or(i64::MAX),
            propagation_seed: case.memory_stream_id.clone(),
            max_rule_hops: MAX_RULE_MATERIALIZATION_HOPS,
            claims: claim_records,
            entities: entity_inputs,
            rules: rule_inputs,
            slot_aliases: slot_alias_inputs,
            corrections: correction_records,
        },
        &claim_embeddings,
    )?;

    let stored_claim_slots = mutation
        .claims
        .iter()
        .map(|claim| {
            (
                claim.id.clone(),
                (claim.slot_id.clone(), claim.subject_entity_id.clone()),
            )
        })
        .collect::<HashMap<_, _>>();
    for row in &mut rows {
        if row.get("generated_record_type").and_then(Value::as_str) != Some("claim") {
            continue;
        }
        let Some((slot_id, subject_entity_id)) = row
            .get("generated_record_id")
            .and_then(Value::as_str)
            .and_then(|id| stored_claim_slots.get(id))
        else {
            continue;
        };
        row["slot_id"] = json!(slot_id);
        row["subject_entity_id"] = json!(subject_entity_id);
    }

    for (record, mut row) in mutation.slot_aliases.iter().zip(slot_alias_audits) {
        row["generated_record_type"] = json!("slot_alias");
        row["generated_record_id"] = json!(record.id);
        row["canonical_slot_id"] = json!(record.canonical_slot_id);
        rows.push(row);
    }

    for (record, (external_id, source_event_ids)) in mutation.entities.iter().zip(entity_audits) {
        rows.push(json!({
            "benchmark": &case.benchmark,
            "case_id": &case.case_id,
            "extractor_profile": "external-command-v1",
            "prompt_version": EXTRACTOR_PROMPT_VERSION,
            "cache_key": cache_key,
            "cache_hit": cache_hit,
            "latency_ms": latency_ms,
            "generated_record_type": "entity",
            "generated_record_id": record.id,
            "external_record_id": external_id,
            "source_event_ids": source_event_ids,
            "leakage_fields_used": false,
        }));
    }
    for (record, (external_id, source_event_ids)) in mutation.rules.iter().zip(rule_audits) {
        if let Some(external_id) = &external_id {
            external_rule_ids.insert(record.id.clone(), external_id.clone());
        }
        rows.push(json!({
            "benchmark": &case.benchmark,
            "case_id": &case.case_id,
            "extractor_profile": "external-command-v1",
            "prompt_version": EXTRACTOR_PROMPT_VERSION,
            "cache_key": cache_key,
            "cache_hit": cache_hit,
            "latency_ms": latency_ms,
            "generated_record_type": "rule",
            "generated_record_id": record.id,
            "external_record_id": external_id,
            "canonical_trigger_subject": record.trigger_subject_key,
            "canonical_trigger_predicate": record.trigger_predicate_key,
            "canonical_target_subject": record.target_subject_key,
            "canonical_target_predicate": record.target_predicate_key,
            "trigger_binding_status": record.trigger_binding_status,
            "target_binding_status": record.target_binding_status,
            "trigger_slot_id": record.trigger_slot_id,
            "target_slot_id": record.target_slot_id,
            "trigger_subject_entity_id": record.trigger_subject_entity_id,
            "target_subject_entity_id": record.target_subject_entity_id,
            "valid_from_ms": record.valid_from_ms,
            "source_event_ids": source_event_ids,
            "source_span_ids": record.source_span_ids,
            "leakage_fields_used": false,
        }));
    }
    for application in mutation.rule_applications {
        rows.push(json!({
            "benchmark": &case.benchmark,
            "case_id": &case.case_id,
            "extractor_profile": "external-command-v1",
            "prompt_version": EXTRACTOR_PROMPT_VERSION,
            "cache_key": cache_key,
            "cache_hit": cache_hit,
            "latency_ms": latency_ms,
            "generated_record_type": "derived_claim",
            "generated_record_id": application.claim.id,
            "rule_id": application.rule_id,
            "external_rule_id": external_rule_ids.get(&application.rule_id),
            "rule_hop": application.hop,
            "leakage_fields_used": false,
        }));
    }
    Ok(rows)
}
