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
    let ctx = ApplyContext {
        store,
        case,
        ingest,
        cache_key: &cache_key,
        cache_hit,
        latency_ms,
        request_hash,
    };
    let mut state = ApplyState::default();
    state.rows.extend(dropped_unbound_rules.into_iter().map(
        |(rule_id, source_event_ids, drop_reason)| {
            ctx.dropped_row(
                "dropped_rule",
                rule_id,
                json!({
                    "drop_reason": drop_reason,
                    "source_event_ids": source_event_ids,
                }),
            )
        },
    ));
    for (claim_index, claim) in parsed.claims.into_iter().enumerate() {
        apply_claim(&ctx, &mut state, claim_index, claim)?;
    }
    for entity in parsed.entities {
        apply_entity(&ctx, &mut state, entity)?;
    }
    for (rule_index, rule) in parsed.rules.into_iter().enumerate() {
        apply_rule(&ctx, &mut state, rule_index, rule)?;
    }
    for (correction_index, correction) in parsed.corrections.into_iter().enumerate() {
        apply_correction(&ctx, &mut state, correction_index, correction)?;
    }

    if !state.destructive_target_claim_ids.is_empty() {
        suppress_destructive_targets(&ctx, &mut state);
    }

    apply_slot_aliases(&ctx, &mut state, slot_aliases)?;
    commit_state(&ctx, state, embeddings)
}

struct ApplyContext<'a> {
    store: &'a MemoryStore,
    case: &'a BenchCase,
    ingest: &'a IngestCaseOutput,
    cache_key: &'a str,
    cache_hit: bool,
    latency_ms: u128,
    request_hash: u64,
}

#[derive(Default)]
struct ApplyState {
    rows: Vec<Value>,
    claim_records: Vec<finch_memory::ClaimRecord>,
    external_claim_ids: HashMap<String, String>,
    generated_rule_ids: HashSet<String>,
    generated_claim_ids: HashSet<String>,
    generated_correction_ids: HashMap<String, usize>,
    entity_inputs: Vec<EntityInput>,
    entity_audits: Vec<(Option<String>, Vec<String>)>,
    rule_inputs: Vec<finch_memory::RuleInput>,
    rule_audits: Vec<(Option<String>, Vec<String>)>,
    correction_records: Vec<finch_memory::CorrectionRecord>,
    destructive_target_claim_ids: HashSet<String>,
    slot_alias_inputs: Vec<finch_memory::SlotAliasInput>,
    slot_alias_audits: Vec<Value>,
}

enum SourceDrop<'a> {
    Empty,
    UnknownEvent(&'a str),
    AdvisoryOnly,
}

impl SourceDrop<'_> {
    fn reason(&self, empty_reason: &'static str) -> &'static str {
        match self {
            SourceDrop::Empty => empty_reason,
            SourceDrop::UnknownEvent(_) => "unknown_source_event_id",
            SourceDrop::AdvisoryOnly => "advisory_only_source",
        }
    }

    fn fields(&self, empty_reason: &'static str, source_event_ids: &[String]) -> Value {
        let reason = self.reason(empty_reason);
        match self {
            SourceDrop::Empty => json!({ "drop_reason": reason }),
            SourceDrop::UnknownEvent(event_id) => json!({
                "drop_reason": reason,
                "unknown_event_id": event_id,
            }),
            SourceDrop::AdvisoryOnly => json!({
                "drop_reason": reason,
                "source_event_ids": source_event_ids,
            }),
        }
    }
}

fn merge_fields(mut base: Value, extra: Value) -> Value {
    if let (Some(base_map), Value::Object(extra_map)) = (base.as_object_mut(), extra) {
        base_map.extend(extra_map);
    }
    base
}

impl ApplyContext<'_> {
    fn row(&self, fields: Value) -> Value {
        let header = json!({
            "benchmark": &self.case.benchmark,
            "case_id": &self.case.case_id,
            "extractor_profile": "external-command-v1",
            "prompt_version": EXTRACTOR_PROMPT_VERSION,
            "cache_key": self.cache_key,
            "cache_hit": self.cache_hit,
            "latency_ms": self.latency_ms,
            "leakage_fields_used": false,
        });
        merge_fields(header, fields)
    }

    fn dropped_row(&self, record_type: &str, record_id: impl Serialize, fields: Value) -> Value {
        let head = json!({
            "generated_record_type": record_type,
            "generated_record_id": record_id,
        });
        self.row(merge_fields(head, fields))
    }

    fn source_drop<'b>(&self, source_event_ids: &'b [String]) -> Option<SourceDrop<'b>> {
        if source_event_ids.is_empty() {
            return Some(SourceDrop::Empty);
        }
        if let Some(event_id) = first_unknown_event_id(self.ingest, source_event_ids) {
            return Some(SourceDrop::UnknownEvent(event_id));
        }
        if !has_state_bearing_source(self.case, source_event_ids) {
            return Some(SourceDrop::AdvisoryOnly);
        }
        None
    }
}

fn apply_claim(
    ctx: &ApplyContext,
    state: &mut ApplyState,
    claim_index: usize,
    claim: ExtractorClaim,
) -> ZResult<()> {
    if claim.activation.as_deref() == Some("conditional") {
        state.rows.push(ctx.dropped_row(
            "dropped_claim",
            &claim.id,
            json!({
                "external_record_id": claim.id,
                "drop_reason": "conditional_not_current",
                "source_event_ids": claim.source_event_ids,
            }),
        ));
        return Ok(());
    }
    if let Some(drop) = ctx.source_drop(&claim.source_event_ids) {
        let fields = drop.fields("empty_source_event_ids", &claim.source_event_ids);
        let fields = merge_fields(fields, json!({ "external_record_id": claim.id }));
        state
            .rows
            .push(ctx.dropped_row("dropped_claim", &claim.id, fields));
        return Ok(());
    }
    if claim.derived.unwrap_or(false) || !claim.source_rule_ids.is_empty() {
        state.rows.push(ctx.dropped_row(
            "dropped_claim",
            &claim.id,
            json!({
                "external_record_id": claim.id,
                "drop_reason": "derived_state_owned_by_core",
                "source_event_ids": claim.source_event_ids,
                "source_rule_ids": claim.source_rule_ids,
            }),
        ));
        return Ok(());
    }
    let (record_id, input) = manual_claim_input(ctx, &claim, claim_index)?;
    let mut record = finch_memory::create_manual_claim(input);

    record.slot_id = claim.slot_id.clone();
    if !state.generated_claim_ids.insert(record.id.clone()) {
        state.rows.push(ctx.dropped_row(
            "dropped_claim",
            &record.id,
            json!({
                "external_record_id": claim.id,
                "drop_reason": "duplicate_record_id",
                "source_event_ids": claim.source_event_ids,
            }),
        ));
        return Ok(());
    }
    if let Some(external_id) = &claim.id {
        state
            .external_claim_ids
            .insert(external_id.clone(), record_id);
    }
    state.claim_records.push(record.clone());
    state.rows.push(ctx.row(json!({
        "generated_record_type": "claim",
        "generated_record_id": record.id,
        "external_record_id": claim.id,
        "source_event_ids": claim.source_event_ids,
        "source_rule_ids": claim.source_rule_ids,
    })));
    Ok(())
}

fn manual_claim_input(
    ctx: &ApplyContext,
    claim: &ExtractorClaim,
    claim_index: usize,
) -> ZResult<(String, ManualClaimInput)> {
    let case = ctx.case;
    let source_span_ids = source_span_ids_for_events(ctx.ingest, &claim.source_event_ids)?;
    let source_episode_ids = claim
        .source_event_ids
        .iter()
        .map(|event_id| format!("ep_{}", safe_id(event_id)))
        .collect::<Vec<_>>();
    let claim_identity = claim.id.as_deref().unwrap_or(&claim.text);
    let record_id =
        extracted_record_id("claim", ctx.request_hash, Some(claim_identity), claim_index);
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
        cardinality: parse_slot_cardinality(claim.cardinality.as_deref())?,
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
    Ok((record_id, input))
}

fn apply_entity(
    ctx: &ApplyContext,
    state: &mut ApplyState,
    entity: ExtractorEntity,
) -> ZResult<()> {
    if let Some(drop) = ctx.source_drop(&entity.source_event_ids) {
        let fields = drop.fields("empty_source_event_ids", &entity.source_event_ids);
        state
            .rows
            .push(ctx.dropped_row("dropped_entity", &entity.id, fields));
        return Ok(());
    }
    let source_span_ids = source_span_ids_for_events(ctx.ingest, &entity.source_event_ids)?;
    let source_claim_ids = state
        .claim_records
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
        state.rows.push(ctx.dropped_row(
            "dropped_entity",
            &entity.id,
            json!({
                "drop_reason": "missing_source_claim",
                "source_event_ids": entity.source_event_ids,
            }),
        ));
        return Ok(());
    }
    state.entity_inputs.push(EntityInput {
        id: None,
        scope: scope_for_case(ctx.case),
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
    state
        .entity_audits
        .push((entity.id, entity.source_event_ids));
    Ok(())
}

fn apply_rule(
    ctx: &ApplyContext,
    state: &mut ApplyState,
    rule_index: usize,
    rule: ExtractorRule,
) -> ZResult<()> {
    if let Some(drop) = ctx.source_drop(&rule.source_event_ids) {
        let fields = drop.fields("missing_source_event_ids", &rule.source_event_ids);
        state
            .rows
            .push(ctx.dropped_row("dropped_rule", &rule.id, fields));
        return Ok(());
    }
    let rule_id = extracted_record_id("rule", ctx.request_hash, rule.id.as_deref(), rule_index);
    if !state.generated_rule_ids.insert(rule_id.clone()) {
        state.rows.push(ctx.dropped_row(
            "dropped_rule",
            &rule_id,
            json!({
                "drop_reason": "duplicate_rule_id",
                "source_event_ids": rule.source_event_ids,
            }),
        ));
        return Ok(());
    }
    state.rule_inputs.push(rule_input(ctx, &rule, rule_id)?);
    state.rule_audits.push((rule.id, rule.source_event_ids));
    Ok(())
}

fn rule_input(
    ctx: &ApplyContext,
    rule: &ExtractorRule,
    rule_id: String,
) -> ZResult<finch_memory::RuleInput> {
    let case = ctx.case;
    let source_span_ids = source_span_ids_for_events(ctx.ingest, &rule.source_event_ids)?;
    let source_episode_ids = rule
        .source_event_ids
        .iter()
        .map(|event_id| format!("ep_{}", safe_id(event_id)))
        .collect();
    let parsed_action = parse_rule_action(rule.action.as_deref().unwrap_or("derive_value"))?;
    let target_match = parse_rule_target_match(rule.target_match.as_deref())?;
    let activation = parse_rule_activation(rule.activation.as_deref(), parsed_action)?;
    Ok(finch_memory::RuleInput {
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
    })
}

fn apply_correction(
    ctx: &ApplyContext,
    state: &mut ApplyState,
    correction_index: usize,
    correction: ExtractorCorrection,
) -> ZResult<()> {
    if let Some(drop) = ctx.source_drop(&correction.source_event_ids) {
        let fields = drop.fields("empty_source_event_ids", &correction.source_event_ids);
        state
            .rows
            .push(ctx.dropped_row("dropped_correction", &correction.id, fields));
        return Ok(());
    }
    let operation = parse_correction_operation(&correction.operation)?;
    let incoming_target_ids = correction
        .target_ids
        .iter()
        .filter_map(|target_id| state.external_claim_ids.get(target_id).cloned())
        .collect::<Vec<_>>();
    let target_ids = incoming_target_ids.clone();
    let has_structured_target =
        correction.target_subject.is_some() && correction.target_predicate.is_some();
    if target_ids.is_empty() && correction.target_selector.is_none() && !has_structured_target {
        state.rows.push(ctx.dropped_row(
            "dropped_correction",
            &correction.id,
            json!({
                "drop_reason": "unresolved_target",
                "source_event_ids": correction.source_event_ids,
            }),
        ));
        return Ok(());
    }
    let mut record = correction_record(ctx, &correction, correction_index, operation, target_ids)?;
    if operation.requires_existing_claim_target() && record.target_type == "claim" {
        let Some(resolved) = resolve_claim_target(ctx, state, record, &correction) else {
            return Ok(());
        };
        record = resolved;

        if matches!(record.target_match, CorrectionTargetMatch::ClaimVersions)
            && !matches!(operation, CorrectionOperation::Restore)
        {
            state
                .destructive_target_claim_ids
                .extend(incoming_target_ids);
        }
    }
    if let Some(existing_index) = state.generated_correction_ids.get(&record.id).copied() {
        merge_duplicate_correction(ctx, state, existing_index, record, &correction);
        return Ok(());
    }
    state
        .generated_correction_ids
        .insert(record.id.clone(), state.correction_records.len());
    state.correction_records.push(record.clone());
    state.rows.push(ctx.row(json!({
        "generated_record_type": "correction",
        "generated_record_id": record.id,
        "target_type": correction.target_type,
        "operation": correction.operation,
    })));
    Ok(())
}

fn correction_record(
    ctx: &ApplyContext,
    correction: &ExtractorCorrection,
    correction_index: usize,
    operation: CorrectionOperation,
    target_ids: Vec<String>,
) -> ZResult<finch_memory::CorrectionRecord> {
    let has_structured_target =
        correction.target_subject.is_some() && correction.target_predicate.is_some();
    let source_span_ids = source_span_ids_for_events(ctx.ingest, &correction.source_event_ids)?;
    let effective_at_ms = correction
        .effective_at_ms
        .or_else(|| source_event_time(ctx.case, &correction.source_event_ids));
    let input = CorrectionInput {
        id: Some(extracted_record_id(
            "correction",
            ctx.request_hash,
            correction.id.as_deref(),
            correction_index,
        )),
        scope: scope_for_case(ctx.case),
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
                "extractor_cache_key": ctx.cache_key,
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
    Ok(record)
}

fn resolve_claim_target(
    ctx: &ApplyContext,
    state: &mut ApplyState,
    record: finch_memory::CorrectionRecord,
    correction: &ExtractorCorrection,
) -> Option<finch_memory::CorrectionRecord> {
    match ctx
        .store
        .resolve_correction_target_with_pending_claims(&record, &state.claim_records)
    {
        Ok(record) => Some(record),
        Err(_) => {
            state.rows.push(ctx.dropped_row(
                "dropped_correction",
                &record.id,
                json!({
                    "drop_reason": "unresolved_existing_target",
                    "source_event_ids": correction.source_event_ids,
                }),
            ));
            None
        }
    }
}

fn merge_duplicate_correction(
    ctx: &ApplyContext,
    state: &mut ApplyState,
    existing_index: usize,
    record: finch_memory::CorrectionRecord,
    correction: &ExtractorCorrection,
) {
    let existing: &mut finch_memory::CorrectionRecord =
        &mut state.correction_records[existing_index];
    if !corrections_share_semantics(existing, &record) {
        state.rows.push(ctx.dropped_row(
            "dropped_correction",
            &record.id,
            json!({
                "drop_reason": "conflicting_duplicate_record_id",
                "source_event_ids": correction.source_event_ids,
            }),
        ));
        return;
    }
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
    state.rows.push(ctx.row(json!({
        "generated_record_type": "merged_correction",
        "generated_record_id": existing.id,
        "source_event_ids": correction.source_event_ids,
    })));
}

fn suppress_destructive_targets(ctx: &ApplyContext, state: &mut ApplyState) {
    let destructive_target_claim_ids = &state.destructive_target_claim_ids;
    state
        .claim_records
        .retain(|claim| !destructive_target_claim_ids.contains(&claim.id));
    state
        .external_claim_ids
        .retain(|_, claim_id| !destructive_target_claim_ids.contains(claim_id));
    for row in &mut state.rows {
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
    retain_asserted_entities(ctx, state);
}

fn retain_asserted_entities(ctx: &ApplyContext, state: &mut ApplyState) {
    let retained_claim_ids = state
        .claim_records
        .iter()
        .map(|claim| claim.id.as_str())
        .collect::<HashSet<_>>();
    let entity_inputs = std::mem::take(&mut state.entity_inputs);
    let entity_audits = std::mem::take(&mut state.entity_audits);
    for (mut entity, audit) in entity_inputs.into_iter().zip(entity_audits) {
        entity
            .source_claim_ids
            .retain(|claim_id| retained_claim_ids.contains(claim_id.as_str()));
        if entity.source_claim_ids.is_empty() {
            state.rows.push(ctx.dropped_row(
                "dropped_entity",
                audit.0,
                json!({
                    "drop_reason": "destructive_target_was_not_asserted",
                    "source_event_ids": audit.1,
                }),
            ));
        } else {
            state.entity_inputs.push(entity);
            state.entity_audits.push(audit);
        }
    }
}

fn apply_slot_aliases(
    ctx: &ApplyContext,
    state: &mut ApplyState,
    slot_aliases: Vec<ExtractorSlotAlias>,
) -> ZResult<()> {
    let existing_slot_ids = ctx
        .store
        .scan_slots(
            &scope_for_case(ctx.case),
            usize::MAX,
            ctx.case.question_time_ms,
        )?
        .into_iter()
        .map(|slot| slot.slot_key)
        .collect::<HashSet<_>>();
    for (alias_index, alias) in slot_aliases.into_iter().enumerate() {
        let mut audit_base = ctx.row(json!({
            "external_record_id": alias.id,
            "source_event_ids": alias.source_event_ids,
        }));
        let alias_input = slot_alias_input(
            ctx,
            &state.external_claim_ids,
            &existing_slot_ids,
            alias_index,
            alias,
        );
        match alias_input {
            Ok(input) => {
                state.slot_alias_inputs.push(input);
                state.slot_alias_audits.push(audit_base);
            }
            Err(reason) => {
                audit_base["generated_record_type"] = json!("dropped_slot_alias");
                audit_base["drop_reason"] = json!(reason);
                state.rows.push(audit_base);
            }
        }
    }
    Ok(())
}

fn slot_alias_input(
    ctx: &ApplyContext,
    external_claim_ids: &HashMap<String, String>,
    existing_slot_ids: &HashSet<String>,
    alias_index: usize,
    alias: ExtractorSlotAlias,
) -> Result<finch_memory::SlotAliasInput, &'static str> {
    if let Some(drop) = ctx.source_drop(&alias.source_event_ids) {
        return Err(drop.reason("empty_source_event_ids"));
    }
    let Some(source_claim_id) = alias
        .source_claim_id
        .as_ref()
        .and_then(|id| external_claim_ids.get(id))
        .cloned()
    else {
        return Err("missing_source_claim");
    };
    let target_claim_id = alias
        .target_claim_id
        .as_ref()
        .and_then(|id| external_claim_ids.get(id))
        .cloned();
    let canonical_slot_id = alias.target_slot_id.clone();
    match (&target_claim_id, &canonical_slot_id) {
        (Some(_), Some(_)) => return Err("conflicting_target_bindings"),
        (None, None) => return Err("missing_target_slot"),
        (None, Some(slot_id)) if !existing_slot_ids.contains(slot_id) => {
            return Err("unknown_target_slot")
        }
        _ => {}
    }
    let alias_id = extracted_record_id(
        "slot_alias",
        ctx.request_hash,
        alias.id.as_deref(),
        alias_index,
    );
    Ok(finch_memory::SlotAliasInput {
        id: Some(alias_id),
        scope: scope_for_case(ctx.case),
        visibility: Visibility::Private,
        policy_tags: Vec::new(),
        alias_subject: alias.alias_subject,
        alias_predicate: alias.alias_predicate,
        canonical_slot_id,
        target_claim_id,
        source_claim_ids: vec![source_claim_id],
        valid_from_ms: alias
            .valid_from_ms
            .or_else(|| source_event_time(ctx.case, &alias.source_event_ids)),
        valid_to_ms: alias.valid_to_ms,
    })
}

fn commit_state(
    ctx: &ApplyContext,
    state: ApplyState,
    embeddings: Option<&EmbeddingLookup>,
) -> ZResult<Vec<Value>> {
    let ApplyState {
        mut rows,
        claim_records,
        entity_inputs,
        entity_audits,
        rule_inputs,
        rule_audits,
        correction_records,
        slot_alias_inputs,
        slot_alias_audits,
        ..
    } = state;
    let case = ctx.case;
    let claim_embeddings = claim_records
        .iter()
        .filter_map(|claim| {
            embeddings
                .and_then(|embeddings| embeddings.cached_embedding(&claim.claim_text))
                .map(|embedding| (claim.id.clone(), embedding))
        })
        .collect::<std::collections::BTreeMap<_, _>>();
    let mutation = ctx.store.apply_state_mutation_batch_with_claim_embeddings(
        StateMutationBatch {
            extraction_job: None,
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
        claim_embeddings,
    )?;

    annotate_claim_slots(&mut rows, &mutation.claims);

    for (record, mut row) in mutation.slot_aliases.iter().zip(slot_alias_audits) {
        row["generated_record_type"] = json!("slot_alias");
        row["generated_record_id"] = json!(record.id);
        row["canonical_slot_id"] = json!(record.canonical_slot_id);
        rows.push(row);
    }

    for (record, (external_id, source_event_ids)) in mutation.entities.iter().zip(entity_audits) {
        rows.push(ctx.row(json!({
            "generated_record_type": "entity",
            "generated_record_id": record.id,
            "external_record_id": external_id,
            "source_event_ids": source_event_ids,
        })));
    }
    let external_rule_ids = push_rule_rows(ctx, &mut rows, &mutation.rules, rule_audits);
    for application in mutation.rule_applications {
        rows.push(ctx.row(json!({
            "generated_record_type": "derived_claim",
            "generated_record_id": application.claim.id,
            "rule_id": application.rule_id,
            "external_rule_id": external_rule_ids.get(&application.rule_id),
            "rule_hop": application.hop,
        })));
    }
    Ok(rows)
}

fn annotate_claim_slots(rows: &mut [Value], claims: &[finch_memory::ClaimRecord]) {
    let stored_claim_slots = claims
        .iter()
        .map(|claim| {
            (
                claim.id.clone(),
                (claim.slot_id.clone(), claim.subject_entity_id.clone()),
            )
        })
        .collect::<HashMap<_, _>>();
    for row in rows {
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
}

fn push_rule_rows(
    ctx: &ApplyContext,
    rows: &mut Vec<Value>,
    rules: &[finch_memory::RuleRecord],
    rule_audits: Vec<(Option<String>, Vec<String>)>,
) -> HashMap<String, String> {
    let mut external_rule_ids = HashMap::<String, String>::new();
    for (record, (external_id, source_event_ids)) in rules.iter().zip(rule_audits) {
        if let Some(external_id) = &external_id {
            external_rule_ids.insert(record.id.clone(), external_id.clone());
        }
        rows.push(ctx.row(json!({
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
        })));
    }
    external_rule_ids
}
