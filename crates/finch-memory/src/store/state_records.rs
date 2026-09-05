use super::*;

pub(super) fn state_records_from_claims(
    scope: &MemoryScope,
    claims: &[ClaimRecord],
    rule_ids_by_claim: &HashMap<MemoryId, Vec<MemoryId>>,
    projected_at_ms: i64,
) -> Vec<StateRecord> {
    let mut set_states = project_set_states(scope, claims);
    let scalar_claims = current_scalar_lifecycle_claims(claims);
    reconcile_set_states_with_slot_lifecycle(&scalar_claims, &mut set_states);
    let mut records = set_states
        .into_iter()
        .map(|state| state_record_from_set_state(state, projected_at_ms))
        .collect::<Vec<_>>();
    records.extend(
        scalar_claims
            .iter()
            .filter(|claim| !is_projectable_set_member(claim))
            .map(|claim| state_record_from_claim(claim, rule_ids_by_claim, projected_at_ms)),
    );
    records
}

pub(super) fn current_scalar_lifecycle_claims(claims: &[ClaimRecord]) -> Vec<ClaimRecord> {
    let mut by_slot = HashMap::<String, ClaimRecord>::new();
    for claim in claims {
        if is_projectable_set_member(claim) {
            continue;
        }
        let key = claim_facet_lifecycle_key(claim);
        by_slot
            .entry(key)
            .and_modify(|current| {
                if claim_is_newer(claim, current) {
                    *current = claim.clone();
                }
            })
            .or_insert_with(|| claim.clone());
    }
    let mut current = by_slot.into_values().collect::<Vec<_>>();
    current.sort_by(|a, b| {
        claim_facet_lifecycle_key(a)
            .cmp(&claim_facet_lifecycle_key(b))
            .then_with(|| a.id.cmp(&b.id))
    });
    current
}

pub(super) fn slot_records_from_projection(
    scope: &MemoryScope,
    claims: &[ClaimRecord],
    rules: &[RuleRecord],
    applications: &[ResolvedRuleApplication],
    projected_at_ms: i64,
    _valid_at_ms: Option<i64>,
) -> Vec<CanonicalSlotRecord> {
    let mut by_id = BTreeMap::<MemoryId, CanonicalSlotRecord>::new();
    for claim in claims {
        let Some(slot) = claim_slot(claim) else {
            continue;
        };
        let id = claim.slot_id.clone().unwrap_or_else(|| {
            canonical_slot_id(
                claim.subject_entity_id.as_deref(),
                &slot.subject_key,
                &slot.predicate_key,
            )
        });
        let record = by_id
            .entry(id.clone())
            .or_insert_with(|| CanonicalSlotRecord {
                id: id.clone(),
                slot_key: id,
                scope: scope.clone(),
                status: MemoryStatus::Active,
                visibility: claim.visibility,
                policy_tags: claim.policy_tags.clone(),
                subject_key: slot.subject_key.clone(),
                predicate_key: slot.predicate_key.clone(),
                subject_entity_id: claim.subject_entity_id.clone(),
                subject: claim.subject.clone(),
                predicate: claim.predicate.clone(),
                source_claim_ids: Vec::new(),
                source_rule_ids: Vec::new(),
                source_entity_ids: claim.subject_entity_id.iter().cloned().collect(),
                observed_at_ms: claim.observed_at_ms,
                valid_from_ms: None,
                valid_to_ms: None,
                projected_at_ms,
                recorded_at_ms: projected_at_ms,
                superseded_at_ms: None,
            });
        record.source_claim_ids.push(claim.id.clone());
        record.observed_at_ms = record.observed_at_ms.min(claim.observed_at_ms);
    }
    for rule in rules {
        for (slot_id, subject_key, predicate_key, subject_entity_id, subject, predicate) in [
            (
                rule.trigger_slot_id.as_ref(),
                &rule.trigger_subject_key,
                &rule.trigger_predicate_key,
                rule.trigger_subject_entity_id.as_ref(),
                rule.trigger_subject.as_ref(),
                rule.trigger_predicate.as_ref(),
            ),
            (
                rule.target_slot_id.as_ref(),
                &rule.target_subject_key,
                &rule.target_predicate_key,
                rule.target_subject_entity_id.as_ref(),
                rule.target_subject.as_ref(),
                rule.target_predicate.as_ref(),
            ),
        ] {
            let Some(slot_id) = slot_id else {
                continue;
            };
            let observed_at_ms = rule.valid_from_ms.unwrap_or(projected_at_ms);
            let record = by_id
                .entry(slot_id.clone())
                .or_insert_with(|| CanonicalSlotRecord {
                    id: slot_id.clone(),
                    slot_key: slot_id.clone(),
                    scope: scope.clone(),
                    status: MemoryStatus::Active,
                    visibility: rule.visibility,
                    policy_tags: rule.policy_tags.clone(),
                    subject_key: subject_key.clone(),
                    predicate_key: predicate_key.clone(),
                    subject_entity_id: subject_entity_id.cloned(),
                    subject: subject.cloned(),
                    predicate: predicate.cloned(),
                    source_claim_ids: Vec::new(),
                    source_rule_ids: Vec::new(),
                    source_entity_ids: subject_entity_id.cloned().into_iter().collect(),
                    observed_at_ms,
                    valid_from_ms: None,
                    valid_to_ms: None,
                    projected_at_ms,
                    recorded_at_ms: projected_at_ms,
                    superseded_at_ms: None,
                });
            record.source_rule_ids.push(rule.id.clone());
            record.observed_at_ms = record.observed_at_ms.min(observed_at_ms);
        }
    }
    for application in applications {
        let Some(slot) = claim_slot(&application.claim) else {
            continue;
        };
        let slot_id = application.claim.slot_id.clone().unwrap_or_else(|| {
            canonical_slot_id(
                application.claim.subject_entity_id.as_deref(),
                &slot.subject_key,
                &slot.predicate_key,
            )
        });
        if let Some(record) = by_id.get_mut(&slot_id) {
            record.source_rule_ids.push(application.rule_id.clone());
        }
    }
    for record in by_id.values_mut() {
        record.source_claim_ids.sort();
        record.source_claim_ids.dedup();
        record.source_rule_ids.sort();
        record.source_rule_ids.dedup();
        record.source_entity_ids.sort();
        record.source_entity_ids.dedup();
    }
    by_id.into_values().collect()
}

pub(super) fn merge_slot_identity_records(
    records: &mut Vec<CanonicalSlotRecord>,
    existing: Vec<CanonicalSlotRecord>,
) {
    let mut by_slot = records
        .drain(..)
        .map(|record| (record.slot_key.clone(), record))
        .collect::<BTreeMap<_, _>>();
    for mut prior in existing {
        prior.id = prior.slot_key.clone();
        prior.status = MemoryStatus::Active;
        prior.valid_from_ms = None;
        prior.valid_to_ms = None;
        prior.superseded_at_ms = None;
        match by_slot.get_mut(&prior.slot_key) {
            Some(current) => {
                current
                    .source_claim_ids
                    .extend(prior.source_claim_ids.into_iter());
                current
                    .source_rule_ids
                    .extend(prior.source_rule_ids.into_iter());
                current
                    .source_entity_ids
                    .extend(prior.source_entity_ids.into_iter());
                current.observed_at_ms = current.observed_at_ms.min(prior.observed_at_ms);
                current.recorded_at_ms = current.recorded_at_ms.min(prior.recorded_at_ms);
                current.subject_entity_id = current
                    .subject_entity_id
                    .clone()
                    .or(prior.subject_entity_id);
                current.subject = current.subject.clone().or(prior.subject);
                current.predicate = current.predicate.clone().or(prior.predicate);
            }
            None => {
                by_slot.insert(prior.slot_key.clone(), prior);
            }
        }
    }
    for record in by_slot.values_mut() {
        record.id = record.slot_key.clone();
        record.status = MemoryStatus::Active;
        record.valid_from_ms = None;
        record.valid_to_ms = None;
        record.superseded_at_ms = None;
        record.source_claim_ids.sort();
        record.source_claim_ids.dedup();
        record.source_rule_ids.sort();
        record.source_rule_ids.dedup();
        record.source_entity_ids.sort();
        record.source_entity_ids.dedup();
    }
    *records = by_slot.into_values().collect();
}

pub(super) fn prepare_slot_identity_revisions(
    records: &mut [CanonicalSlotRecord],
    transaction_time_ms: i64,
) {
    for record in records {
        record.id = versioned_projection_id(
            &record.slot_key,
            transaction_time_ms,
            &[
                &record.source_claim_ids.join("\u{0}"),
                &record.source_rule_ids.join("\u{0}"),
                &record.source_entity_ids.join("\u{0}"),
            ],
        );
        record.projected_at_ms = transaction_time_ms;
        record.recorded_at_ms = transaction_time_ms;
        record.superseded_at_ms = None;
    }
}

pub(super) fn state_record_from_claim(
    claim: &ClaimRecord,
    rule_ids_by_claim: &HashMap<MemoryId, Vec<MemoryId>>,
    projected_at_ms: i64,
) -> StateRecord {
    let state_kind = claim_state_record_kind(claim);
    let state_key = scalar_state_record_id(claim, state_kind);
    let hides_value = matches!(
        state_kind,
        StateRecordKind::Tombstone | StateRecordKind::Unsupported
    );
    let state_text = if hides_value {
        serde_json::json!({
            "subject": &claim.subject,
            "predicate": &claim.predicate,
            "support_state": match state_kind {
                StateRecordKind::Tombstone => "deleted",
                _ => "unsupported",
            },
        })
        .to_string()
    } else {
        claim.claim_text.clone()
    };
    StateRecord {
        id: state_key.clone(),
        state_key,
        scope: claim.scope.clone(),
        status: MemoryStatus::Active,
        visibility: claim.visibility,
        policy_tags: claim.policy_tags.clone(),
        state_kind,
        claim_kind: claim.claim_kind,
        subject: claim.subject.clone(),
        predicate: claim.predicate.clone(),
        object_value: (!hides_value).then(|| claim.object_value.clone()).flatten(),
        subject_entity_id: claim.subject_entity_id.clone(),
        slot_id: claim.slot_id.clone(),
        slot_facet: claim.slot_facet.clone(),
        state_text,
        members: Vec::new(),
        claim_ids: vec![claim.id.clone()],
        correction_ids: claim.correction_ids.clone(),
        rule_ids: rule_ids_by_claim
            .get(&claim.id)
            .cloned()
            .unwrap_or_default(),
        source_span_ids: claim.source_span_ids.clone(),
        source_episode_ids: claim.source_episode_ids.clone(),
        source_sequence_no: claim.source_sequence_no,
        observed_at_ms: claim.observed_at_ms,
        valid_from_ms: claim.valid_from_ms.or(Some(claim.observed_at_ms)),
        valid_to_ms: claim.valid_to_ms,
        projected_at_ms,
        recorded_at_ms: projected_at_ms,
        superseded_at_ms: None,
    }
}

pub(super) fn state_record_from_set_state(
    state: SetStateRecord,
    projected_at_ms: i64,
) -> StateRecord {
    let slot_key = state.slot_id.clone().unwrap_or_else(|| {
        let subject_key = canonical_slot_part(state.subject.as_deref().unwrap_or_default());
        let predicate_key = canonical_slot_part(state.predicate.as_deref().unwrap_or_default());
        canonical_slot_id(
            state.subject_entity_id.as_deref(),
            &subject_key,
            &predicate_key,
        )
    });
    let slot_hash =
        stable_hash_hex(&[&slot_key, &set_claim_kind_key(state.claim_kind).to_string()]);
    let state_key = format!("state_set_{slot_hash}");
    let state_text = serde_json::json!({
        "subject": &state.subject,
        "predicate": &state.predicate,
        "members": &state.members,
    })
    .to_string();
    StateRecord {
        id: state_key.clone(),
        state_key,
        scope: state.scope,
        status: MemoryStatus::Active,
        visibility: Visibility::Private,
        policy_tags: Vec::new(),
        state_kind: StateRecordKind::Set,
        claim_kind: state.claim_kind,
        subject: state.subject,
        predicate: state.predicate,
        object_value: None,
        subject_entity_id: state.subject_entity_id,
        slot_id: state.slot_id,
        slot_facet: None,
        state_text,
        members: state.members,
        claim_ids: state.claim_ids,
        correction_ids: Vec::new(),
        rule_ids: Vec::new(),
        source_span_ids: state.source_span_ids,
        source_episode_ids: state.source_episode_ids,
        source_sequence_no: None,
        observed_at_ms: state.observed_at_ms,
        valid_from_ms: state.valid_from_ms,
        valid_to_ms: state.valid_to_ms,
        projected_at_ms,
        recorded_at_ms: projected_at_ms,
        superseded_at_ms: None,
    }
}

pub(super) fn claim_state_record_kind(claim: &ClaimRecord) -> StateRecordKind {
    if matches!(
        claim.status,
        MemoryStatus::Retracted | MemoryStatus::Tombstoned | MemoryStatus::Redacted
    ) {
        return StateRecordKind::Tombstone;
    }
    if !matches!(claim.status, MemoryStatus::Active)
        || matches!(
            claim.polarity,
            ClaimPolarity::Uncertain | ClaimPolarity::Negative
        )
    {
        return StateRecordKind::Unsupported;
    }
    if !crate::is_direct_state_claim(claim) {
        return StateRecordKind::Derived;
    }
    if matches!(claim.claim_kind, ClaimKind::Constraint) {
        return StateRecordKind::Rule;
    }
    StateRecordKind::Current
}

pub(super) fn scalar_state_record_id(claim: &ClaimRecord, state_kind: StateRecordKind) -> MemoryId {
    let slot_key = claim.slot_id.clone().unwrap_or_else(|| {
        let subject_key = canonical_slot_part(claim.subject.as_deref().unwrap_or_default());
        let predicate_key = canonical_slot_part(claim.predicate.as_deref().unwrap_or_default());
        canonical_slot_id(
            claim.subject_entity_id.as_deref(),
            &subject_key,
            &predicate_key,
        )
    });
    let slot_hash = match claim.slot_facet.as_deref() {
        Some(facet) => stable_hash_hex(&[&slot_key, state_kind.as_str(), facet]),
        None => stable_hash_hex(&[&slot_key, state_kind.as_str()]),
    };
    match state_kind {
        StateRecordKind::Tombstone => format!("state_tombstone_{}", stable_hash_hex(&[&claim.id])),
        StateRecordKind::Unsupported => format!("state_unsupported_{slot_hash}"),
        StateRecordKind::Derived => format!("state_derived_{slot_hash}"),
        StateRecordKind::Rule => format!("state_rule_{slot_hash}"),
        StateRecordKind::Current | StateRecordKind::Set => format!("state_current_{slot_hash}"),
    }
}

pub(super) fn dependency_trace_id(
    rule_id: &str,
    trigger_claim_id: &str,
    derived_claim_id: &str,
) -> MemoryId {
    format!(
        "dependency_trace_{}",
        stable_hash_hex(&[rule_id, trigger_claim_id, derived_claim_id])
    )
}

pub(super) fn dependency_trace_from_application(
    scope: &MemoryScope,
    application: &ResolvedRuleApplication,
    projected_at_ms: i64,
) -> DependencyTraceRecord {
    let claim = &application.claim;
    DependencyTraceRecord {
        id: application.trace_id.clone(),
        trace_key: application.trace_id.clone(),
        scope: scope.clone(),
        status: MemoryStatus::Active,
        visibility: claim.visibility,
        policy_tags: claim.policy_tags.clone(),
        rule_id: application.rule_id.clone(),
        trigger_claim_id: application.trigger_claim_id.clone(),
        prior_trigger_claim_id: application.prior_trigger_claim_id.clone(),
        derived_claim_id: claim.id.clone(),
        target_subject_key: application.target_subject_key.clone(),
        target_predicate_key: application.target_predicate_key.clone(),
        target_subject_entity_id: claim.subject_entity_id.clone(),
        target_slot_id: claim.slot_id.clone(),
        target_subject: claim.subject.clone(),
        target_predicate: claim.predicate.clone(),
        state_kind: claim_state_record_kind(claim),
        hop: application.hop,
        parent_trace_ids: application.parent_trace_ids.clone(),
        source_span_ids: claim.source_span_ids.clone(),
        source_episode_ids: claim.source_episode_ids.clone(),
        observed_at_ms: claim.observed_at_ms,
        valid_from_ms: claim.valid_from_ms,
        valid_to_ms: claim.valid_to_ms,
        projected_at_ms,
        recorded_at_ms: projected_at_ms,
        superseded_at_ms: None,
    }
}

pub(super) fn state_record_priority(kind: StateRecordKind) -> u8 {
    match kind {
        StateRecordKind::Tombstone => 0,
        StateRecordKind::Unsupported => 1,
        StateRecordKind::Derived => 2,
        StateRecordKind::Current => 3,
        StateRecordKind::Set => 4,
        StateRecordKind::Rule => 5,
    }
}

pub(super) fn transaction_visible_at(
    recorded_at_ms: i64,
    superseded_at_ms: Option<i64>,
    transaction_at_ms: Option<i64>,
) -> bool {
    match transaction_at_ms {
        Some(at) => recorded_at_ms <= at && superseded_at_ms.map_or(true, |to| at < to),
        None => superseded_at_ms.is_none(),
    }
}

pub(super) fn state_record_valid_at(record: &StateRecord, valid_at_ms: Option<i64>) -> bool {
    match valid_at_ms {
        Some(at) => {
            record.valid_from_ms.map_or(true, |from| from <= at)
                && record.valid_to_ms.map_or(true, |to| at < to)
        }
        None => record.valid_to_ms.is_none(),
    }
}

pub(super) fn state_record_sets_semantically_equal(
    left: &[StateRecord],
    right: &[StateRecord],
) -> bool {
    if left.len() != right.len() {
        return false;
    }
    left.iter().all(|record| {
        right
            .iter()
            .any(|existing| state_records_semantically_equal(record, existing))
    })
}

pub(super) fn state_records_semantically_equal(left: &StateRecord, right: &StateRecord) -> bool {
    left.state_key == right.state_key
        && left.status == right.status
        && left.state_kind == right.state_kind
        && left.claim_kind == right.claim_kind
        && left.subject == right.subject
        && left.predicate == right.predicate
        && left.object_value == right.object_value
        && left.subject_entity_id == right.subject_entity_id
        && left.slot_id == right.slot_id
        && left.slot_facet == right.slot_facet
        && left.members == right.members
        && left.claim_ids == right.claim_ids
        && left.rule_ids == right.rule_ids
        && left.source_span_ids == right.source_span_ids
        && left.source_episode_ids == right.source_episode_ids
        && left.observed_at_ms == right.observed_at_ms
        && left.valid_from_ms == right.valid_from_ms
        && left.valid_to_ms == right.valid_to_ms
}

pub(super) fn versioned_projection_id(
    key: &str,
    transaction_time_ms: i64,
    parts: &[&str],
) -> MemoryId {
    let mut hash_parts = Vec::with_capacity(parts.len() + 2);
    let transaction = transaction_time_ms.to_string();
    hash_parts.push(key);
    hash_parts.push(transaction.as_str());
    hash_parts.extend_from_slice(parts);
    format!("{}_v_{}", key, stable_hash_hex(&hash_parts))
}

pub(super) fn system_time_ms() -> i64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|duration| duration.as_millis().min(i64::MAX as u128) as i64)
        .unwrap_or(0)
}

pub(super) fn merge_trace_rule_ids(records: &mut [StateRecord], traces: &[DependencyTraceRecord]) {
    if records.is_empty() || traces.is_empty() {
        return;
    }
    let mut rule_ids_by_claim = HashMap::<MemoryId, Vec<MemoryId>>::new();
    for trace in traces {
        rule_ids_by_claim
            .entry(trace.derived_claim_id.clone())
            .or_default()
            .push(trace.rule_id.clone());
    }
    for record in records {
        for claim_id in &record.claim_ids {
            if let Some(rule_ids) = rule_ids_by_claim.get(claim_id) {
                record.rule_ids.extend(rule_ids.iter().cloned());
            }
        }
        record.rule_ids.sort();
        record.rule_ids.dedup();
    }
}

pub(super) fn state_record_visible_at(
    record: &StateRecord,
    scope: &MemoryScope,
    temporal: BiTemporalQuery,
) -> bool {
    record.scope.matches_filter(scope)
        && transaction_visible_at(
            record.recorded_at_ms,
            record.superseded_at_ms,
            temporal.transaction_at_ms,
        )
        && temporal.valid_at_ms.is_none_or(|at| {
            record.valid_from_ms.is_none_or(|from| from <= at)
                && record.valid_to_ms.is_none_or(|to| at < to)
        })
        && (temporal.valid_at_ms.is_some() || record.valid_to_ms.is_none())
}

pub(super) fn select_state_records(
    records: Vec<StateRecord>,
    query_text: &str,
    evidence_hits: &[SpanSearchHit],
    entities: &[EntityRecord],
    preferred_slot_ids: &HashSet<MemoryId>,
    evidence_slot_ids: &HashSet<MemoryId>,
    limit: usize,
) -> Vec<StateRecord> {
    if limit == 0 {
        return Vec::new();
    }
    let assessments = assess_state_records(
        &records,
        query_text,
        evidence_hits,
        entities,
        preferred_slot_ids,
        evidence_slot_ids,
    );
    let mut scored = records
        .into_iter()
        .map(|record| {
            let score = assessments
                .get(&record.id)
                .map_or(0, |assessment| assessment.score);
            (score, record)
        })
        .collect::<Vec<_>>();
    scored.sort_by(|(a_score, a), (b_score, b)| {
        b_score
            .cmp(a_score)
            .then_with(|| {
                state_record_priority(a.state_kind).cmp(&state_record_priority(b.state_kind))
            })
            .then_with(|| b.observed_at_ms.cmp(&a.observed_at_ms))
            .then_with(|| a.id.cmp(&b.id))
    });
    scored
        .into_iter()
        .filter(|(score, _)| *score > 0)
        .map(|(_, record)| record)
        .take(limit)
        .collect()
}

#[derive(Debug, Clone)]
pub(super) struct StateSelectionAssessment {
    pub signals: StateSelectionSignals,
    pub score: u8,
}

pub(super) fn mentioned_entity_ids(
    query_text: &str,
    entities: &[EntityRecord],
) -> HashSet<MemoryId> {
    let normalized_query = canonical_slot_part(query_text);
    entities
        .iter()
        .filter(|entity| {
            std::iter::once(entity.canonical_name.as_str())
                .chain(entity.aliases.iter().map(String::as_str))
                .any(|alias| normalized_phrase_present(&normalized_query, alias))
        })
        .map(|entity| entity.id.clone())
        .collect()
}

pub(super) fn assess_state_records(
    records: &[StateRecord],
    query_text: &str,
    evidence_hits: &[SpanSearchHit],
    entities: &[EntityRecord],
    preferred_slot_ids: &HashSet<MemoryId>,
    evidence_slot_ids: &HashSet<MemoryId>,
) -> HashMap<MemoryId, StateSelectionAssessment> {
    let evidence_span_ids = evidence_hits
        .iter()
        .map(|hit| hit.span.id.as_str())
        .collect::<HashSet<_>>();
    let normalized_query = canonical_slot_part(query_text);
    let mentioned_entity_ids = mentioned_entity_ids(query_text, entities);
    let evidence_subjects = records
        .iter()
        .filter(|record| {
            record
                .source_span_ids
                .iter()
                .any(|span_id| evidence_span_ids.contains(span_id.as_str()))
        })
        .filter_map(|record| {
            record
                .subject_entity_id
                .clone()
                .or_else(|| record.subject.as_deref().map(canonical_slot_part))
        })
        .collect::<HashSet<_>>();
    records
        .iter()
        .map(|record| {
            let evidence_match = record
                .source_span_ids
                .iter()
                .any(|span_id| evidence_span_ids.contains(span_id.as_str()));
            let entity_match = record
                .subject_entity_id
                .as_ref()
                .is_some_and(|entity_id| mentioned_entity_ids.contains(entity_id));
            let subject_match = record
                .subject
                .as_deref()
                .is_some_and(|subject| normalized_phrase_present(&normalized_query, subject));
            let predicate_match = record
                .predicate
                .as_deref()
                .is_some_and(|predicate| normalized_phrase_present(&normalized_query, predicate));
            let subject_key = record
                .subject_entity_id
                .clone()
                .or_else(|| record.subject.as_deref().map(canonical_slot_part));
            let linked_subject = subject_key
                .as_ref()
                .is_some_and(|subject| evidence_subjects.contains(subject));
            let anchored_slot_match =
                predicate_match && (entity_match || subject_match || linked_subject);
            let set_entity_match = matches!(record.state_kind, StateRecordKind::Set)
                && (entity_match || subject_match);
            let preferred_slot_match = record
                .slot_id
                .as_ref()
                .is_some_and(|slot_id| preferred_slot_ids.contains(slot_id));
            let historical_evidence_match = record
                .slot_id
                .as_ref()
                .is_some_and(|slot_id| evidence_slot_ids.contains(slot_id));
            let score = u8::from(preferred_slot_match) * 8
                + u8::from(evidence_match || historical_evidence_match) * 6
                + u8::from(anchored_slot_match) * 4
                + u8::from(set_entity_match) * 2;
            (
                record.id.clone(),
                StateSelectionAssessment {
                    signals: StateSelectionSignals {
                        preferred_slot: preferred_slot_match,
                        evidence: evidence_match || historical_evidence_match,
                        anchored_slot: anchored_slot_match,
                        set_entity: set_entity_match,
                    },
                    score,
                },
            )
        })
        .collect()
}

pub(super) fn normalized_phrase_present(normalized_query: &str, phrase: &str) -> bool {
    let phrase = canonical_slot_part(phrase);
    if phrase.is_empty() {
        return false;
    }
    let query = format!(" {normalized_query} ");
    query.contains(&format!(" {phrase} "))
        || (phrase.chars().any(|ch| !ch.is_ascii()) && normalized_query.contains(&phrase))
}

pub(super) fn current_state_query_overlap(query_text: &str, fields: &[&str]) -> usize {
    let query_terms = lexical_query_terms(query_text);
    if query_terms.is_empty() {
        return 0;
    }
    let mut score = 0usize;
    for field in fields {
        if field.trim().is_empty() {
            continue;
        }
        if normalized_phrase_present(&canonical_slot_part(query_text), field) {
            score = score.saturating_add(4);
        }
        for term in lexical_terms(field)
            .into_iter()
            .filter(|term| usable_query_term(term))
        {
            if query_terms.contains(term.as_str()) {
                score = score.saturating_add(1);
            }
        }
    }
    score
}

fn lexical_query_terms(query_text: &str) -> HashSet<String> {
    lexical_terms(query_text)
        .into_iter()
        .filter(|term| usable_query_term(term))
        .collect()
}

fn usable_query_term(term: &str) -> bool {
    term.chars().any(|ch| !ch.is_ascii()) || term.chars().count() >= 2
}

pub(super) fn state_records_to_projection(records: Vec<StateRecord>) -> AnswerReadyStateProjection {
    let support = support_contract_for_state_records(&records);
    let mut claims = Vec::new();
    let mut set_states = Vec::new();
    for record in records {
        if matches!(record.state_kind, StateRecordKind::Set) {
            set_states.push(SetStateRecord {
                id: record.id,
                scope: record.scope,
                status: record.status,
                claim_kind: record.claim_kind,
                subject: record.subject,
                predicate: record.predicate,
                subject_entity_id: record.subject_entity_id,
                slot_id: record.slot_id,
                members: record.members,
                claim_ids: record.claim_ids,
                source_span_ids: record.source_span_ids,
                source_episode_ids: record.source_episode_ids,
                observed_at_ms: record.observed_at_ms,
                valid_from_ms: record.valid_from_ms,
                valid_to_ms: record.valid_to_ms,
            });
        } else {
            claims.push(claim_from_state_record(record));
        }
    }
    let proof_span_ids = proof_span_ids_for_claims(&claims);
    AnswerReadyStateProjection {
        claims,
        set_states,
        slot_histories: Vec::new(),
        rules: Vec::new(),
        rule_outcomes: Vec::new(),
        corrections: Vec::new(),
        entities: Vec::new(),
        proof_span_ids,
        support,
    }
}

pub(super) fn state_records_to_slot_histories(records: Vec<StateRecord>) -> Vec<SlotHistoryRecord> {
    let mut by_slot = BTreeMap::<MemoryId, Vec<StateRecord>>::new();
    for record in records {
        if matches!(record.state_kind, StateRecordKind::Rule)
            || record.source_span_ids.is_empty() && record.source_episode_ids.is_empty()
        {
            continue;
        }
        if let Some(slot_id) = record.slot_id.clone() {
            by_slot.entry(slot_id).or_default().push(record);
        }
    }

    by_slot
        .into_iter()
        .filter_map(|(slot_id, mut records)| {
            records.sort_by(|a, b| {
                a.valid_from_ms
                    .unwrap_or(a.observed_at_ms)
                    .cmp(&b.valid_from_ms.unwrap_or(b.observed_at_ms))
                    .then_with(|| a.valid_to_ms.cmp(&b.valid_to_ms))
                    .then_with(|| a.observed_at_ms.cmp(&b.observed_at_ms))
                    .then_with(|| {
                        state_record_priority(a.state_kind)
                            .cmp(&state_record_priority(b.state_kind))
                    })
                    .then_with(|| a.id.cmp(&b.id))
            });
            records.dedup_by(|a, b| {
                a.state_kind == b.state_kind
                    && a.object_value == b.object_value
                    && a.members == b.members
                    && a.valid_from_ms == b.valid_from_ms
                    && a.valid_to_ms == b.valid_to_ms
            });
            if records.len() < 2 {
                return None;
            }
            let representative = records.last()?;
            let versions = records
                .iter()
                .map(|record| SlotHistoryVersion {
                    state_id: record.id.clone(),
                    state_kind: record.state_kind,
                    object_value: record.object_value.clone(),
                    members: record.members.clone(),
                    claim_ids: record.claim_ids.clone(),
                    correction_ids: record.correction_ids.clone(),
                    rule_ids: record.rule_ids.clone(),
                    source_span_ids: record.source_span_ids.clone(),
                    source_episode_ids: record.source_episode_ids.clone(),
                    observed_at_ms: record.observed_at_ms,
                    valid_from_ms: record.valid_from_ms,
                    valid_to_ms: record.valid_to_ms,
                })
                .collect();
            Some(SlotHistoryRecord {
                id: format!("slot_history:{slot_id}"),
                slot_id,
                subject_entity_id: representative.subject_entity_id.clone(),
                subject: representative.subject.clone(),
                predicate: representative.predicate.clone(),
                versions,
            })
        })
        .collect()
}

pub(super) fn support_contract_for_state_records(records: &[StateRecord]) -> AnswerSupportContract {
    let visible_records = records
        .iter()
        .filter(|record| !matches!(record.state_kind, StateRecordKind::Rule))
        .collect::<Vec<_>>();
    let mut source_claim_ids = records
        .iter()
        .filter(|record| !matches!(record.state_kind, StateRecordKind::Rule))
        .flat_map(|record| record.claim_ids.iter().cloned())
        .collect::<Vec<_>>();
    let mut source_span_ids = records
        .iter()
        .filter(|record| !matches!(record.state_kind, StateRecordKind::Rule))
        .flat_map(|record| record.source_span_ids.iter().cloned())
        .collect::<Vec<_>>();
    source_claim_ids.sort();
    source_claim_ids.dedup();
    source_span_ids.sort();
    source_span_ids.dedup();
    let mut by_slot = BTreeMap::<MemoryId, Vec<&StateRecord>>::new();
    for record in &visible_records {
        if let Some(slot_id) = record.slot_id.as_ref() {
            by_slot.entry(slot_id.clone()).or_default().push(record);
        }
    }
    let slots = by_slot
        .into_iter()
        .map(|(slot_id, records)| {
            let mut source_claim_ids = records
                .iter()
                .flat_map(|record| record.claim_ids.iter().cloned())
                .collect::<Vec<_>>();
            let mut source_span_ids = records
                .iter()
                .flat_map(|record| record.source_span_ids.iter().cloned())
                .collect::<Vec<_>>();
            source_claim_ids.sort();
            source_claim_ids.dedup();
            source_span_ids.sort();
            source_span_ids.dedup();
            let subject = records.iter().find_map(|record| record.subject.clone());
            let predicate = records.iter().find_map(|record| record.predicate.clone());
            AnswerSlotSupport {
                slot_id,
                subject,
                predicate,
                view: StateReadView::Current,
                state: support_state_for_state_records(&records),
                source_claim_ids,
                source_span_ids,
            }
        })
        .collect::<Vec<_>>();
    AnswerSupportContract {
        state: aggregate_support_state(&slots),
        source_claim_ids,
        source_span_ids,
        slots,
    }
}

pub(super) fn support_contract_for_claims(
    claims: &[ClaimRecord],
    set_states: &[SetStateRecord],
) -> AnswerSupportContract {
    let mut source_claim_ids = claims
        .iter()
        .map(|claim| claim.id.clone())
        .collect::<Vec<_>>();
    source_claim_ids.extend(
        set_states
            .iter()
            .flat_map(|state| state.claim_ids.iter().cloned()),
    );
    let mut source_span_ids = proof_span_ids_for_claims(claims);
    source_span_ids.extend(
        set_states
            .iter()
            .flat_map(|state| state.source_span_ids.iter().cloned()),
    );
    source_claim_ids.sort();
    source_claim_ids.dedup();
    source_span_ids.sort();
    source_span_ids.dedup();
    let mut claims_by_slot = BTreeMap::<MemoryId, Vec<&ClaimRecord>>::new();
    for claim in claims {
        claims_by_slot
            .entry(claim_slot_lifecycle_key(claim))
            .or_default()
            .push(claim);
    }
    let mut sets_by_slot = BTreeMap::<MemoryId, Vec<&SetStateRecord>>::new();
    for set_state in set_states {
        let slot_id = set_state
            .slot_id
            .clone()
            .unwrap_or_else(|| set_state.id.clone());
        sets_by_slot.entry(slot_id).or_default().push(set_state);
    }
    let slot_ids = claims_by_slot
        .keys()
        .chain(sets_by_slot.keys())
        .cloned()
        .collect::<BTreeSet<_>>();
    let slots = slot_ids
        .into_iter()
        .map(|slot_id| {
            let slot_claims = claims_by_slot.get(&slot_id).cloned().unwrap_or_default();
            let slot_sets = sets_by_slot.get(&slot_id).cloned().unwrap_or_default();
            let mut source_claim_ids = slot_claims
                .iter()
                .map(|claim| claim.id.clone())
                .chain(
                    slot_sets
                        .iter()
                        .flat_map(|state| state.claim_ids.iter().cloned()),
                )
                .collect::<Vec<_>>();
            let mut source_span_ids = slot_claims
                .iter()
                .flat_map(|claim| claim.source_span_ids.iter().cloned())
                .chain(
                    slot_sets
                        .iter()
                        .flat_map(|state| state.source_span_ids.iter().cloned()),
                )
                .collect::<Vec<_>>();
            source_claim_ids.sort();
            source_claim_ids.dedup();
            source_span_ids.sort();
            source_span_ids.dedup();
            let current_claim = slot_claims.iter().copied().reduce(|current, candidate| {
                if claim_is_newer(candidate, current) {
                    candidate
                } else {
                    current
                }
            });
            // Label the slot by its identity facet when one is projected; a co-current facet
            // bound under another surface must not rename the slot.
            let label_claim = slot_claims
                .iter()
                .copied()
                .filter(|claim| claim.slot_facet.is_none())
                .reduce(|current, candidate| {
                    if claim_is_newer(candidate, current) {
                        candidate
                    } else {
                        current
                    }
                })
                .or(current_claim);
            let current_set = slot_sets
                .iter()
                .copied()
                .max_by_key(|state| (state.valid_from_ms, state.observed_at_ms, &state.id));
            AnswerSlotSupport {
                slot_id,
                subject: label_claim
                    .and_then(|claim| claim.subject.clone())
                    .or_else(|| current_set.and_then(|state| state.subject.clone())),
                predicate: label_claim
                    .and_then(|claim| claim.predicate.clone())
                    .or_else(|| current_set.and_then(|state| state.predicate.clone())),
                view: StateReadView::Current,
                state: support_state_for_claim_refs(&slot_claims, !slot_sets.is_empty()),
                source_claim_ids,
                source_span_ids,
            }
        })
        .collect::<Vec<_>>();
    AnswerSupportContract {
        state: aggregate_support_state(&slots),
        source_claim_ids,
        source_span_ids,
        slots,
    }
}

fn support_state_for_state_records(records: &[&StateRecord]) -> AnswerSupportState {
    if records.iter().any(|record| {
        !matches!(
            record.claim_kind,
            ClaimKind::Relationship | ClaimKind::Event
        ) && matches!(record.state_kind, StateRecordKind::Tombstone)
    }) {
        AnswerSupportState::Deleted
    } else if records.iter().any(|record| {
        !matches!(
            record.claim_kind,
            ClaimKind::Relationship | ClaimKind::Event
        ) && matches!(record.state_kind, StateRecordKind::Unsupported)
    }) {
        AnswerSupportState::Unsupported
    } else if records.iter().any(|record| {
        matches!(record.state_kind, StateRecordKind::Set) && !record.members.is_empty()
    }) {
        AnswerSupportState::Supported
    } else if records
        .iter()
        .any(|record| matches!(record.state_kind, StateRecordKind::Tombstone))
    {
        AnswerSupportState::Deleted
    } else if records
        .iter()
        .any(|record| matches!(record.state_kind, StateRecordKind::Unsupported))
    {
        AnswerSupportState::Unsupported
    } else if records.iter().any(|record| {
        matches!(
            record.state_kind,
            StateRecordKind::Current | StateRecordKind::Derived | StateRecordKind::Set
        )
    }) {
        AnswerSupportState::Supported
    } else {
        AnswerSupportState::NoEvidence
    }
}

pub(super) fn support_state_for_claim_refs(
    claims: &[&ClaimRecord],
    has_set_state: bool,
) -> AnswerSupportState {
    if claims.iter().any(|claim| {
        claim_invalidates_entire_set_slot(claim)
            && matches!(claim_state_record_kind(claim), StateRecordKind::Tombstone)
    }) {
        AnswerSupportState::Deleted
    } else if claims.iter().any(|claim| {
        claim_invalidates_entire_set_slot(claim)
            && matches!(claim_state_record_kind(claim), StateRecordKind::Unsupported)
    }) {
        AnswerSupportState::Unsupported
    } else if has_set_state {
        AnswerSupportState::Supported
    } else if claims.iter().any(|claim| {
        matches!(
            claim.status,
            MemoryStatus::Retracted | MemoryStatus::Tombstoned | MemoryStatus::Redacted
        )
    }) {
        AnswerSupportState::Deleted
    } else if claims.iter().any(|claim| {
        !matches!(claim.status, MemoryStatus::Active)
            || matches!(
                claim.polarity,
                ClaimPolarity::Negative | ClaimPolarity::Uncertain
            )
    }) {
        AnswerSupportState::Unsupported
    } else if !claims.is_empty() {
        AnswerSupportState::Supported
    } else {
        AnswerSupportState::NoEvidence
    }
}

pub(super) fn claim_from_state_record(record: StateRecord) -> ClaimRecord {
    let status = match record.state_kind {
        StateRecordKind::Tombstone => MemoryStatus::Tombstoned,
        _ => MemoryStatus::Active,
    };
    let polarity = match record.state_kind {
        StateRecordKind::Unsupported => ClaimPolarity::Uncertain,
        _ => ClaimPolarity::Affirmative,
    };
    let asserted_by = match record.state_kind {
        StateRecordKind::Derived => crate::DERIVED_STATE_ASSERTED_BY,
        _ => "state_projection",
    };
    ClaimRecord {
        id: record
            .claim_ids
            .first()
            .cloned()
            .unwrap_or_else(|| record.id.clone()),
        scope: record.scope,
        status,
        visibility: record.visibility,
        policy_tags: record.policy_tags,
        claim_text: record.state_text,
        subject: record.subject,
        predicate: record.predicate,
        object_value: record.object_value,
        subject_entity_id: record.subject_entity_id,
        subject_entity_type: None,
        slot_id: record.slot_id,
        slot_facet: record.slot_facet,
        claim_kind: record.claim_kind,
        polarity,
        source_span_ids: record.source_span_ids,
        source_episode_ids: record.source_episode_ids,
        source_sequence_no: record.source_sequence_no,
        asserted_by: asserted_by.to_string(),
        extractor_version: None,
        confidence: None,
        observed_at_ms: record.observed_at_ms,
        valid_from_ms: record.valid_from_ms,
        valid_to_ms: record.valid_to_ms,
        correction_ids: record.correction_ids,
    }
}

pub(super) fn project_set_states(
    scope: &MemoryScope,
    claims: &[ClaimRecord],
) -> Vec<SetStateRecord> {
    let mut grouped = BTreeMap::<(String, String, u8), (&ClaimRecord, Vec<&ClaimRecord>)>::new();
    let mut tombstoned_members = HashMap::<(String, String, u8), i64>::new();
    let mut invalidated_slots = HashMap::<MemoryId, i64>::new();
    for claim in claims {
        if claim_invalidates_entire_set_slot(claim) {
            invalidated_slots
                .entry(claim_slot_lifecycle_key(claim))
                .and_modify(|invalidated_at| {
                    *invalidated_at = (*invalidated_at).max(claim_lifecycle_time(claim));
                })
                .or_insert_with(|| claim_lifecycle_time(claim));
        }
        if matches!(
            claim.status,
            MemoryStatus::Retracted | MemoryStatus::Tombstoned | MemoryStatus::Redacted
        ) && matches!(claim.claim_kind, ClaimKind::Relationship | ClaimKind::Event)
        {
            let Some(value) = claim.object_value.as_deref() else {
                continue;
            };
            let subject_key = canonical_slot_part(claim.subject.as_deref().unwrap_or_default());
            let predicate_key = canonical_slot_part(claim.predicate.as_deref().unwrap_or_default());
            let slot_key = claim.slot_id.clone().unwrap_or_else(|| {
                canonical_slot_id(
                    claim.subject_entity_id.as_deref(),
                    &subject_key,
                    &predicate_key,
                )
            });
            tombstoned_members.insert(
                (
                    slot_key,
                    canonical_slot_part(value),
                    set_claim_kind_key(claim.claim_kind),
                ),
                claim.valid_from_ms.unwrap_or(claim.observed_at_ms),
            );
        }
    }
    for claim in claims {
        if !is_projectable_set_member(claim) {
            continue;
        }
        let subject_key = canonical_slot_part(claim.subject.as_deref().unwrap_or_default());
        let predicate_key = canonical_slot_part(claim.predicate.as_deref().unwrap_or_default());
        let slot_key = claim.slot_id.clone().unwrap_or_else(|| {
            canonical_slot_id(
                claim.subject_entity_id.as_deref(),
                &subject_key,
                &predicate_key,
            )
        });
        if invalidated_slots
            .get(&slot_key)
            .is_some_and(|invalidated_at| *invalidated_at >= claim_lifecycle_time(claim))
        {
            continue;
        }
        let kind_key = set_claim_kind_key(claim.claim_kind);
        if let Some(deleted_at) = tombstoned_members.get(&(
            slot_key.clone(),
            canonical_slot_part(claim.object_value.as_deref().unwrap_or_default()),
            kind_key,
        )) {
            if *deleted_at >= claim.valid_from_ms.unwrap_or(claim.observed_at_ms) {
                continue;
            }
        }
        grouped
            .entry((slot_key, predicate_key, kind_key))
            .and_modify(|(_, members)| members.push(claim))
            .or_insert((claim, vec![claim]));
    }

    grouped
        .into_iter()
        .map(|((slot_id, predicate_key, _), (first, members))| {
            let mut seen_members = HashSet::new();
            let mut values = Vec::new();
            let mut claim_ids = Vec::new();
            let mut source_span_ids = Vec::new();
            let mut source_episode_ids = Vec::new();
            let mut observed_at_ms = first.observed_at_ms;
            let mut valid_from_ms = first.valid_from_ms.or(Some(first.observed_at_ms));
            let mut valid_to_ms = first.valid_to_ms;

            for claim in members {
                claim_ids.push(claim.id.clone());
                source_span_ids.extend(claim.source_span_ids.iter().cloned());
                source_episode_ids.extend(claim.source_episode_ids.iter().cloned());
                observed_at_ms = observed_at_ms.max(claim.observed_at_ms);
                let claim_from = claim.valid_from_ms.or(Some(claim.observed_at_ms));
                valid_from_ms = match (valid_from_ms, claim_from) {
                    (Some(a), Some(b)) => Some(a.max(b)),
                    (Some(a), None) => Some(a),
                    (None, Some(b)) => Some(b),
                    (None, None) => None,
                };
                valid_to_ms = match (valid_to_ms, claim.valid_to_ms) {
                    (Some(a), Some(b)) => Some(a.min(b)),
                    (Some(a), None) => Some(a),
                    (None, Some(b)) => Some(b),
                    (None, None) => None,
                };
                if let Some(value) = claim.object_value.as_deref() {
                    let value_key = canonical_slot_part(value);
                    if seen_members.insert(value_key) {
                        values.push(value.to_string());
                    }
                }
            }

            claim_ids.sort();
            claim_ids.dedup();
            source_span_ids.sort();
            source_span_ids.dedup();
            source_episode_ids.sort();
            source_episode_ids.dedup();

            SetStateRecord {
                id: format!(
                    "set_state:{:?}:{}:{}",
                    first.claim_kind, slot_id, predicate_key
                ),
                scope: scope.clone(),
                status: MemoryStatus::Active,
                claim_kind: first.claim_kind,
                subject: first.subject.clone(),
                predicate: first.predicate.clone(),
                subject_entity_id: first.subject_entity_id.clone(),
                slot_id: Some(slot_id),
                members: values,
                claim_ids,
                source_span_ids,
                source_episode_ids,
                observed_at_ms,
                valid_from_ms,
                valid_to_ms,
            }
        })
        .collect()
}

pub(super) fn reconcile_set_states_with_slot_lifecycle(
    claims: &[ClaimRecord],
    set_states: &mut Vec<SetStateRecord>,
) {
    let mut invalidators = HashMap::<MemoryId, ClaimRecord>::new();
    for claim in claims
        .iter()
        .filter(|claim| claim_invalidates_entire_set_slot(claim))
    {
        let slot_id = claim_slot_lifecycle_key(claim);
        invalidators
            .entry(slot_id)
            .and_modify(|current| {
                if claim_is_newer(claim, current) {
                    *current = claim.clone();
                }
            })
            .or_insert_with(|| claim.clone());
    }

    set_states.retain(|state| {
        let Some(slot_id) = state.slot_id.as_ref() else {
            return true;
        };
        invalidators
            .get(slot_id)
            .is_none_or(|claim| set_state_is_newer_than_claim(state, claim))
    });
}

fn claim_invalidates_entire_set_slot(claim: &ClaimRecord) -> bool {
    !matches!(claim.claim_kind, ClaimKind::Relationship | ClaimKind::Event)
        && matches!(
            claim_state_record_kind(claim),
            StateRecordKind::Tombstone | StateRecordKind::Unsupported
        )
}

fn claim_lifecycle_time(claim: &ClaimRecord) -> i64 {
    claim.valid_from_ms.unwrap_or(claim.observed_at_ms)
}

fn set_state_is_newer_than_claim(state: &SetStateRecord, claim: &ClaimRecord) -> bool {
    let state_time = state.valid_from_ms.unwrap_or(state.observed_at_ms);
    let claim_time = claim_lifecycle_time(claim);
    state_time > claim_time
        || (state_time == claim_time && state.observed_at_ms > claim.observed_at_ms)
}

pub(super) fn is_projectable_set_member(claim: &ClaimRecord) -> bool {
    matches!(claim.status, MemoryStatus::Active)
        && matches!(claim.polarity, ClaimPolarity::Affirmative)
        && crate::is_direct_state_claim(claim)
        && matches!(
            claim.claim_kind,
            ClaimKind::Relationship | ClaimKind::Event | ClaimKind::Preference
        )
        && claim.object_value.is_some()
}

pub(super) fn set_claim_kind_key(claim_kind: ClaimKind) -> u8 {
    match claim_kind {
        ClaimKind::Relationship => 0,
        ClaimKind::Event => 1,
        ClaimKind::Preference => 2,
        _ => 3,
    }
}

pub(super) fn proof_span_ids_for_claims(claims: &[ClaimRecord]) -> Vec<MemoryId> {
    let mut ids = claims
        .iter()
        .flat_map(|claim| claim.source_span_ids.iter().cloned())
        .collect::<Vec<_>>();
    ids.sort();
    ids.dedup();
    ids
}
