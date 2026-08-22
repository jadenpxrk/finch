use crate::retrieval::SpanSearchHit;
use crate::state::AnswerSupportContract;
use crate::store::{AnswerReadyStateProjection, ResolvedAnswerSlot};
use crate::types::{
    canonical_slot_part, ArtifactRecord, ClaimKind, ClaimPolarity, ClaimRecord,
    CorrectionOperation, CorrectionRecord, EntityRecord, MemoryId, MemoryStatus, ProfileRecord,
    RuleRecord, RuleResolutionOutcome, RuleResolutionStatus, SetStateRecord, SlotHistoryRecord,
    StateRecordKind,
};
use serde::{Deserialize, Serialize};
use std::borrow::Cow;
use std::collections::{BTreeMap, BTreeSet, HashSet};

mod render;

use render::*;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ContextOptions {
    pub token_budget: usize,
    pub include_provenance: bool,
}

impl Default for ContextOptions {
    fn default() -> Self {
        Self {
            token_budget: 4_096,
            include_provenance: true,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ContextItem {
    pub id: MemoryId,
    pub kind: String,
    pub estimated_tokens: usize,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub slot_ids: Vec<MemoryId>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub source_text: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CompiledMemoryContext {
    pub body: String,
    pub estimated_tokens: usize,
    pub budget: usize,
    pub included: Vec<ContextItem>,
    pub truncated: bool,
    #[serde(default)]
    pub support: AnswerSupportContract,
    #[serde(default)]
    pub rule_outcomes: Vec<RuleResolutionOutcome>,
}

pub fn build_context(hits: &[SpanSearchHit], options: ContextOptions) -> CompiledMemoryContext {
    let items = hits
        .iter()
        .map(|hit| RenderedContextItem {
            id: hit.span.id.clone(),
            kind: "span",
            rendered: render_hit(hit, options.include_provenance),
            subject_key: None,
            slot_ids: Vec::new(),
            source_text: Some(hit.span.text.clone()),
        })
        .collect::<Vec<_>>();
    let mut context = build_rendered_context(items, options.token_budget);
    let source_span_ids = context
        .included
        .iter()
        .filter(|item| item.kind == "span" && item.source_text.is_some())
        .map(|item| item.id.clone())
        .collect::<Vec<_>>();
    context.support = AnswerSupportContract {
        state: if source_span_ids.is_empty() {
            crate::AnswerSupportState::NoEvidence
        } else {
            crate::AnswerSupportState::Supported
        },
        source_claim_ids: Vec::new(),
        source_span_ids,
        slots: Vec::new(),
    };
    context
}

pub fn build_typed_context(
    profiles: &[ProfileRecord],
    claims: &[ClaimRecord],
    artifacts: &[ArtifactRecord],
    hits: &[SpanSearchHit],
    options: ContextOptions,
) -> CompiledMemoryContext {
    build_state_context(profiles, claims, &[], artifacts, hits, options)
}

pub fn build_state_context(
    profiles: &[ProfileRecord],
    claims: &[ClaimRecord],
    corrections: &[CorrectionRecord],
    artifacts: &[ArtifactRecord],
    hits: &[SpanSearchHit],
    options: ContextOptions,
) -> CompiledMemoryContext {
    build_state_context_with_claim_admission(
        profiles,
        claims,
        corrections,
        artifacts,
        hits,
        options,
        false,
    )
}

pub fn build_query_state_context(
    profiles: &[ProfileRecord],
    claims: &[ClaimRecord],
    corrections: &[CorrectionRecord],
    artifacts: &[ArtifactRecord],
    hits: &[SpanSearchHit],
    options: ContextOptions,
) -> CompiledMemoryContext {
    build_query_state_context_with_raw_reserve(
        profiles,
        claims,
        &[],
        &[],
        &[],
        &[],
        &[],
        corrections,
        artifacts,
        hits,
        options,
    )
}

pub fn build_query_state_context_with_entities(
    profiles: &[ProfileRecord],
    claims: &[ClaimRecord],
    entities: &[EntityRecord],
    corrections: &[CorrectionRecord],
    artifacts: &[ArtifactRecord],
    hits: &[SpanSearchHit],
    options: ContextOptions,
) -> CompiledMemoryContext {
    build_query_state_context_with_raw_reserve(
        profiles,
        claims,
        &[],
        &[],
        &[],
        &[],
        entities,
        corrections,
        artifacts,
        hits,
        options,
    )
}

pub fn build_answer_ready_state_context(
    profiles: &[ProfileRecord],
    projection: &AnswerReadyStateProjection,
    artifacts: &[ArtifactRecord],
    hits: &[SpanSearchHit],
    options: ContextOptions,
) -> CompiledMemoryContext {
    let resolved_answer_slots = projection.resolved_answer_slots();
    let answer_target_slot_ids = resolved_answer_slots
        .iter()
        .map(|slot| slot.slot_id.clone())
        .collect::<HashSet<_>>();
    let mut context = build_query_state_context_with_raw_reserve_for_target_slots(
        profiles,
        &resolved_answer_slots,
        &projection.claims,
        &projection.set_states,
        &projection.slot_histories,
        &projection.rules,
        &projection.rule_outcomes,
        &projection.entities,
        &projection.corrections,
        artifacts,
        hits,
        &answer_target_slot_ids,
        options,
    );
    let included_slot_ids = context
        .included
        .iter()
        .filter(|item| item.kind != "state_history")
        .flat_map(|item| item.slot_ids.iter().cloned())
        .collect::<HashSet<_>>();
    let included_span_ids = context
        .included
        .iter()
        .filter(|item| item.kind == "span")
        .map(|item| item.id.clone())
        .collect::<HashSet<_>>();
    context.support = projection
        .support
        .restrict_to_context(&included_slot_ids, &included_span_ids);
    context.rule_outcomes = projection.rule_outcomes.clone();
    context
}

fn build_state_context_with_claim_admission(
    profiles: &[ProfileRecord],
    claims: &[ClaimRecord],
    corrections: &[CorrectionRecord],
    artifacts: &[ArtifactRecord],
    hits: &[SpanSearchHit],
    options: ContextOptions,
    admit_sourced_claims: bool,
) -> CompiledMemoryContext {
    let mut items = Vec::<RenderedContextItem>::new();
    let hit_ids = hits
        .iter()
        .map(|hit| hit.span.id.as_str())
        .collect::<HashSet<_>>();
    for claim in claims {
        if admit_sourced_claims || claim_is_grounded_in_hits(claim, &hit_ids) {
            items.push(
                (
                    claim.id.clone(),
                    claim_context_kind(claim),
                    render_claim(claim, options.include_provenance),
                )
                    .into(),
            );
        }
    }
    for correction in corrections {
        if matches!(correction.status, MemoryStatus::Active) {
            items.push(
                (
                    correction.id.clone(),
                    correction_context_kind(correction),
                    render_correction(correction, options.include_provenance),
                )
                    .into(),
            );
        }
    }
    for profile in profiles {
        items.push(
            (
                profile.id.clone(),
                "profile",
                render_profile(profile, options.include_provenance),
            )
                .into(),
        );
    }
    for artifact in artifacts {
        items.push(
            (
                artifact.id.clone(),
                "artifact",
                render_artifact(artifact, options.include_provenance),
            )
                .into(),
        );
    }
    for hit in hits {
        items.push(RenderedContextItem {
            id: hit.span.id.clone(),
            kind: "span",
            rendered: render_hit(hit, options.include_provenance),
            subject_key: None,
            slot_ids: Vec::new(),
            source_text: Some(hit.span.text.clone()),
        });
    }
    build_rendered_context(items, options.token_budget)
}

fn build_query_state_context_with_raw_reserve(
    profiles: &[ProfileRecord],
    claims: &[ClaimRecord],
    set_states: &[SetStateRecord],
    slot_histories: &[SlotHistoryRecord],
    rules: &[RuleRecord],
    rule_outcomes: &[RuleResolutionOutcome],
    entities: &[EntityRecord],
    corrections: &[CorrectionRecord],
    artifacts: &[ArtifactRecord],
    hits: &[SpanSearchHit],
    options: ContextOptions,
) -> CompiledMemoryContext {
    build_query_state_context_with_raw_reserve_for_target_slots(
        profiles,
        &[],
        claims,
        set_states,
        slot_histories,
        rules,
        rule_outcomes,
        entities,
        corrections,
        artifacts,
        hits,
        &HashSet::new(),
        options,
    )
}

fn build_query_state_context_with_raw_reserve_for_target_slots(
    profiles: &[ProfileRecord],
    resolved_answer_slots: &[ResolvedAnswerSlot],
    claims: &[ClaimRecord],
    set_states: &[SetStateRecord],
    slot_histories: &[SlotHistoryRecord],
    rules: &[RuleRecord],
    rule_outcomes: &[RuleResolutionOutcome],
    entities: &[EntityRecord],
    corrections: &[CorrectionRecord],
    artifacts: &[ArtifactRecord],
    hits: &[SpanSearchHit],
    answer_target_slot_ids: &HashSet<MemoryId>,
    options: ContextOptions,
) -> CompiledMemoryContext {
    let mut items = Vec::new();
    let mut state_items = Vec::new();
    let mut history_items = Vec::new();
    let mut support_span_ids = HashSet::new();
    let alias_map = entity_alias_map(entities);
    let projected_state_claim_ids = claims
        .iter()
        .map(|claim| claim.id.as_str())
        .chain(
            set_states
                .iter()
                .flat_map(|state| state.claim_ids.iter().map(String::as_str)),
        )
        .collect::<HashSet<_>>();
    let answer_target_claim_ids = resolved_answer_slots
        .iter()
        .flat_map(|slot| slot.source_claim_ids.iter().map(String::as_str))
        .collect::<HashSet<_>>();
    let answer_target_rule_ids = resolved_answer_slots
        .iter()
        .flat_map(|slot| slot.dependency_rule_ids.iter().map(String::as_str))
        .collect::<HashSet<_>>();
    let fail_closed_current_read = !resolved_answer_slots.is_empty()
        && resolved_answer_slots
            .iter()
            .all(current_target_withholds_competing_raw);
    // Proof of an overridden direct assertion is part of the state packet, never competing raw.
    let overridden_proof_span_ids = resolved_answer_slots
        .iter()
        .filter_map(|slot| slot.overridden_direct_assertion.as_ref())
        .flat_map(|facet| facet.source_span_ids.iter().cloned())
        .collect::<Vec<_>>();
    let withheld_raw_span_ids = resolved_answer_slots
        .iter()
        .filter(|slot| current_target_withholds_competing_raw(slot))
        .flat_map(|slot| slot.source_span_ids.iter().cloned())
        .filter(|span_id| !overridden_proof_span_ids.contains(span_id))
        .collect::<HashSet<_>>();

    for (order, slot) in resolved_answer_slots.iter().enumerate() {
        support_span_ids.extend(slot.source_span_ids.iter().cloned());
        state_items.push((
            state_context_priority("state_resolved"),
            order,
            format!("resolved_answer_{}", slot.slot_id),
            "state_resolved",
            render_resolved_answer_slot(slot, options.include_provenance),
            slot.subject
                .as_deref()
                .map(canonical_slot_part)
                .filter(|key| !key.is_empty()),
            vec![slot.slot_id.clone()],
        ));
    }

    for (order, subject_key, id, rendered, slot_ids) in
        render_entity_state_cards(claims, &alias_map, options.include_provenance)
    {
        state_items.push((
            state_context_priority("state_entity_card"),
            order,
            id,
            "state_entity_card",
            rendered,
            Some(subject_key),
            slot_ids,
        ));
    }

    let mut set_claims =
        BTreeMap::<(Option<String>, Option<String>, u8), Vec<(usize, &ClaimRecord)>>::new();
    for (order, claim) in claims.iter().enumerate() {
        support_span_ids.extend(claim.source_span_ids.iter().cloned());
        if claim
            .slot_id
            .as_ref()
            .is_some_and(|slot_id| answer_target_slot_ids.contains(slot_id))
            || answer_target_claim_ids.contains(claim.id.as_str())
        {
            continue;
        }
        if is_active_set_claim(claim) {
            if set_states.is_empty() {
                set_claims
                    .entry((
                        Some(canonical_slot_part(
                            claim.subject.as_deref().unwrap_or_default(),
                        )),
                        Some(canonical_slot_part(
                            claim.predicate.as_deref().unwrap_or_default(),
                        )),
                        set_claim_kind_key(claim.claim_kind),
                    ))
                    .or_default()
                    .push((order, claim));
            }
            continue;
        }
        let kind = claim_context_kind(claim);
        state_items.push((
            state_context_priority(kind),
            order,
            claim.id.clone(),
            kind,
            render_claim(claim, options.include_provenance),
            claim_subject_key(claim, &alias_map),
            claim.slot_id.iter().cloned().collect(),
        ));
    }
    for ((subject, predicate, _), claims) in set_claims {
        let first_order = claims.iter().map(|(order, _)| *order).min().unwrap_or(0);
        let claims = claims
            .into_iter()
            .map(|(_, claim)| claim)
            .collect::<Vec<_>>();
        let slot_ids = claims
            .iter()
            .filter_map(|claim| claim.slot_id.clone())
            .collect::<BTreeSet<_>>()
            .into_iter()
            .collect();
        state_items.push((
            state_context_priority("state_set"),
            first_order,
            set_state_id(
                subject.as_deref(),
                predicate.as_deref(),
                claims[0].claim_kind,
            ),
            "state_set",
            render_set_claims(&claims, options.include_provenance),
            subject,
            slot_ids,
        ));
    }
    for (order, set_state) in set_states.iter().enumerate() {
        support_span_ids.extend(set_state.source_span_ids.iter().cloned());
        if set_state
            .slot_id
            .as_ref()
            .is_some_and(|slot_id| answer_target_slot_ids.contains(slot_id))
            || set_state
                .claim_ids
                .iter()
                .any(|claim_id| answer_target_claim_ids.contains(claim_id.as_str()))
        {
            continue;
        }
        state_items.push((
            state_context_priority("state_set"),
            claims.len() + order,
            set_state.id.clone(),
            "state_set",
            render_set_state(set_state, options.include_provenance),
            set_state
                .subject
                .as_deref()
                .map(canonical_slot_part)
                .filter(|key| !key.is_empty()),
            set_state.slot_id.iter().cloned().collect(),
        ));
    }
    for history in slot_histories {
        let mut rendered = render_slot_history(history, options.include_provenance);
        if answer_target_slot_ids.contains(&history.slot_id) {
            append_answer_target_role(&mut rendered);
        }
        history_items.push(RenderedContextItem {
            id: history.id.clone(),
            kind: "state_history",
            rendered,
            subject_key: history
                .subject
                .as_deref()
                .map(canonical_slot_part)
                .filter(|key| !key.is_empty()),
            slot_ids: vec![history.slot_id.clone()],
            source_text: None,
        });
    }
    for (order, correction) in corrections.iter().enumerate() {
        if matches!(correction.status, MemoryStatus::Active) {
            if correction
                .target_slot_id
                .as_ref()
                .is_some_and(|slot_id| answer_target_slot_ids.contains(slot_id))
            {
                continue;
            }
            let kind = correction_context_kind(correction);
            state_items.push((
                state_context_priority(kind),
                claims.len() + order,
                correction.id.clone(),
                kind,
                render_correction(correction, options.include_provenance),
                None,
                Vec::new(),
            ));
        }
    }
    for (order, rule) in rules.iter().enumerate() {
        if answer_target_rule_ids.contains(rule.id.as_str()) {
            continue;
        }
        let outcome = rule_outcomes
            .iter()
            .find(|outcome| {
                outcome.rule_id == rule.id && outcome.target_slot_id == rule.target_slot_id
            })
            .or_else(|| {
                let mut candidates = rule_outcomes
                    .iter()
                    .filter(|outcome| outcome.rule_id == rule.id);
                let first = candidates.next()?;
                candidates.next().is_none().then_some(first)
            });
        if outcome
            .and_then(|outcome| outcome.target_slot_id.as_ref())
            .is_some_and(|slot_id| answer_target_slot_ids.contains(slot_id))
        {
            continue;
        }
        if !outcome
            .and_then(|outcome| outcome.resolved_claim_id.as_deref())
            .is_some_and(|claim_id| projected_state_claim_ids.contains(claim_id))
        {
            continue;
        }
        let Some(rendered) = render_rule(rule, outcome, options.include_provenance) else {
            continue;
        };
        state_items.push((
            state_context_priority("state_rule"),
            claims.len() + set_states.len() + slot_histories.len() + corrections.len() + order,
            rule.id.clone(),
            "state_rule",
            rendered,
            None,
            outcome
                .and_then(|outcome| outcome.target_slot_id.clone())
                .into_iter()
                .collect(),
        ));
    }
    state_items.sort_by_key(|(priority, order, _, _, _, _, slot_ids)| {
        let target_rank = usize::from(
            !slot_ids
                .iter()
                .any(|slot_id| answer_target_slot_ids.contains(slot_id)),
        );
        (*priority, target_rank, *order)
    });
    let rendered_state_items = state_items
        .into_iter()
        .map(|(_, _, id, kind, mut rendered, subject_key, slot_ids)| {
            if slot_ids
                .iter()
                .any(|slot_id| answer_target_slot_ids.contains(slot_id))
            {
                append_answer_target_role(&mut rendered);
            }
            RenderedContextItem {
                id,
                kind,
                rendered,
                subject_key,
                slot_ids,
                source_text: None,
            }
        })
        .collect::<Vec<_>>();
    let (target_items, mut coverage_items): (Vec<_>, Vec<_>) = rendered_state_items
        .into_iter()
        .partition(|item| item.kind == "state_resolved");
    items.extend(target_items);
    let has_resolved_targets = !resolved_answer_slots.is_empty();
    let hits_by_id = hits
        .iter()
        .map(|hit| (hit.span.id.as_str(), hit))
        .collect::<BTreeMap<_, _>>();
    if fail_closed_current_read {
        let raw_start = items.len();
        let mut seen_overridden = HashSet::new();
        for span_id in &overridden_proof_span_ids {
            let Some(hit) = hits_by_id.get(span_id.as_str()) else {
                continue;
            };
            if !seen_overridden.insert(span_id.clone()) {
                continue;
            }
            items.push(RenderedContextItem {
                id: hit.span.id.clone(),
                kind: "span",
                rendered: render_hit(hit, options.include_provenance),
                subject_key: None,
                slot_ids: Vec::new(),
                source_text: Some(hit.span.text.clone()),
            });
        }
        let required = items.len() - raw_start;
        return build_rendered_context_with_raw_reserve(
            items,
            options.token_budget,
            raw_start,
            required,
        );
    }
    if !has_resolved_targets {
        items.append(&mut coverage_items);
    }

    let raw_start = items.len();
    let mut target_proof_span_ids = Vec::new();
    let mut seen_target_proof_ids = HashSet::new();
    for span_id in &overridden_proof_span_ids {
        if seen_target_proof_ids.insert(span_id.clone()) {
            target_proof_span_ids.push(span_id.clone());
        }
    }
    for slot in resolved_answer_slots {
        if current_target_withholds_competing_raw(slot) {
            continue;
        }
        if let Some(span_id) = slot
            .source_span_ids
            .first()
            .filter(|span_id| seen_target_proof_ids.insert((*span_id).clone()))
        {
            target_proof_span_ids.push(span_id.clone());
        }
    }
    let required_target_proof_count = target_proof_span_ids.len();
    for span_id in resolved_answer_slots
        .iter()
        .filter(|slot| !current_target_withholds_competing_raw(slot))
        .flat_map(|slot| slot.source_span_ids.iter().cloned())
    {
        if seen_target_proof_ids.insert(span_id.clone()) {
            target_proof_span_ids.push(span_id);
        }
    }
    for span_id in &target_proof_span_ids {
        let Some(hit) = hits_by_id.get(span_id.as_str()) else {
            continue;
        };
        items.push(RenderedContextItem {
            id: hit.span.id.clone(),
            kind: "span",
            rendered: render_hit(hit, options.include_provenance),
            subject_key: None,
            slot_ids: Vec::new(),
            source_text: Some(hit.span.text.clone()),
        });
    }
    if has_resolved_targets {
        // Coverage state follows the answer targets and their proof, but it may take at most half
        // of what remains so retrieved evidence keeps the other half of the packet.
        let used = items
            .iter()
            .map(|item| estimate_tokens(&item.rendered))
            .sum::<usize>();
        let coverage_cap = options.token_budget.saturating_sub(used) / 2;
        let mut coverage_used = 0usize;
        for item in coverage_items.drain(..) {
            let tokens = estimate_tokens(&item.rendered);
            if coverage_used + tokens > coverage_cap {
                continue;
            }
            coverage_used += tokens;
            items.push(item);
        }
    }

    let target_proof_span_ids = target_proof_span_ids
        .iter()
        .map(String::as_str)
        .collect::<HashSet<_>>();
    let mut supporting_hits = hits
        .iter()
        .filter(|hit| {
            support_span_ids.contains(&hit.span.id)
                && !target_proof_span_ids.contains(hit.span.id.as_str())
                && !withheld_raw_span_ids.contains(&hit.span.id)
        })
        .collect::<Vec<_>>();
    sort_hits_chronologically(&mut supporting_hits);
    for hit in supporting_hits {
        items.push(RenderedContextItem {
            id: hit.span.id.clone(),
            kind: "span",
            rendered: render_hit(hit, options.include_provenance),
            subject_key: None,
            slot_ids: Vec::new(),
            source_text: Some(hit.span.text.clone()),
        });
    }

    let mut raw_hits = hits
        .iter()
        .filter(|hit| !withheld_raw_span_ids.contains(&hit.span.id))
        .collect::<Vec<_>>();
    sort_hits_chronologically(&mut raw_hits);
    for hit in raw_hits {
        items.push(RenderedContextItem {
            id: hit.span.id.clone(),
            kind: "span",
            rendered: render_hit(hit, options.include_provenance),
            subject_key: None,
            slot_ids: Vec::new(),
            source_text: Some(hit.span.text.clone()),
        });
    }

    items.extend(history_items);

    for profile in profiles {
        items.push(
            (
                profile.id.clone(),
                "profile",
                render_profile(profile, options.include_provenance),
            )
                .into(),
        );
    }
    for artifact in artifacts {
        items.push(
            (
                artifact.id.clone(),
                "artifact",
                render_artifact(artifact, options.include_provenance),
            )
                .into(),
        );
    }

    build_rendered_context_with_raw_reserve(
        items,
        options.token_budget,
        raw_start,
        required_target_proof_count,
    )
}

fn current_target_withholds_competing_raw(slot: &ResolvedAnswerSlot) -> bool {
    matches!(slot.read_view, crate::StateReadView::Current)
        && !matches!(slot.support_state, crate::AnswerSupportState::Supported)
}

fn append_answer_target_role(rendered: &mut String) {
    if !rendered.ends_with('\n') {
        rendered.push('\n');
    }
    rendered.push_str("read_role: answer_target\n");
}

fn sort_hits_chronologically(hits: &mut [&SpanSearchHit]) {
    hits.sort_by(|a, b| {
        a.span
            .valid_from_ms
            .cmp(&b.span.valid_from_ms)
            .then_with(|| a.span.source_id.cmp(&b.span.source_id))
            .then_with(|| a.span.span_index.cmp(&b.span.span_index))
            .then_with(|| a.span.id.cmp(&b.span.id))
    });
}

fn claim_is_grounded_in_hits(claim: &ClaimRecord, hit_ids: &HashSet<&str>) -> bool {
    claim.source_span_ids.is_empty()
        || claim
            .source_span_ids
            .iter()
            .any(|source_span_id| hit_ids.contains(source_span_id.as_str()))
}

fn claim_subject_key(
    claim: &ClaimRecord,
    alias_map: &BTreeMap<String, (String, String)>,
) -> Option<String> {
    let subject_key = canonical_slot_part(claim.subject.as_deref()?);
    if subject_key.is_empty() {
        return None;
    }
    Some(
        alias_map
            .get(&subject_key)
            .map(|(group_key, _)| group_key.clone())
            .unwrap_or(subject_key),
    )
}

fn is_specific_state_kind(kind: &str) -> bool {
    matches!(
        kind,
        "state_resolved"
            | "state_tombstone"
            | "state_unsupported"
            | "state_derived"
            | "state_current"
            | "state_set"
            | "state_history"
    )
}

pub fn estimate_tokens(text: &str) -> usize {
    let by_words = text.split_whitespace().count();
    let by_chars = text.chars().count().div_ceil(4);
    by_words.max(by_chars).max(1)
}

#[cfg(test)]
mod tests;
