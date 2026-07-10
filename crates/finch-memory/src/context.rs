use crate::retrieval::SpanSearchHit;
use crate::store::AnswerReadyStateProjection;
use crate::types::{
    canonical_slot_part, ArtifactRecord, ClaimKind, ClaimPolarity, ClaimRecord,
    CorrectionOperation, CorrectionRecord, EntityRecord, MemoryId, MemoryStatus, ProfileRecord,
    SetStateRecord,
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
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CompiledMemoryContext {
    pub body: String,
    pub estimated_tokens: usize,
    pub budget: usize,
    pub included: Vec<ContextItem>,
    pub truncated: bool,
}

pub fn build_context(hits: &[SpanSearchHit], options: ContextOptions) -> CompiledMemoryContext {
    let items = hits.iter().map(|hit| {
        (
            hit.span.id.clone(),
            "span",
            render_hit(hit, options.include_provenance),
        )
    });
    build_rendered_context(items, options.token_budget)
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
    build_query_state_context_with_raw_reserve(
        profiles,
        &projection.claims,
        &projection.set_states,
        &projection.entities,
        &projection.corrections,
        artifacts,
        hits,
        options,
    )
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
    let mut items = Vec::new();
    let hit_ids = hits
        .iter()
        .map(|hit| hit.span.id.as_str())
        .collect::<HashSet<_>>();
    for claim in claims {
        if admit_sourced_claims || claim_is_grounded_in_hits(claim, &hit_ids) {
            items.push((
                claim.id.clone(),
                claim_context_kind(claim),
                render_claim(claim, options.include_provenance),
            ));
        }
    }
    for correction in corrections {
        if matches!(correction.status, MemoryStatus::Active) {
            items.push((
                correction.id.clone(),
                correction_context_kind(correction),
                render_correction(correction, options.include_provenance),
            ));
        }
    }
    for profile in profiles {
        items.push((
            profile.id.clone(),
            "profile",
            render_profile(profile, options.include_provenance),
        ));
    }
    for artifact in artifacts {
        items.push((
            artifact.id.clone(),
            "artifact",
            render_artifact(artifact, options.include_provenance),
        ));
    }
    for hit in hits {
        items.push((
            hit.span.id.clone(),
            "span",
            render_hit(hit, options.include_provenance),
        ));
    }
    build_rendered_context(items, options.token_budget)
}

fn build_query_state_context_with_raw_reserve(
    profiles: &[ProfileRecord],
    claims: &[ClaimRecord],
    set_states: &[SetStateRecord],
    entities: &[EntityRecord],
    corrections: &[CorrectionRecord],
    artifacts: &[ArtifactRecord],
    hits: &[SpanSearchHit],
    options: ContextOptions,
) -> CompiledMemoryContext {
    let mut items = Vec::new();
    let mut state_items = Vec::new();
    let mut support_span_ids = HashSet::new();
    let alias_map = entity_alias_map(entities);

    for (order, subject_key, id, rendered) in
        render_entity_state_cards(claims, &alias_map, options.include_provenance)
    {
        state_items.push((
            state_context_priority("state_entity_card"),
            order,
            id,
            "state_entity_card",
            rendered,
            Some(subject_key),
        ));
    }

    let mut set_claims =
        BTreeMap::<(Option<String>, Option<String>, u8), Vec<(usize, &ClaimRecord)>>::new();
    for (order, claim) in claims.iter().enumerate() {
        support_span_ids.extend(claim.source_span_ids.iter().cloned());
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
        ));
    }
    for ((subject, predicate, _), claims) in set_claims {
        let first_order = claims.iter().map(|(order, _)| *order).min().unwrap_or(0);
        let claims = claims
            .into_iter()
            .map(|(_, claim)| claim)
            .collect::<Vec<_>>();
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
        ));
    }
    for (order, set_state) in set_states.iter().enumerate() {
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
        ));
    }
    for (order, correction) in corrections.iter().enumerate() {
        if matches!(correction.status, MemoryStatus::Active) {
            let kind = correction_context_kind(correction);
            state_items.push((
                state_context_priority(kind),
                claims.len() + order,
                correction.id.clone(),
                kind,
                render_correction(correction, options.include_provenance),
                None,
            ));
        }
    }
    state_items.sort_by_key(|(priority, order, _, _, _, _)| (*priority, *order));
    items.extend(
        state_items
            .into_iter()
            .map(
                |(_, _, id, kind, rendered, subject_key)| RenderedContextItem {
                    id,
                    kind,
                    rendered,
                    subject_key,
                },
            ),
    );

    let raw_start = items.len();
    let mut supporting_hits = hits
        .iter()
        .filter(|hit| support_span_ids.contains(&hit.span.id))
        .collect::<Vec<_>>();
    sort_hits_chronologically(&mut supporting_hits);
    for hit in supporting_hits {
        items.push(
            (
                hit.span.id.clone(),
                "span",
                render_hit(hit, options.include_provenance),
            )
                .into(),
        );
    }

    let mut raw_hits = hits.iter().collect::<Vec<_>>();
    sort_hits_chronologically(&mut raw_hits);
    for hit in raw_hits {
        items.push(
            (
                hit.span.id.clone(),
                "span",
                render_hit(hit, options.include_provenance),
            )
                .into(),
        );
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

    build_rendered_context_with_raw_reserve(items, options.token_budget, raw_start)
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
        "state_tombstone" | "state_unsupported" | "state_derived" | "state_current" | "state_set"
    )
}

pub fn estimate_tokens(text: &str) -> usize {
    let by_words = text.split_whitespace().count();
    let by_chars = text.chars().count().div_ceil(4);
    by_words.max(by_chars).max(1)
}

#[cfg(test)]
mod tests;
