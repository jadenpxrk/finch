use crate::retrieval::SpanSearchHit;
use crate::types::{
    canonical_slot_part, ArtifactRecord, ClaimKind, ClaimPolarity, ClaimRecord,
    CorrectionOperation, CorrectionRecord, EntityRecord, MemoryId, MemoryStatus, ProfileRecord,
};
use serde::{Deserialize, Serialize};
use std::borrow::Cow;
use std::collections::{BTreeMap, BTreeSet, HashSet};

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
        entities,
        corrections,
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

struct RenderedContextItem {
    id: MemoryId,
    kind: &'static str,
    rendered: String,
    subject_key: Option<String>,
}

impl From<(MemoryId, &'static str, String)> for RenderedContextItem {
    fn from((id, kind, rendered): (MemoryId, &'static str, String)) -> Self {
        Self {
            id,
            kind,
            rendered,
            subject_key: None,
        }
    }
}

fn build_rendered_context_with_raw_reserve(
    items: Vec<RenderedContextItem>,
    token_budget: usize,
    raw_start: usize,
) -> CompiledMemoryContext {
    let raw_reserve = items
        .iter()
        .skip(raw_start)
        .map(|item| estimate_tokens(&item.rendered))
        .next()
        .map(|tokens| tokens.min(token_budget / 2))
        .unwrap_or(0);
    let mut seen = HashSet::new();
    let mut subjects_with_specific_state = HashSet::new();
    let mut included = Vec::new();
    let mut body = String::new();
    let mut used = 0usize;
    let mut truncated = false;

    for (idx, item) in items.into_iter().enumerate() {
        if item.kind == "state_entity_card"
            && item
                .subject_key
                .as_ref()
                .is_some_and(|subject_key| subjects_with_specific_state.contains(subject_key))
        {
            continue;
        }
        if !seen.insert(item.id.clone()) {
            continue;
        }
        let tokens = estimate_tokens(&item.rendered);
        let limit = if idx < raw_start {
            token_budget.saturating_sub(raw_reserve)
        } else {
            token_budget
        };
        if used + tokens > limit {
            truncated = true;
            continue;
        }
        used += tokens;
        body.push_str(&item.rendered);
        body.push('\n');
        if is_specific_state_kind(item.kind) {
            if let Some(subject_key) = &item.subject_key {
                subjects_with_specific_state.insert(subject_key.clone());
            }
        }
        included.push(ContextItem {
            id: item.id,
            kind: item.kind.to_string(),
            estimated_tokens: tokens,
        });
    }

    CompiledMemoryContext {
        body,
        estimated_tokens: used,
        budget: token_budget,
        included,
        truncated,
    }
}

fn build_rendered_context(
    items: impl IntoIterator<Item = (MemoryId, &'static str, String)>,
    token_budget: usize,
) -> CompiledMemoryContext {
    let mut seen = HashSet::new();
    let mut included = Vec::new();
    let mut body = String::new();
    let mut used = 0usize;
    let mut truncated = false;

    for (id, kind, rendered) in items {
        if !seen.insert(id.clone()) {
            continue;
        }
        let tokens = estimate_tokens(&rendered);
        if used + tokens > token_budget {
            truncated = true;
            if included.is_empty() && token_budget > 0 {
                let clipped = clip_to_budget(&rendered, token_budget);
                let clipped_tokens = estimate_tokens(&clipped);
                body.push_str(&clipped);
                included.push(ContextItem {
                    id,
                    kind: kind.to_string(),
                    estimated_tokens: clipped_tokens,
                });
                used += clipped_tokens;
            }
            break;
        }
        body.push_str(&rendered);
        body.push('\n');
        included.push(ContextItem {
            id,
            kind: kind.to_string(),
            estimated_tokens: tokens,
        });
        used += tokens;
    }

    CompiledMemoryContext {
        body,
        estimated_tokens: used,
        budget: token_budget,
        included,
        truncated,
    }
}

fn render_entity_state_cards(
    claims: &[ClaimRecord],
    alias_map: &BTreeMap<String, (String, String)>,
    include_provenance: bool,
) -> Vec<(usize, String, String, String)> {
    let mut groups = BTreeMap::<String, (usize, String, Vec<&ClaimRecord>)>::new();
    for (order, claim) in claims.iter().enumerate() {
        if matches!(claim.claim_kind, ClaimKind::Constraint) {
            continue;
        }
        let Some(subject) = claim.subject.as_deref() else {
            continue;
        };
        let subject_key = canonical_slot_part(subject);
        if subject_key.is_empty() {
            continue;
        }
        let (group_key, display_subject) = alias_map
            .get(&subject_key)
            .cloned()
            .unwrap_or_else(|| (subject_key, subject.to_string()));
        groups
            .entry(group_key)
            .and_modify(|(_, _, grouped)| grouped.push(claim))
            .or_insert_with(|| (order, display_subject, vec![claim]));
    }

    groups
        .into_iter()
        .map(|(subject_key, (order, subject, claims))| {
            let id = format!("entity_state:{}", canonical_slot_part(&subject));
            (
                order,
                subject_key,
                id.clone(),
                render_entity_state_card(&id, &subject, &claims, include_provenance),
            )
        })
        .collect()
}

fn entity_alias_map(entities: &[EntityRecord]) -> BTreeMap<String, (String, String)> {
    let mut out = BTreeMap::new();
    let mut ambiguous = BTreeSet::new();
    for entity in entities {
        if !matches!(entity.status, MemoryStatus::Active) || entity.source_claim_ids.is_empty() {
            continue;
        }
        let canonical_key = canonical_slot_part(&entity.canonical_name);
        if canonical_key.is_empty() {
            continue;
        }
        insert_entity_alias(
            &mut out,
            &mut ambiguous,
            canonical_key.clone(),
            (canonical_key.clone(), entity.canonical_name.clone()),
        );
        for alias in &entity.aliases {
            let alias_key = canonical_slot_part(alias);
            if !alias_key.is_empty() {
                insert_entity_alias(
                    &mut out,
                    &mut ambiguous,
                    alias_key,
                    (canonical_key.clone(), entity.canonical_name.clone()),
                );
            }
        }
    }
    out
}

fn insert_entity_alias(
    aliases: &mut BTreeMap<String, (String, String)>,
    ambiguous: &mut BTreeSet<String>,
    alias_key: String,
    target: (String, String),
) {
    if ambiguous.contains(&alias_key) {
        return;
    }
    if let Some(existing) = aliases.get(&alias_key) {
        if existing.0 != target.0 {
            aliases.remove(&alias_key);
            ambiguous.insert(alias_key);
        }
        return;
    }
    aliases.insert(alias_key, target);
}

fn render_entity_state_card(
    id: &str,
    subject: &str,
    claims: &[&ClaimRecord],
    include_provenance: bool,
) -> String {
    let mut current = Vec::new();
    let mut derived = Vec::new();
    let mut unsupported = Vec::new();
    let mut tombstoned = Vec::new();
    let mut sets = BTreeMap::<(String, u8), (String, ClaimKind, Vec<String>)>::new();
    let mut claim_ids = BTreeSet::new();
    let mut source_span_ids = BTreeSet::new();

    for claim in claims {
        claim_ids.insert(claim.id.as_str());
        source_span_ids.extend(claim.source_span_ids.iter().map(String::as_str));
        let predicate = claim.predicate.as_deref().unwrap_or("value");
        match claim_context_kind(claim) {
            "state_tombstone" => tombstoned.push(format!("- {predicate}: deleted/not current")),
            "state_unsupported" => {
                unsupported.push(format!("- {predicate}: no current supported value"))
            }
            "state_derived" => derived.push(format!(
                "- {predicate}: {}",
                claim.object_value.as_deref().unwrap_or("derived")
            )),
            "state_set" if is_active_set_claim(claim) => {
                let key = (
                    canonical_slot_part(predicate),
                    set_claim_kind_key(claim.claim_kind),
                );
                let entry = sets
                    .entry(key)
                    .or_insert_with(|| (predicate.to_string(), claim.claim_kind, Vec::new()));
                if let Some(value) = claim.object_value.as_deref() {
                    entry.2.push(value.to_string());
                }
            }
            "state_current" => current.push(format!(
                "- {predicate}: {}",
                claim.object_value.as_deref().unwrap_or("current")
            )),
            _ => {}
        }
    }

    let mut out = if include_provenance {
        format!(
            "### EntityStateCard {id}\nstate_status: active\nentity: {subject:?}\nclaim_ids: {:?}\nsource_span_ids: {:?}\n",
            claim_ids.into_iter().collect::<Vec<_>>(),
            source_span_ids.into_iter().collect::<Vec<_>>(),
        )
    } else {
        format!("### EntityStateCard {id}\nentity: {subject}\n")
    };

    append_card_section(&mut out, "Current slots", &current);
    append_card_section(&mut out, "Derived slots", &derived);
    append_card_section(&mut out, "Unsupported slots", &unsupported);
    append_card_section(&mut out, "Tombstoned slots", &tombstoned);

    if !sets.is_empty() {
        out.push_str("\nSet slots:\n");
        for (_, (predicate, kind, members)) in sets {
            out.push_str(&format!(
                "- {predicate} [{kind:?}]: {}\n",
                members.join(", ")
            ));
        }
    }
    out
}

fn append_card_section(out: &mut String, title: &str, lines: &[String]) {
    if lines.is_empty() {
        return;
    }
    out.push('\n');
    out.push_str(title);
    out.push_str(":\n");
    for line in lines {
        out.push_str(line);
        out.push('\n');
    }
}

pub fn estimate_tokens(text: &str) -> usize {
    let by_words = text.split_whitespace().count();
    let by_chars = text.chars().count().div_ceil(4);
    by_words.max(by_chars).max(1)
}

fn render_hit(hit: &SpanSearchHit, include_provenance: bool) -> String {
    render_span_text(hit, Cow::Borrowed(&hit.span.text), include_provenance)
}

fn render_span_text(hit: &SpanSearchHit, text: Cow<'_, str>, include_provenance: bool) -> String {
    let span = &hit.span;
    if include_provenance {
        format!(
            "### Memory {}\nsource_type: {:?}\nsource_id: {}\nspan_index: {}\nscore: {:.4}\nvalid_from_ms: {:?}\nvalid_to_ms: {:?}\n\n{}\n",
            span.id,
            span.source_type,
            span.source_id,
            span.span_index,
            hit.score,
            span.valid_from_ms,
            span.valid_to_ms,
            text
        )
    } else {
        format!("### Memory {}\n{}\n", span.id, text)
    }
}

fn render_profile(profile: &ProfileRecord, include_provenance: bool) -> String {
    if include_provenance {
        format!(
            "### Profile {}\nkey: {}\nsubject_id: {:?}\ngenerated_at_ms: {}\nvalid_from_ms: {:?}\nvalid_to_ms: {:?}\nevidence_claim_ids: {:?}\nsource_span_ids: {:?}\n\n{}\n",
            profile.id,
            profile.profile_key,
            profile.subject_id,
            profile.generated_at_ms,
            profile.valid_from_ms,
            profile.valid_to_ms,
            profile.evidence_claim_ids,
            profile.source_span_ids,
            profile.profile_text
        )
    } else {
        format!(
            "### Profile {}\n{}: {}\n",
            profile.id, profile.profile_key, profile.profile_text
        )
    }
}

fn render_claim(claim: &ClaimRecord, include_provenance: bool) -> String {
    let title = claim_context_title(claim);
    if !matches!(claim.status, MemoryStatus::Active)
        || matches!(claim_context_kind(claim), "state_unsupported")
    {
        return if include_provenance {
            format!(
                "### {title} {}\nstate_status: {}\nsubject: {:?}\npredicate: {:?}\nobserved_at_ms: {}\nvalid_from_ms: {:?}\nvalid_to_ms: {:?}\nsource_span_ids: {:?}\nsource_episode_ids: {:?}\n\n{}\n",
                claim.id,
                claim.status.as_str(),
                claim.subject,
                claim.predicate,
                claim.observed_at_ms,
                claim.valid_from_ms,
                claim.valid_to_ms,
                claim.source_span_ids,
                claim.source_episode_ids,
                unsupported_state_text(),
            )
        } else {
            format!("### {title} {}\n{}\n", claim.id, unsupported_state_text())
        };
    }
    if include_provenance {
        format!(
            "### {title} {}\nstate_status: {}\nkind: {:?}\nsubject: {:?}\npredicate: {:?}\nobject: {:?}\nobserved_at_ms: {}\nvalid_from_ms: {:?}\nvalid_to_ms: {:?}\nsource_span_ids: {:?}\nsource_episode_ids: {:?}\n\n{}\n",
            claim.id,
            claim.status.as_str(),
            claim.claim_kind,
            claim.subject,
            claim.predicate,
            claim.object_value,
            claim.observed_at_ms,
            claim.valid_from_ms,
            claim.valid_to_ms,
            claim.source_span_ids,
            claim.source_episode_ids,
            claim.claim_text
        )
    } else {
        format!("### {title} {}\n{}\n", claim.id, claim.claim_text)
    }
}

fn unsupported_state_text() -> &'static str {
    "This slot has no current supported value. Stale historical evidence must not be treated as current. If asked for the current value, state that current support is insufficient."
}

fn render_set_claims(claims: &[&ClaimRecord], include_provenance: bool) -> String {
    let first = claims[0];
    let members = claims
        .iter()
        .filter_map(|claim| claim.object_value.as_deref())
        .collect::<Vec<_>>();
    let member_text = members.join(", ");
    if include_provenance {
        let claim_ids = claims
            .iter()
            .map(|claim| claim.id.as_str())
            .collect::<Vec<_>>();
        let source_span_ids = claims
            .iter()
            .flat_map(|claim| claim.source_span_ids.iter().map(String::as_str))
            .collect::<Vec<_>>();
        let source_episode_ids = claims
            .iter()
            .flat_map(|claim| claim.source_episode_ids.iter().map(String::as_str))
            .collect::<Vec<_>>();
        format!(
            "### SetState {}\nstate_status: active\nkind: {:?}\nsubject: {:?}\npredicate: {:?}\nmembers: {:?}\nclaim_ids: {:?}\nsource_span_ids: {:?}\nsource_episode_ids: {:?}\n\nCurrent members: {}\n",
            set_state_id(
                first.subject.as_deref(),
                first.predicate.as_deref(),
                first.claim_kind
            ),
            first.claim_kind,
            first.subject,
            first.predicate,
            members,
            claim_ids,
            source_span_ids,
            source_episode_ids,
            member_text
        )
    } else {
        format!(
            "### SetState {}\nCurrent members: {}\n",
            set_state_id(
                first.subject.as_deref(),
                first.predicate.as_deref(),
                first.claim_kind
            ),
            member_text
        )
    }
}

fn is_active_set_claim(claim: &ClaimRecord) -> bool {
    matches!(claim.status, MemoryStatus::Active)
        && matches!(claim.polarity, ClaimPolarity::Affirmative)
        && claim.asserted_by != "extractor_derived"
        && matches!(claim.claim_kind, ClaimKind::Relationship | ClaimKind::Event)
}

fn set_claim_kind_key(claim_kind: ClaimKind) -> u8 {
    match claim_kind {
        ClaimKind::Relationship => 0,
        ClaimKind::Event => 1,
        _ => 2,
    }
}

fn set_state_id(subject: Option<&str>, predicate: Option<&str>, claim_kind: ClaimKind) -> String {
    let canonical_subject = canonical_slot_part(subject.unwrap_or(""));
    let canonical_predicate = canonical_slot_part(predicate.unwrap_or(""));
    format!(
        "set_state:{claim_kind:?}:{}:{}",
        canonical_subject, canonical_predicate
    )
}

fn render_correction(correction: &CorrectionRecord, include_provenance: bool) -> String {
    let title = correction_context_title(correction);
    let state = correction_state_text(correction.operation);
    if include_provenance {
        format!(
            "### {title} {}\noperation: {:?}\ntarget_type: {}\ntarget_ids: {:?}\neffective_at_ms: {}\napplies_valid_from_ms: {:?}\napplies_valid_to_ms: {:?}\n\n{state}\n",
            correction.id,
            correction.operation,
            correction.target_type,
            correction.target_ids,
            correction.effective_at_ms,
            correction.applies_valid_from_ms,
            correction.applies_valid_to_ms,
        )
    } else {
        format!("### {title} {}\n{state}\n", correction.id)
    }
}

fn claim_context_kind(claim: &ClaimRecord) -> &'static str {
    if matches!(
        claim.status,
        MemoryStatus::Tombstoned | MemoryStatus::Redacted
    ) {
        return "state_tombstone";
    }
    if !matches!(claim.status, MemoryStatus::Active)
        || matches!(claim.polarity, ClaimPolarity::Uncertain)
    {
        return "state_unsupported";
    }
    if claim.asserted_by == "extractor_derived" {
        return "state_derived";
    }
    match claim.claim_kind {
        ClaimKind::Relationship | ClaimKind::Event => "state_set",
        ClaimKind::Constraint => "state_rule",
        _ => "state_current",
    }
}

fn claim_context_title(claim: &ClaimRecord) -> &'static str {
    match claim_context_kind(claim) {
        "state_tombstone" => "TombstoneState",
        "state_unsupported" => "UnsupportedState",
        "state_derived" => "DerivedState",
        "state_set" => "SetState",
        "state_rule" => "StateRule",
        _ => "CurrentState",
    }
}

fn correction_context_kind(correction: &CorrectionRecord) -> &'static str {
    match correction.operation {
        CorrectionOperation::Tombstone | CorrectionOperation::Forget => "state_tombstone",
        CorrectionOperation::Retract
        | CorrectionOperation::Replace
        | CorrectionOperation::MarkStale => "state_unsupported",
        CorrectionOperation::Restore => "state_restore",
        CorrectionOperation::Assert | CorrectionOperation::Merge | CorrectionOperation::Split => {
            "state_change"
        }
    }
}

fn state_context_priority(kind: &str) -> u8 {
    match kind {
        "state_tombstone" => 0,
        "state_unsupported" => 1,
        "state_derived" => 2,
        "state_current" => 3,
        "state_set" => 4,
        "state_entity_card" => 5,
        "state_rule" => 6,
        _ => 7,
    }
}

fn correction_context_title(correction: &CorrectionRecord) -> &'static str {
    match correction_context_kind(correction) {
        "state_tombstone" => "TombstoneState",
        "state_unsupported" => "UnsupportedState",
        "state_restore" => "RestoredState",
        _ => "StateChange",
    }
}

fn correction_state_text(operation: CorrectionOperation) -> &'static str {
    match operation {
        CorrectionOperation::Tombstone | CorrectionOperation::Forget => {
            "Matching memory is deleted and must not be treated as current."
        }
        CorrectionOperation::Retract
        | CorrectionOperation::Replace
        | CorrectionOperation::MarkStale => {
            "Matching memory is stale or unsupported unless a later active value is present."
        }
        CorrectionOperation::Restore => "Matching memory is restored.",
        CorrectionOperation::Assert | CorrectionOperation::Merge | CorrectionOperation::Split => {
            "Matching memory state changed."
        }
    }
}

fn render_artifact(artifact: &ArtifactRecord, include_provenance: bool) -> String {
    if include_provenance {
        format!(
            "### Artifact {}\nkind: {:?}\ntitle: {}\nuri: {:?}\nblob_ref: {:?}\nmime_type: {:?}\nvalid_from_ms: {:?}\nvalid_to_ms: {:?}\nextracted_text_ref: {:?}\n\n{}\n",
            artifact.id,
            artifact.artifact_kind,
            artifact.title,
            artifact.uri,
            artifact.blob_ref,
            artifact.mime_type,
            artifact.valid_from_ms,
            artifact.valid_to_ms,
            artifact.extracted_text_ref,
            artifact.metadata_json.as_deref().unwrap_or("")
        )
    } else {
        format!("### Artifact {}\n{}\n", artifact.id, artifact.title)
    }
}

fn clip_to_budget(text: &str, budget: usize) -> String {
    if budget == 0 {
        return String::new();
    }
    let mut out = String::new();
    for word in text.split_whitespace() {
        let candidate = if out.is_empty() {
            word.to_string()
        } else {
            format!("{out} {word}")
        };
        if estimate_tokens(&candidate) > budget {
            break;
        }
        out = candidate;
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::retrieval::SpanSearchHit;
    use crate::types::{
        ArtifactKind, ArtifactRecord, ClaimKind, ClaimPolarity, ClaimRecord, MemoryScope,
        MemoryStatus, ProfileRecord, SourceType, SpanRecord, Visibility,
    };

    fn hit(id: &str, score: f32, text: &str) -> SpanSearchHit {
        hit_at(id, score, text, 0)
    }

    fn hit_at(id: &str, score: f32, text: &str, valid_from_ms: i64) -> SpanSearchHit {
        SpanSearchHit {
            score,
            span: SpanRecord {
                id: id.to_string(),
                scope: MemoryScope::new("default"),
                status: MemoryStatus::Active,
                visibility: Visibility::Private,
                policy_tags: Vec::new(),
                source_type: SourceType::Episode,
                source_id: "ep_1".to_string(),
                byte_start: 0,
                byte_end: text.len() as i64,
                char_start: 0,
                char_end: text.chars().count() as i64,
                token_start: None,
                token_end: None,
                span_index: 0,
                text: text.to_string(),
                text_hash: id.to_string(),
                chunker_version: "test".to_string(),
                embedding_model: None,
                embedding_version: None,
                lexical_text: text.to_lowercase(),
                created_at_ms: 0,
                valid_from_ms: Some(valid_from_ms),
                valid_to_ms: None,
                provenance: Vec::new(),
            },
        }
    }

    fn claim(
        id: &str,
        subject: &str,
        predicate: &str,
        object_value: Option<&str>,
        text: &str,
        observed_at_ms: i64,
    ) -> ClaimRecord {
        ClaimRecord {
            id: id.to_string(),
            scope: MemoryScope::new("default"),
            status: MemoryStatus::Active,
            visibility: Visibility::Private,
            policy_tags: Vec::new(),
            claim_text: text.to_string(),
            subject: Some(subject.to_string()),
            predicate: Some(predicate.to_string()),
            object_value: object_value.map(str::to_string),
            claim_kind: ClaimKind::Fact,
            polarity: ClaimPolarity::Affirmative,
            source_span_ids: Vec::new(),
            source_episode_ids: Vec::new(),
            asserted_by: "extractor".to_string(),
            extractor_version: None,
            confidence: Some(1.0),
            observed_at_ms,
            valid_from_ms: Some(observed_at_ms),
            valid_to_ms: None,
            correction_ids: Vec::new(),
        }
    }

    fn entity(id: &str, canonical_name: &str, aliases: &[&str]) -> EntityRecord {
        EntityRecord {
            id: id.to_string(),
            scope: MemoryScope::new("default"),
            status: MemoryStatus::Active,
            visibility: Visibility::Private,
            policy_tags: Vec::new(),
            entity_type: "thing".to_string(),
            canonical_name: canonical_name.to_string(),
            aliases: aliases.iter().map(|alias| alias.to_string()).collect(),
            source_claim_ids: vec!["claim_source".to_string()],
            merge_parent_ids: Vec::new(),
            split_from_id: None,
            confidence: Some(1.0),
        }
    }

    #[test]
    fn build_context_dedupes_and_respects_budget() {
        let hits = vec![
            hit("a", 1.0, "alpha beta gamma"),
            hit("a", 0.9, "duplicate"),
            hit("b", 0.8, "delta epsilon zeta"),
        ];
        let compiled = build_context(
            &hits,
            ContextOptions {
                token_budget: 45,
                include_provenance: false,
            },
        );
        assert_eq!(compiled.included.len(), 2);
        assert_eq!(compiled.included[0].id, "a");
        assert_eq!(compiled.included[0].kind, "span");
        assert_eq!(compiled.included[1].id, "b");
        assert_eq!(compiled.included[1].kind, "span");
        assert!(!compiled.body.contains("duplicate"));
    }

    #[test]
    fn build_context_clips_first_item_when_budget_is_tiny() {
        let hits = vec![hit("a", 1.0, "one two three four five six")];
        let compiled = build_context(
            &hits,
            ContextOptions {
                token_budget: 3,
                include_provenance: false,
            },
        );
        assert!(compiled.truncated);
        assert_eq!(compiled.included.len(), 1);
        assert_eq!(compiled.included[0].kind, "span");
        assert!(compiled.estimated_tokens <= 3);
    }

    #[test]
    fn build_context_preserves_rank_order_when_all_hits_fit() {
        let hits = vec![
            hit(
                "long",
                1.0,
                "one two three four five six seven eight nine ten",
            ),
            hit("short", 0.8, "needle"),
        ];
        let compiled = build_context(
            &hits,
            ContextOptions {
                token_budget: 100,
                include_provenance: false,
            },
        );
        assert_eq!(compiled.included[0].id, "long");
        assert_eq!(compiled.included[1].id, "short");
        assert!(!compiled.truncated);
    }

    #[test]
    fn build_typed_context_packs_state_before_evidence() {
        let profile = ProfileRecord {
            id: "profile_1".to_string(),
            scope: MemoryScope::new("default"),
            status: MemoryStatus::Active,
            visibility: Visibility::Private,
            policy_tags: Vec::new(),
            subject_id: Some("user".to_string()),
            profile_key: "style".to_string(),
            profile_text: "Use exact IDs.".to_string(),
            value_json: None,
            evidence_claim_ids: Vec::new(),
            source_span_ids: Vec::new(),
            generated_at_ms: 10,
            generator_version: "manual".to_string(),
            valid_from_ms: Some(10),
            valid_to_ms: None,
            correction_watermark: 0,
        };
        let claim = ClaimRecord {
            id: "claim_1".to_string(),
            scope: MemoryScope::new("default"),
            status: MemoryStatus::Active,
            visibility: Visibility::Private,
            policy_tags: Vec::new(),
            claim_text: "Ticket ABC-123 matters.".to_string(),
            subject: Some("ticket".to_string()),
            predicate: Some("matters".to_string()),
            object_value: Some("ABC-123".to_string()),
            claim_kind: ClaimKind::Fact,
            polarity: ClaimPolarity::Affirmative,
            source_span_ids: Vec::new(),
            source_episode_ids: Vec::new(),
            asserted_by: "user".to_string(),
            extractor_version: None,
            confidence: Some(1.0),
            observed_at_ms: 11,
            valid_from_ms: Some(11),
            valid_to_ms: None,
            correction_ids: Vec::new(),
        };
        let artifact = ArtifactRecord {
            id: "artifact_1".to_string(),
            scope: MemoryScope::new("default"),
            status: MemoryStatus::Active,
            visibility: Visibility::Private,
            policy_tags: Vec::new(),
            artifact_kind: ArtifactKind::File,
            title: "runbook.md".to_string(),
            uri: Some("file:///runbook.md".to_string()),
            blob_ref: None,
            mime_type: Some("text/markdown".to_string()),
            content_hash: "hash".to_string(),
            source_created_at_ms: None,
            source_modified_at_ms: None,
            created_at_ms: 12,
            ingested_at_ms: 12,
            valid_from_ms: Some(12),
            valid_to_ms: None,
            extracted_text_ref: Some("span_1".to_string()),
            metadata_json: None,
        };
        let compiled = build_typed_context(
            &[profile],
            &[claim],
            &[artifact],
            &[hit("span_1", 0.9, "Raw evidence.")],
            ContextOptions {
                token_budget: 200,
                include_provenance: false,
            },
        );
        assert!(
            compiled.body.find("Ticket ABC-123").unwrap()
                < compiled.body.find("Use exact IDs").unwrap()
        );
        assert!(
            compiled.body.find("runbook.md").unwrap() < compiled.body.find("Raw evidence").unwrap()
        );
        assert_eq!(compiled.included.len(), 4);
        assert_eq!(compiled.included[0].kind, "state_current");
        assert_eq!(compiled.included[1].kind, "profile");
        assert_eq!(compiled.included[2].kind, "artifact");
        assert_eq!(compiled.included[3].kind, "span");
    }

    #[test]
    fn sourced_state_without_retrieved_evidence_does_not_crowd_out_hits() {
        let relevant = ClaimRecord {
            id: "claim_relevant".to_string(),
            scope: MemoryScope::new("default"),
            status: MemoryStatus::Active,
            visibility: Visibility::Private,
            policy_tags: Vec::new(),
            claim_text: "Project status is green.".to_string(),
            subject: Some("project".to_string()),
            predicate: Some("status".to_string()),
            object_value: Some("green".to_string()),
            claim_kind: ClaimKind::Fact,
            polarity: ClaimPolarity::Affirmative,
            source_span_ids: vec!["span_hit".to_string()],
            source_episode_ids: vec!["episode_project".to_string()],
            asserted_by: "extractor".to_string(),
            extractor_version: None,
            confidence: Some(1.0),
            observed_at_ms: 10,
            valid_from_ms: Some(10),
            valid_to_ms: None,
            correction_ids: Vec::new(),
        };
        let mut unrelated = relevant.clone();
        unrelated.id = "claim_unrelated".to_string();
        unrelated.claim_text =
            "Unrelated preferences about office snacks, meeting rooms, and parking passes."
                .to_string();
        unrelated.subject = Some("office".to_string());
        unrelated.predicate = Some("preferences".to_string());
        unrelated.object_value = Some("snacks rooms parking".to_string());
        unrelated.source_span_ids = vec!["span_other".to_string()];
        unrelated.source_episode_ids = vec!["episode_office".to_string()];

        let compiled = build_typed_context(
            &[],
            &[relevant, unrelated],
            &[],
            &[hit("span_hit", 0.9, "Raw project evidence.")],
            ContextOptions {
                token_budget: 32,
                include_provenance: false,
            },
        );

        let ids = compiled
            .included
            .iter()
            .map(|item| item.id.as_str())
            .collect::<Vec<_>>();
        assert_eq!(ids, vec!["claim_relevant", "span_hit"]);
        assert!(!compiled.truncated);
        assert!(!compiled.body.contains("office snacks"));
    }

    #[test]
    fn query_state_context_admits_query_selected_sourced_state() {
        let claim = ClaimRecord {
            id: "claim_project_status".to_string(),
            scope: MemoryScope::new("default"),
            status: MemoryStatus::Active,
            visibility: Visibility::Private,
            policy_tags: Vec::new(),
            claim_text: "Project status is green.".to_string(),
            subject: Some("project".to_string()),
            predicate: Some("status".to_string()),
            object_value: Some("green".to_string()),
            claim_kind: ClaimKind::Fact,
            polarity: ClaimPolarity::Affirmative,
            source_span_ids: vec!["span_source".to_string()],
            source_episode_ids: vec!["episode_project".to_string()],
            asserted_by: "extractor".to_string(),
            extractor_version: None,
            confidence: Some(1.0),
            observed_at_ms: 10,
            valid_from_ms: Some(10),
            valid_to_ms: None,
            correction_ids: Vec::new(),
        };

        let compiled = build_query_state_context(
            &[],
            &[claim],
            &[],
            &[],
            &[hit("span_hit", 0.9, "Raw project planning notes.")],
            ContextOptions {
                token_budget: 100,
                include_provenance: false,
            },
        );

        let ids = compiled
            .included
            .iter()
            .map(|item| item.id.as_str())
            .collect::<Vec<_>>();
        assert_eq!(ids, vec!["claim_project_status", "span_hit"]);
        assert!(compiled.body.contains("Project status is green."));
        assert!(!compiled
            .body
            .contains("EntityStateCard entity_state:project"));
    }

    #[test]
    fn entity_state_card_remains_when_specific_state_does_not_fit() {
        let small = claim(
            "claim_project_status",
            "project",
            "status",
            Some("green"),
            "Project status is green.",
            10,
        );
        let huge_text = "Dashboard notes. ".repeat(400);
        let huge = claim(
            "claim_dashboard_owner",
            "dashboard",
            "owner",
            Some("Dana"),
            &huge_text,
            20,
        );

        let compiled = build_query_state_context(
            &[],
            &[small, huge],
            &[],
            &[],
            &[],
            ContextOptions {
                token_budget: 140,
                include_provenance: false,
            },
        );

        let ids = compiled
            .included
            .iter()
            .map(|item| item.id.as_str())
            .collect::<Vec<_>>();
        assert!(ids.contains(&"claim_project_status"));
        assert!(!ids.contains(&"entity_state:project"));
        assert!(!ids.contains(&"claim_dashboard_owner"));
        assert!(ids.contains(&"entity_state:dashboard"));
    }

    #[test]
    fn ambiguous_entity_alias_collision_fails_closed() {
        let aliases = entity_alias_map(&[
            entity("entity_alpha", "Alpha project", &["shared project"]),
            entity("entity_beta", "Beta project", &["shared project"]),
        ]);

        assert!(!aliases.contains_key("shared project"));
        assert_eq!(
            aliases.get("alpha project").map(|(key, _)| key.as_str()),
            Some("alpha project")
        );
        assert_eq!(
            aliases.get("beta project").map(|(key, _)| key.as_str()),
            Some("beta project")
        );
    }

    #[test]
    fn current_question_packs_current_state_before_stale_raw_evidence() {
        let current_owner = claim(
            "claim_current_owner",
            "project",
            "owner",
            Some("Dana"),
            "Project owner is Dana.",
            20,
        );

        let compiled = build_query_state_context(
            &[],
            &[current_owner],
            &[],
            &[],
            &[
                hit_at("span_old_owner", 0.9, "Project owner used to be Eli.", 10),
                hit_at("span_new_owner", 0.8, "Project owner is Dana.", 20),
            ],
            ContextOptions {
                token_budget: 200,
                include_provenance: false,
            },
        );

        let ids = compiled
            .included
            .iter()
            .map(|item| item.id.as_str())
            .collect::<Vec<_>>();
        assert_eq!(ids[0], "claim_current_owner");
        assert_eq!(ids[1], "span_old_owner");
        assert!(!compiled
            .body
            .contains("EntityStateCard entity_state:project"));
        assert!(
            compiled.body.find("Project owner is Dana.").unwrap()
                < compiled.body.find("Project owner used to be Eli.").unwrap()
        );
    }

    #[test]
    fn historical_raw_owner_evidence_is_preserved_chronologically_with_state() {
        let current_owner = claim(
            "claim_current_owner",
            "project",
            "owner",
            Some("Dana"),
            "Project owner is Dana.",
            20,
        );

        let compiled = build_query_state_context(
            &[],
            &[current_owner],
            &[],
            &[],
            &[
                hit_at("span_new_owner", 0.9, "Project owner changed to Dana.", 20),
                hit_at(
                    "span_old_owner",
                    0.8,
                    "Project owner was Eli before launch.",
                    10,
                ),
            ],
            ContextOptions {
                token_budget: 200,
                include_provenance: false,
            },
        );

        let ids = compiled
            .included
            .iter()
            .map(|item| item.id.as_str())
            .collect::<Vec<_>>();
        assert_eq!(
            ids,
            vec!["claim_current_owner", "span_old_owner", "span_new_owner"]
        );
        assert!(
            compiled.body.find("Eli before launch").unwrap()
                < compiled.body.find("changed to Dana").unwrap()
        );
    }

    #[test]
    fn current_deletion_question_packs_tombstone_before_stale_raw_evidence() {
        let mut deleted = claim(
            "claim_deleted_owner",
            "project",
            "owner",
            Some("Eli"),
            "Project owner was deleted.",
            20,
        );
        deleted.status = MemoryStatus::Tombstoned;

        let compiled = build_query_state_context(
            &[],
            &[deleted],
            &[],
            &[],
            &[hit_at("span_stale_owner", 0.9, "Project owner is Eli.", 10)],
            ContextOptions {
                token_budget: 200,
                include_provenance: true,
            },
        );

        let ids = compiled
            .included
            .iter()
            .map(|item| item.id.as_str())
            .collect::<Vec<_>>();
        assert_eq!(ids[0], "claim_deleted_owner");
        assert_eq!(ids[1], "span_stale_owner");
        assert!(compiled
            .body
            .contains("### TombstoneState claim_deleted_owner"));
        assert!(!compiled
            .body
            .contains("EntityStateCard entity_state:project"));
        assert!(compiled.body.find("TombstoneState").unwrap() < compiled.body.find("Eli").unwrap());
    }

    #[test]
    fn list_question_preserves_membership_evidence_with_set_state() {
        let mut membership = claim(
            "claim_project_member",
            "project",
            "member",
            Some("Dana"),
            "Dana is an active project member.",
            20,
        );
        membership.claim_kind = ClaimKind::Relationship;

        let compiled = build_query_state_context(
            &[],
            &[membership],
            &[],
            &[],
            &[
                hit_at("span_member_dana", 0.8, "Dana joined the project.", 20),
                hit_at("span_member_eli", 0.9, "Eli joined the project.", 10),
            ],
            ContextOptions {
                token_budget: 200,
                include_provenance: false,
            },
        );

        let ids = compiled
            .included
            .iter()
            .map(|item| item.id.as_str())
            .collect::<Vec<_>>();
        assert_eq!(
            ids,
            vec![
                "set_state:Relationship:project:member",
                "span_member_eli",
                "span_member_dana",
            ]
        );
        assert!(
            compiled.body.find("Eli joined").unwrap() < compiled.body.find("Dana joined").unwrap()
        );
        assert!(compiled
            .body
            .contains("### SetState set_state:Relationship:project:member"));
        assert!(!compiled
            .body
            .contains("EntityStateCard entity_state:project"));
    }

    #[test]
    fn set_state_groups_active_members_and_preserves_raw_support() {
        let mut dana = claim(
            "claim_member_dana",
            "project",
            "member",
            Some("Dana"),
            "Dana joined the project.",
            10,
        );
        dana.claim_kind = ClaimKind::Relationship;
        dana.source_span_ids = vec!["span_dana".to_string()];
        let mut eli = claim(
            "claim_member_eli",
            "project",
            "member",
            Some("Eli"),
            "Eli joined the project.",
            20,
        );
        eli.claim_kind = ClaimKind::Relationship;
        eli.source_span_ids = vec!["span_eli".to_string()];

        let compiled = build_query_state_context(
            &[],
            &[dana, eli],
            &[],
            &[],
            &[
                hit_at("span_eli", 0.8, "Eli joined the project.", 20),
                hit_at("span_dana", 0.9, "Dana joined the project.", 10),
            ],
            ContextOptions {
                token_budget: 240,
                include_provenance: true,
            },
        );

        assert!(compiled
            .body
            .contains("### SetState set_state:Relationship:project:member"));
        assert!(compiled.body.contains("Current members: Dana, Eli"));
        assert!(compiled.body.contains("span_dana"));
        assert!(compiled.body.contains("span_eli"));
        assert!(
            compiled.body.find("SetState").unwrap() < compiled.body.find("Dana joined").unwrap()
        );
    }

    #[test]
    fn set_state_excludes_tombstoned_member_but_keeps_historical_raw_evidence() {
        let mut dana = claim(
            "claim_member_dana",
            "project",
            "member",
            Some("Dana"),
            "Dana is an active project member.",
            20,
        );
        dana.claim_kind = ClaimKind::Relationship;
        let mut eli_removed = claim(
            "claim_member_eli_removed",
            "project",
            "member",
            Some("Eli"),
            "Eli used to be a project member.",
            10,
        );
        eli_removed.claim_kind = ClaimKind::Relationship;
        eli_removed.status = MemoryStatus::Tombstoned;

        let compiled = build_query_state_context(
            &[],
            &[dana, eli_removed],
            &[],
            &[],
            &[
                hit_at("span_eli_old", 0.9, "Eli joined the project earlier.", 10),
                hit_at("span_dana", 0.8, "Dana joined the project.", 20),
            ],
            ContextOptions {
                token_budget: 240,
                include_provenance: false,
            },
        );

        assert!(compiled.body.contains("Current members: Dana"));
        assert!(!compiled.body.contains("Current members: Dana, Eli"));
        assert!(compiled.body.contains("Eli joined the project earlier."));
    }

    #[test]
    fn set_state_canonicalizes_subject_predicate_for_grouping_and_ids() {
        let mut first = claim(
            "claim_member_canonical_a",
            "Project",
            " Member ",
            Some("Dana"),
            "Dana is an active project member.",
            10,
        );
        first.claim_kind = ClaimKind::Relationship;
        let mut second = claim(
            "claim_member_canonical_b",
            " project ",
            "member",
            Some("Eli"),
            "Eli is an active project member.",
            20,
        );
        second.claim_kind = ClaimKind::Relationship;

        let compiled = build_query_state_context(
            &[],
            &[first, second],
            &[],
            &[],
            &[
                hit_at("span_member_eli", 0.9, "Eli joined the project.", 20),
                hit_at("span_member_dana", 0.8, "Dana joined the project.", 10),
            ],
            ContextOptions {
                token_budget: 220,
                include_provenance: false,
            },
        );

        let ids = compiled
            .included
            .iter()
            .map(|item| item.id.as_str())
            .collect::<Vec<_>>();
        assert_eq!(
            ids.iter()
                .filter(|id| id.contains("set_state:Relationship:project:member"))
                .count(),
            1
        );
        assert!(compiled
            .body
            .contains("### SetState set_state:Relationship:project:member"));
        assert!(compiled.body.contains("Current members: Dana, Eli"));
    }

    #[test]
    fn set_state_keeps_distinct_subject_or_predicate_sets_separate() {
        let mut first = claim(
            "claim_member_a",
            "project",
            "member",
            Some("Dana"),
            "Dana is an active project member.",
            10,
        );
        first.claim_kind = ClaimKind::Relationship;
        let mut second = claim(
            "claim_member_b",
            "project",
            "member list",
            Some("Eli"),
            "Eli is on the member list.",
            20,
        );
        second.claim_kind = ClaimKind::Relationship;
        let mut third = claim(
            "claim_member_c",
            "project beta",
            "member",
            Some("Rae"),
            "Rae is an active project beta member.",
            30,
        );
        third.claim_kind = ClaimKind::Relationship;

        let compiled = build_query_state_context(
            &[],
            &[first, second, third],
            &[],
            &[],
            &[
                hit_at("span_member_dana", 0.8, "Dana joined the project.", 10),
                hit_at(
                    "span_member_eli",
                    0.7,
                    "Eli was added to the member list.",
                    20,
                ),
                hit_at("span_member_rae", 0.9, "Rae joined project beta.", 30),
            ],
            ContextOptions {
                token_budget: 280,
                include_provenance: false,
            },
        );

        let ids = compiled
            .included
            .iter()
            .map(|item| item.id.as_str())
            .collect::<Vec<_>>();
        assert!(ids.contains(&"set_state:Relationship:project:member"));
        assert!(ids.contains(&"set_state:Relationship:project:member list"));
        assert!(ids.contains(&"set_state:Relationship:project beta:member"));
        assert_eq!(
            ids.iter()
                .filter(|id| id.starts_with("set_state:Relationship:"))
                .count(),
            3
        );
    }

    #[test]
    fn set_state_does_not_merge_relationship_and_event_claims() {
        let mut relationship = claim(
            "claim_member_dana",
            "project",
            "member",
            Some("Dana"),
            "Dana is a project member.",
            10,
        );
        relationship.claim_kind = ClaimKind::Relationship;
        let mut event = claim(
            "claim_member_launch",
            "project",
            "member",
            Some("launch meeting"),
            "The launch meeting included project members.",
            20,
        );
        event.claim_kind = ClaimKind::Event;

        let compiled = build_query_state_context(
            &[],
            &[relationship, event],
            &[],
            &[],
            &[],
            ContextOptions {
                token_budget: 200,
                include_provenance: false,
            },
        );

        let ids = compiled
            .included
            .iter()
            .map(|item| item.id.as_str())
            .collect::<Vec<_>>();
        assert_eq!(
            ids,
            vec![
                "set_state:Relationship:project:member",
                "set_state:Event:project:member",
            ]
        );
        assert!(!compiled
            .body
            .contains("EntityStateCard entity_state:project"));
    }

    #[test]
    fn query_state_context_uses_fixed_critical_state_order() {
        let current = claim(
            "claim_current",
            "project",
            "owner",
            Some("Dana"),
            "Project owner is Dana.",
            30,
        );
        let mut set = claim(
            "claim_set",
            "project",
            "member",
            Some("Eli"),
            "Eli is an active project member.",
            40,
        );
        set.claim_kind = ClaimKind::Relationship;
        let mut unsupported = claim(
            "claim_unsupported",
            "project",
            "billing contact",
            None,
            "Project billing contact is unsupported after vendor changed.",
            20,
        );
        unsupported.polarity = ClaimPolarity::Uncertain;
        let mut derived = claim(
            "claim_derived",
            "project",
            "reviewer",
            Some("Dana"),
            "Project reviewer follows the current owner Dana.",
            25,
        );
        derived.asserted_by = "extractor_derived".to_string();
        let mut tombstone = claim(
            "claim_tombstone",
            "project",
            "old owner",
            Some("Eli"),
            "Project old owner was deleted.",
            10,
        );
        tombstone.status = MemoryStatus::Tombstoned;

        let compiled = build_query_state_context(
            &[],
            &[current, set, unsupported, derived, tombstone],
            &[],
            &[],
            &[hit_at(
                "span_raw",
                0.9,
                "Raw project evidence remains available.",
                50,
            )],
            ContextOptions {
                token_budget: 300,
                include_provenance: false,
            },
        );

        let ids = compiled
            .included
            .iter()
            .map(|item| item.id.as_str())
            .collect::<Vec<_>>();
        assert_eq!(
            ids,
            vec![
                "claim_tombstone",
                "claim_unsupported",
                "claim_derived",
                "claim_current",
                "set_state:Relationship:project:member",
                "span_raw",
            ]
        );
        assert!(
            compiled.body.find("TombstoneState").unwrap()
                < compiled.body.find("UnsupportedState").unwrap()
        );
        assert!(
            compiled.body.find("UnsupportedState").unwrap()
                < compiled.body.find("DerivedState").unwrap()
        );
        assert!(
            compiled.body.find("DerivedState").unwrap()
                < compiled.body.find("CurrentState").unwrap()
        );
        assert!(
            compiled.body.find("CurrentState").unwrap() < compiled.body.find("SetState").unwrap()
        );
        assert!(!compiled
            .body
            .contains("EntityStateCard entity_state:project"));
        assert!(compiled
            .body
            .contains("Raw project evidence remains available."));
    }

    #[test]
    fn unsupported_state_refusal_text_precedes_stale_raw_evidence() {
        let mut unsupported = claim(
            "claim_billing_contact_unsupported",
            "project",
            "billing contact",
            None,
            "Project billing contact is unsupported after vendor changed.",
            20,
        );
        unsupported.polarity = ClaimPolarity::Uncertain;

        let compiled = build_query_state_context(
            &[],
            &[unsupported],
            &[],
            &[],
            &[hit_at(
                "span_old_billing_contact",
                0.9,
                "Before the vendor changed, Eli handled billing.",
                10,
            )],
            ContextOptions {
                token_budget: 200,
                include_provenance: false,
            },
        );

        assert!(compiled
            .body
            .contains("### UnsupportedState claim_billing_contact_unsupported"));
        assert!(compiled.body.contains("no current supported value"));
        assert!(compiled
            .body
            .contains("Stale historical evidence must not be treated as current"));
        assert!(
            compiled.body.find("UnsupportedState").unwrap()
                < compiled.body.find("Before the vendor changed").unwrap()
        );
        assert!(compiled.body.contains("Before the vendor changed"));
    }

    #[test]
    fn inactive_claim_context_hides_stale_value() {
        let claim = ClaimRecord {
            id: "claim_deleted".to_string(),
            scope: MemoryScope::new("default"),
            status: MemoryStatus::Tombstoned,
            visibility: Visibility::Private,
            policy_tags: Vec::new(),
            claim_text: "User's deleted code is SECRET-123.".to_string(),
            subject: Some("user".to_string()),
            predicate: Some("deleted_code".to_string()),
            object_value: Some("SECRET-123".to_string()),
            claim_kind: ClaimKind::Fact,
            polarity: ClaimPolarity::Affirmative,
            source_span_ids: Vec::new(),
            source_episode_ids: Vec::new(),
            asserted_by: "user".to_string(),
            extractor_version: None,
            confidence: Some(1.0),
            observed_at_ms: 11,
            valid_from_ms: Some(11),
            valid_to_ms: None,
            correction_ids: Vec::new(),
        };
        let compiled = build_typed_context(
            &[],
            &[claim],
            &[],
            &[],
            ContextOptions {
                token_budget: 100,
                include_provenance: true,
            },
        );
        assert!(compiled.body.contains("### TombstoneState claim_deleted"));
        assert!(compiled.body.contains("deleted_code"));
        assert!(!compiled.body.contains("SECRET-123"));
        assert_eq!(compiled.included[0].kind, "state_tombstone");
    }

    #[test]
    fn derived_claim_context_is_labeled() {
        let claim = ClaimRecord {
            id: "claim_derived".to_string(),
            scope: MemoryScope::new("default"),
            status: MemoryStatus::Active,
            visibility: Visibility::Private,
            policy_tags: Vec::new(),
            claim_text: "Dependent project status is green.".to_string(),
            subject: Some("project".to_string()),
            predicate: Some("status".to_string()),
            object_value: Some("green".to_string()),
            claim_kind: ClaimKind::Fact,
            polarity: ClaimPolarity::Affirmative,
            source_span_ids: Vec::new(),
            source_episode_ids: vec!["rule_event".to_string(), "change_event".to_string()],
            asserted_by: "extractor_derived".to_string(),
            extractor_version: None,
            confidence: Some(1.0),
            observed_at_ms: 20,
            valid_from_ms: Some(20),
            valid_to_ms: None,
            correction_ids: Vec::new(),
        };
        let compiled = build_typed_context(
            &[],
            &[claim],
            &[],
            &[],
            ContextOptions {
                token_budget: 100,
                include_provenance: true,
            },
        );
        assert!(compiled.body.contains("### DerivedState claim_derived"));
        assert_eq!(compiled.included[0].kind, "state_derived");
    }
}
