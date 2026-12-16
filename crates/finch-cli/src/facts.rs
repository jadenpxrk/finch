use crate::dates::format_date;
use crate::{Options, Settings};
use finch_memory::{
    add_correction, canonical_slot_part, lexical_terms, ActorKind, AnswerReadyStateRequest,
    AnswerSupportState, BiTemporalQuery, CanonicalSlotBindingContext, ClaimKind, ClaimPolarity,
    ClaimRecord, CorrectionAuthority, CorrectionInput, CorrectionOperation, CorrectionTargetMatch,
    ManualClaimInput, MemoryId, MemoryScope, MemoryStore, ResolvedAnswerSlot, SlotCardinality,
    StateReadRole, StateReadSelection, StateReadView, StateRecord, StateRecordKind, Visibility,
};
use finch_types::{Status, StatusCode, ZResult};
use std::collections::{BTreeMap, BTreeSet};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

const FACTS_LIMIT: usize = 20;
static RESOLVE_SEQ: AtomicU64 = AtomicU64::new(0);

fn now_ms() -> i64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| i64::try_from(d.as_millis()).unwrap_or(i64::MAX))
}

fn validate_slot_parts(subject: &str, predicate: &str) -> ZResult<(String, String)> {
    let s = subject.trim();
    let p = predicate.trim();
    if s.is_empty()
        || p.is_empty()
        || canonical_slot_part(s).is_empty()
        || canonical_slot_part(p).is_empty()
    {
        return Err(Status::invalid_argument(
            "subject and predicate must contain at least one letter or digit",
        ));
    }
    Ok((s.to_string(), p.to_string()))
}

fn parse_subject_predicate_value(options: &Options) -> ZResult<(String, String, String)> {
    let subject = options.flag("subject").map(str::trim);
    let predicate = options.flag("predicate").map(str::trim);
    let (s, p, value) = match (subject, predicate) {
        (Some(s), Some(p)) => {
            let value = match options.flag("value") {
                Some(v) => {
                    if !options.words.is_empty() {
                        return Err(Status::invalid_argument(
                            "finch remember accepts value via --value or positional text, not both",
                        ));
                    }
                    v.trim().to_string()
                }
                None => options.text().trim().to_string(),
            };
            (s, p, value)
        }
        (None, None) if options.words.len() >= 3 => {
            let value = options.words[2..].join(" ").trim().to_string();
            (options.words[0].as_str(), options.words[1].as_str(), value)
        }
        _ => {
            return Err(Status::invalid_argument(
                "finch remember needs --subject S --predicate P VALUE (or SUBJECT PREDICATE VALUE)",
            ));
        }
    };
    let (subject, predicate) = validate_slot_parts(s, p)?;
    if value.is_empty() {
        return Err(Status::invalid_argument(
            "finch remember needs a non-empty value (positional or --value)",
        ));
    }
    Ok((subject, predicate, value))
}

fn parse_subject_predicate(options: &Options) -> ZResult<(String, String)> {
    let subject = options.flag("subject").map(str::trim);
    let predicate = options.flag("predicate").map(str::trim);
    let (s, p) = match (subject, predicate) {
        (Some(s), Some(p)) => {
            if !options.words.is_empty() {
                return Err(Status::invalid_argument(
                    "finch resolve received unexpected positional arguments; quote multi-word flag values",
                ));
            }
            (s, p)
        }
        (None, None) if options.words.len() == 2 => {
            (options.words[0].as_str(), options.words[1].as_str())
        }
        _ => {
            return Err(Status::invalid_argument(
                "finch resolve needs --subject S --predicate P (or SUBJECT PREDICATE)",
            ));
        }
    };
    validate_slot_parts(s, p)
}

fn correction_op_label(operation: CorrectionOperation) -> &'static str {
    match operation {
        CorrectionOperation::Assert => "asserted",
        CorrectionOperation::Replace => "replaced",
        CorrectionOperation::Retract => "retracted",
        CorrectionOperation::Tombstone => "deleted",
        CorrectionOperation::MarkStale => "marked stale",
        CorrectionOperation::Forget => "forgot",
        CorrectionOperation::Restore => "restored",
        CorrectionOperation::Merge => "merged",
        CorrectionOperation::Split => "split",
    }
}

fn resolve_operation(options: &Options) -> ZResult<(CorrectionOperation, Option<String>)> {
    let mut ops = Vec::new();
    if let Some(val) = options.flag("replace") {
        let trimmed = val.trim();
        if trimmed.is_empty() {
            return Err(Status::invalid_argument(
                "--replace needs a non-empty value",
            ));
        }
        ops.push((CorrectionOperation::Replace, Some(trimmed.to_string())));
    }
    if options.flag("retract").is_some() {
        ops.push((CorrectionOperation::Retract, None));
    }
    if options.flag("stale").is_some() {
        ops.push((CorrectionOperation::MarkStale, None));
    }
    if options.flag("forget").is_some() {
        ops.push((CorrectionOperation::Forget, None));
    }
    if ops.len() != 1 {
        return Err(Status::invalid_argument(
            "finch resolve requires exactly one of --replace VALUE, --retract, --stale, or --forget",
        ));
    }
    ops.into_iter()
        .next()
        .ok_or_else(|| Status::invalid_argument("missing resolve operation"))
}

fn open_store_with_embedding(
    settings: &Settings,
    claim_text: &str,
) -> ZResult<(MemoryStore, Option<Vec<f32>>)> {
    match MemoryStore::open(&settings.store) {
        Ok(store) => {
            let store_dim = store.embedding_dim()?;
            let embedding = if settings.embed_command.is_some() && store_dim > 1 {
                let vec = settings
                    .embed(&[claim_text.to_string()])?
                    .into_iter()
                    .next();
                if let Some(ref v) = vec {
                    if v.len() != store_dim {
                        return Err(Status::invalid_argument(format!(
                            "embed command returned {} dimensions, store expects {store_dim}",
                            v.len()
                        )));
                    }
                }
                vec
            } else {
                None
            };
            Ok((store, embedding))
        }
        Err(err) if err.code() == StatusCode::NotFound => {
            let embedding = if settings.embed_command.is_some() {
                settings
                    .embed(&[claim_text.to_string()])?
                    .into_iter()
                    .next()
            } else {
                None
            };
            let dim = embedding.as_ref().map_or(1, Vec::len).max(1);
            let store = MemoryStore::create(&settings.store, dim, false)?;
            Ok((store, embedding))
        }
        Err(err) => Err(err),
    }
}

pub(crate) fn remember(settings: &Settings, options: &Options) -> ZResult<String> {
    let (subject, predicate, value) = parse_subject_predicate_value(options)?;
    let multi = options.flag("multi").is_some();
    let observed_at_ms = now_ms();
    let valid_from_ms = options.date("date", false)?.unwrap_or(observed_at_ms);
    let asserted_by = options
        .flag("source")
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map_or_else(|| "user".to_string(), |src| format!("source:{src}"));
    let claim_text = format!("{subject} / {predicate}: {value}");
    let (store, embedding) = open_store_with_embedding(settings, &claim_text)?;
    let input = ManualClaimInput {
        id: None,
        scope: settings.scope.clone(),
        visibility: Visibility::Private,
        policy_tags: Vec::new(),
        claim_text,
        subject: Some(subject.clone()),
        predicate: Some(predicate.clone()),
        object_value: Some(value.clone()),
        claim_kind: if multi {
            ClaimKind::Relationship
        } else {
            ClaimKind::Fact
        },
        cardinality: Some(if multi {
            SlotCardinality::Multi
        } else {
            SlotCardinality::Single
        }),
        polarity: ClaimPolarity::Affirmative,
        source_span_ids: Vec::new(),
        source_episode_ids: Vec::new(),
        asserted_by,
        confidence: Some(1.0),
        observed_at_ms,
        valid_from_ms: Some(valid_from_ms),
        valid_to_ms: None,
    };
    let stored = store.add_manual_claim(input, embedding.as_deref())?;
    let slot = stored.slot_id.as_deref().unwrap_or("-");
    Ok(format!(
        "remembered {}: {subject} / {predicate} = {value} (slot {slot})\n",
        stored.id
    ))
}

fn exact_scope_slot_contexts(
    store: &MemoryStore,
    scope: &MemoryScope,
) -> ZResult<Vec<CanonicalSlotBindingContext>> {
    let exact_ids: BTreeSet<MemoryId> = store
        .scan_slots(scope, usize::MAX, None)?
        .into_iter()
        .filter(|slot| slot.scope == *scope)
        .map(|slot| slot.id)
        .collect();
    if exact_ids.is_empty() {
        return Ok(Vec::new());
    }
    Ok(store
        .canonical_slot_binding_contexts(scope, usize::MAX, None)?
        .into_iter()
        .filter(|ctx| exact_ids.contains(&ctx.slot_id))
        .collect())
}

fn slot_matches_subject_predicate(
    slot: &CanonicalSlotBindingContext,
    subj_key: &str,
    pred_key: &str,
) -> bool {
    if canonical_slot_part(&slot.predicate) == pred_key {
        let subj_match = canonical_slot_part(&slot.subject) == subj_key
            || slot
                .canonical_entity_name
                .as_deref()
                .is_some_and(|n| canonical_slot_part(n) == subj_key)
            || slot
                .entity_aliases
                .iter()
                .any(|a| canonical_slot_part(a) == subj_key);
        if subj_match {
            return true;
        }
    }
    slot.slot_aliases.iter().any(|alias| {
        canonical_slot_part(&alias.subject) == subj_key
            && canonical_slot_part(&alias.predicate) == pred_key
    })
}

fn find_resolve_slot(
    store: &MemoryStore,
    scope: &MemoryScope,
    subject: &str,
    predicate: &str,
    subj_key: &str,
    pred_key: &str,
) -> ZResult<CanonicalSlotBindingContext> {
    let mut matches: Vec<CanonicalSlotBindingContext> = exact_scope_slot_contexts(store, scope)?
        .into_iter()
        .filter(|slot| slot_matches_subject_predicate(slot, subj_key, pred_key))
        .collect();
    if matches.is_empty() {
        return Err(Status::not_found(format!(
            "no stored fact slot matching {subject} / {predicate}"
        )));
    }
    if matches.len() > 1 {
        let ids: Vec<String> = matches
            .iter()
            .map(|s| format!("{} ({} / {})", s.slot_id, s.subject, s.predicate))
            .collect();
        return Err(Status::invalid_argument(format!(
            "ambiguous fact slot for {subject} / {predicate}: {}",
            ids.join(", ")
        )));
    }
    matches.pop().ok_or_else(|| {
        Status::not_found(format!(
            "no stored fact slot matching {subject} / {predicate}"
        ))
    })
}

fn verify_effective_date(
    store: &MemoryStore,
    scope: &MemoryScope,
    slot_id: &str,
    subject: &str,
    predicate: &str,
    effective_at_ms: i64,
) -> ZResult<()> {
    let earliest = store
        .scan_claims(scope, usize::MAX, None)?
        .into_iter()
        .filter(|c| c.scope == *scope && c.slot_id.as_deref() == Some(slot_id))
        .map(|c| c.valid_from_ms.unwrap_or(c.observed_at_ms))
        .min();
    if let Some(min_ms) = earliest {
        if effective_at_ms < min_ms {
            return Err(Status::invalid_argument(format!(
                "--date {} predates the earliest fact on {subject} / {predicate} ({})",
                format_date(effective_at_ms),
                format_date(min_ms)
            )));
        }
    }
    Ok(())
}

pub(crate) fn resolve(settings: &Settings, options: &Options) -> ZResult<String> {
    let (subject, predicate) = parse_subject_predicate(options)?;
    let (operation, new_value) = resolve_operation(options)?;
    let created_at_ms = now_ms();
    let effective_at_ms = options.date("date", true)?.unwrap_or(created_at_ms);
    let reason = options
        .flag("reason")
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_string);
    let store = MemoryStore::open(&settings.store)?;
    let subj_key = canonical_slot_part(&subject);
    let pred_key = canonical_slot_part(&predicate);
    let matched = find_resolve_slot(
        &store,
        &settings.scope,
        &subject,
        &predicate,
        &subj_key,
        &pred_key,
    )?;
    verify_effective_date(
        &store,
        &settings.scope,
        &matched.slot_id,
        &subject,
        &predicate,
        effective_at_ms,
    )?;
    let seq = RESOLVE_SEQ.fetch_add(1, Ordering::Relaxed);
    let corr_id = format!(
        "corr_cli_{created_at_ms}_{}_{seq}_{}",
        std::process::id(),
        matched.slot_id
    );
    let mut record = add_correction(
        CorrectionInput {
            id: Some(corr_id),
            scope: settings.scope.clone(),
            visibility: Visibility::Private,
            policy_tags: Vec::new(),
            operation,
            target_type: "claim".to_string(),
            target_ids: Vec::new(),
            target_selector: None,
            new_value: new_value.clone(),
            reason,
            actor: ActorKind::User,
            authority: CorrectionAuthority::User,
            effective_at_ms: Some(effective_at_ms),
            applies_valid_from_ms: None,
            applies_valid_to_ms: None,
            cascade_policy: None,
            metadata_json: None,
        },
        created_at_ms,
    );
    record.target_match = CorrectionTargetMatch::CanonicalSlot;
    record.target_slot_id = Some(matched.slot_id.clone());
    record.target_subject_key = Some(subj_key);
    record.target_predicate_key = Some(pred_key);
    store.add_correction(&record)?;
    let op_label = correction_op_label(operation);
    let suffix = new_value.map_or_else(String::new, |v| format!(" -> {v}"));
    Ok(format!(
        "resolved {}: {op_label} {subject} / {predicate}{suffix} (slot {})\n",
        record.id, matched.slot_id
    ))
}

pub(crate) fn facts(settings: &Settings, options: &Options) -> ZResult<String> {
    let store = match MemoryStore::open(&settings.store) {
        Ok(store) => store,
        Err(err) if err.code() == StatusCode::NotFound => return Ok("0 facts\n".to_string()),
        Err(err) => return Err(err),
    };
    facts_from_store(&store, settings, options)
}

pub(crate) fn facts_from_store(
    store: &MemoryStore,
    settings: &Settings,
    options: &Options,
) -> ZResult<String> {
    let query = options.text();
    let subject_filter = options
        .flag("subject")
        .map(str::trim)
        .filter(|s| !s.is_empty());
    let include_history = options.flag("history").is_some();
    let limit = options.number("limit", FACTS_LIMIT)?;
    if limit == 0 {
        return Ok("0 facts\n".to_string());
    }
    let all_slots = exact_scope_slot_contexts(store, &settings.scope)?;
    let filtered = filter_slots_by_subject(all_slots, subject_filter);
    if filtered.is_empty() {
        return Ok("0 facts\n".to_string());
    }
    let ordered = rank_fact_slots(store, settings, &filtered, query.trim(), limit)?;
    if ordered.is_empty() {
        return Ok("0 facts\n".to_string());
    }
    let selections = ordered
        .iter()
        .map(|slot| StateReadSelection {
            slot_id: slot.slot_id.clone(),
            view: StateReadView::Current,
            role: StateReadRole::AnswerTarget,
        })
        .collect::<Vec<_>>();
    let request = AnswerReadyStateRequest {
        projection_seed: query.trim(),
        query_text: query.trim(),
        evidence_hits: &[],
        selections: &selections,
        target_selections: None,
        claim_limit: usize::MAX,
        entity_limit: 0,
        temporal: BiTemporalQuery::default(),
    };
    let projection = store.project_answer_ready_state(&settings.scope, &request)?;
    let resolved = projection.resolved_answer_slots();
    let source_claims = load_resolved_source_claims(store, &settings.scope, &resolved)?;
    let history_lines = if include_history {
        let selected_ids: BTreeSet<MemoryId> = ordered.iter().map(|s| s.slot_id.clone()).collect();
        load_state_history_lines(store, &settings.scope, &selected_ids)?
    } else {
        BTreeMap::new()
    };
    Ok(format_facts(
        &ordered,
        &resolved,
        &source_claims,
        &history_lines,
        include_history,
    ))
}

fn load_resolved_source_claims(
    store: &MemoryStore,
    scope: &MemoryScope,
    resolved: &[ResolvedAnswerSlot],
) -> ZResult<BTreeMap<String, ClaimRecord>> {
    let mut claims = BTreeMap::new();
    for slot in resolved {
        for claim_id in &slot.source_claim_ids {
            if !claims.contains_key(claim_id) {
                if let Some(claim) = store.get_claim(scope, claim_id, None)? {
                    if claim.scope == *scope {
                        claims.insert(claim_id.clone(), claim);
                    }
                }
            }
        }
    }
    Ok(claims)
}

fn load_state_history_lines(
    store: &MemoryStore,
    scope: &MemoryScope,
    slot_ids: &BTreeSet<MemoryId>,
) -> ZResult<BTreeMap<String, Vec<String>>> {
    if slot_ids.is_empty() {
        return Ok(BTreeMap::new());
    }
    let records = store.scan_slot_state_history(scope, slot_ids, BiTemporalQuery::default())?;
    let mut by_slot: BTreeMap<String, Vec<StateRecord>> = BTreeMap::new();
    for record in records {
        if record.scope != *scope || matches!(record.state_kind, StateRecordKind::Rule) {
            continue;
        }
        if let Some(slot_id) = record.slot_id.clone() {
            by_slot.entry(slot_id).or_default().push(record);
        }
    }
    let mut out = BTreeMap::new();
    for (slot_id, mut list) in by_slot {
        list.sort_by(|a, b| {
            let a_start = a.valid_from_ms.unwrap_or(a.observed_at_ms);
            let b_start = b.valid_from_ms.unwrap_or(b.observed_at_ms);
            a_start
                .cmp(&b_start)
                .then_with(|| a.valid_to_ms.cmp(&b.valid_to_ms))
                .then_with(|| a.observed_at_ms.cmp(&b.observed_at_ms))
                .then_with(|| a.id.cmp(&b.id))
        });
        list.dedup_by(|a, b| {
            a.state_kind == b.state_kind
                && a.object_value == b.object_value
                && a.members == b.members
                && a.valid_from_ms == b.valid_from_ms
                && a.valid_to_ms == b.valid_to_ms
        });
        let lines = list
            .into_iter()
            .map(|rec| {
                let from = rec
                    .valid_from_ms
                    .map_or_else(|| "----------".to_string(), format_date);
                let val = if !rec.members.is_empty() {
                    rec.members.join(", ")
                } else if matches!(rec.state_kind, StateRecordKind::Tombstone) {
                    "[deleted]".to_string()
                } else if matches!(rec.state_kind, StateRecordKind::Unsupported) {
                    "[stale]".to_string()
                } else {
                    rec.object_value.unwrap_or(rec.state_text)
                };
                format!("       [{from}] {}: {val}\n", rec.state_kind.as_str())
            })
            .collect();
        out.insert(slot_id, lines);
    }
    Ok(out)
}

fn filter_slots_by_subject(
    slots: Vec<CanonicalSlotBindingContext>,
    subject_filter: Option<&str>,
) -> Vec<CanonicalSlotBindingContext> {
    let Some(needle) = subject_filter else {
        return slots;
    };
    let needle_norm = canonical_slot_part(needle);
    let needle_lower = needle.to_ascii_lowercase();
    slots
        .into_iter()
        .filter(|slot| {
            canonical_slot_part(&slot.subject) == needle_norm
                || slot.subject.to_ascii_lowercase().contains(&needle_lower)
                || slot
                    .canonical_entity_name
                    .as_deref()
                    .is_some_and(|n| n.to_ascii_lowercase().contains(&needle_lower))
                || slot
                    .entity_aliases
                    .iter()
                    .any(|a| a.to_ascii_lowercase().contains(&needle_lower))
        })
        .collect()
}

fn rank_fact_slots(
    store: &MemoryStore,
    settings: &Settings,
    slots: &[CanonicalSlotBindingContext],
    query: &str,
    limit: usize,
) -> ZResult<Vec<CanonicalSlotBindingContext>> {
    if limit == 0 {
        return Ok(Vec::new());
    }
    if query.is_empty() {
        return Ok(slots.iter().take(limit).cloned().collect());
    }
    let by_id: BTreeMap<&str, &CanonicalSlotBindingContext> =
        slots.iter().map(|s| (s.slot_id.as_str(), s)).collect();
    let store_dim = store.embedding_dim()?;
    let query_vec = if settings.embed_command.is_some() && store_dim > 1 {
        settings
            .embed(&[query.to_string()])?
            .into_iter()
            .next()
            .filter(|v| v.len() == store_dim)
            .unwrap_or_default()
    } else {
        Vec::new()
    };
    let ranked_ids = store
        .query_current_state_slot_rankings(&settings.scope, query_vec, query, limit.max(50), None)?
        .fused;
    let mut picked = Vec::new();
    let mut seen = BTreeSet::new();
    for id in ranked_ids {
        if let Some(&slot) = by_id.get(id.as_str()) {
            if seen.insert(slot.slot_id.clone()) {
                picked.push(slot.clone());
                if picked.len() >= limit {
                    return Ok(picked);
                }
            }
        }
    }
    let q_terms: BTreeSet<String> = lexical_terms(query).into_iter().collect();
    let mut fallback = slots
        .iter()
        .filter(|slot| !seen.contains(&slot.slot_id))
        .filter_map(|slot| {
            let mut text = format!("{} {}", slot.subject, slot.predicate);
            for state in &slot.temporal_state {
                text.push(' ');
                text.push_str(&state.state_text);
            }
            let hits = lexical_terms(&text)
                .into_iter()
                .collect::<BTreeSet<_>>()
                .intersection(&q_terms)
                .count();
            (hits > 0).then_some((hits, slot))
        })
        .collect::<Vec<_>>();
    fallback.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.slot_id.cmp(&b.1.slot_id)));
    for (_, slot) in fallback {
        if picked.len() >= limit {
            break;
        }
        picked.push(slot.clone());
    }
    Ok(picked)
}

fn format_facts(
    slots: &[CanonicalSlotBindingContext],
    resolved: &[ResolvedAnswerSlot],
    source_claims: &BTreeMap<String, ClaimRecord>,
    history_lines: &BTreeMap<String, Vec<String>>,
    include_history: bool,
) -> String {
    let resolved_by_slot: BTreeMap<&str, &ResolvedAnswerSlot> =
        resolved.iter().map(|r| (r.slot_id.as_str(), r)).collect();
    let mut out = format!("{} facts\n", slots.len());
    for (idx, slot) in slots.iter().enumerate() {
        let slot_id: &str = &slot.slot_id;
        let line = format_slot_line(slot, resolved_by_slot.get(slot_id).copied(), source_claims);
        out.push_str(&format!("{:>3}. {line}\n", idx + 1));
        if include_history {
            if let Some(lines) = history_lines.get(slot_id) {
                for hist_line in lines {
                    out.push_str(hist_line);
                }
            }
        }
    }
    out
}

fn slot_status_and_value(
    slot: &CanonicalSlotBindingContext,
    resolved: Option<&ResolvedAnswerSlot>,
) -> (&'static str, String, Option<i64>) {
    if let Some(res) = resolved {
        return match res.support_state {
            AnswerSupportState::Deleted => ("deleted", "[deleted]".to_string(), res.valid_from_ms),
            AnswerSupportState::Unsupported => ("stale", "[stale]".to_string(), res.valid_from_ms),
            AnswerSupportState::NoEvidence => ("empty", "[none]".to_string(), res.valid_from_ms),
            AnswerSupportState::Supported => {
                if !res.members.is_empty() {
                    ("set", res.members.join(", "), res.valid_from_ms)
                } else if let Some(val) = res.current_value.as_deref() {
                    let label = match res.state_kind {
                        Some(StateRecordKind::Derived) => "derived",
                        Some(StateRecordKind::Rule) => "rule",
                        _ => "current",
                    };
                    (label, val.to_string(), res.valid_from_ms)
                } else {
                    let joined = res
                        .facets
                        .iter()
                        .filter(|f| matches!(f.support_state, AnswerSupportState::Supported))
                        .filter_map(|f| f.value.as_deref().or(f.state_text.as_deref()))
                        .collect::<Vec<_>>()
                        .join(" | ");
                    if joined.is_empty() {
                        ("empty", "[none]".to_string(), res.valid_from_ms)
                    } else {
                        ("current", joined, res.valid_from_ms)
                    }
                }
            }
        };
    }
    match slot.temporal_state.first() {
        Some(state) => match state.state_kind {
            StateRecordKind::Tombstone => ("deleted", "[deleted]".to_string(), state.valid_from_ms),
            StateRecordKind::Unsupported => ("stale", "[stale]".to_string(), state.valid_from_ms),
            StateRecordKind::Current
            | StateRecordKind::Derived
            | StateRecordKind::Set
            | StateRecordKind::Rule => (
                state.state_kind.as_str(),
                state.state_text.clone(),
                state.valid_from_ms,
            ),
        },
        None => ("empty", "[none]".to_string(), None),
    }
}

fn format_slot_line(
    slot: &CanonicalSlotBindingContext,
    resolved: Option<&ResolvedAnswerSlot>,
    source_claims: &BTreeMap<String, ClaimRecord>,
) -> String {
    let (status, value, date_ms) = slot_status_and_value(slot, resolved);
    let date = date_ms.map_or_else(|| "----------".to_string(), format_date);
    let mut sources: Vec<String> = Vec::new();
    if let Some(res) = resolved {
        for claim_id in &res.source_claim_ids {
            let Some(claim) = source_claims.get(claim_id) else {
                continue;
            };
            for ep in &claim.source_episode_ids {
                if !sources.contains(ep) {
                    sources.push(ep.clone());
                }
            }
            if claim.source_episode_ids.is_empty()
                && !claim.asserted_by.is_empty()
                && claim.asserted_by != "state_projection"
                && !sources.contains(&claim.asserted_by)
            {
                sources.push(claim.asserted_by.clone());
            }
        }
    }
    let prov = if sources.is_empty() {
        String::new()
    } else {
        format!("  [{}]", sources.join(", "))
    };
    format!(
        "{} / {} = {value}  ({status}, {date}, {}){prov}",
        slot.subject, slot.predicate, slot.slot_id
    )
}
