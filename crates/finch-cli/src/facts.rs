use crate::dates::{format_date, now_ms};
use crate::ingest::{embed_for_store, open_existing_store, open_or_create_store};
use crate::{EmbedKind, Options, Settings};
use finch_memory::{
    add_correction, canonical_slot_part, lexical_terms, ActorKind, AnswerReadyStateRequest,
    AnswerSupportState, BiTemporalQuery, CanonicalSlotBindingContext, ClaimKind, ClaimPolarity,
    ClaimRecord, CorrectionAuthority, CorrectionInput, CorrectionOperation, CorrectionTargetMatch,
    ManualClaimInput, MemoryId, MemoryScope, MemoryStatus, MemoryStore, ResolvedAnswerSlot,
    ResolvedSlotQuery, SlotCardinality, SourceFilter, StateReadSelection, StateRecord,
    StateRecordKind, Visibility,
};
use finch_types::{Status, ZResult};
use std::collections::{BTreeMap, BTreeSet};
use std::sync::atomic::{AtomicU64, Ordering};

const FACTS_LIMIT: usize = 20;
const AGGREGATE_FACTS_LIMIT: usize = 100;
static RESOLVE_SEQ: AtomicU64 = AtomicU64::new(0);

pub(crate) fn validate_slot_parts(subject: &str, predicate: &str) -> ZResult<(String, String)> {
    let (s, p) = (subject.trim(), predicate.trim());
    if canonical_slot_part(s).is_empty() || canonical_slot_part(p).is_empty() {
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

fn resolve_operation(
    options: &Options,
) -> ZResult<(CorrectionOperation, &'static str, Option<String>)> {
    let mut ops = Vec::new();
    if let Some(val) = options.flag("replace") {
        let trimmed = val.trim();
        if trimmed.is_empty() {
            return Err(Status::invalid_argument(
                "--replace needs a non-empty value",
            ));
        }
        ops.push((
            CorrectionOperation::Replace,
            "replaced",
            Some(trimmed.to_string()),
        ));
    }
    if options.flag("retract").is_some() {
        ops.push((CorrectionOperation::Retract, "retracted", None));
    }
    if options.flag("stale").is_some() {
        ops.push((CorrectionOperation::MarkStale, "marked stale", None));
    }
    if options.flag("forget").is_some() {
        ops.push((CorrectionOperation::Forget, "forgot", None));
    }
    if ops.len() != 1 {
        return Err(Status::invalid_argument(
            "finch resolve requires exactly one of --replace VALUE, --retract, --stale, or --forget",
        ));
    }
    Ok(ops.remove(0))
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
    let mut store = open_existing_store(settings)?;
    let vec = embed_for_store(settings, store.as_ref(), std::slice::from_ref(&claim_text))?
        .into_iter()
        .next()
        .unwrap_or_default();
    let embedding = (!vec.is_empty()).then_some(vec);
    let open_store =
        open_or_create_store(settings, &mut store, embedding.as_ref().map_or(1, Vec::len))?;
    let input = ManualClaimInput {
        id: None,
        scope: settings.scope.clone(),
        visibility: Visibility::Shared,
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
    let stored = open_store.add_manual_claim(input, embedding.as_deref())?;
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
    match matches.len() {
        0 => Err(Status::not_found(format!(
            "no stored fact slot matching {subject} / {predicate}"
        ))),
        1 => Ok(matches.swap_remove(0)),
        _ => {
            let ids: Vec<String> = matches
                .iter()
                .map(|s| format!("{} ({} / {})", s.slot_id, s.subject, s.predicate))
                .collect();
            Err(Status::invalid_argument(format!(
                "ambiguous fact slot for {subject} / {predicate}: {}",
                ids.join(", ")
            )))
        }
    }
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
    let (operation, op_label, new_value) = resolve_operation(options)?;
    let created_at_ms = now_ms();
    let effective_at_ms = options.date("date", true)?.unwrap_or(created_at_ms);
    let reason = options
        .flag("reason")
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_string);
    let store = MemoryStore::open(settings.postgres_store()?)?;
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
            visibility: Visibility::Shared,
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
    let suffix = new_value.map_or_else(String::new, |v| format!(" -> {v}"));
    Ok(format!(
        "resolved {}: {op_label} {subject} / {predicate}{suffix} (slot {})\n",
        record.id, matched.slot_id
    ))
}

pub(crate) fn facts(settings: &Settings, options: &Options) -> ZResult<String> {
    let Some(store) = open_existing_store(settings)? else {
        return Ok("0 facts\n".to_string());
    };
    facts_from_store(&store, settings, options)
}

fn fetch_facts_slots(
    store: &MemoryStore,
    settings: &Settings,
    query: &str,
    slot_query: &ResolvedSlotQuery<'_>,
    sort: Option<&str>,
    limit: usize,
) -> ZResult<Vec<ResolvedAnswerSlot>> {
    let trimmed = query.trim();
    if !trimmed.is_empty()
        && slot_query.subject.is_none()
        && slot_query.predicate.is_none()
        && slot_query.value.is_none()
        && sort.is_none()
    {
        let mult = if slot_query.after_ms.is_some()
            || slot_query.before_ms.is_some()
            || slot_query.only_supported
        {
            6
        } else {
            3
        };
        return resolve_ranked_query_slots(
            store,
            settings,
            trimmed,
            &[],
            limit.saturating_mul(mult).max(60),
            (
                slot_query.at_ms,
                slot_query.after_ms,
                slot_query.before_ms,
                slot_query.only_supported,
            ),
        );
    }
    let mut found = store.query_resolved_slots(&settings.scope, slot_query)?;
    if !trimmed.is_empty() && !found.is_empty() {
        found = rank_resolved_slots(store, settings, found, trimmed, slot_query.at_ms)?;
    }
    sort_resolved_slots(&mut found, sort)?;
    Ok(found)
}

pub(crate) fn facts_from_store(
    store: &MemoryStore,
    settings: &Settings,
    options: &Options,
) -> ZResult<String> {
    let query = options.text();
    let flag_nonempty = |k| options.flag(k).map(str::trim).filter(|s| !s.is_empty());
    let (subject, predicate, value) = (
        flag_nonempty("subject"),
        flag_nonempty("predicate"),
        flag_nonempty("value"),
    );
    let (after_ms, before_ms, at_ms) = (
        options.date("after", false)?,
        options.date("before", true)?,
        options.date("at", true)?,
    );
    let sort = options.flag("sort");
    let only_supported = options.flag("active").is_some();
    let default_limit = if predicate.is_some()
        || value.is_some()
        || sort.is_some()
        || after_ms.is_some()
        || before_ms.is_some()
        || at_ms.is_some()
    {
        AGGREGATE_FACTS_LIMIT
    } else {
        FACTS_LIMIT
    };
    let limit = options.number("limit", default_limit)?;
    if limit == 0 {
        return Ok("0 facts\n".to_string());
    }
    let slot_query = ResolvedSlotQuery {
        subject,
        predicate,
        value,
        after_ms,
        before_ms,
        at_ms,
        only_supported,
        exact_scope: true,
    };
    let mut resolved = fetch_facts_slots(store, settings, &query, &slot_query, sort, limit)?;
    if resolved.is_empty() {
        return Ok("0 facts\n".to_string());
    }
    let total_matched = resolved.len();
    resolved.truncate(limit);
    let source_claims = load_resolved_source_claims(store, &settings.scope, &resolved)?;
    let history_lines = if options.flag("history").is_some() {
        let selected_ids: BTreeSet<MemoryId> = resolved.iter().map(|s| s.slot_id.clone()).collect();
        load_state_history_lines(store, &settings.scope, &selected_ids, at_ms)?
    } else {
        BTreeMap::new()
    };
    Ok(format_facts(
        &resolved,
        total_matched,
        &source_claims,
        &history_lines,
    ))
}

fn resolve_ranked_query_slots(
    store: &MemoryStore,
    settings: &Settings,
    query: &str,
    precomputed_query_vec: &[f32],
    candidate_k: usize,
    filters: (Option<i64>, Option<i64>, Option<i64>, bool),
) -> ZResult<Vec<ResolvedAnswerSlot>> {
    let (at_ms, after_ms, before_ms, only_supported) = filters;
    let store_dim = store.embedding_dim()?;
    let query_vec = if store_dim > 1 && precomputed_query_vec.len() == store_dim {
        precomputed_query_vec.to_vec()
    } else if settings.embed_command.is_some() && store_dim > 1 {
        settings
            .embed(&[query.to_string()], EmbedKind::Query)?
            .into_iter()
            .next()
            .filter(|v| v.len() == store_dim)
            .unwrap_or_default()
    } else {
        Vec::new()
    };
    let ranked_ids = store
        .query_current_state_slot_rankings(&settings.scope, query_vec, query, candidate_k, at_ms)?
        .fused;
    if ranked_ids.is_empty() {
        return Ok(Vec::new());
    }
    let selections = StateReadSelection::answer_targets(&ranked_ids);
    let request = AnswerReadyStateRequest {
        projection_seed: "",
        query_text: "",
        evidence_hits: &[],
        selections: &selections,
        target_selections: None,
        claim_limit: usize::MAX,
        entity_limit: 0,
        temporal: BiTemporalQuery {
            valid_at_ms: at_ms,
            transaction_at_ms: None,
        },
    };
    let mut by_id: BTreeMap<MemoryId, ResolvedAnswerSlot> = store
        .project_answer_ready_state(&settings.scope, &request)?
        .resolved_answer_slots()
        .into_iter()
        .map(|slot| (slot.slot_id.clone(), slot))
        .collect();
    let mut ordered = Vec::with_capacity(ranked_ids.len());
    for slot_id in ranked_ids {
        let Some(slot) = by_id.remove(&slot_id) else {
            continue;
        };
        if only_supported && !matches!(slot.support_state, AnswerSupportState::Supported) {
            continue;
        }
        if after_ms.is_some() || before_ms.is_some() {
            let in_window = slot.valid_from_ms.is_some_and(|ts| {
                after_ms.is_none_or(|a| ts >= a) && before_ms.is_none_or(|b| ts <= b)
            });
            if !in_window {
                continue;
            }
        }
        ordered.push(slot);
    }
    Ok(ordered)
}

pub(crate) fn context_facts_section(
    store: &MemoryStore,
    settings: &Settings,
    query: &str,
    query_vec: &[f32],
    filter: SourceFilter<'_>,
    limit: usize,
) -> ZResult<Option<String>> {
    if limit == 0 || query.trim().is_empty() {
        return Ok(None);
    }
    if store.scan_slots(&settings.scope, 1, None)?.is_empty() {
        return Ok(None);
    }
    let candidate_k = if filter.after_ms.is_some() || filter.before_ms.is_some() {
        limit.saturating_mul(6).max(48)
    } else {
        limit.saturating_mul(3).max(24)
    };
    let mut ranked = resolve_ranked_query_slots(
        store,
        settings,
        query.trim(),
        query_vec,
        candidate_k,
        (None, filter.after_ms, filter.before_ms, false),
    )?;
    if ranked.is_empty() {
        return Ok(None);
    }
    ranked.truncate(limit);
    let source_claims = load_resolved_source_claims(store, &settings.scope, &ranked)?;
    let selected_ids: BTreeSet<MemoryId> = ranked.iter().map(|s| s.slot_id.clone()).collect();
    let history = load_state_history_lines(store, &settings.scope, &selected_ids, None)?;
    let mut out = String::from("## Resolved facts (finch-memory)\n");
    for (idx, slot) in ranked.iter().enumerate() {
        out.push_str(&format!(
            "{:>3}. {}\n",
            idx + 1,
            format_slot_line(slot, &source_claims)
        ));
        if let Some(lines) = history.get(&slot.slot_id) {
            if lines.len() > 1 {
                for hist_line in lines {
                    out.push_str(hist_line);
                }
            }
        }
    }
    Ok(Some(out))
}

fn load_resolved_source_claims(
    store: &MemoryStore,
    scope: &MemoryScope,
    resolved: &[ResolvedAnswerSlot],
) -> ZResult<BTreeMap<String, ClaimRecord>> {
    let ids: Vec<MemoryId> = resolved
        .iter()
        .flat_map(|slot| slot.source_claim_ids.iter().cloned())
        .collect::<BTreeSet<_>>()
        .into_iter()
        .collect();
    Ok(store
        .claims_by_ids(scope, &ids)?
        .into_iter()
        .filter(|claim| claim.scope == *scope && matches!(claim.status, MemoryStatus::Active))
        .map(|claim| (claim.id.clone(), claim))
        .collect())
}

fn load_state_history_lines(
    store: &MemoryStore,
    scope: &MemoryScope,
    slot_ids: &BTreeSet<MemoryId>,
    at_ms: Option<i64>,
) -> ZResult<BTreeMap<String, Vec<String>>> {
    let temporal = BiTemporalQuery {
        valid_at_ms: at_ms,
        transaction_at_ms: None,
    };
    let records = store.scan_slot_state_history(scope, slot_ids, temporal)?;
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

fn sort_resolved_slots(slots: &mut [ResolvedAnswerSlot], sort: Option<&str>) -> ZResult<()> {
    let ascending = match sort {
        None => return Ok(()),
        Some("date") => false,
        Some("oldest") => true,
        Some(other) => {
            return Err(Status::invalid_argument(format!(
                "--sort must be 'date' or 'oldest', got '{other}'"
            )));
        }
    };
    slots.sort_by(|a, b| match (a.valid_from_ms, b.valid_from_ms) {
        (Some(da), Some(db)) => {
            let ord = if ascending { da.cmp(&db) } else { db.cmp(&da) };
            ord.then_with(|| a.slot_id.cmp(&b.slot_id))
        }
        (Some(_), None) => std::cmp::Ordering::Less,
        (None, Some(_)) => std::cmp::Ordering::Greater,
        (None, None) => a.slot_id.cmp(&b.slot_id),
    });
    Ok(())
}

fn rank_resolved_slots(
    store: &MemoryStore,
    settings: &Settings,
    slots: Vec<ResolvedAnswerSlot>,
    query: &str,
    at_ms: Option<i64>,
) -> ZResult<Vec<ResolvedAnswerSlot>> {
    let mut by_id: BTreeMap<String, ResolvedAnswerSlot> =
        slots.into_iter().map(|s| (s.slot_id.clone(), s)).collect();
    let store_dim = store.embedding_dim()?;
    let query_vec = if settings.embed_command.is_some() && store_dim > 1 {
        settings
            .embed(&[query.to_string()], EmbedKind::Query)?
            .into_iter()
            .next()
            .filter(|v| v.len() == store_dim)
            .unwrap_or_default()
    } else {
        Vec::new()
    };
    let ranked_ids = store
        .query_current_state_slot_rankings(
            &settings.scope,
            query_vec,
            query,
            by_id.len().max(50),
            at_ms,
        )?
        .fused;
    let mut picked = Vec::new();
    for id in ranked_ids {
        if let Some(slot) = by_id.remove(&id) {
            picked.push(slot);
        }
    }
    let q_terms: BTreeSet<String> = lexical_terms(query).into_iter().collect();
    let mut fallback = by_id
        .into_values()
        .filter_map(|slot| {
            let mut text = format!(
                "{} {}",
                slot.subject.as_deref().unwrap_or(""),
                slot.predicate.as_deref().unwrap_or("")
            );
            if let Some(val) = slot.current_value.as_deref() {
                text.push(' ');
                text.push_str(val);
            }
            for member in &slot.members {
                text.push(' ');
                text.push_str(member);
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
    picked.extend(fallback.into_iter().map(|(_, slot)| slot));
    Ok(picked)
}

fn format_facts(
    resolved: &[ResolvedAnswerSlot],
    total_matched: usize,
    source_claims: &BTreeMap<String, ClaimRecord>,
    history_lines: &BTreeMap<String, Vec<String>>,
) -> String {
    let mut out = if resolved.len() < total_matched {
        format!(
            "{} of {} facts (pass --limit {} to see all)\n",
            resolved.len(),
            total_matched,
            total_matched
        )
    } else {
        format!("{} facts\n", resolved.len())
    };
    for (idx, slot) in resolved.iter().enumerate() {
        let line = format_slot_line(slot, source_claims);
        out.push_str(&format!("{:>3}. {line}\n", idx + 1));
        if let Some(lines) = history_lines.get(&slot.slot_id) {
            for hist_line in lines {
                out.push_str(hist_line);
            }
        }
    }
    out
}

fn slot_status_and_value(resolved: &ResolvedAnswerSlot) -> (&'static str, String, Option<i64>) {
    match resolved.support_state {
        AnswerSupportState::Deleted => ("deleted", "[deleted]".to_string(), resolved.valid_from_ms),
        AnswerSupportState::Unsupported => ("stale", "[stale]".to_string(), resolved.valid_from_ms),
        AnswerSupportState::NoEvidence => ("empty", "[none]".to_string(), resolved.valid_from_ms),
        AnswerSupportState::Supported => {
            if !resolved.members.is_empty() {
                ("set", resolved.members.join(", "), resolved.valid_from_ms)
            } else if let Some(val) = resolved.current_value.as_deref() {
                let label = match resolved.state_kind {
                    Some(StateRecordKind::Derived) => "derived",
                    Some(StateRecordKind::Rule) => "rule",
                    _ => "current",
                };
                (label, val.to_string(), resolved.valid_from_ms)
            } else {
                let joined = resolved
                    .facets
                    .iter()
                    .filter(|f| matches!(f.support_state, AnswerSupportState::Supported))
                    .filter_map(|f| f.value.as_deref().or(f.state_text.as_deref()))
                    .collect::<Vec<_>>()
                    .join(" | ");
                if joined.is_empty() {
                    ("empty", "[none]".to_string(), resolved.valid_from_ms)
                } else {
                    ("current", joined, resolved.valid_from_ms)
                }
            }
        }
    }
}

fn format_slot_line(
    slot: &ResolvedAnswerSlot,
    source_claims: &BTreeMap<String, ClaimRecord>,
) -> String {
    let (status, value, date_ms) = slot_status_and_value(slot);
    let date = date_ms.map_or_else(|| "----------".to_string(), format_date);
    let mut sources: Vec<String> = Vec::new();
    for claim_id in &slot.source_claim_ids {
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
            && !sources.contains(&claim.asserted_by)
        {
            sources.push(claim.asserted_by.clone());
        }
    }
    let prov = if sources.is_empty() {
        String::new()
    } else {
        format!("  [{}]", sources.join(", "))
    };
    let subject = slot.subject.as_deref().unwrap_or("-");
    let predicate = slot.predicate.as_deref().unwrap_or("-");
    format!(
        "{subject} / {predicate} = {value}  ({status}, {date}, {}){prov}",
        slot.slot_id
    )
}
