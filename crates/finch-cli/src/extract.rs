use crate::ask::providers::{
    build_request, call_turn, env_nonempty, provider_for, push_assistant_turn, push_tool_turn,
    validated_auth, ProviderAuth, TurnResponse,
};
use crate::ask::{ToolResultItem, DEFAULT_MODEL};
use crate::commands::clip;
use crate::dates::{format_date, now_ms, parse_date_bound};
use crate::facts::validate_slot_parts;
use crate::ingest::{embed_for_store, open_existing_store, open_or_create_store, Document};
use crate::{Options, Settings};
use finch_memory::{
    add_correction, canonical_slot_part, create_manual_claim, lexical_terms, stable_hash_hex,
    ActorKind, ClaimKind, ClaimPolarity, ClaimRecord, CorrectionAuthority, CorrectionInput,
    CorrectionOperation, CorrectionRecord, CorrectionTargetMatch, ExtractionJobCompletion,
    ExtractionLeaseRequest, IngestedEpisode, ManualClaimInput, MemoryId, MemoryScope, MemoryStore,
    SlotCardinality, SpanRecord, StateMutationBatch, StateMutationResult, StateRecord,
    StateRecordKind, Visibility,
};
use finch_types::{Status, ZResult};
use serde::Deserialize;
use serde_json::{json, Value};
use std::cmp::Reverse;
use std::collections::{BTreeMap, BTreeSet};

const MAX_CONTEXT_SLOTS: usize = 50;
const MAX_EXTRACT_CHARS: usize = 48_000;
const DAY_MS: i64 = 86_400_000;

const EXTRACT_SYSTEM_PROMPT: &str = "\
Extract durable factual claims and updates from one document into Finch memory.
Always finish by calling the record_extractions tool.

Rules:
- Extract concrete, durable facts as (subject, predicate, value) triples. Skip transient chatter, opinions, or vague commentary.
- Set multi=true only when the predicate naturally holds multiple simultaneous values (for example team members or tags). Leave multi=false for scalar attributes (owner, deadline, status, policy limit).
- Include the exact span_ids (shown in [span_id] headers) that directly support each claim or correction.
- Check existing_slots before emitting a claim. If this document supersedes, retracts, marks stale, or forgets an existing slot, emit a correction using the same subject and predicate instead of a duplicate claim.
- Use YYYY-MM-DD for date only when the fact or change has a different explicit date from the document date; otherwise omit date.
- If the document contains no durable facts or corrections, call record_extractions with empty claims and corrections arrays.";

pub(crate) enum Extractor {
    Command(String),
    Model { model: String, auth: ProviderAuth },
}

pub(crate) fn resolve_extract_model(env_extract: Option<&str>, env_ask: Option<&str>) -> String {
    env_extract
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .or_else(|| env_ask.map(str::trim).filter(|s| !s.is_empty()))
        .unwrap_or(DEFAULT_MODEL)
        .to_string()
}

pub(crate) fn resolve_extractor(settings: &Settings, options: &Options) -> ZResult<Extractor> {
    if let Some(raw) = options.flag("extract-model") {
        let model = raw.trim();
        if model.is_empty() {
            return Err(Status::invalid_argument(
                "--extract-model needs a non-empty model name",
            ));
        }
        let auth = validated_auth(model, "low", false)?;
        return Ok(Extractor::Model {
            model: model.to_string(),
            auth,
        });
    }
    if let Some(command) = settings.extract_command.as_deref() {
        return Ok(Extractor::Command(command.to_string()));
    }
    let model = resolve_extract_model(
        env_nonempty("FINCH_EXTRACT_MODEL").as_deref(),
        env_nonempty("FINCH_ASK_MODEL").as_deref(),
    );
    let auth = validated_auth(&model, "low", false)?;
    Ok(Extractor::Model { model, auth })
}

pub(crate) fn extract_tool_def() -> Value {
    json!([{
        "name": "record_extractions",
        "description": "Record all durable claims and corrections extracted from the document.",
        "input_schema": {
            "type": "object",
            "properties": {
                "claims": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "subject": { "type": "string" },
                            "predicate": { "type": "string" },
                            "value": { "type": "string" },
                            "multi": { "type": "boolean" },
                            "date": { "type": "string", "description": "Optional YYYY-MM-DD" },
                            "span_ids": { "type": "array", "items": { "type": "string" } }
                        },
                        "required": ["subject", "predicate", "value"]
                    }
                },
                "corrections": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "subject": { "type": "string" },
                            "predicate": { "type": "string" },
                            "operation": {
                                "type": "string",
                                "enum": ["replace", "retract", "stale", "forget"]
                            },
                            "new_value": { "type": "string" },
                            "reason": { "type": "string" },
                            "date": { "type": "string", "description": "Optional YYYY-MM-DD" },
                            "span_ids": { "type": "array", "items": { "type": "string" } }
                        },
                        "required": ["subject", "predicate", "operation"]
                    }
                }
            },
            "required": ["claims", "corrections"]
        }
    }])
}

pub(crate) fn parse_extract_turn(
    turn: &TurnResponse,
    doc_id: &str,
) -> ZResult<Option<ExtractPayload>> {
    if turn.refusal {
        return Err(Status::invalid_argument(format!(
            "extractor model refused to extract {doc_id}"
        )));
    }
    let calls: Vec<&Value> = turn
        .uses
        .iter()
        .filter(|u| u["name"] == "record_extractions")
        .collect();
    if calls.is_empty() {
        return Ok(None);
    }
    let mut merged = ExtractPayload::default();
    for call in calls {
        let Some(obj) = call["input"].as_object() else {
            return Err(Status::invalid_argument(format!(
                "extractor returned non-object record_extractions payload for {doc_id}"
            )));
        };
        if !obj.get("claims").is_some_and(Value::is_array)
            || !obj.get("corrections").is_some_and(Value::is_array)
        {
            return Err(Status::invalid_argument(format!(
                "record_extractions for {doc_id} must include both 'claims' and 'corrections' arrays"
            )));
        }
        let part: ExtractPayload =
            serde_json::from_value(call["input"].clone()).map_err(|err| {
                Status::invalid_argument(format!(
                    "extractor returned invalid record_extractions payload for {doc_id}: {err}"
                ))
            })?;
        merged.claims.extend(part.claims);
        merged.corrections.extend(part.corrections);
    }
    Ok(Some(merged))
}

fn format_extract_prompt(doc: &Document, spans: &[SpanRecord], existing_slots: &[Value]) -> String {
    let mut out = format!("source_id: {}\ntitle: {}\n", doc.id, doc.title);
    if !doc.directory.is_empty() {
        out.push_str(&format!("directory: {}\n", doc.directory));
    }
    if let Some(date_ms) = doc.date_ms {
        out.push_str(&format!("date: {}\n", format_date(date_ms)));
    }
    if !existing_slots.is_empty() {
        out.push_str("existing_slots: ");
        out.push_str(&Value::Array(existing_slots.to_vec()).to_string());
        out.push('\n');
    }
    let body = spans
        .iter()
        .map(|s| format!("[{}]\n{}", s.id, s.text))
        .collect::<Vec<_>>()
        .join("\n\n");
    out.push_str("\nDocument spans:\n");
    out.push_str(clip(&body, MAX_EXTRACT_CHARS));
    out
}

fn run_builtin_extractor(
    model: &str,
    auth: &ProviderAuth,
    doc: &Document,
    spans: &[SpanRecord],
    existing_slots: &[Value],
) -> ZResult<ExtractPayload> {
    let provider = provider_for(model);
    let user_text = format_extract_prompt(doc, spans, existing_slots);
    let tools = extract_tool_def();
    let mut request = build_request(
        provider,
        model,
        &user_text,
        "low",
        EXTRACT_SYSTEM_PROMPT,
        &tools,
        false,
    );
    for attempt in 0..2 {
        let turn = call_turn(provider, model, auth, &request)?;
        let retry_feedback = match parse_extract_turn(&turn, &doc.id) {
            Ok(Some(payload)) => return Ok(payload),
            Ok(None) => "Call the record_extractions tool now with both claims and corrections arrays (use [] if none).".to_string(),
            Err(err) if turn.refusal || attempt > 0 => return Err(err),
            Err(err) => format!("Fix your record_extractions arguments and call it again: {}", err.message()),
        };
        if attempt == 0 {
            let results: Vec<ToolResultItem> = turn
                .uses
                .iter()
                .map(|u| {
                    let name = u["name"].as_str().unwrap_or("").to_string();
                    let content = if name == "record_extractions" {
                        retry_feedback.clone()
                    } else {
                        "unknown tool; call record_extractions".to_string()
                    };
                    ToolResultItem {
                        id: u["id"].clone(),
                        name,
                        content,
                        is_error: true,
                    }
                })
                .collect();
            let trailing = results.is_empty().then_some(retry_feedback.as_str());
            push_assistant_turn(provider, &mut request, turn.assistant_payload)?;
            push_tool_turn(provider, &mut request, &results, trailing)?;
        }
    }
    Err(Status::internal(format!(
        "extractor model did not call record_extractions for {}",
        doc.id
    )))
}

pub(crate) struct ExtractCandidate {
    pub(crate) document: Document,
    pub(crate) ingested: IngestedEpisode,
    pub(crate) restore_spans_on_error: bool,
}

#[derive(Default)]
pub(crate) struct ExtractStats {
    pub(crate) docs: usize,
    pub(crate) claims: usize,
    pub(crate) corrections: usize,
}

fn null_as_default<'de, D, T>(deserializer: D) -> Result<T, D::Error>
where
    D: serde::Deserializer<'de>,
    T: Default + Deserialize<'de>,
{
    Ok(Option::<T>::deserialize(deserializer)?.unwrap_or_default())
}

#[derive(Default, Deserialize)]
pub(crate) struct ExtractPayload {
    #[serde(default, deserialize_with = "null_as_default")]
    pub(crate) claims: Vec<ExtractedClaim>,
    #[serde(default, deserialize_with = "null_as_default")]
    pub(crate) corrections: Vec<ExtractedCorrection>,
}

#[derive(Deserialize)]
pub(crate) struct ExtractedClaim {
    pub(crate) subject: String,
    pub(crate) predicate: String,
    pub(crate) value: String,
    #[serde(default, deserialize_with = "null_as_default")]
    pub(crate) multi: bool,
    #[serde(default)]
    pub(crate) date: Option<String>,
    #[serde(default, deserialize_with = "null_as_default")]
    pub(crate) span_ids: Vec<String>,
}

#[derive(Deserialize)]
pub(crate) struct ExtractedCorrection {
    pub(crate) subject: String,
    pub(crate) predicate: String,
    pub(crate) operation: String,
    #[serde(default)]
    pub(crate) new_value: Option<String>,
    #[serde(default)]
    pub(crate) reason: Option<String>,
    #[serde(default)]
    pub(crate) date: Option<String>,
    #[serde(default, deserialize_with = "null_as_default")]
    pub(crate) span_ids: Vec<String>,
}

fn parse_operation(raw: &str) -> ZResult<CorrectionOperation> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "replace" => Ok(CorrectionOperation::Replace),
        "retract" => Ok(CorrectionOperation::Retract),
        "stale" | "mark_stale" => Ok(CorrectionOperation::MarkStale),
        "forget" => Ok(CorrectionOperation::Forget),
        other => Err(Status::invalid_argument(format!(
            "unsupported extracted correction operation '{other}'"
        ))),
    }
}

fn parse_optional_date(
    raw: Option<&str>,
    end_of_day: bool,
    fallback_ms: i64,
    label: &str,
) -> ZResult<i64> {
    match raw.map(str::trim).filter(|s| !s.is_empty()) {
        Some(text) => parse_date_bound(text, end_of_day).ok_or_else(|| {
            Status::invalid_argument(format!("invalid extracted {label} date '{text}'"))
        }),
        None => Ok(fallback_ms),
    }
}

fn resolve_span_ids(requested: &[String], valid_order: &[String]) -> Vec<String> {
    let valid_set: BTreeSet<&str> = valid_order.iter().map(String::as_str).collect();
    let mut picked = Vec::new();
    for id in requested {
        if valid_set.contains(id.as_str()) && !picked.contains(id) {
            picked.push(id.clone());
        }
    }
    if picked.is_empty() {
        valid_order.to_vec()
    } else {
        picked
    }
}

fn record_claim_earliest(by_key: &mut BTreeMap<(String, String), i64>, claim: &ClaimRecord) {
    if let (Some(s), Some(p)) = (claim.subject.as_deref(), claim.predicate.as_deref()) {
        let key = (canonical_slot_part(s), canonical_slot_part(p));
        let ts = claim.valid_from_ms.unwrap_or(claim.observed_at_ms);
        by_key
            .entry(key)
            .and_modify(|prev| *prev = (*prev).min(ts))
            .or_insert(ts);
    }
}

fn state_rank_key(state: &StateRecord) -> (bool, i64, Reverse<&str>, Reverse<&str>) {
    (
        state.valid_to_ms.is_none(),
        state.observed_at_ms,
        Reverse(state.state_kind.as_str()),
        Reverse(state.state_text.as_str()),
    )
}

struct CachedSlot {
    subject: String,
    predicate: String,
    terms: BTreeSet<String>,
    state_kind: StateRecordKind,
    state_text: String,
}

#[derive(Default)]
struct ExtractSlotCache {
    slot_episodes: BTreeMap<MemoryId, BTreeSet<Option<String>>>,
    key_times: BTreeMap<(String, String), BTreeMap<Option<String>, i64>>,
    slots: BTreeMap<MemoryId, CachedSlot>,
}

impl ExtractSlotCache {
    fn load(store: Option<&MemoryStore>, scope: &MemoryScope) -> ZResult<Self> {
        let Some(store) = store else {
            return Ok(Self::default());
        };
        let mut cache = Self::default();
        for claim in store.scan_claims(scope, usize::MAX, None)? {
            if claim.scope == *scope {
                cache.record_claim(&claim);
            }
        }
        for ctx in store.canonical_slot_binding_contexts(scope, usize::MAX, None)? {
            let Some(latest) = ctx.temporal_state.first() else {
                continue;
            };
            let terms = lexical_terms(&format!("{} {}", ctx.subject, ctx.predicate))
                .into_iter()
                .collect();
            cache.slots.insert(
                ctx.slot_id,
                CachedSlot {
                    subject: ctx.subject,
                    predicate: ctx.predicate,
                    terms,
                    state_kind: latest.state_kind,
                    state_text: latest.state_text.clone(),
                },
            );
        }
        Ok(cache)
    }

    fn record_claim(&mut self, claim: &ClaimRecord) {
        let ep = (claim.source_episode_ids.len() == 1).then(|| claim.source_episode_ids[0].clone());
        if let Some(slot_id) = claim.slot_id.as_ref() {
            self.slot_episodes
                .entry(slot_id.clone())
                .or_default()
                .insert(ep.clone());
        }
        if let (Some(s), Some(p)) = (claim.subject.as_deref(), claim.predicate.as_deref()) {
            let key = (canonical_slot_part(s), canonical_slot_part(p));
            let ts = claim.valid_from_ms.unwrap_or(claim.observed_at_ms);
            self.key_times
                .entry(key)
                .or_default()
                .entry(ep)
                .and_modify(|prev| *prev = (*prev).min(ts))
                .or_insert(ts);
        }
    }

    fn earliest_by_key_excluding(&self, doc_id: &str) -> BTreeMap<(String, String), i64> {
        let mut out = BTreeMap::new();
        for (key, by_ep) in &self.key_times {
            if let Some(min_ts) = by_ep
                .iter()
                .filter(|(ep, _)| ep.as_deref() != Some(doc_id))
                .map(|(_, &ts)| ts)
                .min()
            {
                out.insert(key.clone(), min_ts);
            }
        }
        out
    }

    fn relevant_slots(&self, doc_text: &str, doc_id: &str) -> Vec<Value> {
        if self.slots.is_empty() {
            return Vec::new();
        }
        let doc_terms: BTreeSet<String> = lexical_terms(doc_text).into_iter().collect();
        let mut ranked = Vec::new();
        for (slot_id, slot) in &self.slots {
            let has_non_self = self
                .slot_episodes
                .get(slot_id)
                .is_some_and(|eps| eps.iter().any(|ep| ep.as_deref() != Some(doc_id)));
            if !has_non_self || matches!(slot.state_kind, StateRecordKind::Tombstone) {
                continue;
            }
            let current = if matches!(slot.state_kind, StateRecordKind::Unsupported) {
                "[stale]"
            } else {
                slot.state_text.as_str()
            };
            let hits = slot.terms.intersection(&doc_terms).count();
            ranked.push((
                hits,
                slot_id.clone(),
                json!({
                    "slot_id": slot_id,
                    "subject": slot.subject,
                    "predicate": slot.predicate,
                    "current": current,
                }),
            ));
        }
        ranked.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
        ranked
            .into_iter()
            .take(MAX_CONTEXT_SLOTS)
            .map(|(_, _, val)| val)
            .collect()
    }

    fn apply_doc_result(
        &mut self,
        scope: &MemoryScope,
        doc_id: &str,
        result: Option<&StateMutationResult>,
    ) {
        let doc_key = Some(doc_id.to_string());
        self.slot_episodes.retain(|slot_id, eps| {
            eps.remove(&doc_key);
            if eps.is_empty() {
                self.slots.remove(slot_id);
                false
            } else {
                true
            }
        });
        self.key_times.retain(|_, by_ep| {
            by_ep.remove(&doc_key);
            !by_ep.is_empty()
        });
        let Some(result) = result else {
            return;
        };
        for claim in result.claims.iter().chain(&result.derived_claims) {
            if claim.scope == *scope {
                self.record_claim(claim);
            }
        }
        let mut latest_by_slot: BTreeMap<&str, &StateRecord> = BTreeMap::new();
        for state in &result.state_records {
            if state.scope != *scope {
                continue;
            }
            let Some(slot_id) = state.slot_id.as_deref() else {
                continue;
            };
            latest_by_slot
                .entry(slot_id)
                .and_modify(|cur| {
                    if state_rank_key(state) > state_rank_key(cur) {
                        *cur = state;
                    }
                })
                .or_insert(state);
        }
        for (slot_id, state) in latest_by_slot {
            let prev = self.slots.get(slot_id);
            let subject = state
                .subject
                .clone()
                .or_else(|| prev.map(|p| p.subject.clone()))
                .unwrap_or_default();
            let predicate = state
                .predicate
                .clone()
                .or_else(|| prev.map(|p| p.predicate.clone()))
                .unwrap_or_default();
            let terms = lexical_terms(&format!("{subject} {predicate}"))
                .into_iter()
                .collect();
            self.slots.insert(
                slot_id.to_string(),
                CachedSlot {
                    subject,
                    predicate,
                    terms,
                    state_kind: state.state_kind,
                    state_text: state.state_text.clone(),
                },
            );
        }
    }
}

fn build_claim_record(
    scope: &MemoryScope,
    doc_id: &str,
    triple: (&str, &str, &str),
    multi: bool,
    span_ids: Vec<String>,
    date_ms: i64,
) -> ClaimRecord {
    let (subject, predicate, value) = triple;
    create_manual_claim(ManualClaimInput {
        id: None,
        scope: scope.clone(),
        visibility: Visibility::Shared,
        policy_tags: Vec::new(),
        claim_text: format!("{subject} / {predicate}: {value}"),
        subject: Some(subject.to_string()),
        predicate: Some(predicate.to_string()),
        object_value: Some(value.to_string()),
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
        source_span_ids: span_ids,
        source_episode_ids: vec![doc_id.to_string()],
        asserted_by: format!("extract:{doc_id}"),
        confidence: Some(1.0),
        observed_at_ms: date_ms,
        valid_from_ms: Some(date_ms),
        valid_to_ms: None,
    })
}

fn build_claims(
    scope: &MemoryScope,
    doc: &Document,
    valid_spans: &[String],
    raw: Vec<ExtractedClaim>,
    fallback_ms: i64,
) -> ZResult<Vec<ClaimRecord>> {
    let mut claims = Vec::with_capacity(raw.len());
    let mut seen_ids = BTreeSet::new();
    for item in raw {
        let (subject, predicate) = validate_slot_parts(&item.subject, &item.predicate)?;
        let value = item.value.trim();
        if value.is_empty() {
            return Err(Status::invalid_argument(format!(
                "extractor returned blank claim value for {}",
                doc.id
            )));
        }
        let date_ms = parse_optional_date(item.date.as_deref(), false, fallback_ms, "claim")?;
        let span_ids = resolve_span_ids(&item.span_ids, valid_spans);
        let claim = build_claim_record(
            scope,
            &doc.id,
            (&subject, &predicate, value),
            item.multi,
            span_ids,
            date_ms,
        );
        if seen_ids.insert(claim.id.clone()) {
            claims.push(claim);
        }
    }
    Ok(claims)
}

fn build_one_correction(
    scope: &MemoryScope,
    doc: &Document,
    idx: usize,
    key: (&str, &str),
    item: ExtractedCorrection,
    span_ids: Vec<String>,
    times: (i64, i64),
) -> ZResult<CorrectionRecord> {
    let (subj_key, pred_key) = key;
    let operation = parse_operation(&item.operation)?;
    let new_value = item
        .new_value
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_string);
    if matches!(operation, CorrectionOperation::Replace) && new_value.is_none() {
        return Err(Status::invalid_argument(format!(
            "extracted replace correction for {} needs new_value",
            doc.id
        )));
    }
    let (fallback_ms, created_at_ms) = times;
    let effective_ms = parse_optional_date(item.date.as_deref(), true, fallback_ms, "correction")?;
    let id = format!(
        "corr_ext_{}",
        stable_hash_hex(&[
            &doc.id,
            &idx.to_string(),
            subj_key,
            pred_key,
            &item.operation,
        ])
    );
    let reason = item
        .reason
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_string);
    let mut record = add_correction(
        CorrectionInput {
            id: Some(id),
            scope: scope.clone(),
            visibility: Visibility::Shared,
            policy_tags: Vec::new(),
            operation,
            target_type: "claim".to_string(),
            target_ids: Vec::new(),
            target_selector: None,
            new_value,
            reason,
            actor: ActorKind::External,
            authority: CorrectionAuthority::System,
            effective_at_ms: Some(effective_ms),
            applies_valid_from_ms: None,
            applies_valid_to_ms: None,
            cascade_policy: None,
            metadata_json: None,
        },
        created_at_ms,
    );
    record.target_match = CorrectionTargetMatch::CanonicalSlot;
    record.target_subject_key = Some(subj_key.to_string());
    record.target_predicate_key = Some(pred_key.to_string());
    record.source_span_ids = span_ids;
    record.source_episode_ids = vec![doc.id.clone()];
    Ok(record)
}

fn build_corrections_and_promotions(
    scope: &MemoryScope,
    doc: &Document,
    valid_spans: &[String],
    raw: Vec<ExtractedCorrection>,
    earliest_by_key: &BTreeMap<(String, String), i64>,
    claims: &mut Vec<ClaimRecord>,
    created_at_ms: i64,
) -> ZResult<Vec<CorrectionRecord>> {
    let fallback_ms = match doc.date_ms {
        Some(ms) if ms.rem_euclid(DAY_MS) == 0 => ms + DAY_MS - 1,
        Some(ms) => ms,
        None => created_at_ms,
    };
    let mut known_earliest = earliest_by_key.clone();
    for claim in claims.iter() {
        record_claim_earliest(&mut known_earliest, claim);
    }
    let mut seen_claim_ids: BTreeSet<MemoryId> = claims.iter().map(|c| c.id.clone()).collect();
    let mut corrections = Vec::with_capacity(raw.len());
    for (idx, item) in raw.into_iter().enumerate() {
        let (subject, predicate) = validate_slot_parts(&item.subject, &item.predicate)?;
        let key = (
            canonical_slot_part(&subject),
            canonical_slot_part(&predicate),
        );
        let span_ids = resolve_span_ids(&item.span_ids, valid_spans);
        let has_explicit_date = item.date.as_deref().is_some_and(|s| !s.trim().is_empty());
        let record = build_one_correction(
            scope,
            doc,
            idx,
            (&key.0, &key.1),
            item,
            span_ids,
            (fallback_ms, created_at_ms),
        )?;
        let Some(&earliest_ms) = known_earliest.get(&key) else {
            if let Some(val) = record
                .new_value
                .as_deref()
                .filter(|_| matches!(record.operation, CorrectionOperation::Replace))
            {
                let promoted_date_ms = if has_explicit_date {
                    record.effective_at_ms
                } else {
                    doc.date_ms.unwrap_or(created_at_ms)
                };
                let promoted = build_claim_record(
                    scope,
                    &doc.id,
                    (&subject, &predicate, val),
                    false,
                    record.source_span_ids,
                    promoted_date_ms,
                );
                if seen_claim_ids.insert(promoted.id.clone()) {
                    record_claim_earliest(&mut known_earliest, &promoted);
                    claims.push(promoted);
                }
            }
            continue;
        };
        if record.effective_at_ms < earliest_ms {
            return Err(Status::invalid_argument(format!(
                "extracted correction on {subject} / {predicate} ({}) predates earliest fact ({})",
                format_date(record.effective_at_ms),
                format_date(earliest_ms)
            )));
        }
        corrections.push(record);
    }
    Ok(corrections)
}

fn lease_job_for_episode(
    store: &MemoryStore,
    scope: &MemoryScope,
    episode_id: &str,
    worker_id: &str,
) -> ZResult<Option<ExtractionJobCompletion>> {
    let jobs = store.lease_extraction_jobs(&ExtractionLeaseRequest {
        worker_id: worker_id.to_string(),
        limit: 1,
        lease_ms: 60_000,
        now_ms: None,
        max_attempts: 3,
        tenant_id: scope.tenant_id.clone(),
        episode_id: Some(episode_id.to_string()),
    })?;
    Ok(jobs
        .into_iter()
        .find(|job| job.episode_id == episode_id && job.scope == *scope)
        .map(|job| ExtractionJobCompletion {
            job_id: job.id,
            worker_id: worker_id.to_string(),
        }))
}

pub(crate) fn extract_documents(
    settings: &Settings,
    extractor: &Extractor,
    store: &mut Option<MemoryStore>,
    mut candidates: Vec<ExtractCandidate>,
) -> ZResult<ExtractStats> {
    if store.is_none() {
        *store = open_existing_store(settings)?;
    }
    candidates.sort_by(|a, b| {
        a.document
            .date_ms
            .unwrap_or(i64::MAX)
            .cmp(&b.document.date_ms.unwrap_or(i64::MAX))
            .then_with(|| a.document.id.cmp(&b.document.id))
    });
    let mut slot_cache = ExtractSlotCache::load(store.as_ref(), &settings.scope)?;
    let seq_base = now_ms().saturating_mul(1_000);
    let mut stats = ExtractStats::default();
    for (idx, mut item) in candidates.into_iter().enumerate() {
        item.ingested.episode.sequence_no = seq_base.saturating_add(idx as i64);
        let (claims_count, corrections_count) =
            extract_one(settings, extractor, store, &mut slot_cache, item)?;
        stats.docs += 1;
        stats.claims += claims_count;
        stats.corrections += corrections_count;
    }
    Ok(stats)
}

pub(crate) fn persist_extracted_episode(
    settings: &Settings,
    store: &mut Option<MemoryStore>,
    item: ExtractCandidate,
    claims: Vec<ClaimRecord>,
    corrections: Vec<CorrectionRecord>,
    created_ms: i64,
) -> ZResult<(usize, usize, Option<StateMutationResult>)> {
    let doc_id = item.document.id;
    let span_texts: Vec<String> = item.ingested.spans.iter().map(|s| s.text.clone()).collect();
    let span_vecs = embed_for_store(settings, store.as_ref(), &span_texts)?;
    let dim = span_vecs.first().map_or(1, Vec::len).max(1);
    let open_store = open_or_create_store(settings, store, dim)?;
    let claim_texts: Vec<String> = claims.iter().map(|c| c.claim_text.clone()).collect();
    let claim_vecs = embed_for_store(settings, Some(open_store), &claim_texts)?;
    let claim_embeddings: BTreeMap<MemoryId, Vec<f32>> = claims
        .iter()
        .zip(claim_vecs)
        .filter(|(_, v)| !v.is_empty())
        .map(|(c, v)| (c.id.clone(), v))
        .collect();
    let fallback_spans = item.restore_spans_on_error.then(|| {
        item.ingested
            .spans
            .iter()
            .cloned()
            .zip(span_vecs.iter().cloned())
            .collect::<Vec<_>>()
    });
    let (claims_count, corrections_count) = (claims.len(), corrections.len());
    open_store.erase_episodes(&settings.scope, std::slice::from_ref(&doc_id))?;
    let persist_res: ZResult<Option<StateMutationResult>> = (|| {
        open_store.append_ingested_episodes_with_embeddings(&[(item.ingested, span_vecs)])?;
        let worker_id = format!("finch-cli-extract-{}", std::process::id());
        let completion = lease_job_for_episode(open_store, &settings.scope, &doc_id, &worker_id)?;
        if !claims.is_empty() || !corrections.is_empty() {
            let batch = StateMutationBatch {
                scope: settings.scope.clone(),
                transaction_time_ms: created_ms,
                propagation_seed: format!("extract:{doc_id}"),
                max_rule_hops: 8,
                claims,
                entities: Vec::new(),
                rules: Vec::new(),
                slot_aliases: Vec::new(),
                corrections,
                extraction_job: completion,
            };
            let result = open_store
                .apply_state_mutation_batch_with_claim_embeddings(batch, claim_embeddings)?;
            Ok(Some(result))
        } else if let Some(done) = completion {
            open_store.complete_extraction_job(
                &done.job_id,
                &done.worker_id,
                settings.scope.tenant_id.as_deref(),
            )?;
            Ok(None)
        } else {
            Ok(None)
        }
    })();
    match persist_res {
        Ok(result) => Ok((claims_count, corrections_count, result)),
        Err(err) => {
            let _ = open_store.erase_episodes(&settings.scope, std::slice::from_ref(&doc_id));
            if let Some(spans) = fallback_spans {
                let _ = open_store.append_vector_spans(&spans);
            }
            Err(err)
        }
    }
}

fn extract_one(
    settings: &Settings,
    extractor: &Extractor,
    store: &mut Option<MemoryStore>,
    slot_cache: &mut ExtractSlotCache,
    item: ExtractCandidate,
) -> ZResult<(usize, usize)> {
    let doc_id = item.document.id.clone();
    let span_ids: Vec<String> = item.ingested.spans.iter().map(|s| s.id.clone()).collect();
    let earliest_by_key = slot_cache.earliest_by_key_excluding(&doc_id);
    let existing_slots = slot_cache.relevant_slots(&item.document.text, &doc_id);
    let payload: ExtractPayload = match extractor {
        Extractor::Command(command) => {
            let spans_json: Vec<Value> = item
                .ingested
                .spans
                .iter()
                .map(|s| json!({ "id": s.id, "text": s.text }))
                .collect();
            let input = json!({
                "source_id": item.document.id,
                "title": item.document.title,
                "directory": item.document.directory,
                "date": item.document.date_ms.map(format_date),
                "date_ms": item.document.date_ms,
                "text": item.document.text,
                "spans": spans_json,
                "existing_slots": existing_slots,
            });
            crate::json_command("extract", command, &input, &[])?
        }
        Extractor::Model { model, auth } => run_builtin_extractor(
            model,
            auth,
            &item.document,
            &item.ingested.spans,
            &existing_slots,
        )?,
    };
    let created_ms = now_ms();
    let mut claims = build_claims(
        &settings.scope,
        &item.document,
        &span_ids,
        payload.claims,
        item.document.date_ms.unwrap_or(created_ms),
    )?;
    let corrections = build_corrections_and_promotions(
        &settings.scope,
        &item.document,
        &span_ids,
        payload.corrections,
        &earliest_by_key,
        &mut claims,
        created_ms,
    )?;
    let (claims_count, corrections_count, mutation_result) =
        persist_extracted_episode(settings, store, item, claims, corrections, created_ms)?;
    slot_cache.apply_doc_result(&settings.scope, &doc_id, mutation_result.as_ref());
    Ok((claims_count, corrections_count))
}
