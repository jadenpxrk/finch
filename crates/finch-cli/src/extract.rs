use crate::dates::{format_date, parse_date_bound};
use crate::ingest::{open_existing_store, Document};
use crate::{Settings, EMBED_BATCH};
use finch_memory::{
    add_correction, canonical_slot_part, create_manual_claim, lexical_terms, stable_hash_hex,
    ActorKind, ClaimKind, ClaimPolarity, ClaimRecord, CorrectionAuthority, CorrectionInput,
    CorrectionOperation, CorrectionRecord, CorrectionTargetMatch, ExtractionJobCompletion,
    ExtractionLeaseRequest, IngestedEpisode, ManualClaimInput, MemoryId, MemoryScope, MemoryStore,
    SlotCardinality, StateMutationBatch, StateRecordKind, Visibility,
};
use finch_types::{Status, StatusCode, ZResult};
use serde::Deserialize;
use serde_json::{json, Value};
use std::collections::{BTreeMap, BTreeSet};
use std::time::{SystemTime, UNIX_EPOCH};

const MAX_CONTEXT_SLOTS: usize = 50;
const DAY_MS: i64 = 86_400_000;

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

#[derive(Default, Deserialize)]
struct ExtractPayload {
    #[serde(default)]
    claims: Vec<ExtractedClaim>,
    #[serde(default)]
    corrections: Vec<ExtractedCorrection>,
}

#[derive(Deserialize)]
struct ExtractedClaim {
    subject: String,
    predicate: String,
    value: String,
    #[serde(default)]
    multi: bool,
    #[serde(default)]
    date: Option<String>,
    #[serde(default)]
    span_ids: Vec<String>,
}

#[derive(Deserialize)]
struct ExtractedCorrection {
    subject: String,
    predicate: String,
    operation: String,
    #[serde(default)]
    new_value: Option<String>,
    #[serde(default)]
    reason: Option<String>,
    #[serde(default)]
    date: Option<String>,
    #[serde(default)]
    span_ids: Vec<String>,
}

pub(crate) fn now_ms() -> i64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| i64::try_from(d.as_millis()).unwrap_or(i64::MAX))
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

fn correction_fallback_ms(doc_date_ms: Option<i64>, created_ms: i64) -> i64 {
    match doc_date_ms {
        Some(ms) if ms.rem_euclid(DAY_MS) == 0 => ms + DAY_MS - 1,
        Some(ms) => ms,
        None => created_ms,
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

fn is_sole_source_doc(claim: &ClaimRecord, doc_id: &str) -> bool {
    claim.source_episode_ids.len() == 1 && claim.source_episode_ids[0] == doc_id
}

struct ExistingSlotTimes {
    slot_ids: BTreeSet<MemoryId>,
    earliest_by_key: BTreeMap<(String, String), i64>,
}

fn non_self_slot_earliest_times(
    store: Option<&MemoryStore>,
    scope: &MemoryScope,
    doc_id: &str,
) -> ZResult<ExistingSlotTimes> {
    let Some(store) = store else {
        return Ok(ExistingSlotTimes {
            slot_ids: BTreeSet::new(),
            earliest_by_key: BTreeMap::new(),
        });
    };
    let mut slot_ids = BTreeSet::new();
    let mut earliest_by_key: BTreeMap<(String, String), i64> = BTreeMap::new();
    for claim in store.scan_claims(scope, usize::MAX, None)? {
        if claim.scope != *scope || is_sole_source_doc(&claim, doc_id) {
            continue;
        }
        if let Some(slot_id) = claim.slot_id.clone() {
            slot_ids.insert(slot_id);
        }
        if let (Some(s), Some(p)) = (claim.subject.as_deref(), claim.predicate.as_deref()) {
            let key = (canonical_slot_part(s), canonical_slot_part(p));
            let ts = claim.valid_from_ms.unwrap_or(claim.observed_at_ms);
            earliest_by_key
                .entry(key)
                .and_modify(|prev| *prev = (*prev).min(ts))
                .or_insert(ts);
        }
    }
    Ok(ExistingSlotTimes {
        slot_ids,
        earliest_by_key,
    })
}

fn relevant_existing_slots(
    store: Option<&MemoryStore>,
    scope: &MemoryScope,
    doc_text: &str,
    non_self_slots: &BTreeSet<MemoryId>,
) -> ZResult<Vec<Value>> {
    let Some(store) = store else {
        return Ok(Vec::new());
    };
    if non_self_slots.is_empty() {
        return Ok(Vec::new());
    }
    let doc_terms: BTreeSet<String> = lexical_terms(doc_text).into_iter().collect();
    let mut slots = Vec::new();
    for ctx in store.canonical_slot_binding_contexts(scope, usize::MAX, None)? {
        if !non_self_slots.contains(&ctx.slot_id) {
            continue;
        }
        let Some(latest) = ctx.temporal_state.first() else {
            continue;
        };
        if matches!(latest.state_kind, StateRecordKind::Tombstone) {
            continue;
        }
        let current = if matches!(latest.state_kind, StateRecordKind::Unsupported) {
            "[stale]"
        } else {
            latest.state_text.as_str()
        };
        let text = format!("{} {}", ctx.subject, ctx.predicate);
        let hits = lexical_terms(&text)
            .into_iter()
            .collect::<BTreeSet<_>>()
            .intersection(&doc_terms)
            .count();
        slots.push((
            hits,
            ctx.slot_id.clone(),
            json!({
                "slot_id": ctx.slot_id,
                "subject": ctx.subject,
                "predicate": ctx.predicate,
                "current": current,
            }),
        ));
    }
    slots.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
    Ok(slots
        .into_iter()
        .take(MAX_CONTEXT_SLOTS)
        .map(|(_, _, val)| val)
        .collect())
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
        let subject = item.subject.trim();
        let predicate = item.predicate.trim();
        let value = item.value.trim();
        if subject.is_empty()
            || predicate.is_empty()
            || value.is_empty()
            || canonical_slot_part(subject).is_empty()
            || canonical_slot_part(predicate).is_empty()
        {
            return Err(Status::invalid_argument(format!(
                "extract command returned blank claim field for {}",
                doc.id
            )));
        }
        let date_ms = parse_optional_date(item.date.as_deref(), false, fallback_ms, "claim")?;
        let span_ids = resolve_span_ids(&item.span_ids, valid_spans);
        let claim = build_claim_record(
            scope,
            &doc.id,
            (subject, predicate, value),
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

struct CorrectionBuild<'a> {
    scope: &'a MemoryScope,
    doc_id: &'a str,
    idx: usize,
    subj_key: String,
    pred_key: String,
    operation: CorrectionOperation,
    op_raw: &'a str,
    new_value: Option<String>,
    reason: Option<String>,
    effective_ms: i64,
    created_at_ms: i64,
    span_ids: Vec<String>,
}

fn make_correction_record(b: CorrectionBuild<'_>) -> CorrectionRecord {
    let id = format!(
        "corr_ext_{}",
        stable_hash_hex(&[
            b.doc_id,
            &b.idx.to_string(),
            &b.subj_key,
            &b.pred_key,
            b.op_raw
        ])
    );
    let mut record = add_correction(
        CorrectionInput {
            id: Some(id),
            scope: b.scope.clone(),
            visibility: Visibility::Shared,
            policy_tags: Vec::new(),
            operation: b.operation,
            target_type: "claim".to_string(),
            target_ids: Vec::new(),
            target_selector: None,
            new_value: b.new_value,
            reason: b.reason,
            actor: ActorKind::External,
            authority: CorrectionAuthority::System,
            effective_at_ms: Some(b.effective_ms),
            applies_valid_from_ms: None,
            applies_valid_to_ms: None,
            cascade_policy: None,
            metadata_json: None,
        },
        b.created_at_ms,
    );
    record.target_match = CorrectionTargetMatch::CanonicalSlot;
    record.target_subject_key = Some(b.subj_key);
    record.target_predicate_key = Some(b.pred_key);
    record.source_span_ids = b.span_ids;
    record.source_episode_ids = vec![b.doc_id.to_string()];
    record
}

fn merge_pending_claim_times(
    earliest_by_key: &BTreeMap<(String, String), i64>,
    claims: &[ClaimRecord],
) -> BTreeMap<(String, String), i64> {
    let mut known = earliest_by_key.clone();
    for claim in claims {
        if let (Some(s), Some(p)) = (claim.subject.as_deref(), claim.predicate.as_deref()) {
            let key = (canonical_slot_part(s), canonical_slot_part(p));
            let ts = claim.valid_from_ms.unwrap_or(claim.observed_at_ms);
            known
                .entry(key)
                .and_modify(|prev| *prev = (*prev).min(ts))
                .or_insert(ts);
        }
    }
    known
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
    let fallback_ms = correction_fallback_ms(doc.date_ms, created_at_ms);
    let known_earliest = merge_pending_claim_times(earliest_by_key, claims);
    let mut seen_claim_ids: BTreeSet<MemoryId> = claims.iter().map(|c| c.id.clone()).collect();
    let mut corrections = Vec::with_capacity(raw.len());
    for (idx, item) in raw.into_iter().enumerate() {
        let (subject, predicate) = (item.subject.trim(), item.predicate.trim());
        let (subj_key, pred_key) = (canonical_slot_part(subject), canonical_slot_part(predicate));
        if subject.is_empty() || predicate.is_empty() || subj_key.is_empty() || pred_key.is_empty()
        {
            return Err(Status::invalid_argument(format!(
                "extract command returned blank correction target for {}",
                doc.id
            )));
        }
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
        let effective_ms =
            parse_optional_date(item.date.as_deref(), true, fallback_ms, "correction")?;
        let span_ids = resolve_span_ids(&item.span_ids, valid_spans);
        let key = (subj_key.clone(), pred_key.clone());
        let Some(&earliest_ms) = known_earliest.get(&key) else {
            if let Some(val) =
                new_value.filter(|_| matches!(operation, CorrectionOperation::Replace))
            {
                let promoted = build_claim_record(
                    scope,
                    &doc.id,
                    (subject, predicate, &val),
                    false,
                    span_ids,
                    doc.date_ms.unwrap_or(created_at_ms),
                );
                if seen_claim_ids.insert(promoted.id.clone()) {
                    claims.push(promoted);
                }
            }
            continue;
        };
        if effective_ms < earliest_ms {
            return Err(Status::invalid_argument(format!(
                "extracted correction on {subject} / {predicate} ({}) predates earliest fact ({})",
                format_date(effective_ms),
                format_date(earliest_ms)
            )));
        }
        let reason = item
            .reason
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_string);
        corrections.push(make_correction_record(CorrectionBuild {
            scope,
            doc_id: &doc.id,
            idx,
            subj_key,
            pred_key,
            operation,
            op_raw: &item.operation,
            new_value,
            reason,
            effective_ms,
            created_at_ms,
            span_ids,
        }));
    }
    Ok(corrections)
}

fn embed_texts_for_store(
    settings: &Settings,
    store: Option<&MemoryStore>,
    texts: &[String],
) -> ZResult<Vec<Vec<f32>>> {
    if texts.is_empty() || settings.embed_command.is_none() {
        return Ok(vec![Vec::new(); texts.len()]);
    }
    let existing_dim = store.map(MemoryStore::embedding_dim).transpose()?;
    if existing_dim == Some(1) {
        return Ok(vec![Vec::new(); texts.len()]);
    }
    let mut vectors = Vec::with_capacity(texts.len());
    for chunk in texts.chunks(EMBED_BATCH) {
        vectors.extend(settings.embed(chunk)?);
    }
    if let Some(dim) = existing_dim {
        if vectors.iter().any(|v| v.len() != dim) {
            return Err(Status::invalid_argument(format!(
                "embed command vector dimension does not match store dimension {dim}"
            )));
        }
    }
    Ok(vectors)
}

fn ensure_store<'a>(
    settings: &Settings,
    store: &'a mut Option<MemoryStore>,
    dim: usize,
) -> ZResult<&'a MemoryStore> {
    if store.is_none() {
        *store = Some(match MemoryStore::open(&settings.store) {
            Ok(s) => s,
            Err(err) if err.code() == StatusCode::NotFound => {
                MemoryStore::create(&settings.store, dim.max(1), false)?
            }
            Err(err) => return Err(err),
        });
    }
    store
        .as_ref()
        .ok_or_else(|| Status::internal("store is not open"))
}

fn lease_job_for_episode(
    store: &MemoryStore,
    scope: &MemoryScope,
    episode_id: &str,
    worker_id: &str,
) -> ZResult<Option<ExtractionJobCompletion>> {
    let jobs = store.lease_extraction_jobs(&ExtractionLeaseRequest {
        worker_id: worker_id.to_string(),
        limit: 16,
        lease_ms: 60_000,
        now_ms: None,
        max_attempts: 3,
        tenant_id: scope.tenant_id.clone(),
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
    command: &str,
    store: &mut Option<MemoryStore>,
    mut candidates: Vec<ExtractCandidate>,
) -> ZResult<ExtractStats> {
    if candidates.is_empty() {
        return Ok(ExtractStats::default());
    }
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
    let seq_base = now_ms().saturating_mul(1_000);
    let mut stats = ExtractStats::default();
    for (idx, mut item) in candidates.into_iter().enumerate() {
        item.ingested.episode.sequence_no = seq_base.saturating_add(idx as i64);
        let (claims_count, corrections_count) = extract_one(settings, command, store, item)?;
        stats.docs += 1;
        stats.claims += claims_count;
        stats.corrections += corrections_count;
    }
    Ok(stats)
}

fn persist_extracted_episode(
    settings: &Settings,
    store: &mut Option<MemoryStore>,
    item: ExtractCandidate,
    claims: Vec<ClaimRecord>,
    corrections: Vec<CorrectionRecord>,
    created_ms: i64,
) -> ZResult<(usize, usize)> {
    let doc_id = item.document.id;
    let span_texts: Vec<String> = item.ingested.spans.iter().map(|s| s.text.clone()).collect();
    let span_vecs = embed_texts_for_store(settings, store.as_ref(), &span_texts)?;
    let dim = span_vecs.first().map_or(1, Vec::len).max(1);
    let open_store = ensure_store(settings, store, dim)?;
    let claim_texts: Vec<String> = claims.iter().map(|c| c.claim_text.clone()).collect();
    let claim_vecs = embed_texts_for_store(settings, Some(open_store), &claim_texts)?;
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
    open_store.append_ingested_episodes_with_embeddings(&[(item.ingested, span_vecs)])?;
    let worker_id = format!("finch-cli-extract-{}", std::process::id());
    let completion = lease_job_for_episode(open_store, &settings.scope, &doc_id, &worker_id)?;
    let apply_res = if !claims.is_empty() || !corrections.is_empty() {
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
        open_store
            .apply_state_mutation_batch_with_claim_embeddings(batch, claim_embeddings)
            .map(|_| ())
    } else if let Some(done) = completion {
        open_store
            .complete_extraction_job(
                &done.job_id,
                &done.worker_id,
                settings.scope.tenant_id.as_deref(),
            )
            .map(|_| ())
    } else {
        Ok(())
    };
    if let Err(err) = apply_res {
        let _ = open_store.erase_episodes(&settings.scope, std::slice::from_ref(&doc_id));
        if let Some(spans) = fallback_spans {
            let _ = open_store.append_vector_spans(&spans);
        }
        return Err(err);
    }
    Ok((claims_count, corrections_count))
}

fn extract_one(
    settings: &Settings,
    command: &str,
    store: &mut Option<MemoryStore>,
    item: ExtractCandidate,
) -> ZResult<(usize, usize)> {
    let doc_id = item.document.id.clone();
    let span_ids: Vec<String> = item.ingested.spans.iter().map(|s| s.id.clone()).collect();
    let existing = non_self_slot_earliest_times(store.as_ref(), &settings.scope, &doc_id)?;
    let existing_slots = relevant_existing_slots(
        store.as_ref(),
        &settings.scope,
        &item.document.text,
        &existing.slot_ids,
    )?;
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
    let payload: ExtractPayload = settings.extract(command, &input)?;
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
        &existing.earliest_by_key,
        &mut claims,
        created_ms,
    )?;
    persist_extracted_episode(settings, store, item, claims, corrections, created_ms)
}
