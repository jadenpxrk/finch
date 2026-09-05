//! Service pipeline: the ingest and read paths the benchmark runner already implements, exposed
//! as two calls over a single raw item and a single question. Nothing here changes benchmark
//! behaviour; it reuses the same extractor, selector, projection, packing and reader stages.

use super::*;
use crate::runner::{
    apply_prepared_extractor_with_embeddings, ingest_case, packs_claims,
    partition_state_selections, prepare_extractor, select_state_slots,
};
use finch_memory::{EntityResolution, ResolvedAnswerSlot};

/// One raw item handed to the write path.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RawItem {
    pub item_id: String,
    pub source: String,
    pub external_id: String,
    pub occurred_at_ms: i64,
    pub content: String,
    #[serde(default)]
    pub metadata: BTreeMap<String, String>,
    #[serde(default)]
    pub high_trust: bool,
}

/// Every model command the pipeline may shell out to. `None` disables that stage.
#[derive(Debug, Clone, Default)]
pub struct PipelineCommands {
    pub extractor_command: Option<String>,
    pub state_selector_command: Option<String>,
    pub triage_command: Option<String>,
    pub reader_command: Option<String>,
    pub embedding_command: Option<String>,
}

/// Per-tenant knobs. `work_dir` is the tenant directory: caches live under it.
#[derive(Debug, Clone)]
pub struct PipelineOptions {
    pub work_dir: PathBuf,
    pub embedding_dim: usize,
    pub budget_tokens: usize,
    pub k: usize,
    pub scan_limit: usize,
}

impl Default for PipelineOptions {
    fn default() -> Self {
        Self {
            work_dir: PathBuf::from("."),
            embedding_dim: 256,
            budget_tokens: 4096,
            k: 5,
            scan_limit: 1024,
        }
    }
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct IngestReport {
    pub spans: usize,
    pub kept_claims: usize,
    pub dropped_claims: usize,
    pub rules: usize,
    pub escalated: bool,
    pub cost_usd: Option<f64>,
    /// Surfaces the entity registry could not disambiguate; their claims carry
    /// `identity:ambiguous` and stay unbound.
    #[serde(default)]
    pub ambiguous_surfaces: Vec<String>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SlotRef {
    pub slot_id: String,
    pub subject: String,
    pub predicate: String,
}

#[derive(Debug, Clone, Copy, Default, Serialize, Deserialize)]
pub struct AskLatency {
    pub retrieval: u128,
    pub picker: u128,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AskResult {
    pub slots: Vec<SlotRef>,
    pub answer: String,
    /// `answer` or `refuse` — exactly what the reader emitted, never re-judged here.
    pub disposition: String,
    pub fast_path: bool,
    pub latency_ms: AskLatency,
}

pub const IDENTITY_AMBIGUOUS_TAG: &str = "identity:ambiguous";

pub fn cache_dir(options: &PipelineOptions) -> PathBuf {
    options.work_dir.join("cache").join("llm")
}

pub fn embedding_cache_path(options: &PipelineOptions) -> PathBuf {
    options.work_dir.join("embeddings.jsonl")
}

/// One lookup per tenant: it parses `embeddings.jsonl` on construction, so building it per call
/// would re-read the whole cache on every ingest and every question.
pub fn embeddings(
    options: &PipelineOptions,
    commands: &PipelineCommands,
) -> ZResult<EmbeddingLookup> {
    EmbeddingLookup::command_backed(
        options.embedding_dim,
        embedding_cache_path(options),
        commands.embedding_command.clone(),
    )
}

fn config(options: &PipelineOptions, commands: &PipelineCommands) -> BenchmarkRunConfig {
    BenchmarkRunConfig {
        benchmark: BenchmarkKind::Meme,
        input_path: options.work_dir.clone(),
        work_dir: options.work_dir.clone(),
        output_path: options.work_dir.join("service.jsonl"),
        budgets: vec![options.budget_tokens],
        k: options.k,
        scan_limit: options.scan_limit,
        embedding_dim: options.embedding_dim,
        embedding_cache_path: None,
        write_policy: "all".to_string(),
        rerank_command: None,
        rerank_cache_dir: None,
        state_selector_command: commands.state_selector_command.clone(),
        extractor_command: commands.extractor_command.clone(),
        extractor_cache_dir: Some(cache_dir(options)),
        lifecycle_repair: false,
        lifecycle_repair_command: None,
        hybrid_source: false,
        limit: None,
    }
}

/// One synthetic benchmark case per item: events are the item's paragraphs, in order.
fn case_for_item(
    item_id: &str,
    occurred_at_ms: i64,
    item_metadata: &BTreeMap<String, String>,
    content: &str,
    question: &str,
    question_time_ms: Option<i64>,
) -> BenchCase {
    let metadata = json!(item_metadata);
    let mut events = Vec::new();
    for (index, paragraph) in content
        .split("\n\n")
        .map(str::trim)
        .filter(|text| !text.is_empty())
        .enumerate()
    {
        events.push(BenchEvent {
            event_id: format!("{item_id}#{index}"),
            session_id: item_id.to_string(),
            actor: "user".to_string(),
            text: paragraph.to_string(),
            event_time_ms: Some(occurred_at_ms),
            metadata: metadata.clone(),
        });
    }
    BenchCase {
        benchmark: "service".to_string(),
        case_id: item_id.to_string(),
        memory_stream_id: "service".to_string(),
        checkpoint_sequence: 0,
        task_type: String::new(),
        question: question.to_string(),
        answer: None,
        question_time_ms,
        events,
        gold_event_ids: Vec::new(),
        required_exact_tokens: Vec::new(),
        positive_evidence_terms: Vec::new(),
        negative_evidence_terms: Vec::new(),
        eval_questions: Vec::new(),
        metadata,
    }
}

/// Chatter gate. `true` keeps the item; a missing command keeps everything.
pub fn triage(commands: &PipelineCommands, item: &RawItem) -> ZResult<bool> {
    if item.high_trust {
        return Ok(true);
    }
    let Some(command) = commands.triage_command.as_deref() else {
        return Ok(true);
    };
    let request = json!({ "source": &item.source, "text": &item.content });
    let response = run_json_command(command, &request)?;
    Ok(response
        .get("state_bearing")
        .and_then(Value::as_bool)
        .unwrap_or(true))
}

fn usage_cost_usd(response: &Value) -> Option<f64> {
    response
        .get("_openai_usage")
        .and_then(|usage| usage.get("cost_usd"))
        .and_then(Value::as_f64)
}

/// Resolves the extractor's own entity records through the L3 registry — each record as one
/// unit, so an entity with several surfaces becomes one candidate that owns all of them — then
/// strips them so the registry stays the single owner of identity. Returns the canonical alias
/// keys that resolved ambiguously.
fn resolve_extractor_entities(
    store: &MemoryStore,
    scope: &MemoryScope,
    response: &mut Value,
    at_ms: i64,
) -> ZResult<BTreeSet<String>> {
    let records = response
        .get("entities")
        .and_then(Value::as_array)
        .cloned()
        .unwrap_or_default();
    let mut ambiguous = BTreeSet::new();
    for entity in records {
        let Some(canonical_name) = trimmed(entity.get("canonical_name")) else {
            continue;
        };
        let aliases = entity
            .get("aliases")
            .and_then(Value::as_array)
            .into_iter()
            .flatten()
            .filter_map(|alias| trimmed(Some(alias)))
            .collect::<Vec<_>>();
        let entity_type = trimmed(entity.get("entity_type"));
        if let EntityResolution::Ambiguous(_) = store.resolve_entity(
            scope,
            &canonical_name,
            &aliases,
            entity_type.as_deref(),
            &[],
            Some(at_ms),
        )? {
            ambiguous.extend(
                std::iter::once(canonical_name)
                    .chain(aliases)
                    .map(|surface| finch_memory::canonical_slot_part(&surface))
                    .filter(|key| !key.is_empty()),
            );
        }
    }
    response["entities"] = json!([]);
    Ok(ambiguous)
}

/// Resolves the subjects of the claims that actually landed, citing those claims as evidence, and
/// re-binds them to whatever the registry decided. Subjects of claims the store dropped never
/// mint an entity.
fn resolve_claim_subjects(
    store: &MemoryStore,
    scope: &MemoryScope,
    claim_ids: &[String],
    at_ms: i64,
) -> ZResult<BTreeSet<String>> {
    let mut subjects = BTreeMap::<String, (String, Option<String>, Vec<String>)>::new();
    for claim in store.claims_by_ids(scope, claim_ids)? {
        let Some(subject) = claim
            .subject
            .as_deref()
            .map(str::trim)
            .filter(|text| !text.is_empty())
            .map(str::to_string)
        else {
            continue;
        };
        let key = finch_memory::canonical_slot_part(&subject);
        if key.is_empty() {
            continue;
        }
        let entry = subjects
            .entry(key)
            .or_insert_with(|| (subject, claim.subject_entity_type.clone(), Vec::new()));
        entry.2.push(claim.id.clone());
    }
    let mut ambiguous = BTreeSet::new();
    for (key, (surface, entity_type, evidence)) in subjects {
        if let EntityResolution::Ambiguous(_) = store.resolve_entity_surface(
            scope,
            &surface,
            entity_type.as_deref(),
            &evidence,
            Some(at_ms),
        )? {
            ambiguous.insert(key);
        }
    }
    store.rebind_claim_entities(scope, claim_ids)?;
    Ok(ambiguous)
}

fn trimmed(value: Option<&Value>) -> Option<String> {
    value
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|text| !text.is_empty())
        .map(str::to_string)
}

/// Tags claims whose subject stayed ambiguous. The claim keeps its evidence but never binds an
/// entity, so the inspector can show why.
fn tag_ambiguous_claims(
    store: &MemoryStore,
    scope: &MemoryScope,
    claim_ids: &[String],
    ambiguous: &BTreeSet<String>,
) -> ZResult<()> {
    if ambiguous.is_empty() || claim_ids.is_empty() {
        return Ok(());
    }
    let mut docs = Vec::new();
    for id in claim_ids {
        let Some(doc) = store.claims.fetch(vec![id.clone()])?.get(id).cloned() else {
            continue;
        };
        let subject = match doc.fields.get("subject") {
            Some(finch_types::Value::String(subject)) => subject.clone(),
            _ => continue,
        };
        if !ambiguous.contains(&finch_memory::canonical_slot_part(&subject)) {
            continue;
        }
        let mut tags = match doc.fields.get("policy_tags_json") {
            Some(finch_types::Value::String(json)) => {
                serde_json::from_str::<Vec<String>>(json).unwrap_or_default()
            }
            _ => Vec::new(),
        };
        if tags.iter().any(|tag| tag == IDENTITY_AMBIGUOUS_TAG) {
            continue;
        }
        tags.push(IDENTITY_AMBIGUOUS_TAG.to_string());
        tags.sort();
        let mut doc = (*doc).clone();
        doc.fields.insert(
            "policy_tags_json".to_string(),
            finch_types::Value::String(
                serde_json::to_string(&tags).map_err(|err| Status::internal(err.to_string()))?,
            ),
        );
        docs.push(doc);
    }
    if docs.is_empty() {
        return Ok(());
    }
    store.claims.upsert(docs)?;
    let _ = scope;
    Ok(())
}

pub fn ingest_item(
    store: &MemoryStore,
    scope: &MemoryScope,
    item: &RawItem,
    commands: &PipelineCommands,
    options: &PipelineOptions,
    embeddings: &EmbeddingLookup,
) -> ZResult<IngestReport> {
    let case = case_for_item(
        &item.item_id,
        item.occurred_at_ms,
        &item.metadata,
        &item.content,
        "",
        Some(item.occurred_at_ms),
    );
    if case.events.is_empty() {
        return Err(Status::invalid_argument("item content is empty"));
    }
    let ingested = ingest_case(store, &case, embeddings)?;
    let mut report = IngestReport {
        spans: ingested
            .span_ids_by_event_id
            .values()
            .map(Vec::len)
            .sum::<usize>(),
        ..IngestReport::default()
    };

    let config = config(options, commands);
    let Some(mut prepared) = prepare_extractor(store, &case, &config)? else {
        return Ok(report);
    };
    report.cost_usd = usage_cost_usd(&prepared.response);
    report.escalated = prepared
        .response
        .get("_finch_escalated")
        .and_then(Value::as_bool)
        .unwrap_or(false);
    let mut ambiguous =
        resolve_extractor_entities(store, scope, &mut prepared.response, item.occurred_at_ms)?;
    let rows = apply_prepared_extractor_with_embeddings(
        store,
        &case,
        &ingested,
        Some(embeddings),
        prepared,
    )?;

    let mut claim_ids = Vec::new();
    for row in &rows {
        match row.get("generated_record_type").and_then(Value::as_str) {
            Some("claim") | Some("derived_claim") => {
                report.kept_claims += 1;
                if let Some(id) = row.get("generated_record_id").and_then(Value::as_str) {
                    claim_ids.push(id.to_string());
                }
            }
            Some("dropped_claim") => report.dropped_claims += 1,
            Some("rule") => report.rules += 1,
            _ => {}
        }
    }
    ambiguous.extend(resolve_claim_subjects(
        store,
        scope,
        &claim_ids,
        item.occurred_at_ms,
    )?);
    tag_ambiguous_claims(store, scope, &claim_ids, &ambiguous)?;
    report.ambiguous_surfaces = ambiguous.into_iter().collect();
    Ok(report)
}

fn slot_refs(slots: &[ResolvedAnswerSlot]) -> Vec<SlotRef> {
    slots
        .iter()
        .map(|slot| SlotRef {
            slot_id: slot.slot_id.clone(),
            subject: slot.subject.clone().unwrap_or_default(),
            predicate: slot.predicate.clone().unwrap_or_default(),
        })
        .collect()
}

pub fn ask(
    store: &MemoryStore,
    scope: &MemoryScope,
    question: &str,
    as_of_ms: Option<i64>,
    commands: &PipelineCommands,
    options: &PipelineOptions,
    embeddings: &EmbeddingLookup,
) -> ZResult<AskResult> {
    let case = case_for_item(
        "ask",
        as_of_ms.unwrap_or(0),
        &BTreeMap::new(),
        question,
        question,
        as_of_ms,
    );
    let config = config(options, commands);
    let query_embedding = embeddings.embed(question)?;

    let retrieval_started = Instant::now();
    let rankings = store.query_current_state_slot_rankings(
        scope,
        query_embedding.clone(),
        question,
        options.k.saturating_mul(8).max(options.k),
        as_of_ms,
    )?;
    let hits = store.hybrid_search_spans(
        scope,
        query_embedding,
        question,
        options.k,
        options.scan_limit,
        as_of_ms,
    )?;
    let completed =
        store.complete_span_evidence(scope, &hits, 1, 1, options.scan_limit, as_of_ms)?;
    let retrieval_ms = retrieval_started.elapsed().as_millis();

    let picker_started = Instant::now();
    // Same fast path as the benchmark: both modalities agree on a slot with one temporal state,
    // so the selection is already determined and the model call adds nothing.
    let fast_path_enabled = std::env::var("FINCH_MEMORY_SELECTOR_FAST_PATH")
        .map(|value| value != "0")
        .unwrap_or(true);
    let fast_path_selection = if fast_path_enabled {
        rankings.vector.first().and_then(|top| {
            if rankings.lexical.first() != Some(top) {
                return None;
            }
            store
                .slot_state_version_count(scope, top, as_of_ms)
                .is_ok_and(|versions| versions <= 1)
                .then(|| {
                    vec![StateReadSelection {
                        slot_id: top.clone(),
                        view: StateReadView::Current,
                        role: StateReadRole::AnswerTarget,
                    }]
                })
        })
    } else {
        None
    };
    let fast_path = fast_path_selection.is_some();
    let structured = match fast_path_selection {
        Some(selection) => selection,
        None if packs_claims(&config) => {
            select_state_slots(store, &case, &config, &rankings.fused)?
        }
        None => Vec::new(),
    };
    let vector_selections = rankings
        .fused
        .iter()
        .take(options.k)
        .cloned()
        .map(|slot_id| StateReadSelection {
            slot_id,
            view: StateReadView::Current,
            role: StateReadRole::Supporting,
        })
        .collect::<Vec<_>>();
    let (targets, coverage) = partition_state_selections(structured, vector_selections);
    let picker_ms = picker_started.elapsed().as_millis();

    let projection = store.project_answer_ready_state_for_target_and_coverage_selections(
        "service", scope, question, &completed, &targets, &coverage, 256, 256, as_of_ms,
    )?;
    let context_hits = store.hydrate_answer_ready_state_evidence(scope, &projection, &completed)?;
    let context_options = ContextOptions {
        token_budget: options.budget_tokens,
        include_provenance: true,
    };
    let packed = if projection.claims.is_empty()
        && projection.set_states.is_empty()
        && projection.corrections.is_empty()
    {
        build_context(&context_hits, context_options)
    } else {
        build_answer_ready_state_context(&[], &projection, &[], &context_hits, context_options)
    };

    let context_row = BenchPackedContextRow {
        benchmark: "service".to_string(),
        case_id: "ask".to_string(),
        mode: "hybrid".to_string(),
        budget_tokens: options.budget_tokens,
        question: question.to_string(),
        question_time_ms: as_of_ms,
        support: packed.support.clone(),
        context: packed,
        slot_rankings: None,
    };
    let request = reader_request(&context_row);
    let cache_dir = cache_dir(options);
    fs::create_dir_all(&cache_dir).map_err(Status::from)?;
    let cache_key = format!("reader_service_{:016x}", value_hash(&request));
    let (response, _, _) = read_or_run_cached_command(
        &cache_dir,
        &cache_key,
        "reader",
        "reader-service-v1",
        &request,
        commands.reader_command.as_deref(),
        "reader cache miss; pass --reader-command to fill cache",
    )?;

    let answer = string_field(&response, "answer").unwrap_or_default();
    let disposition = response
        .get("emission")
        .and_then(|emission| emission.get("disposition"))
        .and_then(Value::as_str)
        .unwrap_or("answer");
    Ok(AskResult {
        slots: slot_refs(&projection.resolved_answer_slots()),
        answer,
        disposition: disposition.to_string(),
        fast_path,
        latency_ms: AskLatency {
            retrieval: retrieval_ms,
            picker: picker_ms,
        },
    })
}

/// The single memory scope every tenant store uses; one store per tenant already isolates them.
pub fn scope() -> MemoryScope {
    MemoryScope::new("memory")
}

/// Episode ids the ingest path assigns to an item's paragraphs, in order. The inspector maps
/// evidence spans back to the raw item through these.
pub fn episode_ids_for_item(item: &RawItem) -> Vec<String> {
    case_for_item(
        &item.item_id,
        item.occurred_at_ms,
        &item.metadata,
        &item.content,
        "",
        None,
    )
    .events
    .iter()
    .map(|event| format!("ep_{}", safe_id(&event.event_id)))
    .collect()
}
