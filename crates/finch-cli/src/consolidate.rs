use crate::ask::providers::{
    build_request, call_turn, env_nonempty, provider_for, push_assistant_turn, push_tool_turn,
    validated_auth, ProviderAuth, TurnResponse,
};
use crate::ask::{ToolResultItem, DEFAULT_MODEL};
use crate::commands::{clip, cmp_dated_ids, parse_sort_oldest_first};
use crate::dates::{date_bucket, format_date, now_ms};
use crate::extract::{
    extract_candidates_parallel, resolve_extract_model, resolve_extractor, ExtractCandidate,
    ExtractStats, Extractor,
};
use crate::extract_cache::ExtractSlotCache;
use crate::ingest::{
    document_episode, open_existing_store, span_embed_text, store_spans, Document,
};
use crate::{Memory, Options, Settings, TITLE_CHARS};
use finch_memory::{
    stable_hash_hex, IndexedSource, MemoryStore, SourceFilter, SourceLexicalIndex,
    SourceLexicalIndexBuilder,
};
use finch_types::{HnswIndexParams, MetricType, Status, ZResult};
use serde::Deserialize;
use serde_json::{json, Value};
use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

const DEFAULT_WORKERS: usize = 4;
pub(crate) const MAX_WORKERS: usize = 32;
const CONSOLIDATE_CHUNK_CHARS: usize = 240_000;
const CONSOLIDATE_DOC_CLIP_CHARS: usize = 3_000;
const CONSOLIDATE_CHECKPOINT_BATCH: usize = 40;
const SUMMARY_CHARS: usize = 240;

const CONSOLIDATE_SYSTEM_PROMPT: &str = "\
Consolidate a chronological batch of source documents into one concise, grounded rollup summary.
Always finish by calling the record_rollup tool.

Rules:
- Preserve exact chronology: list distinct topics, events, or milestones in the order they first appear, citing the exact first_doc_id for each.
- Record every concrete fact, decision, explicit number, count, measurement, date, preference, constraint, update, or contradiction with exact supporting doc_ids.
- Never invent facts, totals, or doc_ids. Only cite doc_ids present in the input batch.
- Keep title short (under 100 chars) and summary compact (1-2 sentences, under 220 chars) capturing the core themes of the batch.";

enum Consolidator {
    Command(String),
    Model { model: String, auth: ProviderAuth },
}

pub(crate) fn deserialize_vec_or_json_str<'de, D, T>(deserializer: D) -> Result<Vec<T>, D::Error>
where
    D: serde::Deserializer<'de>,
    T: serde::de::DeserializeOwned,
{
    let value = Option::<Value>::deserialize(deserializer)?;
    match value {
        None | Some(Value::Null) => Ok(Vec::new()),
        Some(Value::Array(items)) => {
            serde_json::from_value(Value::Array(items)).map_err(serde::de::Error::custom)
        }
        Some(Value::String(raw)) => {
            let trimmed = raw.trim();
            if trimmed.is_empty() {
                return Ok(Vec::new());
            }
            serde_json::from_str(trimmed)
                .or_else(|_| serde_json::from_str(&strip_invalid_json_escapes(trimmed)))
                .map_err(serde::de::Error::custom)
        }
        Some(other) => Err(serde::de::Error::custom(format!(
            "expected array or JSON array string, got {other}"
        ))),
    }
}

fn strip_invalid_json_escapes(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len());
    let mut chars = raw.chars().peekable();
    while let Some(c) = chars.next() {
        if c == '\\' {
            if let Some(&next) = chars.peek() {
                if !matches!(next, '"' | '\\' | '/' | 'b' | 'f' | 'n' | 'r' | 't' | 'u') {
                    continue;
                }
            }
        }
        out.push(c);
    }
    out
}

#[derive(Default, Deserialize)]
pub(crate) struct RollupPayload {
    #[serde(default)]
    pub(crate) title: String,
    #[serde(default)]
    pub(crate) summary: String,
    #[serde(default, deserialize_with = "deserialize_vec_or_json_str")]
    pub(crate) topics: Vec<RollupTopic>,
    #[serde(default, deserialize_with = "deserialize_vec_or_json_str")]
    pub(crate) facts: Vec<RollupFact>,
}

#[derive(Deserialize)]
pub(crate) struct RollupTopic {
    pub(crate) topic: String,
    #[serde(default)]
    pub(crate) first_doc_id: String,
}

#[derive(Deserialize)]
pub(crate) struct RollupFact {
    pub(crate) fact: String,
    #[serde(default, deserialize_with = "deserialize_vec_or_json_str")]
    pub(crate) doc_ids: Vec<String>,
}

type DatedId = (String, Option<i64>);
type RollupEntry = (String, String, Option<i64>, String);

struct RollupChunk {
    rollup_id: String,
    rollup_dir: String,
    bucket: String,
    date_ms: Option<i64>,
    children_hash: String,
    child_ids: Vec<String>,
    child_entries: Vec<RollupEntry>,
}

pub(crate) fn format_grouped_timeline(
    memory: &Memory,
    mut matched: Vec<(&str, Option<i64>)>,
    group: &str,
    sort: Option<&str>,
    offset: usize,
    limit: usize,
) -> ZResult<String> {
    let _ = date_bucket(0, group)?;
    let oldest_first = parse_sort_oldest_first(sort)?.unwrap_or(true);
    matched.sort_unstable_by(|a, b| cmp_dated_ids(a.1, a.0, b.1, b.0, oldest_first));
    let total = matched.len();
    let mut buckets: Vec<(String, Vec<&str>)> = Vec::new();
    for (id, date_ms) in matched {
        let key = date_ms.map_or_else(|| Ok("undated".to_string()), |ms| date_bucket(ms, group))?;
        match buckets.last_mut().filter(|(k, _)| k == &key) {
            Some((_, ids)) => ids.push(id),
            None => buckets.push((key, vec![id])),
        }
    }
    let mut output = format!("{total} documents across {} {group}s\n", buckets.len());
    let page = buckets.iter().skip(offset).take(limit).collect::<Vec<_>>();
    for (n, (label, ids)) in page.iter().enumerate() {
        let range = match (ids.first(), ids.last()) {
            (Some(a), Some(b)) if a != b => format!("{a}..{b}"),
            (Some(a), _) => (*a).to_string(),
            _ => String::new(),
        };
        output.push_str(&format!(
            "{:>3}. {label}  ({} docs: {range})\n",
            offset + n + 1,
            ids.len()
        ));
        let samples: &[usize] = match ids.len() {
            0 => &[],
            1 => &[0],
            2 => &[0, 1],
            len => &[0, len / 2, len - 1],
        };
        for &idx in samples {
            let id = ids[idx];
            if let Some(text) = memory
                .index
                .source_info(id)
                .map(|i| {
                    if !i.summary.is_empty() {
                        i.summary
                    } else {
                        i.title
                    }
                })
                .filter(|t| !t.is_empty())
            {
                output.push_str(&format!("       [{id}] {}\n", clip(text, 140)));
            }
        }
    }
    let rest = buckets.len().saturating_sub(offset + page.len());
    if rest > 0 {
        output.push_str(&format!(
            "... {rest} more {group}s: add --offset {}\n",
            offset + page.len()
        ));
    }
    Ok(output)
}

fn is_rollup_dir(dir: &str) -> bool {
    dir == "rollups" || dir.starts_with("rollups/")
}

fn resolve_consolidator(settings: &Settings, options: &Options) -> ZResult<Consolidator> {
    if let Some(raw) = options
        .flag("model")
        .or_else(|| options.flag("extract-model"))
    {
        let model = raw.trim();
        if model.is_empty() {
            return Err(Status::invalid_argument(
                "--model needs a non-empty model name",
            ));
        }
        let auth = validated_auth(model, "low", false)?;
        return Ok(Consolidator::Model {
            model: model.to_string(),
            auth,
        });
    }
    if let Some(command) = settings.consolidate_command.as_deref() {
        return Ok(Consolidator::Command(command.to_string()));
    }
    let model = resolve_extract_model(
        env_nonempty("FINCH_EXTRACT_MODEL").as_deref(),
        env_nonempty("FINCH_ASK_MODEL").as_deref(),
    );
    let model = if model.is_empty() {
        DEFAULT_MODEL.to_string()
    } else {
        model
    };
    let auth = validated_auth(&model, "low", false)?;
    Ok(Consolidator::Model { model, auth })
}

fn source_prefix_from(options: &Options) -> Option<&str> {
    let pos = options
        .words
        .first()
        .map(String::as_str)
        .unwrap_or("")
        .trim();
    if !pos.is_empty() {
        Some(pos.trim_end_matches('/'))
    } else {
        options
            .flag("source")
            .map(|s| s.trim().trim_end_matches('/'))
            .filter(|s| !s.is_empty())
    }
}

fn parse_workers(options: &Options) -> ZResult<usize> {
    let raw = options.number("workers", DEFAULT_WORKERS)?;
    if raw == 0 {
        return Err(Status::invalid_argument("--workers must be at least 1"));
    }
    Ok(raw.min(MAX_WORKERS))
}

fn hydrate_extract_batch(
    settings: &Settings,
    index: &SourceLexicalIndex,
    store: &MemoryStore,
    chunk_ids: &[String],
    preserve_existing_spans: bool,
    seq_counter: &mut i64,
) -> ZResult<Vec<ExtractCandidate>> {
    let all_span_ids: Vec<String> = chunk_ids
        .iter()
        .filter_map(|id| index.span_ids_for_source(id))
        .flat_map(|ids| ids.iter().cloned())
        .collect();
    let spans_by_id: BTreeMap<String, finch_memory::SpanRecord> = store
        .fetch_spans_by_ids(&settings.scope, &all_span_ids, None)?
        .into_iter()
        .map(|span| (span.id.clone(), span))
        .collect();
    let mut candidates = Vec::new();
    for id in chunk_ids {
        let existing_spans: Vec<finch_memory::SpanRecord> = index
            .span_ids_for_source(id)
            .into_iter()
            .flatten()
            .filter_map(|sid| spans_by_id.get(sid).cloned())
            .collect();
        let text = existing_spans
            .iter()
            .map(|s| s.text.as_str())
            .collect::<Vec<_>>()
            .join("\n\n");
        if text.trim().is_empty() {
            continue;
        }
        let info = index.source_info(id);
        let dir = info.map_or("", |i| i.directory).to_string();
        let doc = Document {
            id: id.clone(),
            id_from_header: true,
            title: info.map_or("", |i| i.title).to_string(),
            metadata: info.map_or("", |i| i.metadata).to_string(),
            summary: info.map_or("", |i| i.summary).to_string(),
            directory: dir.clone(),
            date_ms: info.and_then(|i| i.date_ms),
            text,
        };
        let rel = if dir.is_empty() {
            format!("{id}.txt")
        } else {
            format!("{dir}/{id}.txt")
        };
        let mut ingested = document_episode(settings, &doc, Path::new(&rel), *seq_counter);
        *seq_counter += 1;
        if preserve_existing_spans && !existing_spans.is_empty() {
            ingested.spans = existing_spans;
        }
        if !ingested.spans.is_empty() {
            candidates.push(ExtractCandidate {
                document: doc,
                ingested,
                restore_spans_on_error: true,
                preserve_existing_spans,
            });
        }
    }
    Ok(candidates)
}

fn ensure_hnsw_if_embedded(settings: &Settings, store: Option<&MemoryStore>) -> ZResult<()> {
    if settings.embed_command.is_some() {
        if let Some(open_store) = store {
            if open_store.embedding_dim()? > 1 {
                open_store
                    .ensure_span_hnsw_index(HnswIndexParams::new(MetricType::Cosine), None)?;
            }
        }
    }
    Ok(())
}

fn select_extract_todo_ids(
    index: &SourceLexicalIndex,
    store: &MemoryStore,
    settings: &Settings,
    options: &Options,
    force: bool,
) -> ZResult<(Vec<String>, usize)> {
    let prefix = source_prefix_from(options);
    let include_rollups = prefix.is_some_and(is_rollup_dir);
    let filter = SourceFilter {
        directory_prefix: prefix,
        after_ms: options.date("after", false)?,
        before_ms: options.date("before", true)?,
    };
    let mut matched: Vec<DatedId> = index
        .sources_matching(filter)
        .into_iter()
        .filter(|(id, _)| {
            include_rollups
                || index
                    .source_info(id)
                    .is_none_or(|i| !is_rollup_dir(i.directory))
        })
        .map(|(id, d)| (id.to_string(), d))
        .collect();
    matched.sort_by(|a, b| {
        a.1.unwrap_or(i64::MAX)
            .cmp(&b.1.unwrap_or(i64::MAX))
            .then_with(|| a.0.cmp(&b.0))
    });
    let all_ids: Vec<String> = matched.iter().map(|(id, _)| id.clone()).collect();
    let existing = if force {
        BTreeSet::new()
    } else {
        store.existing_episode_ids(&settings.scope, &all_ids)?
    };
    let mut todo: Vec<String> = matched
        .into_iter()
        .map(|(id, _)| id)
        .filter(|id| !existing.contains(id))
        .collect();
    let skipped = all_ids.len().saturating_sub(todo.len());
    if let Some(max_docs) = options
        .flag("limit")
        .map(|_| options.number("limit", 0))
        .transpose()?
    {
        todo.truncate(max_docs);
    }
    Ok((todo, skipped))
}

pub(crate) fn extract_store(settings: &Settings, options: &Options) -> ZResult<String> {
    let index = SourceLexicalIndex::open(&settings.index_dir)?;
    let (extractor, workers, force) = (
        resolve_extractor(settings, options)?,
        parse_workers(options)?,
        options.flag("force").is_some(),
    );
    let mut store = open_existing_store(settings)?;
    let open_store = store
        .as_ref()
        .ok_or_else(|| Status::not_found("store does not exist; run finch add first"))?;
    let (todo_ids, skipped) =
        select_extract_todo_ids(&index, open_store, settings, options, force)?;
    if todo_ids.is_empty() {
        return Ok(format!(
            "extracted 0 documents (0 claims, 0 corrections; {skipped} already extracted)\n"
        ));
    }
    let mut slot_cache = ExtractSlotCache::load(store.as_ref(), &settings.scope)?;
    let (total_todo, mut total_stats, mut seq_counter) =
        (todo_ids.len(), ExtractStats::default(), 0i64);
    for chunk_ids in todo_ids.chunks((workers * 16).clamp(32, 256)) {
        let open = store
            .as_ref()
            .ok_or_else(|| Status::internal("store closed"))?;
        let candidates =
            hydrate_extract_batch(settings, &index, open, chunk_ids, !force, &mut seq_counter)?;
        let batch_stats = extract_candidates_parallel(
            settings,
            &extractor,
            &mut store,
            candidates,
            workers,
            true,
            Some(&mut slot_cache),
        )?;
        total_stats.docs += batch_stats.docs;
        total_stats.claims += batch_stats.claims;
        total_stats.corrections += batch_stats.corrections;
        if total_todo > 128 {
            eprintln!(
                "extracted {}/{total_todo} documents ({} claims, {} corrections)",
                total_stats.docs, total_stats.claims, total_stats.corrections
            );
        }
    }
    if force {
        ensure_hnsw_if_embedded(settings, store.as_ref())?;
    }
    Ok(format!(
        "extracted {} documents ({} claims, {} corrections; {skipped} already extracted)\n",
        total_stats.docs, total_stats.claims, total_stats.corrections
    ))
}

fn rollup_tool_def() -> Value {
    let s = json!({"type": "string"});
    let topic = json!({"type": "object", "properties": {"topic": s, "first_doc_id": s}, "required": ["topic"]});
    let fact = json!({"type": "object", "properties": {"fact": s, "doc_ids": {"type": "array", "items": s}}, "required": ["fact"]});
    json!([{
        "name": "record_rollup",
        "description": "Record a consolidated chronological rollup of the document batch.",
        "input_schema": {
            "type": "object",
            "properties": {
                "title": s,
                "summary": s,
                "topics": {"type": "array", "items": topic},
                "facts": {"type": "array", "items": fact}
            },
            "required": ["title", "summary", "topics", "facts"]
        }
    }])
}

pub(crate) fn parse_rollup_turn(
    turn: &TurnResponse,
    rollup_id: &str,
) -> ZResult<Option<RollupPayload>> {
    if turn.refusal {
        return Err(Status::invalid_argument(format!(
            "consolidator refused rollup {rollup_id}"
        )));
    }
    let Some(call) = turn.uses.iter().find(|u| u["name"] == "record_rollup") else {
        return Ok(None);
    };
    let payload: RollupPayload = serde_json::from_value(call["input"].clone()).map_err(|err| {
        Status::invalid_argument(format!(
            "invalid record_rollup payload for {rollup_id}: {err}"
        ))
    })?;
    Ok(Some(payload))
}

fn format_rollup_prompt(chunk: &RollupChunk) -> String {
    let mut out = format!(
        "bucket: {}\nrollup_id: {}\ndocuments: {}\n\n",
        chunk.bucket,
        chunk.rollup_id,
        chunk.child_entries.len()
    );
    for (id, title, date_ms, text) in &chunk.child_entries {
        let date = date_ms.map_or_else(|| "----------".to_string(), format_date);
        out.push_str(&format!(
            "=== [{id}] ({date}) {title} ===\n{}\n\n",
            clip(text.trim(), CONSOLIDATE_DOC_CLIP_CHARS)
        ));
    }
    out
}

fn run_consolidator(consolidator: &Consolidator, chunk: &RollupChunk) -> ZResult<RollupPayload> {
    match consolidator {
        Consolidator::Command(command) => {
            let docs: Vec<Value> = chunk
                .child_entries
                .iter()
                .map(|(id, title, date_ms, text)| {
                    json!({
                        "id": id,
                        "title": title,
                        "date": date_ms.map(format_date),
                        "text": text,
                    })
                })
                .collect();
            let input = json!({
                "rollup_id": chunk.rollup_id,
                "bucket": chunk.bucket,
                "documents": docs,
            });
            crate::json_command("consolidate", command, &input, &[])
        }
        Consolidator::Model { model, auth } => {
            let provider = provider_for(model);
            let user_text = format_rollup_prompt(chunk);
            let tools = rollup_tool_def();
            let mut request = build_request(
                provider,
                model,
                &user_text,
                "low",
                CONSOLIDATE_SYSTEM_PROMPT,
                &tools,
                false,
            );
            for attempt in 0..2 {
                let turn = call_turn(provider, model, auth, &request)?;
                let feedback = match parse_rollup_turn(&turn, &chunk.rollup_id) {
                    Ok(Some(payload)) => return Ok(payload),
                    Ok(None) => {
                        "Call record_rollup now with title, summary, topics, and facts.".to_string()
                    }
                    Err(err) if turn.refusal || attempt > 0 => return Err(err),
                    Err(err) => format!(
                        "Fix record_rollup arguments and call again: {}",
                        err.message()
                    ),
                };
                if attempt == 0 {
                    let results: Vec<ToolResultItem> = turn
                        .uses
                        .iter()
                        .map(|u| ToolResultItem {
                            id: u["id"].clone(),
                            name: u["name"].as_str().unwrap_or("").to_string(),
                            content: feedback.clone(),
                            is_error: true,
                        })
                        .collect();
                    let trailing = results.is_empty().then_some(feedback.as_str());
                    push_assistant_turn(provider, &mut request, turn.assistant_payload)?;
                    push_tool_turn(provider, &mut request, &results, trailing)?;
                }
            }
            Err(Status::internal(format!(
                "consolidator did not call record_rollup for {}",
                chunk.rollup_id
            )))
        }
    }
}

fn build_rollup_document(chunk: &RollupChunk, group: &str, payload: RollupPayload) -> Document {
    let valid_ids: BTreeSet<&str> = chunk.child_ids.iter().map(String::as_str).collect();
    let title = {
        let t = payload.title.trim();
        let fallback = format!("Rollup {}", chunk.bucket);
        clip(if t.is_empty() { &fallback } else { t }, TITLE_CHARS).to_string()
    };
    let summary = {
        let s = payload
            .summary
            .split_whitespace()
            .collect::<Vec<_>>()
            .join(" ");
        clip(if s.is_empty() { &title } else { &s }, SUMMARY_CHARS).to_string()
    };
    let range = match (chunk.child_ids.first(), chunk.child_ids.last()) {
        (Some(a), Some(b)) if a != b => format!("{a}..{b}"),
        (Some(a), _) => a.clone(),
        _ => String::new(),
    };
    let mut meta_lines = vec![
        "rollup: true".to_string(),
        format!("group: {group}"),
        format!("bucket: {}", chunk.bucket),
        format!("child_count: {}", chunk.child_ids.len()),
        format!("child_range: {range}"),
        format!("children_hash: {}", chunk.children_hash),
    ];
    if let Some(ms) = chunk.date_ms {
        meta_lines.push(format!("date: {}", format_date(ms)));
    }
    let mut body = format!("{summary}\n\n");
    if !payload.topics.is_empty() {
        body.push_str("## Topics (chronological)\n");
        for (idx, item) in payload.topics.iter().enumerate() {
            let topic = item.topic.trim();
            if topic.is_empty() {
                continue;
            }
            let cite = if valid_ids.contains(item.first_doc_id.as_str()) {
                format!(" [{}]", item.first_doc_id)
            } else {
                String::new()
            };
            body.push_str(&format!("{}. {topic}{cite}\n", idx + 1));
        }
        body.push('\n');
    }
    if !payload.facts.is_empty() {
        body.push_str("## Key facts, numbers, and updates\n");
        for item in &payload.facts {
            let fact = item.fact.trim();
            if fact.is_empty() {
                continue;
            }
            let cites: Vec<&str> = item
                .doc_ids
                .iter()
                .map(String::as_str)
                .filter(|id| valid_ids.contains(*id))
                .collect();
            if cites.is_empty() {
                body.push_str(&format!("- {fact}\n"));
            } else {
                body.push_str(&format!("- {fact} [{}]\n", cites.join(", ")));
            }
        }
    }
    Document {
        id: chunk.rollup_id.clone(),
        id_from_header: true,
        title,
        metadata: meta_lines.join("\n"),
        summary,
        directory: chunk.rollup_dir.clone(),
        date_ms: chunk.date_ms,
        text: body,
    }
}

fn split_bucket_entries(
    index: &SourceLexicalIndex,
    items: Vec<DatedId>,
    texts: &BTreeMap<String, String>,
) -> Vec<Vec<RollupEntry>> {
    let mut sub_batches = Vec::new();
    let mut cur = Vec::new();
    let mut cur_chars = 0usize;
    for (id, date_ms) in items {
        let text = texts.get(&id).cloned().unwrap_or_default();
        if text.trim().is_empty() {
            continue;
        }
        let title = index
            .source_info(&id)
            .map_or("", |info| info.title)
            .to_string();
        let add_chars = text.len().min(CONSOLIDATE_DOC_CLIP_CHARS) + title.len() + 64;
        if !cur.is_empty() && cur_chars + add_chars > CONSOLIDATE_CHUNK_CHARS {
            sub_batches.push(std::mem::take(&mut cur));
            cur_chars = 0;
        }
        cur_chars += add_chars;
        cur.push((id, title, date_ms, text));
    }
    if !cur.is_empty() {
        sub_batches.push(cur);
    }
    sub_batches
}

fn plan_rollup_chunks(
    index: &SourceLexicalIndex,
    store: &MemoryStore,
    settings: &Settings,
    filter: SourceFilter<'_>,
    group: &str,
    force: bool,
) -> ZResult<(Vec<RollupChunk>, usize, usize)> {
    let mut grouped: BTreeMap<(String, String), Vec<DatedId>> = BTreeMap::new();
    let mut total_docs = 0usize;
    for (id, date_ms) in index.sources_matching(filter) {
        let dir = index
            .source_info(id)
            .map_or("", |info| info.directory)
            .to_string();
        if is_rollup_dir(&dir) {
            continue;
        }
        let bucket =
            date_ms.map_or_else(|| Ok("undated".to_string()), |ms| date_bucket(ms, group))?;
        total_docs += 1;
        grouped
            .entry((dir, bucket))
            .or_default()
            .push((id.to_string(), date_ms));
    }
    let mut pending = Vec::new();
    let mut unchanged = 0usize;
    for ((dir, bucket), mut items) in grouped {
        items.sort_by(|a, b| {
            a.1.unwrap_or(i64::MAX)
                .cmp(&b.1.unwrap_or(i64::MAX))
                .then_with(|| a.0.cmp(&b.0))
        });
        let ids: Vec<String> = items.iter().map(|(id, _)| id.clone()).collect();
        let texts = store
            .source_texts(&settings.scope, index, &ids, None)?
            .texts;
        let sub_batches = split_bucket_entries(index, items, &texts);
        let multi_part = sub_batches.len() > 1;
        let rollup_dir = if dir.is_empty() {
            "rollups".to_string()
        } else {
            format!("rollups/{dir}")
        };
        let dir_prefix = if dir.is_empty() {
            String::new()
        } else {
            format!("{}_", &stable_hash_hex(&[&dir])[..8])
        };
        for (part_idx, entries) in sub_batches.into_iter().enumerate() {
            let rollup_id = if multi_part {
                format!("rollup_{dir_prefix}{bucket}_p{:02}", part_idx + 1)
            } else {
                format!("rollup_{dir_prefix}{bucket}")
            };
            let child_ids: Vec<String> = entries.iter().map(|(id, _, _, _)| id.clone()).collect();
            let child_refs: Vec<&str> = child_ids.iter().map(String::as_str).collect();
            let children_hash = stable_hash_hex(&child_refs);
            let marker = format!("children_hash: {children_hash}");
            if !force
                && index
                    .source_info(&rollup_id)
                    .is_some_and(|info| info.metadata.contains(&marker))
            {
                unchanged += 1;
                continue;
            }
            let date_ms = entries.iter().filter_map(|(_, _, d, _)| *d).min();
            pending.push(RollupChunk {
                rollup_id,
                rollup_dir: rollup_dir.clone(),
                bucket: bucket.clone(),
                date_ms,
                children_hash,
                child_ids,
                child_entries: entries,
            });
        }
    }
    Ok((pending, unchanged, total_docs))
}

fn persist_rollups(
    settings: &Settings,
    index: SourceLexicalIndex,
    store: &mut Option<MemoryStore>,
    rollup_docs: Vec<Document>,
    extractor: Option<&Extractor>,
    workers: usize,
) -> ZResult<(usize, Option<ExtractStats>)> {
    let replace_ids: BTreeSet<String> = rollup_docs.iter().map(|d| d.id.clone()).collect();
    let mut builder = SourceLexicalIndexBuilder::from_existing(&index, &replace_ids)?;
    drop(index);
    let mut all_spans = Vec::new();
    let mut extract_candidates = Vec::new();
    let seq_base = now_ms().saturating_mul(1_000);
    for (idx, doc) in rollup_docs.into_iter().enumerate() {
        let rel = format!("{}/{}.txt", doc.directory, doc.id);
        let ingested = document_episode(settings, &doc, Path::new(&rel), seq_base + idx as i64);
        let span_ids: Vec<String> = ingested.spans.iter().map(|s| s.id.clone()).collect();
        builder.add_source(IndexedSource {
            source_id: &doc.id,
            title: &doc.title,
            metadata: &doc.metadata,
            directory: &doc.directory,
            body: &doc.text,
            date_ms: doc.date_ms,
            summary: &doc.summary,
            span_ids,
        })?;
        if extractor.is_some() {
            extract_candidates.push(ExtractCandidate {
                document: doc,
                ingested,
                restore_spans_on_error: false,
                preserve_existing_spans: false,
            });
        } else {
            all_spans.extend(ingested.spans.into_iter().map(|span| {
                let embed = span_embed_text(&doc, &span.text);
                (span, embed)
            }));
        }
    }
    let rollup_count = replace_ids.len();
    let extract_stats = if let Some(ext) = extractor {
        Some(extract_candidates_parallel(
            settings,
            ext,
            store,
            extract_candidates,
            workers,
            false,
            None,
        )?)
    } else {
        store_spans(settings, store, all_spans)?;
        None
    };
    ensure_hnsw_if_embedded(settings, store.as_ref())?;
    builder.write(&settings.index_dir)?;
    Ok((rollup_count, extract_stats))
}

fn consolidate_batch(
    consolidator: &Consolidator,
    chunks: &[RollupChunk],
    group: &str,
    workers: usize,
) -> ZResult<Vec<Document>> {
    let mut batch_docs = Vec::with_capacity(chunks.len());
    for wave in chunks.chunks(workers) {
        let results: Vec<ZResult<RollupPayload>> = if wave.len() == 1 {
            vec![run_consolidator(consolidator, &wave[0])]
        } else {
            std::thread::scope(|scope| {
                let handles: Vec<_> = wave
                    .iter()
                    .map(|chunk| scope.spawn(move || run_consolidator(consolidator, chunk)))
                    .collect();
                handles
                    .into_iter()
                    .map(|h| {
                        h.join().unwrap_or_else(|_| {
                            Err(Status::internal("consolidate worker panicked"))
                        })
                    })
                    .collect()
            })
        };
        for (chunk, res) in wave.iter().zip(results) {
            batch_docs.push(build_rollup_document(chunk, group, res?));
        }
    }
    Ok(batch_docs)
}

pub(crate) fn consolidate(settings: &Settings, options: &Options) -> ZResult<String> {
    let group = options.flag("group").unwrap_or("day");
    let _ = date_bucket(0, group)?;
    let workers = parse_workers(options)?;
    let force = options.flag("force").is_some();
    let do_extract = options.flag("extract").is_some();
    let consolidator = resolve_consolidator(settings, options)?;
    let extractor = do_extract
        .then(|| resolve_extractor(settings, options))
        .transpose()?;
    let index = SourceLexicalIndex::open(&settings.index_dir)?;
    let mut store = open_existing_store(settings)?;
    let Some(open_store) = store.as_ref() else {
        return Err(Status::not_found(
            "store does not exist; run finch add first",
        ));
    };
    let filter = SourceFilter {
        directory_prefix: source_prefix_from(options),
        after_ms: options.date("after", false)?,
        before_ms: options.date("before", true)?,
    };
    let (pending, unchanged, total_docs) =
        plan_rollup_chunks(&index, open_store, settings, filter, group, force)?;
    if pending.is_empty() {
        return Ok(format!(
            "consolidated 0 rollups from {total_docs} documents ({unchanged} unchanged)\n"
        ));
    }
    let total_pending = pending.len();
    let mut rollup_count = 0usize;
    let mut total_claims = 0usize;
    let mut total_corrections = 0usize;
    let mut current_index = index;
    for checkpoint_slice in pending.chunks(CONSOLIDATE_CHECKPOINT_BATCH) {
        let batch_docs = consolidate_batch(&consolidator, checkpoint_slice, group, workers)?;
        let (done_batch, batch_ext) = persist_rollups(
            settings,
            current_index,
            &mut store,
            batch_docs,
            extractor.as_ref(),
            workers,
        )?;
        rollup_count += done_batch;
        if let Some(s) = batch_ext {
            total_claims += s.claims;
            total_corrections += s.corrections;
        }
        if total_pending > CONSOLIDATE_CHECKPOINT_BATCH {
            eprintln!("consolidated {rollup_count}/{total_pending} rollups");
        }
        current_index = SourceLexicalIndex::open(&settings.index_dir)?;
    }
    let extract_suffix = if do_extract {
        format!("; extracted {total_claims} claims, {total_corrections} corrections")
    } else {
        String::new()
    };
    Ok(format!(
        "consolidated {rollup_count} rollups from {total_docs} documents ({unchanged} unchanged){extract_suffix}\n"
    ))
}
