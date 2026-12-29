use crate::commands::clip;
use crate::context::compact_metadata_str;
use crate::dates::{first_date, format_date, now_ms, parse_date, DATE_FIELDS};
use crate::extract::{
    extract_documents, resolve_extractor, ExtractCandidate, ExtractStats, Extractor,
};
use crate::{EmbedKind, Options, Settings, EMBED_BATCH, STORE_BATCH_DOCUMENTS, TITLE_CHARS};
use finch_memory::{
    ingest_episode, ActorKind, ChunkOptions, EpisodeInput, IndexedSource, IngestedEpisode,
    MemoryStore, SourceFilter, SourceKind, SourceLexicalIndex, SourceLexicalIndexBuilder,
    Visibility,
};
use finch_types::{HnswIndexParams, MetricType, Status, StatusCode, ZResult};
use regex::Regex;
use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};
use std::sync::LazyLock;

const ID_FIELDS: &[&str] = &["id", "document_id"];
const TITLE_FIELDS: &[&str] = &["title", "subject"];
const SUMMARY_FIELDS: &[&str] = &["summary", "abstract"];
const SUMMARY_CHARS: usize = 240;

static HEADER_LINE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"^([\p{L}][\p{L}_-]{0,30}):\s?(.*)$").expect("fixed header pattern is valid")
});

#[derive(Clone, Copy, Eq, PartialEq)]
enum DocumentDelta {
    StoreAndIndex,
    IndexOnly,
    Unchanged,
}

struct ExtractConfig<'a> {
    extractor: Extractor,
    filter: SourceFilter<'a>,
    existing_episodes: BTreeSet<String>,
}

struct ScanOutcome {
    total: usize,
    updated: usize,
    unchanged: usize,
    skipped: usize,
    ids: BTreeSet<String>,
    cleared_ids: Vec<String>,
    pending: Vec<(finch_memory::SpanRecord, String)>,
    to_extract: Vec<ExtractCandidate>,
    store_written: bool,
    builder: Option<SourceLexicalIndexBuilder>,
}

pub(crate) fn open_existing_store(settings: &Settings) -> ZResult<Option<MemoryStore>> {
    match MemoryStore::open(settings.postgres_store()?) {
        Ok(store) => Ok(Some(store)),
        Err(err) if err.code() == StatusCode::NotFound => Ok(None),
        Err(err) => Err(err),
    }
}

pub(crate) fn open_or_create_store<'a>(
    settings: &Settings,
    store: &'a mut Option<MemoryStore>,
    dim: usize,
) -> ZResult<&'a MemoryStore> {
    if store.is_none() {
        *store = Some(match open_existing_store(settings)? {
            Some(existing) => existing,
            None => MemoryStore::create(settings.postgres_store()?, dim.max(1), false)?,
        });
    }
    store
        .as_ref()
        .ok_or_else(|| Status::internal("store is not open"))
}

pub(crate) fn embed_for_store(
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
        vectors.extend(settings.embed(chunk, EmbedKind::Document)?);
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

fn build_extract_config<'a>(
    settings: &'a Settings,
    options: &'a Options,
    index_only: bool,
    previous: Option<&SourceLexicalIndex>,
    store: &mut Option<MemoryStore>,
) -> ZResult<Option<ExtractConfig<'a>>> {
    let extract_source = match options.flag("extract-source") {
        Some(raw) => {
            let trimmed = raw.trim().trim_end_matches('/');
            if trimmed.is_empty() {
                return Err(Status::invalid_argument(
                    "--extract-source needs a non-empty directory prefix",
                ));
            }
            Some(trimmed)
        }
        None => None,
    };
    let enabled = options.flag("extract").is_some()
        || extract_source.is_some()
        || options.flag("extract-model").is_some();
    if !enabled {
        return Ok(None);
    }
    if index_only {
        return Err(Status::invalid_argument(
            "--extract cannot be combined with --index-only",
        ));
    }
    let extractor = resolve_extractor(settings, options)?;
    let filter = SourceFilter {
        directory_prefix: extract_source,
        after_ms: None,
        before_ms: None,
    };
    let mut existing_episodes = BTreeSet::new();
    if let Some(prev) = previous {
        let matching_ids: Vec<String> = prev
            .sources_matching(filter)
            .into_iter()
            .map(|(id, _)| id.to_string())
            .collect();
        if !matching_ids.is_empty() {
            if store.is_none() {
                *store = open_existing_store(settings)?;
            }
            if let Some(open_store) = store.as_ref() {
                existing_episodes =
                    open_store.existing_episode_ids(&settings.scope, &matching_ids)?;
            }
        }
    }
    Ok(Some(ExtractConfig {
        extractor,
        filter,
        existing_episodes,
    }))
}

fn format_add_summary(
    incremental: bool,
    outcome: &ScanOutcome,
    removed_count: usize,
    extract_stats: Option<&ExtractStats>,
) -> String {
    let extract_suffix = extract_stats.map_or_else(String::new, |stats| {
        format!(
            "; extracted {} documents ({} claims, {} corrections)",
            stats.docs, stats.claims, stats.corrections
        )
    });
    if incremental {
        format!(
            "synced: {} added/updated, {} unchanged, {} deleted; skipped {} files that are not UTF-8 text{extract_suffix}\n",
            outcome.updated, outcome.unchanged, removed_count, outcome.skipped
        )
    } else {
        format!(
            "added {} documents; skipped {} files that are not UTF-8 text{extract_suffix}\n",
            outcome.total, outcome.skipped
        )
    }
}

fn commit_store_changes(
    settings: &Settings,
    store: &mut Option<MemoryStore>,
    outcome: &mut ScanOutcome,
    removed: &[String],
    extract_cfg: Option<&ExtractConfig<'_>>,
) -> ZResult<ExtractStats> {
    if !outcome.pending.is_empty() {
        store_spans(settings, store, std::mem::take(&mut outcome.pending))?;
        outcome.store_written = true;
    }
    let mut erase_ids = removed.to_vec();
    erase_ids.extend(std::mem::take(&mut outcome.cleared_ids));
    if !erase_ids.is_empty() {
        if store.is_none() {
            *store = open_existing_store(settings)?;
        }
        if let Some(open_store) = store.as_ref() {
            open_store.erase_episodes(&settings.scope, &erase_ids)?;
        }
    }
    let mut extract_stats = ExtractStats::default();
    if let Some(cfg) = extract_cfg {
        if !outcome.to_extract.is_empty() {
            extract_stats = extract_documents(
                settings,
                &cfg.extractor,
                store,
                std::mem::take(&mut outcome.to_extract),
            )?;
            outcome.store_written = true;
        }
    }
    if outcome.store_written && settings.embed_command.is_some() {
        if let Some(open_store) = store.as_ref() {
            if open_store.embedding_dim()? > 1 {
                open_store
                    .ensure_span_hnsw_index(HnswIndexParams::new(MetricType::Cosine), None)?;
            }
        }
    }
    Ok(extract_stats)
}

pub(crate) fn add(settings: &Settings, options: &Options) -> ZResult<String> {
    let root = PathBuf::from(options.text());
    if !root.is_dir() {
        return Err(Status::invalid_argument("finch add needs a directory"));
    }
    let index_only = options.flag("index-only").is_some();
    let sync = options.flag("sync").is_some();
    if index_only && sync {
        return Err(Status::invalid_argument(
            "--sync cannot be combined with --index-only",
        ));
    }
    SourceLexicalIndex::check_replaceable(&settings.index_dir)?;
    let previous = if sync {
        SourceLexicalIndex::open(&settings.index_dir).ok()
    } else {
        None
    };
    let mut store = None;
    let extract_cfg =
        build_extract_config(settings, options, index_only, previous.as_ref(), &mut store)?;
    if index_only {
        store = Some(MemoryStore::open(settings.postgres_store()?)?);
    }
    let mut outcome = scan_corpus(
        settings,
        &root,
        previous.as_ref(),
        index_only,
        extract_cfg.as_ref(),
        &mut store,
    )?;
    if outcome.total == 0 {
        return Err(Status::invalid_argument("no text files found"));
    }
    let removed = previous.as_ref().map_or_else(Vec::new, |prev| {
        prev.source_ids()
            .filter(|id| !outcome.ids.contains(*id))
            .map(str::to_string)
            .collect()
    });
    let incremental = previous.is_some();
    drop(previous);
    let extract_stats = if index_only {
        ExtractStats::default()
    } else {
        commit_store_changes(
            settings,
            &mut store,
            &mut outcome,
            &removed,
            extract_cfg.as_ref(),
        )?
    };
    if let Some(builder) = outcome.builder.take() {
        builder.write(&settings.index_dir)?;
    } else if outcome.updated > 0 || !removed.is_empty() {
        write_lexical_index(settings, &root)?;
    }
    Ok(format_add_summary(
        incremental,
        &outcome,
        removed.len(),
        extract_cfg.is_some().then_some(&extract_stats),
    ))
}

struct ScanState<'a> {
    settings: &'a Settings,
    previous: Option<&'a SourceLexicalIndex>,
    extract_cfg: Option<&'a ExtractConfig<'a>>,
    store: &'a mut Option<MemoryStore>,
    pending_docs: usize,
    outcome: ScanOutcome,
}

impl ScanState<'_> {
    fn route(
        &mut self,
        delta: DocumentDelta,
        document: Document,
        ingested: IngestedEpisode,
    ) -> ZResult<()> {
        let wants_extract = self
            .extract_cfg
            .is_some_and(|cfg| cfg.filter.matches(&document.directory, None));
        let needs_backfill = wants_extract
            && self
                .extract_cfg
                .is_some_and(|cfg| !cfg.existing_episodes.contains(&document.id));
        match delta {
            DocumentDelta::Unchanged | DocumentDelta::IndexOnly => {
                if delta == DocumentDelta::Unchanged {
                    self.outcome.unchanged += 1;
                } else {
                    self.outcome.updated += 1;
                }
                if needs_backfill && !ingested.spans.is_empty() {
                    self.outcome.to_extract.push(ExtractCandidate {
                        document,
                        ingested,
                        restore_spans_on_error: true,
                        preserve_existing_spans: false,
                    });
                }
            }
            DocumentDelta::StoreAndIndex => {
                self.outcome.updated += 1;
                if ingested.spans.is_empty() {
                    let should_clear = self.previous.is_none()
                        || self
                            .previous
                            .and_then(|prev| prev.span_ids_for_source(&document.id))
                            .is_some_and(|prev_spans| !prev_spans.is_empty());
                    if should_clear {
                        self.outcome.cleared_ids.push(document.id);
                    }
                } else if wants_extract {
                    self.outcome.to_extract.push(ExtractCandidate {
                        document,
                        ingested,
                        restore_spans_on_error: false,
                        preserve_existing_spans: false,
                    });
                } else {
                    self.outcome
                        .pending
                        .extend(ingested.spans.into_iter().map(|span| {
                            let embed = span_embed_text(&document, &span.text);
                            (span, embed)
                        }));
                    self.pending_docs += 1;
                    if self.pending_docs.is_multiple_of(STORE_BATCH_DOCUMENTS) {
                        store_spans(
                            self.settings,
                            self.store,
                            std::mem::take(&mut self.outcome.pending),
                        )?;
                        self.outcome.store_written = true;
                    }
                }
            }
        }
        Ok(())
    }
}

fn scan_corpus(
    settings: &Settings,
    root: &Path,
    previous: Option<&SourceLexicalIndex>,
    index_only: bool,
    extract_cfg: Option<&ExtractConfig<'_>>,
    store: &mut Option<MemoryStore>,
) -> ZResult<ScanOutcome> {
    let mut state = ScanState {
        settings,
        previous,
        extract_cfg,
        store,
        pending_docs: 0,
        outcome: ScanOutcome {
            total: 0,
            updated: 0,
            unchanged: 0,
            skipped: 0,
            ids: BTreeSet::new(),
            cleared_ids: Vec::new(),
            pending: Vec::new(),
            to_extract: Vec::new(),
            store_written: false,
            builder: previous.is_none().then(SourceLexicalIndexBuilder::new),
        },
    };
    for path in text_files(root)? {
        let Ok(text) = std::fs::read_to_string(&path) else {
            state.outcome.skipped += 1;
            continue;
        };
        let relative = path.strip_prefix(root).unwrap_or(&path);
        let mut document = Document::read(relative, text);
        keep_id_unique(&mut state.outcome.ids, &mut document, relative)?;
        let ingested = document_episode(settings, &document, relative, state.outcome.total as i64);
        let span_ids = ingested
            .spans
            .iter()
            .map(|span| span.id.clone())
            .collect::<Vec<_>>();
        let delta = document_delta(previous, &document, &span_ids);
        if let Some(builder) = &mut state.outcome.builder {
            builder.add_source(IndexedSource {
                source_id: &document.id,
                title: &document.title,
                metadata: &document.metadata,
                directory: &document.directory,
                body: &document.text,
                date_ms: document.date_ms,
                summary: &document.summary,
                span_ids,
            })?;
        }
        state.outcome.total += 1;
        if index_only {
            if delta == DocumentDelta::Unchanged {
                state.outcome.unchanged += 1;
            } else {
                state.outcome.updated += 1;
            }
        } else {
            state.route(delta, document, ingested)?;
        }
    }
    Ok(state.outcome)
}

fn document_delta(
    previous: Option<&SourceLexicalIndex>,
    document: &Document,
    span_ids: &[String],
) -> DocumentDelta {
    let Some(previous) = previous else {
        return DocumentDelta::StoreAndIndex;
    };
    let Some(info) = previous.source_info(&document.id) else {
        return DocumentDelta::StoreAndIndex;
    };
    let store_same = info.date_ms == document.date_ms
        && info.title == document.title
        && info.directory == document.directory
        && previous.span_ids_for_source(&document.id) == Some(span_ids);
    if !store_same {
        return DocumentDelta::StoreAndIndex;
    }
    if info.metadata != document.metadata || info.summary != document.summary {
        return DocumentDelta::IndexOnly;
    }
    DocumentDelta::Unchanged
}

fn write_lexical_index(settings: &Settings, root: &Path) -> ZResult<()> {
    let mut builder = SourceLexicalIndexBuilder::new();
    let mut ids = BTreeSet::new();
    for path in text_files(root)? {
        let Ok(text) = std::fs::read_to_string(&path) else {
            continue;
        };
        let relative = path.strip_prefix(root).unwrap_or(&path);
        let mut document = Document::read(relative, text);
        keep_id_unique(&mut ids, &mut document, relative)?;
        let spans =
            document_episode(settings, &document, relative, builder.source_count() as i64).spans;
        builder.add_source(IndexedSource {
            source_id: &document.id,
            title: &document.title,
            metadata: &document.metadata,
            directory: &document.directory,
            body: &document.text,
            date_ms: document.date_ms,
            summary: &document.summary,
            span_ids: spans.iter().map(|span| span.id.clone()).collect(),
        })?;
    }
    builder.write(&settings.index_dir)
}

pub(crate) fn keep_id_unique(
    ids: &mut BTreeSet<String>,
    document: &mut Document,
    relative: &Path,
) -> ZResult<()> {
    if !document.id_from_header && ids.contains(&document.id) {
        document.id = relative.display().to_string();
    }
    if !ids.insert(document.id.clone()) {
        return Err(Status::invalid_argument(format!(
            "two documents have the id {}; the second is {}",
            document.id,
            relative.display()
        )));
    }
    Ok(())
}

pub(crate) fn document_episode(
    settings: &Settings,
    document: &Document,
    relative: &Path,
    sequence_no: i64,
) -> IngestedEpisode {
    let path = relative.display().to_string();
    let metadata = serde_json::json!({"path": path, "title": document.title});
    let input = EpisodeInput {
        id: Some(document.id.clone()),
        scope: settings.scope.clone(),
        visibility: Visibility::Shared,
        policy_tags: Vec::new(),
        source_kind: SourceKind::Import,
        actor: ActorKind::External,
        sequence_no,
        event_time_ms: document.date_ms,
        valid_from_ms: None,
        valid_to_ms: None,
        raw_text: document.text.clone(),
        blob_ref: Some(path),
        mime_type: Some("text/plain".to_string()),
        causal_parent_ids: Vec::new(),
        metadata_json: Some(metadata.to_string()),
    };
    ingest_episode(input, now_ms(), &ChunkOptions::default())
}

pub(crate) fn span_embed_text(document: &Document, span_text: &str) -> String {
    let mut parts = Vec::new();
    if !document.directory.is_empty() {
        parts.push(document.directory.as_str().to_string());
    }
    if let Some(ms) = document.date_ms {
        parts.push(format_date(ms));
    }
    if !document.title.is_empty() {
        parts.push(clip(&document.title, 100).to_string());
    }
    let meta = compact_metadata_str(&document.metadata, 140);
    if !meta.is_empty() {
        parts.push(meta);
    }
    if parts.is_empty() {
        return span_text.to_string();
    }
    let header = parts.join(" | ");
    format!("[{}]\n{span_text}", clip(&header, 240))
}

pub(crate) fn store_spans(
    settings: &Settings,
    store: &mut Option<MemoryStore>,
    spans: Vec<(finch_memory::SpanRecord, String)>,
) -> ZResult<()> {
    if spans.is_empty() {
        return Ok(());
    }
    if store.is_none() {
        *store = open_existing_store(settings)?;
    }
    let texts: Vec<String> = spans.iter().map(|(_, text)| text.clone()).collect();
    let vecs = embed_for_store(settings, store.as_ref(), &texts)?;
    let dim = vecs.first().map_or(1, Vec::len).max(1);
    let open_store = open_or_create_store(settings, store, dim)?;
    let documents: Vec<String> = spans
        .iter()
        .map(|(span, _)| span.source_id.clone())
        .collect::<BTreeSet<_>>()
        .into_iter()
        .collect();
    let records: Vec<_> = spans.into_iter().map(|(span, _)| span).zip(vecs).collect();
    open_store.erase_episodes(&settings.scope, &documents)?;
    open_store.append_vector_spans(&records)
}

fn text_files(root: &Path) -> ZResult<Vec<PathBuf>> {
    let mut files = Vec::new();
    let mut dirs = vec![root.to_path_buf()];
    while let Some(dir) = dirs.pop() {
        for entry in std::fs::read_dir(&dir).map_err(Status::from)? {
            let path = entry.map_err(Status::from)?.path();
            if path
                .file_name()
                .and_then(|name| name.to_str())
                .is_some_and(|name| name.starts_with('.'))
            {
                continue;
            }
            if path.is_dir() {
                dirs.push(path);
            } else {
                files.push(path);
            }
        }
    }
    files.sort();
    Ok(files)
}

pub(crate) struct Document {
    pub(crate) id: String,
    pub(crate) id_from_header: bool,
    pub(crate) title: String,
    pub(crate) metadata: String,
    pub(crate) summary: String,
    pub(crate) directory: String,
    pub(crate) date_ms: Option<i64>,
    pub(crate) text: String,
}

impl Document {
    pub(crate) fn read(relative: &Path, file_text: String) -> Self {
        let (header, text) = split_header(&file_text);
        let field = |names: &[&str]| {
            names.iter().find_map(|name| {
                header
                    .iter()
                    .find(|(key, value)| key == name && !value.is_empty())
                    .map(|(_, value)| value.clone())
            })
        };
        let directory = relative
            .parent()
            .map(|parent| parent.display().to_string())
            .unwrap_or_default();
        let stem = relative
            .file_stem()
            .map(|stem| stem.to_string_lossy().to_string())
            .unwrap_or_default();
        let header_id = field(ID_FIELDS);
        let id_from_header = header_id.is_some();
        let id = header_id.unwrap_or_else(|| relative.with_extension("").display().to_string());
        let title = field(TITLE_FIELDS).unwrap_or_else(|| {
            let first = text
                .lines()
                .map(str::trim)
                .find(|line| !line.is_empty())
                .unwrap_or("");
            let folder = Path::new(&directory)
                .file_name()
                .map(|name| name.to_string_lossy().to_string())
                .unwrap_or_default();
            if first.split_whitespace().count() <= 3 || first == folder {
                format!("{first} — {}", stem.replace(['-', '_'], " "))
            } else {
                first.to_string()
            }
        });
        let date_ms = field(DATE_FIELDS)
            .and_then(|value| first_date(&value))
            .or_else(|| first_date(&stem))
            .or_else(|| first_date(&text.lines().take(20).collect::<Vec<_>>().join("\n")));
        let metadata = format_header_metadata(&header);
        let title = clip(&title, TITLE_CHARS).to_string();
        let summary = field(SUMMARY_FIELDS)
            .map(|value| {
                let single = value.split_whitespace().collect::<Vec<_>>().join(" ");
                clip(&single, SUMMARY_CHARS).to_string()
            })
            .unwrap_or_else(|| extract_document_summary(&title, text));
        Self {
            id,
            id_from_header,
            title,
            metadata,
            summary,
            directory,
            date_ms,
            text: text.to_string(),
        }
    }
}

fn normalize_summary_line(line: &str) -> String {
    line.trim_start_matches(['#', '-', '*', '>'])
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
}

fn extract_document_summary(title: &str, body: &str) -> String {
    let norm_title = normalize_summary_line(title).to_lowercase();
    let (mut dated, mut fallback_dated, mut headings) = (Vec::new(), Vec::new(), Vec::new());
    let (mut opening, mut fallback_opening) = (None::<String>, None::<String>);
    for raw_line in body.lines().take(250) {
        let trimmed = raw_line.trim();
        if trimmed.is_empty()
            || trimmed.starts_with("```")
            || trimmed
                .chars()
                .all(|c| matches!(c, '-' | '=' | '*' | '_' | '|'))
        {
            continue;
        }
        let clean = normalize_summary_line(trimmed);
        if clean.len() < 4 || clean.to_lowercase() == norm_title {
            continue;
        }
        if trimmed.starts_with('#') {
            if headings.len() < 2 {
                headings.push(clean);
            }
            continue;
        }
        let Some(cap) = HEADER_LINE.captures(&clean) else {
            if opening.is_none() {
                opening = Some(clean);
            } else if dated.len() < 3 && first_date(&clean).is_some() {
                dated.push(clean);
            }
            continue;
        };
        let key = cap.get(1).map_or("", |m| m.as_str());
        let val = cap.get(2).map_or("", |m| m.as_str()).trim();
        if val.is_empty()
            || parse_date(val).is_some()
            || (val.len() == 10 && first_date(val).is_some())
            || DATE_FIELDS.iter().any(|f| f.eq_ignore_ascii_case(key))
        {
            continue;
        }
        if opening.is_none() {
            if fallback_opening.is_none() {
                fallback_opening = Some(clean);
            } else if fallback_dated.len() < 3 && first_date(val).is_some() {
                fallback_dated.push(clean);
            }
        } else if dated.len() < 3 && first_date(val).is_some() {
            dated.push(clean);
        }
    }
    let (opening, dated) = if opening.is_some() {
        (opening, dated)
    } else {
        (fallback_opening, fallback_dated)
    };
    let mut parts = Vec::<String>::new();
    let mut seen = BTreeSet::<String>::new();
    for (raw, max_chars) in opening
        .iter()
        .map(|s| (s.as_str(), 110))
        .chain(headings.iter().map(|s| (s.as_str(), 60)))
        .chain(dated.iter().map(|s| (s.as_str(), 95)))
    {
        let clipped = clip(raw, max_chars).trim().to_string();
        let key = clipped.to_lowercase();
        if !clipped.is_empty() && key != norm_title && seen.insert(key) {
            parts.push(clipped);
        }
    }
    clip(&parts.join("; "), SUMMARY_CHARS).to_string()
}

fn format_header_metadata(header: &[(String, String)]) -> String {
    let mut fields = BTreeMap::new();
    for (key, value) in header {
        if value.is_empty()
            || ID_FIELDS.contains(&key.as_str())
            || TITLE_FIELDS.contains(&key.as_str())
        {
            continue;
        }
        fields.insert(key.as_str(), value.as_str());
    }
    fields
        .into_iter()
        .map(|(k, v)| format!("{k}: {}", clip(v, 300)))
        .collect::<Vec<_>>()
        .join("\n")
}

pub(crate) fn split_header(text: &str) -> (Vec<(String, String)>, &str) {
    let mut fields = Vec::<(String, String)>::new();
    let mut offset = 0;
    for row in text.split_inclusive('\n') {
        offset += row.len();
        if row.trim().is_empty() {
            let known = fields.iter().any(|(name, _)| {
                [ID_FIELDS, TITLE_FIELDS, DATE_FIELDS, SUMMARY_FIELDS]
                    .iter()
                    .any(|names| names.contains(&name.as_str()))
            });
            return if known {
                (fields, &text[offset..])
            } else {
                (Vec::new(), text)
            };
        }
        let Some(captures) = HEADER_LINE.captures(row.trim_end()) else {
            break;
        };
        fields.push((captures[1].to_lowercase(), captures[2].trim().to_string()));
    }
    (Vec::new(), text)
}
