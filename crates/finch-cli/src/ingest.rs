use crate::commands::clip;
use crate::dates::{first_date, DATE_FIELDS};
use crate::{Options, Settings, EMBED_BATCH, STORE_BATCH_DOCUMENTS, TITLE_CHARS};
use finch_memory::{
    ingest_episode, ActorKind, ChunkOptions, EpisodeInput, IndexedSource, MemoryStore, SourceKind,
    SourceLexicalIndex, SourceLexicalIndexBuilder, Visibility,
};
use finch_types::{HnswIndexParams, MetricType, Status, StatusCode, ZResult};
use regex::Regex;
use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};
use std::sync::LazyLock;

const ID_FIELDS: &[&str] = &["id", "document_id"];
const TITLE_FIELDS: &[&str] = &["title", "subject"];

static HEADER_LINE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"^([A-Za-z][A-Za-z_-]{0,30}):\s?(.*)$").expect("fixed header pattern is valid")
});

#[derive(Clone, Copy, Eq, PartialEq)]
enum DocumentDelta {
    StoreAndIndex,
    IndexOnly,
    Unchanged,
}

struct ScanOutcome {
    total: usize,
    updated: usize,
    unchanged: usize,
    skipped: usize,
    ids: BTreeSet<String>,
    cleared_ids: Vec<String>,
    pending: Vec<finch_memory::SpanRecord>,
    store_written: bool,
    builder: Option<SourceLexicalIndexBuilder>,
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
    let mut store = if index_only {
        Some(MemoryStore::open(&settings.store)?)
    } else {
        None
    };
    let mut outcome = scan_corpus(settings, &root, previous.as_ref(), index_only, &mut store)?;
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
    if !index_only {
        if !outcome.pending.is_empty() {
            store_spans(settings, &mut store, std::mem::take(&mut outcome.pending))?;
            outcome.store_written = true;
        }
        let mut erase_ids = removed.clone();
        erase_ids.extend(outcome.cleared_ids);
        erase_removed_sources(settings, &mut store, &erase_ids)?;
        if outcome.store_written && settings.embed_command.is_some() {
            if let Some(store) = &store {
                store.ensure_span_hnsw_index(HnswIndexParams::new(MetricType::Cosine), None)?;
            }
        }
    }
    if let Some(builder) = outcome.builder {
        builder.write(&settings.index_dir)?;
    } else if outcome.updated > 0 || !removed.is_empty() {
        write_lexical_index(settings, &root)?;
    }
    if incremental {
        Ok(format!(
            "synced: {} added/updated, {} unchanged, {} deleted; skipped {} files that are not UTF-8 text\n",
            outcome.updated,
            outcome.unchanged,
            removed.len(),
            outcome.skipped
        ))
    } else {
        Ok(format!(
            "added {} documents; skipped {} files that are not UTF-8 text\n",
            outcome.total, outcome.skipped
        ))
    }
}

fn scan_corpus(
    settings: &Settings,
    root: &Path,
    previous: Option<&SourceLexicalIndex>,
    index_only: bool,
    store: &mut Option<MemoryStore>,
) -> ZResult<ScanOutcome> {
    let mut builder = previous.is_none().then(SourceLexicalIndexBuilder::new);
    let mut pending = Vec::new();
    let mut pending_docs = 0usize;
    let mut total = 0usize;
    let mut updated = 0usize;
    let mut unchanged = 0usize;
    let mut skipped = 0usize;
    let mut ids = BTreeSet::new();
    let mut cleared_ids = Vec::new();
    let mut store_written = false;
    for path in text_files(root)? {
        let Ok(text) = std::fs::read_to_string(&path) else {
            skipped += 1;
            continue;
        };
        let relative = path.strip_prefix(root).unwrap_or(&path);
        let mut document = Document::read(relative, text);
        keep_id_unique(&mut ids, &mut document, relative)?;
        let spans = document_spans(settings, &document, relative, total as i64);
        let span_ids = spans.iter().map(|span| span.id.clone()).collect::<Vec<_>>();
        let delta = document_delta(previous, &document, &span_ids);
        if let Some(builder) = &mut builder {
            builder.add_source(IndexedSource {
                source_id: &document.id,
                title: &document.title,
                metadata: &document.metadata,
                directory: &document.directory,
                body: &document.text,
                date_ms: document.date_ms,
                span_ids,
            })?;
        }
        total += 1;
        match delta {
            DocumentDelta::Unchanged => unchanged += 1,
            DocumentDelta::IndexOnly => updated += 1,
            DocumentDelta::StoreAndIndex => {
                updated += 1;
                if !index_only {
                    if spans.is_empty() {
                        if previous
                            .and_then(|prev| prev.span_ids_for_source(&document.id))
                            .is_some_and(|prev_spans| !prev_spans.is_empty())
                        {
                            cleared_ids.push(document.id.clone());
                        }
                    } else {
                        pending.extend(spans);
                        pending_docs += 1;
                        if pending_docs.is_multiple_of(STORE_BATCH_DOCUMENTS) {
                            store_spans(settings, store, std::mem::take(&mut pending))?;
                            store_written = true;
                        }
                    }
                }
            }
        }
    }
    Ok(ScanOutcome {
        total,
        updated,
        unchanged,
        skipped,
        ids,
        cleared_ids,
        pending,
        store_written,
        builder,
    })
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
    if info.metadata != document.metadata {
        return DocumentDelta::IndexOnly;
    }
    DocumentDelta::Unchanged
}

fn erase_removed_sources(
    settings: &Settings,
    store: &mut Option<MemoryStore>,
    removed: &[String],
) -> ZResult<()> {
    if removed.is_empty() {
        return Ok(());
    }
    if store.is_none() {
        *store = Some(MemoryStore::open(&settings.store)?);
    }
    let store = store
        .as_ref()
        .ok_or_else(|| Status::internal("store is not open"))?;
    store.erase_episodes(&settings.scope, removed)?;
    Ok(())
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
        let spans = document_spans(settings, &document, relative, builder.source_count() as i64);
        builder.add_source(IndexedSource {
            source_id: &document.id,
            title: &document.title,
            metadata: &document.metadata,
            directory: &document.directory,
            body: &document.text,
            date_ms: document.date_ms,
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

fn document_spans(
    settings: &Settings,
    document: &Document,
    relative: &Path,
    sequence_no: i64,
) -> Vec<finch_memory::SpanRecord> {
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
    ingest_episode(input, sequence_no, &ChunkOptions::default()).spans
}

fn store_spans(
    settings: &Settings,
    store: &mut Option<MemoryStore>,
    spans: Vec<finch_memory::SpanRecord>,
) -> ZResult<()> {
    if spans.is_empty() {
        return Ok(());
    }
    let mut records = Vec::with_capacity(spans.len());
    if settings.embed_command.is_some() {
        for batch in spans.chunks(EMBED_BATCH) {
            let texts = batch
                .iter()
                .map(|span| span.text.clone())
                .collect::<Vec<_>>();
            records.extend(batch.iter().cloned().zip(settings.embed(&texts)?));
        }
    } else {
        records.extend(spans.iter().cloned().map(|span| (span, Vec::new())));
    }
    let Some((_, first)) = records.first() else {
        return Ok(());
    };
    let embedding_dim = first.len().max(1);
    if store.is_none() {
        *store = Some(match MemoryStore::open(&settings.store) {
            Ok(store) => store,
            Err(error) if error.code() == StatusCode::NotFound => {
                MemoryStore::create(&settings.store, embedding_dim, false)?
            }
            Err(error) => return Err(error),
        });
    }
    let store = store
        .as_ref()
        .ok_or_else(|| Status::internal("store is not open"))?;
    let documents = spans
        .iter()
        .map(|span| span.source_id.clone())
        .collect::<BTreeSet<_>>();
    store.erase_episodes(&settings.scope, &documents.into_iter().collect::<Vec<_>>())?;
    store.append_vector_spans(&records)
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
    id_from_header: bool,
    pub(crate) title: String,
    pub(crate) metadata: String,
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
        Self {
            id,
            id_from_header,
            title: clip(&title, TITLE_CHARS).to_string(),
            metadata,
            directory,
            date_ms,
            text: text.to_string(),
        }
    }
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
                [ID_FIELDS, TITLE_FIELDS, DATE_FIELDS]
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
