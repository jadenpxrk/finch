//! `finch`: commands that let an agent search and read a store of documents from its shell.

mod ask;

use std::cmp::Reverse;
use std::collections::{BTreeMap, BTreeSet};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::LazyLock;

use finch_memory::{
    date_day_words_in_text, ingest_episode, lexical_terms, ActorKind, ChunkOptions, EpisodeInput,
    IndexedSource, MemoryScope, MemoryStore, PostgresStore, SourceFilter, SourceKind,
    SourceLexicalIndex, SourceLexicalIndexBuilder, SourceSpanSelection, SourceTexts,
    SpanQueryFilter, SpanQueryResult, SpanSearchHit, Visibility,
};
use finch_types::{HnswIndexParams, MetricType, Status, StatusCode, ZResult};
use regex::{Regex, RegexBuilder};

const HELP: &str = "\
finch: search and read a store of documents.

  finch add DIR [--index-only]
      Adds each text file under DIR as one document and writes the keyword index.
      --index-only writes only the index, for documents that the store holds.
  finch ask \"QUESTION\" [--model M] [--synth-model M] [--effort E] [--steps N] [--verify] [--json]
      Answers QUESTION with an LLM agent that uses the commands below, and cites documents.
      The defaults are claude-opus-5-5, medium effort, and 20 steps. --verify runs a second
      independent alternate-phrasing search and evidence-grounded synthesis on hard questions;
      --synth-model overrides the model used only for that final synthesis call.
  finch prompt
      Prints the system instructions that finch ask gives the agent.
  finch context \"QUESTION\" [--source DIR] [--after YYYY-MM-DD] [--before YYYY-MM-DD]
                [--sort date|oldest] [--sources N] [--pool N] [--chars N]
      Prints the best passages of the documents that match QUESTION. Read it first.
      With a rerank command, it reranks the best N documents (default 120) first.
  finch find \"QUERY\" [--source DIR] [--after YYYY-MM-DD] [--before YYYY-MM-DD]
             [--sort date|oldest] [--limit N] [--offset N] [--exact | --semantic]
      Lists the documents that match QUERY: id, date, folder, title, best line.
      It ranks by keywords and by meaning. --exact uses keywords only; --semantic uses meaning only.
  finch list [DIR] [--after YYYY-MM-DD] [--before YYYY-MM-DD] [--sort date|oldest]
             [--snippets] [--limit N] [--offset N]
      Lists folders with document counts, or documents inside DIR. --snippets adds a first-line preview.
  finch show ID [--grep TERM] [--lines A-B]
      Prints one document with its metadata. --grep prints only the paragraphs that contain TERM.
  finch links ID [--limit N]
      Lists outbound references, incoming backlinks and shared metadata/entity links, and small-folder siblings.
  finch similar ID [--limit N]
      Lists documents similar by rare words and by meaning: other versions, events or customers.
  finch grep REGEX [--source DIR] [--after YYYY-MM-DD] [--before YYYY-MM-DD] [--limit N] [--offset N]
      Finds exact text in matching documents (or every document in DIR when small).
  finch check ID \"TEXT\"
      Prints the lines of ID that contain TEXT, or the closest lines.
  Put -- before text that starts with --, as in finch grep -- \"--force\".

Settings:
  FINCH_POSTGRES_URL   Postgres server with pgvector. This setting is necessary.
  FINCH_STORE          Store name, a Postgres schema. The default is finch_documents.
  FINCH_INDEX          Directory of the keyword index. The default is ./finch-index.
  FINCH_SPACE          Memory space of the documents. The default is memory.
  FINCH_EMBED_COMMAND  Shell command that embeds text. It reads a JSON array of strings
                       and writes a JSON array of vectors. Without it, find uses keywords only.
  ANTHROPIC_API_KEY    Claude API key for finch ask. FINCH_ASK_MODEL / FINCH_SYNTH_MODEL set models.
  GEMINI_API_KEY       Gemini API key when --model or --synth-model starts with gemini-.
                       Set FINCH_GEMINI_VERTEX=1 (or FINCH_VERTEX_PROJECT / FINCH_VERTEX_LOCATION)
                       to route gemini- models through Vertex AI (prefers authorized_user ADC from
                       gcloud auth application-default login, falling back to GEMINI_API_KEY).
  FINCH_RERANK_COMMAND Shell command that scores documents for context. It reads
                       {\"query\": Q, \"documents\": [...]} and writes a JSON array of scores.
                       Large pools may run concurrently in batches of up to 60 documents.
  FINCH_EXPAND_COMMAND Optional shell command that expands a query into alternate phrasings for
                       context. It reads {\"query\": Q} and writes a JSON array of strings.
";

const CONTEXT_SOURCES: usize = 20;
const CONTEXT_POOL: usize = 120;
const CONTEXT_SPANS_PER_SOURCE: usize = 3;
const CONTEXT_CHARS: usize = 95_000;
const RERANK_DOC_CHARS: usize = 1_500;
const RERANK_BATCH_SIZE: usize = 60;
const FIND_LIMIT: usize = 20;
const FIND_SORT_POOL: usize = 100;
const LIST_LIMIT: usize = 30;
const LINKS_LIMIT: usize = 25;
const SIBLING_FOLDER_MAX: usize = 25;
const FILTERED_CANDIDATES: usize = 5_000;
const SHOW_LINES: usize = 300;
const SIMILAR_TERMS: usize = 24;
const GREP_CANDIDATES: usize = 5_000;
const GREP_LIMIT: usize = 30;
const EMBED_BATCH: usize = 64;
const STORE_BATCH_DOCUMENTS: usize = 256;
const TITLE_CHARS: usize = 120;

static DATE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(
        r"(?:^|\D)((?:19|20)\d{2}-\d{2}-\d{2}(?:[T ]\d{2}:\d{2}(?::\d{2})?(?:\.\d+)?(?:[Zz]|[+-]\d{2}:?\d{2})?)?)(?:\D|$)",
    )
    .expect("fixed date pattern is valid")
});

// The header names that `Document` reads for its id, title, and date (latest update first).
const ID_FIELDS: &[&str] = &["id", "document_id"];
const TITLE_FIELDS: &[&str] = &["title", "subject"];
const DATE_FIELDS: &[&str] = &[
    "updated",
    "updated_at",
    "last_updated",
    "last_modified",
    "date",
    "created",
    "created_at",
    "timestamp",
    "sent",
];

static HEADER_LINE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"^([A-Za-z][A-Za-z_-]{0,30}):\s?(.*)$").expect("fixed header pattern is valid")
});
static TICKET_REF: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"\b([A-Z]{2,6}-\d{2,7})\b").expect("fixed ticket ref pattern is valid")
});
static PR_REF: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"\bPR[\s#]+(\d{3,7})\b").expect("fixed PR ref pattern is valid"));
static SLUG_REF: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?:^|[\s/,:(])([a-z0-9]+(?:[-_][a-z0-9]+){2,})(?:\.[a-z]{2,5})?(?:$|[\s,)\]])")
        .expect("fixed slug ref pattern is valid")
});

fn main() {
    let args = std::env::args().skip(1).collect::<Vec<_>>();
    match run(&args) {
        Ok(output) => print!("{output}"),
        Err(error) => {
            eprintln!("finch: {}", error.message());
            std::process::exit(1);
        }
    }
}

fn run(args: &[String]) -> ZResult<String> {
    let Some((command, rest)) = args.split_first() else {
        return Ok(HELP.to_string());
    };
    if command == "prompt" {
        return Ok(format!("{}\n", ask::SYSTEM));
    }
    let options = Options::parse(rest)?;
    let settings = Settings::from_env()?;
    match command.as_str() {
        "add" => add(&settings, &options),
        "ask" => ask::ask(&Memory::open(settings)?, &options),
        "context" => context(&Memory::open(settings)?, &options),
        "find" => find(&Memory::open(settings)?, &options),
        "list" => list(&Memory::open(settings)?, &options),
        "show" => show(&Memory::open(settings)?, &options),
        "links" => links(&Memory::open(settings)?, &options),
        "similar" => similar(&Memory::open(settings)?, &options),
        "grep" => grep(&Memory::open(settings)?, &options),
        "check" => check(&Memory::open(settings)?, &options),
        _ => Ok(HELP.to_string()),
    }
}

/// Positional words and `--name value` flags; `--exact`, `--index-only`, and `--json` take no value.
struct Options {
    words: Vec<String>,
    flags: BTreeMap<String, String>,
}

impl Options {
    fn parse(args: &[String]) -> ZResult<Self> {
        let mut words = Vec::new();
        let mut flags = BTreeMap::new();
        let mut args = args.iter();
        while let Some(arg) = args.next() {
            // After a bare `--`, a word that starts with `--` is text, not a flag.
            if arg == "--" {
                words.extend(args.cloned());
                break;
            }
            let Some(name) = arg.strip_prefix("--") else {
                words.push(arg.clone());
                continue;
            };
            let value = match name {
                "exact" | "semantic" | "index-only" | "json" | "verify" | "snippets" => {
                    String::new()
                }
                _ => args
                    .next()
                    .cloned()
                    .ok_or_else(|| Status::invalid_argument(format!("--{name} needs a value")))?,
            };
            flags.insert(name.to_string(), value);
        }
        Ok(Self { words, flags })
    }

    fn text(&self) -> String {
        self.words.join(" ")
    }

    fn flag(&self, name: &str) -> Option<&str> {
        self.flags.get(name).map(String::as_str)
    }

    fn number(&self, name: &str, default: usize) -> ZResult<usize> {
        self.flag(name).map_or(Ok(default), |value| {
            value
                .parse()
                .map_err(|_| Status::invalid_argument(format!("--{name} needs a number")))
        })
    }

    fn date(&self, name: &str, end_of_day: bool) -> ZResult<Option<i64>> {
        self.flag(name)
            .map(|value| {
                parse_date_bound(value, end_of_day).ok_or_else(|| {
                    Status::invalid_argument(format!("--{name} needs a date as YYYY-MM-DD"))
                })
            })
            .transpose()
    }
}

struct Settings {
    store: PostgresStore,
    index_dir: PathBuf,
    scope: MemoryScope,
    embed_command: Option<String>,
    rerank_command: Option<String>,
    expand_command: Option<String>,
}

impl Settings {
    fn from_env() -> ZResult<Self> {
        let var = |name: &str| std::env::var(name).ok().filter(|value| !value.is_empty());
        let url = var("FINCH_POSTGRES_URL")
            .ok_or_else(|| Status::invalid_argument("set FINCH_POSTGRES_URL"))?;
        Ok(Self {
            store: PostgresStore::new(
                url,
                var("FINCH_STORE").unwrap_or_else(|| "finch_documents".to_string()),
            ),
            index_dir: PathBuf::from(var("FINCH_INDEX").unwrap_or_else(|| "finch-index".into())),
            scope: MemoryScope::new(var("FINCH_SPACE").unwrap_or_else(|| "memory".to_string())),
            embed_command: var("FINCH_EMBED_COMMAND"),
            rerank_command: var("FINCH_RERANK_COMMAND"),
            expand_command: var("FINCH_EXPAND_COMMAND"),
        })
    }

    /// Embeddings of `texts`, one per text, from `FINCH_EMBED_COMMAND`.
    fn embed(&self, texts: &[String]) -> ZResult<Vec<Vec<f32>>> {
        let command = self
            .embed_command
            .as_deref()
            .ok_or_else(|| Status::invalid_argument("set FINCH_EMBED_COMMAND"))?;
        let vectors: Vec<Vec<f32>> = json_command("embed", command, &serde_json::json!(texts))?;
        if vectors.len() != texts.len() {
            return Err(Status::invalid_argument(format!(
                "embed command wrote {} vectors for {} texts",
                vectors.len(),
                texts.len()
            )));
        }
        Ok(vectors)
    }

    /// Scores of `documents` for `query`, one per document, from `FINCH_RERANK_COMMAND`.
    fn rerank(&self, command: &str, query: &str, documents: &[String]) -> ZResult<Vec<f32>> {
        let input = serde_json::json!({ "query": query, "documents": documents });
        let scores: Vec<f32> = json_command("rerank", command, &input)?;
        if scores.len() != documents.len() {
            return Err(Status::invalid_argument(format!(
                "rerank command wrote {} scores for {} documents",
                scores.len(),
                documents.len()
            )));
        }
        Ok(scores)
    }

    /// Alternate query phrasings for `query` from `FINCH_EXPAND_COMMAND`.
    fn expand(&self, command: &str, query: &str) -> ZResult<Vec<String>> {
        let input = serde_json::json!({ "query": query });
        let queries: Vec<String> = json_command("expand", command, &input)?;
        Ok(queries
            .into_iter()
            .map(|q| q.trim().to_string())
            .filter(|q| !q.is_empty())
            .take(3)
            .collect())
    }
}

/// Runs the shell command `command`, writes `input` as JSON to it, and parses the JSON it writes.
fn json_command<T: serde::de::DeserializeOwned>(
    name: &str,
    command: &str,
    input: &serde_json::Value,
) -> ZResult<T> {
    let mut child = Command::new("sh")
        .args(["-c", command])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()
        .map_err(Status::from)?;
    let input = serde_json::to_vec(input).map_err(|e| Status::internal(e.to_string()))?;
    child
        .stdin
        .take()
        .ok_or_else(|| Status::internal(format!("{name} command has no input")))?
        .write_all(&input)
        .map_err(Status::from)?;
    let output = child.wait_with_output().map_err(Status::from)?;
    if !output.status.success() {
        return Err(Status::internal(format!(
            "{name} command failed with {}",
            output.status
        )));
    }
    serde_json::from_slice(&output.stdout).map_err(|error| {
        Status::invalid_argument(format!("{name} command wrote no valid JSON: {error}"))
    })
}

#[derive(Clone, Copy, Eq, PartialEq)]
enum RankMode {
    Hybrid,
    Exact,
    Semantic,
}

/// An open store with its keyword index.
struct Memory {
    settings: Settings,
    store: MemoryStore,
    index: SourceLexicalIndex,
}

impl Memory {
    fn open(settings: Settings) -> ZResult<Self> {
        let store = MemoryStore::open(&settings.store)?;
        let index = SourceLexicalIndex::open(&settings.index_dir).map_err(|error| {
            Status::invalid_argument(format!(
                "no keyword index in {}: {}; run finch add",
                settings.index_dir.display(),
                error.message()
            ))
        })?;
        Ok(Self {
            settings,
            store,
            index,
        })
    }

    /// Hydrates all requested source texts and completeness metadata within one store snapshot.
    fn source_texts(&self, ids: &[String]) -> ZResult<SourceTexts> {
        self.store
            .source_texts(&self.settings.scope, &self.index, ids, None)
    }

    fn texts(&self, ids: &[String]) -> ZResult<BTreeMap<String, String>> {
        Ok(self.source_texts(ids)?.texts)
    }

    fn text(&self, id: &str) -> ZResult<String> {
        self.texts(&[id.to_string()])?
            .remove(id)
            .ok_or_else(|| Status::not_found(format!("no document {id}")))
    }

    /// Runs dense span search with date and narrow directory filters pushed into Postgres.
    fn query_dense_spans(
        &self,
        embedding: Vec<f32>,
        limit: usize,
        filter: SourceFilter<'_>,
    ) -> ZResult<SpanQueryResult> {
        let mut allowed_sources = None;
        if filter.directory_prefix.is_some() {
            let mut matched = Vec::new();
            let mut overflow = false;
            for id in self.index.source_ids() {
                let Some(info) = self.index.source_info(id) else {
                    continue;
                };
                if filter.matches(info.directory, info.date_ms) {
                    if matched.len() >= FILTERED_CANDIDATES {
                        overflow = true;
                        break;
                    }
                    matched.push(id.to_string());
                }
            }
            if !overflow {
                if matched.is_empty() {
                    return Ok(SpanQueryResult::default());
                }
                allowed_sources = Some(matched);
            }
        }
        let span_filter =
            (allowed_sources.is_some() || filter.after_ms.is_some() || filter.before_ms.is_some())
                .then_some(SpanQueryFilter {
                    source_ids: allowed_sources.as_deref(),
                    after_ms: filter.after_ms,
                    before_ms: filter.before_ms,
                });
        self.store
            .query_spans(&self.settings.scope, embedding, limit, None, span_filter)
    }

    /// The `k` best documents for `query` matching `filter` and whether retrieval hit a cap.
    fn ranked(
        &self,
        query: &str,
        k: usize,
        mode: RankMode,
        filter: SourceFilter<'_>,
    ) -> ZResult<RankedDocs> {
        let scan_limit = k.max(1_000);
        let lexical_ids = if mode == RankMode::Semantic {
            Vec::new()
        } else {
            self.index
                .search(query, scan_limit, 1.0, filter)?
                .into_iter()
                .map(|hit| hit.source_id)
                .collect()
        };
        let (dense_hits, dense_truncated) = match (&self.settings.embed_command, mode) {
            (None, RankMode::Semantic) => {
                return Err(Status::invalid_argument(
                    "set FINCH_EMBED_COMMAND to use --semantic",
                ));
            }
            (Some(_), RankMode::Hybrid | RankMode::Semantic) => {
                match self.settings.embed(&[query.to_string()])?.pop() {
                    Some(vec) => {
                        let res = self.query_dense_spans(vec, scan_limit, filter)?;
                        (res.hits, res.truncated)
                    }
                    None => (Vec::new(), false),
                }
            }
            _ => (Vec::new(), false),
        };
        let lexical_truncated = lexical_ids.len() >= scan_limit;
        let dense_ids = unique_source_ids(&dense_hits, None)
            .into_iter()
            .filter(|id| {
                self.index
                    .source_info(id)
                    .is_some_and(|info| filter.matches(info.directory, info.date_ms))
            })
            .collect::<Vec<_>>();
        let mut rrf_truncated = false;
        let ids = match mode {
            RankMode::Exact => lexical_ids.into_iter().take(k).collect(),
            RankMode::Semantic => dense_ids.into_iter().take(k).collect(),
            RankMode::Hybrid if dense_ids.is_empty() => lexical_ids.into_iter().take(k).collect(),
            RankMode::Hybrid => {
                let unique_count = dense_ids
                    .iter()
                    .chain(&lexical_ids)
                    .collect::<BTreeSet<_>>()
                    .len();
                rrf_truncated = unique_count > k;
                fuse_source_rankings(&dense_ids, &lexical_ids, k)
            }
        };
        Ok(RankedDocs {
            ids,
            lexical_truncated,
            dense_truncated,
            rrf_truncated,
        })
    }

    /// The document line: id, date, folder, and title.
    fn heading(&self, id: &str) -> String {
        source_heading(&self.index, id)
    }

    /// Whether `id` passes the --source, --after, and --before filters.
    fn filter_from<'a>(&self, options: &'a Options) -> ZResult<SourceFilter<'a>> {
        Ok(SourceFilter {
            directory_prefix: options.flag("source"),
            after_ms: options.date("after", false)?,
            before_ms: options.date("before", true)?,
        })
    }

    /// Prints `ids` from `offset`, at most `limit`, each with its best line for `terms`.
    fn list(
        &self,
        ids: &[String],
        terms: &[String],
        offset: usize,
        limit: usize,
    ) -> ZResult<String> {
        if ids.is_empty() {
            return Ok("no documents found\n".to_string());
        }
        let shown = ids
            .iter()
            .skip(offset)
            .take(limit)
            .cloned()
            .collect::<Vec<_>>();
        let texts = self.texts(&shown)?;
        let mut output = String::new();
        for (n, id) in shown.iter().enumerate() {
            let line = texts.get(id).map_or("", |text| best_line(text, terms));
            output.push_str(&format!(
                "{:>3}. {}\n       {}\n",
                offset + n + 1,
                self.heading(id),
                clip(line, 220)
            ));
        }
        let rest = ids.len().saturating_sub(offset + shown.len());
        if rest > 0 {
            output.push_str(&format!(
                "... {rest} more: add --offset {}\n",
                offset + shown.len()
            ));
        }
        Ok(output)
    }
}

fn add(settings: &Settings, options: &Options) -> ZResult<String> {
    let root = PathBuf::from(options.text());
    if !root.is_dir() {
        return Err(Status::invalid_argument("finch add needs a directory"));
    }
    SourceLexicalIndex::check_replaceable(&settings.index_dir)?;
    let index_only = options.flag("index-only").is_some();
    let mut store = if index_only {
        Some(MemoryStore::open(&settings.store)?)
    } else {
        None
    };
    let mut builder = SourceLexicalIndexBuilder::new();
    let mut pending = Vec::new();
    let mut skipped = 0usize;
    let mut ids = BTreeSet::new();
    for path in text_files(&root)? {
        let Ok(text) = std::fs::read_to_string(&path) else {
            skipped += 1;
            continue;
        };
        let relative = path.strip_prefix(&root).unwrap_or(&path);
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
        if !index_only {
            pending.extend(spans);
            if builder.source_count().is_multiple_of(STORE_BATCH_DOCUMENTS) {
                store_spans(settings, &mut store, std::mem::take(&mut pending))?;
            }
        }
    }
    let count = builder.source_count();
    if count == 0 {
        return Err(Status::invalid_argument("no text files found"));
    }
    if !index_only {
        store_spans(settings, &mut store, pending)?;
        if let Some(store) = &store {
            store.ensure_span_hnsw_index(HnswIndexParams::new(MetricType::Cosine), None)?;
        }
    }
    builder.write(&settings.index_dir)?;
    Ok(format!(
        "added {count} documents; skipped {skipped} files that are not UTF-8 text\n"
    ))
}

/// Adds the id of `document` to `ids`. An id from the file name that another document has
/// becomes the path with its extension, so `report.md` and `report.txt` are two documents. An id
/// from a header that another document has is an error.
fn keep_id_unique(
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

/// The spans of `document` as one imported episode at position `sequence_no`.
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

/// Embeds `spans` and writes them in place of the spans that the store holds for their
/// documents. Opens the store first, or creates it at the embedding size.
fn store_spans(
    settings: &Settings,
    store: &mut Option<MemoryStore>,
    spans: Vec<finch_memory::SpanRecord>,
) -> ZResult<()> {
    let mut records = Vec::with_capacity(spans.len());
    for batch in spans.chunks(EMBED_BATCH) {
        let texts = batch
            .iter()
            .map(|span| span.text.clone())
            .collect::<Vec<_>>();
        records.extend(batch.iter().cloned().zip(settings.embed(&texts)?));
    }
    let Some((_, first)) = records.first() else {
        return Ok(());
    };
    if store.is_none() {
        *store = Some(match MemoryStore::open(&settings.store) {
            Ok(store) => store,
            Err(error) if error.code() == StatusCode::NotFound => {
                MemoryStore::create(&settings.store, first.len(), false)?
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
    // A document that changed since the last `finch add` keeps none of its old spans.
    store.erase_episodes(&settings.scope, &documents.into_iter().collect::<Vec<_>>())?;
    store.append_vector_spans(&records)
}

/// Text files under `root`, in path order, without hidden files and directories.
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

/// One file as a document: its id, title, folder, and date come from header lines such as
/// `title: ...` at the top of the file, else from the file name and the text.
struct Document {
    id: String,
    /// Whether a header line gives the id. Without one, the id is the path without extension.
    id_from_header: bool,
    title: String,
    metadata: String,
    directory: String,
    date_ms: Option<i64>,
    text: String,
}

impl Document {
    fn read(relative: &Path, file_text: String) -> Self {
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
            // A short first line such as a channel name says little; the file name says more.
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

/// Formats non-id/title header fields in deterministic key order as `key: value` lines.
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

/// The `name: value` lines at the top of a text, with lowercase names, and the body after the
/// blank line that ends them. Without that blank line, or without a name that `Document` reads,
/// the lines are body text, so `Ada: hi` at the top of a chat stays in the chat.
fn split_header(text: &str) -> (Vec<(String, String)>, &str) {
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

fn context(memory: &Memory, options: &Options) -> ZResult<String> {
    let question = options.text();
    if question.trim().is_empty() {
        return Err(Status::invalid_argument("finch context needs a question"));
    }
    let sources = options.number("sources", CONTEXT_SOURCES)?;
    let rerank = memory.settings.rerank_command.as_deref();
    let pool = match rerank {
        Some(_) => options.number("pool", CONTEXT_POOL)?.max(sources),
        None => sources.saturating_mul(2).min(CONTEXT_POOL).max(sources),
    };
    let mode = if options.flag("exact").is_some() {
        RankMode::Exact
    } else {
        RankMode::Hybrid
    };
    let filter = memory.filter_from(options)?;
    let (candidate_ids, dense_hits, passage_query) =
        context_candidates(memory, &question, pool, mode, rerank.is_some(), filter)?;
    let selections = candidate_ids
        .into_iter()
        .map(|source_id| SourceSpanSelection {
            source_id,
            max_spans: CONTEXT_SPANS_PER_SOURCE,
        })
        .collect::<Vec<_>>();
    let passages = memory.store.search_selected_sources(
        &memory.settings.scope,
        &passage_query,
        &selections,
        &dense_hits,
        &memory.index,
        None,
    )?;
    let passages_of = dated_passages_by_source(memory, &passages);
    let mut selected_ids = rank_and_diversify_context(
        memory,
        &question,
        &passage_query,
        &selections,
        &passages_of,
        rerank,
        sources,
    )?;
    if let Some(sort) = options.flag("sort") {
        apply_sort_flag(&mut selected_ids, Some(sort), |id| {
            memory.index.source_info(id).and_then(|info| info.date_ms)
        })?;
    }
    let sections = selected_ids
        .iter()
        .map(|source_id| {
            let list = passages_of
                .get(source_id)
                .map(|p| p.iter().map(String::as_str).collect())
                .unwrap_or_default();
            (memory.heading(source_id), list)
        })
        .collect::<Vec<_>>();
    let max_chars = options.number("chars", CONTEXT_CHARS)?;
    Ok(format_context_sections(&sections, max_chars))
}

fn source_heading(index: &SourceLexicalIndex, id: &str) -> String {
    let info = index.source_info(id);
    format!(
        "{id}  {}  {}  | {}",
        info.and_then(|info| info.date_ms)
            .map_or_else(|| "----------".to_string(), format_date),
        info.map_or("", |info| info.directory),
        info.map_or("", |info| info.title)
    )
}

fn dated_passages_by_source(
    memory: &Memory,
    passages: &[SpanSearchHit],
) -> BTreeMap<String, Vec<String>> {
    let mut passages_of = BTreeMap::<String, Vec<String>>::new();
    for hit in passages {
        let raw = hit.span.text.trim();
        let dated = match day_word_anchor_for_source(
            &memory.index,
            &hit.span.source_id,
            hit.span.valid_from_ms,
        ) {
            Some((ms, offset_min)) => date_day_words_in_text(raw, ms, offset_min),
            None => raw.to_string(),
        };
        passages_of
            .entry(hit.span.source_id.clone())
            .or_default()
            .push(dated);
    }
    passages_of
}

fn day_word_anchor_for_source(
    index: &SourceLexicalIndex,
    source_id: &str,
    fallback_ms: Option<i64>,
) -> Option<(i64, i32)> {
    let info = index.source_info(source_id);
    let meta = info.as_ref().map_or("", |info| info.metadata);
    let mut created_ms = None;
    let mut updated_ms = None;
    let mut first_offset = None;
    for line in meta.lines() {
        let Some((key, value)) = line.split_once(':') else {
            continue;
        };
        let key = key.trim().to_ascii_lowercase();
        let value = value.trim();
        if matches!(key.as_str(), "created" | "created_at") && created_ms.is_none() {
            created_ms = first_date(value);
        } else if matches!(
            key.as_str(),
            "updated" | "updated_at" | "last_updated" | "last_modified"
        ) && updated_ms.is_none()
        {
            updated_ms = first_date(value);
        }
        if first_offset.is_none() && DATE_FIELDS.contains(&key.as_str()) {
            first_offset = first_utc_offset_minutes(value);
        }
    }
    if let (Some(created), Some(updated)) = (created_ms, updated_ms) {
        if created != updated {
            return None;
        }
    }
    let anchor_ms = fallback_ms.or_else(|| info.and_then(|info| info.date_ms))?;
    Some((anchor_ms, first_offset.unwrap_or(0)))
}

fn first_utc_offset_minutes(text: &str) -> Option<i32> {
    let found = DATE.captures(text)?;
    let raw = found.get(1)?.as_str().trim();
    let rest = raw.get(10..)?;
    if !matches!(rest.as_bytes().first(), Some(b'T' | b' ')) {
        return None;
    }
    let time_part = &rest[1..];
    let mut pos = if time_part.as_bytes().get(5) == Some(&b':') {
        8
    } else {
        5
    };
    if time_part.as_bytes().get(pos) == Some(&b'.') {
        pos += 1;
        while time_part
            .as_bytes()
            .get(pos)
            .is_some_and(u8::is_ascii_digit)
        {
            pos += 1;
        }
    }
    let offset_ms = parse_utc_offset_ms(time_part.get(pos..)?)?;
    i32::try_from(offset_ms / 60_000).ok()
}

fn rank_and_diversify_context(
    memory: &Memory,
    question: &str,
    passage_query: &str,
    selections: &[SourceSpanSelection],
    passages_of: &BTreeMap<String, Vec<String>>,
    rerank: Option<&str>,
    sources: usize,
) -> ZResult<Vec<String>> {
    let passages_for = |source_id: &str| -> Vec<&str> {
        passages_of
            .get(source_id)
            .map(|list| list.iter().map(String::as_str).collect())
            .unwrap_or_default()
    };
    let fps = selections
        .iter()
        .map(|sel| evidence_fingerprint(&passages_for(&sel.source_id).join("\n\n")))
        .collect::<Vec<_>>();
    let order = if let Some(command) = rerank {
        let query_terms = lexical_terms(passage_query);
        let rare_terms = rarest_query_terms(&memory.index, &query_terms);
        let documents = selections
            .iter()
            .map(|selection| {
                let heading = memory.heading(&selection.source_id);
                let meta = compact_metadata(memory, &selection.source_id, 180);
                let body = format_rerank_body(
                    &passages_for(&selection.source_id),
                    &query_terms,
                    Some(&rare_terms),
                    RERANK_DOC_CHARS,
                );
                if meta.is_empty() {
                    format!("{heading}\n{body}")
                } else {
                    format!("{heading}\n{meta}\n{body}")
                }
            })
            .collect::<Vec<_>>();
        let scores = rerank_strided_batches(&documents, RERANK_BATCH_SIZE, |batch| {
            memory.settings.rerank(command, question, batch)
        })?;
        fuse_rerank_order(&scores, selections.len())
    } else {
        (0..selections.len()).collect()
    };
    Ok(mmr_select_indices(&order, &fps, sources)
        .into_iter()
        .map(|index| selections[index].source_id.clone())
        .collect())
}

/// Renders context sections within `max_chars`, allocating fair per-source budgets when capped
/// so later sources remain visible instead of being dropped by a tail cut.
fn format_context_sections(sections: &[(String, Vec<&str>)], max_chars: usize) -> String {
    let mut full = String::new();
    for (heading, passages) in sections {
        full.push_str(&format!("## {heading}\n"));
        for passage in passages {
            full.push_str(passage);
            full.push_str("\n...\n");
        }
        full.push('\n');
    }
    if full.chars().count() <= max_chars || sections.is_empty() {
        return full;
    }
    let mut out = String::new();
    let mut used = 0usize;
    let total = sections.len();
    for (idx, (heading, passages)) in sections.iter().enumerate() {
        let remaining_total = max_chars.saturating_sub(used);
        let remaining_docs = total - idx;
        let share = (remaining_total / remaining_docs).max(1);
        let prefix = format!("## {heading}\n");
        let prefix_chars = prefix.chars().count();
        if prefix_chars + 2 >= remaining_total {
            break;
        }
        let body_budget = share.min(remaining_total).saturating_sub(prefix_chars + 1);
        let mut body = String::new();
        for passage in passages {
            let entry = format!("{passage}\n...\n");
            if body.chars().count() + entry.chars().count() <= body_budget {
                body.push_str(&entry);
            } else {
                if body.is_empty() {
                    let take = body_budget.saturating_sub("\n...\n".chars().count());
                    body.push_str(clip(passage, take));
                    body.push_str("\n...\n");
                }
                break;
            }
        }
        let section = format!("{prefix}{body}\n");
        used += section.chars().count();
        out.push_str(&section);
    }
    out
}

/// Compact one-line metadata snippet for reranking so status, keys, and owners are visible.
fn compact_metadata(memory: &Memory, id: &str, max_chars: usize) -> String {
    let raw = memory
        .index
        .source_info(id)
        .map(|info| info.metadata)
        .unwrap_or("");
    if raw.is_empty() {
        return String::new();
    }
    let joined = raw.lines().collect::<Vec<_>>().join(" | ");
    clip(&joined, max_chars).to_string()
}

/// Gathers context candidate source IDs and dense span hits, optionally appending unique hits from
/// `FINCH_EXPAND_COMMAND` without diluting the primary lexical, dense, and hybrid rankings.
fn context_candidates(
    memory: &Memory,
    question: &str,
    pool: usize,
    mode: RankMode,
    use_rerank: bool,
    filter: SourceFilter<'_>,
) -> ZResult<(Vec<String>, Vec<SpanSearchHit>, String)> {
    let scan_limit = pool.max(1_000);
    let primary_lex = if mode == RankMode::Semantic {
        Vec::new()
    } else {
        memory
            .index
            .search(question, scan_limit, 1.0, filter)?
            .into_iter()
            .map(|hit| hit.source_id)
            .collect::<Vec<_>>()
    };
    let expansions = match (memory.settings.expand_command.as_deref(), mode) {
        (Some(cmd), RankMode::Hybrid) => memory.settings.expand(cmd, question)?,
        _ => Vec::new(),
    };
    let mut queries = Vec::with_capacity(1 + expansions.len());
    queries.push(question.to_string());
    queries.extend(expansions);
    let passage_query = queries.join(" ");
    let vectors = if memory.settings.embed_command.is_some() && mode != RankMode::Exact {
        memory.settings.embed(&queries)?
    } else {
        Vec::new()
    };
    let primary_dense_hits = match vectors.first() {
        Some(vec) => {
            memory
                .query_dense_spans(vec.clone(), scan_limit, filter)?
                .hits
        }
        None => Vec::new(),
    };
    let primary_dense = filtered_dense_ids(memory, &primary_dense_hits, filter);
    let primary_hybrid = if mode == RankMode::Exact || primary_dense.is_empty() {
        primary_lex.iter().take(pool).cloned().collect::<Vec<_>>()
    } else {
        fuse_source_rankings(&primary_dense, &primary_lex, pool)
    };
    let mut primary_pool = if use_rerank && mode == RankMode::Hybrid && !primary_dense.is_empty() {
        interleave_unique_many(&[&primary_hybrid, &primary_dense, &primary_lex], pool)
    } else {
        primary_hybrid
    };
    if queries.len() == 1 {
        return Ok((primary_pool, primary_dense_hits, passage_query));
    }
    let mut dense_lists = Vec::with_capacity(queries.len());
    dense_lists.push(primary_dense_hits);
    let exp_pool = expand_candidate_pool(
        memory,
        &queries[1..],
        vectors.get(1..).unwrap_or(&[]),
        scan_limit,
        pool,
        filter,
        &mut dense_lists,
    )?;
    // Interleave dense hit lists by rank so expansion hits are not diluted behind 1,000 primary hits.
    let all_dense_hits = interleave_dense_hits(dense_lists);
    // Keep 70% of the rerank pool for primary rankings, fill with expansions, then backfill primary.
    let primary_quota = (pool * 7 / 10).max(1).min(primary_pool.len());
    let primary_tail = primary_pool.split_off(primary_quota);
    let mut combined = primary_pool;
    let mut seen = combined.iter().cloned().collect::<BTreeSet<_>>();
    for id in exp_pool.into_iter().chain(primary_tail) {
        if combined.len() >= pool {
            break;
        }
        if seen.insert(id.clone()) {
            combined.push(id);
        }
    }
    Ok((combined, all_dense_hits, passage_query))
}

fn filtered_dense_ids(
    memory: &Memory,
    hits: &[SpanSearchHit],
    filter: SourceFilter<'_>,
) -> Vec<String> {
    unique_source_ids(hits, None)
        .into_iter()
        .filter(|id| {
            memory
                .index
                .source_info(id)
                .is_some_and(|info| filter.matches(info.directory, info.date_ms))
        })
        .collect()
}

const EXCERPT_STOPWORDS: &[&str] = &[
    "about", "after", "all", "also", "and", "any", "are", "been", "before", "being", "but", "can",
    "could", "did", "does", "for", "from", "had", "has", "have", "how", "into", "just", "not",
    "off", "our", "out", "over", "should", "than", "that", "the", "their", "them", "then", "there",
    "they", "this", "too", "very", "was", "were", "what", "when", "where", "which", "who", "why",
    "will", "with", "would", "you", "your",
];

fn excerpt_query_terms(query_terms: &[String]) -> BTreeSet<&str> {
    let filtered = query_terms
        .iter()
        .map(String::as_str)
        .filter(|term| term.chars().count() >= 2 && EXCERPT_STOPWORDS.binary_search(term).is_err())
        .collect::<BTreeSet<_>>();
    if filtered.is_empty() {
        query_terms.iter().map(String::as_str).collect()
    } else {
        filtered
    }
}

fn rarest_query_terms(index: &SourceLexicalIndex, query_terms: &[String]) -> BTreeSet<String> {
    let mut scored = excerpt_query_terms(query_terms)
        .into_iter()
        .filter_map(|term| {
            let df = index.document_frequency(term);
            (df > 0).then_some((df, term.to_string()))
        })
        .collect::<Vec<_>>();
    if scored.is_empty() {
        return BTreeSet::new();
    }
    scored.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
    let take = scored.len().div_ceil(2).clamp(1, 4);
    scored.into_iter().take(take).map(|(_, t)| t).collect()
}

fn window_around_match<'a>(
    chunk: &'a str,
    terms: &BTreeSet<&str>,
    rare_terms: Option<&BTreeSet<String>>,
    budget: usize,
) -> &'a str {
    let char_starts = chunk.char_indices().map(|(b, _)| b).collect::<Vec<_>>();
    let total = char_starts.len();
    if total <= budget {
        return chunk;
    }
    let mut matches = Vec::<(usize, String)>::new();
    let mut start_byte = None;
    for (idx, ch) in chunk.char_indices() {
        if ch.is_alphanumeric() {
            start_byte.get_or_insert(idx);
        } else if let Some(s) = start_byte.take() {
            let lowered = chunk[s..idx].to_lowercase();
            if terms.contains(lowered.as_str()) {
                matches.push((char_starts.partition_point(|&b| b < s), lowered));
            }
        }
    }
    if let Some(s) = start_byte {
        let lowered = chunk[s..].to_lowercase();
        if terms.contains(lowered.as_str()) {
            matches.push((char_starts.partition_point(|&b| b < s), lowered));
        }
    }
    if matches.is_empty() {
        return clip(chunk, budget);
    }
    let mut best_anchor = matches[0].0;
    let mut best_key = (0usize, 0usize, Reverse(matches[0].0));
    for &(anchor_char, _) in &matches {
        let win_start = anchor_char
            .saturating_sub(budget / 3)
            .min(total.saturating_sub(budget));
        let win_end = win_start + budget;
        let mut distinct = BTreeSet::new();
        let mut rare_distinct = BTreeSet::new();
        for (pos, tok) in &matches {
            if *pos >= win_start && *pos < win_end {
                distinct.insert(tok.as_str());
                if rare_terms.is_some_and(|r| r.contains(tok.as_str())) {
                    rare_distinct.insert(tok.as_str());
                }
            }
        }
        let key = (rare_distinct.len(), distinct.len(), Reverse(anchor_char));
        if key > best_key {
            best_key = key;
            best_anchor = anchor_char;
        }
    }
    let win_start = best_anchor
        .saturating_sub(budget / 3)
        .min(total.saturating_sub(budget));
    let start = char_starts[win_start];
    let end = char_starts
        .get(win_start + budget)
        .copied()
        .unwrap_or(chunk.len());
    chunk[start..end].trim()
}

fn format_rerank_body(
    passages: &[&str],
    query_terms: &[String],
    rare_terms: Option<&BTreeSet<String>>,
    budget: usize,
) -> String {
    if passages.is_empty() || budget == 0 {
        return String::new();
    }
    let terms = excerpt_query_terms(query_terms);
    let sep = "\n...\n";
    let sep_chars = sep.chars().count();
    let total_sep = sep_chars.saturating_mul(passages.len().saturating_sub(1));
    let usable = budget.saturating_sub(total_sep);
    let mut remaining = usable;
    let mut out = String::new();
    for (idx, passage) in passages.iter().enumerate() {
        let left = passages.len() - idx;
        let share = if idx == 0 && passages.len() > 1 {
            (usable * 11 / 20).max(remaining / left).min(remaining)
        } else {
            (remaining / left).max(1)
        };
        let snippet = if terms.is_empty() {
            clip(passage, share)
        } else {
            window_around_match(passage, &terms, rare_terms, share)
        };
        if idx > 0 {
            out.push_str(sep);
        }
        out.push_str(snippet);
        remaining = remaining.saturating_sub(snippet.chars().count());
    }
    out
}

/// Interleaves dense span rankings by position while deduplicating span IDs.
fn interleave_dense_hits(lists: Vec<Vec<SpanSearchHit>>) -> Vec<SpanSearchHit> {
    let mut iters = lists
        .into_iter()
        .map(IntoIterator::into_iter)
        .collect::<Vec<_>>();
    let mut seen = BTreeSet::new();
    let mut merged = Vec::new();
    loop {
        let mut progressed = false;
        for iter in &mut iters {
            if let Some(hit) = iter.next() {
                progressed = true;
                if seen.insert(hit.span.id.clone()) {
                    merged.push(hit);
                }
            }
        }
        if !progressed {
            break;
        }
    }
    merged
}

/// Searches expanded query phrasings and fuses their lexical and dense candidate rankings.
fn expand_candidate_pool(
    memory: &Memory,
    expansions: &[String],
    vectors: &[Vec<f32>],
    scan_limit: usize,
    pool: usize,
    filter: SourceFilter<'_>,
    dense_lists: &mut Vec<Vec<SpanSearchHit>>,
) -> ZResult<Vec<String>> {
    let mut exp_rankings = Vec::new();
    let mut exp_dense = Vec::new();
    let mut exp_lex = Vec::new();
    for (idx, q) in expansions.iter().enumerate() {
        let lex = memory
            .index
            .search(q, scan_limit, 1.0, filter)?
            .into_iter()
            .map(|hit| hit.source_id)
            .collect::<Vec<_>>();
        exp_rankings.push((1.0, lex.clone()));
        exp_lex.push((1.0, lex));
        if let Some(vec) = vectors.get(idx) {
            let hits = memory
                .query_dense_spans(vec.clone(), scan_limit, filter)?
                .hits;
            let ids = filtered_dense_ids(memory, &hits, filter);
            exp_rankings.push((1.0, ids.clone()));
            exp_dense.push((1.0, ids));
            dense_lists.push(hits);
        }
    }
    let exp_fused = fuse_weighted_rankings(&exp_rankings, pool);
    Ok(if !exp_dense.is_empty() {
        let dense_fused = fuse_weighted_rankings(&exp_dense, pool);
        let lex_fused = fuse_weighted_rankings(&exp_lex, pool);
        interleave_unique_many(&[&exp_fused, &dense_fused, &lex_fused], pool)
    } else {
        exp_fused
    })
}

/// Weighted reciprocal-rank fusion across multiple source rankings, deterministic on ties.
fn fuse_weighted_rankings(rankings: &[(f32, Vec<String>)], k: usize) -> Vec<String> {
    let mut scores = BTreeMap::<&str, f32>::new();
    for (weight, list) in rankings {
        for (rank, id) in list.iter().enumerate() {
            *scores.entry(id.as_str()).or_insert(0.0) += *weight / (60.0 + rank as f32 + 1.0);
        }
    }
    let mut fused = scores.into_iter().collect::<Vec<_>>();
    fused.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(b.0)));
    fused
        .into_iter()
        .take(k)
        .map(|(id, _)| id.to_string())
        .collect()
}

/// The indexes of the `n` highest `scores`, best first; ties keep their order.
fn best_first(scores: &[f32], n: usize) -> Vec<usize> {
    let mut order = (0..scores.len()).collect::<Vec<_>>();
    order.sort_by(|&a, &b| scores[b].total_cmp(&scores[a]).then(a.cmp(&b)));
    order.truncate(n);
    order
}

fn rerank_strided_batches<F>(
    documents: &[String],
    batch_size: usize,
    score_batch: F,
) -> ZResult<Vec<f32>>
where
    F: Fn(&[String]) -> ZResult<Vec<f32>> + Sync,
{
    if documents.is_empty() {
        return Ok(Vec::new());
    }
    if documents.len() <= batch_size || batch_size == 0 {
        return score_batch(documents);
    }
    let anchors = if batch_size > 4 {
        let len = documents.len();
        let mut pts = vec![0, len / 6, len / 2, (5 * len) / 6];
        pts.sort_unstable();
        pts.dedup();
        pts
    } else {
        Vec::new()
    };
    let anchor_set = anchors.iter().copied().collect::<BTreeSet<_>>();
    let non_anchors = (0..documents.len())
        .filter(|i| !anchor_set.contains(i))
        .collect::<Vec<_>>();
    let unique_cap = batch_size.saturating_sub(anchors.len()).max(1);
    let batch_count = non_anchors.len().div_ceil(unique_cap).max(2);
    let mut batches: Vec<(Vec<usize>, Vec<String>)> = (0..batch_count)
        .map(|_| {
            let docs = anchors.iter().map(|&i| documents[i].clone()).collect();
            (anchors.clone(), docs)
        })
        .collect();
    for (pos, orig_idx) in non_anchors.into_iter().enumerate() {
        let bucket = pos % batch_count;
        batches[bucket].0.push(orig_idx);
        batches[bucket].1.push(documents[orig_idx].clone());
    }
    let results = std::thread::scope(|scope| {
        let handles = batches
            .iter()
            .map(|(_, docs)| scope.spawn(|| score_batch(docs)))
            .collect::<Vec<_>>();
        handles
            .into_iter()
            .map(|h| {
                h.join()
                    .unwrap_or_else(|_| Err(Status::internal("rerank worker thread panicked")))
            })
            .collect::<ZResult<Vec<_>>>()
    })?;
    Ok(merge_calibrated_batches(
        documents.len(),
        anchors.len(),
        batches,
        results,
    ))
}

fn is_flat_score_batch(scores: &[f32]) -> bool {
    if scores.is_empty() || !scores.iter().all(|s| s.is_finite()) {
        return true;
    }
    let min = scores.iter().copied().fold(f32::INFINITY, f32::min);
    let max = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    (max - min) <= 1e-6
}

fn median_f32(values: &[f32]) -> f32 {
    if values.is_empty() {
        return 0.0;
    }
    let mut sorted = values.to_vec();
    sorted.sort_by(f32::total_cmp);
    let mid = sorted.len() / 2;
    if sorted.len() % 2 == 1 {
        sorted[mid]
    } else {
        0.5 * (sorted[mid - 1] + sorted[mid])
    }
}

fn calibrate_batch_scores(
    batch_scores: &[f32],
    ref_anchors: &[f32],
    anchor_count: usize,
) -> Vec<f32> {
    if anchor_count == 0 || batch_scores.len() < anchor_count || ref_anchors.len() < anchor_count {
        return batch_scores.to_vec();
    }
    let cur = &batch_scores[..anchor_count];
    let max_diff = cur
        .iter()
        .zip(ref_anchors)
        .map(|(a, b)| (b - a).abs())
        .fold(0.0_f32, f32::max);
    if max_diff <= 1e-5 {
        return batch_scores.to_vec();
    }
    let med_cur = median_f32(cur);
    let med_ref = median_f32(ref_anchors);
    let span_cur = cur.iter().copied().fold(f32::NEG_INFINITY, f32::max)
        - cur.iter().copied().fold(f32::INFINITY, f32::min);
    let span_ref = ref_anchors
        .iter()
        .copied()
        .fold(f32::NEG_INFINITY, f32::max)
        - ref_anchors.iter().copied().fold(f32::INFINITY, f32::min);
    let scale = if span_cur > 1e-3 && span_ref > 1e-3 {
        (span_ref / span_cur).clamp(0.25, 4.0)
    } else {
        1.0
    };
    batch_scores
        .iter()
        .map(|&s| med_ref + (s - med_cur) * scale)
        .collect()
}

fn merge_calibrated_batches(
    total_docs: usize,
    anchor_count: usize,
    batches: Vec<(Vec<usize>, Vec<String>)>,
    results: Vec<Vec<f32>>,
) -> Vec<f32> {
    let flat_flags = results
        .iter()
        .map(|s| is_flat_score_batch(s))
        .collect::<Vec<_>>();
    let Some(ref_idx) = flat_flags.iter().position(|&flat| !flat) else {
        return vec![0.0_f32; total_docs];
    };
    let ref_anchors = results[ref_idx].get(..anchor_count).unwrap_or(&[]).to_vec();
    let mut scores = vec![0.0_f32; total_docs];
    let mut calibrated_pool = Vec::new();
    let mut flat_indices = Vec::new();
    for (b_idx, ((indices, _), batch_scores)) in batches.into_iter().zip(results).enumerate() {
        if flat_flags[b_idx] {
            flat_indices.extend(indices.into_iter().skip(anchor_count));
            continue;
        }
        let calibrated = calibrate_batch_scores(&batch_scores, &ref_anchors, anchor_count);
        for (pos, (orig_idx, score)) in indices.into_iter().zip(calibrated).enumerate() {
            if pos < anchor_count && b_idx != ref_idx {
                continue;
            }
            scores[orig_idx] = score;
            calibrated_pool.push(score);
        }
    }
    let fallback = median_f32(&calibrated_pool);
    for orig_idx in flat_indices {
        scores[orig_idx] = fallback;
    }
    scores
}

fn fuse_rerank_order(scores: &[f32], n: usize) -> Vec<usize> {
    let rerank_order = best_first(scores, scores.len());
    let mut fused = vec![0.0_f32; scores.len()];
    for (rerank_rank, &idx) in rerank_order.iter().enumerate() {
        fused[idx] = 0.92 / (20.0 + rerank_rank as f32 + 1.0) + 0.08 / (60.0 + idx as f32 + 1.0);
    }
    best_first(&fused, n)
}

fn evidence_fingerprint(text: &str) -> BTreeSet<String> {
    let tokens = lexical_terms(text)
        .into_iter()
        .filter(|t| t.chars().count() >= 3 && EXCERPT_STOPWORDS.binary_search(&t.as_str()).is_err())
        .collect::<Vec<_>>();
    let mut features = BTreeSet::new();
    for tok in &tokens {
        features.insert(tok.clone());
    }
    for win in tokens.windows(3) {
        features.insert(format!("{} {} {}", win[0], win[1], win[2]));
    }
    features
}

fn jaccard_similarity(a: &BTreeSet<String>, b: &BTreeSet<String>) -> f32 {
    if a.is_empty() || b.is_empty() {
        return 0.0;
    }
    let inter = a.intersection(b).count();
    let union = a.len() + b.len() - inter;
    if union == 0 {
        0.0
    } else {
        inter as f32 / union as f32
    }
}

fn mmr_select_indices(order: &[usize], fps: &[BTreeSet<String>], limit: usize) -> Vec<usize> {
    let mut selected: Vec<usize> = Vec::with_capacity(limit.min(order.len()));
    let mut deferred = Vec::new();
    for &idx in order {
        if selected.len() >= limit {
            break;
        }
        let fp = &fps[idx];
        let redundant = fp.len() >= 6
            && selected.iter().any(|&chosen| {
                fps[chosen].len() >= 6 && jaccard_similarity(fp, &fps[chosen]) > 0.55
            });
        if redundant {
            deferred.push(idx);
        } else {
            selected.push(idx);
        }
    }
    for idx in deferred {
        if selected.len() >= limit {
            break;
        }
        selected.push(idx);
    }
    selected
}

fn find(memory: &Memory, options: &Options) -> ZResult<String> {
    let query = options.text();
    if query.trim().is_empty() {
        return Err(Status::invalid_argument("finch find needs a query"));
    }
    let (offset, limit) = (
        options.number("offset", 0)?,
        options.number("limit", FIND_LIMIT)?,
    );
    let mode = match (
        options.flag("exact").is_some(),
        options.flag("semantic").is_some(),
    ) {
        (true, true) => {
            return Err(Status::invalid_argument(
                "pass either --exact or --semantic, not both",
            ));
        }
        (true, false) => RankMode::Exact,
        (false, true) => RankMode::Semantic,
        (false, false) => RankMode::Hybrid,
    };
    let filtered = ["source", "after", "before"]
        .iter()
        .any(|name| options.flag(name).is_some());
    let sort = options.flag("sort");
    // Bound relevance pool before date-sorting hybrid/semantic queries so loose hits do not drown top matches.
    let k = if sort.is_some() {
        if mode == RankMode::Exact {
            FILTERED_CANDIDATES
        } else {
            (offset + limit).max(FIND_SORT_POOL)
        }
    } else if filtered {
        FILTERED_CANDIDATES
    } else {
        offset + limit
    };
    let filter = memory.filter_from(options)?;
    let RankedDocs {
        mut ids,
        lexical_truncated,
        dense_truncated,
        rrf_truncated,
    } = memory.ranked(&query, k, mode, filter)?;
    let relevance_capped = sort.is_some() && mode != RankMode::Exact && ids.len() >= k;
    apply_sort_flag(&mut ids, sort, |id| {
        memory.index.source_info(id).and_then(|info| info.date_ms)
    })?;
    let query_terms = lexical_terms(&query);
    let body = memory.list(&ids, &query_terms, offset, limit)?;
    let mut prefix = sort_cap_note(
        sort,
        ids.len(),
        lexical_truncated,
        dense_truncated,
        rrf_truncated || relevance_capped,
    )
    .unwrap_or_default();
    if let Some(count_note) = find_match_count_note(memory, &query_terms, filter, offset + limit)? {
        prefix.push_str(&count_note);
    }
    Ok(format!("{prefix}{body}"))
}

/// Reports the exact count of filtered documents containing all rare query terms when more exist
/// than the current page showed.
fn find_match_count_note(
    memory: &Memory,
    query_terms: &[String],
    filter: SourceFilter<'_>,
    shown_end: usize,
) -> ZResult<Option<String>> {
    let mut rare = excerpt_query_terms(query_terms)
        .into_iter()
        .filter_map(|term| {
            let df = memory.index.document_frequency(term);
            (df > 0).then_some((df, term))
        })
        .collect::<Vec<_>>();
    if rare.is_empty() {
        return Ok(None);
    }
    rare.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(b.1)));
    rare.truncate(4);
    let terms = rare
        .iter()
        .map(|(_, term)| (*term).to_string())
        .collect::<Vec<_>>();
    let total = memory.index.count_matching_all_terms(&terms, filter)?;
    if total <= shown_end {
        return Ok(None);
    }
    Ok(Some(format!(
        "Note: {total} documents in scope contain all query terms ({}); use --offset/--limit or --after/--before to inspect more.\n",
        terms.join(", ")
    )))
}

struct RankedDocs {
    ids: Vec<String>,
    lexical_truncated: bool,
    dense_truncated: bool,
    rrf_truncated: bool,
}

fn sort_cap_note(
    sort: Option<&str>,
    candidate_count: usize,
    lexical_truncated: bool,
    dense_truncated: bool,
    rrf_truncated: bool,
) -> Option<String> {
    sort?;
    if dense_truncated {
        Some(format!(
            "Note: sorted only the top {candidate_count} relevance matches (vector retrieval cap reached before source/date filtering; use --exact with --source/--after/--before or finch list for complete chronological scans).\n"
        ))
    } else if lexical_truncated {
        Some(format!(
            "Note: sorted only the top {candidate_count} relevance matches (keyword cap reached); narrow with --source/--after/--before to include other matches.\n"
        ))
    } else if rrf_truncated {
        Some(format!(
            "Note: sorted only the top {candidate_count} relevance matches (hybrid fusion cap reached); narrow with --source/--after/--before to include other matches.\n"
        ))
    } else {
        None
    }
}

fn list(memory: &Memory, options: &Options) -> ZResult<String> {
    let dir_text = options.text();
    let prefix = if !dir_text.trim().is_empty() {
        Some(dir_text.trim())
    } else {
        options.flag("source")
    };
    let (offset, limit) = (
        options.number("offset", 0)?,
        options.number("limit", LIST_LIMIT)?,
    );
    let filter = SourceFilter {
        directory_prefix: prefix,
        after_ms: options.date("after", false)?,
        before_ms: options.date("before", true)?,
    };
    let has_doc_flags = ["after", "before", "sort", "offset", "snippets"]
        .iter()
        .any(|name| options.flag(name).is_some());
    let dirs = memory.index.list_directories(prefix);
    if (prefix.is_none() || dirs.len() > 1) && !has_doc_flags {
        let mut output = format!(
            "{} folders matching {}:\n",
            dirs.len(),
            prefix.unwrap_or("*")
        );
        for (dir, count) in dirs.iter().take(40) {
            output.push_str(&format!("  {dir}  ({count} documents)\n"));
        }
        if dirs.len() > 40 {
            output.push_str(&format!("... {} more folders\n", dirs.len() - 40));
        }
        let direct = prefix
            .map(|dir| memory.index.sources_in_directory(dir.trim_end_matches('/')))
            .unwrap_or_default();
        if !direct.is_empty() {
            output.push_str(&format!(
                "\n{} documents directly in folder:\n",
                direct.len()
            ));
            for (n, id) in direct.iter().take(limit).enumerate() {
                output.push_str(&format!("{:>3}. {}\n", n + 1, memory.heading(id)));
            }
        }
        return Ok(output);
    }
    let mut ids = memory
        .index
        .sources_matching(filter)
        .into_iter()
        .map(str::to_string)
        .collect::<Vec<_>>();
    apply_sort_flag(&mut ids, options.flag("sort"), |id| {
        memory.index.source_info(id).and_then(|info| info.date_ms)
    })?;
    let mut output = format!("{} documents\n", ids.len());
    if options.flag("snippets").is_some() {
        output.push_str(&memory.list(&ids, &[], offset, limit)?);
        return Ok(output);
    }
    for (n, id) in ids.iter().skip(offset).take(limit).enumerate() {
        output.push_str(&format!("{:>3}. {}\n", offset + n + 1, memory.heading(id)));
    }
    let rest = ids.len().saturating_sub(offset + limit);
    if rest > 0 {
        output.push_str(&format!(
            "... {rest} more: add --offset {}\n",
            offset + limit
        ));
    }
    Ok(output)
}

fn links(memory: &Memory, options: &Options) -> ZResult<String> {
    let id = options.text();
    let limit = options.number("limit", LINKS_LIMIT)?;
    let text = memory.text(&id)?;
    let info = memory.index.source_info(&id);
    let meta = info.map_or("", |info| info.metadata);
    let linked = resolve_references(&memory.index, &id, meta, &text, limit, false)?;
    let mut seen = BTreeSet::new();
    seen.insert(id.clone());
    for (target, _) in &linked {
        seen.insert(target.clone());
    }
    let backlinks = resolve_backlinks_and_shared(&memory.index, &id, limit, &seen, false)?;
    for (target, _) in &backlinks {
        seen.insert(target.clone());
    }
    let siblings = info
        .map(|info| info.directory)
        .filter(|dir| !dir.is_empty())
        .map(|dir| memory.index.sources_in_directory(dir))
        .filter(|docs| docs.len() <= SIBLING_FOLDER_MAX)
        .unwrap_or_default()
        .into_iter()
        .filter(|other| *other != id && !seen.contains(*other))
        .take(limit)
        .collect::<Vec<_>>();
    let mut output = format!("links for {}:\n", memory.heading(&id));
    if linked.is_empty() && backlinks.is_empty() && siblings.is_empty() {
        output.push_str("no referenced documents, backlinks, or small-folder siblings found\n");
        return Ok(output);
    }
    if !linked.is_empty() {
        output.push_str("Referenced documents:\n");
        for (n, (target, via)) in linked.iter().enumerate() {
            output.push_str(&format!(
                "{:>3}. {}  (via {via})\n",
                n + 1,
                memory.heading(target)
            ));
        }
    }
    if !backlinks.is_empty() {
        output.push_str("Backlinks and related documents:\n");
        for (n, (target, via)) in backlinks.iter().enumerate() {
            output.push_str(&format!(
                "{:>3}. {}  (via {via})\n",
                n + 1,
                memory.heading(target)
            ));
        }
    }
    if !siblings.is_empty() {
        output.push_str(&format!("Same-folder siblings ({}):\n", siblings.len()));
        for (n, sibling) in siblings.iter().enumerate() {
            output.push_str(&format!("{:>3}. {}\n", n + 1, memory.heading(sibling)));
        }
    }
    Ok(output)
}

/// Resolves cross-references extracted from `metadata` and `body` against the lexical index.
/// When `strict` is true, only high-confidence title/key matches are returned (for inline summaries).
fn resolve_references(
    index: &SourceLexicalIndex,
    self_id: &str,
    metadata: &str,
    body: &str,
    limit: usize,
    strict: bool,
) -> ZResult<Vec<(String, String)>> {
    let refs = extract_cross_references(metadata, body);
    let mut seen = BTreeSet::new();
    seen.insert(self_id.to_string());
    let mut linked = Vec::new();
    for reference in refs {
        let query = reference.replace(['-', '_'], " ");
        let ref_terms = lexical_terms(&query);
        if ref_terms.is_empty() {
            continue;
        }
        let is_ticket = TICKET_REF.is_match(&reference);
        let exact_ticket_ids = if is_ticket {
            let (_, ids) = index.sources_matching_all_terms(
                &ref_terms,
                usize::MAX,
                SourceFilter::default(),
            )?;
            Some(ids.into_iter().collect::<BTreeSet<_>>())
        } else {
            None
        };
        let mut hits = index.search(&query, 20, 1.0, SourceFilter::default())?;
        if let Some(exact_ids) = &exact_ticket_ids {
            hits.retain(|hit| exact_ids.contains(&hit.source_id));
        }
        let title_match = |id: &str| {
            let info = index.source_info(id);
            let title = info.map_or("", |info| info.title);
            let meta = info.map_or("", |info| info.metadata);
            let title_terms = lexical_terms(title).into_iter().collect::<BTreeSet<_>>();
            // Ticket/PR keys often live in metadata headers rather than the document title.
            let header_terms = if is_ticket && !meta.is_empty() {
                title_terms
                    .iter()
                    .cloned()
                    .chain(lexical_terms(meta))
                    .collect::<BTreeSet<_>>()
            } else {
                title_terms.clone()
            };
            let matched = ref_terms
                .iter()
                .filter(|term| header_terms.contains(term.as_str()))
                .count();
            (matched, title_terms.len().abs_diff(ref_terms.len()))
        };
        hits.sort_by(|a, b| {
            let (ma, da) = title_match(&a.source_id);
            let (mb, db) = title_match(&b.source_id);
            mb.cmp(&ma)
                .then(da.cmp(&db))
                .then_with(|| b.score.total_cmp(&a.score))
        });
        let per_ref = if strict { 1 } else { 2 };
        for hit in hits.into_iter().take(per_ref) {
            if strict {
                let (matched, _) = title_match(&hit.source_id);
                let confident = if is_ticket {
                    matched >= ref_terms.len()
                } else {
                    matched >= 2 && matched * 2 >= ref_terms.len()
                };
                if !confident {
                    continue;
                }
            }
            if seen.insert(hit.source_id.clone()) {
                linked.push((hit.source_id, reference.clone()));
                if linked.len() >= limit {
                    return Ok(linked);
                }
            }
        }
    }
    Ok(linked)
}

const SKIP_LINK_METADATA_KEYS: &[&str] = &[
    "channel_type",
    "count",
    "created",
    "created_at",
    "date",
    "format",
    "kind",
    "last_modified",
    "last_updated",
    "message_count",
    "priority",
    "role",
    "sent",
    "source",
    "state",
    "status",
    "timestamp",
    "type",
    "updated",
    "updated_at",
    "visibility",
];

struct BacklinkKey {
    priority: u8,
    max_df: usize,
    label: String,
    terms: Vec<String>,
}

/// Resolves deterministic incoming backlinks (by document id, ticket/PR key, or slug) and,
/// when `strict_only` is false, shared rare metadata values and rare title-term co-occurrences.
fn resolve_backlinks_and_shared(
    index: &SourceLexicalIndex,
    self_id: &str,
    limit: usize,
    exclude: &BTreeSet<String>,
    strict_only: bool,
) -> ZResult<Vec<(String, String)>> {
    if limit == 0 {
        return Ok(Vec::new());
    }
    let Some(info) = index.source_info(self_id) else {
        return Ok(Vec::new());
    };
    let keys = collect_backlink_keys(index, self_id, info.title, info.metadata, strict_only)?;
    let mut best = BTreeMap::<String, (u8, usize, String)>::new();
    for key in keys {
        let (total, ids) = index.sources_matching_all_terms(
            &key.terms,
            key.max_df + 1,
            SourceFilter::default(),
        )?;
        if total == 0 || total > key.max_df {
            continue;
        }
        for target in ids {
            if target == self_id || exclude.contains(&target) {
                continue;
            }
            let replace = best
                .get(&target)
                .is_none_or(|(p, df, _)| (key.priority, total) < (*p, *df));
            if replace {
                best.insert(target, (key.priority, total, key.label.clone()));
            }
        }
    }
    let mut ranked = best.into_iter().collect::<Vec<_>>();
    ranked.sort_by(|(id_a, (pa, dfa, _)), (id_b, (pb, dfb, _))| {
        let info_a = index.source_info(id_a);
        let info_b = index.source_info(id_b);
        let same_dir_a = info_a.is_some_and(|i| i.directory == info.directory);
        let same_dir_b = info_b.is_some_and(|i| i.directory == info.directory);
        let date_a = info_a.and_then(|i| i.date_ms).unwrap_or(i64::MIN);
        let date_b = info_b.and_then(|i| i.date_ms).unwrap_or(i64::MIN);
        pa.cmp(pb)
            .then_with(|| dfa.cmp(dfb))
            .then_with(|| same_dir_a.cmp(&same_dir_b))
            .then_with(|| Reverse(date_a).cmp(&Reverse(date_b)))
            .then_with(|| id_a.cmp(id_b))
    });
    Ok(ranked
        .into_iter()
        .take(limit)
        .map(|(target, (_, _, label))| (target, label))
        .collect())
}

fn collect_backlink_keys(
    index: &SourceLexicalIndex,
    self_id: &str,
    title: &str,
    metadata: &str,
    strict_only: bool,
) -> ZResult<Vec<BacklinkKey>> {
    let id_max_df = if strict_only { 25 } else { 80 };
    let mut keys = Vec::new();
    let mut seen = BTreeSet::new();
    let mut push = |priority: u8, max_df: usize, label: String, terms: Vec<String>| {
        if !terms.is_empty() && seen.insert(terms.clone()) {
            keys.push(BacklinkKey {
                priority,
                max_df,
                label,
                terms,
            });
        }
    };
    let looks_like_id = self_id.len() >= 4
        && self_id
            .bytes()
            .any(|b| b.is_ascii_digit() || b == b'-' || b == b'_');
    if looks_like_id {
        let terms = lexical_terms(&self_id.replace(['-', '_', '/', '.'], " "));
        if !terms.is_empty() {
            push(0, id_max_df, format!("backlink {self_id}"), terms);
        }
    }
    for reference in extract_cross_references(title, metadata) {
        let terms = lexical_terms(&reference.replace(['-', '_'], " "));
        push(0, id_max_df, format!("backlink {reference}"), terms);
    }
    if strict_only {
        return Ok(keys);
    }
    for line in metadata.lines() {
        let Some((raw_key, raw_value)) = line.split_once(':') else {
            continue;
        };
        let key = raw_key.trim().to_lowercase();
        if SKIP_LINK_METADATA_KEYS.binary_search(&key.as_str()).is_ok() {
            continue;
        }
        for part in raw_value.split([',', ';']) {
            let item = part.trim();
            if item.len() < 3
                || DATE.is_match(item)
                || item
                    .chars()
                    .all(|c| c.is_ascii_digit() || c.is_whitespace() || c == '-' || c == ':')
            {
                continue;
            }
            let raw_terms = lexical_terms(&item.replace(['-', '_', '/', '.'], " "));
            let usable = excerpt_query_terms(&raw_terms)
                .into_iter()
                .map(str::to_string)
                .collect::<Vec<_>>();
            if usable.is_empty()
                || usable.len() > 6
                || (usable.len() == 1 && usable[0].chars().count() < 4)
            {
                continue;
            }
            push(1, 60, format!("{key}: {}", clip(item, 60)), usable);
        }
    }
    if let Some((label, terms)) = rare_title_link_key(index, title)? {
        push(2, 30, label, terms);
    }
    Ok(keys)
}

/// Picks the rarest 2 or 3 content terms from `title` when their corpus intersection stays narrow.
fn rare_title_link_key(
    index: &SourceLexicalIndex,
    title: &str,
) -> ZResult<Option<(String, Vec<String>)>> {
    let raw_terms = lexical_terms(title);
    let mut rare = excerpt_query_terms(&raw_terms)
        .into_iter()
        .filter_map(|term| {
            let df = index.document_frequency(term);
            (2..=500).contains(&df).then_some((df, term.to_string()))
        })
        .collect::<Vec<_>>();
    rare.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
    if rare.len() < 2 {
        return Ok(None);
    }
    let pair = vec![rare[0].1.clone(), rare[1].1.clone()];
    let pair_count = index.count_matching_all_terms(&pair, SourceFilter::default())?;
    if (2..=30).contains(&pair_count) {
        return Ok(Some((format!("title: {}", pair.join(" ")), pair)));
    }
    if rare.len() >= 3 {
        let triple = vec![rare[0].1.clone(), rare[1].1.clone(), rare[2].1.clone()];
        let triple_count = index.count_matching_all_terms(&triple, SourceFilter::default())?;
        if (2..=30).contains(&triple_count) {
            return Ok(Some((format!("title: {}", triple.join(" ")), triple)));
        }
    }
    Ok(None)
}

/// Extracts ticket/ADR/PR keys and hyphenated/underscored document slugs from metadata and body.
fn extract_cross_references(metadata: &str, body: &str) -> Vec<String> {
    let mut seen = BTreeSet::new();
    let mut refs = Vec::new();
    for source in [metadata, body] {
        for cap in TICKET_REF.captures_iter(source) {
            let token = cap[1].to_string();
            if seen.insert(token.clone()) {
                refs.push(token);
                if refs.len() >= 18 {
                    break;
                }
            }
        }
        for cap in PR_REF.captures_iter(source) {
            let token = format!("PR-{}", &cap[1]);
            if seen.insert(token.clone()) {
                refs.push(token);
                if refs.len() >= 22 {
                    break;
                }
            }
        }
    }
    let mut slugs = 0usize;
    for source in [metadata, body] {
        for cap in SLUG_REF.captures_iter(source) {
            let slug = cap[1].to_string();
            if slug.len() >= 10
                && slug.bytes().any(|b| b.is_ascii_alphabetic())
                && !looks_like_opaque_id(&slug)
                && seen.insert(slug.clone())
            {
                refs.push(slug);
                slugs += 1;
                if slugs >= 20 {
                    break;
                }
            }
        }
    }
    refs
}

/// Returns true for opaque `<prefix>_<hex>` identifiers so they are not treated as document slugs.
fn looks_like_opaque_id(token: &str) -> bool {
    token
        .split_once('_')
        .is_some_and(|(_, tail)| tail.len() >= 12 && tail.bytes().all(|b| b.is_ascii_hexdigit()))
}

/// Interleaves ranked lists without duplicates up to `limit`, preserving relative priority.
fn interleave_unique_many(lists: &[&[String]], limit: usize) -> Vec<String> {
    let mut seen = BTreeSet::new();
    let mut out = Vec::with_capacity(limit);
    let max_len = lists.iter().map(|list| list.len()).max().unwrap_or(0);
    for i in 0..max_len {
        for list in lists {
            if let Some(id) = list.get(i) {
                if seen.insert(id.as_str()) {
                    out.push(id.clone());
                    if out.len() >= limit {
                        return out;
                    }
                }
            }
        }
    }
    out
}

fn show(memory: &Memory, options: &Options) -> ZResult<String> {
    let id = options.text();
    let text = memory.text(&id)?;
    let lines = text.lines().collect::<Vec<_>>();
    let mut output = format!("# {}\n", memory.heading(&id));
    let meta = memory
        .index
        .source_info(&id)
        .map(|info| info.metadata)
        .unwrap_or("");
    if !meta.is_empty() {
        output.push_str(meta);
        output.push('\n');
    }
    output.push_str(&format!("{} lines\n\n", lines.len()));
    if let Some(term) = options.flag("grep") {
        output.push_str(&matching_paragraphs(&lines, term)?);
        return Ok(output);
    }
    let (first, last) = match options.flag("lines") {
        Some(range) => parse_range(range)?,
        None => (1, SHOW_LINES),
    };
    let start = first.saturating_sub(1).min(lines.len());
    let end = last.min(lines.len()).max(start);
    output.push_str(&lines[start..end].join("\n"));
    output.push('\n');
    if end < lines.len() {
        output.push_str(&format!(
            "\n... lines {first}-{end} of {}: add --lines {}-{}\n",
            lines.len(),
            end + 1,
            end + SHOW_LINES
        ));
    }
    if options.flag("lines").is_none() {
        let mut inline_links = resolve_references(&memory.index, &id, meta, &text, 8, true)?;
        if inline_links.len() < 8 {
            let mut exclude = inline_links
                .iter()
                .map(|(target, _)| target.clone())
                .collect::<BTreeSet<_>>();
            exclude.insert(id.clone());
            let remaining = (8 - inline_links.len()).min(4);
            let strict_backlinks =
                resolve_backlinks_and_shared(&memory.index, &id, remaining, &exclude, true)?;
            inline_links.extend(strict_backlinks);
        }
        if !inline_links.is_empty() {
            output.push_str("\nReferenced documents (run links for all):\n");
            for (target, via) in inline_links {
                output.push_str(&format!("  - {}  (via {via})\n", memory.heading(&target)));
            }
        }
    }
    Ok(output)
}

/// The paragraphs that contain `term` (regex when valid and matching, else literal substring);
/// a long paragraph shows only its matching lines and two lines around each.
fn matching_paragraphs(lines: &[&str], term: &str) -> ZResult<String> {
    if let Ok(regex) = RegexBuilder::new(term).case_insensitive(true).build() {
        let matched = collect_matching_paragraphs(lines, &regex);
        if !matched.is_empty() {
            return Ok(matched);
        }
    }
    let literal = RegexBuilder::new(&regex::escape(term))
        .case_insensitive(true)
        .build()
        .map_err(|error| Status::invalid_argument(error.to_string()))?;
    let matched = collect_matching_paragraphs(lines, &literal);
    if !matched.is_empty() {
        return Ok(matched);
    }
    let stripped = strip_day_word_date_tags(term);
    if stripped != term && !stripped.trim().is_empty() {
        let stripped_lit = RegexBuilder::new(&regex::escape(stripped.trim()))
            .case_insensitive(true)
            .build()
            .map_err(|error| Status::invalid_argument(error.to_string()))?;
        let fallback = collect_matching_paragraphs(lines, &stripped_lit);
        if !fallback.is_empty() {
            return Ok(fallback);
        }
    }
    Ok(format!("no paragraph contains \"{term}\"\n"))
}

static DAY_WORD_DATE_TAG: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"\s*\[\d{4}-\d{2}-\d{2}\]").expect("fixed day-word date tag regex is valid")
});

fn strip_day_word_date_tags(text: &str) -> String {
    DAY_WORD_DATE_TAG.replace_all(text, "").into_owned()
}

fn collect_matching_paragraphs(lines: &[&str], pattern: &Regex) -> String {
    let mut output = String::new();
    let mut paragraph = Vec::<(usize, &str)>::new();
    for (n, line) in lines.iter().chain(std::iter::once(&"")).enumerate() {
        if !line.trim().is_empty() {
            paragraph.push((n + 1, line));
            continue;
        }
        let hits = paragraph
            .iter()
            .enumerate()
            .filter(|(_, (_, text))| pattern.is_match(text))
            .map(|(k, _)| k)
            .collect::<Vec<_>>();
        if !hits.is_empty() {
            let keep = if paragraph.len() <= 15 {
                (0..paragraph.len()).collect::<BTreeSet<_>>()
            } else {
                hits.iter()
                    .flat_map(|k| k.saturating_sub(2)..(k + 3).min(paragraph.len()))
                    .collect()
            };
            for k in keep {
                output.push_str(&format!("{:>5}  {}\n", paragraph[k].0, paragraph[k].1));
            }
            output.push('\n');
        }
        paragraph.clear();
    }
    output
}

fn similar(memory: &Memory, options: &Options) -> ZResult<String> {
    let id = options.text();
    let text = memory.text(&id)?;
    let total = memory.index.source_count() as f64;
    let mut term_counts = BTreeMap::<String, usize>::new();
    for term in lexical_terms(&text) {
        *term_counts.entry(term).or_insert(0) += 1;
    }
    // Rare words name the event, version, or customer; words in many documents say nothing.
    let mut weighted = term_counts
        .into_iter()
        .filter_map(|(term, count)| {
            let df = memory.index.document_frequency(&term) as f64;
            (df > 1.0 && df < total / 20.0)
                .then(|| ((1.0 + (count as f64).ln()) * (total / df).ln(), term))
        })
        .collect::<Vec<_>>();
    weighted.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
    let mut terms = weighted
        .into_iter()
        .take(SIMILAR_TERMS)
        .map(|(_, term)| term)
        .collect::<Vec<_>>();
    if let Some(info) = memory.index.source_info(&id) {
        terms.extend(lexical_terms(info.title));
    }
    let limit = options.number("limit", 15)?;
    let candidate_k = limit.max(50);
    let lexical_ids = memory
        .index
        .search(
            &terms.join(" "),
            candidate_k + 1,
            1.0,
            SourceFilter::default(),
        )?
        .into_iter()
        .map(|hit| hit.source_id)
        .filter(|other| *other != id)
        .take(candidate_k)
        .collect::<Vec<_>>();
    let dense_ids = similar_dense_ids(memory, &id, candidate_k)?;
    let ids = if dense_ids.is_empty() {
        lexical_ids.into_iter().take(limit).collect()
    } else {
        fuse_source_rankings(&dense_ids, &lexical_ids, limit)
    };
    Ok(format!(
        "documents like {}:\n{}",
        memory.heading(&id),
        memory.list(&ids, &terms, 0, limit)?
    ))
}

/// Finds documents semantically nearest to `id` via the mean embedding of up to its first 3 spans.
fn similar_dense_ids(memory: &Memory, id: &str, limit: usize) -> ZResult<Vec<String>> {
    let Some(spans) = memory.index.span_ids_for_source(id) else {
        return Ok(Vec::new());
    };
    let mut vectors = Vec::new();
    for span_id in spans.iter().take(3) {
        if let Some(vec) = memory
            .store
            .span_embedding(&memory.settings.scope, span_id, None)?
        {
            vectors.push(vec);
        }
    }
    let Some(embedding) = mean_unit_vector(&vectors) else {
        return Ok(Vec::new());
    };
    let hits = memory
        .store
        .query_spans(
            &memory.settings.scope,
            embedding,
            (limit * 4).max(200),
            None,
            None,
        )?
        .hits;
    Ok(unique_source_ids(&hits, Some(id))
        .into_iter()
        .take(limit)
        .collect())
}

/// Computes the L2-normalized mean of non-empty equal-length vectors.
fn mean_unit_vector(vectors: &[Vec<f32>]) -> Option<Vec<f32>> {
    let dim = vectors.first()?.len();
    if dim == 0 {
        return None;
    }
    let mut sum = vec![0.0f32; dim];
    let mut count = 0usize;
    for vec in vectors {
        if vec.len() == dim {
            for (dst, src) in sum.iter_mut().zip(vec.iter()) {
                *dst += *src;
            }
            count += 1;
        }
    }
    if count == 0 {
        return None;
    }
    let norm = sum.iter().map(|v| v * v).sum::<f32>().sqrt();
    if norm > 0.0 {
        for v in &mut sum {
            *v /= norm;
        }
    }
    Some(sum)
}

fn unique_source_ids(hits: &[SpanSearchHit], exclude: Option<&str>) -> Vec<String> {
    let mut seen = BTreeSet::new();
    let mut ids = Vec::new();
    for hit in hits {
        let source_id = hit.span.source_id.as_str();
        if exclude == Some(source_id) {
            continue;
        }
        if seen.insert(source_id) {
            ids.push(source_id.to_string());
        }
    }
    ids
}

/// Reciprocal-rank fusion of two source rankings, deterministic on ties.
fn fuse_source_rankings(first: &[String], second: &[String], k: usize) -> Vec<String> {
    let mut scores = BTreeMap::<&str, f32>::new();
    for (rank, id) in first.iter().enumerate() {
        *scores.entry(id.as_str()).or_insert(0.0) += 1.0 / (60.0 + rank as f32 + 1.0);
    }
    for (rank, id) in second.iter().enumerate() {
        *scores.entry(id.as_str()).or_insert(0.0) += 1.0 / (60.0 + rank as f32 + 1.0);
    }
    let mut fused = scores.into_iter().collect::<Vec<_>>();
    fused.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(b.0)));
    fused
        .into_iter()
        .take(k)
        .map(|(id, _)| id.to_string())
        .collect()
}

fn grep(memory: &Memory, options: &Options) -> ZResult<String> {
    let pattern = options.text();
    if pattern.is_empty() {
        return Err(Status::invalid_argument("finch grep needs a pattern"));
    }
    let regex = RegexBuilder::new(&pattern)
        .case_insensitive(true)
        .build()
        .map_err(|error| Status::invalid_argument(error.to_string()))?;
    let filter = memory.filter_from(options)?;
    let scan = grep_candidates(memory, &pattern, filter)?;
    let SourceTexts {
        texts,
        incomplete_sources: missing,
    } = memory.source_texts(&scan.candidates)?;
    let mut matches = scan
        .candidates
        .iter()
        .enumerate()
        .filter_map(|(rank, id)| {
            let text = texts.get(id)?;
            let lines = text.lines().filter(|line| regex.is_match(line));
            let count = lines.clone().count();
            let first = lines.map(str::trim).next()?;
            Some((count, rank, id, first))
        })
        .collect::<Vec<_>>();
    matches.sort_by(|a, b| b.0.cmp(&a.0).then(a.1.cmp(&b.1)));
    let (offset, limit) = (
        options.number("offset", 0)?,
        options.number("limit", GREP_LIMIT)?,
    );
    let mut output = grep_count_header(
        matches.len(),
        texts.len(),
        scan.scanned_label,
        scan.scope_total,
        scan.full_scan,
        missing,
    );
    if matches.len() > 1 {
        let matched_ids = matches
            .iter()
            .map(|(_, _, id, _)| id.as_str())
            .collect::<Vec<_>>();
        if let Some(line) = folder_breakdown(memory, &matched_ids) {
            output.push_str(&line);
        }
    }
    let shown = matches.iter().skip(offset).take(limit).collect::<Vec<_>>();
    for (count, _, id, first) in &shown {
        output.push_str(&format!(
            "{count:>4}x {}\n       {}\n",
            memory.heading(id),
            clip(first, 220)
        ));
    }
    let rest = matches.len().saturating_sub(offset + shown.len());
    if rest > 0 {
        output.push_str(&format!(
            "... {rest} more: add --offset {} or narrow with --source\n",
            offset + shown.len()
        ));
    }
    Ok(output)
}

struct GrepScan {
    candidates: Vec<String>,
    scanned_label: &'static str,
    scope_total: Option<usize>,
    full_scan: bool,
}

/// Reports whether a `grep` count came from a complete full scan or keyword prefiltering.
fn grep_count_header(
    matched: usize,
    loaded: usize,
    scanned_label: &str,
    scope_total: Option<usize>,
    full_scan: bool,
    missing: usize,
) -> String {
    if missing > 0 {
        return format!(
            "{matched} documents match, among {loaded} {scanned_label} ({missing} candidate documents failed to load; count is incomplete)\n"
        );
    }
    if full_scan {
        return match scope_total {
            Some(total) => format!(
                "{matched} documents match, among {loaded} {scanned_label} (exhaustive across all {total} documents in scope)\n"
            ),
            None => {
                format!("{matched} documents match, among {loaded} {scanned_label} (exhaustive)\n")
            }
        };
    }
    let scope_note =
        scope_total.map_or_else(String::new, |total| format!("out of {total} in scope; "));
    if loaded >= GREP_CANDIDATES {
        format!(
            "{matched} documents match, among {loaded} {scanned_label} ({scope_note}keyword-prefiltered cap reached; narrow with --source/--after/--before for an exhaustive scan)\n"
        )
    } else {
        format!(
            "{matched} documents match, among {loaded} {scanned_label} ({scope_note}keyword-prefiltered, not a full regex scan; narrow with --source/--after/--before for an exhaustive scan)\n"
        )
    }
}

/// Selects candidate document IDs for `grep`: full filtered scan when small, else BM25 prefilter.
fn grep_candidates(memory: &Memory, pattern: &str, filter: SourceFilter<'_>) -> ZResult<GrepScan> {
    let unrestricted = filter.directory_prefix.is_none()
        && filter.after_ms.is_none()
        && filter.before_ms.is_none();
    let total = if unrestricted {
        let count = memory.index.source_count();
        if count <= GREP_CANDIDATES {
            return Ok(GrepScan {
                candidates: memory.index.source_ids().map(str::to_string).collect(),
                scanned_label: "documents",
                scope_total: Some(count),
                full_scan: true,
            });
        }
        count
    } else {
        let mut bounded = Vec::new();
        let mut count = 0usize;
        for id in memory.index.source_ids() {
            let Some(info) = memory.index.source_info(id) else {
                continue;
            };
            if filter.matches(info.directory, info.date_ms) {
                count += 1;
                if bounded.len() <= GREP_CANDIDATES {
                    bounded.push(id.to_string());
                }
            }
        }
        if count <= GREP_CANDIDATES {
            let label = if filter.directory_prefix.is_some() {
                "documents in folder"
            } else {
                "documents"
            };
            return Ok(GrepScan {
                candidates: bounded,
                scanned_label: label,
                scope_total: Some(count),
                full_scan: true,
            });
        }
        count
    };
    let words = grep_lexical_terms(pattern);
    if words.is_empty() {
        return Err(Status::invalid_argument(
            "finch grep needs a word in the pattern (or narrow scope below 5000 documents)",
        ));
    }
    let ids = memory
        .index
        .sources_matching_term_substrings(&words, GREP_CANDIDATES, filter)?;
    Ok(GrepScan {
        candidates: ids,
        scanned_label: "best keyword matches",
        scope_total: Some(total),
        full_scan: false,
    })
}

/// Formats the top 10 folder document counts when `ids` span multiple folders.
fn folder_breakdown(memory: &Memory, ids: &[&str]) -> Option<String> {
    let mut by_dir = BTreeMap::<&str, usize>::new();
    for id in ids {
        let dir = memory
            .index
            .source_info(id)
            .map_or("", |info| info.directory);
        if !dir.is_empty() {
            *by_dir.entry(dir).or_insert(0) += 1;
        }
    }
    if by_dir.len() <= 1 {
        return None;
    }
    let mut ranked = by_dir.into_iter().collect::<Vec<_>>();
    ranked.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(b.0)));
    let summary = ranked
        .into_iter()
        .take(10)
        .map(|(dir, count)| format!("{dir} ({count})"))
        .collect::<Vec<_>>()
        .join(", ");
    Some(format!("By folder: {summary}\n"))
}

fn apply_sort_flag(
    ids: &mut [String],
    sort: Option<&str>,
    date_of: impl Fn(&str) -> Option<i64>,
) -> ZResult<()> {
    match sort {
        None => Ok(()),
        Some("date") => {
            sort_by_date(ids, date_of, false);
            Ok(())
        }
        Some("oldest") => {
            sort_by_date(ids, date_of, true);
            Ok(())
        }
        Some(other) => Err(Status::invalid_argument(format!(
            "unsupported --sort '{other}' (expected 'date' or 'oldest')"
        ))),
    }
}

fn natural_cmp(a: &str, b: &str) -> std::cmp::Ordering {
    let (ab, bb) = (a.as_bytes(), b.as_bytes());
    let (mut i, mut j) = (0usize, 0usize);
    while i < ab.len() && j < bb.len() {
        if ab[i].is_ascii_digit() && bb[j].is_ascii_digit() {
            let i_start = i;
            while i < ab.len() && ab[i].is_ascii_digit() {
                i += 1;
            }
            let j_start = j;
            while j < bb.len() && bb[j].is_ascii_digit() {
                j += 1;
            }
            let na = a[i_start..i].trim_start_matches('0');
            let nb = b[j_start..j].trim_start_matches('0');
            let ord = na.len().cmp(&nb.len()).then_with(|| na.cmp(nb));
            if ord != std::cmp::Ordering::Equal {
                return ord;
            }
        } else {
            let ord = ab[i].cmp(&bb[j]);
            if ord != std::cmp::Ordering::Equal {
                return ord;
            }
            i += 1;
            j += 1;
        }
    }
    (ab.len() - i).cmp(&(bb.len() - j)).then_with(|| a.cmp(b))
}

fn sort_by_date(ids: &mut [String], date_of: impl Fn(&str) -> Option<i64>, oldest_first: bool) {
    if oldest_first {
        ids.sort_by(|a, b| {
            let da = date_of(a);
            let db = date_of(b);
            (da.is_none(), da)
                .cmp(&(db.is_none(), db))
                .then_with(|| natural_cmp(a, b))
        });
    } else {
        ids.sort_by(|a, b| {
            let da = date_of(a);
            let db = date_of(b);
            (da.is_none(), std::cmp::Reverse(da))
                .cmp(&(db.is_none(), std::cmp::Reverse(db)))
                .then_with(|| natural_cmp(b, a))
        });
    }
}

/// Extracts lexical prefilter terms from a regex without turning escapes, flags, quantifiers, or
/// character classes into bogus words.
fn grep_lexical_terms(pattern: &str) -> Vec<String> {
    let mut cleaned = String::with_capacity(pattern.len());
    let mut chars = pattern.chars().peekable();
    while let Some(ch) = chars.next() {
        match ch {
            '\\' => match chars.next() {
                Some('b' | 'B' | 'd' | 'D' | 's' | 'S' | 'w' | 'W' | 'n' | 'r' | 't') => {
                    cleaned.push(' ');
                }
                Some(other) if other.is_alphanumeric() => cleaned.push(other),
                Some(_) | None => cleaned.push(' '),
            },
            '(' if chars.peek() == Some(&'?') => {
                chars.next();
                // Skip inline flag prefix such as `(?i)` or `(?:`.
                while let Some(&next) = chars.peek() {
                    if matches!(next, 'a'..='z' | 'A'..='Z' | '-' | ':') {
                        chars.next();
                    } else {
                        break;
                    }
                }
                cleaned.push(' ');
            }
            '{' => {
                // Skip repetition quantifiers like `{0,120}` so numbers do not enter BM25.
                for next in chars.by_ref() {
                    if next == '}' {
                        break;
                    }
                }
                cleaned.push(' ');
            }
            '[' => {
                let mut class = Vec::new();
                let mut has_escape = false;
                while let Some(next) = chars.next() {
                    if next == '\\' {
                        let _ = chars.next();
                        has_escape = true;
                        continue;
                    }
                    if next == ']' {
                        break;
                    }
                    class.push(next);
                }
                // Collapse a single-letter case pair like `[Mm]` into `m`; drop ranges/negations.
                if !has_escape
                    && class.len() == 2
                    && class[0].is_alphabetic()
                    && class[0].eq_ignore_ascii_case(&class[1])
                {
                    cleaned.push(class[0].to_ascii_lowercase());
                } else {
                    cleaned.push(' ');
                }
            }
            c if c.is_alphanumeric() => cleaned.push(c),
            _ => cleaned.push(' '),
        }
    }
    lexical_terms(&cleaned)
}

fn check(memory: &Memory, options: &Options) -> ZResult<String> {
    let Some((id, quoted)) = options.words.split_first() else {
        return Err(Status::invalid_argument("usage: finch check ID \"TEXT\""));
    };
    let wanted = quoted.join(" ");
    let wanted = wanted.trim().trim_matches(['"', '\'']);
    if wanted.is_empty() {
        return Err(Status::invalid_argument("usage: finch check ID \"TEXT\""));
    }
    let text = memory.text(id)?;
    let lower = wanted.to_lowercase();
    let mut hits = text
        .lines()
        .enumerate()
        .filter(|(_, line)| line.to_lowercase().contains(&lower))
        .collect::<Vec<_>>();
    if hits.is_empty() {
        let stripped = strip_day_word_date_tags(wanted);
        let stripped_lower = stripped.trim().to_lowercase();
        if !stripped_lower.is_empty() && stripped_lower != lower {
            hits = text
                .lines()
                .enumerate()
                .filter(|(_, line)| line.to_lowercase().contains(&stripped_lower))
                .collect::<Vec<_>>();
        }
    }
    if !hits.is_empty() {
        let mut output = format!("FOUND in {id} ({} lines):\n", hits.len());
        for (n, line) in hits.iter().take(5) {
            output.push_str(&format!("{:>5}  {}\n", n + 1, clip(line.trim(), 300)));
        }
        return Ok(output);
    }
    let terms = lexical_terms(wanted).into_iter().collect::<BTreeSet<_>>();
    let mut near = text
        .lines()
        .enumerate()
        .map(|(n, line)| {
            let shared = lexical_terms(line)
                .into_iter()
                .collect::<BTreeSet<_>>()
                .intersection(&terms)
                .count();
            (shared, n, line)
        })
        .filter(|(shared, _, _)| *shared > 0)
        .collect::<Vec<_>>();
    near.sort_by(|a, b| b.0.cmp(&a.0).then(a.1.cmp(&b.1)));
    let mut output = format!("NOT FOUND in {id}: \"{wanted}\". Closest lines:\n");
    for (_, n, line) in near.iter().take(3) {
        output.push_str(&format!("{:>5}  {}\n", n + 1, clip(line.trim(), 300)));
    }
    Ok(output)
}

/// The line of `text` that holds the most distinct rare words of `terms`, else its first line.
fn best_line<'a>(text: &'a str, terms: &[String]) -> &'a str {
    let wanted = excerpt_query_terms(terms);
    let first = text.lines().map(str::trim).find(|line| !line.is_empty());
    let mut best = (first.unwrap_or(""), 0usize, usize::MAX);
    for line in text.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let shared = lexical_terms(trimmed)
            .iter()
            .filter(|term| wanted.contains(term.as_str()))
            .collect::<BTreeSet<_>>()
            .len();
        let len = trimmed.chars().count();
        if shared > best.1 || (shared == best.1 && shared > 0 && len < best.2) {
            best = (trimmed, shared, len);
        }
    }
    best.0
}

fn clip(text: &str, max_chars: usize) -> &str {
    text.char_indices()
        .nth(max_chars)
        .map_or(text, |(end, _)| &text[..end])
}

fn parse_range(range: &str) -> ZResult<(usize, usize)> {
    let parsed = range
        .split_once('-')
        .and_then(|(a, b)| Some((a.trim().parse().ok()?, b.trim().parse().ok()?)));
    match parsed {
        Some((first, last)) if first >= 1 && last >= first => Ok((first, last)),
        _ => Err(Status::invalid_argument(
            "--lines needs a range such as 1-300",
        )),
    }
}

static MONTH_DATE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)(?:^|[^A-Za-z0-9])(?:(jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|jun(?:e)?|jul(?:y)?|aug(?:ust)?|sep(?:t(?:ember)?)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)[.\s_-]+(\d{1,2})(?:st|nd|rd|th)?(?:,?\s+|[-_])((?:19|20)\d{2})|(\d{1,2})(?:st|nd|rd|th)?[\s_-]+(jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|jun(?:e)?|jul(?:y)?|aug(?:ust)?|sep(?:t(?:ember)?)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)[.,]?(?:\s+|[-_])+((?:19|20)\d{2}))(?:$|[^A-Za-z0-9])")
        .expect("fixed month date pattern is valid")
});

fn month_number(name: &str) -> Option<i64> {
    match name.to_ascii_lowercase().get(..3)? {
        "jan" => Some(1),
        "feb" => Some(2),
        "mar" => Some(3),
        "apr" => Some(4),
        "may" => Some(5),
        "jun" => Some(6),
        "jul" => Some(7),
        "aug" => Some(8),
        "sep" => Some(9),
        "oct" => Some(10),
        "nov" => Some(11),
        "dec" => Some(12),
        _ => None,
    }
}

fn parse_month_date_capture(cap: &regex::Captures<'_>) -> Option<i64> {
    let (month_str, day_str, year_str) =
        if let (Some(m), Some(d), Some(y)) = (cap.get(1), cap.get(2), cap.get(3)) {
            (m.as_str(), d.as_str(), y.as_str())
        } else {
            (
                cap.get(5)?.as_str(),
                cap.get(4)?.as_str(),
                cap.get(6)?.as_str(),
            )
        };
    let year = parse_ascii_uint(year_str)?;
    let month = month_number(month_str)?;
    let day = parse_ascii_uint(day_str)?;
    if !(1..=31).contains(&day) {
        return None;
    }
    let days = days_from_civil(year, month, day);
    if civil_from_days(days) != (year, month, day) {
        return None;
    }
    Some(days * 86_400_000)
}

fn first_date(text: &str) -> Option<i64> {
    let iso = DATE
        .captures_iter(text)
        .find_map(|found| Some((found.get(1)?.start(), parse_date(&found[1])?)));
    let named = MONTH_DATE.captures_iter(text).find_map(|cap| {
        let start = cap.get(1).or_else(|| cap.get(4))?.start();
        Some((start, parse_month_date_capture(&cap)?))
    });
    match (iso, named) {
        (Some((pos_a, ms_a)), Some((pos_b, ms_b))) => {
            Some(if pos_a <= pos_b { ms_a } else { ms_b })
        }
        (Some((_, ms)), None) | (None, Some((_, ms))) => Some(ms),
        (None, None) => None,
    }
}

fn parse_date(text: &str) -> Option<i64> {
    let trimmed = text.trim();
    let day_ms = parse_date_day_ms(trimmed.get(..10)?)?;
    let rest = trimmed.get(10..).unwrap_or("");
    let time_ms = match rest.as_bytes().first() {
        None => 0,
        Some(b'T' | b' ') => parse_time_ms(&rest[1..])?,
        Some(_) => return None,
    };
    Some(day_ms + time_ms)
}

fn parse_date_bound(text: &str, end_of_day: bool) -> Option<i64> {
    let trimmed = text.trim();
    let ms = parse_date(trimmed)?;
    let has_time = trimmed
        .as_bytes()
        .get(10)
        .is_some_and(|b| matches!(b, b'T' | b' '));
    // Bare YYYY-MM-DD upper bounds cover the whole day so timestamped records on that date match.
    Some(if end_of_day && !has_time {
        ms + 86_399_999
    } else {
        ms
    })
}

fn parse_ascii_uint(text: &str) -> Option<i64> {
    if text.is_empty() || !text.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    text.parse::<i64>().ok()
}

fn parse_date_day_ms(date: &str) -> Option<i64> {
    if !date.is_ascii()
        || date.len() != 10
        || date.as_bytes()[4] != b'-'
        || date.as_bytes()[7] != b'-'
    {
        return None;
    }
    let year = parse_ascii_uint(&date[0..4])?;
    let month = parse_ascii_uint(&date[5..7])?;
    let day = parse_ascii_uint(&date[8..10])?;
    if !(1..=12).contains(&month) || !(1..=31).contains(&day) {
        return None;
    }
    let days = days_from_civil(year, month, day);
    if civil_from_days(days) != (year, month, day) {
        return None;
    }
    Some(days * 86_400_000)
}

fn parse_time_ms(text: &str) -> Option<i64> {
    if !text.is_ascii() {
        return None;
    }
    let hour = parse_ascii_uint(text.get(0..2)?)?;
    if text.as_bytes().get(2) != Some(&b':') {
        return None;
    }
    let minute = parse_ascii_uint(text.get(3..5)?)?;
    let (second, mut pos) = if text.as_bytes().get(5) == Some(&b':') {
        (parse_ascii_uint(text.get(6..8)?)?, 8)
    } else {
        (0, 5)
    };
    if hour > 23 || minute > 59 || second > 59 {
        return None;
    }
    let mut millis = 0i64;
    if text.as_bytes().get(pos) == Some(&b'.') {
        pos += 1;
        let start = pos;
        while text.as_bytes().get(pos).is_some_and(u8::is_ascii_digit) {
            pos += 1;
        }
        let frac = &text[start..pos];
        if frac.is_empty() {
            return None;
        }
        let mut scale = 100i64;
        for byte in frac.bytes().take(3) {
            millis += i64::from(byte - b'0') * scale;
            scale /= 10;
        }
    }
    let offset_ms = parse_utc_offset_ms(&text[pos..])?;
    Some((hour * 3_600 + minute * 60 + second) * 1_000 + millis - offset_ms)
}

fn parse_utc_offset_ms(text: &str) -> Option<i64> {
    if !text.is_ascii() {
        return None;
    }
    if text.is_empty() || text == "Z" || text == "z" {
        return Some(0);
    }
    let sign = match text.as_bytes().first() {
        Some(b'+') => 1,
        Some(b'-') => -1,
        _ => return None,
    };
    let rest = &text[1..];
    let (hours, minutes) = match rest.len() {
        5 if rest.as_bytes()[2] == b':' => (
            parse_ascii_uint(&rest[0..2])?,
            parse_ascii_uint(&rest[3..5])?,
        ),
        4 => (
            parse_ascii_uint(&rest[0..2])?,
            parse_ascii_uint(&rest[2..4])?,
        ),
        _ => return None,
    };
    if hours > 23 || minutes > 59 {
        return None;
    }
    Some(sign * (hours * 3_600 + minutes * 60) * 1_000)
}

fn format_date(ms: i64) -> String {
    let (year, month, day) = civil_from_days(ms.div_euclid(86_400_000));
    let day_ms = ms.rem_euclid(86_400_000);
    if day_ms == 0 {
        format!("{year:04}-{month:02}-{day:02}")
    } else {
        let secs = day_ms / 1_000;
        let hour = secs / 3_600;
        let min = (secs % 3_600) / 60;
        let sec = secs % 60;
        format!("{year:04}-{month:02}-{day:02} {hour:02}:{min:02}:{sec:02}")
    }
}

// Howard Hinnant's day-count algorithms for the proleptic Gregorian calendar.
fn days_from_civil(year: i64, month: i64, day: i64) -> i64 {
    let year = if month <= 2 { year - 1 } else { year };
    let era = year.div_euclid(400);
    let yoe = year - era * 400;
    let doy = (153 * (month + if month > 2 { -3 } else { 9 }) + 2) / 5 + day - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    era * 146_097 + doe - 719_468
}

fn civil_from_days(days: i64) -> (i64, i64, i64) {
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z - era * 146_097;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let day = doy - (153 * mp + 2) / 5 + 1;
    let month = if mp < 10 { mp + 3 } else { mp - 9 };
    (yoe + era * 400 + i64::from(month <= 2), month, day)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn best_first_keeps_the_highest_scores_and_breaks_ties_by_order() {
        assert_eq!(best_first(&[0.2, 0.9, 0.5, 0.9], 3), vec![1, 3, 2]);
        assert_eq!(best_first(&[0.1], 5), vec![0]);
    }

    #[test]
    fn dates_round_trip_and_reject_bad_values() {
        for date in ["1970-01-01", "2000-02-29", "2026-10-27"] {
            assert_eq!(format_date(parse_date(date).unwrap()), date);
        }
        assert_eq!(parse_date("2026-13-01"), None);
        assert_eq!(
            first_date("notes from 2025-03-04 and 2024-01-01"),
            parse_date("2025-03-04")
        );
        let morning = parse_date("2026-05-01T10:00").unwrap();
        let afternoon = parse_date("2026-05-01T14:30:15Z").unwrap();
        assert!(morning < afternoon);
        assert_eq!(format_date(morning), "2026-05-01 10:00:00");
        assert_eq!(format_date(afternoon), "2026-05-01 14:30:15");
        assert_eq!(format_date(parse_date("2026-05-01").unwrap()), "2026-05-01");
        assert!(afternoon <= parse_date_bound("2026-05-01", true).unwrap());
        let plus_two = parse_date("2026-05-01T10:00+02:00").unwrap();
        let nine_utc = parse_date("2026-05-01T09:00Z").unwrap();
        assert!(plus_two < nine_utc);
        let late_minus_two = parse_date("2026-05-01T23:30-02:00").unwrap();
        assert!(late_minus_two > parse_date_bound("2026-05-01", true).unwrap());
        assert_eq!(
            first_date("logged 2026-05-01T10:00+02:00 in EU"),
            Some(plus_two)
        );
        let early_ms = parse_date("2026-05-01T10:00:00.100Z").unwrap();
        let half_sec = parse_date("2026-05-01T10:00:00.5Z").unwrap();
        let late_ms = parse_date("2026-05-01T10:00:00.900Z").unwrap();
        assert!(early_ms < half_sec && half_sec < late_ms);
        assert_eq!(half_sec - early_ms, 400);
        assert_eq!(late_ms - early_ms, 800);
        // Reject trailing garbage, signed components, non-ASCII offsets, and impossible dates.
        assert_eq!(parse_date("2026-05-01T10:00junk"), None);
        assert_eq!(parse_date("2026-05-01junk"), None);
        assert_eq!(parse_date("2026-05-01T-1:00"), None);
        assert_eq!(parse_date("2026-05-01T10:-5"), None);
        assert_eq!(parse_date("2026-05-01T10:00+24:00"), None);
        assert_eq!(parse_date("2026-05-01T10:00+1€"), None);
        assert_eq!(parse_date("2026-02-29"), None);
        assert_eq!(parse_date("2026-04-31"), None);
        assert!(parse_date("2024-02-29").is_some());
    }

    #[test]
    fn document_reads_header_fields_then_falls_back_to_the_file() {
        let doc = Document::read(
            Path::new("jira/ops/ticket.txt"),
            "id: T-1\ntitle: Disk full on db-3\ncreated: 2026-05-01T10:00\n\nbody".to_string(),
        );
        assert_eq!(
            (doc.id.as_str(), doc.title.as_str(), doc.directory.as_str()),
            ("T-1", "Disk full on db-3", "jira/ops")
        );
        assert_eq!(doc.date_ms, parse_date("2026-05-01T10:00"));
        assert_eq!(doc.text, "body");

        let doc = Document::read(
            Path::new("slack/eng/2026-02-03-standup.txt"),
            "eng\nAda: the rollout of version 4 starts Monday".to_string(),
        );
        assert_eq!(doc.id, "slack/eng/2026-02-03-standup");
        assert_eq!(
            split_header("Ada: hi\nBo: ok"),
            (Vec::new(), "Ada: hi\nBo: ok")
        );
        let (fields, body) = split_header("id: x\npath: a/b\n\nfirst line\n");
        assert_eq!((fields.len(), body), (2, "first line\n"));
        // Speaker lines before a blank line name no document field, so they stay in the text.
        let chat = "Ada: we ship Friday\nBo: ok\n\nAda: done\n";
        assert_eq!(split_header(chat), (Vec::new(), chat));
        assert_eq!(doc.title, "eng — 2026 02 03 standup");
        assert_eq!(doc.date_ms, parse_date("2026-02-03"));
    }

    #[test]
    fn files_with_one_name_get_separate_ids_and_a_repeated_id_header_is_an_error() {
        let mut ids = BTreeSet::new();
        let mut read = |path: &str, text: &str| {
            let mut document = Document::read(Path::new(path), text.to_string());
            keep_id_unique(&mut ids, &mut document, Path::new(path)).map(|()| document.id)
        };
        assert_eq!(read("a/report.md", "notes").unwrap(), "a/report");
        assert_eq!(read("a/report.txt", "notes").unwrap(), "a/report.txt");
        assert_eq!(read("jira/one.txt", "id: T-1\n\nbody").unwrap(), "T-1");
        let repeated = read("jira/two.txt", "id: T-1\n\nbody").unwrap_err();
        assert!(
            repeated.message().contains("T-1") && repeated.message().contains("jira/two.txt"),
            "{}",
            repeated.message()
        );
        // A file name never takes the id that a header of another file declares.
        assert_eq!(read("T-1.txt", "notes").unwrap(), "T-1.txt");
    }

    #[test]
    fn a_bare_double_dash_ends_the_flags() {
        let args = ["--limit", "5", "--", "--force", "push"].map(String::from);
        let options = Options::parse(&args).unwrap();
        assert_eq!(options.flag("limit"), Some("5"));
        assert_eq!(options.text(), "--force push");
    }

    #[test]
    fn matching_paragraphs_keep_short_paragraphs_whole_and_trim_long_ones() {
        let long = (0..20).map(|n| format!("row {n}")).collect::<Vec<_>>();
        let mut lines = vec!["alpha one", "beta two", ""];
        lines.extend(long.iter().map(String::as_str));
        lines[10] = "row KESTREL";
        let output = matching_paragraphs(&lines, "kestrel").unwrap();
        assert!(!output.contains("alpha"));
        assert!(
            output.contains("row KESTREL") && output.contains("row 5") && !output.contains("row 0")
        );
        assert!(matching_paragraphs(&lines, "beta")
            .unwrap()
            .contains("alpha one"));
    }

    #[test]
    fn sort_by_date_orders_newest_or_oldest_with_deterministic_ties() {
        let date_of = |id: &str| match id {
            "t1" | "t2" => parse_date("2025-01-01"),
            "new" => parse_date("2026-03-01"),
            _ => None,
        };
        let mut newest = ["t1", "none", "t2", "new"].map(String::from).to_vec();
        sort_by_date(&mut newest, date_of, false);
        assert_eq!(newest, ["new", "t2", "t1", "none"]);

        let mut oldest = ["new", "t2", "none", "t1"].map(String::from).to_vec();
        sort_by_date(&mut oldest, date_of, true);
        assert_eq!(oldest, ["t1", "t2", "new", "none"]);

        assert!(apply_sort_flag(&mut oldest, Some("bogus"), date_of).is_err());
    }

    #[test]
    fn grep_lexical_terms_strips_regex_escape_tokens() {
        assert_eq!(grep_lexical_terms(r"\bPROJ-104\b"), ["proj", "104"]);
        assert_eq!(
            grep_lexical_terms(r"cache\.entries\s+\d+"),
            ["cache", "entries"]
        );
        assert_eq!(
            grep_lexical_terms(r"(?i)[Rr]etry[^\n]{0,120}(policy|limit)"),
            ["retry", "policy", "limit"]
        );
    }

    #[test]
    fn document_prefers_updated_date_and_preserves_extra_metadata() {
        let doc = Document::read(
            Path::new("docs/conventions.md"),
            "id: doc_1\ntitle: Event conventions\ncreated_at: 2025-02-05\nlast_updated: 2025-03-01\nstatus: published\nrelated_pages: adr-1\n\nbody text"
                .to_string(),
        );
        assert_eq!(doc.date_ms, parse_date("2025-03-01"));
        assert!(doc.metadata.contains("created_at: 2025-02-05"));
        assert!(doc.metadata.contains("last_updated: 2025-03-01"));
        assert!(doc.metadata.contains("related_pages: adr-1"));
        assert!(!doc.metadata.contains("title:"));
    }

    #[test]
    fn fuse_source_rankings_combines_dense_and_lexical_deterministically() {
        let dense = ["a", "b", "c"].map(String::from);
        let lexical = ["b", "d", "a"].map(String::from);
        let fused = fuse_source_rankings(&dense, &lexical, 3);
        assert_eq!(fused, ["b", "a", "d"]);
    }

    #[test]
    fn matching_paragraphs_supports_regex_and_falls_back_to_literal() {
        let lines = ["cost is $25 per seat", "", "enabled automatic failover", ""];
        assert!(matching_paragraphs(&lines, "fallback|failover")
            .unwrap()
            .contains("automatic failover"));
        assert!(matching_paragraphs(&lines, "$25")
            .unwrap()
            .contains("$25 per seat"));
        assert!(matching_paragraphs(&lines, "[unclosed")
            .unwrap()
            .contains("no paragraph contains"));
    }

    #[test]
    fn interleave_unique_many_preserves_all_rankings_without_duplicates() {
        let a = ["x", "y", "z"].map(String::from);
        let b = ["y", "w", "v"].map(String::from);
        let c = ["q", "x", "r"].map(String::from);
        assert_eq!(
            interleave_unique_many(&[&a, &b, &c], 5),
            ["x", "y", "q", "w", "z"]
        );
    }

    #[test]
    fn extract_cross_references_finds_tickets_prs_and_slugs() {
        let meta = "created_at: 2024-08-19\nlinked_issue: ENG-205\nrelated_pages: wiki://eng/design-streaming-protocol-v1";
        let body = "See PR-1024, PR #2048, PR 3072, and doc_abc123def4567890 for context.";
        let refs = extract_cross_references(meta, body);
        assert!(refs.contains(&"ENG-205".to_string()));
        assert!(refs.contains(&"PR-1024".to_string()));
        assert!(refs.contains(&"PR-2048".to_string()));
        assert!(refs.contains(&"PR-3072".to_string()));
        assert!(refs.contains(&"design-streaming-protocol-v1".to_string()));
        assert!(!refs.iter().any(|r| r.starts_with("doc_")));
        assert!(!refs.contains(&"2024-08-19".to_string()));
    }

    #[test]
    fn mean_unit_vector_averages_and_normalizes() {
        let avg = mean_unit_vector(&[vec![1.0, 0.0], vec![0.0, 1.0]]).unwrap();
        assert!((avg[0] - std::f32::consts::FRAC_1_SQRT_2).abs() < 1e-5);
        assert!((avg[1] - std::f32::consts::FRAC_1_SQRT_2).abs() < 1e-5);
        assert!(mean_unit_vector(&[]).is_none());
    }

    #[test]
    fn fuse_weighted_rankings_respects_weights_and_ties() {
        let primary = ["a", "b", "c"].map(String::from).to_vec();
        let expanded = ["c", "d", "a"].map(String::from).to_vec();
        let fused = fuse_weighted_rankings(&[(1.0, primary), (0.6, expanded)], 3);
        assert_eq!(fused, ["a", "c", "b"]);
    }

    #[test]
    fn grep_count_header_marks_exhaustive_only_on_complete_full_scan() {
        let full = grep_count_header(13, 180, "documents in folder", Some(180), true, 0);
        assert!(full.contains("exhaustive across all 180 documents in scope"));
        let incomplete = grep_count_header(13, 178, "documents in folder", Some(180), true, 2);
        assert!(!incomplete.contains("exhaustive"));
        assert!(incomplete.contains("2 candidate documents failed to load"));
        let prefiltered =
            grep_count_header(13, 180, "best keyword matches", Some(15_000), false, 0);
        assert!(!prefiltered.contains("exhaustive across"));
        assert!(prefiltered.contains("keyword-prefiltered, not a full regex scan"));
        let capped = grep_count_header(
            420,
            GREP_CANDIDATES,
            "best keyword matches",
            Some(15_000),
            false,
            0,
        );
        assert!(capped.contains("keyword-prefiltered cap reached"));
        let lex_note =
            sort_cap_note(Some("oldest"), FILTERED_CANDIDATES, true, false, false).unwrap();
        assert!(lex_note.contains("keyword cap reached"));
        let rrf_note =
            sort_cap_note(Some("oldest"), FILTERED_CANDIDATES, false, false, true).unwrap();
        assert!(rrf_note.contains("hybrid fusion cap reached"));
        let dense_note = sort_cap_note(Some("oldest"), 10, false, true, false).unwrap();
        assert!(dense_note.contains("vector retrieval cap reached"));
        assert!(sort_cap_note(Some("oldest"), FILTERED_CANDIDATES, false, false, false).is_none());
        assert!(sort_cap_note(None, FILTERED_CANDIDATES, true, true, true).is_none());
        let mut natural = ["turn_10", "turn_2", "turn_1"].map(String::from);
        sort_by_date(&mut natural, |_| Some(1_000), true);
        assert_eq!(natural, ["turn_1", "turn_2", "turn_10"]);
        let long_a = "a".repeat(200);
        let long_b = "b".repeat(200);
        let rendered = format_context_sections(
            &[
                ("doc_1".to_string(), vec![long_a.as_str()]),
                ("doc_2".to_string(), vec![long_b.as_str()]),
            ],
            120,
        );
        assert!(rendered.contains("## doc_1") && rendered.contains("## doc_2"));
    }

    #[test]
    fn rerank_body_preserves_all_passages_and_interleaves_expansion_dense_hits() {
        let p1 = format!("{} FIRST_NEEDLE {}", "a ".repeat(450), "tail ".repeat(40));
        let p2 = format!("{} SECOND_NEEDLE {}", "b ".repeat(450), "tail ".repeat(40));
        let p3 = format!("{} THIRD_NEEDLE {}", "c ".repeat(450), "tail ".repeat(40));
        let q_terms = lexical_terms("first_needle second_needle third_needle");
        let rerank_body = format_rerank_body(&[&p1, &p2, &p3], &q_terms, None, RERANK_DOC_CHARS);
        assert!(rerank_body.chars().count() <= RERANK_DOC_CHARS);
        assert!(rerank_body.contains("FIRST_NEEDLE"), "got: {rerank_body}");
        assert!(rerank_body.contains("SECOND_NEEDLE"), "got: {rerank_body}");
        assert!(rerank_body.contains("THIRD_NEEDLE"), "got: {rerank_body}");
        let dummy_hit = |id: &str| {
            let mut span = ingest_episode(
                EpisodeInput {
                    id: Some(id.to_string()),
                    scope: MemoryScope::new("test"),
                    visibility: Visibility::Shared,
                    policy_tags: Vec::new(),
                    source_kind: SourceKind::Import,
                    actor: ActorKind::External,
                    sequence_no: 1,
                    event_time_ms: None,
                    valid_from_ms: None,
                    valid_to_ms: None,
                    raw_text: id.to_string(),
                    blob_ref: None,
                    mime_type: None,
                    causal_parent_ids: Vec::new(),
                    metadata_json: None,
                },
                1,
                &ChunkOptions::default(),
            )
            .spans
            .pop()
            .unwrap();
            span.id = id.to_string();
            SpanSearchHit { span, score: 0.1 }
        };
        let merged = interleave_dense_hits(vec![
            vec![dummy_hit("p0"), dummy_hit("p1"), dummy_hit("shared")],
            vec![dummy_hit("e0"), dummy_hit("shared")],
        ]);
        let merged_ids = merged
            .iter()
            .map(|h| h.span.id.as_str())
            .collect::<Vec<_>>();
        assert_eq!(merged_ids, ["p0", "e0", "p1", "shared"]);
    }

    #[test]
    fn backlinks_and_shared_metadata_link_docs_across_sources_deterministically() {
        let dir =
            std::env::temp_dir().join(format!("finch_cli_backlinks_test_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let mut builder = SourceLexicalIndexBuilder::new();
        builder
            .add_source(IndexedSource {
                source_id: "spec-eng-205",
                title: "ENG-205 Streaming Protocol Rollout",
                metadata: "project: Aurora Core\nstatus: active\nupdated_at: 2026-03-01",
                directory: "confluence",
                body: "Initial protocol specification.",
                date_ms: Some(1_000),
                span_ids: vec!["s1".to_string()],
            })
            .unwrap();
        // Incoming backlink citing ENG-205 from another folder (spec-eng-205 does not cite it).
        builder
            .add_source(IndexedSource {
                source_id: "slack-eng-update",
                title: "Rollout update",
                metadata: "status: active",
                directory: "slack",
                body: "We shipped the fix for ENG-205 in canary.",
                date_ms: Some(3_000),
                span_ids: vec!["s2".to_string()],
            })
            .unwrap();
        // Same-folder doc also citing ENG-205 (should rank after cross-source slack doc).
        builder
            .add_source(IndexedSource {
                source_id: "spec-followup",
                title: "Followup",
                metadata: "status: active",
                directory: "confluence",
                body: "Notes on ENG-205.",
                date_ms: Some(2_000),
                span_ids: vec!["s3".to_string()],
            })
            .unwrap();
        // Cross-source doc sharing rare metadata project: Aurora Core (no ticket mention).
        builder
            .add_source(IndexedSource {
                source_id: "gmail-aurora-budget",
                title: "Q2 Budget",
                metadata: "project: Aurora Core\nstatus: active",
                directory: "gmail",
                body: "Budget approval for next quarter.",
                date_ms: Some(4_000),
                span_ids: vec!["s4".to_string()],
            })
            .unwrap();
        // Unrelated doc sharing only noisy status: active.
        builder
            .add_source(IndexedSource {
                source_id: "jira-unrelated",
                title: "Office snacks",
                metadata: "status: active",
                directory: "jira",
                body: "Restock espresso beans.",
                date_ms: Some(5_000),
                span_ids: vec!["s5".to_string()],
            })
            .unwrap();
        builder.write(&dir).unwrap();
        let index = SourceLexicalIndex::open(&dir).unwrap();

        let all = resolve_backlinks_and_shared(&index, "spec-eng-205", 10, &BTreeSet::new(), false)
            .unwrap();
        let ids = all.iter().map(|(id, _)| id.as_str()).collect::<Vec<_>>();
        assert_eq!(
            ids,
            ["slack-eng-update", "spec-followup", "gmail-aurora-budget"]
        );
        assert!(all[0].1.contains("ENG-205"));
        assert!(all[2].1.contains("project: Aurora Core"));

        // Strict mode keeps only direct identity/ticket/slug backlinks (for inline show).
        let strict =
            resolve_backlinks_and_shared(&index, "spec-eng-205", 10, &BTreeSet::new(), true)
                .unwrap();
        let strict_ids = strict.iter().map(|(id, _)| id.as_str()).collect::<Vec<_>>();
        assert_eq!(strict_ids, ["slack-eng-update", "spec-followup"]);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn best_line_ignores_stopwords_and_prefers_denser_rare_term_matches() {
        let doc = "\
Opening boilerplate line with nothing relevant.
This is the answer for what you can do with all of your plans and ideas.
Target stop: Coral Street diner on day 3.
Longer verbose note about Coral Street diner on day 3 with lots of extra filler words that add no value.";
        let terms = lexical_terms("What is the Coral Street plan for your trip?");
        assert_eq!(
            best_line(doc, &terms),
            "Target stop: Coral Street diner on day 3."
        );
    }

    #[test]
    fn rerank_window_anchors_on_rare_term_and_fuse_rerank_order_blends_ranks() {
        let text = format!(
            "Our policy overview covers general rules. {} Specific requirement ENG205 uses 300ms timeout. {}",
            "filler text ".repeat(55),
            "tail ".repeat(40)
        );
        let q_terms = lexical_terms("policy ENG205 timeout");
        let terms = excerpt_query_terms(&q_terms);
        let rare = BTreeSet::from(["eng205".to_string()]);
        let win = window_around_match(&text, &terms, Some(&rare), 160);
        assert!(win.contains("ENG205 uses 300ms"), "got: {win}");

        let mut scores = vec![0.0_f32; 100];
        for (i, s) in scores.iter_mut().enumerate() {
            *s = 0.01 * (100 - i) as f32 / 100.0;
        }
        scores[90] = 0.95;
        scores[0] = 0.20;
        for idx in [10, 20, 30, 40, 50, 60, 70, 80] {
            scores[idx] = 0.50;
        }
        let fused = fuse_rerank_order(&scores, 10);
        assert_eq!(fused[0], 90);
        let pos_90 = fused.iter().position(|&i| i == 90).unwrap();
        let pos_0 = fused.iter().position(|&i| i == 0).unwrap();
        assert!(pos_90 < pos_0, "got: {fused:?}");

        let flat = fuse_rerank_order(&[0.5, 0.5, 0.5, 0.5], 4);
        assert_eq!(flat, vec![0, 1, 2, 3]);

        let docs = (0..120).map(|i| format!("doc_{i:03}")).collect::<Vec<_>>();
        let batch_sizes = std::sync::Mutex::new(Vec::new());
        let batched = rerank_strided_batches(&docs, 60, |batch| {
            batch_sizes.lock().unwrap().push(batch.len());
            Ok(batch
                .iter()
                .map(|d| d.strip_prefix("doc_").unwrap().parse::<f32>().unwrap())
                .collect())
        })
        .unwrap();
        let sizes = batch_sizes.lock().unwrap().clone();
        assert!(
            sizes.len() >= 2 && sizes.iter().all(|&s| s <= 60),
            "{sizes:?}"
        );
        assert_eq!(batched.len(), 120);
        assert_eq!(batched[0], 0.0);
        assert_eq!(batched[1], 1.0);
        assert_eq!(batched[119], 119.0);
    }

    #[test]
    fn mmr_diversifies_near_duplicates_and_first_date_parses_month_names() {
        let doc_a =
            "USER: Deployed aurora gateway cluster east with canary rollback threshold 250ms.";
        let doc_a_dup =
            "USER: Deployed aurora gateway cluster east with canary rollback threshold 250ms today.";
        let doc_b =
            "USER: Updated billing invoice schedule for Redwood Private on-prem backup signing.";
        let fps = [doc_a, doc_a_dup, doc_b].map(evidence_fingerprint).to_vec();
        assert_eq!(mmr_select_indices(&[0, 1, 2], &fps, 2), vec![0, 2]);
        assert_eq!(mmr_select_indices(&[0, 1, 2], &fps, 3), vec![0, 2, 1]);

        assert_eq!(
            first_date("Meeting held on Jan 15, 2025 with ops team."),
            parse_date("2025-01-15")
        );
        assert_eq!(
            first_date("Audit completed 31 March 2025."),
            parse_date("2025-03-31")
        );
        assert_eq!(
            first_date("Anchor March-31-2025 logged."),
            parse_date("2025-03-31")
        );
    }

    #[test]
    fn rerank_strided_batches_handles_empty_calibrates_drift_and_isolates_flat_batch() {
        let empty = rerank_strided_batches(&[], 60, |_| {
            Err(Status::invalid_argument("empty documents"))
        });
        assert_eq!(empty.unwrap(), Vec::<f32>::new());

        let docs = (0..120).map(|i| format!("doc_{i:03}")).collect::<Vec<_>>();
        let drift = rerank_strided_batches(&docs, 60, |batch| {
            let has_doc_1 = batch.iter().any(|d| d == "doc_001");
            let bias = if has_doc_1 { 0.40_f32 } else { 0.0 };
            Ok(batch
                .iter()
                .map(|d| {
                    let idx = d.strip_prefix("doc_").unwrap().parse::<usize>().unwrap();
                    let base = match idx {
                        2 => 0.70,
                        3 => 0.50,
                        _ => (120 - idx) as f32 * 0.002,
                    };
                    base + bias
                })
                .collect())
        })
        .unwrap();
        assert!(
            drift[2] > drift[3],
            "drift[2]={} should beat drift[3]={}",
            drift[2],
            drift[3]
        );

        let partial_flat = rerank_strided_batches(&docs, 60, |batch| {
            let has_doc_1 = batch.iter().any(|d| d == "doc_001");
            if !has_doc_1 {
                return Ok(vec![0.0_f32; batch.len()]);
            }
            Ok(batch
                .iter()
                .map(|d| if d == "doc_001" { -0.3_f32 } else { -8.5_f32 })
                .collect())
        })
        .unwrap();
        assert!(
            partial_flat[1] > partial_flat[2],
            "real negative logit {} must beat failed flat batch {}",
            partial_flat[1],
            partial_flat[2]
        );
    }

    #[test]
    fn evidence_fingerprint_keeps_yaml_preface_and_assistant_updates() {
        let yaml = "service: aurora_gateway\ncluster: east_primary\nuser: postgres\nport: 5432\n";
        let fp = evidence_fingerprint(yaml);
        assert!(
            fp.contains("aurora_gateway") || fp.contains("aurora"),
            "{fp:?}"
        );

        let jan = "USER: What is our current failover SLA and primary owner?\nASSISTANT: 300ms latency budget owned by Alice Martinez in Boston.";
        let jun = "USER: What is our current failover SLA and primary owner?\nASSISTANT: 50ms latency budget owned by Robert Chen in Seattle.";
        let sim = jaccard_similarity(&evidence_fingerprint(jan), &evidence_fingerprint(jun));
        assert!(sim < 0.55, "assistant update collapsed with sim={sim}");
    }

    #[test]
    fn first_date_parses_hyphenated_day_month_year_and_underscored_stems() {
        assert_eq!(first_date("date: 31-Mar-2025"), parse_date("2025-03-31"));
        assert_eq!(first_date("audit_31_Mar_2025"), parse_date("2025-03-31"));
        assert_eq!(first_date("v1-may-2025"), None);
    }

    #[test]
    fn matching_paragraphs_strips_day_word_date_annotations_on_fallback() {
        let lines = ["We will ship by Thursday morning."];
        let matched = matching_paragraphs(&lines, "ship by Thursday [2025-07-17]").unwrap();
        assert!(matched.contains("ship by Thursday morning"), "{matched}");
    }

    #[test]
    fn resolve_references_finds_ticket_beyond_200_alphabetical_docs() {
        let dir =
            std::env::temp_dir().join(format!("finch_cli_ticket_200_test_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let mut builder = SourceLexicalIndexBuilder::new();
        for i in 0..210 {
            let id = format!("aaa_doc_{i:03}");
            builder
                .add_source(IndexedSource {
                    source_id: &id,
                    title: "General notes",
                    metadata: "",
                    directory: "docs",
                    body: "The eng team tracked 100 metrics across services.",
                    date_ms: Some(1_000),
                    span_ids: vec![format!("s_{i}")],
                })
                .unwrap();
        }
        builder
            .add_source(IndexedSource {
                source_id: "zzz_jira/ENG-100",
                title: "ENG-100 Auth Token Rotation",
                metadata: "ticket: ENG-100",
                directory: "jira",
                body: "Auth token rotation ticket ENG-100 details.",
                date_ms: Some(2_000),
                span_ids: vec!["s_ticket".to_string()],
            })
            .unwrap();
        builder.write(&dir).unwrap();
        let index = SourceLexicalIndex::open(&dir).unwrap();
        let linked = resolve_references(
            &index,
            "zzz_note",
            "",
            "Follow up on ENG-100 before launch.",
            5,
            true,
        )
        .unwrap();
        assert_eq!(
            linked,
            vec![("zzz_jira/ENG-100".to_string(), "ENG-100".to_string())]
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn day_word_anchor_respects_timezone_offset_and_skips_updated_mismatch() {
        let dir =
            std::env::temp_dir().join(format!("finch_cli_anchor_tz_test_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let mut builder = SourceLexicalIndexBuilder::new();
        let sent_ms = parse_date("2025-07-16T21:30:00-05:00").unwrap();
        builder
            .add_source(IndexedSource {
                source_id: "email_tz",
                title: "Deploy",
                metadata: "sent: 2025-07-16T21:30:00-05:00",
                directory: "mail",
                body: "deployed today",
                date_ms: Some(sent_ms),
                span_ids: vec!["s_tz".to_string()],
            })
            .unwrap();
        let updated_ms = parse_date("2025-03-01").unwrap();
        builder
            .add_source(IndexedSource {
                source_id: "doc_edited",
                title: "Incident",
                metadata: "created_at: 2025-02-05\nlast_updated: 2025-03-01",
                directory: "docs",
                body: "incident started today",
                date_ms: Some(updated_ms),
                span_ids: vec!["s_ed".to_string()],
            })
            .unwrap();
        builder.write(&dir).unwrap();
        let index = SourceLexicalIndex::open(&dir).unwrap();

        let (ms, offset) = day_word_anchor_for_source(&index, "email_tz", None).unwrap();
        assert_eq!(offset, -300);
        assert_eq!(
            date_day_words_in_text("deployed today", ms, offset),
            "deployed today [2025-07-16]"
        );
        assert_eq!(day_word_anchor_for_source(&index, "doc_edited", None), None);
        let _ = std::fs::remove_dir_all(&dir);
    }
}
