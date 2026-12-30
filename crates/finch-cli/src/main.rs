//! `finch`: commands that let an agent search and read a store of documents from its shell.

mod ask;
mod commands;
mod consolidate;
mod context;
mod dates;
mod extract;
mod extract_cache;
mod facts;
mod ingest;
mod links;
#[cfg(test)]
mod tests;

use std::collections::{BTreeMap, BTreeSet};
use std::io::Write;
use std::path::PathBuf;
use std::process::{Command, Stdio};
use std::sync::OnceLock;

use finch_memory::{
    MemoryScope, MemoryStore, PostgresStore, SourceFilter, SourceLexicalIndex, SourceTexts,
    SpanQueryFilter, SpanQueryResult,
};
use finch_types::{Status, ZResult};

pub(crate) use commands::{
    best_line, check, clip, find, grep, list, show, similar, sort_by_date, RankedDocs,
};
pub(crate) use context::{
    context, excerpt_query_terms, fuse_source_rankings, source_heading, window_around_match,
};
use dates::parse_date_bound;
use ingest::add;
pub(crate) use links::{links, resolve_backlinks_and_shared};

const HELP: &str = "\
finch: search and read a store of documents.

  finch add DIR [--index-only | --sync] [--extract] [--extract-source PREFIX] [--extract-model M]
      Adds each text file under DIR as one document and writes the keyword index.
      --index-only writes only the index, for documents that the store holds.
      --sync updates only new or changed documents, erases removed ones, and skips
      Postgres and index writes when nothing changed.
      --extract (or --extract-source PREFIX / --extract-model M) extracts structured claims and
      corrections into finch-memory using --extract-model M when passed, FINCH_EXTRACT_COMMAND
      when set, or the built-in LLM extractor (FINCH_EXTRACT_MODEL / FINCH_ASK_MODEL) otherwise.
  finch ask \"QUESTION\" [--model M] [--synth-model M] [--effort E] [--steps N] [--verify] [--json]
      Answers QUESTION with an LLM agent that uses the commands below, and cites documents.
      The defaults are claude-opus-5-5, medium effort, and 20 steps. --verify runs a second
      independent alternate-phrasing search and evidence-grounded synthesis on hard questions;
      --synth-model overrides the model used only for that final synthesis call.
  finch prompt
      Prints the system instructions that finch ask gives the agent.
  finch context \"QUESTION\" [--alt \"QUERY\"]... [--exclude ID]... [--source DIR] [--after YYYY-MM-DD]
                [--before YYYY-MM-DD] [--sort date|oldest] [--sources N] [--pool N] [--chars N]
      Prints the best passages of the documents that match QUESTION. Read it first.
      Repeat --alt to fuse alternate query phrasings into the candidate pool before reranking.
      Repeat --exclude to omit already-checked document IDs before pooling and reranking.
      With a rerank command, it reranks the best N documents (default 120) first.
  finch find \"QUERY\" [--exclude ID]... [--source DIR] [--after YYYY-MM-DD] [--before YYYY-MM-DD]
             [--sort date|oldest] [--limit N] [--offset N] [--exact | --semantic]
      Lists the documents that match QUERY: id, date, folder, title, best line.
      It ranks by keywords and by meaning. --exact uses keywords only; --semantic uses meaning only.
  finch extract [DIR] [--source DIR] [--after YYYY-MM-DD] [--before YYYY-MM-DD]
                [--model M] [--workers N] [--limit N] [--force]
      Extracts structured claims and corrections into finch-memory from already-ingested documents
      in parallel waves, skipping documents already extracted unless --force is passed.
  finch consolidate [DIR] [--source DIR] [--after YYYY-MM-DD] [--before YYYY-MM-DD]
                    [--group day|week|month] [--model M] [--workers N] [--extract] [--force]
      Consolidates fine-grained documents into chronological parent rollup summaries under rollups/
      (updating Postgres and the keyword index incrementally). With --extract, also extracts
      structured facts and corrections from each rollup into finch-memory.
  finch list [DIR] [--after YYYY-MM-DD] [--before YYYY-MM-DD] [--sort date|oldest]
             [--snippets | --timeline [--group day|week|month]] [--limit N] [--offset N]
      Lists folders with document counts, or documents inside DIR. --snippets adds a first-line
      preview; --timeline scans documents chronologically with stored summaries from the index
      (add --group day|week|month to aggregate long timelines into dated buckets).
  finch show ID [ID2 ...] [--grep TERM] [--lines A-B]
      Prints one or more documents with metadata in one batch. --grep prints only matching paragraphs.
  finch links ID [--limit N]
      Lists outbound references, incoming backlinks and shared metadata/entity links, and small-folder siblings.
  finch similar ID [--limit N]
      Lists documents similar by rare words and by meaning: other versions, events or customers.
  finch grep REGEX [--source DIR] [--after YYYY-MM-DD] [--before YYYY-MM-DD] [--limit N] [--offset N] [--count]
      Finds exact text in matching documents (or every document in DIR when small).
      --count prints only the matching document count, total matching lines, and full folder breakdown.
  finch check ID \"TEXT\"
      Prints the lines of ID that contain TEXT, or the closest lines.
  finch remember --subject S --predicate P VALUE [--source ID] [--date YYYY-MM-DD] [--multi]
      Stores a durable fact in finch-memory (superseding prior scalar values, or adding a set member with --multi).
  finch resolve --subject S --predicate P (--replace VALUE | --retract | --stale | --forget) [--reason TEXT] [--date YYYY-MM-DD]
      Records a correction against a stored fact slot and updates projected state.
  finch facts [QUERY] [--subject S] [--predicate P] [--value V] [--after YYYY-MM-DD]
              [--before YYYY-MM-DD] [--at YYYY-MM-DD] [--sort date|oldest] [--active] [--history] [--limit N]
      Lists, searches, or aggregates resolved facts from finch-memory across subjects, predicates,
      values, and dates, with current status and optional version history.
  Put -- before text that starts with --, as in finch grep -- \"--force\".

Settings:
  FINCH_POSTGRES_URL   Postgres server with pgvector. Needed for commands that read or write Postgres.
  FINCH_STORE          Store name, a Postgres schema. The default is finch_documents.
  FINCH_INDEX          Directory of the keyword index. The default is ./finch-index.
  FINCH_SPACE          Memory space of the documents. The default is memory.
  FINCH_EMBED_COMMAND  Shell command that embeds text. It reads a JSON array of strings,
                       receives FINCH_EMBED_KIND=query or document, and writes a JSON array
                       of vectors. Without it, add stores text without vectors and searches
                       use keywords only.
  ANTHROPIC_API_KEY    Claude API key for finch ask and built-in --extract.
                       FINCH_ASK_MODEL / FINCH_SYNTH_MODEL / FINCH_EXTRACT_MODEL set models.
  GEMINI_API_KEY       Gemini API key when --model, --synth-model, or --extract-model starts with gemini-.
                       Set FINCH_GEMINI_VERTEX=1 (or FINCH_VERTEX_PROJECT / FINCH_VERTEX_LOCATION)
                       to route gemini- models through Vertex AI (prefers authorized_user ADC from
                       gcloud auth application-default login, falling back to GEMINI_API_KEY).
  FIREWORKS_API_KEY    Fireworks API key for accounts/fireworks/... models (or set OPENAI_API_KEY
                       and FINCH_OPENAI_BASE_URL for any OpenAI-compatible chat completions API).
  FINCH_RERANK_COMMAND Shell command that scores documents for context. It reads
                       {\"query\": Q, \"documents\": [...]} and writes a JSON array of scores.
                       Large pools may run concurrently in batches of up to 60 documents.
  FINCH_RERANK_URL     Optional HTTP endpoint used for reranking when FINCH_RERANK_COMMAND is unset
                       (or pass an http:// or https:// URL in FINCH_RERANK_COMMAND). Receives POST
                       {\"query\": Q, \"documents\": [...]} and parses a score array, {\"scores\": [...]},
                       or {\"results\": [{\"index\": i, \"relevance_score\": s}]}. Optional bearer
                       token via FINCH_RERANK_API_KEY.
  FINCH_EXPAND_COMMAND Optional shell command that expands a query into alternate phrasings for
                       context. It reads {\"query\": Q} and writes a JSON array of strings.
  FINCH_EXTRACT_COMMAND Optional shell command used by finch add --extract (overridden by
                       --extract-model). It reads one document JSON object (with spans and relevant
                       existing_slots) and writes {\"claims\": [...], \"corrections\": [...]}. When
                       unset, --extract uses the built-in LLM extractor (FINCH_EXTRACT_MODEL /
                       FINCH_ASK_MODEL).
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
const TIMELINE_LIMIT: usize = 100;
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
    let settings = Settings::from_env();
    match command.as_str() {
        "add" => add(&settings, &options),
        "extract" => consolidate::extract_store(&settings, &options),
        "consolidate" => consolidate::consolidate(&settings, &options),
        "ask" => ask::ask(&Memory::open(settings)?, &options),
        "context" => context(&Memory::open(settings)?, &options),
        "find" => find(&Memory::open(settings)?, &options),
        "list" => list(&Memory::open(settings)?, &options),
        "show" => show(&Memory::open(settings)?, &options),
        "links" => links(&Memory::open(settings)?, &options),
        "similar" => similar(&Memory::open(settings)?, &options),
        "grep" => grep(&Memory::open(settings)?, &options),
        "check" => check(&Memory::open(settings)?, &options),
        "remember" => facts::remember(&settings, &options),
        "resolve" => facts::resolve(&settings, &options),
        "facts" => facts::facts(&settings, &options),
        _ => Ok(HELP.to_string()),
    }
}

/// Positional words and `--name value` flags; `--exact`, `--index-only`, and `--json` take no value.
struct Options {
    words: Vec<String>,
    flags: BTreeMap<String, Vec<String>>,
}

impl Options {
    fn parse(args: &[String]) -> ZResult<Self> {
        let mut words = Vec::new();
        let mut flags = BTreeMap::<String, Vec<String>>::new();
        let mut args = args.iter();
        while let Some(arg) = args.next() {
            if arg == "--" {
                words.extend(args.cloned());
                break;
            }
            let Some(name) = arg.strip_prefix("--") else {
                words.push(arg.clone());
                continue;
            };
            let value = match name {
                "exact" | "semantic" | "index-only" | "sync" | "extract" | "json" | "verify"
                | "snippets" | "timeline" | "count" | "multi" | "retract" | "stale" | "forget"
                | "history" | "active" | "force" => String::new(),
                _ => args
                    .next()
                    .cloned()
                    .ok_or_else(|| Status::invalid_argument(format!("--{name} needs a value")))?,
            };
            flags.entry(name.to_string()).or_default().push(value);
        }
        Ok(Self { words, flags })
    }

    fn text(&self) -> String {
        self.words.join(" ")
    }

    fn flag(&self, name: &str) -> Option<&str> {
        self.flags
            .get(name)
            .and_then(|values| values.last())
            .map(String::as_str)
    }

    fn flag_values(&self, name: &str) -> &[String] {
        self.flags.get(name).map_or(&[], Vec::as_slice)
    }

    fn excluded_ids(&self) -> BTreeSet<String> {
        self.flag_values("exclude")
            .iter()
            .map(|id| id.trim())
            .filter(|id| !id.is_empty())
            .map(str::to_string)
            .collect()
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
    extract_command: Option<String>,
    consolidate_command: Option<String>,
}

#[derive(Clone, Copy, Eq, PartialEq)]
pub(crate) enum EmbedKind {
    Query,
    Document,
}

impl Settings {
    fn from_env() -> Self {
        let var = |name: &str| std::env::var(name).ok().filter(|value| !value.is_empty());
        Self {
            store: PostgresStore::new(
                var("FINCH_POSTGRES_URL").unwrap_or_default(),
                var("FINCH_STORE").unwrap_or_else(|| "finch_documents".to_string()),
            ),
            index_dir: PathBuf::from(var("FINCH_INDEX").unwrap_or_else(|| "finch-index".into())),
            scope: MemoryScope::new(var("FINCH_SPACE").unwrap_or_else(|| "memory".to_string())),
            embed_command: var("FINCH_EMBED_COMMAND"),
            rerank_command: var("FINCH_RERANK_COMMAND").or_else(|| var("FINCH_RERANK_URL")),
            expand_command: var("FINCH_EXPAND_COMMAND"),
            extract_command: var("FINCH_EXTRACT_COMMAND"),
            consolidate_command: var("FINCH_CONSOLIDATE_COMMAND"),
        }
    }

    pub(crate) fn postgres_store(&self) -> ZResult<&PostgresStore> {
        if self.store.url.is_empty() {
            return Err(Status::invalid_argument("set FINCH_POSTGRES_URL"));
        }
        Ok(&self.store)
    }

    /// Embeddings of `texts`, one per text, from `FINCH_EMBED_COMMAND`.
    fn embed(&self, texts: &[String], kind: EmbedKind) -> ZResult<Vec<Vec<f32>>> {
        let command = self
            .embed_command
            .as_deref()
            .ok_or_else(|| Status::invalid_argument("set FINCH_EMBED_COMMAND"))?;
        let kind_str = match kind {
            EmbedKind::Query => "query",
            EmbedKind::Document => "document",
        };
        let vectors: Vec<Vec<f32>> = json_command(
            "embed",
            command,
            &serde_json::json!(texts),
            &[("FINCH_EMBED_KIND", kind_str)],
        )?;
        if vectors.len() != texts.len() {
            return Err(Status::invalid_argument(format!(
                "embed command wrote {} vectors for {} texts",
                vectors.len(),
                texts.len()
            )));
        }
        Ok(vectors)
    }

    /// Scores of `documents` for `query`, one per document, from `FINCH_RERANK_COMMAND` or `FINCH_RERANK_URL`.
    fn rerank(&self, command: &str, query: &str, documents: &[String]) -> ZResult<Vec<f32>> {
        let input = serde_json::json!({ "query": query, "documents": documents });
        let value: serde_json::Value = if command.starts_with("http://")
            || command.starts_with("https://")
        {
            let body = serde_json::to_string(&input)
                .map_err(|err| Status::internal(format!("rerank encode failed: {err}")))?;
            let mut req = ask::providers::http_agent()
                .post(command)
                .timeout(std::time::Duration::from_secs(180))
                .set("Content-Type", "application/json");
            if let Some(key) = ask::providers::env_nonempty("FINCH_RERANK_API_KEY") {
                req = req.set("Authorization", &format!("Bearer {key}"));
            }
            let text = req
                .send_string(&body)
                .map_err(|err| Status::internal(format!("rerank request failed: {err}")))?
                .into_string()
                .map_err(|err| Status::internal(format!("rerank read failed: {err}")))?;
            serde_json::from_str(&text)
                .map_err(|err| Status::invalid_argument(format!("rerank invalid JSON: {err}")))?
        } else {
            json_command("rerank", command, &input, &[])?
        };
        parse_rerank_scores(&value, documents.len())
    }

    /// Alternate query phrasings for `query` from `FINCH_EXPAND_COMMAND`.
    fn expand(&self, command: &str, query: &str) -> ZResult<Vec<String>> {
        let input = serde_json::json!({ "query": query });
        let queries: Vec<String> = json_command("expand", command, &input, &[])?;
        Ok(queries
            .into_iter()
            .map(|q| q.trim().to_string())
            .filter(|q| !q.is_empty())
            .take(3)
            .collect())
    }
}

pub(crate) fn parse_rerank_scores(value: &serde_json::Value, expected: usize) -> ZResult<Vec<f32>> {
    let from_array = |arr: &[serde_json::Value]| -> ZResult<Vec<f32>> {
        if arr.len() != expected {
            return Err(Status::invalid_argument(format!(
                "rerank wrote {} scores for {expected} documents",
                arr.len()
            )));
        }
        arr.iter()
            .map(|v| {
                v.as_f64()
                    .map(|n| n as f32)
                    .ok_or_else(|| Status::invalid_argument("rerank score is not a number"))
            })
            .collect()
    };
    if let Some(arr) = value.as_array() {
        return from_array(arr);
    }
    if let Some(arr) = value.get("scores").and_then(serde_json::Value::as_array) {
        return from_array(arr);
    }
    if let Some(results) = value.get("results").and_then(serde_json::Value::as_array) {
        let mut out = vec![f32::NAN; expected];
        for item in results {
            let idx = item
                .get("index")
                .and_then(serde_json::Value::as_u64)
                .ok_or_else(|| Status::invalid_argument("rerank result missing index"))?
                as usize;
            let score = item
                .get("relevance_score")
                .or_else(|| item.get("score"))
                .and_then(serde_json::Value::as_f64)
                .ok_or_else(|| Status::invalid_argument("rerank result missing score"))?
                as f32;
            if idx < expected {
                out[idx] = score;
            }
        }
        if out.iter().any(|v| v.is_nan()) {
            return Err(Status::invalid_argument(format!(
                "rerank results missed one or more indices out of {expected}"
            )));
        }
        return Ok(out);
    }
    Err(Status::invalid_argument(
        "rerank response must be a JSON array of scores, {\"scores\": [...]}, or {\"results\": [...]}",
    ))
}

/// Runs the shell command `command`, writes `input` as JSON to it, and parses the JSON it writes.
pub(crate) fn json_command<T: serde::de::DeserializeOwned>(
    name: &str,
    command: &str,
    input: &serde_json::Value,
    extra_env: &[(&str, &str)],
) -> ZResult<T> {
    let mut cmd = Command::new("sh");
    cmd.args(["-c", command])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped());
    for (key, value) in extra_env {
        cmd.env(key, value);
    }
    let mut child = cmd.spawn().map_err(Status::from)?;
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

/// An open keyword index with a lazily opened Postgres store.
struct Memory {
    settings: Settings,
    store: OnceLock<MemoryStore>,
    index: SourceLexicalIndex,
}

impl Memory {
    fn open(settings: Settings) -> ZResult<Self> {
        let index = SourceLexicalIndex::open(&settings.index_dir).map_err(|error| {
            Status::invalid_argument(format!(
                "no keyword index in {}: {}; run finch add",
                settings.index_dir.display(),
                error.message()
            ))
        })?;
        Ok(Self {
            settings,
            store: OnceLock::new(),
            index,
        })
    }

    pub(crate) fn store(&self) -> ZResult<&MemoryStore> {
        if let Some(store) = self.store.get() {
            return Ok(store);
        }
        let opened = MemoryStore::open(self.settings.postgres_store()?)?;
        Ok(self.store.get_or_init(|| opened))
    }

    /// Hydrates all requested source texts and completeness metadata within one store snapshot.
    fn source_texts(&self, ids: &[String]) -> ZResult<SourceTexts> {
        self.store()?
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
        let mut allowed_sources: Option<Vec<String>> = None;
        if filter.directory_prefix.is_some() {
            let matched = self.index.sources_matching(filter);
            if matched.is_empty() {
                return Ok(SpanQueryResult::default());
            }
            if matched.len() < FILTERED_CANDIDATES {
                allowed_sources = Some(matched.into_iter().map(|(id, _)| id.to_string()).collect());
            }
        }
        let span_filter =
            (allowed_sources.is_some() || filter.after_ms.is_some() || filter.before_ms.is_some())
                .then_some(SpanQueryFilter {
                    source_ids: allowed_sources.as_deref(),
                    after_ms: filter.after_ms,
                    before_ms: filter.before_ms,
                });
        self.store()?
            .query_spans(&self.settings.scope, embedding, limit, None, span_filter)
    }

    /// The `k` best documents for `query` matching `filter` and whether retrieval hit a cap.
    fn ranked(
        &self,
        query: &str,
        k: usize,
        mode: RankMode,
        filter: SourceFilter<'_>,
        excluded: &BTreeSet<String>,
    ) -> ZResult<RankedDocs> {
        let scan_limit = k.saturating_add(excluded.len()).max(1_000);
        let lexical_ids: Vec<String> = if mode == RankMode::Semantic {
            Vec::new()
        } else {
            self.index
                .search(query, scan_limit, 1.0, filter)?
                .into_iter()
                .map(|hit| hit.source_id)
                .filter(|id| !excluded.contains(id))
                .collect()
        };
        let (dense_hits, dense_truncated) = match (&self.settings.embed_command, mode) {
            (None, RankMode::Semantic) => {
                return Err(Status::invalid_argument(
                    "set FINCH_EMBED_COMMAND to use --semantic",
                ));
            }
            (Some(_), RankMode::Hybrid | RankMode::Semantic) => {
                match self
                    .settings
                    .embed(&[query.to_string()], EmbedKind::Query)?
                    .pop()
                {
                    Some(vec) => {
                        let res = self.query_dense_spans(vec, scan_limit, filter)?;
                        (res.hits, res.truncated)
                    }
                    None => (Vec::new(), false),
                }
            }
            _ => (Vec::new(), false),
        };
        let lexical_truncated = lexical_ids.len() + excluded.len() >= scan_limit;
        let dense_ids: Vec<String> = context::filtered_dense_ids(self, &dense_hits, filter)
            .into_iter()
            .filter(|id| !excluded.contains(id))
            .collect();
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
                fuse_source_rankings(&[&dense_ids, &lexical_ids], k)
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
            let line = texts
                .get(id)
                .map_or("", |text| best_line(text, terms, Some(&self.index)));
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
