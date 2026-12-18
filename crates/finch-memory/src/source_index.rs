//! Persistent source-level lexical index with a source-to-span registry.
//!
//! Retrieval over large imported corpora needs two capabilities the span
//! vector index alone cannot provide: exact lexical matching of entities,
//! identifiers, and phrases at whole-source granularity, and an indexed
//! lookup from a source to its ordered spans so retrieved chunks can be
//! hydrated into complete parent evidence without scanning the store.
//!
//! The index stores no source text and no vectors: postings hold term
//! statistics keyed by the term itself, and the registry holds span
//! identifiers. Span text is hydrated from the memory store at query time.

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::fs::{self, File};
use std::io::{BufRead, BufReader, BufWriter, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::{Mutex, OnceLock};

use finch_types::{Status, ZResult};
use serde::{Deserialize, Serialize};

use crate::retrieval::lexical_terms;

mod sidecar;

use self::sidecar::{
    hash_file, SourceMeta, SourceTable, SourceTableBuilder, SourcesHasher, SOURCES_INDEX_FILE,
};

/// Format name that the manifest of a source lexical index must hold.
pub const SOURCE_LEXICAL_INDEX_FORMAT: &str = "finch-source-lexical-index-v5";

const MANIFEST_FILE: &str = "manifest.json";
const SOURCES_FILE: &str = "sources.jsonl";
const TERMS_FILE: &str = "terms.bin";
const POSTINGS_FILE: &str = "postings.bin";

// offset u64, posting count u32, term length u32; the term bytes follow.
const TERM_RECORD_HEADER_BYTES: usize = 8 + 4 + 4;
const POSTING_RECORD_BYTES: usize = 4 + 2;

const BM25_K1: f32 = 1.2;
const BM25_B: f32 = 0.75;

#[derive(Debug, Serialize, Deserialize)]
struct SourceLexicalManifest {
    format: String,
    source_count: usize,
    span_count: usize,
    total_doc_len: u64,
    term_count: usize,
    posting_count: u64,
}

#[derive(Debug, Serialize, Deserialize)]
struct SourceRow {
    id: String,
    #[serde(rename = "dir")]
    directory: String,
    len: u32,
    spans: Vec<String>,
    #[serde(default, skip_serializing_if = "String::is_empty")]
    title: String,
    #[serde(default, skip_serializing_if = "String::is_empty")]
    metadata: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    date_ms: Option<i64>,
    #[serde(default, skip_serializing_if = "String::is_empty")]
    summary: String,
}

/// One source document to add to a lexical index.
pub struct IndexedSource<'a> {
    /// Id of the source.
    pub source_id: &'a str,
    /// Title of the source. Its words count in the BM25 score like body words.
    pub title: &'a str,
    /// Optional metadata lines (such as `status: published`). Indexed for BM25 alongside title/body.
    pub metadata: &'a str,
    /// Directory the source belongs to, such as a folder or a channel.
    pub directory: &'a str,
    /// Full text of the source.
    pub body: &'a str,
    /// Time the source was written, in Unix ms. `None` means unknown.
    pub date_ms: Option<i64>,
    /// Compact single-line summary or dated event digest for timeline scans.
    pub summary: &'a str,
    /// Ids of the source's spans, in text order.
    pub span_ids: Vec<String>,
}

/// What a lexical index records about one source.
#[derive(Debug, Clone, Copy)]
pub struct IndexedSourceInfo<'a> {
    /// Directory of the source.
    pub directory: &'a str,
    /// Title of the source. Empty means no title.
    pub title: &'a str,
    /// Metadata lines of the source. Empty means no metadata.
    pub metadata: &'a str,
    /// Time the source was written, in Unix ms. `None` means unknown.
    pub date_ms: Option<i64>,
    /// Compact single-line summary or dated event digest. Empty means none stored.
    pub summary: &'a str,
}

/// Optional directory and date bounds for source index queries and listings.
#[derive(Debug, Clone, Copy, Default)]
pub struct SourceFilter<'a> {
    /// Only sources in this directory or any subdirectory beneath it.
    pub directory_prefix: Option<&'a str>,
    /// Only sources dated on or after this Unix ms timestamp.
    pub after_ms: Option<i64>,
    /// Only sources dated on or before this Unix ms timestamp.
    pub before_ms: Option<i64>,
}

impl SourceFilter<'_> {
    /// Returns true when `directory` and `date_ms` satisfy all configured bounds.
    pub fn matches(&self, directory: &str, date_ms: Option<i64>) -> bool {
        if let Some(prefix) = self
            .directory_prefix
            .map(|p| p.trim_end_matches('/'))
            .filter(|p| !p.is_empty())
        {
            let inside = directory == prefix
                || directory
                    .strip_prefix(prefix)
                    .is_some_and(|rest| rest.starts_with('/'));
            if !inside {
                return false;
            }
        }
        if self.after_ms.is_none() && self.before_ms.is_none() {
            return true;
        }
        date_ms.is_some_and(|date| {
            self.after_ms.is_none_or(|after| date >= after)
                && self.before_ms.is_none_or(|before| date <= before)
        })
    }
}

/// A source that a lexical index search returned, with its BM25 score.
#[derive(Debug, Clone)]
pub struct SourceLexicalHit {
    /// Id of the source that matched.
    pub source_id: String,
    /// BM25 score. A higher score ranks first.
    pub score: f32,
}

#[derive(Clone, Copy)]
struct TermEntry {
    offset: u64,
    count: u32,
}

/// Builder that accumulates one entry per source and writes the on-disk index.
#[derive(Default)]
pub struct SourceLexicalIndexBuilder {
    sources: Vec<SourceRow>,
    postings: HashMap<String, Vec<(u32, u16)>>,
    total_doc_len: u64,
    span_count: usize,
}

impl SourceLexicalIndexBuilder {
    /// Returns an empty builder.
    pub fn new() -> Self {
        Self::default()
    }

    /// Add one source document.
    pub fn add_source(&mut self, source: IndexedSource<'_>) -> ZResult<()> {
        let IndexedSource {
            source_id,
            title,
            metadata,
            directory,
            body,
            date_ms,
            summary,
            span_ids,
        } = source;
        let ordinal = u32::try_from(self.sources.len()).map_err(|_| {
            Status::invalid_argument("source lexical index supports at most 2^32 sources")
        })?;
        let mut term_freq = BTreeMap::<String, u32>::new();
        let mut doc_len = 0u32;
        for term in lexical_terms(title)
            .into_iter()
            .chain(lexical_terms(metadata))
            .chain(lexical_terms(body))
        {
            doc_len = doc_len.saturating_add(1);
            *term_freq.entry(term).or_insert(0) += 1;
        }
        for (term, tf) in term_freq {
            self.postings
                .entry(term)
                .or_default()
                .push((ordinal, u16::try_from(tf).unwrap_or(u16::MAX)));
        }
        self.total_doc_len += u64::from(doc_len);
        self.span_count += span_ids.len();
        self.sources.push(SourceRow {
            id: source_id.to_string(),
            directory: directory.to_string(),
            len: doc_len,
            spans: span_ids,
            title: title.to_string(),
            metadata: metadata.to_string(),
            date_ms,
            summary: summary.to_string(),
        });
        Ok(())
    }

    /// Returns the number of sources added.
    pub fn source_count(&self) -> usize {
        self.sources.len()
    }

    /// Writes the index directory. An index that the directory holds is replaced. A directory
    /// that holds other files is an error.
    pub fn write(self, dir: &Path) -> ZResult<()> {
        if self.sources.is_empty() {
            return Err(Status::invalid_argument(
                "source lexical index requires at least one source",
            ));
        }
        SourceLexicalIndex::check_replaceable(dir)?;
        let staging = staging_dir(dir)?;
        let _ = fs::remove_dir_all(&staging);
        fs::create_dir_all(&staging).map_err(Status::from)?;

        write_sources_files(&staging, &self.sources)?;

        let mut terms = self.postings.into_iter().collect::<Vec<_>>();
        terms.sort_unstable_by(|a, b| a.0.cmp(&b.0));
        let mut terms_writer =
            BufWriter::new(File::create(staging.join(TERMS_FILE)).map_err(Status::from)?);
        let mut postings_writer =
            BufWriter::new(File::create(staging.join(POSTINGS_FILE)).map_err(Status::from)?);
        let mut offset = 0u64;
        let mut posting_count = 0u64;
        let term_count = terms.len();
        for (term, mut postings) in terms {
            postings.sort_by_key(|(ordinal, _)| *ordinal);
            let term_len = u32::try_from(term.len())
                .map_err(|_| Status::invalid_argument("source lexical term is too long"))?;
            terms_writer
                .write_all(&offset.to_le_bytes())
                .map_err(Status::from)?;
            terms_writer
                .write_all(&(postings.len() as u32).to_le_bytes())
                .map_err(Status::from)?;
            terms_writer
                .write_all(&term_len.to_le_bytes())
                .map_err(Status::from)?;
            terms_writer
                .write_all(term.as_bytes())
                .map_err(Status::from)?;
            for (ordinal, tf) in &postings {
                postings_writer
                    .write_all(&ordinal.to_le_bytes())
                    .map_err(Status::from)?;
                postings_writer
                    .write_all(&tf.to_le_bytes())
                    .map_err(Status::from)?;
            }
            posting_count += postings.len() as u64;
            offset += (postings.len() * POSTING_RECORD_BYTES) as u64;
        }
        terms_writer.flush().map_err(Status::from)?;
        postings_writer.flush().map_err(Status::from)?;

        let manifest = SourceLexicalManifest {
            format: SOURCE_LEXICAL_INDEX_FORMAT.to_string(),
            source_count: self.sources.len(),
            span_count: self.span_count,
            total_doc_len: self.total_doc_len,
            term_count,
            posting_count,
        };
        let manifest_file = File::create(staging.join(MANIFEST_FILE)).map_err(Status::from)?;
        serde_json::to_writer_pretty(BufWriter::new(manifest_file), &manifest)
            .map_err(|error| Status::internal(error.to_string()))?;

        let _ = fs::remove_dir_all(dir);
        fs::rename(&staging, dir).map_err(Status::from)
    }
}

fn write_sources_files(staging: &Path, sources: &[SourceRow]) -> ZResult<()> {
    let mut sources_writer =
        BufWriter::new(File::create(staging.join(SOURCES_FILE)).map_err(Status::from)?);
    let mut table_builder = SourceTableBuilder::with_capacity(sources.len());
    let mut hasher = SourcesHasher::new();
    let mut line_buf = Vec::new();
    let mut offset = 0u64;
    for row in sources {
        line_buf.clear();
        serde_json::to_writer(&mut line_buf, row)
            .map_err(|error| Status::internal(error.to_string()))?;
        let line_len = u32::try_from(line_buf.len())
            .map_err(|_| Status::invalid_argument("source lexical row is too large"))?;
        sources_writer.write_all(&line_buf).map_err(Status::from)?;
        sources_writer.write_all(b"\n").map_err(Status::from)?;
        hasher.update(&line_buf);
        hasher.update(b"\n");
        table_builder.push(
            &row.id,
            &row.directory,
            offset,
            line_len,
            row.len,
            row.date_ms,
        )?;
        offset += line_buf.len() as u64 + 1;
    }
    sources_writer.flush().map_err(Status::from)?;
    let table = table_builder.finish(offset, hasher.finish())?;
    table.write_to_path(&staging.join(SOURCES_INDEX_FILE))
}

fn staging_dir(dir: &Path) -> ZResult<PathBuf> {
    let name = dir.file_name().ok_or_else(|| {
        Status::invalid_argument("source lexical index path has no directory name")
    })?;
    let mut staged = name.to_os_string();
    staged.push(".staging");
    Ok(dir.with_file_name(staged))
}

struct SourceDetail {
    title: String,
    metadata: String,
    summary: String,
    spans: Vec<String>,
}

impl SourceDetail {
    fn from_row(row: SourceRow) -> Self {
        Self {
            title: row.title,
            metadata: row.metadata,
            summary: row.summary,
            spans: row.spans,
        }
    }
}

/// Read handle over a written source lexical index.
pub struct SourceLexicalIndex {
    directories: Vec<String>,
    dir_counts: Vec<u32>,
    id_blob: String,
    metas: Vec<SourceMeta>,
    sorted_by_id: Vec<u32>,
    details: Vec<OnceLock<Box<SourceDetail>>>,
    sources_file: Option<Mutex<File>>,
    terms_path: PathBuf,
    term_count: usize,
    terms: OnceLock<HashMap<String, TermEntry>>,
    vocab: OnceLock<Vec<String>>,
    postings: Mutex<File>,
    total_doc_len: u64,
}

impl SourceLexicalIndex {
    /// Fails when `dir` holds files that are not a source lexical index, because a write of the
    /// index deletes the content of `dir`.
    pub fn check_replaceable(dir: &Path) -> ZResult<()> {
        let Ok(mut entries) = fs::read_dir(dir) else {
            return Ok(());
        };
        let holds_index = File::open(dir.join(MANIFEST_FILE))
            .ok()
            .and_then(|file| {
                serde_json::from_reader::<_, serde_json::Value>(BufReader::new(file)).ok()
            })
            .and_then(|manifest| manifest["format"].as_str().map(str::to_string))
            .is_some_and(|format| format.starts_with("finch-source-lexical-index-"));
        if holds_index || entries.next().is_none() {
            return Ok(());
        }
        Err(Status::invalid_argument(format!(
            "{} holds files that are not a keyword index; name an empty or a new directory",
            dir.display()
        )))
    }

    /// Opens the index in `dir`. Fails when the format does not match.
    pub fn open(dir: &Path) -> ZResult<Self> {
        let manifest: SourceLexicalManifest = serde_json::from_reader(BufReader::new(
            File::open(dir.join(MANIFEST_FILE)).map_err(Status::from)?,
        ))
        .map_err(|error| Status::invalid_argument(error.to_string()))?;
        if manifest.format != SOURCE_LEXICAL_INDEX_FORMAT {
            return Err(Status::invalid_argument(format!(
                "unsupported source lexical index format {}",
                manifest.format
            )));
        }

        let sources_path = dir.join(SOURCES_FILE);
        let sidecar_path = dir.join(SOURCES_INDEX_FILE);
        let loaded = if sidecar_path.exists() {
            let mut file = File::open(&sources_path).map_err(Status::from)?;
            let sources_len = file.metadata().map_err(Status::from)?.len();
            let sources_checksum = hash_file(&mut file)?;
            SourceTable::read_from_path(
                &sidecar_path,
                manifest.source_count,
                sources_len,
                sources_checksum,
            )?
            .map(|table| {
                let details = (0..table.metas.len()).map(|_| OnceLock::new()).collect();
                (table, details, Some(Mutex::new(file)))
            })
        } else {
            None
        };
        let (table, details, sources_file) = match loaded {
            Some(parts) => parts,
            None => {
                let (table, details) =
                    open_sources_from_jsonl(&sources_path, manifest.source_count)?;
                table.try_write_atomic(dir);
                (table, details, None)
            }
        };

        let terms_path = dir.join(TERMS_FILE);
        File::open(&terms_path).map_err(Status::from)?;
        let postings = File::open(dir.join(POSTINGS_FILE)).map_err(Status::from)?;
        Ok(Self {
            directories: table.directories,
            dir_counts: table.dir_counts,
            id_blob: table.id_blob,
            metas: table.metas,
            sorted_by_id: table.sorted_by_id,
            details,
            sources_file,
            terms_path,
            term_count: manifest.term_count,
            terms: OnceLock::new(),
            vocab: OnceLock::new(),
            postings: Mutex::new(postings),
            total_doc_len: manifest.total_doc_len,
        })
    }

    fn id_at(&self, ordinal: usize) -> &str {
        self.metas[ordinal].id(&self.id_blob)
    }

    fn dir_at(&self, dir_id: u32) -> &str {
        &self.directories[dir_id as usize]
    }

    fn ordinal_of(&self, source_id: &str) -> Option<usize> {
        let idx = self
            .sorted_by_id
            .partition_point(|&ord| self.id_at(ord as usize) < source_id);
        let ord = *self.sorted_by_id.get(idx)? as usize;
        (self.id_at(ord) == source_id).then_some(ord)
    }

    fn load_detail(&self, ordinal: usize) -> Option<&SourceDetail> {
        let slot = self.details.get(ordinal)?;
        if let Some(detail) = slot.get() {
            return Some(detail);
        }
        let meta = self.metas.get(ordinal)?;
        let file_mutex = self.sources_file.as_ref()?;
        let mut bytes = vec![0u8; meta.line_len as usize];
        {
            let mut file = file_mutex.lock().ok()?;
            file.seek(SeekFrom::Start(meta.line_offset)).ok()?;
            file.read_exact(&mut bytes).ok()?;
        }
        let row: SourceRow = serde_json::from_slice(&bytes).ok()?;
        let detail = SourceDetail::from_row(row);
        Some(slot.get_or_init(|| Box::new(detail)))
    }

    fn load_terms(&self) -> ZResult<&HashMap<String, TermEntry>> {
        if let Some(terms) = self.terms.get() {
            return Ok(terms);
        }
        let mut terms = HashMap::with_capacity(self.term_count);
        read_terms_file(&self.terms_path, |term, entry| {
            terms.insert(term, entry);
        })?;
        Ok(self.terms.get_or_init(|| terms))
    }

    fn load_vocab(&self) -> ZResult<&[String]> {
        if let Some(vocab) = self.vocab.get() {
            return Ok(vocab);
        }
        let mut vocab = Vec::with_capacity(self.term_count);
        read_terms_file(&self.terms_path, |term, _| {
            vocab.push(term);
        })?;
        if !vocab.is_sorted() {
            vocab.sort_unstable();
        }
        Ok(self.vocab.get_or_init(|| vocab))
    }

    /// Returns the number of indexed sources.
    pub fn source_count(&self) -> usize {
        self.metas.len()
    }

    /// Returns true when `source_id` is present in the index.
    pub fn contains_source(&self, source_id: &str) -> bool {
        self.ordinal_of(source_id).is_some()
    }

    /// Time the source was written, in Unix ms, if the source is indexed and dated.
    pub fn source_date_ms(&self, source_id: &str) -> Option<i64> {
        self.metas[self.ordinal_of(source_id)?].date_ms
    }

    /// Returns true when `source_id` is indexed and satisfies `filter`.
    pub fn source_matches(&self, source_id: &str, filter: SourceFilter<'_>) -> bool {
        self.ordinal_of(source_id).is_some_and(|ordinal| {
            let meta = &self.metas[ordinal];
            filter.matches(self.dir_at(meta.dir_id), meta.date_ms)
        })
    }

    /// Ordered span ids for one source, if the source is indexed.
    pub fn span_ids_for_source(&self, source_id: &str) -> Option<&[String]> {
        let ordinal = self.ordinal_of(source_id)?;
        Some(&self.load_detail(ordinal)?.spans)
    }

    /// Directory recorded for one source, if the source is indexed.
    pub fn directory_of(&self, source_id: &str) -> Option<&str> {
        let ordinal = self.ordinal_of(source_id)?;
        Some(self.dir_at(self.metas[ordinal].dir_id))
    }

    /// Directory, title, metadata, date, and summary recorded for one source, if the source is indexed.
    pub fn source_info(&self, source_id: &str) -> Option<IndexedSourceInfo<'_>> {
        let ordinal = self.ordinal_of(source_id)?;
        let meta = &self.metas[ordinal];
        let detail = self.load_detail(ordinal)?;
        Some(IndexedSourceInfo {
            directory: self.dir_at(meta.dir_id),
            title: &detail.title,
            metadata: &detail.metadata,
            date_ms: meta.date_ms,
            summary: &detail.summary,
        })
    }

    /// Number of sources that contain `term`, a term as `lexical_terms` writes it.
    pub fn document_frequency(&self, term: &str) -> usize {
        self.load_terms()
            .ok()
            .and_then(|terms| terms.get(term))
            .map_or(0, |entry| entry.count as usize)
    }

    /// Ids of every indexed source, in index insertion order.
    pub fn source_ids(&self) -> impl Iterator<Item = &str> {
        (0..self.metas.len()).map(|ordinal| self.id_at(ordinal))
    }

    /// Source ids in a directory, in index insertion order.
    pub fn sources_in_directory(&self, directory: &str) -> Vec<&str> {
        let Some(dir_id) = self.directories.iter().position(|dir| dir == directory) else {
            return Vec::new();
        };
        let dir_id = dir_id as u32;
        self.metas
            .iter()
            .enumerate()
            .filter(|(_, meta)| meta.dir_id == dir_id)
            .map(|(ordinal, _)| self.id_at(ordinal))
            .collect()
    }

    /// Directories matching `prefix` (exact or child path) with their document counts, sorted.
    pub fn list_directories(&self, prefix: Option<&str>) -> BTreeMap<String, usize> {
        let filter = SourceFilter {
            directory_prefix: prefix,
            after_ms: None,
            before_ms: None,
        };
        let mut counts = BTreeMap::new();
        for (dir, &count) in self.directories.iter().zip(&self.dir_counts) {
            if filter.matches(dir, None) {
                counts.insert(dir.clone(), count as usize);
            }
        }
        counts
    }

    /// All source ids and dates matching `filter`, in index insertion order.
    pub fn sources_matching(&self, filter: SourceFilter<'_>) -> Vec<(&str, Option<i64>)> {
        let dir_filter = SourceFilter {
            directory_prefix: filter.directory_prefix,
            after_ms: None,
            before_ms: None,
        };
        let dir_matches: Vec<bool> = self
            .directories
            .iter()
            .map(|dir| dir_filter.matches(dir, None))
            .collect();
        let date_filter = SourceFilter {
            directory_prefix: None,
            ..filter
        };
        self.metas
            .iter()
            .enumerate()
            .filter(|(_, meta)| {
                dir_matches[meta.dir_id as usize] && date_filter.matches("", meta.date_ms)
            })
            .map(|(ordinal, meta)| (self.id_at(ordinal), meta.date_ms))
            .collect()
    }

    /// BM25 search over whole sources matching `filter`. Terms present in more than
    /// `max_df_ratio` of all sources are skipped as non-discriminative.
    pub fn search(
        &self,
        query_text: &str,
        k: usize,
        max_df_ratio: f32,
        filter: SourceFilter<'_>,
    ) -> ZResult<Vec<SourceLexicalHit>> {
        if k == 0 || self.metas.is_empty() {
            return Ok(Vec::new());
        }
        let mut query_terms = lexical_terms(query_text);
        query_terms.sort_unstable();
        query_terms.dedup();
        if query_terms.is_empty() {
            return Ok(Vec::new());
        }

        let terms_map = self.load_terms()?;
        let source_count = self.metas.len() as f32;
        let avg_len = (self.total_doc_len as f32 / source_count).max(1.0);
        let max_df = (max_df_ratio.clamp(0.0, 1.0) * source_count).max(1.0);
        let mut scores = HashMap::<u32, f32>::new();
        for term in query_terms {
            let Some(entry) = terms_map.get(&term) else {
                continue;
            };
            if entry.count as f32 > max_df {
                continue;
            }
            let postings = self.read_postings(entry)?;
            let df = postings.len() as f32;
            let idf = ((source_count - df + 0.5) / (df + 0.5) + 1.0).ln();
            for (ordinal, tf) in postings {
                let Some(meta) = self.metas.get(ordinal as usize) else {
                    continue;
                };
                if !filter.matches(self.dir_at(meta.dir_id), meta.date_ms) {
                    continue;
                }
                let tf = f32::from(tf);
                let doc_len = meta.doc_len as f32;
                let denom = tf + BM25_K1 * (1.0 - BM25_B + BM25_B * doc_len / avg_len);
                *scores.entry(ordinal).or_insert(0.0) += idf * (tf * (BM25_K1 + 1.0)) / denom;
            }
        }

        let mut hits = scores.into_iter().collect::<Vec<_>>();
        hits.sort_by(|a, b| {
            b.1.partial_cmp(&a.1)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then_with(|| a.0.cmp(&b.0))
        });
        hits.truncate(k);
        Ok(hits
            .into_iter()
            .map(|(ordinal, score)| SourceLexicalHit {
                source_id: self.id_at(ordinal as usize).to_string(),
                score,
            })
            .collect())
    }

    /// Exact count of sources matching `filter` that contain every term in `terms`.
    pub fn count_matching_all_terms(
        &self,
        terms: &[String],
        filter: SourceFilter<'_>,
    ) -> ZResult<usize> {
        Ok(self.intersect_all_terms(terms, filter)?.len())
    }

    /// Exact total match count and up to `limit` source ids matching `filter` that contain every
    /// term in `terms`, in deterministic index order.
    pub fn sources_matching_all_terms(
        &self,
        terms: &[String],
        limit: usize,
        filter: SourceFilter<'_>,
    ) -> ZResult<(usize, Vec<String>)> {
        let ordinals = self.intersect_all_terms(terms, filter)?;
        let total = ordinals.len();
        let ids = ordinals
            .into_iter()
            .take(limit)
            .filter(|&ordinal| (ordinal as usize) < self.metas.len())
            .map(|ordinal| self.id_at(ordinal as usize).to_string())
            .collect();
        Ok((total, ids))
    }

    fn intersect_all_terms(&self, terms: &[String], filter: SourceFilter<'_>) -> ZResult<Vec<u32>> {
        if terms.is_empty() || self.metas.is_empty() {
            return Ok(Vec::new());
        }
        let terms_map = self.load_terms()?;
        let mut entries = Vec::with_capacity(terms.len());
        let mut seen = BTreeSet::new();
        for term in terms {
            if !seen.insert(term.as_str()) {
                continue;
            }
            let Some(entry) = terms_map.get(term) else {
                return Ok(Vec::new());
            };
            entries.push(entry);
        }
        entries.sort_by_key(|entry| entry.count);
        let mut common = self
            .read_postings(entries[0])?
            .into_iter()
            .map(|(ordinal, _)| ordinal)
            .filter(|&ordinal| {
                self.metas
                    .get(ordinal as usize)
                    .is_some_and(|meta| filter.matches(self.dir_at(meta.dir_id), meta.date_ms))
            })
            .collect::<Vec<_>>();
        for entry in &entries[1..] {
            if common.is_empty() {
                return Ok(Vec::new());
            }
            let next = self.read_postings(entry)?;
            let (mut i, mut j) = (0usize, 0usize);
            let mut intersected = Vec::new();
            while i < common.len() && j < next.len() {
                match common[i].cmp(&next[j].0) {
                    std::cmp::Ordering::Less => i += 1,
                    std::cmp::Ordering::Greater => j += 1,
                    std::cmp::Ordering::Equal => {
                        intersected.push(common[i]);
                        i += 1;
                        j += 1;
                    }
                }
            }
            common = intersected;
        }
        Ok(common)
    }

    /// Prefilters up to `k` sources matching `filter` whose indexed vocabulary contains any
    /// needle as a substring, prioritizing exact matches, prefix matches, and multi-needle hits.
    pub fn sources_matching_term_substrings(
        &self,
        needles: &[String],
        k: usize,
        filter: SourceFilter<'_>,
    ) -> ZResult<Vec<String>> {
        const MAX_VOCAB_TERMS_PER_NEEDLE: usize = 512;
        if k == 0 || needles.is_empty() || self.metas.is_empty() {
            return Ok(Vec::new());
        }
        let mut unique_needles = needles
            .iter()
            .map(|w| w.to_lowercase())
            .filter(|w| !w.is_empty())
            .collect::<Vec<_>>();
        unique_needles.sort_unstable();
        unique_needles.dedup();
        if unique_needles.is_empty() {
            return Ok(Vec::new());
        }
        let terms_map = self.load_terms()?;
        let vocab = self.load_vocab()?;
        let mut stats = BTreeMap::<u32, usize>::new();
        for needle in &unique_needles {
            let mut exact = Vec::new();
            let mut prefix = Vec::new();
            let mut substr = Vec::new();
            for term in vocab {
                if term == needle {
                    exact.push(term.as_str());
                } else if term.starts_with(needle.as_str()) {
                    prefix.push(term.as_str());
                } else if term.contains(needle.as_str()) {
                    substr.push(term.as_str());
                }
            }
            let matched_terms = exact
                .into_iter()
                .chain(prefix)
                .chain(substr)
                .take(MAX_VOCAB_TERMS_PER_NEEDLE);
            let mut needle_docs = BTreeSet::new();
            for term in matched_terms {
                let Some(entry) = terms_map.get(term) else {
                    continue;
                };
                for (ordinal, _) in self.read_postings(entry)? {
                    let Some(meta) = self.metas.get(ordinal as usize) else {
                        continue;
                    };
                    if filter.matches(self.dir_at(meta.dir_id), meta.date_ms) {
                        needle_docs.insert(ordinal);
                    }
                }
            }
            for ordinal in needle_docs {
                *stats.entry(ordinal).or_insert(0) += 1;
            }
        }
        let mut ranked = stats.into_iter().collect::<Vec<_>>();
        ranked.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        ranked.truncate(k);
        Ok(ranked
            .into_iter()
            .map(|(ordinal, _)| self.id_at(ordinal as usize).to_string())
            .collect())
    }

    fn read_postings(&self, entry: &TermEntry) -> ZResult<Vec<(u32, u16)>> {
        let mut bytes = vec![0u8; entry.count as usize * POSTING_RECORD_BYTES];
        {
            let mut file = self
                .postings
                .lock()
                .map_err(|_| Status::internal("source lexical postings lock is poisoned"))?;
            file.seek(SeekFrom::Start(entry.offset))
                .map_err(Status::from)?;
            file.read_exact(&mut bytes).map_err(Status::from)?;
        }
        let (records, _) = bytes.as_chunks::<POSTING_RECORD_BYTES>();
        Ok(records
            .iter()
            .map(|&[o0, o1, o2, o3, t0, t1]| {
                (
                    u32::from_le_bytes([o0, o1, o2, o3]),
                    u16::from_le_bytes([t0, t1]),
                )
            })
            .collect())
    }
}

fn open_sources_from_jsonl(
    path: &Path,
    expected_count: usize,
) -> ZResult<(SourceTable, Vec<OnceLock<Box<SourceDetail>>>)> {
    let mut reader = BufReader::new(File::open(path).map_err(Status::from)?);
    let mut table_builder = SourceTableBuilder::with_capacity(expected_count);
    let mut details = Vec::with_capacity(expected_count);
    let mut hasher = SourcesHasher::new();
    let mut line = String::new();
    let mut byte_pos = 0u64;
    loop {
        line.clear();
        let line_offset = byte_pos;
        let read = reader.read_line(&mut line).map_err(Status::from)?;
        if read == 0 {
            break;
        }
        hasher.update(line.as_bytes());
        byte_pos += read as u64;
        let trimmed = line.trim_end_matches(['\r', '\n']);
        if trimmed.trim().is_empty() {
            continue;
        }
        let row: SourceRow = serde_json::from_str(trimmed)
            .map_err(|error| Status::invalid_argument(error.to_string()))?;
        let line_len = u32::try_from(trimmed.len())
            .map_err(|_| Status::invalid_argument("source lexical row is too large"))?;
        table_builder.push(
            &row.id,
            &row.directory,
            line_offset,
            line_len,
            row.len,
            row.date_ms,
        )?;
        details.push(OnceLock::from(Box::new(SourceDetail::from_row(row))));
    }
    if details.len() != expected_count {
        return Err(Status::invalid_argument(format!(
            "source lexical index has {} sources, manifest expects {}",
            details.len(),
            expected_count
        )));
    }
    Ok((table_builder.finish(byte_pos, hasher.finish())?, details))
}

fn read_terms_file(path: &Path, mut on_term: impl FnMut(String, TermEntry)) -> ZResult<()> {
    let mut reader = BufReader::new(File::open(path).map_err(Status::from)?);
    let mut header = [0u8; TERM_RECORD_HEADER_BYTES];
    loop {
        match reader.read_exact(&mut header) {
            Ok(()) => {}
            Err(error) if error.kind() == std::io::ErrorKind::UnexpectedEof => break,
            Err(error) => return Err(Status::from(error)),
        }
        let [o0, o1, o2, o3, o4, o5, o6, o7, c0, c1, c2, c3, l0, l1, l2, l3] = header;
        let offset = u64::from_le_bytes([o0, o1, o2, o3, o4, o5, o6, o7]);
        let count = u32::from_le_bytes([c0, c1, c2, c3]);
        let term_len = u32::from_le_bytes([l0, l1, l2, l3]);
        let mut term = vec![0u8; term_len as usize];
        reader.read_exact(&mut term).map_err(Status::from)?;
        let term =
            String::from_utf8(term).map_err(|error| Status::invalid_argument(error.to_string()))?;
        on_term(term, TermEntry { offset, count });
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn build_index(dir: &Path) -> SourceLexicalIndex {
        let mut builder = SourceLexicalIndexBuilder::new();
        builder
            .add_source(IndexedSource { source_id: "doc_alpha", title: "", metadata: "", directory: "projects/kestrel", body: "Kestrel deployment runbook. The kestrel rollout freezes traffic during failover.", date_ms: None, summary: "", span_ids: vec!["span_a0".to_string(), "span_a1".to_string()] })
            .unwrap();
        builder
            .add_source(IndexedSource { source_id: "doc_beta", title: "", metadata: "", directory: "departments/finance", body: "Quarterly finance summary. Revenue grew while the deployment budget stayed flat.", date_ms: None, summary: "", span_ids: vec!["span_b0".to_string()] })
            .unwrap();
        builder
            .add_source(IndexedSource {
                source_id: "doc_gamma",
                title: "",
                metadata: "",
                directory: "teams/people",
                body: "Weekly team notes. The team discussed hiring, onboarding, and the offsite.",
                date_ms: None,
                summary: "",
                span_ids: vec!["span_c0".to_string()],
            })
            .unwrap();
        builder.write(dir).unwrap();
        SourceLexicalIndex::open(dir).unwrap()
    }

    #[test]
    fn write_replaces_an_index_and_refuses_a_directory_of_other_files() {
        let dir = std::env::temp_dir().join(format!(
            "finch-source-index-replaceable-{}",
            std::process::id()
        ));
        let other = dir.join("notes");
        fs::create_dir_all(&other).unwrap();
        fs::write(other.join("important.txt"), "keep me").unwrap();
        let build = |target: &Path| {
            let mut builder = SourceLexicalIndexBuilder::new();
            builder
                .add_source(IndexedSource {
                    source_id: "doc",
                    title: "",
                    metadata: "",
                    directory: "",
                    body: "kestrel",
                    date_ms: None,
                    summary: "",
                    span_ids: Vec::new(),
                })
                .unwrap();
            builder.write(target)
        };
        let refused = build(&other);
        let index = dir.join("index");
        let first = build(&index);
        let second = build(&index);
        let kept = fs::read_to_string(other.join("important.txt"));
        fs::remove_dir_all(&dir).unwrap();

        assert!(refused.is_err_and(|status| status.message().contains("not a keyword index")));
        assert_eq!(kept.unwrap(), "keep me");
        assert!(first.is_ok() && second.is_ok());
    }

    #[test]
    fn search_ranks_exact_term_matches_first() {
        let dir = std::env::temp_dir().join(format!("finch-source-index-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        let index = build_index(&dir);
        assert_eq!(index.source_count(), 3);

        let hits = index
            .search("kestrel failover", 10, 1.0, SourceFilter::default())
            .unwrap();
        assert_eq!(hits[0].source_id, "doc_alpha");

        let hits = index
            .search("finance revenue budget", 10, 1.0, SourceFilter::default())
            .unwrap();
        assert_eq!(hits[0].source_id, "doc_beta");
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn title_and_body_terms_have_equal_weight() {
        let dir =
            std::env::temp_dir().join(format!("finch-source-index-title-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        let mut builder = SourceLexicalIndexBuilder::new();
        builder
            .add_source(IndexedSource {
                source_id: "title_match",
                title: "Kestrel",
                metadata: "",
                directory: "",
                body: "Operations brief",
                date_ms: None,
                summary: "",
                span_ids: vec!["title_span".to_string()],
            })
            .unwrap();
        builder
            .add_source(IndexedSource {
                source_id: "body_match",
                title: "",
                metadata: "",
                directory: "",
                body: "Kestrel operations brief",
                date_ms: None,
                summary: "",
                span_ids: vec!["body_span".to_string()],
            })
            .unwrap();
        builder.write(&dir).unwrap();
        let index = SourceLexicalIndex::open(&dir).unwrap();

        let hits = index
            .search("kestrel", 10, 1.0, SourceFilter::default())
            .unwrap();
        assert_eq!(hits.len(), 2);
        assert_eq!(hits[0].score, hits[1].score);
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn registry_returns_ordered_span_ids() {
        let dir =
            std::env::temp_dir().join(format!("finch-source-index-reg-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        let index = build_index(&dir);
        assert_eq!(
            index.span_ids_for_source("doc_alpha").unwrap(),
            &["span_a0".to_string(), "span_a1".to_string()]
        );
        assert!(index.span_ids_for_source("doc_missing").is_none());
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn directory_metadata_round_trips_and_lists_sources_in_insertion_order() {
        let dir =
            std::env::temp_dir().join(format!("finch-source-index-dir-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        let mut builder = SourceLexicalIndexBuilder::new();
        for (source_id, directory) in [
            ("design_brief", "projects/orbit"),
            ("release_notes", "projects/orbit"),
            ("team_guide", "teams/people"),
        ] {
            builder
                .add_source(IndexedSource {
                    source_id,
                    title: "",
                    metadata: "",
                    directory,
                    body: "product knowledge",
                    date_ms: None,
                    summary: "",
                    span_ids: vec![format!("{source_id}_span")],
                })
                .unwrap();
        }
        builder.write(&dir).unwrap();
        let index = SourceLexicalIndex::open(&dir).unwrap();

        assert_eq!(index.directory_of("design_brief"), Some("projects/orbit"));
        assert_eq!(index.directory_of("missing"), None);
        assert_eq!(
            index.sources_in_directory("projects/orbit"),
            vec!["design_brief", "release_notes"]
        );
        assert!(index.sources_in_directory("projects/missing").is_empty());
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn high_document_frequency_terms_are_skipped() {
        let dir =
            std::env::temp_dir().join(format!("finch-source-index-df-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        let index = build_index(&dir);
        // "the" appears in every source; with a strict ratio it contributes nothing.
        let hits = index
            .search("the", 10, 0.5, SourceFilter::default())
            .unwrap();
        assert!(hits.is_empty());
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn distinct_terms_keep_separate_posting_lists() {
        let dir =
            std::env::temp_dir().join(format!("finch-source-index-terms-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        let mut builder = SourceLexicalIndexBuilder::new();
        builder
            .add_source(IndexedSource {
                source_id: "doc_x",
                title: "",
                metadata: "",
                directory: "",
                body: "kestrel kestrel",
                date_ms: None,
                summary: "",
                span_ids: Vec::new(),
            })
            .unwrap();
        builder
            .add_source(IndexedSource {
                source_id: "doc_y",
                title: "",
                metadata: "",
                directory: "",
                body: "osprey",
                date_ms: None,
                summary: "",
                span_ids: Vec::new(),
            })
            .unwrap();
        builder.write(&dir).unwrap();
        let index = SourceLexicalIndex::open(&dir).unwrap();

        // Postings are keyed by the term bytes, not a hash of them, so two terms can never merge.
        let terms = index.load_terms().unwrap();
        assert_eq!(terms.len(), 2);
        for (term, ordinal, tf, source_id) in
            [("kestrel", 0, 2, "doc_x"), ("osprey", 1, 1, "doc_y")]
        {
            let postings = index.read_postings(&terms[term]).unwrap();
            assert_eq!(postings, vec![(ordinal, tf)]);
            let hits = index
                .search(term, 10, 1.0, SourceFilter::default())
                .unwrap();
            assert_eq!(hits.len(), 1);
            assert_eq!(hits[0].source_id, source_id);
        }
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn metadata_round_trips_and_is_searchable() {
        let dir =
            std::env::temp_dir().join(format!("finch-source-index-meta-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        let mut builder = SourceLexicalIndexBuilder::new();
        builder
            .add_source(IndexedSource {
                source_id: "doc_meta",
                title: "Policy",
                metadata: "author: Kira\nstatus: published\nrelated_pages: adr-stream-shape",
                directory: "docs/policies",
                body: "Standard overview",
                date_ms: None,
                summary: "Standard overview; 2025-05-01 policy published",
                span_ids: vec!["span_m0".to_string()],
            })
            .unwrap();
        builder.write(&dir).unwrap();
        let index = SourceLexicalIndex::open(&dir).unwrap();

        let info = index.source_info("doc_meta").unwrap();
        assert!(info.metadata.contains("related_pages: adr-stream-shape"));
        assert_eq!(
            info.summary,
            "Standard overview; 2025-05-01 policy published"
        );
        let hits = index
            .search("adr-stream-shape", 5, 1.0, SourceFilter::default())
            .unwrap();
        assert_eq!(hits.len(), 1);
        assert_eq!(hits[0].source_id, "doc_meta");
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn filter_restricts_search_and_lists_directories() {
        let dir =
            std::env::temp_dir().join(format!("finch-source-index-filter-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        let index = build_index(&dir);
        let dirs = index.list_directories(Some("projects"));
        assert_eq!(dirs.get("projects/kestrel"), Some(&1));
        assert_eq!(dirs.len(), 1);
        let filter = SourceFilter {
            directory_prefix: Some("departments"),
            after_ms: None,
            before_ms: None,
        };
        let hits = index.search("deployment", 10, 1.0, filter).unwrap();
        assert_eq!(hits.len(), 1);
        assert_eq!(hits[0].source_id, "doc_beta");
        assert_eq!(index.sources_matching(filter), vec![("doc_beta", None)]);
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn substring_prefilter_and_all_term_count_match_partial_and_intersected_terms() {
        let dir =
            std::env::temp_dir().join(format!("finch-source-index-sub-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        let mut builder = SourceLexicalIndexBuilder::new();
        builder
            .add_source(IndexedSource {
                source_id: "doc_1",
                title: "Rollout",
                metadata: "",
                directory: "ops",
                body: "Deployment TX12345 finished for gateway",
                date_ms: Some(1_000),
                summary: "",
                span_ids: vec!["s1".to_string()],
            })
            .unwrap();
        builder
            .add_source(IndexedSource {
                source_id: "doc_2",
                title: "Archive",
                metadata: "",
                directory: "ops",
                body: "Redeployed gateway without ticket",
                date_ms: Some(2_000),
                summary: "",
                span_ids: vec!["s2".to_string()],
            })
            .unwrap();
        builder
            .add_source(IndexedSource {
                source_id: "doc_3",
                title: "Notes",
                metadata: "",
                directory: "notes",
                body: "Only gateway mentioned here",
                date_ms: Some(3_000),
                summary: "",
                span_ids: vec!["s3".to_string()],
            })
            .unwrap();
        builder.write(&dir).unwrap();
        let index = SourceLexicalIndex::open(&dir).unwrap();

        // Whole-word search misses "deploy" inside "deployment"/"redeployed" and "1234" inside "tx12345".
        let sub_deploy = index
            .sources_matching_term_substrings(&["deploy".to_string()], 10, SourceFilter::default())
            .unwrap();
        assert_eq!(sub_deploy, vec!["doc_1", "doc_2"]);
        let sub_ticket = index
            .sources_matching_term_substrings(&["1234".to_string()], 10, SourceFilter::default())
            .unwrap();
        assert_eq!(sub_ticket, vec!["doc_1"]);

        // Exact intersection count counts only sources containing every term within filter.
        assert_eq!(
            index
                .count_matching_all_terms(
                    &["gateway".to_string(), "deployment".to_string()],
                    SourceFilter::default(),
                )
                .unwrap(),
            1
        );
        let ops_filter = SourceFilter {
            directory_prefix: Some("ops"),
            after_ms: None,
            before_ms: None,
        };
        assert_eq!(
            index
                .count_matching_all_terms(&["gateway".to_string()], ops_filter)
                .unwrap(),
            2
        );
        assert_eq!(
            index
                .sources_matching_all_terms(&["gateway".to_string()], 1, ops_filter)
                .unwrap(),
            (2, vec!["doc_1".to_string()])
        );
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn sidecar_hydrates_details_lazily_and_answers_metadata_queries_in_memory() {
        let dir =
            std::env::temp_dir().join(format!("finch-source-index-lazy-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        let mut builder = SourceLexicalIndexBuilder::new();
        for (id, folder, title, date_ms, span) in [
            ("doc_alpha", "ops/runbooks", "Alpha", Some(1_000), "s_a"),
            ("doc_beta", "ops/runbooks", "Beta", Some(2_000), "s_b"),
            ("doc_gamma", "notes/weekly", "Gamma", None, "s_c"),
        ] {
            builder
                .add_source(IndexedSource {
                    source_id: id,
                    title,
                    metadata: "owner: ops",
                    directory: folder,
                    body: "gateway failover checklist",
                    date_ms,
                    summary: "short summary",
                    span_ids: vec![span.to_string()],
                })
                .unwrap();
        }
        builder.write(&dir).unwrap();
        assert!(dir.join(SOURCES_INDEX_FILE).exists());

        let index = SourceLexicalIndex::open(&dir).unwrap();
        assert!(index.details.iter().all(|slot| slot.get().is_none()));
        assert!(index.contains_source("doc_beta"));
        assert!(!index.contains_source("doc_missing"));
        assert_eq!(index.source_date_ms("doc_alpha"), Some(1_000));
        assert_eq!(index.source_date_ms("doc_gamma"), None);
        assert_eq!(index.directory_of("doc_gamma"), Some("notes/weekly"));
        let ops_after = SourceFilter {
            directory_prefix: Some("ops"),
            after_ms: Some(1_500),
            before_ms: None,
        };
        assert!(index.source_matches("doc_beta", ops_after));
        assert!(!index.source_matches("doc_alpha", ops_after));
        assert_eq!(
            index.sources_matching(ops_after),
            vec![("doc_beta", Some(2_000))]
        );
        assert_eq!(
            index.list_directories(Some("ops")).get("ops/runbooks"),
            Some(&2)
        );
        assert_eq!(
            index.search("failover", 5, 1.0, ops_after).unwrap().len(),
            1
        );
        assert!(index.details.iter().all(|slot| slot.get().is_none()));

        let beta = index.source_info("doc_beta").unwrap();
        assert_eq!(beta.title, "Beta");
        assert_eq!(beta.metadata, "owner: ops");
        assert_eq!(beta.summary, "short summary");
        assert_eq!(beta.date_ms, Some(2_000));
        assert!(index.details[0].get().is_none());
        assert!(index.details[1].get().is_some());
        assert!(index.details[2].get().is_none());

        assert_eq!(
            index.span_ids_for_source("doc_gamma").unwrap(),
            &["s_c".to_string()]
        );
        assert!(index.details[0].get().is_none());
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn legacy_v5_index_without_sidecar_opens_and_materializes_sidecar() {
        let dir =
            std::env::temp_dir().join(format!("finch-source-index-legacy-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        let _ = build_index(&dir);
        let sidecar_path = dir.join(SOURCES_INDEX_FILE);
        fs::remove_file(&sidecar_path).unwrap();
        assert!(!sidecar_path.exists());

        let legacy = SourceLexicalIndex::open(&dir).unwrap();
        assert_eq!(legacy.source_count(), 3);
        assert_eq!(legacy.directory_of("doc_alpha"), Some("projects/kestrel"));
        assert_eq!(
            legacy.span_ids_for_source("doc_alpha").unwrap(),
            &["span_a0".to_string(), "span_a1".to_string()]
        );
        assert!(sidecar_path.exists());

        let reopened = SourceLexicalIndex::open(&dir).unwrap();
        assert!(reopened.details.iter().all(|slot| slot.get().is_none()));
        assert_eq!(
            reopened.span_ids_for_source("doc_alpha").unwrap(),
            &["span_a0".to_string(), "span_a1".to_string()]
        );
        assert_eq!(
            reopened.source_info("doc_beta").unwrap().directory,
            "departments/finance"
        );
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn corrupt_sidecar_is_rejected() {
        let dir =
            std::env::temp_dir().join(format!("finch-source-index-corrupt-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        let _ = build_index(&dir);
        let sidecar_path = dir.join(SOURCES_INDEX_FILE);
        let valid = fs::read(&sidecar_path).unwrap();

        fs::write(&sidecar_path, &valid[..10]).unwrap();
        assert!(SourceLexicalIndex::open(&dir).is_err());

        let mut bad_magic = valid.clone();
        bad_magic[0..4].copy_from_slice(b"XXXX");
        fs::write(&sidecar_path, &bad_magic).unwrap();
        assert!(SourceLexicalIndex::open(&dir).is_err());

        let mut bad_count = valid;
        bad_count[4..8].copy_from_slice(&99u32.to_le_bytes());
        fs::write(&sidecar_path, &bad_count).unwrap();
        assert!(SourceLexicalIndex::open(&dir).is_err());

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn stale_sidecar_refreshes_on_fsi1_magic_and_same_length_rewrite() {
        let dir =
            std::env::temp_dir().join(format!("finch-source-index-stale-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        let mut builder = SourceLexicalIndexBuilder::new();
        builder
            .add_source(IndexedSource {
                source_id: "doc_alpha",
                title: "Alpha",
                metadata: "",
                directory: "projects/kestrel",
                body: "failover",
                date_ms: Some(1_000),
                summary: "",
                span_ids: vec!["s0".to_string()],
            })
            .unwrap();
        builder.write(&dir).unwrap();

        let sidecar_path = dir.join(SOURCES_INDEX_FILE);
        let sources_path = dir.join(SOURCES_FILE);
        let initial_sidecar = fs::read(&sidecar_path).unwrap();
        assert_eq!(&initial_sidecar[0..4], sidecar::SIDECAR_MAGIC);

        let mut legacy_sidecar = initial_sidecar.clone();
        legacy_sidecar[0..4].copy_from_slice(b"FSI1");
        fs::write(&sidecar_path, &legacy_sidecar).unwrap();
        let upgraded = SourceLexicalIndex::open(&dir).unwrap();
        assert_eq!(upgraded.directory_of("doc_alpha"), Some("projects/kestrel"));
        assert_eq!(
            &fs::read(&sidecar_path).unwrap()[0..4],
            sidecar::SIDECAR_MAGIC
        );

        let original_jsonl = fs::read_to_string(&sources_path).unwrap();
        let rewritten_jsonl = original_jsonl
            .replace("projects/kestrel", "projects/falcon1")
            .replace("\"date_ms\":1000", "\"date_ms\":9999");
        assert_eq!(rewritten_jsonl.len(), original_jsonl.len());
        assert_ne!(rewritten_jsonl, original_jsonl);
        fs::write(&sources_path, &rewritten_jsonl).unwrap();

        let refreshed = SourceLexicalIndex::open(&dir).unwrap();
        assert_eq!(
            refreshed.directory_of("doc_alpha"),
            Some("projects/falcon1")
        );
        assert_eq!(refreshed.source_date_ms("doc_alpha"), Some(9_999));
        let refreshed_sidecar = fs::read(&sidecar_path).unwrap();
        assert_ne!(refreshed_sidecar, initial_sidecar);
        assert_eq!(&refreshed_sidecar[0..4], sidecar::SIDECAR_MAGIC);

        let reopened = SourceLexicalIndex::open(&dir).unwrap();
        assert!(reopened.details.iter().all(|slot| slot.get().is_none()));
        assert_eq!(reopened.directory_of("doc_alpha"), Some("projects/falcon1"));
        assert_eq!(reopened.source_date_ms("doc_alpha"), Some(9_999));
        let _ = fs::remove_dir_all(&dir);
    }
}
