//! Persistent source-level lexical index with a source-to-span registry.
//!
//! Retrieval over large imported corpora needs two capabilities the span
//! vector index alone cannot provide: exact lexical matching of entities,
//! identifiers, and phrases at whole-source granularity, and an indexed
//! lookup from a source to its ordered spans so retrieved chunks can be
//! hydrated into complete parent evidence without scanning the store.
//!
//! The index stores no full source text and no vectors: postings hold term
//! statistics keyed by the term itself, `sources.jsonl` holds titles,
//! metadata, timeline summaries, and ordered span identifiers, and the binary
//! `sources.idx` sidecar keeps ids, directories, dates, and row offsets in
//! memory so full rows hydrate lazily on demand. Span text is hydrated from
//! the memory store at query time.

use std::collections::{BTreeMap, HashMap};
use std::fs::{self, File};
use std::io::{BufRead, BufReader, Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};
use std::sync::{Mutex, OnceLock};

use finch_types::{Status, ZResult};
use serde::{Deserialize, Serialize};

mod builder;
mod query;
mod sidecar;
#[cfg(test)]
mod tests;

pub use self::builder::SourceLexicalIndexBuilder;
use self::sidecar::{
    hash_file, SourceMeta, SourceTable, SourceTableBuilder, SourcesHasher, SOURCES_INDEX_FILE,
};

/// Format name that the manifest of a source lexical index must hold.
pub const SOURCE_LEXICAL_INDEX_FORMAT: &str = "finch-source-lexical-index-v5";

const MANIFEST_FILE: &str = "manifest.json";
const SOURCES_FILE: &str = "sources.jsonl";
const TERMS_FILE: &str = "terms.bin";
const POSTINGS_FILE: &str = "postings.bin";

const TERM_RECORD_HEADER_BYTES: usize = 8 + 4 + 4;
const POSTING_RECORD_BYTES: usize = 4 + 2;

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
