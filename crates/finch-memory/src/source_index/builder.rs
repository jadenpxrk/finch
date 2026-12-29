use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::fs::{self, File};
use std::io::{BufRead, BufReader, BufWriter, Write};
use std::path::{Path, PathBuf};

use finch_types::{Status, ZResult};

use crate::retrieval::lexical_terms;

use super::sidecar::{SourceTableBuilder, SourcesHasher, SOURCES_INDEX_FILE};
use super::{
    IndexedSource, SourceLexicalIndex, SourceLexicalManifest, SourceRow, MANIFEST_FILE,
    POSTINGS_FILE, POSTING_RECORD_BYTES, SOURCES_FILE, SOURCE_LEXICAL_INDEX_FORMAT, TERMS_FILE,
};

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

    /// Initializes a builder with all sources and postings from `existing`, omitting any source
    /// whose id is in `replace_ids`.
    pub fn from_existing(
        existing: &SourceLexicalIndex,
        replace_ids: &BTreeSet<String>,
    ) -> ZResult<Self> {
        let sources_path = existing.terms_path.with_file_name(SOURCES_FILE);
        let mut reader = BufReader::new(File::open(&sources_path).map_err(Status::from)?);
        let mut builder = Self {
            sources: Vec::with_capacity(existing.metas.len()),
            postings: HashMap::with_capacity(existing.term_count),
            total_doc_len: 0,
            span_count: 0,
        };
        let mut remap = Vec::with_capacity(existing.metas.len());
        let mut line = String::new();
        loop {
            line.clear();
            let read = reader.read_line(&mut line).map_err(Status::from)?;
            if read == 0 {
                break;
            }
            let trimmed = line.trim_end_matches(['\r', '\n']);
            if trimmed.trim().is_empty() {
                continue;
            }
            let row: SourceRow = serde_json::from_str(trimmed)
                .map_err(|error| Status::invalid_argument(error.to_string()))?;
            if replace_ids.contains(&row.id) {
                remap.push(None);
                continue;
            }
            let new_ord = u32::try_from(builder.sources.len()).map_err(|_| {
                Status::invalid_argument("source lexical index supports at most 2^32 sources")
            })?;
            builder.total_doc_len += u64::from(row.len);
            builder.span_count += row.spans.len();
            builder.sources.push(row);
            remap.push(Some(new_ord));
        }
        let mut term_entries = Vec::with_capacity(existing.term_count);
        super::read_terms_file(&existing.terms_path, |term, entry| {
            term_entries.push((term, entry));
        })?;
        for (term, entry) in term_entries {
            let mut kept = Vec::new();
            for (old_ord, tf) in existing.read_postings(&entry)? {
                if let Some(Some(new_ord)) = remap.get(old_ord as usize) {
                    kept.push((*new_ord, tf));
                }
            }
            if !kept.is_empty() {
                builder.postings.insert(term, kept);
            }
        }
        Ok(builder)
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
