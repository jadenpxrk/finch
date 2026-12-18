use std::cmp::Reverse;
use std::collections::BTreeMap;
use std::fs::{self, File};
use std::io::{BufReader, BufWriter, Read, Write};
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};

use finch_types::{Status, ZResult};

pub(super) const SOURCES_INDEX_FILE: &str = "sources.idx";

const LEGACY_SIDECAR_MAGIC: &[u8; 4] = b"FSI1";
pub(super) const SIDECAR_MAGIC: &[u8; 4] = b"FSI2";
const HEADER_BODY_BYTES: usize = 4 + 4 + 8 + 8 + 8;
const HEADER_BYTES: usize = 4 + HEADER_BODY_BYTES;
const META_RECORD_BYTES: usize = 8 + 4 + 4 + 4 + 4 + 1 + 8;

const HASH_SEED: u64 = 0xcbf2_9ce4_8422_2325;
const HASH_PRIME: u64 = 0x9e37_79b9_7f4a_7c15;

static TEMP_COUNTER: AtomicU64 = AtomicU64::new(0);

pub(super) struct SourcesHasher {
    state: u64,
    total_len: u64,
    tail: [u8; 8],
    tail_len: usize,
}

impl SourcesHasher {
    pub(super) fn new() -> Self {
        Self {
            state: HASH_SEED,
            total_len: 0,
            tail: [0u8; 8],
            tail_len: 0,
        }
    }

    fn mix_word(&mut self, word: u64) {
        self.state ^= word;
        self.state = self.state.rotate_left(27).wrapping_mul(HASH_PRIME);
    }

    pub(super) fn update(&mut self, mut bytes: &[u8]) {
        self.total_len += bytes.len() as u64;
        if self.tail_len > 0 {
            let take = (8 - self.tail_len).min(bytes.len());
            self.tail[self.tail_len..self.tail_len + take].copy_from_slice(&bytes[..take]);
            self.tail_len += take;
            bytes = &bytes[take..];
            if self.tail_len == 8 {
                let word = u64::from_le_bytes(self.tail);
                self.tail_len = 0;
                self.mix_word(word);
            }
        }
        let (chunks, rest) = bytes.as_chunks::<8>();
        for &chunk in chunks {
            self.mix_word(u64::from_le_bytes(chunk));
        }
        if !rest.is_empty() {
            self.tail[..rest.len()].copy_from_slice(rest);
            self.tail_len = rest.len();
        }
    }

    pub(super) fn finish(mut self) -> u64 {
        if self.tail_len > 0 {
            let mut last = [0u8; 8];
            last[..self.tail_len].copy_from_slice(&self.tail[..self.tail_len]);
            self.mix_word(u64::from_le_bytes(last));
        }
        self.mix_word(self.total_len);
        self.state ^= self.state >> 33;
        self.state = self.state.wrapping_mul(0xff51_afd7_ed55_8ccd);
        self.state ^= self.state >> 33;
        self.state
    }
}

pub(super) fn hash_file(file: &mut File) -> ZResult<u64> {
    let mut hasher = SourcesHasher::new();
    let mut buf = [0u8; 64 * 1024];
    loop {
        let n = file.read(&mut buf).map_err(Status::from)?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    Ok(hasher.finish())
}

#[derive(Clone, Copy)]
pub(super) struct SourceMeta {
    pub(super) line_offset: u64,
    pub(super) line_len: u32,
    pub(super) doc_len: u32,
    pub(super) dir_id: u32,
    pub(super) id_start: usize,
    pub(super) id_len: u32,
    pub(super) date_ms: Option<i64>,
}

impl SourceMeta {
    pub(super) fn id<'a>(&self, id_blob: &'a str) -> &'a str {
        &id_blob[self.id_start..self.id_start + self.id_len as usize]
    }
}

pub(super) struct SourceTable {
    pub(super) directories: Vec<String>,
    pub(super) dir_counts: Vec<u32>,
    pub(super) id_blob: String,
    pub(super) metas: Vec<SourceMeta>,
    pub(super) sorted_by_id: Vec<u32>,
    pub(super) sources_file_len: u64,
    pub(super) sources_checksum: u64,
}

#[derive(Default)]
pub(super) struct SourceTableBuilder {
    dir_ids: BTreeMap<String, u32>,
    directories: Vec<String>,
    dir_counts: Vec<u32>,
    id_blob: String,
    metas: Vec<SourceMeta>,
}

impl SourceTableBuilder {
    pub(super) fn with_capacity(source_count: usize) -> Self {
        Self {
            metas: Vec::with_capacity(source_count),
            ..Self::default()
        }
    }

    pub(super) fn push(
        &mut self,
        id: &str,
        directory: &str,
        line_offset: u64,
        line_len: u32,
        doc_len: u32,
        date_ms: Option<i64>,
    ) -> ZResult<()> {
        let dir_id = match self.dir_ids.get(directory) {
            Some(&existing) => existing,
            None => {
                let next = u32::try_from(self.directories.len()).map_err(|_| {
                    Status::invalid_argument("source lexical index has too many directories")
                })?;
                self.dir_ids.insert(directory.to_string(), next);
                self.directories.push(directory.to_string());
                self.dir_counts.push(0);
                next
            }
        };
        let id_start = self.id_blob.len();
        let id_len = u32::try_from(id.len())
            .map_err(|_| Status::invalid_argument("source id is too long"))?;
        self.id_blob.push_str(id);
        self.dir_counts[dir_id as usize] += 1;
        self.metas.push(SourceMeta {
            line_offset,
            line_len,
            doc_len,
            dir_id,
            id_start,
            id_len,
            date_ms,
        });
        Ok(())
    }

    pub(super) fn finish(
        self,
        sources_file_len: u64,
        sources_checksum: u64,
    ) -> ZResult<SourceTable> {
        let source_count = u32::try_from(self.metas.len())
            .map_err(|_| Status::invalid_argument("source lexical index is too large"))?;
        let mut sorted_by_id: Vec<u32> = (0..source_count).collect();
        let id_blob = &self.id_blob;
        let metas = &self.metas;
        sorted_by_id.sort_unstable_by(|&a, &b| {
            metas[a as usize]
                .id(id_blob)
                .cmp(metas[b as usize].id(id_blob))
                .then_with(|| b.cmp(&a))
        });
        Ok(SourceTable {
            directories: self.directories,
            dir_counts: self.dir_counts,
            id_blob: self.id_blob,
            metas: self.metas,
            sorted_by_id,
            sources_file_len,
            sources_checksum,
        })
    }
}

impl SourceTable {
    pub(super) fn write_to_path(&self, path: &Path) -> ZResult<()> {
        let source_count = u32::try_from(self.metas.len())
            .map_err(|_| Status::invalid_argument("source lexical index is too large"))?;
        let dir_count = u32::try_from(self.directories.len()).map_err(|_| {
            Status::invalid_argument("source lexical index has too many directories")
        })?;
        let mut writer = BufWriter::new(File::create(path).map_err(Status::from)?);
        let mut header = [0u8; HEADER_BYTES];
        header[0..4].copy_from_slice(SIDECAR_MAGIC);
        header[4..8].copy_from_slice(&source_count.to_le_bytes());
        header[8..12].copy_from_slice(&dir_count.to_le_bytes());
        header[12..20].copy_from_slice(&(self.id_blob.len() as u64).to_le_bytes());
        header[20..28].copy_from_slice(&self.sources_file_len.to_le_bytes());
        header[28..36].copy_from_slice(&self.sources_checksum.to_le_bytes());
        writer.write_all(&header).map_err(Status::from)?;
        for dir in &self.directories {
            let len = u32::try_from(dir.len())
                .map_err(|_| Status::invalid_argument("directory path is too long"))?;
            writer.write_all(&len.to_le_bytes()).map_err(Status::from)?;
            writer.write_all(dir.as_bytes()).map_err(Status::from)?;
        }
        writer
            .write_all(self.id_blob.as_bytes())
            .map_err(Status::from)?;
        let mut record = [0u8; META_RECORD_BYTES];
        for meta in &self.metas {
            record[0..8].copy_from_slice(&meta.line_offset.to_le_bytes());
            record[8..12].copy_from_slice(&meta.line_len.to_le_bytes());
            record[12..16].copy_from_slice(&meta.doc_len.to_le_bytes());
            record[16..20].copy_from_slice(&meta.dir_id.to_le_bytes());
            record[20..24].copy_from_slice(&meta.id_len.to_le_bytes());
            match meta.date_ms {
                Some(ms) => {
                    record[24] = 1;
                    record[25..33].copy_from_slice(&ms.to_le_bytes());
                }
                None => {
                    record[24] = 0;
                    record[25..33].copy_from_slice(&0i64.to_le_bytes());
                }
            }
            writer.write_all(&record).map_err(Status::from)?;
        }
        for &ord in &self.sorted_by_id {
            writer.write_all(&ord.to_le_bytes()).map_err(Status::from)?;
        }
        writer.flush().map_err(Status::from)
    }

    pub(super) fn try_write_atomic(&self, dir: &Path) {
        let seq = TEMP_COUNTER.fetch_add(1, Ordering::Relaxed);
        let tmp = dir.join(format!(
            "{SOURCES_INDEX_FILE}.{}.{seq}.tmp",
            std::process::id()
        ));
        if self.write_to_path(&tmp).is_err()
            || fs::rename(&tmp, dir.join(SOURCES_INDEX_FILE)).is_err()
        {
            let _ = fs::remove_file(&tmp);
        }
    }

    pub(super) fn read_from_path(
        path: &Path,
        expected_source_count: usize,
        actual_sources_file_len: u64,
        actual_sources_checksum: u64,
    ) -> ZResult<Option<Self>> {
        let file = File::open(path).map_err(Status::from)?;
        let file_len = file.metadata().map_err(Status::from)?.len();
        let mut reader = BufReader::new(file);
        let Some(header) = read_header(
            &mut reader,
            expected_source_count,
            actual_sources_file_len,
            actual_sources_checksum,
        )?
        else {
            return Ok(None);
        };
        let min_bytes = (header.source_count as u64)
            .checked_mul((META_RECORD_BYTES + 4) as u64)
            .and_then(|n| n.checked_add(header.id_blob_len))
            .and_then(|n| n.checked_add((header.dir_count as u64).checked_mul(4)?))
            .and_then(|n| n.checked_add(HEADER_BYTES as u64))
            .ok_or_else(|| Status::invalid_argument("corrupt source index sidecar header"))?;
        if min_bytes > file_len {
            return Err(Status::invalid_argument("truncated source index sidecar"));
        }
        let mut remaining = file_len - HEADER_BYTES as u64;
        let directories = read_directories(&mut reader, header.dir_count, &mut remaining)?;
        let id_blob_len = usize::try_from(header.id_blob_len)
            .map_err(|_| Status::invalid_argument("corrupt source index sidecar"))?;
        let Some(after_ids) = remaining.checked_sub(header.id_blob_len) else {
            return Err(Status::invalid_argument("truncated source index sidecar"));
        };
        let mut id_bytes = vec![0u8; id_blob_len];
        read_exact_invalid(&mut reader, &mut id_bytes)?;
        let id_blob =
            String::from_utf8(id_bytes).map_err(|e| Status::invalid_argument(e.to_string()))?;
        let expected_tail = (header.source_count as u64) * ((META_RECORD_BYTES + 4) as u64);
        if after_ids != expected_tail {
            return Err(Status::invalid_argument(
                "corrupt source index sidecar length",
            ));
        }
        let (metas, dir_counts) = decode_metas(
            &mut reader,
            header.source_count,
            header.dir_count,
            &id_blob,
            actual_sources_file_len,
        )?;
        let sorted_by_id = decode_sorted_by_id(&mut reader, header.source_count, &metas, &id_blob)?;
        Ok(Some(Self {
            directories,
            dir_counts,
            id_blob,
            metas,
            sorted_by_id,
            sources_file_len: actual_sources_file_len,
            sources_checksum: actual_sources_checksum,
        }))
    }
}

struct SidecarHeader {
    source_count: usize,
    dir_count: usize,
    id_blob_len: u64,
}

fn read_header(
    reader: &mut impl Read,
    expected_source_count: usize,
    actual_sources_file_len: u64,
    actual_sources_checksum: u64,
) -> ZResult<Option<SidecarHeader>> {
    let mut magic = [0u8; 4];
    read_exact_invalid(reader, &mut magic)?;
    if &magic == LEGACY_SIDECAR_MAGIC {
        return Ok(None);
    }
    if &magic != SIDECAR_MAGIC {
        return Err(Status::invalid_argument("unsupported source index sidecar"));
    }
    let mut body = [0u8; HEADER_BODY_BYTES];
    read_exact_invalid(reader, &mut body)?;
    let source_count = u32::from_le_bytes([body[0], body[1], body[2], body[3]]) as usize;
    let dir_count = u32::from_le_bytes([body[4], body[5], body[6], body[7]]) as usize;
    let id_blob_len = u64::from_le_bytes([
        body[8], body[9], body[10], body[11], body[12], body[13], body[14], body[15],
    ]);
    let sources_file_len = u64::from_le_bytes([
        body[16], body[17], body[18], body[19], body[20], body[21], body[22], body[23],
    ]);
    let sources_checksum = u64::from_le_bytes([
        body[24], body[25], body[26], body[27], body[28], body[29], body[30], body[31],
    ]);
    if sources_file_len != actual_sources_file_len || sources_checksum != actual_sources_checksum {
        return Ok(None);
    }
    if source_count != expected_source_count {
        return Err(Status::invalid_argument(format!(
            "source index sidecar has {source_count} sources, manifest expects {expected_source_count}"
        )));
    }
    Ok(Some(SidecarHeader {
        source_count,
        dir_count,
        id_blob_len,
    }))
}

fn read_exact_invalid(reader: &mut impl Read, buf: &mut [u8]) -> ZResult<()> {
    reader.read_exact(buf).map_err(|error| {
        if error.kind() == std::io::ErrorKind::UnexpectedEof {
            Status::invalid_argument("truncated source index sidecar")
        } else {
            Status::from(error)
        }
    })
}

fn read_directories(
    reader: &mut impl Read,
    dir_count: usize,
    remaining: &mut u64,
) -> ZResult<Vec<String>> {
    let mut directories = Vec::with_capacity(dir_count);
    let mut len_buf = [0u8; 4];
    for _ in 0..dir_count {
        if *remaining < 4 {
            return Err(Status::invalid_argument("truncated source index sidecar"));
        }
        read_exact_invalid(reader, &mut len_buf)?;
        *remaining -= 4;
        let len = u32::from_le_bytes(len_buf) as usize;
        if (len as u64) > *remaining {
            return Err(Status::invalid_argument("truncated source index sidecar"));
        }
        let mut bytes = vec![0u8; len];
        read_exact_invalid(reader, &mut bytes)?;
        *remaining -= len as u64;
        let dir = String::from_utf8(bytes).map_err(|e| Status::invalid_argument(e.to_string()))?;
        directories.push(dir);
    }
    Ok(directories)
}

fn decode_metas(
    reader: &mut impl Read,
    source_count: usize,
    dir_count: usize,
    id_blob: &str,
    sources_file_len: u64,
) -> ZResult<(Vec<SourceMeta>, Vec<u32>)> {
    let mut raw = vec![0u8; source_count * META_RECORD_BYTES];
    read_exact_invalid(reader, &mut raw)?;
    let mut metas = Vec::with_capacity(source_count);
    let mut dir_counts = vec![0u32; dir_count];
    let mut id_start = 0usize;
    for chunk in raw.chunks_exact(META_RECORD_BYTES) {
        let line_offset = u64::from_le_bytes([
            chunk[0], chunk[1], chunk[2], chunk[3], chunk[4], chunk[5], chunk[6], chunk[7],
        ]);
        let line_len = u32::from_le_bytes([chunk[8], chunk[9], chunk[10], chunk[11]]);
        let doc_len = u32::from_le_bytes([chunk[12], chunk[13], chunk[14], chunk[15]]);
        let dir_id = u32::from_le_bytes([chunk[16], chunk[17], chunk[18], chunk[19]]);
        let id_len = u32::from_le_bytes([chunk[20], chunk[21], chunk[22], chunk[23]]);
        let has_date = chunk[24];
        let raw_date = i64::from_le_bytes([
            chunk[25], chunk[26], chunk[27], chunk[28], chunk[29], chunk[30], chunk[31], chunk[32],
        ]);
        let date_ms = match has_date {
            0 => None,
            1 => Some(raw_date),
            _ => return Err(Status::invalid_argument("corrupt source date flag")),
        };
        let Some(dir_slot) = dir_counts.get_mut(dir_id as usize) else {
            return Err(Status::invalid_argument("corrupt source directory id"));
        };
        *dir_slot += 1;
        let line_end = line_offset
            .checked_add(u64::from(line_len))
            .ok_or_else(|| Status::invalid_argument("corrupt source line offset"))?;
        if line_end > sources_file_len {
            return Err(Status::invalid_argument("corrupt source line bounds"));
        }
        let id_end = id_start
            .checked_add(id_len as usize)
            .ok_or_else(|| Status::invalid_argument("corrupt source id length"))?;
        if id_end > id_blob.len() || !id_blob.is_char_boundary(id_end) {
            return Err(Status::invalid_argument("corrupt source id bounds"));
        }
        metas.push(SourceMeta {
            line_offset,
            line_len,
            doc_len,
            dir_id,
            id_start,
            id_len,
            date_ms,
        });
        id_start = id_end;
    }
    if id_start != id_blob.len() {
        return Err(Status::invalid_argument(
            "source id blob length does not match metadata",
        ));
    }
    Ok((metas, dir_counts))
}

fn decode_sorted_by_id(
    reader: &mut impl Read,
    source_count: usize,
    metas: &[SourceMeta],
    id_blob: &str,
) -> ZResult<Vec<u32>> {
    let mut raw = vec![0u8; source_count * 4];
    read_exact_invalid(reader, &mut raw)?;
    let mut sorted = Vec::with_capacity(source_count);
    for chunk in raw.chunks_exact(4) {
        let ord = u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
        if (ord as usize) >= source_count {
            return Err(Status::invalid_argument("corrupt sorted source ordinal"));
        }
        if let Some(&prev) = sorted.last() {
            if (metas[prev as usize].id(id_blob), Reverse(prev))
                >= (metas[ord as usize].id(id_blob), Reverse(ord))
            {
                return Err(Status::invalid_argument("unsorted source index sidecar"));
            }
        }
        sorted.push(ord);
    }
    Ok(sorted)
}
