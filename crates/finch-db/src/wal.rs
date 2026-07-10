//! Write-ahead log (WAL) for crash recovery.

use std::fs;
use std::io::{BufRead, BufReader, BufWriter, Read, Write};
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

use finch_types::{Doc, Status, ZResult};

mod record_file;
use record_file::{WalFileOptions, WalRecordFileReader, WalRecordFileWriter, WAL_HEADER_SIZE};

#[derive(Serialize, Deserialize, Debug)]
pub(crate) enum WalOp {
    Insert,
    Upsert,
    Update,
    Delete,
}

#[derive(Serialize, Deserialize, Debug)]
pub(crate) struct WalEntry {
    pub(crate) op: WalOp,
    pub(crate) doc_id: u64,
    /// When replacing an existing document (update/upsert), this is the prior
    /// doc_id that must be tombstoned in the delete bitmap. This differs from
    /// `WalOp::Delete`, which also removes the PK mapping.
    #[serde(default)]
    pub(crate) prev_doc_id: Option<u64>,
    pub(crate) pk: String,
    pub(crate) doc: Option<Doc>,
}

pub(crate) struct Wal {
    writer: WalWriter,
    path: PathBuf,
    flush_every_docs: u32,
    fsync_every_docs: u32,
    docs_since_flush: u32,
    docs_since_fsync: u32, // legacy jsonl only
}

enum WalWriter {
    Binary(WalRecordFileWriter),
    LegacyJsonl(BufWriter<fs::File>),
}

fn looks_like_binary_wal(path: &Path) -> bool {
    let Ok(meta) = fs::metadata(path) else {
        return false;
    };
    if (meta.len() as usize) < WAL_HEADER_SIZE {
        return false;
    }
    let Ok(mut f) = fs::File::open(path) else {
        return false;
    };
    let mut first8 = [0u8; 8];
    if f.read_exact(&mut first8).is_err() {
        return false;
    }
    first8 == [0u8; 8]
}

impl Wal {
    pub(crate) fn open(
        path: PathBuf,
        flush_every_docs: u32,
        fsync_every_docs: u32,
    ) -> ZResult<Self> {
        let writer = if path.exists() {
            let meta = fs::metadata(&path).map_err(|e| Status::io_error(e.to_string()))?;
            if (meta.len() as usize) < WAL_HEADER_SIZE {
                // Corrupted/incomplete file. Best-effort: reset to a fresh
                // binary WAL so subsequent writes are recoverable.
                let _ = fs::remove_file(&path);
                WalWriter::Binary(WalRecordFileWriter::open(
                    path.clone(),
                    WalFileOptions {
                        create_new: true,
                        max_docs_wal_flush: fsync_every_docs,
                    },
                )?)
            } else if looks_like_binary_wal(&path) {
                WalWriter::Binary(WalRecordFileWriter::open(
                    path.clone(),
                    WalFileOptions {
                        create_new: false,
                        max_docs_wal_flush: fsync_every_docs,
                    },
                )?)
            } else {
                let file = fs::OpenOptions::new()
                    .create(true)
                    .append(true)
                    .open(&path)
                    .map_err(|e| Status::io_error(e.to_string()))?;
                WalWriter::LegacyJsonl(BufWriter::new(file))
            }
        } else {
            WalWriter::Binary(WalRecordFileWriter::open(
                path.clone(),
                WalFileOptions {
                    create_new: true,
                    max_docs_wal_flush: fsync_every_docs,
                },
            )?)
        };
        Ok(Wal {
            writer,
            path,
            flush_every_docs,
            fsync_every_docs,
            docs_since_flush: 0,
            docs_since_fsync: 0,
        })
    }

    pub(crate) fn append(&mut self, entry: &WalEntry) -> ZResult<()> {
        let json = serde_json::to_vec(entry).map_err(|e| Status::io_error(e.to_string()))?;
        match &mut self.writer {
            WalWriter::Binary(w) => {
                w.append(&json)?;
            }
            WalWriter::LegacyJsonl(w) => {
                w.write_all(&json)
                    .map_err(|e| Status::io_error(e.to_string()))?;
                w.write_all(b"\n")
                    .map_err(|e| Status::io_error(e.to_string()))?;
                self.docs_since_fsync = self.docs_since_fsync.saturating_add(1);
            }
        }
        self.docs_since_flush = self.docs_since_flush.saturating_add(1);

        if self.flush_every_docs > 0 && self.docs_since_flush >= self.flush_every_docs {
            match &mut self.writer {
                WalWriter::Binary(w) => w.flush_buffer()?,
                WalWriter::LegacyJsonl(w) => {
                    w.flush().map_err(|e| Status::io_error(e.to_string()))?
                }
            }
            self.docs_since_flush = 0;
        }

        if self.fsync_every_docs > 0 {
            if let WalWriter::LegacyJsonl(w) = &mut self.writer {
                if self.docs_since_fsync >= self.fsync_every_docs {
                    let _ = w.flush();
                    let _ = w.get_ref().sync_all();
                    self.docs_since_fsync = 0;
                }
            }
        }

        Ok(())
    }

    /// Replay WAL entries from disk.
    ///
    /// stop on the first malformed/truncated record. This is more
    /// conservative than "skip and continue" and is the safest crash-recovery posture
    /// where a corrupted record can desynchronize the stream and makes later
    /// records unsafe to interpret.
    pub(crate) fn replay(path: &Path) -> ZResult<Vec<WalEntry>> {
        if !path.exists() {
            return Ok(Vec::new());
        }
        if looks_like_binary_wal(path) {
            let mut reader = WalRecordFileReader::open(path.to_path_buf())?;
            // prepare_for_read validates header and positions cursor.
            if let Err(e) = reader.prepare_for_read() {
                tracing::warn!("failed to prepare binary WAL for replay: {}", e);
                return Ok(Vec::new());
            }
            let mut entries = Vec::new();
            loop {
                let rec = reader.next();
                if rec.is_empty() {
                    break;
                }
                match serde_json::from_slice::<WalEntry>(&rec) {
                    Ok(entry) => entries.push(entry),
                    Err(e) => {
                        tracing::warn!("stopping WAL replay at malformed entry: {}", e);
                        break;
                    }
                }
            }
            Ok(entries)
        } else {
            let file = fs::File::open(path).map_err(|e| Status::io_error(e.to_string()))?;
            let reader = BufReader::new(file);
            let mut entries = Vec::new();
            for line in reader.lines() {
                let line = line.map_err(|e| Status::io_error(e.to_string()))?;
                if line.trim().is_empty() {
                    continue;
                }
                match serde_json::from_str::<WalEntry>(&line) {
                    Ok(entry) => entries.push(entry),
                    Err(e) => {
                        tracing::warn!("stopping WAL replay at malformed entry: {}", e);
                        break;
                    }
                }
            }
            Ok(entries)
        }
    }

    pub(crate) fn switch_to(&mut self, new_path: PathBuf) -> ZResult<PathBuf> {
        match &mut self.writer {
            WalWriter::Binary(w) => {
                let _ = w.flush_fsync();
            }
            WalWriter::LegacyJsonl(w) => {
                let _ = w.flush();
                let _ = w.get_ref().sync_all();
            }
        }

        if new_path.exists() {
            let _ = fs::remove_file(&new_path);
        }
        let new_writer = WalWriter::Binary(WalRecordFileWriter::open(
            new_path.clone(),
            WalFileOptions {
                create_new: true,
                max_docs_wal_flush: self.fsync_every_docs,
            },
        )?);

        let old = std::mem::replace(&mut self.path, new_path);
        self.writer = new_writer;
        self.docs_since_flush = 0;
        self.docs_since_fsync = 0;
        Ok(old)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn temp_wal_path(name: &str) -> PathBuf {
        let mut p = std::env::temp_dir();
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        p.push(format!("finch_wal_test_{}_{}.log", name, nanos));
        p
    }

    #[test]
    fn test_replay_stops_on_first_malformed_line_like_reference() {
        let path = temp_wal_path("stop_on_malformed");

        let e1 = WalEntry {
            op: WalOp::Insert,
            doc_id: 1,
            prev_doc_id: None,
            pk: "p1".to_string(),
            doc: Some(Doc::new("p1").set("x", 1i32)),
        };
        let e2 = WalEntry {
            op: WalOp::Insert,
            doc_id: 2,
            prev_doc_id: None,
            pk: "p2".to_string(),
            doc: Some(Doc::new("p2").set("x", 2i32)),
        };

        let mut f = fs::File::create(&path).unwrap();
        writeln!(f, "{}", serde_json::to_string(&e1).unwrap()).unwrap();
        writeln!(f, "{{this is not valid json").unwrap();
        writeln!(f, "{}", serde_json::to_string(&e2).unwrap()).unwrap();
        drop(f);

        let got = Wal::replay(&path).unwrap();
        assert_eq!(got.len(), 1);
        assert_eq!(got[0].doc_id, 1);

        let _ = fs::remove_file(&path);
    }

    #[test]
    fn test_replay_stops_on_truncated_last_line_like_reference() {
        let path = temp_wal_path("stop_on_trunc");

        let e1 = WalEntry {
            op: WalOp::Insert,
            doc_id: 1,
            prev_doc_id: None,
            pk: "p1".to_string(),
            doc: Some(Doc::new("p1").set("x", 1i32)),
        };

        let mut f = fs::File::create(&path).unwrap();
        writeln!(f, "{}", serde_json::to_string(&e1).unwrap()).unwrap();
        write!(f, "{{\"op\":").unwrap(); // truncated JSON
        drop(f);

        let got = Wal::replay(&path).unwrap();
        assert_eq!(got.len(), 1);
        assert_eq!(got[0].doc_id, 1);

        let _ = fs::remove_file(&path);
    }

    #[test]
    fn test_binary_replay_stops_on_truncated_last_record_like_reference() {
        let path = temp_wal_path("binary_trunc");

        let mut wal = Wal::open(path.clone(), 1, 0).unwrap();
        let e1 = WalEntry {
            op: WalOp::Insert,
            doc_id: 1,
            prev_doc_id: None,
            pk: "p1".to_string(),
            doc: Some(Doc::new("p1").set("x", 1i32)),
        };
        let e2 = WalEntry {
            op: WalOp::Insert,
            doc_id: 2,
            prev_doc_id: None,
            pk: "p2".to_string(),
            doc: Some(Doc::new("p2").set("x", 2i32)),
        };
        wal.append(&e1).unwrap();
        wal.append(&e2).unwrap();
        drop(wal);

        let m = fs::metadata(&path).unwrap();
        fs::OpenOptions::new()
            .write(true)
            .open(&path)
            .unwrap()
            .set_len(m.len().saturating_sub(1))
            .unwrap();

        let got = Wal::replay(&path).unwrap();
        assert_eq!(got.len(), 1);
        assert_eq!(got[0].doc_id, 1);

        let _ = fs::remove_file(&path);
    }
}
