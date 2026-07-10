//! WAL record file: fixed header + length/crc framed records.
//!
//! - 64-byte header (version + reserved)
//! - record format: [u32 length][u32 crc32c][payload bytes]
//! - `next()` stops and returns empty on any corruption/truncation
//! - optional auto-flush every N appended records

use std::fs;
use std::io::{BufReader, BufWriter, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::OnceLock;

use finch_types::{Status, ZResult};

pub(crate) const WAL_HEADER_SIZE: usize = 64;
pub(crate) const WAL_MAX_RECORD_SIZE: usize = 4 * 1024 * 1024;

#[derive(Clone, Copy, Debug)]
pub(crate) struct WalFileOptions {
    pub(crate) create_new: bool,
    /// fsync every N appended records (0 disables auto flush).
    pub(crate) max_docs_wal_flush: u32,
}

impl Default for WalFileOptions {
    fn default() -> Self {
        WalFileOptions {
            create_new: false,
            max_docs_wal_flush: 0,
        }
    }
}

fn crc32c_table() -> &'static [u32; 256] {
    static TABLE: OnceLock<[u32; 256]> = OnceLock::new();
    TABLE.get_or_init(|| {
        let mut table = [0u32; 256];
        // CRC32C (Castagnoli) reversed polynomial.
        let poly = 0x82F63B78u32;
        for (i, slot) in table.iter_mut().enumerate() {
            let mut crc = i as u32;
            for _ in 0..8 {
                crc = if (crc & 1) != 0 {
                    poly ^ (crc >> 1)
                } else {
                    crc >> 1
                };
            }
            *slot = crc;
        }
        table
    })
}

/// CRC32C hash with caller-provided initial crc (no final xor).
fn crc32c_hash(data: &[u8], mut crc: u32) -> u32 {
    let table = crc32c_table();
    for &b in data {
        let idx = ((crc as u8) ^ b) as usize;
        crc = table[idx] ^ (crc >> 8);
    }
    crc
}

#[derive(Debug)]
pub(crate) struct WalRecordFileWriter {
    #[allow(dead_code)]
    path: PathBuf,
    writer: BufWriter<fs::File>,
    max_docs_wal_flush: u32,
    docs_since_fsync: u32,
}

impl WalRecordFileWriter {
    pub(crate) fn open(path: PathBuf, opts: WalFileOptions) -> ZResult<Self> {
        if opts.create_new {
            if path.exists() {
                return Err(Status::io_error(format!(
                    "WAL create_new failed: file already exists at {}",
                    path.display()
                )));
            }
            let mut file = fs::OpenOptions::new()
                .create_new(true)
                .write(true)
                .read(true)
                .open(&path)
                .map_err(|e| Status::io_error(e.to_string()))?;
            // 64-byte header: version=0, reserved=0
            file.write_all(&[0u8; WAL_HEADER_SIZE])
                .map_err(|e| Status::io_error(e.to_string()))?;
            file.flush().map_err(|e| Status::io_error(e.to_string()))?;
            let _ = file.sync_all();
            // Seek to end for appends.
            file.seek(SeekFrom::End(0))
                .map_err(|e| Status::io_error(e.to_string()))?;
            Ok(WalRecordFileWriter {
                path,
                writer: BufWriter::new(file),
                max_docs_wal_flush: opts.max_docs_wal_flush,
                docs_since_fsync: 0,
            })
        } else {
            if !path.exists() {
                return Err(Status::io_error(format!(
                    "WAL open failed: file does not exist at {}",
                    path.display()
                )));
            }
            let mut file = fs::OpenOptions::new()
                .read(true)
                .write(true)
                .open(&path)
                .map_err(|e| Status::io_error(e.to_string()))?;
            // Append mode: seek to end.
            file.seek(SeekFrom::End(0))
                .map_err(|e| Status::io_error(e.to_string()))?;
            Ok(WalRecordFileWriter {
                path,
                writer: BufWriter::new(file),
                max_docs_wal_flush: opts.max_docs_wal_flush,
                docs_since_fsync: 0,
            })
        }
    }

    #[allow(dead_code)]
    pub(crate) fn path(&self) -> &Path {
        &self.path
    }

    pub(crate) fn append(&mut self, data: &[u8]) -> ZResult<()> {
        if data.is_empty() || data.len() > WAL_MAX_RECORD_SIZE {
            return Err(Status::invalid_argument(format!(
                "WAL record size out of range: {} bytes",
                data.len()
            )));
        }

        let len_u32: u32 = data
            .len()
            .try_into()
            .map_err(|_| Status::invalid_argument("WAL record too large"))?;
        let crc = crc32c_hash(data, 0);

        self.writer
            .write_all(&len_u32.to_le_bytes())
            .map_err(|e| Status::io_error(e.to_string()))?;
        self.writer
            .write_all(&crc.to_le_bytes())
            .map_err(|e| Status::io_error(e.to_string()))?;
        self.writer
            .write_all(data)
            .map_err(|e| Status::io_error(e.to_string()))?;

        if self.max_docs_wal_flush != 0 {
            self.docs_since_fsync = self.docs_since_fsync.saturating_add(1);
            if self.docs_since_fsync >= self.max_docs_wal_flush {
                let _ = self.flush_fsync();
                self.docs_since_fsync = 0;
            }
        }

        Ok(())
    }

    /// Flush buffered writes to the OS (no durability guarantee).
    pub(crate) fn flush_buffer(&mut self) -> ZResult<()> {
        self.writer
            .flush()
            .map_err(|e| Status::io_error(e.to_string()))
    }

    /// `flush()` is durable (fsync).
    pub(crate) fn flush_fsync(&mut self) -> ZResult<()> {
        self.writer
            .flush()
            .map_err(|e| Status::io_error(e.to_string()))?;
        self.writer
            .get_ref()
            .sync_all()
            .map_err(|e| Status::io_error(e.to_string()))?;
        Ok(())
    }

    #[allow(dead_code)]
    pub(crate) fn close(mut self) -> ZResult<()> {
        let _ = self.flush_fsync();
        Ok(())
    }

    #[allow(dead_code)]
    pub(crate) fn remove(mut self) -> ZResult<()> {
        let _ = self.flush_fsync();
        let path = self.path.clone();
        drop(self);
        let _ = fs::remove_file(&path);
        Ok(())
    }

    #[allow(dead_code)]
    pub(crate) fn has_record(&self) -> bool {
        fs::metadata(&self.path)
            .map(|m| m.len() as usize > WAL_HEADER_SIZE)
            .unwrap_or(false)
    }
}

pub(crate) struct WalRecordFileReader {
    path: PathBuf,
    reader: BufReader<fs::File>,
    done: bool,
}

impl WalRecordFileReader {
    pub(crate) fn open(path: PathBuf) -> ZResult<Self> {
        if !path.exists() {
            return Err(Status::io_error(format!(
                "WAL open failed: file does not exist at {}",
                path.display()
            )));
        }
        let file = fs::OpenOptions::new()
            .read(true)
            .open(&path)
            .map_err(|e| Status::io_error(e.to_string()))?;
        Ok(WalRecordFileReader {
            path,
            reader: BufReader::new(file),
            done: false,
        })
    }

    pub(crate) fn prepare_for_read(&mut self) -> ZResult<()> {
        self.reader
            .get_mut()
            .seek(SeekFrom::Start(0))
            .map_err(|e| Status::io_error(e.to_string()))?;
        let mut header = [0u8; WAL_HEADER_SIZE];
        self.reader
            .read_exact(&mut header)
            .map_err(|e| Status::io_error(e.to_string()))?;
        // Version is the first 8 bytes (little-endian).
        let mut v = [0u8; 8];
        v.copy_from_slice(&header[..8]);
        let version = u64::from_le_bytes(v);
        if version != 0 {
            return Err(Status::io_error(format!(
                "unsupported WAL version {} in {}",
                version,
                self.path.display()
            )));
        }
        self.done = false;
        Ok(())
    }

    /// returns empty vec on EOF or read/corruption error.
    pub(crate) fn next(&mut self) -> Vec<u8> {
        if self.done {
            return Vec::new();
        }

        let mut len_bytes = [0u8; 4];
        let mut filled = 0usize;
        while filled < len_bytes.len() {
            match self.reader.read(&mut len_bytes[filled..]) {
                Ok(0) => {
                    // EOF: clean if we haven't read anything, otherwise truncated.
                    self.done = true;
                    return Vec::new();
                }
                Ok(n) => {
                    filled += n;
                }
                Err(_) => {
                    self.done = true;
                    return Vec::new();
                }
            }
        }

        let length = u32::from_le_bytes(len_bytes) as usize;
        let mut crc_bytes = [0u8; 4];
        if self.reader.read_exact(&mut crc_bytes).is_err() {
            self.done = true;
            return Vec::new();
        }
        let expected_crc = u32::from_le_bytes(crc_bytes);

        if length == 0 || length > WAL_MAX_RECORD_SIZE {
            self.done = true;
            return Vec::new();
        }

        let mut content = vec![0u8; length];
        if self.reader.read_exact(&mut content).is_err() {
            self.done = true;
            return Vec::new();
        }

        let got_crc = crc32c_hash(&content, 0);
        if got_crc != expected_crc {
            self.done = true;
            return Vec::new();
        }

        content
    }

    #[allow(dead_code)]
    pub(crate) fn close(self) -> ZResult<()> {
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tmp_path(name: &str) -> PathBuf {
        let mut p = std::env::temp_dir();
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        p.push(format!("finch_wal_record_file_test_{}_{}.wal", name, nanos));
        p
    }

    #[test]
    fn referenceish_general_append_reopen_read() {
        let path = tmp_path("general");
        let mut wal = WalRecordFileWriter::open(
            path.clone(),
            WalFileOptions {
                create_new: true,
                max_docs_wal_flush: 0,
            },
        )
        .unwrap();

        for _ in 0..100 {
            wal.append(b"hello").unwrap();
        }
        wal.flush_fsync().unwrap();
        wal.close().unwrap();

        // reopen and append 100..200
        let mut wal = WalRecordFileWriter::open(
            path.clone(),
            WalFileOptions {
                create_new: false,
                max_docs_wal_flush: 1,
            },
        )
        .unwrap();
        for i in 100..200 {
            wal.append(format!("hello{}", i).as_bytes()).unwrap();
        }
        wal.flush_fsync().unwrap();
        wal.close().unwrap();

        // reopen and append 200..300
        let mut wal = WalRecordFileWriter::open(
            path.clone(),
            WalFileOptions {
                create_new: false,
                max_docs_wal_flush: 1,
            },
        )
        .unwrap();
        for i in 200..300 {
            wal.append(format!("hello{}", i).as_bytes()).unwrap();
        }
        wal.flush_fsync().unwrap();
        wal.close().unwrap();

        // reopen and append 300..400 in "batch" mode
        let mut wal = WalRecordFileWriter::open(
            path.clone(),
            WalFileOptions {
                create_new: false,
                max_docs_wal_flush: 10,
            },
        )
        .unwrap();
        for i in 300..400 {
            wal.append(format!("hello{}", i).as_bytes()).unwrap();
        }
        wal.flush_fsync().unwrap();
        wal.close().unwrap();

        // read
        let mut reader = WalRecordFileReader::open(path.clone()).unwrap();
        reader.prepare_for_read().unwrap();
        let mut idx = 0u32;
        loop {
            let rec = reader.next();
            if rec.is_empty() {
                break;
            }
            let s = String::from_utf8(rec).unwrap();
            if idx < 100 {
                assert_eq!(s, "hello");
            } else {
                assert_eq!(s, format!("hello{}", idx));
            }
            idx += 1;
        }
        assert_eq!(idx, 400);
        reader.close().unwrap();
        let _ = fs::remove_file(path);
    }

    #[test]
    fn referenceish_multi_thread_append_and_read_count() {
        let path = tmp_path("mt");
        let wal = WalRecordFileWriter::open(
            path.clone(),
            WalFileOptions {
                create_new: true,
                max_docs_wal_flush: 1,
            },
        )
        .unwrap();
        let wal = std::sync::Arc::new(std::sync::Mutex::new(wal));

        let threads = 10usize;
        let total = 10_000usize;
        let chunk = total / threads;
        let mut handles = Vec::new();
        for t in 0..threads {
            let wal = wal.clone();
            let start = t * chunk;
            let end = if t + 1 == threads {
                total
            } else {
                (t + 1) * chunk
            };
            handles.push(std::thread::spawn(move || {
                for i in start..end {
                    let rec = format!("hello{}", i);
                    wal.lock().unwrap().append(rec.as_bytes()).unwrap();
                }
            }));
        }
        for h in handles {
            h.join().unwrap();
        }
        wal.lock().unwrap().flush_fsync().unwrap();
        drop(wal);

        // reopen for batch mode and append 10_000..20_000
        let wal = WalRecordFileWriter::open(
            path.clone(),
            WalFileOptions {
                create_new: false,
                max_docs_wal_flush: 1000,
            },
        )
        .unwrap();
        let wal = std::sync::Arc::new(std::sync::Mutex::new(wal));
        let total = 10_000usize;
        let chunk = total / threads;
        let mut handles = Vec::new();
        for t in 0..threads {
            let wal = wal.clone();
            let start = 10_000 + t * chunk;
            let end = if t + 1 == threads {
                20_000
            } else {
                10_000 + (t + 1) * chunk
            };
            handles.push(std::thread::spawn(move || {
                for i in start..end {
                    let rec = format!("hello{}", i);
                    wal.lock().unwrap().append(rec.as_bytes()).unwrap();
                }
            }));
        }
        for h in handles {
            h.join().unwrap();
        }
        wal.lock().unwrap().flush_fsync().unwrap();
        drop(wal);

        // reopen with auto flush disabled and append 20_000..30_000
        let wal = WalRecordFileWriter::open(
            path.clone(),
            WalFileOptions {
                create_new: false,
                max_docs_wal_flush: 0,
            },
        )
        .unwrap();
        let wal = std::sync::Arc::new(std::sync::Mutex::new(wal));
        let total = 10_000usize;
        let chunk = total / threads;
        let mut handles = Vec::new();
        for t in 0..threads {
            let wal = wal.clone();
            let start = 20_000 + t * chunk;
            let end = if t + 1 == threads {
                30_000
            } else {
                20_000 + (t + 1) * chunk
            };
            handles.push(std::thread::spawn(move || {
                for i in start..end {
                    let rec = format!("hello{}", i);
                    wal.lock().unwrap().append(rec.as_bytes()).unwrap();
                }
            }));
        }
        for h in handles {
            h.join().unwrap();
        }
        wal.lock().unwrap().flush_fsync().unwrap();
        drop(wal);

        let mut reader = WalRecordFileReader::open(path.clone()).unwrap();
        reader.prepare_for_read().unwrap();
        let mut count = 0u32;
        loop {
            let rec = reader.next();
            if rec.is_empty() {
                break;
            }
            count += 1;
        }
        assert_eq!(count, 30_000);
        let _ = fs::remove_file(path);
    }

    #[test]
    fn referenceish_boundary_conditions() {
        let path = tmp_path("boundary");

        // empty file read
        let wal = WalRecordFileWriter::open(
            path.clone(),
            WalFileOptions {
                create_new: true,
                max_docs_wal_flush: 1,
            },
        )
        .unwrap();
        wal.close().unwrap();
        let mut reader = WalRecordFileReader::open(path.clone()).unwrap();
        reader.prepare_for_read().unwrap();
        let mut count = 0u32;
        while !reader.next().is_empty() {
            count += 1;
        }
        assert_eq!(count, 0);
        let _ = fs::remove_file(&path);

        // write and read binary payload
        let mut wal = WalRecordFileWriter::open(
            path.clone(),
            WalFileOptions {
                create_new: true,
                max_docs_wal_flush: 1,
            },
        )
        .unwrap();
        wal.append(&[0, 1, 2, 3]).unwrap();
        wal.flush_fsync().unwrap();
        wal.close().unwrap();
        let mut reader = WalRecordFileReader::open(path.clone()).unwrap();
        reader.prepare_for_read().unwrap();
        let rec = reader.next();
        assert_eq!(rec, vec![0, 1, 2, 3]);
        assert!(reader.next().is_empty());
        let _ = fs::remove_file(&path);

        // write very large record 4MB
        let mut big = vec![0u8; WAL_MAX_RECORD_SIZE];
        for (i, b) in big.iter_mut().enumerate() {
            *b = (i % 256) as u8;
        }
        let mut wal = WalRecordFileWriter::open(
            path.clone(),
            WalFileOptions {
                create_new: true,
                max_docs_wal_flush: 1,
            },
        )
        .unwrap();
        wal.append(&big).unwrap();
        wal.flush_fsync().unwrap();
        wal.close().unwrap();
        let mut reader = WalRecordFileReader::open(path.clone()).unwrap();
        reader.prepare_for_read().unwrap();
        let got = reader.next();
        assert_eq!(got.len(), WAL_MAX_RECORD_SIZE);
        assert_eq!(got, big);
        let _ = fs::remove_file(&path);

        // batch model 100, just add 99 record and close
        let mut wal = WalRecordFileWriter::open(
            path.clone(),
            WalFileOptions {
                create_new: true,
                max_docs_wal_flush: 100,
            },
        )
        .unwrap();
        for i in 0..99u32 {
            wal.append(format!("hello{}", i).as_bytes()).unwrap();
        }
        wal.flush_fsync().unwrap();
        wal.close().unwrap();
        let mut reader = WalRecordFileReader::open(path.clone()).unwrap();
        reader.prepare_for_read().unwrap();
        let mut idx = 0u32;
        loop {
            let rec = reader.next();
            if rec.is_empty() {
                break;
            }
            assert_eq!(String::from_utf8(rec).unwrap(), format!("hello{}", idx));
            idx += 1;
        }
        assert_eq!(idx, 99);
        let _ = fs::remove_file(&path);
    }

    #[test]
    fn referenceish_not_exist_open_errors() {
        let path = tmp_path("notexist");
        let err = WalRecordFileWriter::open(
            path,
            WalFileOptions {
                create_new: false,
                max_docs_wal_flush: 0,
            },
        )
        .unwrap_err();
        assert_eq!(err.code, finch_types::StatusCode::IoError);
    }

    #[test]
    fn referenceish_corruption_cases_stop_at_first_error() {
        let path = tmp_path("corrupt");

        // write 10 records ("hello")
        {
            let mut wal = WalRecordFileWriter::open(
                path.clone(),
                WalFileOptions {
                    create_new: true,
                    max_docs_wal_flush: 1,
                },
            )
            .unwrap();
            for _ in 0..10 {
                wal.append(b"hello").unwrap();
            }
            wal.flush_fsync().unwrap();
            wal.close().unwrap();
        }

        // destroy first record payload bytes
        {
            let mut f = fs::OpenOptions::new()
                .read(true)
                .write(true)
                .open(&path)
                .unwrap();
            f.seek(SeekFrom::Start((WAL_HEADER_SIZE + 8) as u64))
                .unwrap();
            f.write_all(b"nihao").unwrap();
            f.flush().unwrap();
            let _ = f.sync_all();
        }
        {
            let mut r = WalRecordFileReader::open(path.clone()).unwrap();
            r.prepare_for_read().unwrap();
            let mut idx = 0u32;
            while !r.next().is_empty() {
                idx += 1;
            }
            assert_eq!(idx, 0);
        }

        // rewrite clean WAL
        {
            let _ = fs::remove_file(&path);
            let mut wal = WalRecordFileWriter::open(
                path.clone(),
                WalFileOptions {
                    create_new: true,
                    max_docs_wal_flush: 1,
                },
            )
            .unwrap();
            for _ in 0..10 {
                wal.append(b"hello").unwrap();
            }
            wal.flush_fsync().unwrap();
            wal.close().unwrap();
        }

        // destroy middle record (6th record payload)
        {
            let mut f = fs::OpenOptions::new()
                .read(true)
                .write(true)
                .open(&path)
                .unwrap();
            let offset = WAL_HEADER_SIZE + (13 * 5) + 8;
            f.seek(SeekFrom::Start(offset as u64)).unwrap();
            f.write_all(b"nihao").unwrap();
            f.flush().unwrap();
            let _ = f.sync_all();
        }
        {
            let mut r = WalRecordFileReader::open(path.clone()).unwrap();
            r.prepare_for_read().unwrap();
            let mut idx = 0u32;
            while !r.next().is_empty() {
                idx += 1;
            }
            assert_eq!(idx, 5);
        }

        // rewrite clean WAL
        {
            let _ = fs::remove_file(&path);
            let mut wal = WalRecordFileWriter::open(
                path.clone(),
                WalFileOptions {
                    create_new: true,
                    max_docs_wal_flush: 1,
                },
            )
            .unwrap();
            for _ in 0..10 {
                wal.append(b"hello").unwrap();
            }
            wal.flush_fsync().unwrap();
            wal.close().unwrap();
        }

        // truncate last record
        {
            let m = fs::metadata(&path).unwrap();
            fs::OpenOptions::new()
                .write(true)
                .open(&path)
                .unwrap()
                .set_len(m.len() - 4)
                .unwrap();
        }
        {
            let mut r = WalRecordFileReader::open(path.clone()).unwrap();
            r.prepare_for_read().unwrap();
            let mut idx = 0u32;
            while !r.next().is_empty() {
                idx += 1;
            }
            assert_eq!(idx, 9);
        }

        // rewrite clean WAL
        {
            let _ = fs::remove_file(&path);
            let mut wal = WalRecordFileWriter::open(
                path.clone(),
                WalFileOptions {
                    create_new: true,
                    max_docs_wal_flush: 1,
                },
            )
            .unwrap();
            for _ in 0..10 {
                wal.append(b"hello").unwrap();
            }
            wal.flush_fsync().unwrap();
            wal.close().unwrap();
        }

        // length too small
        {
            let mut f = fs::OpenOptions::new()
                .read(true)
                .write(true)
                .open(&path)
                .unwrap();
            f.seek(SeekFrom::Start(WAL_HEADER_SIZE as u64)).unwrap();
            f.write_all(&(2u32).to_le_bytes()).unwrap();
            f.flush().unwrap();
            let _ = f.sync_all();
        }
        {
            let mut r = WalRecordFileReader::open(path.clone()).unwrap();
            r.prepare_for_read().unwrap();
            let mut idx = 0u32;
            while !r.next().is_empty() {
                idx += 1;
            }
            assert_eq!(idx, 0);
        }

        // rewrite clean WAL
        {
            let _ = fs::remove_file(&path);
            let mut wal = WalRecordFileWriter::open(
                path.clone(),
                WalFileOptions {
                    create_new: true,
                    max_docs_wal_flush: 1,
                },
            )
            .unwrap();
            for _ in 0..10 {
                wal.append(b"hello").unwrap();
            }
            wal.flush_fsync().unwrap();
            wal.close().unwrap();
        }

        // length too big for file size (but still <= max record size)
        {
            let mut f = fs::OpenOptions::new()
                .read(true)
                .write(true)
                .open(&path)
                .unwrap();
            f.seek(SeekFrom::Start(WAL_HEADER_SIZE as u64)).unwrap();
            f.write_all(&(200u32).to_le_bytes()).unwrap();
            f.flush().unwrap();
            let _ = f.sync_all();
        }
        {
            let mut r = WalRecordFileReader::open(path.clone()).unwrap();
            r.prepare_for_read().unwrap();
            let mut idx = 0u32;
            while !r.next().is_empty() {
                idx += 1;
            }
            assert_eq!(idx, 0);
        }

        // rewrite clean WAL
        {
            let _ = fs::remove_file(&path);
            let mut wal = WalRecordFileWriter::open(
                path.clone(),
                WalFileOptions {
                    create_new: true,
                    max_docs_wal_flush: 1,
                },
            )
            .unwrap();
            for _ in 0..10 {
                wal.append(b"hello").unwrap();
            }
            wal.flush_fsync().unwrap();
            wal.close().unwrap();
        }

        // CRC error in second record
        {
            let mut f = fs::OpenOptions::new()
                .read(true)
                .write(true)
                .open(&path)
                .unwrap();
            let crc_offset = WAL_HEADER_SIZE + 17;
            f.seek(SeekFrom::Start(crc_offset as u64)).unwrap();
            f.write_all(&(123u32).to_le_bytes()).unwrap();
            f.flush().unwrap();
            let _ = f.sync_all();
        }
        {
            let mut r = WalRecordFileReader::open(path.clone()).unwrap();
            r.prepare_for_read().unwrap();
            let mut idx = 0u32;
            while !r.next().is_empty() {
                idx += 1;
            }
            assert_eq!(idx, 1);
        }

        let _ = fs::remove_file(&path);
    }
}
