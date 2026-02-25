//! Primary key → doc_id mapping backed by RocksDB

use std::path::Path;
use std::fs;
use std::path::PathBuf;
use rocksdb::{DB, Options, checkpoint::Checkpoint};
use byteorder::{LittleEndian, ReadBytesExt, WriteBytesExt};
use finch_types::{Status, ZResult};

pub struct RocksDbIdMap {
    db: DB,
    path: PathBuf,
}

impl RocksDbIdMap {
    pub fn open(path: &Path) -> ZResult<Self> {
        let mut opts = Options::default();
        opts.create_if_missing(true);
        opts.set_compression_type(rocksdb::DBCompressionType::Lz4);
        let db = DB::open(&opts, path).map_err(|e| Status::io_error(e.to_string()))?;
        Ok(RocksDbIdMap { db, path: path.to_path_buf() })
    }

    pub fn open_read_only(path: &Path) -> ZResult<Self> {
        let mut opts = Options::default();
        let db = DB::open_for_read_only(&opts, path, false)
            .map_err(|e| Status::io_error(e.to_string()))?;
        Ok(RocksDbIdMap { db, path: path.to_path_buf() })
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    pub fn insert(&self, pk: &str, doc_id: u64) -> ZResult<()> {
        let mut val = [0u8; 8];
        val.as_mut().write_u64::<LittleEndian>(doc_id).unwrap();
        self.db.put(pk.as_bytes(), &val)
            .map_err(|e| Status::io_error(e.to_string()))
    }

    pub fn get(&self, pk: &str) -> ZResult<Option<u64>> {
        match self.db.get(pk.as_bytes()).map_err(|e| Status::io_error(e.to_string()))? {
            None => Ok(None),
            Some(bytes) => {
                if bytes.len() < 8 {
                    return Err(Status::internal("corrupted id map entry"));
                }
                let mut cur = std::io::Cursor::new(&bytes);
                Ok(Some(cur.read_u64::<LittleEndian>().map_err(|e| Status::io_error(e.to_string()))?))
            }
        }
    }

    pub fn delete(&self, pk: &str) -> ZResult<()> {
        self.db.delete(pk.as_bytes()).map_err(|e| Status::io_error(e.to_string()))
    }

    pub fn multi_get(&self, pks: &[&str]) -> ZResult<Vec<Option<u64>>> {
        let keys: Vec<&[u8]> = pks.iter().map(|pk| pk.as_bytes()).collect();
        let results = self.db.multi_get(keys);
        results.into_iter().map(|r| {
            match r.map_err(|e| Status::io_error(e.to_string()))? {
                None => Ok(None),
                Some(bytes) => {
                    if bytes.len() < 8 {
                        return Err(Status::internal("corrupted id map entry"));
                    }
                    let mut cur = std::io::Cursor::new(&bytes);
                    Ok(Some(cur.read_u64::<LittleEndian>().map_err(|e| Status::io_error(e.to_string()))?))
                }
            }
        }).collect()
    }

    /// Create a RocksDB checkpoint at `dest_path` — a hard-linked, consistent
    /// point-in-time snapshot.
    pub fn create_snapshot(&self, dest_path: &Path) -> ZResult<()> {
        let cp = Checkpoint::new(&self.db)
            .map_err(|e| Status::io_error(e.to_string()))?;
        cp.create_checkpoint(dest_path)
            .map_err(|e| Status::io_error(e.to_string()))?;

        // Best-effort durability: ensure directory entries for the checkpoint are persisted.
        // (The collection manifest is synced separately; this covers the checkpoint dir itself.)
        let _ = fs::File::open(dest_path).and_then(|d| d.sync_all());
        if let Some(parent) = dest_path.parent() {
            let _ = fs::File::open(parent).and_then(|d| d.sync_all());
        }
        Ok(())
    }

    /// Iterate all (pk, doc_id) pairs
    pub fn iter_all(&self) -> impl Iterator<Item = (String, u64)> + '_ {
        self.db.iterator(rocksdb::IteratorMode::Start)
            .filter_map(|r| r.ok())
            .filter_map(|(k, v)| {
                let pk = String::from_utf8(k.to_vec()).ok()?;
                if v.len() < 8 { return None; }
                let mut cur = std::io::Cursor::new(&v);
                let doc_id = cur.read_u64::<LittleEndian>().ok()?;
                Some((pk, doc_id))
            })
    }
}
