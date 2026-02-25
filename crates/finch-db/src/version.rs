//! Manifest-based version manager for collection metadata

use std::path::{Path, PathBuf};
use std::fs;
use std::sync::Arc;
use parking_lot::{Mutex, RwLock};
use finch_types::{CollectionSchema, Status, ZResult};
use finch_proto::manifest::{Manifest, SegmentMeta, CollectionSchema as MSchema};

const MANIFEST_PREFIX: &str = "manifest";
const MANIFEST_TMP: &str = "manifest.tmp";
const LEGACY_MANIFEST_FILE: &str = "MANIFEST";

/// Snapshot of collection state
#[derive(Debug, Clone)]
pub struct Version {
    pub schema: CollectionSchema,
    pub persisted_segments: Vec<PersistedSegmentVersion>,
    pub writing_segment_id: Option<u32>,
    pub id_map_suffix: u32,
    pub delete_suffix: u32,
    pub next_segment_id: u32,
    pub enable_mmap: bool,
}

#[derive(Debug, Clone)]
pub struct PersistedSegmentVersion {
    pub segment_id: u32,
    pub min_doc_id: u64,
    pub max_doc_id: u64,
    pub doc_count: u64,
    pub indexed_vector_fields: Vec<String>,
}

impl Version {
    pub fn new(schema: CollectionSchema, enable_mmap: bool) -> Self {
        Version {
            schema,
            persisted_segments: Vec::new(),
            writing_segment_id: Some(0),
            id_map_suffix: 0,
            delete_suffix: 0,
            next_segment_id: 1,
            enable_mmap,
        }
    }
}

pub struct VersionManager {
    path: PathBuf,
    current: RwLock<Arc<Version>>,
    next_manifest_id: Mutex<u64>,
}

impl VersionManager {
    /// Create a new collection manifest
    pub fn create(path: &Path, schema: CollectionSchema, enable_mmap: bool) -> ZResult<Self> {
        let version = Version::new(schema, enable_mmap);
        let manager = VersionManager {
            path: path.to_path_buf(),
            current: RwLock::new(Arc::new(version.clone())),
            next_manifest_id: Mutex::new(0),
        };
        manager.flush(&version)?;
        Ok(manager)
    }

    /// Load an existing collection manifest
    pub fn load(path: &Path) -> ZResult<Self> {
        let (version, next_manifest_id) = load_latest_valid_version(path)?;
        Ok(VersionManager {
            path: path.to_path_buf(),
            current: RwLock::new(Arc::new(version)),
            next_manifest_id: Mutex::new(next_manifest_id),
        })
    }

    pub fn current(&self) -> Arc<Version> {
        self.current.read().clone()
    }

    /// Atomically update the manifest: write to .tmp then rename
    pub fn flush(&self, version: &Version) -> ZResult<()> {
        let manifest = encode_manifest(version)?;
        let buf = manifest.encode()
            .map_err(|e| Status::io_error(format!("manifest encode error: {}", e)))?;

        let mut next_id_guard = self.next_manifest_id.lock();
        let next_id = *next_id_guard;

        let tmp_path = self.path.join(MANIFEST_TMP);
        let manifest_path = manifest_path_for_id(&self.path, next_id);

        fs::write(&tmp_path, &buf).map_err(|e| Status::io_error(e.to_string()))?;

        // Sync tmp file to disk
        {
            let file = fs::File::open(&tmp_path).map_err(|e| Status::io_error(e.to_string()))?;
            let _ = file.sync_all();
        }

        // Atomic rename
        fs::rename(&tmp_path, &manifest_path).map_err(|e| Status::io_error(e.to_string()))?;

        // Keep only the newest manifest file, rolling manifest behavior.
        if next_id > 0 {
            let prev_manifest_path = manifest_path_for_id(&self.path, next_id - 1);
            let _ = fs::remove_file(prev_manifest_path);
        } else {
            let _ = fs::remove_file(self.path.join(LEGACY_MANIFEST_FILE));
            let _ = fs::remove_file(self.path.join(MANIFEST_PREFIX));
        }

        *next_id_guard = next_id + 1;
        *self.current.write() = Arc::new(version.clone());

        // Sync the collection directory so the rename is durable (crash safety).
        sync_dir(&self.path)?;
        Ok(())
    }

    pub fn update(&self, version: Version) -> ZResult<()> {
        self.flush(&version)?;
        *self.current.write() = Arc::new(version);
        Ok(())
    }
}

fn sync_dir(path: &Path) -> ZResult<()> {
    let dir = fs::File::open(path).map_err(|e| Status::io_error(e.to_string()))?;
    dir.sync_all().map_err(|e| Status::io_error(e.to_string()))?;
    Ok(())
}

fn encode_manifest(v: &Version) -> ZResult<Manifest> {
    let schema: MSchema = v.schema.clone().into();

    let persisted: Vec<SegmentMeta> = v.persisted_segments.iter().map(|seg| {
        SegmentMeta {
            segment_id: seg.segment_id,
            persisted_blocks: Vec::new(),
            writing_forward_block: None,
            indexed_vector_fields: seg.indexed_vector_fields.clone(),
            min_doc_id: seg.min_doc_id,
            max_doc_id: seg.max_doc_id,
            doc_count: seg.doc_count,
        }
    }).collect();

    Ok(Manifest {
        // This field is not set explicitly when persisting manifests.
        version: 0,
        schema: Some(schema),
        enable_mmap: v.enable_mmap,
        persisted_segment_metas: persisted,
        writing_segment_meta: v.writing_segment_id.map(|id| SegmentMeta {
            segment_id: id,
            ..Default::default()
        }),
        id_map_path_suffix: v.id_map_suffix,
        delete_snapshot_path_suffix: v.delete_suffix,
        next_segment_id: v.next_segment_id,
    })
}

fn decode_manifest(m: Manifest) -> ZResult<Version> {
    let schema = m.schema.ok_or_else(|| Status::internal("manifest missing schema"))?;
    let schema: CollectionSchema = schema.try_into()?;

    let persisted = m.persisted_segment_metas.into_iter().map(|sm| {
        PersistedSegmentVersion {
            segment_id: sm.segment_id,
            min_doc_id: sm.min_doc_id,
            max_doc_id: sm.max_doc_id,
            doc_count: sm.doc_count,
            indexed_vector_fields: sm.indexed_vector_fields,
        }
    }).collect();

    let writing_segment_id = m.writing_segment_meta.map(|sm| sm.segment_id);

    Ok(Version {
        schema,
        persisted_segments: persisted,
        writing_segment_id,
        id_map_suffix: m.id_map_path_suffix,
        delete_suffix: m.delete_snapshot_path_suffix,
        next_segment_id: m.next_segment_id,
        enable_mmap: m.enable_mmap,
    })
}

fn manifest_path_for_id(path: &Path, id: u64) -> PathBuf {
    path.join(format!("{MANIFEST_PREFIX}.{id}"))
}

fn load_latest_valid_version(path: &Path) -> ZResult<(Version, u64)> {
    let mut ids: Vec<u64> = Vec::new();

    let entries = fs::read_dir(path).map_err(|e| Status::io_error(e.to_string()))?;
    for entry in entries {
        let entry = entry.map_err(|e| Status::io_error(e.to_string()))?;
        let name = entry.file_name();
        let name = name.to_string_lossy();
        if !name.starts_with(&(MANIFEST_PREFIX.to_string() + ".")) {
            continue;
        }
        let suffix = &name[MANIFEST_PREFIX.len() + 1..];
        if let Ok(id) = suffix.parse::<u64>() {
            ids.push(id);
        }
    }

    if !ids.is_empty() {
        ids.sort_unstable();
        let max_id = *ids.last().unwrap();
        let next_id = max_id + 1;

        // Try newest -> oldest until one decodes. This handles the crash window
        // where a new manifest file was created but is corrupt/truncated, while
        // the previous manifest is still present on disk.
        for &id in ids.iter().rev() {
            let manifest_path = manifest_path_for_id(path, id);
            let data = match fs::read(&manifest_path) {
                Ok(d) => d,
                Err(_) => continue,
            };
            let manifest = match Manifest::decode(&data) {
                Ok(m) => m,
                Err(_) => continue,
            };
            let version = match decode_manifest(manifest) {
                Ok(v) => v,
                Err(_) => continue,
            };
            return Ok((version, next_id));
        }

        return Err(Status::io_error("no valid manifest file found".to_string()));
    }

    // Backward compatibility with legacy finch manifest names.
    let legacy_upper = path.join(LEGACY_MANIFEST_FILE);
    if legacy_upper.exists() {
        let data = fs::read(&legacy_upper).map_err(|e| Status::io_error(e.to_string()))?;
        let manifest = Manifest::decode(&data)
            .map_err(|e| Status::io_error(format!("manifest decode error: {}", e)))?;
        let version = decode_manifest(manifest)?;
        return Ok((version, 0));
    }
    let legacy_lower = path.join(MANIFEST_PREFIX);
    if legacy_lower.exists() {
        let data = fs::read(&legacy_lower).map_err(|e| Status::io_error(e.to_string()))?;
        let manifest = Manifest::decode(&data)
            .map_err(|e| Status::io_error(format!("manifest decode error: {}", e)))?;
        let version = decode_manifest(manifest)?;
        return Ok((version, 0));
    }

    Err(Status::not_found("no manifest file found"))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::{SystemTime, UNIX_EPOCH};

    fn test_dir(prefix: &str) -> PathBuf {
        let mut path = std::env::temp_dir();
        let ts = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .expect("clock should be monotonic enough for tests")
            .as_nanos();
        path.push(format!("finch-{prefix}-{}-{ts}", std::process::id()));
        fs::create_dir_all(&path).expect("test temp dir should be created");
        path
    }

    fn test_schema() -> CollectionSchema {
        CollectionSchema::new("test")
    }

    #[test]
    fn rotates_manifest_files_on_update() {
        let dir = test_dir("rotate");

        let manager = VersionManager::create(&dir, test_schema(), false).expect("create should work");
        assert!(dir.join("manifest.0").exists());

        let mut version = (*manager.current()).clone();
        version.next_segment_id += 1;
        manager.update(version).expect("update should work");

        assert!(!dir.join("manifest.0").exists());
        assert!(dir.join("manifest.1").exists());

        drop(manager);
        fs::remove_dir_all(&dir).expect("test temp dir should be removed");
    }

    #[test]
    fn load_uses_latest_manifest_file() {
        let dir = test_dir("latest");

        let manager = VersionManager::create(&dir, test_schema(), false).expect("create should work");
        let mut v1 = (*manager.current()).clone();
        v1.next_segment_id += 1;
        manager.update(v1).expect("first update should work");
        assert!(dir.join("manifest.1").exists());
        drop(manager);

        let loaded = VersionManager::load(&dir).expect("load should pick latest manifest");
        let mut v2 = (*loaded.current()).clone();
        v2.next_segment_id += 1;
        loaded.update(v2).expect("second update should work");

        assert!(!dir.join("manifest.1").exists());
        assert!(dir.join("manifest.2").exists());

        drop(loaded);
        fs::remove_dir_all(&dir).expect("test temp dir should be removed");
    }

    #[test]
    fn load_skips_corrupt_latest_manifest_when_previous_exists() {
        let dir = test_dir("corrupt_latest");

        let manager = VersionManager::create(&dir, test_schema(), false).expect("create should work");
        let v0 = (*manager.current()).clone();

        let mut v1 = v0.clone();
        v1.next_segment_id += 1;
        manager.update(v1).expect("update should work");
        assert!(dir.join("manifest.1").exists());

        // Simulate crash window: previous manifest still exists on disk.
        let m0 = encode_manifest(&v0).expect("encode v0");
        let buf0 = m0.encode().expect("encode bytes");
        fs::write(dir.join("manifest.0"), buf0).expect("write manifest.0");

        // Corrupt latest manifest.
        fs::write(dir.join("manifest.1"), b"\x01").expect("corrupt manifest.1");

        drop(manager);

        let loaded = VersionManager::load(&dir).expect("load should skip corrupt manifest.1");
        assert_eq!(loaded.current().next_segment_id, v0.next_segment_id);
        assert_eq!(*loaded.next_manifest_id.lock(), 2);

        drop(loaded);
        fs::remove_dir_all(&dir).expect("test temp dir should be removed");
    }

    #[test]
    fn load_legacy_manifest_name_and_migrates_to_rolling_file() {
        let dir = test_dir("legacy");

        let initial = Version::new(test_schema(), true);
        let manifest = encode_manifest(&initial).expect("manifest encode struct should work");
        let data = manifest.encode().expect("manifest binary encode should work");
        fs::write(dir.join(LEGACY_MANIFEST_FILE), data).expect("legacy manifest should be written");

        let loaded = VersionManager::load(&dir).expect("load should support legacy MANIFEST");
        let mut next = (*loaded.current()).clone();
        next.next_segment_id += 1;
        loaded.update(next).expect("update should work");

        assert!(dir.join("manifest.0").exists());
        assert!(!dir.join(LEGACY_MANIFEST_FILE).exists());

        drop(loaded);
        fs::remove_dir_all(&dir).expect("test temp dir should be removed");
    }
}
