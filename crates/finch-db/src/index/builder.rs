//! Vector index builder: reads docs from a segment and builds index on disk

use crate::segment::persisted::{FileStorageReader, PersistedSegment, VectorIndex};
use crate::segment::writing::WritingSegment;
use finch_core::algorithm::flat::{
    StorageReader as CoreStorageReader, StorageWriter as CoreStorageWriter,
};
use finch_core::{
    FlatBinary32Builder, FlatBinary32Searcher, FlatBinary64Builder, FlatBinary64Searcher,
    FlatBuilder, FlatSearcher, FlatSparseBuilder, FlatSparseSearcher, HnswBuilder, HnswSearcher,
    HnswSparseBuilder, IvfBuilder, IvfSearcher, SparseVector,
};
use finch_storage::FileStorage;
use finch_types::{IndexParams, Status, ZResult};
use std::path::Path;

use finch_storage::forward::decode_sparse_f32;

/// A StorageWriter that delegates to FileStorage
pub struct FileStorageWriter {
    storage: FileStorage,
}

impl FileStorageWriter {
    pub fn new(path: impl AsRef<Path>) -> ZResult<Self> {
        Ok(FileStorageWriter {
            storage: FileStorage::new(path)?,
        })
    }
}

impl CoreStorageWriter for FileStorageWriter {
    fn write_segment(&mut self, name: &str, data: &[u8]) -> ZResult<()> {
        use finch_storage::StorageSegment;
        self.storage.write(name, data)
    }
}

pub struct IndexBuilder;

impl IndexBuilder {
    /// Build a vector index from all docs in a WritingSegment.
    /// For HNSW indexes on dense fields, uses the flat in-memory vectors directly
    /// to avoid cloning all docs.
    pub fn build_from_writing(
        seg: &WritingSegment,
        field: &str,
        params: &IndexParams,
        output_path: &Path,
    ) -> ZResult<()> {
        // Fast path: HNSW on dense vectors — read flat buffers directly.
        if let IndexParams::Hnsw(hnsw_params) = params {
            if let Some((keys, vectors, dim)) = seg.dense_vectors(field) {
                std::fs::create_dir_all(output_path)
                    .map_err(|e| Status::io_error(e.to_string()))?;
                let mut writer = FileStorageWriter::new(output_path)?;
                let concurrency = hnsw_params.build_concurrency.unwrap_or_else(|| {
                    std::thread::available_parallelism()
                        .map(|n| n.get())
                        .unwrap_or(1)
                });
                let builder = HnswBuilder::build_parallel(
                    keys,
                    vectors,
                    dim,
                    hnsw_params.clone(),
                    concurrency,
                )?;
                builder.dump(&mut writer)?;
                return Ok(());
            }
        }
        // Fallback: clone all docs (non-HNSW types, or field not in dense index).
        let docs = seg.all_docs();
        Self::build_from_docs(&docs, field, params, output_path)
    }

    /// Build a vector index from docs in a PersistedSegment
    pub fn build_from_persisted(
        seg: &PersistedSegment,
        field: &str,
        params: &IndexParams,
        output_path: &Path,
    ) -> ZResult<()> {
        std::fs::create_dir_all(output_path).map_err(|e| Status::io_error(e.to_string()))?;
        let mut writer = FileStorageWriter::new(output_path)?;

        let forward = seg.forward_store.read();

        let col_dense = format!("__vec__{}", field);
        let col_b32 = format!("__bvec32__{}", field);
        let col_b64 = format!("__bvec64__{}", field);
        let col_sparse = format!("__svec__{}", field);

        if seg.doc_count == 0 {
            return Err(Status::invalid_argument(
                "persisted segment has no docs (cannot build index)",
            ));
        }

        let kind = if forward.has_column(&col_b32) {
            "b32"
        } else if forward.has_column(&col_b64) {
            "b64"
        } else if forward.has_column(&col_sparse) {
            "sparse"
        } else if forward.has_column(&col_dense) {
            "dense"
        } else {
            return Err(Status::invalid_argument(format!(
                "no vector column found for field '{}'",
                field
            )));
        };

        match params {
            IndexParams::Flat(flat_params) => {
                match kind {
                    "b32" => {
                        let mut builder: Option<FlatBinary32Builder> = None;
                        let mut scratch: Vec<u32> = Vec::new();
                        forward.scan_large_binary_column_rows(&col_b32, |doc_id, bytes| {
                            let Some(bytes) = bytes else {
                                return Ok(());
                            };
                            let dim = bytes.len() / 4;
                            if dim == 0 || bytes.len() % 4 != 0 {
                                return Ok(());
                            }
                            if builder.is_none() {
                                builder = Some(FlatBinary32Builder::new(dim, flat_params.clone()));
                                scratch = vec![0u32; dim];
                            }
                            let b = builder.as_mut().unwrap();

                            if cfg!(target_endian = "little")
                                && (bytes.as_ptr() as usize) % std::mem::align_of::<u32>() == 0
                            {
                                // SAFETY: alignment checked; length is multiple of 4; buffer lives with batch.
                                let v = unsafe {
                                    std::slice::from_raw_parts(bytes.as_ptr() as *const u32, dim)
                                };
                                b.add(doc_id, v)?;
                            } else {
                                for i in 0..dim {
                                    let off = i * 4;
                                    scratch[i] = u32::from_le_bytes([
                                        bytes[off],
                                        bytes[off + 1],
                                        bytes[off + 2],
                                        bytes[off + 3],
                                    ]);
                                }
                                b.add(doc_id, &scratch)?;
                            }
                            Ok(())
                        })?;
                        let b = builder.ok_or_else(|| {
                            Status::invalid_argument(format!(
                                "no vectors found for field '{}'",
                                field
                            ))
                        })?;
                        b.dump(&mut writer)?;
                        Ok(())
                    }
                    "b64" => {
                        let mut builder: Option<FlatBinary64Builder> = None;
                        let mut scratch: Vec<u64> = Vec::new();
                        forward.scan_large_binary_column_rows(&col_b64, |doc_id, bytes| {
                            let Some(bytes) = bytes else {
                                return Ok(());
                            };
                            let dim = bytes.len() / 8;
                            if dim == 0 || bytes.len() % 8 != 0 {
                                return Ok(());
                            }
                            if builder.is_none() {
                                builder = Some(FlatBinary64Builder::new(dim, flat_params.clone()));
                                scratch = vec![0u64; dim];
                            }
                            let b = builder.as_mut().unwrap();

                            if cfg!(target_endian = "little")
                                && (bytes.as_ptr() as usize) % std::mem::align_of::<u64>() == 0
                            {
                                // SAFETY: alignment checked; length is multiple of 8; buffer lives with batch.
                                let v = unsafe {
                                    std::slice::from_raw_parts(bytes.as_ptr() as *const u64, dim)
                                };
                                b.add(doc_id, v)?;
                            } else {
                                for i in 0..dim {
                                    let off = i * 8;
                                    scratch[i] = u64::from_le_bytes([
                                        bytes[off],
                                        bytes[off + 1],
                                        bytes[off + 2],
                                        bytes[off + 3],
                                        bytes[off + 4],
                                        bytes[off + 5],
                                        bytes[off + 6],
                                        bytes[off + 7],
                                    ]);
                                }
                                b.add(doc_id, &scratch)?;
                            }
                            Ok(())
                        })?;
                        let b = builder.ok_or_else(|| {
                            Status::invalid_argument(format!(
                                "no vectors found for field '{}'",
                                field
                            ))
                        })?;
                        b.dump(&mut writer)?;
                        Ok(())
                    }
                    "sparse" => {
                        let mut builder =
                            FlatSparseBuilder::new_with_params(finch_types::FlatIndexParams {
                                metric: flat_params.metric,
                                quantize: flat_params.quantize,
                                column_major: false,
                            });
                        forward.scan_large_binary_column_rows(&col_sparse, |doc_id, bytes| {
                            let Some(bytes) = bytes else {
                                return Ok(());
                            };
                            let (indices, values) = decode_sparse_f32(bytes)?;
                            if indices.is_empty() {
                                // treat empty sparse vectors as NULL; skip for indexing.
                                return Ok(());
                            }
                            let sv = SparseVector::new(indices, values);
                            builder.add(doc_id, sv)?;
                            Ok(())
                        })?;
                        builder.dump(&mut writer)?;
                        Ok(())
                    }
                    _ => {
                        let mut builder: Option<FlatBuilder> = None;
                        let mut scratch: Vec<f32> = Vec::new();
                        forward.scan_large_binary_column_rows(&col_dense, |doc_id, bytes| {
                            let Some(bytes) = bytes else {
                                return Ok(());
                            };
                            if bytes.len() % 4 != 0 {
                                return Ok(());
                            }
                            let dim = bytes.len() / 4;
                            if dim == 0 {
                                return Ok(());
                            }
                            if builder.is_none() {
                                builder = Some(FlatBuilder::new(dim, flat_params.clone()));
                                scratch = vec![0.0f32; dim];
                            }
                            let b = builder.as_mut().unwrap();

                            if cfg!(target_endian = "little")
                                && (bytes.as_ptr() as usize) % std::mem::align_of::<f32>() == 0
                            {
                                // SAFETY: alignment checked; length is multiple of 4; buffer lives with batch.
                                let v = unsafe {
                                    std::slice::from_raw_parts(bytes.as_ptr() as *const f32, dim)
                                };
                                b.add(doc_id, v)?;
                            } else {
                                for i in 0..dim {
                                    let off = i * 4;
                                    scratch[i] = f32::from_le_bytes([
                                        bytes[off],
                                        bytes[off + 1],
                                        bytes[off + 2],
                                        bytes[off + 3],
                                    ]);
                                }
                                b.add(doc_id, &scratch)?;
                            }
                            Ok(())
                        })?;
                        let b = builder.ok_or_else(|| {
                            Status::invalid_argument(format!(
                                "no vectors found for field '{}'",
                                field
                            ))
                        })?;
                        b.dump(&mut writer)?;
                        Ok(())
                    }
                }
            }
            IndexParams::Hnsw(hnsw_params) => {
                if kind != "dense" {
                    return Err(Status::invalid_argument(
                        "HNSW index requires dense vectors",
                    ));
                }
                // Collect all vectors upfront for parallel build.
                let mut all_keys: Vec<u64> = Vec::new();
                let mut all_vectors: Vec<f32> = Vec::new();
                let mut detected_dim: Option<usize> = None;
                forward.scan_large_binary_column_rows(&col_dense, |doc_id, bytes| {
                    let Some(bytes) = bytes else {
                        return Ok(());
                    };
                    if bytes.len() % 4 != 0 {
                        return Ok(());
                    }
                    let dim = bytes.len() / 4;
                    if dim == 0 {
                        return Ok(());
                    }
                    if detected_dim.is_none() {
                        detected_dim = Some(dim);
                    }

                    all_keys.push(doc_id);
                    if cfg!(target_endian = "little")
                        && (bytes.as_ptr() as usize) % std::mem::align_of::<f32>() == 0
                    {
                        let v = unsafe {
                            std::slice::from_raw_parts(bytes.as_ptr() as *const f32, dim)
                        };
                        all_vectors.extend_from_slice(v);
                    } else {
                        for i in 0..dim {
                            let off = i * 4;
                            all_vectors.push(f32::from_le_bytes([
                                bytes[off],
                                bytes[off + 1],
                                bytes[off + 2],
                                bytes[off + 3],
                            ]));
                        }
                    }
                    Ok(())
                })?;
                let dim =
                    detected_dim.ok_or_else(|| Status::invalid_argument("no vectors found"))?;
                let concurrency = hnsw_params.build_concurrency.unwrap_or_else(|| {
                    std::thread::available_parallelism()
                        .map(|n| n.get())
                        .unwrap_or(1)
                });
                let b = HnswBuilder::build_parallel(
                    &all_keys,
                    &all_vectors,
                    dim,
                    hnsw_params.clone(),
                    concurrency,
                )?;
                b.dump(&mut writer)?;
                Ok(())
            }
            IndexParams::Ivf(ivf_params) => {
                if kind != "dense" {
                    return Err(Status::invalid_argument("IVF index requires dense vectors"));
                }
                let mut builder: Option<IvfBuilder> = None;
                let mut scratch: Vec<f32> = Vec::new();
                forward.scan_large_binary_column_rows(&col_dense, |doc_id, bytes| {
                    let Some(bytes) = bytes else {
                        return Ok(());
                    };
                    if bytes.len() % 4 != 0 {
                        return Ok(());
                    }
                    let dim = bytes.len() / 4;
                    if dim == 0 {
                        return Ok(());
                    }
                    if builder.is_none() {
                        builder = Some(IvfBuilder::new(dim, ivf_params.clone()));
                        scratch = vec![0.0f32; dim];
                    }
                    let b = builder.as_mut().unwrap();

                    if cfg!(target_endian = "little")
                        && (bytes.as_ptr() as usize) % std::mem::align_of::<f32>() == 0
                    {
                        // SAFETY: alignment checked; length is multiple of 4; buffer lives with batch.
                        let v = unsafe {
                            std::slice::from_raw_parts(bytes.as_ptr() as *const f32, dim)
                        };
                        let keys = [doc_id];
                        let vecs: [&[f32]; 1] = [v];
                        b.add_batch(&keys, &vecs)?;
                    } else {
                        for i in 0..dim {
                            let off = i * 4;
                            scratch[i] = f32::from_le_bytes([
                                bytes[off],
                                bytes[off + 1],
                                bytes[off + 2],
                                bytes[off + 3],
                            ]);
                        }
                        let keys = [doc_id];
                        let vecs: [&[f32]; 1] = [&scratch];
                        b.add_batch(&keys, &vecs)?;
                    }
                    Ok(())
                })?;
                let mut b = builder.ok_or_else(|| Status::invalid_argument("no vectors found"))?;
                b.train()?;
                b.dump(&mut writer)?;
                Ok(())
            }
            IndexParams::FlatSparse(flat_params) => {
                if kind != "sparse" {
                    return Err(Status::invalid_argument(
                        "flat sparse index requires sparse vectors",
                    ));
                }
                let mut builder = FlatSparseBuilder::new_with_params(flat_params.clone());
                forward.scan_large_binary_column_rows(&col_sparse, |doc_id, bytes| {
                    let Some(bytes) = bytes else {
                        return Ok(());
                    };
                    let (indices, values) = decode_sparse_f32(bytes)?;
                    if indices.is_empty() {
                        return Ok(());
                    }
                    builder.add(doc_id, SparseVector::new(indices, values))?;
                    Ok(())
                })?;
                builder.dump(&mut writer)?;
                Ok(())
            }
            IndexParams::HnswSparse(hnsw_params) => {
                if kind != "sparse" {
                    return Err(Status::invalid_argument(
                        "HNSW sparse index requires sparse vectors",
                    ));
                }
                let mut builder = HnswSparseBuilder::new(hnsw_params.clone());
                forward.scan_large_binary_column_rows(&col_sparse, |doc_id, bytes| {
                    let Some(bytes) = bytes else {
                        return Ok(());
                    };
                    let (indices, values) = decode_sparse_f32(bytes)?;
                    if indices.is_empty() {
                        return Ok(());
                    }
                    builder.add(doc_id, SparseVector::new(indices, values))?;
                    Ok(())
                })?;
                builder.dump(&mut writer)?;
                Ok(())
            }
            IndexParams::Invert(_) => Err(Status::invalid_argument(
                "cannot build invert index from persisted vectors",
            )),
        }
    }

    fn build_from_docs(
        docs: &[(u64, finch_types::Doc)],
        field: &str,
        params: &IndexParams,
        output_path: &Path,
    ) -> ZResult<()> {
        std::fs::create_dir_all(output_path).map_err(|e| Status::io_error(e.to_string()))?;
        let mut writer = FileStorageWriter::new(output_path)?;

        match params {
            IndexParams::Flat(flat_params) => {
                // Determine vector storage kind by inspecting actual field values.
                if let Some(dim) = docs
                    .iter()
                    .find_map(|(_, doc)| doc.get_vec_u32(field).map(|v| v.len()))
                {
                    let mut builder = FlatBinary32Builder::new(dim, flat_params.clone());
                    for (key, doc) in docs {
                        if let Some(vec) = doc.get_vec_u32(field) {
                            builder.add(*key, vec)?;
                        }
                    }
                    builder.dump(&mut writer)?;
                } else if let Some(dim) = docs
                    .iter()
                    .find_map(|(_, doc)| doc.get_vec_u64(field).map(|v| v.len()))
                {
                    let mut builder = FlatBinary64Builder::new(dim, flat_params.clone());
                    for (key, doc) in docs {
                        if let Some(vec) = doc.get_vec_u64(field) {
                            builder.add(*key, vec)?;
                        }
                    }
                    builder.dump(&mut writer)?;
                } else {
                    // Determine dimension from first doc
                    let dim = docs
                        .iter()
                        .find_map(|(_, doc)| doc.get_vec_f32(field).map(|v| v.len()))
                        .ok_or_else(|| {
                            Status::invalid_argument(format!(
                                "no vectors found for field '{}'",
                                field
                            ))
                        })?;

                    let mut builder = FlatBuilder::new(dim, flat_params.clone());
                    for (key, doc) in docs {
                        if let Some(vec) = doc.get_vec_f32(field) {
                            builder.add(*key, vec)?;
                        }
                    }
                    builder.dump(&mut writer)?;
                }
            }
            IndexParams::Hnsw(hnsw_params) => {
                let dim = docs
                    .iter()
                    .find_map(|(_, doc)| doc.get_vec_f32(field).map(|v| v.len()))
                    .ok_or_else(|| Status::invalid_argument("no vectors found"))?;

                let mut all_keys: Vec<u64> = Vec::with_capacity(docs.len());
                let mut all_vectors: Vec<f32> = Vec::with_capacity(docs.len() * dim);
                for (key, doc) in docs {
                    if let Some(vec) = doc.get_vec_f32(field) {
                        all_keys.push(*key);
                        all_vectors.extend_from_slice(vec);
                    }
                }
                let concurrency = hnsw_params.build_concurrency.unwrap_or_else(|| {
                    std::thread::available_parallelism()
                        .map(|n| n.get())
                        .unwrap_or(1)
                });
                let builder = HnswBuilder::build_parallel(
                    &all_keys,
                    &all_vectors,
                    dim,
                    hnsw_params.clone(),
                    concurrency,
                )?;
                builder.dump(&mut writer)?;
            }
            IndexParams::Ivf(ivf_params) => {
                let dim = docs
                    .iter()
                    .find_map(|(_, doc)| doc.get_vec_f32(field).map(|v| v.len()))
                    .ok_or_else(|| Status::invalid_argument("no vectors found"))?;

                let mut builder = IvfBuilder::new(dim, ivf_params.clone());
                let keys: Vec<u64> = docs
                    .iter()
                    .filter_map(|(k, doc)| doc.get_vec_f32(field).map(|_| *k))
                    .collect();
                let vecs: Vec<&[f32]> = docs
                    .iter()
                    .filter_map(|(_, doc)| doc.get_vec_f32(field))
                    .collect();
                builder.add_batch(&keys, &vecs)?;
                builder.train()?;
                builder.dump(&mut writer)?;
            }
            IndexParams::FlatSparse(flat_params) => {
                let mut builder = FlatSparseBuilder::new_with_params(flat_params.clone());
                for (key, doc) in docs {
                    if let Some((indices, values)) =
                        doc.fields.get(field).and_then(|v| v.as_sparse_f32())
                    {
                        builder.add(*key, SparseVector::new(indices.to_vec(), values.to_vec()))?;
                    }
                }
                builder.dump(&mut writer)?;
            }
            IndexParams::HnswSparse(hnsw_params) => {
                let mut builder = HnswSparseBuilder::new(hnsw_params.clone());
                for (key, doc) in docs {
                    if let Some((indices, values)) =
                        doc.fields.get(field).and_then(|v| v.as_sparse_f32())
                    {
                        builder.add(*key, SparseVector::new(indices.to_vec(), values.to_vec()))?;
                    }
                }
                builder.dump(&mut writer)?;
            }
            IndexParams::Invert(_) => {
                return Err(Status::invalid_argument(
                    "Invert index is built separately, not via IndexBuilder",
                ));
            }
        }
        Ok(())
    }

    /// Load a built vector index from disk
    pub fn load_index(
        _field: &str,
        params: &IndexParams,
        index_path: &Path,
        enable_mmap: bool,
    ) -> ZResult<VectorIndex> {
        let reader = FileStorageReader::new(index_path, enable_mmap);
        match params {
            IndexParams::Flat(p) => {
                // Detect binary vs f32 flat index from META.
                let meta_bytes = CoreStorageReader::read_segment(&reader, "META")?;
                let meta =
                    finch_core::algorithm::flat::IndexMeta::deserialize(meta_bytes.as_slice())?;
                match meta.storage_kind {
                    0 => Ok(VectorIndex::Flat(FlatSearcher::load(&reader, p)?)),
                    1 => Ok(VectorIndex::FlatBinary32(FlatBinary32Searcher::load(
                        &reader, p,
                    )?)),
                    2 => Ok(VectorIndex::FlatBinary64(FlatBinary64Searcher::load(
                        &reader, p,
                    )?)),
                    _ => Err(Status::io_error("unknown flat index storage_kind")),
                }
            }
            IndexParams::Hnsw(p) => Ok(VectorIndex::Hnsw(HnswSearcher::load(&reader, p)?)),
            IndexParams::Ivf(p) => Ok(VectorIndex::Ivf(IvfSearcher::load(&reader, p)?)),
            IndexParams::FlatSparse(p) => Ok(VectorIndex::FlatSparse(
                FlatSparseSearcher::load_with_params(&reader, p)?,
            )),
            IndexParams::HnswSparse(p) => {
                use finch_core::algorithm::hnsw_sparse::HnswSparseSearcher;
                Ok(VectorIndex::HnswSparse(
                    HnswSparseSearcher::load_with_params(&reader, p)?,
                ))
            }
            IndexParams::Invert(_) => {
                Err(Status::invalid_argument("Invert index loaded separately"))
            }
        }
    }
}
