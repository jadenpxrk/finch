//! Vector index builder: reads docs from a segment and builds index on disk

use std::path::Path;
use finch_types::{IndexParams, Status, Value, ZResult};
use finch_core::{
    FlatBinary32Builder, FlatBinary32Searcher, FlatBinary64Builder, FlatBinary64Searcher, FlatBuilder,
    FlatSearcher, FlatSparseBuilder, FlatSparseSearcher, HnswBuilder, HnswSearcher, HnswSparseBuilder,
    IvfBuilder, IvfSearcher, SparseVector,
};
use finch_core::algorithm::flat::{StorageReader as CoreStorageReader, StorageWriter as CoreStorageWriter, MemoryStorage};
use finch_storage::FileStorage;
use crate::segment::writing::WritingSegment;
use crate::segment::persisted::{PersistedSegment, VectorIndex, FileStorageReader};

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
    /// Build a vector index from all docs in a WritingSegment
    pub fn build_from_writing(
        seg: &WritingSegment,
        field: &str,
        params: &IndexParams,
        output_path: &Path,
    ) -> ZResult<()> {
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
        // Collect doc_ids, then fetch vectors
        let all_ids: Vec<u64> = (seg.min_doc_id..=seg.max_doc_id).collect();
        let docs = seg.fetch_docs(&all_ids)?;
        let pairs: Vec<(u64, finch_types::Doc)> = all_ids.into_iter().zip(docs.into_iter())
            .filter_map(|(id, maybe_doc)| maybe_doc.map(|d| (id, d)))
            .collect();
        Self::build_from_docs(&pairs, field, params, output_path)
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
                if let Some(dim) = docs.iter().find_map(|(_, doc)| doc.get_vec_u32(field).map(|v| v.len())) {
                    let mut builder = FlatBinary32Builder::new(dim, flat_params.clone());
                    for (key, doc) in docs {
                        if let Some(vec) = doc.get_vec_u32(field) {
                            builder.add(*key, vec)?;
                        }
                    }
                    builder.dump(&mut writer)?;
                } else if let Some(dim) = docs.iter().find_map(|(_, doc)| doc.get_vec_u64(field).map(|v| v.len())) {
                    let mut builder = FlatBinary64Builder::new(dim, flat_params.clone());
                    for (key, doc) in docs {
                        if let Some(vec) = doc.get_vec_u64(field) {
                            builder.add(*key, vec)?;
                        }
                    }
                    builder.dump(&mut writer)?;
                } else {
                    // Determine dimension from first doc
                    let dim = docs.iter()
                        .find_map(|(_, doc)| doc.get_vec_f32(field).map(|v| v.len()))
                        .ok_or_else(|| Status::invalid_argument(format!("no vectors found for field '{}'", field)))?;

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
                let dim = docs.iter()
                    .find_map(|(_, doc)| doc.get_vec_f32(field).map(|v| v.len()))
                    .ok_or_else(|| Status::invalid_argument("no vectors found"))?;

                let builder = HnswBuilder::new(dim, hnsw_params.clone());
                for (key, doc) in docs {
                    if let Some(vec) = doc.get_vec_f32(field) {
                        builder.add(*key, vec)?;
                    }
                }
                builder.dump(&mut writer)?;
            }
            IndexParams::Ivf(ivf_params) => {
                let dim = docs.iter()
                    .find_map(|(_, doc)| doc.get_vec_f32(field).map(|v| v.len()))
                    .ok_or_else(|| Status::invalid_argument("no vectors found"))?;

                let mut builder = IvfBuilder::new(dim, ivf_params.clone());
                let keys: Vec<u64> = docs.iter()
                    .filter_map(|(k, doc)| doc.get_vec_f32(field).map(|_| *k))
                    .collect();
                let vecs: Vec<&[f32]> = docs.iter()
                    .filter_map(|(_, doc)| doc.get_vec_f32(field))
                    .collect();
                builder.add_batch(&keys, &vecs)?;
                builder.train()?;
                builder.dump(&mut writer)?;
            }
            IndexParams::FlatSparse(flat_params) => {
                let mut builder = FlatSparseBuilder::new_with_params(flat_params.clone());
                for (key, doc) in docs {
                    if let Some((indices, values)) = doc.fields.get(field)
                        .and_then(|v| v.as_sparse_f32())
                    {
                        builder.add(*key, SparseVector::new(indices.to_vec(), values.to_vec()))?;
                    }
                }
                builder.dump(&mut writer)?;
            }
            IndexParams::HnswSparse(hnsw_params) => {
                let builder = HnswSparseBuilder::new(hnsw_params.clone());
                for (key, doc) in docs {
                    if let Some((indices, values)) = doc.fields.get(field)
                        .and_then(|v| v.as_sparse_f32())
                    {
                        builder.add(*key, SparseVector::new(indices.to_vec(), values.to_vec()))?;
                    }
                }
                builder.dump(&mut writer)?;
            }
            IndexParams::Invert(_) => {
                return Err(Status::invalid_argument("Invert index is built separately, not via IndexBuilder"));
            }
        }
        Ok(())
    }

    /// Load a built vector index from disk
    pub fn load_index(
        field: &str,
        params: &IndexParams,
        index_path: &Path,
    ) -> ZResult<VectorIndex> {
        let reader = FileStorageReader::new(index_path);
        match params {
            IndexParams::Flat(p) => {
                // Detect binary vs f32 flat index from META.
                let meta_bytes = CoreStorageReader::read_segment(&reader, "META")?;
                let meta = finch_core::algorithm::flat::IndexMeta::deserialize(meta_bytes.as_slice())?;
                match meta.storage_kind {
                    0 => Ok(VectorIndex::Flat(FlatSearcher::load(&reader, p)?)),
                    1 => Ok(VectorIndex::FlatBinary32(FlatBinary32Searcher::load(&reader, p)?)),
                    2 => Ok(VectorIndex::FlatBinary64(FlatBinary64Searcher::load(&reader, p)?)),
                    _ => Err(Status::io_error("unknown flat index storage_kind")),
                }
            }
            IndexParams::Hnsw(p) => Ok(VectorIndex::Hnsw(HnswSearcher::load(&reader, p)?)),
            IndexParams::Ivf(p) => Ok(VectorIndex::Ivf(IvfSearcher::load(&reader, p)?)),
            IndexParams::FlatSparse(p) => Ok(VectorIndex::FlatSparse(FlatSparseSearcher::load_with_params(&reader, p)?)),
            IndexParams::HnswSparse(p) => {
                use finch_core::algorithm::hnsw_sparse::HnswSparseSearcher;
                Ok(VectorIndex::HnswSparse(HnswSparseSearcher::load_with_params(&reader, p)?))
            }
            IndexParams::Invert(_) => {
                Err(Status::invalid_argument("Invert index loaded separately"))
            }
        }
    }
}
