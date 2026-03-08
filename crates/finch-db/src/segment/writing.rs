//! Writing (mutable) segment: accepts inserts until full, then dumps to disk

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::fs;
use finch_types::{
    CollectionSchema, DataType, Doc, InvertIndexParams, MetricType,
    QuantizeType, Status, Value, ZResult,
};
use finch_storage::MemoryForwardStore;
use finch_core::algorithm::{TopkHeap};
use finch_core::metric::{make_metric, Metric};
use finch_core::quantizer::{bytes_per_vector, distance_to_quantized, quantize_append};
use finch_core::algorithm::flat_sparse::SparseVector;
use crate::invert::InvertIndex;
use crate::sqlengine::parser::FilterExpr;
use crate::sqlengine::executor::DocFilterEvaluator;

#[derive(Debug, Clone)]
struct InvertPrefilterPlan {
    allowlist: Option<roaring::RoaringTreemap>,
    exact: bool,
}

impl InvertPrefilterPlan {
    fn none() -> Self {
        InvertPrefilterPlan { allowlist: None, exact: false }
    }
}

struct DenseMemIndex {
    dim: usize,
    metric_type: MetricType,
    quantize: QuantizeType,
    vec_bytes: usize,
    metric: Box<dyn Metric>,
    pos: HashMap<u64, usize>,
    keys: Vec<u64>,
    vectors: Vec<f32>,   // row-major f32 (always present for refiner/exact)
    q_vectors: Vec<u8>,  // row-major encoded vectors (only used when quantize != Undefined)
}

impl DenseMemIndex {
    fn new(dim: usize, metric_type: MetricType, quantize: QuantizeType) -> Self {
        DenseMemIndex {
            dim,
            metric_type,
            quantize,
            vec_bytes: bytes_per_vector(quantize, dim),
            metric: make_metric(metric_type),
            pos: HashMap::new(),
            keys: Vec::new(),
            vectors: Vec::new(),
            q_vectors: Vec::new(),
        }
    }

    fn add(&mut self, key: u64, vector: &[f32]) -> ZResult<()> {
        if vector.len() != self.dim {
            return Err(Status::invalid_argument("vector dim mismatch"));
        }
        if let Some(&i) = self.pos.get(&key) {
            let start = i * self.dim;
            self.vectors[start..start + self.dim].copy_from_slice(vector);
            if self.quantize != QuantizeType::Undefined {
                let mut tmp = Vec::with_capacity(self.vec_bytes);
                quantize_append(self.quantize, vector, &mut tmp);
                let off = i * self.vec_bytes;
                self.q_vectors[off..off + self.vec_bytes].copy_from_slice(&tmp);
            }
            return Ok(());
        }

        let i = self.keys.len();
        self.pos.insert(key, i);
        self.keys.push(key);
        self.vectors.extend_from_slice(vector);
        if self.quantize != QuantizeType::Undefined {
            quantize_append(self.quantize, vector, &mut self.q_vectors);
        }
        Ok(())
    }

    fn remove(&mut self, key: u64) {
        let Some(i) = self.pos.remove(&key) else {
            return;
        };
        let last = match self.keys.len() {
            0 => return,
            n => n - 1,
        };

        if i != last {
            let moved_key = self.keys[last];
            self.keys[i] = moved_key;
            self.pos.insert(moved_key, i);

            // Swap last row into i.
            let src = last * self.dim;
            let dst = i * self.dim;
            self.vectors.copy_within(src..src + self.dim, dst);
            if self.quantize != QuantizeType::Undefined {
                let srcb = last * self.vec_bytes;
                let dstb = i * self.vec_bytes;
                self.q_vectors.copy_within(srcb..srcb + self.vec_bytes, dstb);
            }
        }

        self.keys.pop();
        self.vectors.truncate(self.keys.len() * self.dim);
        if self.quantize != QuantizeType::Undefined {
            self.q_vectors.truncate(self.keys.len() * self.vec_bytes);
        }
    }

    fn search(
        &self,
        query: &[f32],
        topk: usize,
        mut allow: impl FnMut(u64) -> bool,
    ) -> Vec<(u64, f32)> {
        if self.keys.is_empty() || topk == 0 {
            return Vec::new();
        }
        let mut heap = TopkHeap::new(topk);

        if self.quantize == QuantizeType::Undefined {
            for (i, &key) in self.keys.iter().enumerate() {
                if !allow(key) {
                    continue;
                }
                let start = i * self.dim;
                let v = &self.vectors[start..start + self.dim];
                let d = self.metric.distance(query, v);
                heap.push(d, key);
            }
        } else {
            for (i, &key) in self.keys.iter().enumerate() {
                if !allow(key) {
                    continue;
                }
                let off = i * self.vec_bytes;
                let data = &self.q_vectors[off..off + self.vec_bytes];
                let d = distance_to_quantized(self.metric_type, query, data, self.dim, self.quantize);
                heap.push(d, key);
            }
        }
        heap.into_sorted()
    }

    fn search_by_keys(
        &self,
        query: &[f32],
        topk: usize,
        keys: impl IntoIterator<Item = u64>,
        mut allow: impl FnMut(u64) -> bool,
    ) -> Vec<(u64, f32)> {
        if self.keys.is_empty() || topk == 0 {
            return Vec::new();
        }
        let mut heap = TopkHeap::new(topk);

        if self.quantize == QuantizeType::Undefined {
            for key in keys {
                if !allow(key) {
                    continue;
                }
                let Some(&i) = self.pos.get(&key) else { continue; };
                let start = i * self.dim;
                let v = &self.vectors[start..start + self.dim];
                let d = self.metric.distance(query, v);
                heap.push(d, key);
            }
        } else {
            for key in keys {
                if !allow(key) {
                    continue;
                }
                let Some(&i) = self.pos.get(&key) else { continue; };
                let off = i * self.vec_bytes;
                let data = &self.q_vectors[off..off + self.vec_bytes];
                let d = distance_to_quantized(self.metric_type, query, data, self.dim, self.quantize);
                heap.push(d, key);
            }
        }

        heap.into_sorted()
    }
}

struct Binary32MemIndex {
    dim: usize,
    pos: HashMap<u64, usize>,
    keys: Vec<u64>,
    vectors: Vec<u32>, // row-major u32 words
}

impl Binary32MemIndex {
    fn new(dim: usize) -> Self {
        Binary32MemIndex { dim, pos: HashMap::new(), keys: Vec::new(), vectors: Vec::new() }
    }

    fn add(&mut self, key: u64, vector: &[u32]) -> ZResult<()> {
        if vector.len() != self.dim {
            return Err(Status::invalid_argument("vector dim mismatch"));
        }
        if let Some(&i) = self.pos.get(&key) {
            let start = i * self.dim;
            self.vectors[start..start + self.dim].copy_from_slice(vector);
            return Ok(());
        }
        let i = self.keys.len();
        self.pos.insert(key, i);
        self.keys.push(key);
        self.vectors.extend_from_slice(vector);
        Ok(())
    }

    fn remove(&mut self, key: u64) {
        let Some(i) = self.pos.remove(&key) else { return; };
        let last = match self.keys.len() { 0 => return, n => n - 1 };

        if i != last {
            let moved_key = self.keys[last];
            self.keys[i] = moved_key;
            self.pos.insert(moved_key, i);

            let src = last * self.dim;
            let dst = i * self.dim;
            self.vectors.copy_within(src..src + self.dim, dst);
        }

        self.keys.pop();
        self.vectors.truncate(self.keys.len() * self.dim);
    }

    fn search(
        &self,
        query: &[u32],
        topk: usize,
        mut allow: impl FnMut(u64) -> bool,
    ) -> Vec<(u64, f32)> {
        if self.keys.is_empty() || topk == 0 {
            return Vec::new();
        }
        let mut heap = TopkHeap::new(topk);
        for (i, &key) in self.keys.iter().enumerate() {
            if !allow(key) {
                continue;
            }
            let start = i * self.dim;
            let v = &self.vectors[start..start + self.dim];
            let mut acc: u32 = 0;
            for j in 0..self.dim.min(query.len()) {
                acc = acc.wrapping_add((v[j] ^ query[j]).count_ones());
            }
            heap.push(acc as f32, key);
        }
        heap.into_sorted()
    }

    fn search_by_keys(
        &self,
        query: &[u32],
        topk: usize,
        keys: impl IntoIterator<Item = u64>,
        mut allow: impl FnMut(u64) -> bool,
    ) -> Vec<(u64, f32)> {
        if self.keys.is_empty() || topk == 0 {
            return Vec::new();
        }
        let mut heap = TopkHeap::new(topk);
        for key in keys {
            if !allow(key) {
                continue;
            }
            let Some(&i) = self.pos.get(&key) else { continue; };
            let start = i * self.dim;
            let v = &self.vectors[start..start + self.dim];
            let mut acc: u32 = 0;
            for j in 0..self.dim.min(query.len()) {
                acc = acc.wrapping_add((v[j] ^ query[j]).count_ones());
            }
            heap.push(acc as f32, key);
        }
        heap.into_sorted()
    }
}

struct Binary64MemIndex {
    dim: usize,
    pos: HashMap<u64, usize>,
    keys: Vec<u64>,
    vectors: Vec<u64>, // row-major u64 words
}

impl Binary64MemIndex {
    fn new(dim: usize) -> Self {
        Binary64MemIndex { dim, pos: HashMap::new(), keys: Vec::new(), vectors: Vec::new() }
    }

    fn add(&mut self, key: u64, vector: &[u64]) -> ZResult<()> {
        if vector.len() != self.dim {
            return Err(Status::invalid_argument("vector dim mismatch"));
        }
        if let Some(&i) = self.pos.get(&key) {
            let start = i * self.dim;
            self.vectors[start..start + self.dim].copy_from_slice(vector);
            return Ok(());
        }
        let i = self.keys.len();
        self.pos.insert(key, i);
        self.keys.push(key);
        self.vectors.extend_from_slice(vector);
        Ok(())
    }

    fn remove(&mut self, key: u64) {
        let Some(i) = self.pos.remove(&key) else { return; };
        let last = match self.keys.len() { 0 => return, n => n - 1 };

        if i != last {
            let moved_key = self.keys[last];
            self.keys[i] = moved_key;
            self.pos.insert(moved_key, i);

            let src = last * self.dim;
            let dst = i * self.dim;
            self.vectors.copy_within(src..src + self.dim, dst);
        }

        self.keys.pop();
        self.vectors.truncate(self.keys.len() * self.dim);
    }

    fn search(
        &self,
        query: &[u64],
        topk: usize,
        mut allow: impl FnMut(u64) -> bool,
    ) -> Vec<(u64, f32)> {
        if self.keys.is_empty() || topk == 0 {
            return Vec::new();
        }
        let mut heap = TopkHeap::new(topk);
        for (i, &key) in self.keys.iter().enumerate() {
            if !allow(key) {
                continue;
            }
            let start = i * self.dim;
            let v = &self.vectors[start..start + self.dim];
            let mut acc: u32 = 0;
            for j in 0..self.dim.min(query.len()) {
                acc = acc.wrapping_add((v[j] ^ query[j]).count_ones());
            }
            heap.push(acc as f32, key);
        }
        heap.into_sorted()
    }

    fn search_by_keys(
        &self,
        query: &[u64],
        topk: usize,
        keys: impl IntoIterator<Item = u64>,
        mut allow: impl FnMut(u64) -> bool,
    ) -> Vec<(u64, f32)> {
        if self.keys.is_empty() || topk == 0 {
            return Vec::new();
        }
        let mut heap = TopkHeap::new(topk);
        for key in keys {
            if !allow(key) {
                continue;
            }
            let Some(&i) = self.pos.get(&key) else { continue; };
            let start = i * self.dim;
            let v = &self.vectors[start..start + self.dim];
            let mut acc: u32 = 0;
            for j in 0..self.dim.min(query.len()) {
                acc = acc.wrapping_add((v[j] ^ query[j]).count_ones());
            }
            heap.push(acc as f32, key);
        }
        heap.into_sorted()
    }
}

struct SparseMemIndex {
    quantize: QuantizeType,
    pos: HashMap<u64, usize>,
    keys: Vec<u64>,
    vectors: Vec<SparseVector>,
}

impl SparseMemIndex {
    fn new(quantize: QuantizeType) -> Self {
        SparseMemIndex { quantize, pos: HashMap::new(), keys: Vec::new(), vectors: Vec::new() }
    }

    fn add(&mut self, key: u64, vector: &SparseVector) -> ZResult<()> {
        let vec = match self.quantize {
            QuantizeType::Undefined => vector.clone(),
            QuantizeType::Fp16 => vector.quantize_to_f16(),
            _ => {
                return Err(Status::invalid_argument(
                    "sparse quantize only supports Fp16",
                ));
            }
        };
        if let Some(&i) = self.pos.get(&key) {
            self.vectors[i] = vec;
            return Ok(());
        }
        let i = self.keys.len();
        self.pos.insert(key, i);
        self.keys.push(key);
        self.vectors.push(vec);
        Ok(())
    }

    fn remove(&mut self, key: u64) {
        let Some(i) = self.pos.remove(&key) else { return; };
        let last = match self.keys.len() { 0 => return, n => n - 1 };
        if i != last {
            let moved_key = self.keys[last];
            self.keys[i] = moved_key;
            self.pos.insert(moved_key, i);
            self.vectors[i] = self.vectors[last].clone();
        }
        self.keys.pop();
        self.vectors.pop();
    }

    fn search(
        &self,
        query: &SparseVector,
        topk: usize,
        mut allow: impl FnMut(u64) -> bool,
    ) -> Vec<(u64, f32)> {
        if self.keys.is_empty() || topk == 0 {
            return Vec::new();
        }
        let mut heap = TopkHeap::new(topk);
        for (i, &key) in self.keys.iter().enumerate() {
            if !allow(key) {
                continue;
            }
            // Neg inner product: smaller = more similar
            let d = -query.dot(&self.vectors[i]);
            heap.push(d, key);
        }
        heap.into_sorted()
    }

    fn search_by_keys(
        &self,
        query: &SparseVector,
        topk: usize,
        keys: impl IntoIterator<Item = u64>,
        mut allow: impl FnMut(u64) -> bool,
    ) -> Vec<(u64, f32)> {
        if self.keys.is_empty() || topk == 0 {
            return Vec::new();
        }
        let mut heap = TopkHeap::new(topk);
        for key in keys {
            if !allow(key) {
                continue;
            }
            let Some(&i) = self.pos.get(&key) else { continue; };
            let d = -query.dot(&self.vectors[i]);
            heap.push(d, key);
        }
        heap.into_sorted()
    }
}

/// Metadata describing an inverted index persisted in a segment directory.
#[derive(Debug, Clone)]
pub struct InvertIndexMeta {
    pub path: PathBuf,
    pub data_type: DataType,
    pub params: InvertIndexParams,
}

/// Metadata describing a dumped segment on disk
#[derive(Debug, Clone)]
pub struct WrittenSegmentMeta {
    pub segment_id: u32,
    pub min_doc_id: u64,
    pub max_doc_id: u64,
    pub doc_count: u64,
    pub forward_path: PathBuf,
    pub invert_paths: HashMap<String, InvertIndexMeta>,
}

/// The in-memory write buffer for a single segment
pub struct WritingSegment {
    pub id: u32,
    schema: CollectionSchema,
    pub forward_store: MemoryForwardStore,
    invert_indexes: HashMap<String, InvertIndex>,
    dense_indexes: HashMap<String, DenseMemIndex>,
    binary32_indexes: HashMap<String, Binary32MemIndex>,
    binary64_indexes: HashMap<String, Binary64MemIndex>,
    sparse_indexes: HashMap<String, SparseMemIndex>,
    pub doc_count: AtomicU64,
    pub min_doc_id: AtomicU64,
    pub max_doc_id: AtomicU64,
    // All docs in insertion order for filter/scan
    docs: parking_lot::RwLock<Vec<(u64, Doc)>>,
    doc_positions: parking_lot::RwLock<HashMap<u64, usize>>,
}

impl WritingSegment {
    fn init_vector_indexes(schema: &CollectionSchema) -> ZResult<(
        HashMap<String, DenseMemIndex>,
        HashMap<String, Binary32MemIndex>,
        HashMap<String, Binary64MemIndex>,
        HashMap<String, SparseMemIndex>,
    )> {
        let mut dense = HashMap::new();
        let mut b32 = HashMap::new();
        let mut b64 = HashMap::new();
        let mut sparse = HashMap::new();

        for f in schema.vector_fields() {
            let dim = f.dimension.unwrap_or(0);
            if !f.data_type.is_sparse() && dim == 0 && !matches!(f.data_type, DataType::SparseFp16 | DataType::SparseFp32) {
                // Dense vectors must have dim; schema validation enforces this.
            }

            let (metric, quantize) = match f.index_params.as_ref() {
                Some(p) => (p.metric().unwrap_or(MetricType::InnerProduct), p.quantize().unwrap_or(QuantizeType::Undefined)),
                None => (MetricType::InnerProduct, QuantizeType::Undefined),
            };

            match f.data_type {
                DataType::VectorBinary32 => {
                    b32.insert(f.name.clone(), Binary32MemIndex::new(dim));
                }
                DataType::VectorBinary64 => {
                    b64.insert(f.name.clone(), Binary64MemIndex::new(dim));
                }
                DataType::SparseFp16 | DataType::SparseFp32 => {
                    sparse.insert(f.name.clone(), SparseMemIndex::new(quantize));
                }
                _ => {
                    // All non-binary dense vectors are normalized to VecF32 on write.
                    dense.insert(f.name.clone(), DenseMemIndex::new(dim, metric, quantize));
                }
            }
        }

        Ok((dense, b32, b64, sparse))
    }

    pub fn new(id: u32, schema: CollectionSchema) -> ZResult<Self> {
        let forward_store = MemoryForwardStore::new(schema.clone());
        let (dense_indexes, binary32_indexes, binary64_indexes, sparse_indexes) =
            Self::init_vector_indexes(&schema)?;
        Ok(WritingSegment {
            id,
            schema: schema.clone(),
            forward_store,
            invert_indexes: HashMap::new(),
            dense_indexes,
            binary32_indexes,
            binary64_indexes,
            sparse_indexes,
            doc_count: AtomicU64::new(0),
            min_doc_id: AtomicU64::new(u64::MAX),
            max_doc_id: AtomicU64::new(0),
            docs: parking_lot::RwLock::new(Vec::new()),
            doc_positions: parking_lot::RwLock::new(HashMap::new()),
        })
    }

    pub fn new_with_invert(
        id: u32,
        schema: CollectionSchema,
        invert_base_path: &Path,
    ) -> ZResult<Self> {
        let forward_store = MemoryForwardStore::new(schema.clone());
        let mut invert_indexes = HashMap::new();
        let (dense_indexes, binary32_indexes, binary64_indexes, sparse_indexes) =
            Self::init_vector_indexes(&schema)?;

        // Persist invert indexes under the writing segment directory, matching
        // `dump()`'s `invert_paths` layout: `seg_{id}/{field}_invert`.
        let seg_path = invert_base_path.join(format!("seg_{}", id));
        fs::create_dir_all(&seg_path).map_err(|e| Status::io_error(e.to_string()))?;
        // Best-effort crash safety: persist the segment directory entry.
        sync_dir_best_effort(&seg_path);
        sync_dir_best_effort(invert_base_path);

        for field in schema.inverted_index_fields() {
            let Some(finch_types::IndexParams::Invert(params)) = field.index_params.as_ref() else {
                continue;
            };
            let path = seg_path.join(format!("{}_invert", field.name));
            let idx = InvertIndex::open(&path, field.name.clone(), field.data_type, params.clone())?;
            invert_indexes.insert(field.name.clone(), idx);
        }

        Ok(WritingSegment {
            id,
            schema,
            forward_store,
            invert_indexes,
            dense_indexes,
            binary32_indexes,
            binary64_indexes,
            sparse_indexes,
            doc_count: AtomicU64::new(0),
            min_doc_id: AtomicU64::new(u64::MAX),
            max_doc_id: AtomicU64::new(0),
            docs: parking_lot::RwLock::new(Vec::new()),
            doc_positions: parking_lot::RwLock::new(HashMap::new()),
        })
    }

    pub fn insert(&mut self, doc_id: u64, mut doc: Doc) -> ZResult<()> {
        doc.doc_id = doc_id;

        // WAL idempotency: if the same doc_id is replayed, make
        // the insert effectively idempotent by removing prior index entries.
        let old_doc: Option<Doc> = {
            let pos_guard = self.doc_positions.read();
            match pos_guard.get(&doc_id).copied() {
                None => None,
                Some(pos) => {
                    let docs_guard = self.docs.read();
                    docs_guard.get(pos).map(|(_, d)| d.clone())
                }
            }
        };

        if let Some(old) = &old_doc {
            for (field_name, idx) in &self.invert_indexes {
                match old.fields.get(field_name) {
                    Some(v) if !v.is_null() => {
                        let _ = idx.delete(old.doc_id, v);
                        let _ = idx.delete_nonnull_marker(old.doc_id);
                    }
                    _ => {
                        let _ = idx.delete_null_marker(old.doc_id);
                    }
                }
            }
        }

        self.forward_store.insert(doc_id, &doc)?;

        // Update invert indexes
        for (field_name, idx) in &self.invert_indexes {
            match doc.fields.get(field_name) {
                Some(val) if !val.is_null() => {
                    idx.insert_nonnull_marker(doc_id)?;
                    idx.insert(doc_id, val)?;
                }
                _ => {
                    idx.insert_null_marker(doc_id)?;
                }
            };
        }

        // Update in-memory vector indexes (writing segment uses flat vector stores).
        for (field, idx) in self.dense_indexes.iter_mut() {
            if let Some(v) = doc.get_vec_f32(field) {
                let _ = idx.add(doc_id, v);
            }
        }
        for (field, idx) in self.binary32_indexes.iter_mut() {
            if let Some(v) = doc.get_vec_u32(field) {
                let _ = idx.add(doc_id, v);
            }
        }
        for (field, idx) in self.binary64_indexes.iter_mut() {
            if let Some(v) = doc.get_vec_u64(field) {
                let _ = idx.add(doc_id, v);
            }
        }
        for (field, idx) in self.sparse_indexes.iter_mut() {
            if let Some((indices, values)) = doc.get_sparse_f32(field) {
                let sv = SparseVector::new(indices.to_vec(), values.to_vec());
                let _ = idx.add(doc_id, &sv);
            }
        }

        // Track range
        self.min_doc_id.fetch_min(doc_id, Ordering::Relaxed);
        self.max_doc_id.fetch_max(doc_id, Ordering::Relaxed);

        // Replace existing entry (upsert/update) rather than appending a duplicate
        let mut docs = self.docs.write();
        let mut pos_map = self.doc_positions.write();
        if let Some(pos) = pos_map.get(&doc_id).copied() {
            if let Some(slot) = docs.get_mut(pos) {
                *slot = (doc_id, doc);
            } else {
                // Map out of sync (shouldn't happen); fallback to append.
                pos_map.insert(doc_id, docs.len());
                docs.push((doc_id, doc));
            }
            // doc_count unchanged — same doc replaced
        } else {
            self.doc_count.fetch_add(1, Ordering::Relaxed);
            pos_map.insert(doc_id, docs.len());
            docs.push((doc_id, doc));
        }
        Ok(())
    }

    pub fn upsert(&mut self, doc_id: u64, doc: Doc, old_doc: Option<Doc>) -> ZResult<()> {
        // Remove old invert index entries
        if let Some(old) = old_doc {
            for (field_name, idx) in &self.invert_indexes {
                match old.fields.get(field_name) {
                    Some(val) if !val.is_null() => {
                        let _ = idx.delete(old.doc_id, val);
                        let _ = idx.delete_nonnull_marker(old.doc_id);
                    }
                    _ => {
                        let _ = idx.delete_null_marker(old.doc_id);
                    }
                }
            }

            // Remove old vector entries (writing segment keeps flat vector stores in memory).
            for idx in self.dense_indexes.values_mut() {
                idx.remove(doc_id);
            }
            for idx in self.binary32_indexes.values_mut() {
                idx.remove(doc_id);
            }
            for idx in self.binary64_indexes.values_mut() {
                idx.remove(doc_id);
            }
            for idx in self.sparse_indexes.values_mut() {
                idx.remove(doc_id);
            }
        }
        self.insert(doc_id, doc)
    }

    pub fn update(&mut self, doc_id: u64, old_doc: Doc, new_doc: Doc) -> ZResult<()> {
        self.upsert(doc_id, new_doc, Some(old_doc))
    }

    pub fn doc_count(&self) -> u64 {
        self.doc_count.load(Ordering::Relaxed)
    }

    /// Scan docs in writing segment that match filter
    pub fn scan_filter(
        &self,
        filter: &FilterExpr,
        deleted: &roaring::RoaringTreemap,
    ) -> Vec<(u64, Arc<Doc>)> {
        let row_id_base = self.min_doc_id.load(Ordering::Relaxed);
        self.docs.read().iter().filter_map(|(doc_id, doc)| {
            if deleted.contains(*doc_id) { return None; }
            let row_id = Some(doc_id.saturating_sub(row_id_base));
            if DocFilterEvaluator::passes(filter, doc, Some(deleted), row_id) {
                Some((*doc_id, Arc::new(doc.clone())))
            } else {
                None
            }
        }).collect()
    }

    /// Scan doc_ids in the writing segment that match `filter` (or all docs if `filter` is None),
    /// returning at most `limit` doc_ids in doc_id order.
    pub fn scan_filter_ids_limit(
        &self,
        filter: Option<&FilterExpr>,
        deleted: &roaring::RoaringTreemap,
        limit: usize,
    ) -> Vec<u64> {
        if limit == 0 {
            return Vec::new();
        }

        let Some(expr) = filter else {
            let mut out: Vec<u64> = Vec::new();
            let docs = self.docs.read();
            for (doc_id, _) in docs.iter() {
                if deleted.contains(*doc_id) {
                    continue;
                }
                out.push(*doc_id);
                if out.len() >= limit {
                    break;
                }
            }
            return out;
        };

        let plan = self.invert_prefilter_plan(expr).unwrap_or_else(|_| InvertPrefilterPlan::none());
        let allowlist = plan.allowlist;
        let exact = plan.exact;
        let needs_eval = !exact;
        let row_id_base = self.min_doc_id.load(Ordering::Relaxed);

        let docs_guard = self.docs.read();
        let pos_guard = self.doc_positions.read();

        let mut out: Vec<u64> = Vec::new();

        if let Some(al) = allowlist.as_ref() {
            for doc_id in al.iter() {
                if deleted.contains(doc_id) {
                    continue;
                }
                if !needs_eval {
                    out.push(doc_id);
                    if out.len() >= limit {
                        break;
                    }
                    continue;
                }
                let Some(pos) = pos_guard.get(&doc_id).copied() else {
                    continue;
                };
                let Some((_, doc)) = docs_guard.get(pos) else {
                    continue;
                };
                let row_id = Some(doc_id.saturating_sub(row_id_base));
                if DocFilterEvaluator::passes(expr, doc, Some(deleted), row_id) {
                    out.push(doc_id);
                    if out.len() >= limit {
                        break;
                    }
                }
            }
            return out;
        }

        // No allowlist — fall back to full scan.
        for (doc_id, doc) in docs_guard.iter() {
            if deleted.contains(*doc_id) {
                continue;
            }
            let row_id = Some(doc_id.saturating_sub(row_id_base));
            if DocFilterEvaluator::passes(expr, doc, Some(deleted), row_id) {
                out.push(*doc_id);
                if out.len() >= limit {
                    break;
                }
            }
        }

        out
    }

    /// Get a doc by doc_id
    pub fn get_doc(&self, doc_id: u64) -> Option<Doc> {
        let pos = self.doc_positions.read().get(&doc_id).copied()?;
        self.docs.read().get(pos).map(|(_, doc)| doc.clone())
    }

    /// All (doc_id, doc) pairs for vector index building
    pub fn all_docs(&self) -> Vec<(u64, Doc)> {
        self.docs.read().clone()
    }

    /// Direct access to flat dense vectors for a field, avoiding the all_docs() clone.
    /// Returns (keys, flat_vectors, dim) or None if the field has no dense index.
    pub fn dense_vectors(&self, field: &str) -> Option<(&[u64], &[f32], usize)> {
        let idx = self.dense_indexes.get(field)?;
        if idx.keys.is_empty() {
            return None;
        }
        Some((&idx.keys, &idx.vectors, idx.dim))
    }

    fn invert_prefilter_plan(&self, expr: &FilterExpr) -> ZResult<InvertPrefilterPlan> {
        fn plan_for(
            expr: &FilterExpr,
            lookup_eq: &dyn Fn(&str, &Value) -> ZResult<Option<roaring::RoaringTreemap>>,
            lookup_lt: &dyn Fn(&str, &Value, bool) -> ZResult<Option<roaring::RoaringTreemap>>,
            lookup_gt: &dyn Fn(&str, &Value, bool) -> ZResult<Option<roaring::RoaringTreemap>>,
            lookup_prefix: &dyn Fn(&str, &str) -> ZResult<Option<roaring::RoaringTreemap>>,
            lookup_suffix: &dyn Fn(&str, &str) -> ZResult<Option<roaring::RoaringTreemap>>,
            lookup_array_len: &dyn Fn(&str, finch_types::CompareOp, u32) -> ZResult<Option<roaring::RoaringTreemap>>,
            lookup_is_null: &dyn Fn(&str) -> ZResult<Option<roaring::RoaringTreemap>>,
            lookup_is_not_null: &dyn Fn(&str) -> ZResult<Option<roaring::RoaringTreemap>>,
        ) -> ZResult<InvertPrefilterPlan> {
            match expr {
                FilterExpr::AlwaysTrue => Ok(InvertPrefilterPlan { allowlist: None, exact: true }),
                FilterExpr::AlwaysFalse => Ok(InvertPrefilterPlan { allowlist: Some(roaring::RoaringTreemap::new()), exact: true }),
                FilterExpr::IsNull(field) => {
                    let Some(bm) = lookup_is_null(field)? else {
                        return Ok(InvertPrefilterPlan::none());
                    };
                    Ok(InvertPrefilterPlan { allowlist: Some(bm), exact: true })
                }
                FilterExpr::IsNotNull(field) => {
                    let Some(bm) = lookup_is_not_null(field)? else {
                        return Ok(InvertPrefilterPlan::none());
                    };
                    Ok(InvertPrefilterPlan { allowlist: Some(bm), exact: true })
                }
                FilterExpr::Compare { field, op, value } => {
                    match op {
                        finch_types::CompareOp::Equal => {
                            let Some(bm) = lookup_eq(field, value)? else {
                                return Ok(InvertPrefilterPlan::none());
                            };
                            Ok(InvertPrefilterPlan { allowlist: Some(bm), exact: true })
                        }
                        finch_types::CompareOp::LessThan => {
                            let Some(bm) = lookup_lt(field, value, false)? else {
                                return Ok(InvertPrefilterPlan::none());
                            };
                            Ok(InvertPrefilterPlan { allowlist: Some(bm), exact: true })
                        }
                        finch_types::CompareOp::LessEqual => {
                            let Some(bm) = lookup_lt(field, value, true)? else {
                                return Ok(InvertPrefilterPlan::none());
                            };
                            Ok(InvertPrefilterPlan { allowlist: Some(bm), exact: true })
                        }
                        finch_types::CompareOp::GreaterThan => {
                            let Some(bm) = lookup_gt(field, value, false)? else {
                                return Ok(InvertPrefilterPlan::none());
                            };
                            Ok(InvertPrefilterPlan { allowlist: Some(bm), exact: true })
                        }
                        finch_types::CompareOp::GreaterEqual => {
                            let Some(bm) = lookup_gt(field, value, true)? else {
                                return Ok(InvertPrefilterPlan::none());
                            };
                            Ok(InvertPrefilterPlan { allowlist: Some(bm), exact: true })
                        }
                        finch_types::CompareOp::NotEqual => Ok(InvertPrefilterPlan::none()),
                    }
                }
                FilterExpr::ArrayLengthCompare { field, op, len } => {
                    let Some(bm) = lookup_array_len(field, *op, *len)? else {
                        return Ok(InvertPrefilterPlan::none());
                    };
                    Ok(InvertPrefilterPlan { allowlist: Some(bm), exact: true })
                }
                FilterExpr::HasPrefix { field, prefix } => {
                    let Some(bm) = lookup_prefix(field, prefix.as_str())? else {
                        return Ok(InvertPrefilterPlan::none());
                    };
                    Ok(InvertPrefilterPlan { allowlist: Some(bm), exact: true })
                }
                FilterExpr::HasSuffix { field, suffix } => {
                    let Some(bm) = lookup_suffix(field, suffix.as_str())? else {
                        return Ok(InvertPrefilterPlan::none());
                    };
                    Ok(InvertPrefilterPlan { allowlist: Some(bm), exact: true })
                }
                FilterExpr::InList { field, values, negated } => {
                    if *negated {
                        return Ok(InvertPrefilterPlan::none());
                    }
                    let mut out: Option<roaring::RoaringTreemap> = None;
                    for v in values {
                        let Some(bm) = lookup_eq(field, v)? else {
                            return Ok(InvertPrefilterPlan::none());
                        };
                        match &mut out {
                            None => out = Some(bm),
                            Some(acc) => {
                                *acc |= bm;
                            }
                        }
                    }
                    let Some(bm) = out else {
                        return Ok(InvertPrefilterPlan::none());
                    };
                    Ok(InvertPrefilterPlan { allowlist: Some(bm), exact: true })
                }
                FilterExpr::ContainAny { field, values } => {
                    let mut out: Option<roaring::RoaringTreemap> = None;
                    for v in values {
                        let Some(bm) = lookup_eq(field, v)? else {
                            return Ok(InvertPrefilterPlan::none());
                        };
                        match &mut out {
                            None => out = Some(bm),
                            Some(acc) => *acc |= bm,
                        }
                    }
                    let Some(bm) = out else { return Ok(InvertPrefilterPlan::none()); };
                    Ok(InvertPrefilterPlan { allowlist: Some(bm), exact: true })
                }
                FilterExpr::ContainAll { field, values } => {
                    let mut out: Option<roaring::RoaringTreemap> = None;
                    for v in values {
                        let Some(bm) = lookup_eq(field, v)? else {
                            return Ok(InvertPrefilterPlan::none());
                        };
                        match &mut out {
                            None => out = Some(bm),
                            Some(acc) => *acc &= bm,
                        }
                    }
                    let Some(bm) = out else { return Ok(InvertPrefilterPlan::none()); };
                    Ok(InvertPrefilterPlan { allowlist: Some(bm), exact: true })
                }
                FilterExpr::And(a, b) => {
                    let pa = plan_for(
                        a,
                        lookup_eq,
                        lookup_lt,
                        lookup_gt,
                        lookup_prefix,
                        lookup_suffix,
                        lookup_array_len,
                        lookup_is_null,
                        lookup_is_not_null,
                    )?;
                    let pb = plan_for(
                        b,
                        lookup_eq,
                        lookup_lt,
                        lookup_gt,
                        lookup_prefix,
                        lookup_suffix,
                        lookup_array_len,
                        lookup_is_null,
                        lookup_is_not_null,
                    )?;

                    let allowlist = match (pa.allowlist, pb.allowlist) {
                        (None, None) => None,
                        (Some(x), None) => Some(x),
                        (None, Some(y)) => Some(y),
                        (Some(mut x), Some(y)) => {
                            x &= y;
                            Some(x)
                        }
                    };
                    Ok(InvertPrefilterPlan { allowlist, exact: pa.exact && pb.exact })
                }
                FilterExpr::Or(a, b) => {
                    let pa = plan_for(
                        a,
                        lookup_eq,
                        lookup_lt,
                        lookup_gt,
                        lookup_prefix,
                        lookup_suffix,
                        lookup_array_len,
                        lookup_is_null,
                        lookup_is_not_null,
                    )?;
                    let pb = plan_for(
                        b,
                        lookup_eq,
                        lookup_lt,
                        lookup_gt,
                        lookup_prefix,
                        lookup_suffix,
                        lookup_array_len,
                        lookup_is_null,
                        lookup_is_not_null,
                    )?;
                    match (pa.allowlist, pb.allowlist) {
                        (Some(mut x), Some(y)) => {
                            x |= y;
                            Ok(InvertPrefilterPlan { allowlist: Some(x), exact: pa.exact && pb.exact })
                        }
                        _ => Ok(InvertPrefilterPlan::none()),
                    }
                }
                FilterExpr::LikePattern { field, pattern } => {
                    // Mirror persisted-segment pushdown rules.
                    fn scan_like(pat: &str) -> (usize, usize, Option<usize>) {
                        let mut percent_count = 0usize;
                        let mut underscore_count = 0usize;
                        let mut percent_loc: Option<usize> = None;
                        let bytes = pat.as_bytes();
                        let mut i = 0usize;
                        while i < bytes.len() {
                            let c = bytes[i];
                            if c == b'\\' {
                                i += 2;
                                continue;
                            }
                            if c == b'%' {
                                percent_count += 1;
                                percent_loc = Some(i);
                            } else if c == b'_' {
                                underscore_count += 1;
                            }
                            i += 1;
                        }
                        (percent_count, underscore_count, percent_loc)
                    }

                    fn unescape(pat: &str) -> String {
                        let bytes = pat.as_bytes();
                        let mut out = Vec::with_capacity(bytes.len());
                        let mut i = 0usize;
                        while i < bytes.len() {
                            if bytes[i] == b'\\' {
                                if i + 1 < bytes.len() {
                                    out.push(bytes[i + 1]);
                                    i += 2;
                                } else {
                                    i += 1;
                                }
                            } else {
                                out.push(bytes[i]);
                                i += 1;
                            }
                        }
                        String::from_utf8_lossy(&out).to_string()
                    }

                    let (pc, uc, ploc) = scan_like(pattern);
                    if pc > 1 || uc > 0 {
                        return Ok(InvertPrefilterPlan::none());
                    }

                    if pc == 0 {
                        let unescaped = unescape(pattern);
                        let Some(bm) = lookup_eq(field, &Value::String(unescaped))? else {
                            return Ok(InvertPrefilterPlan::none());
                        };
                        return Ok(InvertPrefilterPlan { allowlist: Some(bm), exact: true });
                    }

                    let Some(loc) = ploc else {
                        return Ok(InvertPrefilterPlan::none());
                    };
                    let (lhs, rhs) = pattern.split_at(loc);
                    let rhs = &rhs[1..]; // skip '%'
                    let lhs = unescape(lhs);
                    let rhs = unescape(rhs);

                    if loc == 0 {
                        let Some(bm) = lookup_suffix(field, rhs.as_str())? else {
                            return Ok(InvertPrefilterPlan::none());
                        };
                        return Ok(InvertPrefilterPlan { allowlist: Some(bm), exact: true });
                    }

                    if loc == pattern.len() - 1 {
                        let Some(bm) = lookup_prefix(field, lhs.as_str())? else {
                            return Ok(InvertPrefilterPlan::none());
                        };
                        return Ok(InvertPrefilterPlan { allowlist: Some(bm), exact: true });
                    }

                    let Some(bm_prefix) = lookup_prefix(field, lhs.as_str())? else {
                        return Ok(InvertPrefilterPlan::none());
                    };
                    let Some(bm_suffix) = lookup_suffix(field, rhs.as_str())? else {
                        return Ok(InvertPrefilterPlan::none());
                    };
                    let mut bm = bm_prefix;
                    bm &= bm_suffix;
                    Ok(InvertPrefilterPlan { allowlist: Some(bm), exact: true })
                }
                _ => Ok(InvertPrefilterPlan::none()),
            }
        }

        let lookup_eq = |field: &str, value: &Value| -> ZResult<Option<roaring::RoaringTreemap>> {
            let Some(idx) = self.invert_indexes.get(field) else {
                return Ok(None);
            };
            let Some(norm) = idx.normalize_value(value) else {
                return Ok(None);
            };
            idx.lookup_eq(&norm).map(Some)
        };

        // skip large range allowlists.
        let cfg = crate::config::global_config();
        let total_docs = self.doc_count();
        let threshold_hits =
            ((total_docs as f64) * (cfg.invert_to_forward_scan_ratio as f64)).ceil() as u64;
        let max_range_hits = Some(threshold_hits.saturating_sub(1));

        let lookup_lt = |field: &str, value: &Value, include_eq: bool| -> ZResult<Option<roaring::RoaringTreemap>> {
            let Some(idx) = self.invert_indexes.get(field) else { return Ok(None); };
            let Some(norm) = idx.normalize_value(value) else { return Ok(None); };
            idx.lookup_lt_bounded(&norm, include_eq, max_range_hits)
                .or(Ok(None))
        };

        let lookup_gt = |field: &str, value: &Value, include_eq: bool| -> ZResult<Option<roaring::RoaringTreemap>> {
            let Some(idx) = self.invert_indexes.get(field) else { return Ok(None); };
            let Some(norm) = idx.normalize_value(value) else { return Ok(None); };
            idx.lookup_gt_bounded(&norm, include_eq, max_range_hits)
                .or(Ok(None))
        };

        let lookup_prefix = |field: &str, prefix: &str| -> ZResult<Option<roaring::RoaringTreemap>> {
            let Some(idx) = self.invert_indexes.get(field) else { return Ok(None); };
            match idx.lookup_prefix(prefix) {
                Ok(bm) => Ok(Some(bm)),
                Err(_) => Ok(None),
            }
        };

        let lookup_suffix = |field: &str, suffix: &str| -> ZResult<Option<roaring::RoaringTreemap>> {
            let Some(idx) = self.invert_indexes.get(field) else { return Ok(None); };
            match idx.lookup_suffix(suffix) {
                Ok(bm) => Ok(Some(bm)),
                Err(_) => Ok(None),
            }
        };

        let lookup_array_len = |field: &str, op: finch_types::CompareOp, len: u32| -> ZResult<Option<roaring::RoaringTreemap>> {
            let Some(idx) = self.invert_indexes.get(field) else { return Ok(None); };
            match op {
                finch_types::CompareOp::Equal => idx.lookup_array_len_eq(len).map(Some),
                // ratio_rule does not apply to function-call LHS like
                // `array_length(field) <op> N`; keep the inverted lookup unbounded.
                finch_types::CompareOp::LessThan => idx.lookup_array_len_lt_bounded(len, false, None).or(Ok(None)),
                finch_types::CompareOp::LessEqual => idx.lookup_array_len_lt_bounded(len, true, None).or(Ok(None)),
                finch_types::CompareOp::GreaterThan => idx.lookup_array_len_gt_bounded(len, false, None).or(Ok(None)),
                finch_types::CompareOp::GreaterEqual => idx.lookup_array_len_gt_bounded(len, true, None).or(Ok(None)),
                finch_types::CompareOp::NotEqual => Ok(None),
            }
        };

        let lookup_is_null = |field: &str| -> ZResult<Option<roaring::RoaringTreemap>> {
            let Some(idx) = self.invert_indexes.get(field) else { return Ok(None); };
            idx.lookup_is_null().map(Some)
        };

        let lookup_is_not_null = |field: &str| -> ZResult<Option<roaring::RoaringTreemap>> {
            let Some(idx) = self.invert_indexes.get(field) else { return Ok(None); };
            idx.lookup_is_not_null().map(Some)
        };

        plan_for(
            expr,
            &lookup_eq,
            &lookup_lt,
            &lookup_gt,
            &lookup_prefix,
            &lookup_suffix,
            &lookup_array_len,
            &lookup_is_null,
            &lookup_is_not_null,
        )
    }

    pub fn search_dense_vectors(
        &self,
        field: &str,
        query: &[f32],
        topk: usize,
        delete_bitmap: &roaring::RoaringTreemap,
        filter_expr: Option<&FilterExpr>,
    ) -> ZResult<Vec<(u64, f32)>> {
        let Some(idx) = self.dense_indexes.get(field) else {
            return Ok(Vec::new());
        };

        let plan = if let Some(expr) = filter_expr {
            self.invert_prefilter_plan(expr)?
        } else {
            InvertPrefilterPlan::none()
        };
        let allowlist = plan.allowlist;
        let exact = plan.exact;
        let needs_eval = filter_expr.is_some() && !exact;

        let docs_guard = self.docs.read();
        let pos_guard = self.doc_positions.read();

        let expr = filter_expr;
        let cfg = crate::config::global_config();
        let bf_threshold = (self.doc_count() as f64 * cfg.brute_force_by_keys_ratio as f64) as u64;
        let use_bf_by_keys = match allowlist.as_ref() {
            Some(al) if exact && al.len() <= bf_threshold => true,
            _ => false,
        };

        if use_bf_by_keys {
            let al = allowlist.as_ref().unwrap();
            return Ok(idx.search_by_keys(query, topk, al.iter(), |doc_id| {
                !delete_bitmap.contains(doc_id)
            }));
        }

        let row_id_base = self.min_doc_id.load(Ordering::Relaxed);
        Ok(idx.search(query, topk, |doc_id| {
            if delete_bitmap.contains(doc_id) {
                return false;
            }
            if let Some(al) = &allowlist {
                if !al.contains(doc_id) {
                    return false;
                }
            }
            if !needs_eval {
                return true;
            }
            let Some(pos) = pos_guard.get(&doc_id).copied() else {
                return false;
            };
            let Some((_, doc)) = docs_guard.get(pos) else {
                return false;
            };
            let row_id = Some(doc_id.saturating_sub(row_id_base));
            DocFilterEvaluator::passes(expr.unwrap(), doc, Some(delete_bitmap), row_id)
        }))
    }

    pub fn search_binary_u32(
        &self,
        field: &str,
        query: &[u32],
        topk: usize,
        delete_bitmap: &roaring::RoaringTreemap,
        filter_expr: Option<&FilterExpr>,
    ) -> ZResult<Vec<(u64, f32)>> {
        let Some(idx) = self.binary32_indexes.get(field) else {
            return Ok(Vec::new());
        };

        let plan = if let Some(expr) = filter_expr {
            self.invert_prefilter_plan(expr)?
        } else {
            InvertPrefilterPlan::none()
        };
        let allowlist = plan.allowlist;
        let exact = plan.exact;
        let needs_eval = filter_expr.is_some() && !exact;

        let docs_guard = self.docs.read();
        let pos_guard = self.doc_positions.read();
        let expr = filter_expr;

        let cfg = crate::config::global_config();
        let bf_threshold = (self.doc_count() as f64 * cfg.brute_force_by_keys_ratio as f64) as u64;
        let use_bf_by_keys = match allowlist.as_ref() {
            Some(al) if exact && al.len() <= bf_threshold => true,
            _ => false,
        };

        if use_bf_by_keys {
            let al = allowlist.as_ref().unwrap();
            return Ok(idx.search_by_keys(query, topk, al.iter(), |doc_id| {
                !delete_bitmap.contains(doc_id)
            }));
        }

        let row_id_base = self.min_doc_id.load(Ordering::Relaxed);
        Ok(idx.search(query, topk, |doc_id| {
            if delete_bitmap.contains(doc_id) {
                return false;
            }
            if let Some(al) = &allowlist {
                if !al.contains(doc_id) {
                    return false;
                }
            }
            if !needs_eval {
                return true;
            }
            let Some(pos) = pos_guard.get(&doc_id).copied() else {
                return false;
            };
            let Some((_, doc)) = docs_guard.get(pos) else {
                return false;
            };
            let row_id = Some(doc_id.saturating_sub(row_id_base));
            DocFilterEvaluator::passes(expr.unwrap(), doc, Some(delete_bitmap), row_id)
        }))
    }

    pub fn search_binary_u64(
        &self,
        field: &str,
        query: &[u64],
        topk: usize,
        delete_bitmap: &roaring::RoaringTreemap,
        filter_expr: Option<&FilterExpr>,
    ) -> ZResult<Vec<(u64, f32)>> {
        let Some(idx) = self.binary64_indexes.get(field) else {
            return Ok(Vec::new());
        };

        let plan = if let Some(expr) = filter_expr {
            self.invert_prefilter_plan(expr)?
        } else {
            InvertPrefilterPlan::none()
        };
        let allowlist = plan.allowlist;
        let exact = plan.exact;
        let needs_eval = filter_expr.is_some() && !exact;

        let docs_guard = self.docs.read();
        let pos_guard = self.doc_positions.read();
        let expr = filter_expr;

        let cfg = crate::config::global_config();
        let bf_threshold = (self.doc_count() as f64 * cfg.brute_force_by_keys_ratio as f64) as u64;
        let use_bf_by_keys = match allowlist.as_ref() {
            Some(al) if exact && al.len() <= bf_threshold => true,
            _ => false,
        };

        if use_bf_by_keys {
            let al = allowlist.as_ref().unwrap();
            return Ok(idx.search_by_keys(query, topk, al.iter(), |doc_id| {
                !delete_bitmap.contains(doc_id)
            }));
        }

        let row_id_base = self.min_doc_id.load(Ordering::Relaxed);
        Ok(idx.search(query, topk, |doc_id| {
            if delete_bitmap.contains(doc_id) {
                return false;
            }
            if let Some(al) = &allowlist {
                if !al.contains(doc_id) {
                    return false;
                }
            }
            if !needs_eval {
                return true;
            }
            let Some(pos) = pos_guard.get(&doc_id).copied() else {
                return false;
            };
            let Some((_, doc)) = docs_guard.get(pos) else {
                return false;
            };
            let row_id = Some(doc_id.saturating_sub(row_id_base));
            DocFilterEvaluator::passes(expr.unwrap(), doc, Some(delete_bitmap), row_id)
        }))
    }

    pub fn search_sparse_vectors(
        &self,
        field: &str,
        query: &SparseVector,
        topk: usize,
        delete_bitmap: &roaring::RoaringTreemap,
        filter_expr: Option<&FilterExpr>,
    ) -> ZResult<Vec<(u64, f32)>> {
        let Some(idx) = self.sparse_indexes.get(field) else {
            return Ok(Vec::new());
        };

        let plan = if let Some(expr) = filter_expr {
            self.invert_prefilter_plan(expr)?
        } else {
            InvertPrefilterPlan::none()
        };
        let allowlist = plan.allowlist;
        let exact = plan.exact;
        let needs_eval = filter_expr.is_some() && !exact;

        let docs_guard = self.docs.read();
        let pos_guard = self.doc_positions.read();
        let expr = filter_expr;

        let cfg = crate::config::global_config();
        let bf_threshold = (self.doc_count() as f64 * cfg.brute_force_by_keys_ratio as f64) as u64;
        let use_bf_by_keys = match allowlist.as_ref() {
            Some(al) if exact && al.len() <= bf_threshold => true,
            _ => false,
        };

        if use_bf_by_keys {
            let al = allowlist.as_ref().unwrap();
            return Ok(idx.search_by_keys(query, topk, al.iter(), |doc_id| {
                !delete_bitmap.contains(doc_id)
            }));
        }

        let row_id_base = self.min_doc_id.load(Ordering::Relaxed);
        Ok(idx.search(query, topk, |doc_id| {
            if delete_bitmap.contains(doc_id) {
                return false;
            }
            if let Some(al) = &allowlist {
                if !al.contains(doc_id) {
                    return false;
                }
            }
            if !needs_eval {
                return true;
            }
            let Some(pos) = pos_guard.get(&doc_id).copied() else {
                return false;
            };
            let Some((_, doc)) = docs_guard.get(pos) else {
                return false;
            };
            let row_id = Some(doc_id.saturating_sub(row_id_base));
            DocFilterEvaluator::passes(expr.unwrap(), doc, Some(delete_bitmap), row_id)
        }))
    }

    /// Dump writing segment to disk as Arrow IPC forward store
    pub fn dump(
        &self,
        base_path: &Path,
        forward_file_format: finch_types::FileFormat,
    ) -> ZResult<WrittenSegmentMeta> {
        let seg_path = base_path.join(format!("seg_{}", self.id));
        std::fs::create_dir_all(&seg_path).map_err(|e| Status::io_error(e.to_string()))?;
        // Best-effort crash safety: persist the segment directory entry.
        sync_dir_best_effort(&seg_path);
        sync_dir_best_effort(base_path);

        let forward_path = match forward_file_format {
            finch_types::FileFormat::Parquet => seg_path.join("forward.parquet"),
            _ => seg_path.join("forward.arrow"),
        };
        match forward_file_format {
            finch_types::FileFormat::Parquet => self.forward_store.dump_to_parquet(&forward_path)?,
            _ => self.forward_store.dump_to_ipc(&forward_path)?,
        }

        let invert_paths: HashMap<String, InvertIndexMeta> = self
            .invert_indexes
            .iter()
            .map(|(name, idx)| {
                let p = seg_path.join(format!("{}_invert", name));
                (
                    name.clone(),
                    InvertIndexMeta {
                        path: p,
                        data_type: idx.data_type,
                        params: idx.params.clone(),
                    },
                )
            })
            .collect();

        Ok(WrittenSegmentMeta {
            segment_id: self.id,
            min_doc_id: self.min_doc_id.load(Ordering::Relaxed),
            max_doc_id: self.max_doc_id.load(Ordering::Relaxed),
            doc_count: self.doc_count.load(Ordering::Relaxed),
            forward_path,
            invert_paths,
        })
    }

    /// Flush all Durability::None writes in every invert index to disk.
    pub(crate) fn sync_invert_indexes(&self) -> ZResult<()> {
        for idx in self.invert_indexes.values() {
            idx.sync()?;
        }
        Ok(())
    }

    /// Drop (close) all redb-backed invert index handles for this writing segment.
    ///
    /// This is used during flush/DDL paths to avoid having multiple writable
    /// redb instances open concurrently (which can fail under sandboxed
    /// environments with strict file-lock limits).
    pub(crate) fn drop_invert_indexes(&mut self) {
        self.invert_indexes.clear();
    }

    /// Re-open invert indexes for this writing segment from the on-disk layout.
    ///
    /// Only used as a best-effort rollback if a flush/DDL operation fails after
    /// dropping invert index handles.
    pub(crate) fn reopen_invert_indexes(&mut self, invert_base_path: &Path) -> ZResult<()> {
        if !self.invert_indexes.is_empty() {
            return Ok(());
        }

        let seg_path = invert_base_path.join(format!("seg_{}", self.id));
        fs::create_dir_all(&seg_path).map_err(|e| Status::io_error(e.to_string()))?;
        sync_dir_best_effort(&seg_path);
        sync_dir_best_effort(invert_base_path);

        for field in self.schema.inverted_index_fields() {
            let Some(finch_types::IndexParams::Invert(params)) = field.index_params.as_ref() else {
                continue;
            };
            let path = seg_path.join(format!("{}_invert", field.name));
            let idx = InvertIndex::open(&path, field.name.clone(), field.data_type, params.clone())?;
            self.invert_indexes.insert(field.name.clone(), idx);
        }
        Ok(())
    }

    /// Apply a new schema to this writing segment without re-opening invert index DBs.
    ///
    /// This is primarily used when schema changes only affect vector index params
    /// (e.g. switching metric/quantize/index family). Writing segments always use
    /// in-memory flat searchers, but they must use the *current* metric/quantize
    /// settings to match persisted/indexed behavior.
    pub(crate) fn apply_schema_update(&mut self, schema: CollectionSchema) -> ZResult<()> {
        self.schema = schema.clone();

        let (mut dense, mut b32, mut b64, mut sparse) = Self::init_vector_indexes(&schema)?;

        // Rebuild in-memory vector stores from buffered docs to keep results
        // consistent if the writing segment is non-empty.
        let docs = self.docs.read();
        for (doc_id, doc) in docs.iter() {
            for (field, idx) in dense.iter_mut() {
                if let Some(v) = doc.get_vec_f32(field) {
                    let _ = idx.add(*doc_id, v);
                }
            }
            for (field, idx) in b32.iter_mut() {
                if let Some(v) = doc.get_vec_u32(field) {
                    let _ = idx.add(*doc_id, v);
                }
            }
            for (field, idx) in b64.iter_mut() {
                if let Some(v) = doc.get_vec_u64(field) {
                    let _ = idx.add(*doc_id, v);
                }
            }
            for (field, idx) in sparse.iter_mut() {
                if let Some((indices, values)) = doc.get_sparse_f32(field) {
                    let sv = SparseVector::new(indices.to_vec(), values.to_vec());
                    let _ = idx.add(*doc_id, &sv);
                }
            }
        }

        self.dense_indexes = dense;
        self.binary32_indexes = b32;
        self.binary64_indexes = b64;
        self.sparse_indexes = sparse;
        Ok(())
    }
}

fn sync_dir_best_effort(path: &Path) {
    let _ = std::fs::File::open(path).and_then(|d| d.sync_all());
}

#[cfg(test)]
mod tests {
    use super::*;
    use finch_types::{CollectionSchema, FieldSchema, IndexParams, FlatIndexParams, MetricType, QuantizeType};

    #[test]
    fn test_upsert_updates_in_memory_vector_store() {
        let schema = CollectionSchema::new("c").with_field({
            let mut f = FieldSchema::new("v", DataType::VectorFp32);
            f.dimension = Some(2);
            f.index_params = Some(IndexParams::Flat(FlatIndexParams {
                metric: MetricType::L2,
                quantize: QuantizeType::Undefined,
                column_major: false,
            }));
            f
        });

        let mut seg = WritingSegment::new(0, schema).unwrap();

        let mut d1 = Doc::new("a");
        d1.fields.insert("v".to_string(), Value::VecF32(vec![1.0, 0.0]));
        seg.insert(1, d1).unwrap();

        // Upsert with a different vector should replace (not duplicate) the in-memory entry.
        let mut d2 = Doc::new("a");
        d2.fields.insert("v".to_string(), Value::VecF32(vec![0.0, 1.0]));
        let old = seg.get_doc(1);
        seg.upsert(1, d2, old).unwrap();

        let deleted = roaring::RoaringTreemap::new();
        let res = seg.search_dense_vectors("v", &[0.0, 1.0], 10, &deleted, None).unwrap();
        assert_eq!(res.len(), 1);
        assert_eq!(res[0].0, 1);
        assert!(res[0].1 <= 1e-6);

        // Upsert removing the vector should remove it from the in-memory store.
        let d3 = Doc::new("a");
        let old = seg.get_doc(1);
        seg.upsert(1, d3, old).unwrap();
        let res = seg.search_dense_vectors("v", &[0.0, 1.0], 10, &deleted, None).unwrap();
        assert!(res.is_empty());
    }
}
