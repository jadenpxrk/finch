//! FLAT (brute-force) sparse vector index

use super::{doc_filter_allows, DocFilter, TopkHeap};
use byteorder::{LittleEndian, ReadBytesExt, WriteBytesExt};
use finch_types::{FlatIndexParams, QuantizeType, Status, ZResult};
use half::f16;
use std::io::Cursor;

/// A sparse vector with sorted indices
#[derive(Debug, Clone)]
pub struct SparseVector {
    pub indices: Vec<u32>,
    pub values: SparseValues,
}

#[derive(Debug, Clone)]
pub enum SparseValues {
    F32(Vec<f32>),
    F16(Vec<f16>),
}

impl SparseVector {
    pub fn new(indices: Vec<u32>, values: Vec<f32>) -> Self {
        SparseVector {
            indices,
            values: SparseValues::F32(values),
        }
    }

    pub fn new_f16(indices: Vec<u32>, values: Vec<f16>) -> Self {
        SparseVector {
            indices,
            values: SparseValues::F16(values),
        }
    }

    pub fn quantize_to_f16(&self) -> Self {
        match &self.values {
            SparseValues::F16(v) => SparseVector::new_f16(self.indices.clone(), v.clone()),
            SparseValues::F32(v) => {
                let halfs: Vec<f16> = v.iter().map(|&x| f16::from_f32(x)).collect();
                SparseVector::new_f16(self.indices.clone(), halfs)
            }
        }
    }

    /// Sparse dot product with another sparse vector
    pub fn dot(&self, other: &SparseVector) -> f32 {
        fn get(values: &SparseValues, i: usize) -> f32 {
            match values {
                SparseValues::F32(v) => v[i],
                SparseValues::F16(v) => v[i].to_f32(),
            }
        }

        let mut result = 0.0f32;
        let mut i = 0;
        let mut j = 0;
        while i < self.indices.len() && j < other.indices.len() {
            match self.indices[i].cmp(&other.indices[j]) {
                std::cmp::Ordering::Equal => {
                    result += get(&self.values, i) * get(&other.values, j);
                    i += 1;
                    j += 1;
                }
                std::cmp::Ordering::Less => i += 1,
                std::cmp::Ordering::Greater => j += 1,
            }
        }
        result
    }

    #[inline]
    pub fn dot_encoded(&self, encoded: &[u8], quantize: QuantizeType) -> f32 {
        #[inline]
        fn get_query_value(q: &SparseVector, i: usize) -> f32 {
            match &q.values {
                SparseValues::F32(v) => v[i],
                SparseValues::F16(v) => v[i].to_f32(),
            }
        }

        if encoded.len() < 4 {
            return 0.0;
        }
        let n = u32::from_le_bytes([encoded[0], encoded[1], encoded[2], encoded[3]]) as usize;
        let idx_bytes = n.saturating_mul(4);
        let val_bytes = match quantize {
            QuantizeType::Fp16 => n.saturating_mul(2),
            _ => n.saturating_mul(4),
        };
        let total = 4usize.saturating_add(idx_bytes).saturating_add(val_bytes);
        if total != encoded.len() {
            return 0.0;
        }

        let q_idx = self.indices.as_slice();
        if q_idx.is_empty() || n == 0 {
            return 0.0;
        }

        let mut idx_pos = 4usize;
        let mut val_pos = 4usize + idx_bytes;
        let mut qi = 0usize;
        let mut dot = 0.0f32;

        for _ in 0..n {
            if qi >= q_idx.len() {
                break;
            }
            let b = &encoded[idx_pos..idx_pos + 4];
            let idx = u32::from_le_bytes([b[0], b[1], b[2], b[3]]);
            idx_pos += 4;

            while qi < q_idx.len() && q_idx[qi] < idx {
                qi += 1;
            }
            if qi >= q_idx.len() {
                break;
            }

            match quantize {
                QuantizeType::Fp16 => {
                    let bits = u16::from_le_bytes([encoded[val_pos], encoded[val_pos + 1]]);
                    let v = f16::from_bits(bits).to_f32();
                    if q_idx[qi] == idx {
                        dot += get_query_value(self, qi) * v;
                        qi += 1;
                    }
                    val_pos += 2;
                }
                _ => {
                    let vb = &encoded[val_pos..val_pos + 4];
                    let v = f32::from_le_bytes([vb[0], vb[1], vb[2], vb[3]]);
                    if q_idx[qi] == idx {
                        dot += get_query_value(self, qi) * v;
                        qi += 1;
                    }
                    val_pos += 4;
                }
            }
        }

        dot
    }

    /// Serialize to bytes: [count: u32][indices: u32*count][values: {f32|f16}*count]
    pub fn serialize_with_quantize(&self, quantize: QuantizeType) -> ZResult<Vec<u8>> {
        let n = self.indices.len();
        let mut buf = Vec::with_capacity(4 + n * 8);
        buf.write_u32::<LittleEndian>(n as u32).unwrap();
        for &idx in &self.indices {
            buf.write_u32::<LittleEndian>(idx).unwrap();
        }

        match quantize {
            QuantizeType::Undefined => {
                for i in 0..n {
                    let v = match &self.values {
                        SparseValues::F32(v) => v[i],
                        SparseValues::F16(v) => v[i].to_f32(),
                    };
                    buf.write_f32::<LittleEndian>(v).unwrap();
                }
            }
            QuantizeType::Fp16 => {
                for i in 0..n {
                    let bits = match &self.values {
                        SparseValues::F16(v) => v[i].to_bits(),
                        SparseValues::F32(v) => f16::from_f32(v[i]).to_bits(),
                    };
                    buf.write_u16::<LittleEndian>(bits).unwrap();
                }
            }
            _ => {
                return Err(Status::invalid_argument(
                    "sparse quantize only supports Fp16",
                ));
            }
        }
        Ok(buf)
    }

    pub fn deserialize_with_quantize(
        data: &[u8],
        quantize: QuantizeType,
    ) -> ZResult<(Self, usize)> {
        let mut cur = Cursor::new(data);
        let n = cur
            .read_u32::<LittleEndian>()
            .map_err(|e| Status::io_error(e.to_string()))? as usize;
        let mut indices = Vec::with_capacity(n);
        for _ in 0..n {
            indices.push(
                cur.read_u32::<LittleEndian>()
                    .map_err(|e| Status::io_error(e.to_string()))?,
            );
        }

        match quantize {
            QuantizeType::Undefined => {
                let mut values = Vec::with_capacity(n);
                for _ in 0..n {
                    values.push(
                        cur.read_f32::<LittleEndian>()
                            .map_err(|e| Status::io_error(e.to_string()))?,
                    );
                }
                let consumed = 4 + n * 8;
                Ok((SparseVector::new(indices, values), consumed))
            }
            QuantizeType::Fp16 => {
                let mut values = Vec::with_capacity(n);
                for _ in 0..n {
                    let bits = cur
                        .read_u16::<LittleEndian>()
                        .map_err(|e| Status::io_error(e.to_string()))?;
                    values.push(f16::from_bits(bits));
                }
                let consumed = 4 + n * 6;
                Ok((SparseVector::new_f16(indices, values), consumed))
            }
            _ => Err(Status::invalid_argument(
                "sparse quantize only supports Fp16",
            )),
        }
    }

    pub fn serialize(&self) -> Vec<u8> {
        self.serialize_with_quantize(QuantizeType::Undefined)
            .unwrap_or_else(|_| Vec::new())
    }

    pub fn deserialize(data: &[u8]) -> ZResult<(Self, usize)> {
        Self::deserialize_with_quantize(data, QuantizeType::Undefined)
    }
}

use super::flat::{segment_array_u64, SegmentArray, SegmentBytes, StorageReader, StorageWriter};

const SEGMENT_KEYS: &str = "SPARSE_KEYS";
const SEGMENT_VECTORS: &str = "SPARSE_VECTORS";
const SEGMENT_OFFSETS: &str = "SPARSE_OFFSETS";
const SEGMENT_META: &str = "SPARSE_META";

#[derive(Default)]
pub struct FlatSparseBuilder {
    keys: Vec<u64>,
    vectors: Vec<SparseVector>,
    quantize: QuantizeType,
}

impl FlatSparseBuilder {
    pub fn new() -> Self {
        FlatSparseBuilder {
            keys: Vec::new(),
            vectors: Vec::new(),
            quantize: QuantizeType::Undefined,
        }
    }

    pub fn new_with_params(params: FlatIndexParams) -> Self {
        FlatSparseBuilder {
            keys: Vec::new(),
            vectors: Vec::new(),
            quantize: params.quantize,
        }
    }

    pub fn add(&mut self, key: u64, vec: SparseVector) -> ZResult<()> {
        self.keys.push(key);
        let v = match self.quantize {
            QuantizeType::Fp16 => vec.quantize_to_f16(),
            QuantizeType::Undefined => vec,
            _ => {
                return Err(Status::invalid_argument(
                    "sparse quantize only supports Fp16",
                ))
            }
        };
        self.vectors.push(v);
        Ok(())
    }

    pub fn len(&self) -> usize {
        self.keys.len()
    }

    pub fn is_empty(&self) -> bool {
        self.keys.is_empty()
    }

    pub fn dump(&self, storage: &mut dyn StorageWriter) -> ZResult<()> {
        // Serialize keys
        let mut keys_buf = Vec::with_capacity(self.keys.len() * 8);
        for &k in &self.keys {
            keys_buf.write_u64::<LittleEndian>(k).unwrap();
        }
        storage.write_segment(SEGMENT_KEYS, &keys_buf)?;

        // Serialize vectors with offsets
        let mut vec_buf = Vec::new();
        let mut offsets = Vec::with_capacity(self.vectors.len() + 1);
        offsets.push(0u64);
        for v in &self.vectors {
            let bytes = v.serialize_with_quantize(self.quantize)?;
            offsets.push(offsets.last().unwrap() + bytes.len() as u64);
            vec_buf.extend_from_slice(&bytes);
        }
        storage.write_segment(SEGMENT_VECTORS, &vec_buf)?;

        let mut off_buf = Vec::with_capacity(offsets.len() * 8);
        for &o in &offsets {
            off_buf.write_u64::<LittleEndian>(o).unwrap();
        }
        storage.write_segment(SEGMENT_OFFSETS, &off_buf)?;

        // Write count
        let mut meta = Vec::new();
        meta.write_u64::<LittleEndian>(self.keys.len() as u64)
            .unwrap();
        meta.write_u32::<LittleEndian>(self.quantize as u32)
            .unwrap();
        storage.write_segment(SEGMENT_META, &meta)?;

        Ok(())
    }
}

pub struct FlatSparseSearcher {
    keys: SegmentArray<u64>,
    vec_bytes: SegmentBytes,
    offsets: SegmentArray<u64>, // count + 1
    quantize: QuantizeType,
}

impl FlatSparseSearcher {
    fn validate_vector_encoding(
        count: usize,
        vec_bytes: &[u8],
        offsets: &[u64],
        quantize: QuantizeType,
    ) -> ZResult<()> {
        if offsets.len() != count + 1 {
            return Err(Status::io_error("SPARSE offsets length mismatch"));
        }
        let total = vec_bytes.len() as u64;
        for i in 0..count {
            let start = offsets[i];
            let end = offsets[i + 1];
            if start > end || end > total {
                return Err(Status::io_error("SPARSE vector offsets out of range"));
            }
            let len = (end - start) as usize;
            if len < 4 {
                return Err(Status::io_error("SPARSE vector entry truncated"));
            }
            let base = start as usize;
            let cnt = u32::from_le_bytes([
                vec_bytes[base],
                vec_bytes[base + 1],
                vec_bytes[base + 2],
                vec_bytes[base + 3],
            ]) as usize;
            let expected = match quantize {
                QuantizeType::Fp16 => 4usize.saturating_add(cnt.saturating_mul(6)),
                _ => 4usize.saturating_add(cnt.saturating_mul(8)),
            };
            if expected != len {
                return Err(Status::io_error("SPARSE vector entry length mismatch"));
            }
        }
        Ok(())
    }

    #[inline]
    fn vector_slice(&self, i: usize) -> &[u8] {
        let offs = self.offsets.as_slice();
        let start = offs[i] as usize;
        let end = offs[i + 1] as usize;
        &self.vec_bytes.as_slice()[start..end]
    }

    pub fn load_with_params(
        storage: &dyn StorageReader,
        params: &FlatIndexParams,
    ) -> ZResult<Self> {
        let meta = storage.read_segment(SEGMENT_META)?;
        let (count, quantize) = {
            let mut cur = Cursor::new(meta.as_slice());
            let count = cur
                .read_u64::<LittleEndian>()
                .map_err(|e| Status::io_error(e.to_string()))? as usize;
            let quantize = if (cur.position() as usize) + 4 <= meta.as_slice().len() {
                let raw = cur
                    .read_u32::<LittleEndian>()
                    .map_err(|e| Status::io_error(e.to_string()))?;
                match raw {
                    1 => QuantizeType::Fp16,
                    2 => QuantizeType::Int8,
                    3 => QuantizeType::Int4,
                    _ => QuantizeType::Undefined,
                }
            } else {
                QuantizeType::Undefined
            };
            (count, quantize)
        };

        if quantize != params.quantize {
            return Err(Status::invalid_argument(
                "sparse quantize mismatch between index and params",
            ));
        }

        let keys_data = storage.read_segment(SEGMENT_KEYS)?;
        let keys = segment_array_u64(keys_data)?;
        if keys.len() != count {
            return Err(Status::io_error("SPARSE keys length mismatch"));
        }

        let vec_data = storage.read_segment(SEGMENT_VECTORS)?;
        let off_data = storage.read_segment(SEGMENT_OFFSETS)?;
        let offsets = segment_array_u64(off_data)?;
        let vec_bytes = vec_data.as_slice();
        Self::validate_vector_encoding(count, vec_bytes, offsets.as_slice(), quantize)?;

        Ok(FlatSparseSearcher {
            keys,
            vec_bytes: vec_data,
            offsets,
            quantize,
        })
    }

    pub fn load(storage: &dyn StorageReader) -> ZResult<Self> {
        // Backward-compatible load: trusts whatever encoding the index stored.
        let meta = storage.read_segment(SEGMENT_META)?;
        let (count, quantize) = {
            let mut cur = Cursor::new(meta.as_slice());
            let count = cur
                .read_u64::<LittleEndian>()
                .map_err(|e| Status::io_error(e.to_string()))? as usize;
            let quantize = if (cur.position() as usize) + 4 <= meta.as_slice().len() {
                let raw = cur
                    .read_u32::<LittleEndian>()
                    .map_err(|e| Status::io_error(e.to_string()))?;
                match raw {
                    1 => QuantizeType::Fp16,
                    2 => QuantizeType::Int8,
                    3 => QuantizeType::Int4,
                    _ => QuantizeType::Undefined,
                }
            } else {
                QuantizeType::Undefined
            };
            (count, quantize)
        };

        let keys_data = storage.read_segment(SEGMENT_KEYS)?;
        let keys = segment_array_u64(keys_data)?;
        if keys.len() != count {
            return Err(Status::io_error("SPARSE keys length mismatch"));
        }

        let vec_data = storage.read_segment(SEGMENT_VECTORS)?;
        let off_data = storage.read_segment(SEGMENT_OFFSETS)?;
        let offsets = segment_array_u64(off_data)?;
        let vec_bytes = vec_data.as_slice();
        Self::validate_vector_encoding(count, vec_bytes, offsets.as_slice(), quantize)?;

        Ok(FlatSparseSearcher {
            keys,
            vec_bytes: vec_data,
            offsets,
            quantize,
        })
    }

    pub fn search(
        &self,
        query: &SparseVector,
        topk: usize,
        filter: Option<&dyn DocFilter>,
    ) -> ZResult<Vec<(u64, f32)>> {
        let mut heap = TopkHeap::new(topk);
        let keys = self.keys.as_slice();
        for (i, &key) in keys.iter().enumerate() {
            let allowed = doc_filter_allows(filter, key)?;
            if !allowed {
                continue;
            }
            let score = query.dot_encoded(self.vector_slice(i), self.quantize);
            // internal ranking uses a "distance-like" score where smaller is better.
            // For sparse IP, we use neg inner-product (smaller => larger similarity).
            heap.push(-score, key);
        }
        Ok(heap.into_sorted())
    }
}

#[cfg(test)]
mod tests {
    use super::super::flat::MemoryStorage;
    use super::*;

    #[test]
    fn test_sparse_dot() {
        let a = SparseVector::new(vec![0, 2, 4], vec![1.0, 2.0, 3.0]);
        let b = SparseVector::new(vec![0, 1, 2], vec![1.0, 5.0, 2.0]);
        // dot = 1*1 + 2*2 = 5
        assert!((a.dot(&b) - 5.0).abs() < 1e-6);
    }

    #[test]
    fn test_flat_sparse_build_search() {
        let mut builder = FlatSparseBuilder::new();
        builder
            .add(1, SparseVector::new(vec![0, 2], vec![1.0, 1.0]))
            .unwrap();
        builder
            .add(2, SparseVector::new(vec![1, 3], vec![1.0, 1.0]))
            .unwrap();

        let mut storage = MemoryStorage::new();
        builder.dump(&mut storage).unwrap();

        let searcher = FlatSparseSearcher::load(&storage).unwrap();
        let query = SparseVector::new(vec![0, 2], vec![1.0, 1.0]);
        let results = searcher.search(&query, 2, None).unwrap();
        assert_eq!(results[0].0, 1);
    }

    #[test]
    fn test_flat_sparse_fp16_encoding_round_trip() {
        let params = FlatIndexParams {
            metric: finch_types::MetricType::InnerProduct,
            quantize: QuantizeType::Fp16,
            column_major: false,
        };
        let mut builder = FlatSparseBuilder::new_with_params(params.clone());
        builder
            .add(1, SparseVector::new(vec![0, 2], vec![1.0, 0.25]))
            .unwrap();

        let mut storage = MemoryStorage::new();
        builder.dump(&mut storage).unwrap();

        let searcher = FlatSparseSearcher::load_with_params(&storage, &params).unwrap();
        let query = SparseVector::new(vec![0, 2], vec![1.0, 0.25]);
        let results = searcher.search(&query, 1, None).unwrap();
        assert_eq!(results[0].0, 1);
        // distance-like: negative inner product
        assert!(results[0].1 < 0.0);
    }
}
