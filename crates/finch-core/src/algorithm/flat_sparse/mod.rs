//! FLAT (brute-force) sparse vector index

use byteorder::{LittleEndian, ReadBytesExt, WriteBytesExt};
use finch_types::{FlatIndexParams, QuantizeType, Status, ZResult};
use half::f16;
use std::io::{Cursor, Write as IoWrite};
use super::{DocFilter, TopkHeap};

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
        SparseVector { indices, values: SparseValues::F32(values) }
    }

    pub fn new_f16(indices: Vec<u32>, values: Vec<f16>) -> Self {
        SparseVector { indices, values: SparseValues::F16(values) }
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
                return Err(Status::invalid_argument("sparse quantize only supports Fp16"));
            }
        }
        Ok(buf)
    }

    pub fn deserialize_with_quantize(data: &[u8], quantize: QuantizeType) -> ZResult<(Self, usize)> {
        let mut cur = Cursor::new(data);
        let n = cur.read_u32::<LittleEndian>().map_err(|e| Status::io_error(e.to_string()))? as usize;
        let mut indices = Vec::with_capacity(n);
        for _ in 0..n {
            indices.push(cur.read_u32::<LittleEndian>().map_err(|e| Status::io_error(e.to_string()))?);
        }

        match quantize {
            QuantizeType::Undefined => {
                let mut values = Vec::with_capacity(n);
                for _ in 0..n {
                    values.push(cur.read_f32::<LittleEndian>().map_err(|e| Status::io_error(e.to_string()))?);
                }
                let consumed = 4 + n * 8;
                Ok((SparseVector::new(indices, values), consumed))
            }
            QuantizeType::Fp16 => {
                let mut values = Vec::with_capacity(n);
                for _ in 0..n {
                    let bits = cur.read_u16::<LittleEndian>().map_err(|e| Status::io_error(e.to_string()))?;
                    values.push(f16::from_bits(bits));
                }
                let consumed = 4 + n * 6;
                Ok((SparseVector::new_f16(indices, values), consumed))
            }
            _ => Err(Status::invalid_argument("sparse quantize only supports Fp16")),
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

use super::flat::{StorageReader, StorageWriter};

const SEGMENT_KEYS: &str = "SPARSE_KEYS";
const SEGMENT_VECTORS: &str = "SPARSE_VECTORS";
const SEGMENT_OFFSETS: &str = "SPARSE_OFFSETS";
const SEGMENT_META: &str = "SPARSE_META";

pub struct FlatSparseBuilder {
    keys: Vec<u64>,
    vectors: Vec<SparseVector>,
    quantize: QuantizeType,
}

impl FlatSparseBuilder {
    pub fn new() -> Self {
        FlatSparseBuilder { keys: Vec::new(), vectors: Vec::new(), quantize: QuantizeType::Undefined }
    }

    pub fn new_with_params(params: FlatIndexParams) -> Self {
        FlatSparseBuilder { keys: Vec::new(), vectors: Vec::new(), quantize: params.quantize }
    }

    pub fn add(&mut self, key: u64, vec: SparseVector) -> ZResult<()> {
        self.keys.push(key);
        let v = match self.quantize {
            QuantizeType::Fp16 => vec.quantize_to_f16(),
            QuantizeType::Undefined => vec,
            _ => return Err(Status::invalid_argument("sparse quantize only supports Fp16")),
        };
        self.vectors.push(v);
        Ok(())
    }

    pub fn len(&self) -> usize {
        self.keys.len()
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
        meta.write_u64::<LittleEndian>(self.keys.len() as u64).unwrap();
        meta.write_u32::<LittleEndian>(self.quantize as u32).unwrap();
        storage.write_segment(SEGMENT_META, &meta)?;

        Ok(())
    }
}

pub struct FlatSparseSearcher {
    keys: Vec<u64>,
    vectors: Vec<SparseVector>,
}

impl FlatSparseSearcher {
    pub fn load_with_params(storage: &dyn StorageReader, params: &FlatIndexParams) -> ZResult<Self> {
        let meta = storage.read_segment(SEGMENT_META)?;
        let (count, quantize) = {
            let mut cur = Cursor::new(meta.as_slice());
            let count = cur.read_u64::<LittleEndian>().map_err(|e| Status::io_error(e.to_string()))? as usize;
            let quantize = if (cur.position() as usize) + 4 <= meta.as_slice().len() {
                let raw = cur.read_u32::<LittleEndian>().map_err(|e| Status::io_error(e.to_string()))?;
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
            return Err(Status::invalid_argument("sparse quantize mismatch between index and params"));
        }

        let keys_data = storage.read_segment(SEGMENT_KEYS)?;
        let mut keys = Vec::with_capacity(count);
        {
            let mut cur = Cursor::new(keys_data.as_slice());
            for _ in 0..count {
                keys.push(cur.read_u64::<LittleEndian>().map_err(|e| Status::io_error(e.to_string()))?);
            }
        }

        let vec_data = storage.read_segment(SEGMENT_VECTORS)?;
        let off_data = storage.read_segment(SEGMENT_OFFSETS)?;
        let offsets: Vec<u64> = {
            let mut cur = Cursor::new(off_data.as_slice());
            let mut v = Vec::with_capacity(count + 1);
            for _ in 0..=count {
                v.push(cur.read_u64::<LittleEndian>().map_err(|e| Status::io_error(e.to_string()))?);
            }
            v
        };

        let mut vectors = Vec::with_capacity(count);
        let vec_bytes = vec_data.as_slice();
        for i in 0..count {
            let start = offsets[i] as usize;
            let (sv, _) = SparseVector::deserialize_with_quantize(&vec_bytes[start..], quantize)?;
            vectors.push(sv);
        }

        Ok(FlatSparseSearcher { keys, vectors })
    }

    pub fn load(storage: &dyn StorageReader) -> ZResult<Self> {
        // Backward-compatible load: trusts whatever encoding the index stored.
        let meta = storage.read_segment(SEGMENT_META)?;
        let (count, quantize) = {
            let mut cur = Cursor::new(meta.as_slice());
            let count = cur.read_u64::<LittleEndian>().map_err(|e| Status::io_error(e.to_string()))? as usize;
            let quantize = if (cur.position() as usize) + 4 <= meta.as_slice().len() {
                let raw = cur.read_u32::<LittleEndian>().map_err(|e| Status::io_error(e.to_string()))?;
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
        let mut keys = Vec::with_capacity(count);
        {
            let mut cur = Cursor::new(keys_data.as_slice());
            for _ in 0..count {
                keys.push(cur.read_u64::<LittleEndian>().map_err(|e| Status::io_error(e.to_string()))?);
            }
        }

        let vec_data = storage.read_segment(SEGMENT_VECTORS)?;
        let off_data = storage.read_segment(SEGMENT_OFFSETS)?;
        let offsets: Vec<u64> = {
            let mut cur = Cursor::new(off_data.as_slice());
            let mut v = Vec::with_capacity(count + 1);
            for _ in 0..=count {
                v.push(cur.read_u64::<LittleEndian>().map_err(|e| Status::io_error(e.to_string()))?);
            }
            v
        };

        let mut vectors = Vec::with_capacity(count);
        let vec_bytes = vec_data.as_slice();
        for i in 0..count {
            let start = offsets[i] as usize;
            let (sv, _) = SparseVector::deserialize_with_quantize(&vec_bytes[start..], quantize)?;
            vectors.push(sv);
        }

        Ok(FlatSparseSearcher { keys, vectors })
    }

    pub fn search(
        &self,
        query: &SparseVector,
        topk: usize,
        filter: Option<&dyn DocFilter>,
    ) -> ZResult<Vec<(u64, f32)>> {
        let mut heap = TopkHeap::new(topk);
        for (i, vec) in self.vectors.iter().enumerate() {
            let key = self.keys[i];
            let allowed = filter.map(|f| f.is_valid(key)).unwrap_or(true);
            if !allowed { continue; }
            let score = query.dot(vec);
            // zvec parity: internal ranking uses a "distance-like" score where smaller is better.
            // For sparse IP, we use neg inner-product (smaller => larger similarity).
            heap.push(-score, key);
        }
        Ok(heap.into_sorted())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use super::super::flat::MemoryStorage;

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
        builder.add(1, SparseVector::new(vec![0, 2], vec![1.0, 1.0])).unwrap();
        builder.add(2, SparseVector::new(vec![1, 3], vec![1.0, 1.0])).unwrap();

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
        builder.add(1, SparseVector::new(vec![0, 2], vec![1.0, 0.25])).unwrap();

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
