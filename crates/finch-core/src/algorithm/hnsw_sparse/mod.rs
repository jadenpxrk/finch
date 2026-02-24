//! HNSW sparse vector index

use std::collections::{BinaryHeap, HashSet};
use std::sync::atomic::{AtomicU32, AtomicUsize, Ordering};
use byteorder::{LittleEndian, ReadBytesExt, WriteBytesExt};
use parking_lot::Mutex;
use rand::Rng;
use finch_types::{HnswIndexParams, QuantizeType, Status, ZResult};
use super::flat_sparse::SparseVector;
use super::{DocFilter, TopkHeap};
use super::flat::{StorageReader, StorageWriter};
use std::io::{Cursor, Write as IoWrite};

/// Min-heap for sparse HNSW beam search
#[derive(PartialEq)]
struct MinDistNode(f32, u32);
impl Eq for MinDistNode {}
impl PartialOrd for MinDistNode {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        other.0.partial_cmp(&self.0)
    }
}
impl Ord for MinDistNode {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        self.partial_cmp(other).unwrap_or(std::cmp::Ordering::Equal)
    }
}

#[derive(PartialEq)]
struct MaxDistNode(f32, u32);
impl Eq for MaxDistNode {}
impl PartialOrd for MaxDistNode {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        self.0.partial_cmp(&other.0)
    }
}
impl Ord for MaxDistNode {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        self.partial_cmp(other).unwrap_or(std::cmp::Ordering::Equal)
    }
}

/// Negative sparse dot product (so smaller = more similar)
fn sparse_neg_ip(a: &SparseVector, b: &SparseVector) -> f32 {
    -a.dot(b)
}

const SEG_KEYS: &str = "HNSW_SPARSE_KEYS";
const SEG_VECTORS: &str = "HNSW_SPARSE_VECTORS";
const SEG_OFFSETS: &str = "HNSW_SPARSE_OFFSETS";
const SEG_L0: &str = "HNSW_SPARSE_L0";
const SEG_META: &str = "HNSW_SPARSE_META";

pub struct HnswSparseBuilder {
    params: HnswIndexParams,
    keys: parking_lot::RwLock<Vec<u64>>,
    vectors: parking_lot::RwLock<Vec<SparseVector>>,
    levels: parking_lot::RwLock<Vec<usize>>,
    l0_neighbors: parking_lot::RwLock<Vec<Vec<u32>>>,
    upper_neighbors: parking_lot::RwLock<Vec<Vec<Vec<u32>>>>,
    entry_point: AtomicU32,
    max_level: AtomicUsize,
    node_locks: Vec<Mutex<()>>,
}

impl HnswSparseBuilder {
    pub fn new(params: HnswIndexParams) -> Self {
        let mut locks = Vec::with_capacity(256);
        for _ in 0..256 {
            locks.push(Mutex::new(()));
        }
        HnswSparseBuilder {
            params,
            keys: parking_lot::RwLock::new(Vec::new()),
            vectors: parking_lot::RwLock::new(Vec::new()),
            levels: parking_lot::RwLock::new(Vec::new()),
            l0_neighbors: parking_lot::RwLock::new(Vec::new()),
            upper_neighbors: parking_lot::RwLock::new(Vec::new()),
            entry_point: AtomicU32::new(u32::MAX),
            max_level: AtomicUsize::new(0),
            node_locks: locks,
        }
    }

    fn random_level(&self) -> usize {
        let mut rng = rand::thread_rng();
        let scale = 1.0 / (self.params.scaling_factor as f64).ln();
        let mut level = 0;
        while rng.gen::<f64>() < scale && level < 32 {
            level += 1;
        }
        level
    }

    pub fn add(&self, key: u64, vec: SparseVector) -> ZResult<()> {
        let vec = match self.params.quantize {
            QuantizeType::Undefined => vec,
            QuantizeType::Fp16 => vec.quantize_to_f16(),
            _ => {
                return Err(Status::invalid_argument(
                    "sparse quantize only supports Fp16",
                ));
            }
        };
        let level = self.random_level();
        let node_id: u32 = {
            let mut keys = self.keys.write();
            let id = keys.len() as u32;
            keys.push(key);
            drop(keys);

            let mut vecs = self.vectors.write();
            vecs.push(vec.clone());
            drop(vecs);

            let mut levels = self.levels.write();
            levels.push(level);
            drop(levels);

            let l0_m = self.params.m * 2;
            let mut l0 = self.l0_neighbors.write();
            l0.push(vec![u32::MAX; l0_m]);
            drop(l0);

            let mut upper = self.upper_neighbors.write();
            while upper.len() <= level {
                upper.push(Vec::new());
            }
            for lv in 0..upper.len() {
                if lv < level {
                    upper[lv].push(vec![u32::MAX; self.params.m]);
                }
            }
            id
        };

        let entry = self.entry_point.load(Ordering::Relaxed);
        if entry == u32::MAX {
            self.entry_point.store(node_id, Ordering::Relaxed);
            self.max_level.store(level, Ordering::Relaxed);
            return Ok(());
        }

        let current_max = self.max_level.load(Ordering::Relaxed);
        let mut ep = entry;
        let mut ep_dist = {
            let vecs = self.vectors.read();
            sparse_neg_ip(&vec, &vecs[ep as usize])
        };

        // Greedy descent from max_level to level+1
        for lv in (level + 1..=current_max).rev() {
            let mut changed = true;
            while changed {
                changed = false;
                let neighbors = self.get_neighbors(ep, lv);
                for &nb in &neighbors {
                    if nb == u32::MAX { continue; }
                    let d = {
                        let vecs = self.vectors.read();
                        sparse_neg_ip(&vec, &vecs[nb as usize])
                    };
                    if d < ep_dist {
                        ep_dist = d;
                        ep = nb;
                        changed = true;
                    }
                }
            }
        }

        // Beam search at each level
        let m = self.params.m;
        let ef = self.params.ef_construction;
        for lv in (0..=level.min(current_max)).rev() {
            let candidates = self.beam_search(&vec, ep, ef, lv);
            let selected: Vec<u32> = candidates.iter().take(if lv == 0 { m * 2 } else { m }).map(|&(_, n)| n).collect();
            self.set_neighbors(node_id, lv, &selected);

            let max_m = if lv == 0 { m * 2 } else { m };
            for &nb in &selected {
                if nb == u32::MAX { continue; }
                let _guard = self.node_locks[(nb as usize) % 256].lock();
                let mut nb_nbs = self.get_neighbors(nb, lv);
                nb_nbs.retain(|&x| x != u32::MAX);
                nb_nbs.push(node_id);
                if nb_nbs.len() > max_m {
                    let vecs = self.vectors.read();
                    let nb_vec = &vecs[nb as usize];
                    nb_nbs.sort_by(|&a, &b| {
                        let da = sparse_neg_ip(nb_vec, &vecs[a as usize]);
                        let db = sparse_neg_ip(nb_vec, &vecs[b as usize]);
                        da.partial_cmp(&db).unwrap_or(std::cmp::Ordering::Equal)
                    });
                    nb_nbs.truncate(max_m);
                }
                self.set_neighbors(nb, lv, &nb_nbs);
            }

            if !candidates.is_empty() {
                ep = candidates[0].1;
            }
        }

        if level > current_max {
            self.entry_point.store(node_id, Ordering::Relaxed);
            self.max_level.store(level, Ordering::Relaxed);
        }

        Ok(())
    }

    fn get_neighbors(&self, node: u32, level: usize) -> Vec<u32> {
        if level == 0 {
            self.l0_neighbors.read()[node as usize].clone()
        } else {
            let upper = self.upper_neighbors.read();
            let lv_idx = level - 1;
            if lv_idx < upper.len() && (node as usize) < upper[lv_idx].len() {
                upper[lv_idx][node as usize].clone()
            } else {
                Vec::new()
            }
        }
    }

    fn set_neighbors(&self, node: u32, level: usize, nbs: &[u32]) {
        if level == 0 {
            let mut l0 = self.l0_neighbors.write();
            let slot = &mut l0[node as usize];
            slot.iter_mut().for_each(|x| *x = u32::MAX);
            for (i, &nb) in nbs.iter().enumerate().take(slot.len()) {
                slot[i] = nb;
            }
        } else {
            let mut upper = self.upper_neighbors.write();
            let lv_idx = level - 1;
            if lv_idx < upper.len() && (node as usize) < upper[lv_idx].len() {
                let slot = &mut upper[lv_idx][node as usize];
                slot.iter_mut().for_each(|x| *x = u32::MAX);
                for (i, &nb) in nbs.iter().enumerate().take(slot.len()) {
                    slot[i] = nb;
                }
            }
        }
    }

    fn beam_search(&self, query: &SparseVector, entry: u32, ef: usize, level: usize) -> Vec<(f32, u32)> {
        let mut visited: HashSet<u32> = HashSet::new();
        let vecs = self.vectors.read();
        let entry_dist = sparse_neg_ip(query, &vecs[entry as usize]);
        drop(vecs);

        let mut cands: BinaryHeap<MinDistNode> = BinaryHeap::new();
        let mut results: BinaryHeap<MaxDistNode> = BinaryHeap::new();

        cands.push(MinDistNode(entry_dist, entry));
        results.push(MaxDistNode(entry_dist, entry));
        visited.insert(entry);

        while let Some(MinDistNode(dist, node)) = cands.pop() {
            let worst = results.peek().map(|d| d.0).unwrap_or(f32::INFINITY);
            if dist > worst && results.len() >= ef {
                break;
            }

            let neighbors = self.get_neighbors(node, level);
            for &nb in &neighbors {
                if nb == u32::MAX || visited.contains(&nb) { continue; }
                visited.insert(nb);
                let d = {
                    let vecs = self.vectors.read();
                    sparse_neg_ip(query, &vecs[nb as usize])
                };
                let worst = results.peek().map(|d| d.0).unwrap_or(f32::INFINITY);
                if d < worst || results.len() < ef {
                    cands.push(MinDistNode(d, nb));
                    results.push(MaxDistNode(d, nb));
                    if results.len() > ef {
                        results.pop();
                    }
                }
            }
        }

        let mut res: Vec<(f32, u32)> = results.into_iter().map(|d| (d.0, d.1)).collect();
        res.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));
        res
    }

    pub fn dump(&self, storage: &mut dyn StorageWriter) -> ZResult<()> {
        let keys = self.keys.read();
        let vecs = self.vectors.read();
        let levels = self.levels.read();
        let l0 = self.l0_neighbors.read();
        let upper = self.upper_neighbors.read();
        let n = keys.len();

        let mut keys_buf = Vec::with_capacity(n * 8);
        for &k in keys.iter() {
            keys_buf.write_u64::<LittleEndian>(k).unwrap();
        }
        storage.write_segment(SEG_KEYS, &keys_buf)?;

        let mut vec_buf = Vec::new();
        let mut offsets = vec![0u64];
        for v in vecs.iter() {
            let bytes = v.serialize_with_quantize(self.params.quantize)?;
            offsets.push(offsets.last().unwrap() + bytes.len() as u64);
            vec_buf.extend_from_slice(&bytes);
        }
        storage.write_segment(SEG_VECTORS, &vec_buf)?;

        let mut off_buf = Vec::with_capacity(offsets.len() * 8);
        for &o in &offsets {
            off_buf.write_u64::<LittleEndian>(o).unwrap();
        }
        storage.write_segment(SEG_OFFSETS, &off_buf)?;

        let l0_m = self.params.m * 2;
        let mut l0_buf = Vec::with_capacity(n * l0_m * 4);
        for row in l0.iter() {
            for &nb in row.iter().take(l0_m) {
                l0_buf.write_u32::<LittleEndian>(nb).unwrap();
            }
        }
        storage.write_segment(SEG_L0, &l0_buf)?;

        let max_level = self.max_level.load(Ordering::Relaxed);
        let ep = self.entry_point.load(Ordering::Relaxed);
        let mut meta = Vec::new();
        meta.write_u64::<LittleEndian>(n as u64).unwrap();
        meta.write_u32::<LittleEndian>(ep).unwrap();
        meta.write_u32::<LittleEndian>(max_level as u32).unwrap();
        meta.write_u32::<LittleEndian>(self.params.m as u32).unwrap();
        meta.write_u32::<LittleEndian>(self.params.quantize as u32).unwrap();
        storage.write_segment(SEG_META, &meta)?;

        Ok(())
    }
}

pub struct HnswSparseSearcher {
    keys: Vec<u64>,
    vectors: Vec<SparseVector>,
    l0_neighbors: Vec<Vec<u32>>,
    entry_point: u32,
    max_level: usize,
    m: usize,
    count: usize,
}

impl HnswSparseSearcher {
    pub fn load_with_params(storage: &dyn StorageReader, params: &HnswIndexParams) -> ZResult<Self> {
        let meta = storage.read_segment(SEG_META)?;
        let mut cur = Cursor::new(meta.as_slice());
        let n = cur.read_u64::<LittleEndian>().map_err(|e| Status::io_error(e.to_string()))? as usize;
        let ep = cur.read_u32::<LittleEndian>().map_err(|e| Status::io_error(e.to_string()))?;
        let max_level = cur.read_u32::<LittleEndian>().map_err(|e| Status::io_error(e.to_string()))? as usize;
        let m = cur.read_u32::<LittleEndian>().map_err(|e| Status::io_error(e.to_string()))? as usize;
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

        if quantize != params.quantize {
            return Err(Status::invalid_argument("sparse quantize mismatch between index and params"));
        }

        let keys_data = storage.read_segment(SEG_KEYS)?;
        let mut keys = Vec::with_capacity(n);
        let mut kcur = Cursor::new(keys_data.as_slice());
        for _ in 0..n {
            keys.push(kcur.read_u64::<LittleEndian>().map_err(|e| Status::io_error(e.to_string()))?);
        }

        let vec_data = storage.read_segment(SEG_VECTORS)?;
        let off_data = storage.read_segment(SEG_OFFSETS)?;
        let offsets: Vec<u64> = {
            let mut ocur = Cursor::new(off_data.as_slice());
            let mut v = Vec::with_capacity(n + 1);
            for _ in 0..=n {
                v.push(ocur.read_u64::<LittleEndian>().map_err(|e| Status::io_error(e.to_string()))?);
            }
            v
        };
        let mut vectors = Vec::with_capacity(n);
        let vec_bytes = vec_data.as_slice();
        for i in 0..n {
            let start = offsets[i] as usize;
            let (sv, _) = SparseVector::deserialize_with_quantize(&vec_bytes[start..], quantize)?;
            vectors.push(sv);
        }

        let l0_data = storage.read_segment(SEG_L0)?;
        let l0_m = m * 2;
        let mut l0_neighbors = Vec::with_capacity(n);
        let mut l0cur = Cursor::new(l0_data.as_slice());
        for _ in 0..n {
            let mut row = Vec::with_capacity(l0_m);
            for _ in 0..l0_m {
                row.push(l0cur.read_u32::<LittleEndian>().map_err(|e| Status::io_error(e.to_string()))?);
            }
            l0_neighbors.push(row);
        }

        Ok(HnswSparseSearcher { keys, vectors, l0_neighbors, entry_point: ep, max_level, m, count: n })
    }

    pub fn load(storage: &dyn StorageReader) -> ZResult<Self> {
        // Backward-compatible load: trusts whatever encoding the index stored.
        let meta = storage.read_segment(SEG_META)?;
        let mut cur = Cursor::new(meta.as_slice());
        let n = cur.read_u64::<LittleEndian>().map_err(|e| Status::io_error(e.to_string()))? as usize;
        let ep = cur.read_u32::<LittleEndian>().map_err(|e| Status::io_error(e.to_string()))?;
        let max_level = cur.read_u32::<LittleEndian>().map_err(|e| Status::io_error(e.to_string()))? as usize;
        let m = cur.read_u32::<LittleEndian>().map_err(|e| Status::io_error(e.to_string()))? as usize;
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

        let keys_data = storage.read_segment(SEG_KEYS)?;
        let mut keys = Vec::with_capacity(n);
        let mut kcur = Cursor::new(keys_data.as_slice());
        for _ in 0..n {
            keys.push(kcur.read_u64::<LittleEndian>().map_err(|e| Status::io_error(e.to_string()))?);
        }

        let vec_data = storage.read_segment(SEG_VECTORS)?;
        let off_data = storage.read_segment(SEG_OFFSETS)?;
        let offsets: Vec<u64> = {
            let mut ocur = Cursor::new(off_data.as_slice());
            let mut v = Vec::with_capacity(n + 1);
            for _ in 0..=n {
                v.push(ocur.read_u64::<LittleEndian>().map_err(|e| Status::io_error(e.to_string()))?);
            }
            v
        };
        let mut vectors = Vec::with_capacity(n);
        let vec_bytes = vec_data.as_slice();
        for i in 0..n {
            let start = offsets[i] as usize;
            let (sv, _) = SparseVector::deserialize_with_quantize(&vec_bytes[start..], quantize)?;
            vectors.push(sv);
        }

        let l0_data = storage.read_segment(SEG_L0)?;
        let l0_m = m * 2;
        let mut l0_neighbors = Vec::with_capacity(n);
        let mut l0cur = Cursor::new(l0_data.as_slice());
        for _ in 0..n {
            let mut row = Vec::with_capacity(l0_m);
            for _ in 0..l0_m {
                row.push(l0cur.read_u32::<LittleEndian>().map_err(|e| Status::io_error(e.to_string()))?);
            }
            l0_neighbors.push(row);
        }

        Ok(HnswSparseSearcher { keys, vectors, l0_neighbors, entry_point: ep, max_level, m, count: n })
    }

    pub fn search(
        &self,
        query: &SparseVector,
        topk: usize,
        ef: usize,
        filter: Option<&dyn DocFilter>,
    ) -> ZResult<Vec<(u64, f32)>> {
        if self.count == 0 {
            return Ok(Vec::new());
        }
        let ef = ef.max(topk);
        let mut ep = self.entry_point;
        let mut ep_dist = sparse_neg_ip(query, &self.vectors[ep as usize]);

        // Beam search at L0
        let mut visited: HashSet<u32> = HashSet::new();
        let mut cands: BinaryHeap<MinDistNode> = BinaryHeap::new();
        let mut results: BinaryHeap<MaxDistNode> = BinaryHeap::new();
        cands.push(MinDistNode(ep_dist, ep));
        results.push(MaxDistNode(ep_dist, ep));
        visited.insert(ep);

        while let Some(MinDistNode(dist, node)) = cands.pop() {
            let worst = results.peek().map(|d| d.0).unwrap_or(f32::INFINITY);
            if dist > worst && results.len() >= ef { break; }
            for &nb in &self.l0_neighbors[node as usize] {
                if nb == u32::MAX || visited.contains(&nb) { continue; }
                visited.insert(nb);
                let d = sparse_neg_ip(query, &self.vectors[nb as usize]);
                let worst = results.peek().map(|d| d.0).unwrap_or(f32::INFINITY);
                if d < worst || results.len() < ef {
                    cands.push(MinDistNode(d, nb));
                    results.push(MaxDistNode(d, nb));
                    if results.len() > ef { results.pop(); }
                }
            }
        }

        let mut heap = TopkHeap::new(topk);
        for MaxDistNode(dist, node) in results {
            let key = self.keys[node as usize];
            if filter.map(|f| f.is_valid(key)).unwrap_or(true) {
                // zvec parity: return distance-like scores (negative inner product).
                heap.push(dist, key);
            }
        }

        Ok(heap.into_sorted())
    }
}
