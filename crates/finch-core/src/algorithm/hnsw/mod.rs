//! HNSW (Hierarchical Navigable Small World) dense vector index

use std::cell::RefCell;
use std::collections::BinaryHeap;
use std::sync::atomic::{AtomicU32, AtomicUsize, Ordering};
use byteorder::{LittleEndian, ReadBytesExt, WriteBytesExt};
use parking_lot::Mutex;
use rand::Rng;
use finch_types::{HnswIndexParams, QuantizeType, Status, ZResult};
use crate::metric::{make_metric, Metric};
use crate::quantizer::{bytes_per_vector, distance_to_quantized, quantize_append, quantize_type_from_u32};
use super::{DocFilter, TopkHeap};
use super::flat::{segment_array_f32, segment_array_u32, segment_array_u64, SegmentArray, SegmentBytes, StorageReader, StorageWriter};
use std::io::{Cursor, Write as IoWrite};

// Segment names
const SEG_KEYS: &str = "HNSW_KEYS";
const SEG_VECTORS: &str = "HNSW_VECTORS";
const SEG_L0_NEIGHBORS: &str = "HNSW_L0_NEIGHBORS";
const SEG_UPPER_NEIGHBORS: &str = "HNSW_UPPER_NEIGHBORS";
const SEG_META: &str = "HNSW_META";
const SEG_LEVELS: &str = "HNSW_LEVELS";

/// Ordered pair for BinaryHeap (max-heap by distance)
#[derive(PartialEq)]
struct DistNode(f32, u32);
impl Eq for DistNode {}
impl PartialOrd for DistNode {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        self.0.partial_cmp(&other.0)
    }
}
impl Ord for DistNode {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        self.partial_cmp(other).unwrap_or(std::cmp::Ordering::Equal)
    }
}

/// Min-heap variant (smallest distance first)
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

struct VisitedList {
    marks: Vec<u32>,
    tag: u32,
}

impl VisitedList {
    fn new() -> Self {
        Self { marks: Vec::new(), tag: 1 }
    }

    fn reset_for_len(&mut self, len: usize) {
        if self.marks.len() < len {
            self.marks.resize(len, 0);
        }
        self.tag = self.tag.wrapping_add(1);
        // If tag wraps to 0, clear and restart from 1.
        if self.tag == 0 {
            self.marks.fill(0);
            self.tag = 1;
        }
    }

    #[inline]
    fn contains(&self, node: u32) -> bool {
        self.marks.get(node as usize).copied().unwrap_or(0) == self.tag
    }

    #[inline]
    fn insert(&mut self, node: u32) {
        if let Some(slot) = self.marks.get_mut(node as usize) {
            *slot = self.tag;
        }
    }
}

thread_local! {
    static VISITED_LIST: RefCell<VisitedList> = RefCell::new(VisitedList::new());
}

pub struct HnswBuilder {
    params: HnswIndexParams,
    dim: usize,
    // Flat row-major vector storage: node_id -> vectors[(node_id*dim)..((node_id+1)*dim)]
    vectors: parking_lot::RwLock<Vec<f32>>,
    keys: parking_lot::RwLock<Vec<u64>>,
    levels: parking_lot::RwLock<Vec<u32>>,
    // L0: flat [count × (2*m)]
    l0_neighbors: parking_lot::RwLock<Vec<u32>>,
    // Upper levels (level>=1): sparse-per-level chunks, aligned by node_id via offsets.
    // lv_idx = level-1. Each present node has exactly `m` neighbors in `neighbors` (filled with u32::MAX).
    upper_neighbors: parking_lot::RwLock<Vec<UpperLevelNeighbors>>,
    entry_point: AtomicU32,
    max_level: AtomicUsize,
    // Fine-grained per-node locking
    node_locks: Vec<Mutex<()>>,
    metric: Box<dyn Metric>,
}

struct UpperLevelNeighbors {
    // offsets[node_id] = start index into `neighbors` (in u32 units), or u32::MAX when node has no slot at this level.
    offsets: Vec<u32>,
    // Concatenated fixed-size chunks (m entries per present node).
    neighbors: Vec<u32>,
}

impl HnswBuilder {
    pub fn new(dim: usize, params: HnswIndexParams) -> Self {
        let metric = make_metric(params.metric);
        // 256 lock buckets
        let mut locks = Vec::with_capacity(256);
        for _ in 0..256 {
            locks.push(Mutex::new(()));
        }
        HnswBuilder {
            params,
            dim,
            vectors: parking_lot::RwLock::new(Vec::new()),
            keys: parking_lot::RwLock::new(Vec::new()),
            levels: parking_lot::RwLock::new(Vec::new()),
            l0_neighbors: parking_lot::RwLock::new(Vec::new()),
            upper_neighbors: parking_lot::RwLock::new(Vec::new()),
            entry_point: AtomicU32::new(u32::MAX),
            max_level: AtomicUsize::new(0),
            node_locks: locks,
            metric,
        }
    }

    /// Assign a random level to a new node
    fn random_level(&self) -> usize {
        let mut rng = rand::thread_rng();
        let mut level = 0;
        let scale = 1.0 / (self.params.scaling_factor as f64).ln();
        while rng.gen::<f64>() < scale && level < 32 {
            level += 1;
        }
        level
    }

    fn node_lock(&self, node_id: u32) -> &Mutex<()> {
        &self.node_locks[(node_id as usize) % 256]
    }

    #[inline]
    fn vec_slice<'a>(&self, vectors: &'a [f32], node_id: u32) -> &'a [f32] {
        let start = (node_id as usize) * self.dim;
        &vectors[start..start + self.dim]
    }

    pub fn add(&self, key: u64, vector: &[f32]) -> ZResult<()> {
        if vector.len() != self.dim {
            return Err(Status::invalid_argument(format!(
                "dim mismatch: expected {}, got {}", self.dim, vector.len()
            )));
        }

        let level = self.random_level();
        let node_id = {
            let mut vecs = self.vectors.write();
            let id = (vecs.len() / self.dim) as u32;
            vecs.extend_from_slice(vector);
            drop(vecs);

            let mut keys = self.keys.write();
            keys.push(key);
            drop(keys);

            let mut levels = self.levels.write();
            levels.push(level as u32);
            drop(levels);

            // Initialize L0 neighbors (2*m slots, initialized to u32::MAX = invalid)
            let l0_m = self.params.m * 2;
            {
                let mut l0 = self.l0_neighbors.write();
                let new_len = l0.len() + l0_m;
                l0.resize(new_len, u32::MAX);
            }

            // Initialize upper-level neighbors
            {
                let mut upper = self.upper_neighbors.write();
                // Ensure we have enough upper levels (for level 1..=node_level).
                while upper.len() < level {
                    upper.push(UpperLevelNeighbors {
                        offsets: vec![u32::MAX; id as usize],
                        neighbors: Vec::new(),
                    });
                }

                // Add this node placeholder to all existing upper levels.
                for lv in 0..upper.len() {
                    upper[lv].offsets.push(u32::MAX);
                }

                // Allocate fixed-size neighbor chunk for levels this node participates in.
                for lv in 0..level {
                    let off = upper[lv].neighbors.len() as u32;
                    let new_len = upper[lv].neighbors.len() + self.params.m;
                    upper[lv].neighbors.resize(new_len, u32::MAX);
                    upper[lv].offsets[id as usize] = off;
                }
                id
            }
        };

        let entry = self.entry_point.load(Ordering::Relaxed);
        if entry == u32::MAX {
            // First node
            self.entry_point.store(node_id, Ordering::Relaxed);
            self.max_level.store(level, Ordering::Relaxed);
            return Ok(());
        }

        let current_max_level = self.max_level.load(Ordering::Relaxed);

        // Phase 1: Greedy descent from max_level to level+1
        let mut ep = entry;
        {
            let vecs = self.vectors.read();
            let upper = self.upper_neighbors.read();
            let mut ep_dist = self.metric.distance(vector, self.vec_slice(&vecs, ep));

            for lv in (level + 1..=current_max_level).rev() {
                let mut changed = true;
                while changed {
                    changed = false;
                    let lv_idx = lv - 1;
                    let neighbors: &[u32] = if lv_idx < upper.len() {
                        let off = upper[lv_idx].offsets.get(ep as usize).copied().unwrap_or(u32::MAX);
                        if off == u32::MAX {
                            &[]
                        } else {
                            let off = off as usize;
                            &upper[lv_idx].neighbors[off..off + self.params.m]
                        }
                    } else {
                        &[]
                    };
                    for &nb in neighbors {
                        if nb == u32::MAX { continue; }
                        let d = self.metric.distance(vector, self.vec_slice(&vecs, nb));
                        if d < ep_dist {
                            ep_dist = d;
                            ep = nb;
                            changed = true;
                        }
                    }
                }
            }
        }

        // Phase 2: Beam search at each level from min(level, max_level) down to 0
        let m = self.params.m;
        let ef = self.params.ef_construction;

        for lv in (0..=level.min(current_max_level)).rev() {
            let candidates = self.beam_search(vector, ep, ef, lv);
            // Select best M neighbors
            let selected = self.select_neighbors(&candidates, if lv == 0 { m * 2 } else { m }, vector, lv);

            // Connect new node to selected neighbors
            let new_node = node_id;
            self.set_neighbors(new_node, lv, &selected);

            // Update reverse links (backlinks)
            for &nb in &selected {
                if nb == u32::MAX { continue; }
                let max_m = if lv == 0 { m * 2 } else { m };
                let _guard = self.node_lock(nb).lock();
                self.add_backlink(nb, lv, new_node, max_m);
            }

            if !candidates.is_empty() {
                ep = candidates[0].1;
            }
        }

        // Update entry point if new node has higher level
        if level > current_max_level {
            self.entry_point.store(node_id, Ordering::Relaxed);
            self.max_level.store(level, Ordering::Relaxed);
        }

        Ok(())
    }

    fn beam_search(&self, query: &[f32], entry: u32, ef: usize, level: usize) -> Vec<(f32, u32)> {
        let vectors = self.vectors.read();
        let l0 = self.l0_neighbors.read();
        let upper = self.upper_neighbors.read();
        let entry_dist = self.metric.distance(query, self.vec_slice(&vectors, entry));
        let count = vectors.len() / self.dim;
        let l0_m = self.params.m * 2;

        VISITED_LIST.with(|visited_cell| {
            let mut visited = visited_cell.borrow_mut();
            visited.reset_for_len(count);

            let mut candidates: BinaryHeap<MinDistNode> = BinaryHeap::with_capacity(ef + 8);
            let mut results: BinaryHeap<DistNode> = BinaryHeap::with_capacity(ef + 8);

            candidates.push(MinDistNode(entry_dist, entry));
            results.push(DistNode(entry_dist, entry));
            visited.insert(entry);

            while let Some(MinDistNode(dist, node)) = candidates.pop() {
                if let Some(DistNode(worst, _)) = results.peek() {
                    if dist > *worst && results.len() >= ef {
                        break;
                    }
                }

                let neighbors: &[u32] = if level == 0 {
                    let start = (node as usize) * l0_m;
                    &l0[start..start + l0_m]
                } else {
                    let lv_idx = level - 1;
                    if lv_idx < upper.len() {
                        let off = upper[lv_idx].offsets.get(node as usize).copied().unwrap_or(u32::MAX);
                        if off == u32::MAX {
                            &[]
                        } else {
                            let off = off as usize;
                            &upper[lv_idx].neighbors[off..off + self.params.m]
                        }
                    } else {
                        &[]
                    }
                };
                for &nb in neighbors {
                    if nb == u32::MAX || visited.contains(nb) {
                        continue;
                    }
                    visited.insert(nb);
                    let nb_dist = self.metric.distance(query, self.vec_slice(&vectors, nb));

                    let worst = results.peek().map(|d| d.0).unwrap_or(f32::INFINITY);
                    if nb_dist < worst || results.len() < ef {
                        candidates.push(MinDistNode(nb_dist, nb));
                        results.push(DistNode(nb_dist, nb));
                        if results.len() > ef {
                            results.pop();
                        }
                    }
                }
            }

            let mut res: Vec<(f32, u32)> = results.into_iter().map(|d| (d.0, d.1)).collect();
            res.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));
            res
        })
    }

    fn select_neighbors_heuristic<F>(
        candidates: &[(f32, u32)],
        m: usize,
        mut dist_between: F,
    ) -> Vec<u32>
    where
        F: FnMut(u32, u32) -> f32,
    {
        // Standard HNSW heuristic: keep a candidate only if it is not "shadowed"
        // by an already-selected neighbor (diversification).
        //
        // For candidates sorted by increasing distance-to-query:
        // keep c iff for all selected s: dist(c, s) >= dist(c, query).
        let mut selected: Vec<u32> = Vec::with_capacity(m);
        for &(dist_to_query, cand) in candidates.iter() {
            if cand == u32::MAX {
                continue;
            }
            let mut ok = true;
            for &s in selected.iter() {
                let d = dist_between(cand, s);
                if d < dist_to_query {
                    ok = false;
                    break;
                }
            }
            if ok {
                selected.push(cand);
                if selected.len() >= m {
                    break;
                }
            }
        }
        selected
    }

    fn select_neighbors(&self, candidates: &[(f32, u32)], m: usize, query: &[f32], _level: usize) -> Vec<u32> {
        let vecs = self.vectors.read();
        Self::select_neighbors_heuristic(candidates, m, |a, b| {
            let va = self.vec_slice(&vecs, a);
            let vb = self.vec_slice(&vecs, b);
            self.metric.distance(va, vb)
        })
    }

    /// Add a backlink to `node` at `level`, pruning to `max_m` when full.
    /// Caller must hold `node_lock(node)` to serialize concurrent updates.
    fn add_backlink(&self, node: u32, level: usize, new_node: u32, max_m: usize) {
        if level == 0 {
            let mut candidates = {
                let mut l0 = self.l0_neighbors.write();
                let l0_m = self.params.m * 2;
                let start = (node as usize) * l0_m;
                let slot = &mut l0[start..start + l0_m];

                if slot.iter().any(|&x| x == new_node) {
                    return;
                }
                if let Some(pos) = slot.iter().position(|&x| x == u32::MAX) {
                    slot[pos] = new_node;
                    return;
                }

                let mut cands = Vec::with_capacity(max_m + 1);
                for &nb in slot.iter().take(max_m) {
                    if nb != u32::MAX {
                        cands.push(nb);
                    }
                }
                cands.push(new_node);
                cands
            };

            let selected = {
                let vecs = self.vectors.read();
                let node_vec = self.vec_slice(&vecs, node);
                let mut scored: Vec<(f32, u32)> = candidates
                    .iter()
                    .map(|&nb| (self.metric.distance(node_vec, self.vec_slice(&vecs, nb)), nb))
                    .collect();
                scored.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));
                self.select_neighbors(&scored, max_m, node_vec, level)
            };

            let mut l0 = self.l0_neighbors.write();
            let l0_m = self.params.m * 2;
            let start = (node as usize) * l0_m;
            let slot = &mut l0[start..start + l0_m];
            slot.iter_mut().for_each(|x| *x = u32::MAX);
            for (i, &nb) in selected.iter().enumerate().take(max_m) {
                slot[i] = nb;
            }
            return;
        }

        let lv_idx = level - 1;
        let mut candidates = {
            let mut upper = self.upper_neighbors.write();
            if lv_idx >= upper.len() || (node as usize) >= upper[lv_idx].offsets.len() {
                return;
            }
            let off = upper[lv_idx].offsets[node as usize];
            if off == u32::MAX {
                return;
            }
            let off = off as usize;
            let m = self.params.m;
            let slot = &mut upper[lv_idx].neighbors[off..off + m];

            if slot.iter().any(|&x| x == new_node) {
                return;
            }
            if let Some(pos) = slot.iter().position(|&x| x == u32::MAX) {
                slot[pos] = new_node;
                return;
            }

            let mut cands = Vec::with_capacity(max_m + 1);
            for &nb in slot.iter().take(max_m) {
                if nb != u32::MAX {
                    cands.push(nb);
                }
            }
            cands.push(new_node);
            cands
        };

        let selected = {
            let vecs = self.vectors.read();
            let node_vec = self.vec_slice(&vecs, node);
            let mut scored: Vec<(f32, u32)> = candidates
                .iter()
                .map(|&nb| (self.metric.distance(node_vec, self.vec_slice(&vecs, nb)), nb))
                .collect();
            scored.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));
            self.select_neighbors(&scored, max_m, node_vec, level)
        };

        let mut upper = self.upper_neighbors.write();
        if lv_idx >= upper.len() || (node as usize) >= upper[lv_idx].offsets.len() {
            return;
        }
        let off = upper[lv_idx].offsets[node as usize];
        if off == u32::MAX {
            return;
        }
        let off = off as usize;
        let m = self.params.m;
        let slot = &mut upper[lv_idx].neighbors[off..off + m];
        slot.iter_mut().for_each(|x| *x = u32::MAX);
        for (i, &nb) in selected.iter().enumerate().take(m.min(max_m)) {
            slot[i] = nb;
        }
    }

    fn set_neighbors(&self, node: u32, level: usize, neighbors: &[u32]) {
        if level == 0 {
            let mut l0 = self.l0_neighbors.write();
            let max_m = self.params.m * 2;
            let start = (node as usize) * max_m;
            let slot = &mut l0[start..start + max_m];
            slot.iter_mut().for_each(|x| *x = u32::MAX);
            for (i, &nb) in neighbors.iter().enumerate().take(max_m) {
                slot[i] = nb;
            }
        } else {
            let mut upper = self.upper_neighbors.write();
            let lv_idx = level - 1;
            if lv_idx >= upper.len() || (node as usize) >= upper[lv_idx].offsets.len() {
                return;
            }
            let off = upper[lv_idx].offsets[node as usize];
            if off == u32::MAX {
                return;
            }
            let off = off as usize;
            let m = self.params.m;
            let slot = &mut upper[lv_idx].neighbors[off..off + m];
            slot.iter_mut().for_each(|x| *x = u32::MAX);
            for (i, &nb) in neighbors.iter().enumerate().take(m) {
                slot[i] = nb;
            }
        }
    }

    pub fn dump(&self, storage: &mut dyn StorageWriter) -> ZResult<()> {
        let keys = self.keys.read();
        let vectors = self.vectors.read();
        let levels = self.levels.read();
        let l0 = self.l0_neighbors.read();
        let upper = self.upper_neighbors.read();

        let n = keys.len();

        // Write keys
        let mut keys_buf = Vec::with_capacity(n * 8);
        for &k in keys.iter() {
            keys_buf.write_u64::<LittleEndian>(k).unwrap();
        }
        storage.write_segment(SEG_KEYS, &keys_buf)?;

        // Write vectors (either raw f32 or quantized bytes)
        let vec_bytes = bytes_per_vector(self.params.quantize, self.dim);
        let mut vec_buf: Vec<u8> = Vec::with_capacity(n * vec_bytes);
        for v in vectors.chunks_exact(self.dim) {
            quantize_append(self.params.quantize, v, &mut vec_buf);
        }
        storage.write_segment(SEG_VECTORS, &vec_buf)?;

        // Write levels
        let mut lev_buf = Vec::with_capacity(n * 4);
        for &lv in levels.iter() {
            lev_buf.write_u32::<LittleEndian>(lv).unwrap();
        }
        storage.write_segment(SEG_LEVELS, &lev_buf)?;

        // Write L0 neighbors (n × 2m u32 entries)
        let l0_m = self.params.m * 2;
        let mut l0_buf = Vec::with_capacity(n * l0_m * 4);
        for &nb in l0.iter().take(n * l0_m) {
            l0_buf.write_u32::<LittleEndian>(nb).unwrap();
        }
        storage.write_segment(SEG_L0_NEIGHBORS, &l0_buf)?;

        // Write upper neighbors (variable length per level)
        let max_level = self.max_level.load(Ordering::Relaxed);
        let mut upper_buf: Vec<u8> = Vec::new();
        upper_buf.write_u32::<LittleEndian>(max_level as u32).unwrap();
        for lv_idx in 0..upper.len() {
            upper_buf.write_u32::<LittleEndian>(upper[lv_idx].offsets.len() as u32).unwrap();
            for node in 0..upper[lv_idx].offsets.len() {
                let off = upper[lv_idx].offsets[node];
                if off == u32::MAX {
                    upper_buf.write_u32::<LittleEndian>(0).unwrap();
                    continue;
                }
                upper_buf.write_u32::<LittleEndian>(self.params.m as u32).unwrap();
                let off = off as usize;
                for &nb in upper[lv_idx].neighbors[off..off + self.params.m].iter() {
                    upper_buf.write_u32::<LittleEndian>(nb).unwrap();
                }
            }
        }
        storage.write_segment(SEG_UPPER_NEIGHBORS, &upper_buf)?;

        // Write meta
        let ep = self.entry_point.load(Ordering::Relaxed);
        let mut meta_buf = Vec::new();
        meta_buf.write_u64::<LittleEndian>(n as u64).unwrap();
        meta_buf.write_u64::<LittleEndian>(self.dim as u64).unwrap();
        meta_buf.write_u32::<LittleEndian>(ep).unwrap();
        meta_buf.write_u32::<LittleEndian>(max_level as u32).unwrap();
        meta_buf.write_u32::<LittleEndian>(self.params.m as u32).unwrap();
        meta_buf.write_u32::<LittleEndian>(self.params.ef_construction as u32).unwrap();
        meta_buf.write_u32::<LittleEndian>(self.params.quantize as u32).unwrap();
        meta_buf.write_u32::<LittleEndian>(vec_bytes as u32).unwrap();
        storage.write_segment(SEG_META, &meta_buf)?;

        Ok(())
    }
}

struct UpperLevelIndex {
    node_offsets: Vec<(u32, u32)>,
}

pub struct HnswSearcher {
    keys: SegmentArray<u64>,
    vectors: HnswVectorStorage,
    l0_neighbors: SegmentArray<u32>, // flat: count × (2*m)
    upper_bytes: SegmentBytes,
    upper_index: Vec<UpperLevelIndex>,
    levels: SegmentArray<u32>,
    entry_point: u32,
    max_level: usize,
    dim: usize,
    count: usize,
    m: usize,
    ef_construction: usize,
    metric: Box<dyn Metric>,
    quantize: QuantizeType,
    vec_stride: usize,
    pub default_ef: usize,
    pub bruteforce_threshold: usize,
}

enum HnswVectorStorage {
    F32(SegmentArray<f32>),
    Quantized { bytes: SegmentBytes, quantize: QuantizeType, stride: usize },
}

impl HnswSearcher {
    pub fn load(storage: &dyn StorageReader, params: &HnswIndexParams) -> ZResult<Self> {
        let meta_data = storage.read_segment(SEG_META)?;
        let mut cur = Cursor::new(meta_data.as_slice());
        let count = cur.read_u64::<LittleEndian>().map_err(|e| Status::io_error(e.to_string()))? as usize;
        let dim = cur.read_u64::<LittleEndian>().map_err(|e| Status::io_error(e.to_string()))? as usize;
        let ep = cur.read_u32::<LittleEndian>().map_err(|e| Status::io_error(e.to_string()))?;
        let max_level = cur.read_u32::<LittleEndian>().map_err(|e| Status::io_error(e.to_string()))? as usize;
        let m = cur.read_u32::<LittleEndian>().map_err(|e| Status::io_error(e.to_string()))? as usize;
        let ef_construction = cur.read_u32::<LittleEndian>().map_err(|e| Status::io_error(e.to_string()))? as usize;
        let quantize = if (cur.position() as usize) + 4 <= meta_data.as_slice().len() {
            let raw = cur.read_u32::<LittleEndian>().map_err(|e| Status::io_error(e.to_string()))?;
            quantize_type_from_u32(raw)
        } else {
            QuantizeType::Undefined
        };
        let vec_stride = if (cur.position() as usize) + 4 <= meta_data.as_slice().len() {
            cur.read_u32::<LittleEndian>().map_err(|e| Status::io_error(e.to_string()))? as usize
        } else {
            bytes_per_vector(QuantizeType::Undefined, dim)
        };

        if quantize != params.quantize {
            return Err(Status::invalid_argument("HNSW quantize mismatch between index and params"));
        }

        // Load keys
        let keys_data = storage.read_segment(SEG_KEYS)?;
        let keys = segment_array_u64(keys_data)?;
        if keys.len() != count {
            return Err(Status::io_error("HNSW keys length mismatch"));
        }

        // Load vectors
        let vec_data = storage.read_segment(SEG_VECTORS)?;
        let vectors = if quantize == QuantizeType::Undefined {
            let vectors = segment_array_f32(vec_data)?;
            if vectors.len() != count * dim {
                return Err(Status::io_error("HNSW vectors length mismatch"));
            }
            HnswVectorStorage::F32(vectors)
        } else {
            let expected = count
                .checked_mul(vec_stride)
                .ok_or_else(|| Status::io_error("HNSW vector segment overflow"))?;
            if vec_data.as_slice().len() != expected {
                return Err(Status::io_error("HNSW quantized vector length mismatch"));
            }
            HnswVectorStorage::Quantized { bytes: vec_data, quantize, stride: vec_stride }
        };

        // Load levels
        let lev_data = storage.read_segment(SEG_LEVELS)?;
        let levels = segment_array_u32(lev_data)?;
        if levels.len() != count {
            return Err(Status::io_error("HNSW levels length mismatch"));
        }

        // Load L0 neighbors
        let l0_data = storage.read_segment(SEG_L0_NEIGHBORS)?;
        let l0_m = m * 2;
        let l0_neighbors = segment_array_u32(l0_data)?;
        if l0_neighbors.len() != count * l0_m {
            return Err(Status::io_error("HNSW l0 neighbor length mismatch"));
        }

        // Load upper neighbors
        if !cfg!(target_endian = "little") {
            return Err(Status::unimplemented("HNSW mmap load not supported on big-endian targets"));
        }
        let upper_bytes = storage.read_segment(SEG_UPPER_NEIGHBORS)?;
        let mut ucur = Cursor::new(upper_bytes.as_slice());
        let num_levels = ucur.read_u32::<LittleEndian>().map_err(|e| Status::io_error(e.to_string()))? as usize;
        let mut upper_index: Vec<UpperLevelIndex> = Vec::with_capacity(num_levels);
        for _ in 0..num_levels {
            let node_count = ucur.read_u32::<LittleEndian>().map_err(|e| Status::io_error(e.to_string()))? as usize;
            let mut offsets: Vec<(u32, u32)> = Vec::with_capacity(node_count);
            for _ in 0..node_count {
                let nb_count = ucur.read_u32::<LittleEndian>().map_err(|e| Status::io_error(e.to_string()))? as usize;
                let start = ucur.position() as usize;
                let skip = nb_count
                    .checked_mul(4)
                    .ok_or_else(|| Status::io_error("upper neighbor segment overflow"))?;
                let end = start
                    .checked_add(skip)
                    .ok_or_else(|| Status::io_error("upper neighbor segment overflow"))?;
                if end > upper_bytes.as_slice().len() {
                    return Err(Status::io_error("upper neighbor segment truncated"));
                }
                offsets.push((start as u32, nb_count as u32));
                ucur.set_position(end as u64);
            }
            upper_index.push(UpperLevelIndex { node_offsets: offsets });
        }

        Ok(HnswSearcher {
            keys,
            vectors,
            l0_neighbors,
            levels,
            upper_bytes,
            upper_index,
            entry_point: ep,
            max_level,
            dim,
            count,
            m,
            ef_construction,
            metric: make_metric(params.metric),
            quantize,
            vec_stride,
            // zvec default ef_search is 300 (independent of ef_construction).
            default_ef: 300,
            bruteforce_threshold: 100,
        })
    }

    fn distance_to(&self, query: &[f32], node: u32) -> f32 {
        match &self.vectors {
            HnswVectorStorage::F32(vectors) => {
                let start = node as usize * self.dim;
                self.metric.distance(query, &vectors.as_slice()[start..start + self.dim])
            }
            HnswVectorStorage::Quantized { bytes, quantize, stride } => {
                let mt = self.metric.metric_type();
                let off = (node as usize) * (*stride);
                distance_to_quantized(mt, query, &bytes.as_slice()[off..off + *stride], self.dim, *quantize)
            }
        }
    }

    fn get_neighbors(&self, node: u32, level: usize) -> &[u32] {
        if level == 0 {
            let l0_m = self.m * 2;
            let start = node as usize * l0_m;
            let end = start + l0_m;
            return &self.l0_neighbors.as_slice()[start..end];
        }
        let lv_idx = level - 1;
        if lv_idx >= self.upper_index.len() {
            return &[];
        }
        let Some((off, len)) = self.upper_index[lv_idx].node_offsets.get(node as usize) else {
            return &[];
        };
        if *len == 0 {
            return &[];
        }
        let off = *off as usize;
        let len = *len as usize;
        let byte_len = len * 4;
        let bytes = self.upper_bytes.as_slice();
        if off + byte_len > bytes.len() {
            return &[];
        }
        let ptr = unsafe { bytes.as_ptr().add(off) };
        if (ptr as usize) % std::mem::align_of::<u32>() != 0 {
            return &[];
        }
        unsafe { std::slice::from_raw_parts(ptr as *const u32, len) }
    }

    fn beam_search(&self, query: &[f32], entry: u32, ef: usize, level: usize) -> Vec<(f32, u32)> {
        let entry_dist = self.distance_to(query, entry);

        VISITED_LIST.with(|visited_cell| {
            let mut visited = visited_cell.borrow_mut();
            visited.reset_for_len(self.count as usize);

            let mut candidates: BinaryHeap<MinDistNode> = BinaryHeap::with_capacity(ef + 8);
            let mut results: BinaryHeap<DistNode> = BinaryHeap::with_capacity(ef + 8);

            candidates.push(MinDistNode(entry_dist, entry));
            results.push(DistNode(entry_dist, entry));
            visited.insert(entry);

            while let Some(MinDistNode(dist, node)) = candidates.pop() {
                let worst = results.peek().map(|d| d.0).unwrap_or(f32::INFINITY);
                if dist > worst && results.len() >= ef {
                    break;
                }

                for &nb in self.get_neighbors(node, level) {
                    if nb == u32::MAX || visited.contains(nb) {
                        continue;
                    }
                    visited.insert(nb);
                    let nb_dist = self.distance_to(query, nb);

                    let worst = results.peek().map(|d| d.0).unwrap_or(f32::INFINITY);
                    if nb_dist < worst || results.len() < ef {
                        candidates.push(MinDistNode(nb_dist, nb));
                        results.push(DistNode(nb_dist, nb));
                        if results.len() > ef {
                            results.pop();
                        }
                    }
                }
            }

            let mut res: Vec<(f32, u32)> = results.into_iter().map(|d| (d.0, d.1)).collect();
            res.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));
            res
        })
    }

    pub fn search(
        &self,
        query: &[f32],
        topk: usize,
        ef: usize,
        filter: Option<&dyn DocFilter>,
    ) -> ZResult<Vec<(u64, f32)>> {
        if self.count == 0 {
            return Ok(Vec::new());
        }
        if query.len() != self.dim {
            return Err(Status::invalid_argument(format!(
                "query dim {} != index dim {}", query.len(), self.dim
            )));
        }

        let ef = ef.max(topk);

        let mut ep = self.entry_point;
        let mut ep_dist = self.distance_to(query, ep);

        // Greedy descent to level 1
        for lv in (1..=self.max_level).rev() {
            let mut changed = true;
            while changed {
                changed = false;
                for &nb in self.get_neighbors(ep, lv) {
                    if nb == u32::MAX { continue; }
                    let d = self.distance_to(query, nb);
                    if d < ep_dist {
                        ep_dist = d;
                        ep = nb;
                        changed = true;
                    }
                }
            }
        }

        // Beam search at level 0
        let candidates = self.beam_search(query, ep, ef, 0);

        // Apply filter and collect topk
        let mut heap = TopkHeap::new(topk);
        for (dist, node) in candidates {
            let key = self.keys.as_slice()[node as usize];
            let allowed = filter.map(|f| f.is_valid(key)).unwrap_or(true);
            if allowed {
                heap.push(dist, key);
            }
        }

        Ok(heap.into_sorted())
    }

    pub fn len(&self) -> usize {
        self.count
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use finch_types::{MetricType, QuantizeType};
    use super::super::flat::MemoryStorage;

    #[test]
    fn test_select_neighbors_heuristic_diversifies() {
        // Candidate distances are to the (implicit) query, sorted ascending.
        // 2 is very close to 1, so it should be rejected in favor of 3.
        let candidates = vec![(1.0, 1u32), (1.1, 2u32), (1.0, 3u32)];
        let selected = HnswBuilder::select_neighbors_heuristic(&candidates, 2, |a, b| {
            let (x, y) = if a < b { (a, b) } else { (b, a) };
            match (x, y) {
                (1, 2) => 0.05,
                _ => 10.0,
            }
        });
        assert_eq!(selected, vec![1, 3]);
    }

    #[test]
    fn test_hnsw_build_search() {
        let params = HnswIndexParams::new(MetricType::L2);
        let dim = 4;
        let builder = HnswBuilder::new(dim, params.clone());

        builder.add(1, &[1.0, 0.0, 0.0, 0.0]).unwrap();
        builder.add(2, &[0.0, 1.0, 0.0, 0.0]).unwrap();
        builder.add(3, &[0.0, 0.0, 1.0, 0.0]).unwrap();
        builder.add(4, &[0.0, 0.0, 0.0, 1.0]).unwrap();
        builder.add(5, &[0.5, 0.5, 0.0, 0.0]).unwrap();

        let mut storage = MemoryStorage::new();
        builder.dump(&mut storage).unwrap();

        let searcher = HnswSearcher::load(&storage, &params).unwrap();
        let results = searcher.search(&[1.0, 0.0, 0.0, 0.0], 2, 10, None).unwrap();

        assert!(!results.is_empty());
        assert_eq!(results[0].0, 1);
    }

    #[test]
    fn test_hnsw_build_search_quantized_fp16() {
        let params = HnswIndexParams::new(MetricType::L2).with_quantize(QuantizeType::Fp16);
        let dim = 4;
        let builder = HnswBuilder::new(dim, params.clone());

        builder.add(1, &[1.0, 0.0, 0.0, 0.0]).unwrap();
        builder.add(2, &[0.0, 1.0, 0.0, 0.0]).unwrap();
        builder.add(3, &[0.0, 0.0, 1.0, 0.0]).unwrap();
        builder.add(4, &[0.0, 0.0, 0.0, 1.0]).unwrap();
        builder.add(5, &[0.5, 0.5, 0.0, 0.0]).unwrap();

        let mut storage = MemoryStorage::new();
        builder.dump(&mut storage).unwrap();

        let searcher = HnswSearcher::load(&storage, &params).unwrap();
        let results = searcher.search(&[1.0, 0.0, 0.0, 0.0], 2, 10, None).unwrap();

        assert!(!results.is_empty());
        assert_eq!(results[0].0, 1);
    }

    #[test]
    fn test_upper_neighbors_aligned_with_node_ids() {
        let mut params = HnswIndexParams::new(MetricType::L2);
        // Increase chance of upper levels to exercise level-1+ bookkeeping.
        params.scaling_factor = 2;

        let dim = 8;
        let builder = HnswBuilder::new(dim, params);

        for i in 0..256u64 {
            let mut v = vec![0.0f32; dim];
            v[(i as usize) % dim] = 1.0;
            builder.add(i, &v).unwrap();
        }

        let node_count = builder.keys.read().len();
        let levels = builder.levels.read();
        let upper = builder.upper_neighbors.read();

        for level_nodes in upper.iter() {
            assert_eq!(
                level_nodes.offsets.len(),
                node_count,
                "each upper level must have one slot per node id",
            );
        }

        for node_id in 0..node_count {
            let node_level = levels[node_id] as usize;
            for (lv_idx, level_nodes) in upper.iter().enumerate() {
                if lv_idx < node_level {
                    assert_ne!(
                        level_nodes.offsets[node_id],
                        u32::MAX,
                        "node {} should have allocated slot at upper level {}",
                        node_id, lv_idx + 1,
                    );
                    let off = level_nodes.offsets[node_id] as usize;
                    assert!(
                        off + builder.params.m <= level_nodes.neighbors.len(),
                        "node {} upper level {} offset out of range",
                        node_id,
                        lv_idx + 1
                    );
                } else {
                    assert!(
                        level_nodes.offsets[node_id] == u32::MAX,
                        "node {} should not have neighbors above its level (upper level {})",
                        node_id, lv_idx + 1,
                    );
                }
            }
        }
    }
}
