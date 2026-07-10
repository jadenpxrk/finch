//! HNSW sparse vector index.
//!
//! This is the sparse sibling of `algorithm::hnsw`:
//! - metric: InnerProduct over sparse vectors (distance = -dot)
//! - levels + L0/upper neighbor graph persistence
//! - load/search paths support mmap-backed segment bytes (neighbors) while
//!   computing dot products directly over encoded bytes (mmap-friendly)

use std::cell::RefCell;
use std::collections::BinaryHeap;
use std::io::Cursor;

use byteorder::{LittleEndian, ReadBytesExt, WriteBytesExt};
use rand::Rng;

use finch_types::{HnswIndexParams, QuantizeType, Status, ZResult};

use super::flat::{
    segment_array_u32, segment_array_u64, SegmentArray, SegmentBytes, StorageReader, StorageWriter,
};
use super::flat_sparse::SparseVector;
use super::{doc_filter_allows, DocFilter, TopkHeap};

const SEG_KEYS: &str = "HNSW_SPARSE_KEYS";
const SEG_VECTORS: &str = "HNSW_SPARSE_VECTORS";
const SEG_OFFSETS: &str = "HNSW_SPARSE_OFFSETS";
const SEG_LEVELS: &str = "HNSW_SPARSE_LEVELS";
const SEG_L0_NEIGHBORS: &str = "HNSW_SPARSE_L0";
const SEG_UPPER_NEIGHBORS: &str = "HNSW_SPARSE_UPPER";
const SEG_META: &str = "HNSW_SPARSE_META";

/// Negative sparse dot product (so smaller = more similar).
#[inline]
fn sparse_neg_ip(a: &SparseVector, b: &SparseVector) -> f32 {
    -a.dot(b)
}

#[inline]
fn sparse_neg_ip_encoded(query: &SparseVector, encoded: &[u8], quantize: QuantizeType) -> f32 {
    #[inline]
    fn get_query_value(q: &SparseVector, i: usize) -> f32 {
        match &q.values {
            super::flat_sparse::SparseValues::F32(v) => v[i],
            super::flat_sparse::SparseValues::F16(v) => v[i].to_f32(),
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

    let q_idx = query.indices.as_slice();
    if q_idx.is_empty() || n == 0 {
        return 0.0;
    }

    // Stream indices + values in lockstep (no per-vector allocations).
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
                let v = half::f16::from_bits(bits).to_f32();
                if q_idx[qi] == idx {
                    dot += get_query_value(query, qi) * v;
                    qi += 1;
                }
                val_pos += 2;
            }
            _ => {
                let vb = &encoded[val_pos..val_pos + 4];
                let v = f32::from_le_bytes([vb[0], vb[1], vb[2], vb[3]]);
                if q_idx[qi] == idx {
                    dot += get_query_value(query, qi) * v;
                    qi += 1;
                }
                val_pos += 4;
            }
        }
    }

    -dot
}

#[derive(PartialEq)]
struct MinDistNode(f32, u32);
impl Eq for MinDistNode {}
impl PartialOrd for MinDistNode {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}
impl Ord for MinDistNode {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        other
            .0
            .partial_cmp(&self.0)
            .unwrap_or(std::cmp::Ordering::Equal)
    }
}

#[derive(PartialEq)]
struct DistNode(f32, u32);
impl Eq for DistNode {}
impl PartialOrd for DistNode {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}
impl Ord for DistNode {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        self.0
            .partial_cmp(&other.0)
            .unwrap_or(std::cmp::Ordering::Equal)
    }
}

struct VisitedList {
    marks: Vec<u32>,
    tag: u32,
}

impl VisitedList {
    fn new() -> Self {
        Self {
            marks: Vec::new(),
            tag: 1,
        }
    }

    fn reset_for_len(&mut self, len: usize) {
        if self.marks.len() < len {
            self.marks.resize(len, 0);
        }
        self.tag = self.tag.wrapping_add(1);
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
    static HNSW_SPARSE_SEARCH_SCRATCH: RefCell<SearchScratch> = RefCell::new(SearchScratch::new());
}

impl Default for VisitedList {
    fn default() -> Self {
        Self::new()
    }
}

struct SearchScratch {
    candidates: BinaryHeap<MinDistNode>,
    results: BinaryHeap<DistNode>,
    out: Vec<(f32, u32)>,
}

impl SearchScratch {
    fn new() -> Self {
        Self {
            candidates: BinaryHeap::new(),
            results: BinaryHeap::new(),
            out: Vec::new(),
        }
    }

    fn reset(&mut self, ef: usize) {
        self.candidates.clear();
        self.results.clear();
        self.out.clear();
        self.candidates.reserve(ef + 8);
        self.results.reserve(ef + 8);
        self.out.reserve(ef);
    }
}

#[derive(Clone)]
struct UpperLevelNeighbors {
    offsets: Vec<u32>,   // aligned by node_id; u32::MAX means absent at this level
    neighbors: Vec<u32>, // packed (slot_count × m)
}

#[derive(Default)]
struct BuilderScratch {
    visited: VisitedList,
    candidates: BinaryHeap<MinDistNode>,
    results: BinaryHeap<DistNode>,
    out: Vec<(f32, u32)>,
    selected: Vec<u32>,
    backlink_scored: Vec<(f32, u32)>,
    backlink_selected: Vec<u32>,
}

pub struct HnswSparseBuilder {
    params: HnswIndexParams,
    keys: Vec<u64>,
    vectors: Vec<SparseVector>,
    levels: Vec<u32>,
    l0_neighbors: Vec<u32>,                    // flat: count × (2*m)
    upper_neighbors: Vec<UpperLevelNeighbors>, // levels 1..=max_level (index = level-1)
    entry_point: u32,
    max_level: usize,
    scratch: BuilderScratch,
}

impl HnswSparseBuilder {
    pub fn new(params: HnswIndexParams) -> Self {
        Self {
            params,
            keys: Vec::new(),
            vectors: Vec::new(),
            levels: Vec::new(),
            l0_neighbors: Vec::new(),
            upper_neighbors: Vec::new(),
            entry_point: u32::MAX,
            max_level: 0,
            scratch: BuilderScratch::default(),
        }
    }

    #[inline]
    fn random_level(&self) -> usize {
        let mut rng = rand::thread_rng();
        let mut level = 0;
        let scale = 1.0 / (self.params.scaling_factor as f64).ln();
        while rng.gen::<f64>() < scale && level < 32 {
            level += 1;
        }
        level
    }

    #[inline]
    fn get_neighbors(&self, node: u32, level: usize) -> &[u32] {
        if level == 0 {
            let l0_m = self.params.m * 2;
            let start = node as usize * l0_m;
            let end = start + l0_m;
            return &self.l0_neighbors[start..end];
        }
        let lv_idx = level - 1;
        if lv_idx >= self.upper_neighbors.len() {
            return &[];
        }
        let off = self.upper_neighbors[lv_idx]
            .offsets
            .get(node as usize)
            .copied()
            .unwrap_or(u32::MAX);
        if off == u32::MAX {
            return &[];
        }
        let off = off as usize;
        let end = off + self.params.m;
        &self.upper_neighbors[lv_idx].neighbors[off..end]
    }

    #[inline]
    fn neighbors_mut(&mut self, node: u32, level: usize) -> Option<&mut [u32]> {
        if level == 0 {
            let l0_m = self.params.m * 2;
            let start = node as usize * l0_m;
            let end = start + l0_m;
            return Some(&mut self.l0_neighbors[start..end]);
        }
        let lv_idx = level - 1;
        if lv_idx >= self.upper_neighbors.len() {
            return None;
        }
        let off = self.upper_neighbors[lv_idx]
            .offsets
            .get(node as usize)
            .copied()
            .unwrap_or(u32::MAX);
        if off == u32::MAX {
            return None;
        }
        let off = off as usize;
        let end = off + self.params.m;
        Some(&mut self.upper_neighbors[lv_idx].neighbors[off..end])
    }

    fn beam_search_into(
        &self,
        query: &SparseVector,
        entry: u32,
        ef: usize,
        level: usize,
        scratch: &mut BuilderScratch,
    ) {
        let entry_dist = sparse_neg_ip(query, &self.vectors[entry as usize]);
        let count = self.vectors.len();

        scratch.visited.reset_for_len(count);
        scratch.candidates.clear();
        scratch.results.clear();
        scratch.out.clear();
        scratch.candidates.reserve(ef + 8);
        scratch.results.reserve(ef + 8);
        scratch.out.reserve(ef);

        scratch.candidates.push(MinDistNode(entry_dist, entry));
        scratch.results.push(DistNode(entry_dist, entry));
        scratch.visited.insert(entry);

        while let Some(MinDistNode(dist, node)) = scratch.candidates.pop() {
            if let Some(DistNode(worst, _)) = scratch.results.peek() {
                if dist > *worst && scratch.results.len() >= ef {
                    break;
                }
            }

            for &nb in self.get_neighbors(node, level) {
                if nb == u32::MAX || scratch.visited.contains(nb) {
                    continue;
                }
                scratch.visited.insert(nb);
                let d = sparse_neg_ip(query, &self.vectors[nb as usize]);
                if let Some(DistNode(worst, _)) = scratch.results.peek() {
                    if d > *worst && scratch.results.len() >= ef {
                        continue;
                    }
                }
                scratch.candidates.push(MinDistNode(d, nb));
                scratch.results.push(DistNode(d, nb));
                if scratch.results.len() > ef {
                    scratch.results.pop();
                }
            }
        }

        while let Some(DistNode(d, n)) = scratch.results.pop() {
            scratch.out.push((d, n));
        }
        scratch
            .out
            .sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));
    }

    fn select_neighbors_heuristic(
        &self,
        candidates: &[(f32, u32)],
        max_neighbor_cnt: usize,
        prune_cnt: usize,
        out: &mut Vec<u32>,
    ) {
        out.clear();
        out.reserve(max_neighbor_cnt);

        // when the candidate set is small enough, no diversity
        // pruning is applied; the neighbor list becomes the nearest-N list.
        //
        // Algorithm: update_neighbors:
        // - if candidates <= prune_cnt AND <= max_neighbor_cnt: keep all.
        if candidates.len() <= prune_cnt && candidates.len() <= max_neighbor_cnt {
            for &(_dist_to_query, cand) in candidates.iter() {
                if cand == u32::MAX {
                    continue;
                }
                out.push(cand);
            }
            return;
        }

        for &(dist_to_query, cand) in candidates.iter() {
            if cand == u32::MAX {
                continue;
            }
            let cand_vec = &self.vectors[cand as usize];
            let mut ok = true;
            for &s in out.iter() {
                let s_vec = &self.vectors[s as usize];
                let d = sparse_neg_ip(cand_vec, s_vec);
                // reject ties (<=), not just strict-improvement.
                if d <= dist_to_query {
                    ok = false;
                    break;
                }
            }
            if ok {
                out.push(cand);
                if out.len() >= max_neighbor_cnt {
                    break;
                }
            }
        }
    }

    fn set_neighbors(&mut self, node: u32, level: usize, neighbors: &[u32]) {
        let Some(slot) = self.neighbors_mut(node, level) else {
            return;
        };
        slot.fill(u32::MAX);
        for (i, &nb) in neighbors.iter().enumerate().take(slot.len()) {
            slot[i] = nb;
        }
    }

    fn add_backlink(
        &mut self,
        node: u32,
        level: usize,
        new_node: u32,
        max_m: usize,
        scratch: &mut BuilderScratch,
    ) {
        // backlink insertion only triggers pruning when the
        // neighbor list is already full. Otherwise, the new backlink is simply
        // appended (first empty slot).
        if self.get_neighbors(node, level).contains(&u32::MAX) {
            let Some(slot) = self.neighbors_mut(node, level) else {
                return;
            };
            if slot.contains(&new_node) {
                return;
            }
            if let Some(pos) = slot.iter().position(|&x| x == u32::MAX) {
                slot[pos] = new_node;
            }
            return;
        }

        scratch.backlink_scored.clear();

        let node_vec = &self.vectors[node as usize];
        for &nb in self.get_neighbors(node, level).iter() {
            if nb == u32::MAX || nb == new_node {
                continue;
            }
            let d = sparse_neg_ip(node_vec, &self.vectors[nb as usize]);
            scratch.backlink_scored.push((d, nb));
        }
        scratch.backlink_scored.push((
            sparse_neg_ip(node_vec, &self.vectors[new_node as usize]),
            new_node,
        ));
        scratch
            .backlink_scored
            .sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));

        scratch.backlink_selected.clear();
        // reverse_update_neighbors always uses the diversity prune
        // step when the list is full (no prune_cnt bypass here).
        self.select_neighbors_heuristic(
            &scratch.backlink_scored,
            max_m,
            0,
            &mut scratch.backlink_selected,
        );
        self.set_neighbors(node, level, &scratch.backlink_selected);
    }

    pub fn add(&mut self, key: u64, vec: SparseVector) -> ZResult<()> {
        let vec = match self.params.quantize {
            QuantizeType::Undefined => vec,
            QuantizeType::Fp16 => vec.quantize_to_f16(),
            _ => {
                return Err(Status::invalid_argument(
                    "sparse quantize only supports Fp16",
                ))
            }
        };

        let level = self.random_level();
        let node_id = self.keys.len() as u32;

        self.keys.push(key);
        self.vectors.push(vec);
        self.levels.push(level as u32);

        let l0_m = self.params.m * 2;
        self.l0_neighbors
            .resize(self.l0_neighbors.len() + l0_m, u32::MAX);

        while self.upper_neighbors.len() < level {
            self.upper_neighbors.push(UpperLevelNeighbors {
                offsets: vec![u32::MAX; node_id as usize],
                neighbors: Vec::new(),
            });
        }
        for lv in 0..self.upper_neighbors.len() {
            self.upper_neighbors[lv].offsets.push(u32::MAX);
        }
        for lv in 0..level {
            let off = self.upper_neighbors[lv].neighbors.len() as u32;
            let new_len = self.upper_neighbors[lv].neighbors.len() + self.params.m;
            self.upper_neighbors[lv].neighbors.resize(new_len, u32::MAX);
            self.upper_neighbors[lv].offsets[node_id as usize] = off;
        }

        let entry = self.entry_point;
        if entry == u32::MAX {
            self.entry_point = node_id;
            self.max_level = level;
            return Ok(());
        }

        let current_max_level = self.max_level;
        let mut scratch = std::mem::take(&mut self.scratch);

        // Phase 1: greedy descent from max_level to level+1.
        let mut ep = entry;
        let query_id = node_id as usize;
        let mut ep_dist = sparse_neg_ip(&self.vectors[query_id], &self.vectors[ep as usize]);
        for lv in (level + 1..=current_max_level).rev() {
            let mut changed = true;
            while changed {
                changed = false;
                for &nb in self.get_neighbors(ep, lv) {
                    if nb == u32::MAX {
                        continue;
                    }
                    let d = sparse_neg_ip(&self.vectors[query_id], &self.vectors[nb as usize]);
                    if d < ep_dist {
                        ep_dist = d;
                        ep = nb;
                        changed = true;
                    }
                }
            }
        }

        // Phase 2: beam search + connect from min(level, max_level) down to 0.
        let m = self.params.m;
        let ef = self.params.ef_construction.max(m * 2);
        for lv in (0..=level.min(current_max_level)).rev() {
            {
                let query = &self.vectors[query_id];
                self.beam_search_into(query, ep, ef, lv, &mut scratch);
            }
            let next_ep = scratch.out.first().map(|(_, id)| *id);

            scratch.selected.clear();
            self.select_neighbors_heuristic(
                &scratch.out,
                if lv == 0 { m * 2 } else { m },
                m,
                &mut scratch.selected,
            );

            self.set_neighbors(node_id, lv, &scratch.selected);

            for i in 0..scratch.selected.len() {
                let nb = scratch.selected[i];
                if nb == u32::MAX {
                    continue;
                }
                let max_m = if lv == 0 { m * 2 } else { m };
                self.add_backlink(nb, lv, node_id, max_m, &mut scratch);
            }

            if let Some(nep) = next_ep {
                ep = nep;
            }
        }

        if level > current_max_level {
            self.entry_point = node_id;
            self.max_level = level;
        }

        self.scratch = scratch;
        Ok(())
    }

    pub fn dump(&self, storage: &mut dyn StorageWriter) -> ZResult<()> {
        let n = self.keys.len();

        // Keys
        let mut keys_buf = Vec::with_capacity(n * 8);
        for &k in &self.keys {
            keys_buf.write_u64::<LittleEndian>(k).unwrap();
        }
        storage.write_segment(SEG_KEYS, &keys_buf)?;

        // Vectors + offsets
        let mut vec_buf = Vec::new();
        let mut offsets = Vec::with_capacity(n + 1);
        offsets.push(0u64);
        for v in &self.vectors {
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

        // Levels
        let mut lev_buf = Vec::with_capacity(n * 4);
        for &lv in &self.levels {
            lev_buf.write_u32::<LittleEndian>(lv).unwrap();
        }
        storage.write_segment(SEG_LEVELS, &lev_buf)?;

        // L0 neighbors
        let mut l0_buf = Vec::with_capacity(self.l0_neighbors.len() * 4);
        for &nb in &self.l0_neighbors {
            l0_buf.write_u32::<LittleEndian>(nb).unwrap();
        }
        storage.write_segment(SEG_L0_NEIGHBORS, &l0_buf)?;

        // Upper neighbors
        let mut upper_buf: Vec<u8> = Vec::new();
        upper_buf
            .write_u32::<LittleEndian>(self.max_level as u32)
            .unwrap();
        for lv_idx in 0..self.upper_neighbors.len() {
            upper_buf
                .write_u32::<LittleEndian>(self.upper_neighbors[lv_idx].offsets.len() as u32)
                .unwrap();
            for node in 0..self.upper_neighbors[lv_idx].offsets.len() {
                let off = self.upper_neighbors[lv_idx].offsets[node];
                if off == u32::MAX {
                    upper_buf.write_u32::<LittleEndian>(0).unwrap();
                    continue;
                }
                upper_buf
                    .write_u32::<LittleEndian>(self.params.m as u32)
                    .unwrap();
                let off = off as usize;
                for &nb in self.upper_neighbors[lv_idx].neighbors[off..off + self.params.m].iter() {
                    upper_buf.write_u32::<LittleEndian>(nb).unwrap();
                }
            }
        }
        storage.write_segment(SEG_UPPER_NEIGHBORS, &upper_buf)?;

        // Meta (append-only for compatibility)
        let mut meta = Vec::new();
        meta.write_u64::<LittleEndian>(n as u64).unwrap();
        meta.write_u32::<LittleEndian>(self.entry_point).unwrap();
        meta.write_u32::<LittleEndian>(self.max_level as u32)
            .unwrap();
        meta.write_u32::<LittleEndian>(self.params.m as u32)
            .unwrap();
        meta.write_u32::<LittleEndian>(self.params.quantize as u32)
            .unwrap();
        meta.write_u32::<LittleEndian>(self.params.ef_construction as u32)
            .unwrap();
        meta.write_u32::<LittleEndian>(self.params.scaling_factor as u32)
            .unwrap();
        storage.write_segment(SEG_META, &meta)?;

        Ok(())
    }
}

struct UpperLevelIndex {
    node_offsets: Vec<(u32, u32)>, // (byte_offset, nb_count)
}

mod searcher;

pub use searcher::HnswSparseSearcher;

#[cfg(test)]
mod tests;
