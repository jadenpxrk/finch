//! HNSW (Hierarchical Navigable Small World) dense vector index

use std::cell::RefCell;
use std::collections::BinaryHeap;
use std::sync::{
    atomic::{AtomicBool, AtomicU32, AtomicUsize, Ordering},
    OnceLock,
};
use byteorder::{LittleEndian, ReadBytesExt, WriteBytesExt};
use parking_lot::Mutex;
use rand::Rng;
use rayon::prelude::*;
use finch_types::{HnswIndexParams, MetricType, QuantizeType, Status, ZResult};
use crate::metric::normalize_l2;
use crate::quantizer::{
    bytes_per_vector,
    distance_to_quantized_with_query_sq_norm,
    quantize_append,
    quantize_type_from_u32,
};
use crate::simd;
use super::flat::{
    segment_array_f32, segment_array_u32, segment_array_u64, SegmentArray, SegmentBytes,
    StorageReader, StorageWriter,
};
use super::{doc_filter_allows, DocFilter, TopkHeap};
use std::io::Cursor;

// Segment names
const SEG_KEYS: &str = "HNSW_KEYS";
const SEG_VECTORS: &str = "HNSW_VECTORS";
const SEG_L0_NEIGHBORS: &str = "HNSW_L0_NEIGHBORS";
const SEG_UPPER_NEIGHBORS: &str = "HNSW_UPPER_NEIGHBORS";
const SEG_UPPER_INDEX: &str = "HNSW_UPPER_INDEX";
const SEG_META: &str = "HNSW_META";
const SEG_LEVELS: &str = "HNSW_LEVELS";

#[inline]
fn random_level_with_scaling<R: Rng + ?Sized>(rng: &mut R, scaling_factor: usize) -> usize {
    // Match Qdrant's HNSW level distribution:
    // level = round(-ln(U) / ln(M)).
    //
    // This keeps the first upper layer at about 1/sqrt(M) of points while
    // thinning higher layers much more aggressively than a repeated Bernoulli
    // sampler. With M=16 that means P(level >= 2) is ~1/64 rather than 1/16,
    // which avoids overpopulated upper routing layers.
    let level_factor = 1.0 / (scaling_factor.max(2) as f64).ln();
    let sample = rng.gen::<f64>().max(f64::MIN_POSITIVE);
    ((-sample.ln() * level_factor).round() as usize).min(32)
}

#[inline]
fn simple_neighbor_select_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var_os("FINCH_HNSW_SIMPLE_SELECT").is_some())
}

#[inline]
fn keep_pruned_connections_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var_os("FINCH_HNSW_NO_KEEP_PRUNED").is_none())
}

#[inline]
fn l0_refinement_candidate_cap() -> Option<usize> {
    static CAP: OnceLock<Option<usize>> = OnceLock::new();
    *CAP.get_or_init(|| {
        std::env::var("FINCH_HNSW_REFINE_L0")
            .ok()
            .map(|value| value.parse::<usize>().unwrap_or(256).max(1))
    })
}

#[inline]
fn upper_layer_beam_width() -> Option<usize> {
    static WIDTH: OnceLock<Option<usize>> = OnceLock::new();
    *WIDTH.get_or_init(|| {
        std::env::var("FINCH_HNSW_UPPER_EF")
            .ok()
            .map(|value| value.parse::<usize>().unwrap_or(16).max(1))
    })
}

#[inline]
fn prune_alpha() -> f32 {
    static ALPHA: OnceLock<f32> = OnceLock::new();
    *ALPHA.get_or_init(|| {
        std::env::var("FINCH_HNSW_PRUNE_ALPHA")
            .ok()
            .and_then(|value| value.parse::<f32>().ok())
            .filter(|value| value.is_finite() && *value > 0.0)
            .unwrap_or(1.0)
    })
}

#[inline]
fn should_prune_neighbor(dist_between: f32, dist_to_query: f32) -> bool {
    dist_between * prune_alpha() < dist_to_query
}

#[inline]
fn l0_seed_count() -> usize {
    static COUNT: OnceLock<usize> = OnceLock::new();
    *COUNT.get_or_init(|| {
        std::env::var("FINCH_HNSW_L0_SEEDS")
            .ok()
            .and_then(|value| value.parse::<usize>().ok())
            .filter(|value| *value > 0)
            .unwrap_or(24)
    })
}

const L0_REPAIR_PASSES: usize = 3;
const L0_REPAIR_CANDIDATE_CAP: usize = 1024;
const L0_REPAIR_SEARCH_PASSES: usize = 1;

#[inline]
fn push_l0_repair_candidate(
    candidates: &mut Vec<u32>,
    marks: &mut [u32],
    mark: u32,
    self_node: u32,
    candidate: u32,
    cap: usize,
) -> bool {
    if candidates.len() >= cap || candidate == u32::MAX || candidate == self_node {
        return candidates.len() >= cap;
    }
    let idx = candidate as usize;
    let Some(slot) = marks.get_mut(idx) else {
        return false;
    };
    if *slot == mark {
        return false;
    }
    *slot = mark;
    candidates.push(candidate);
    candidates.len() >= cap
}

#[inline]
fn qdrant_backlink_heuristic_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var_os("FINCH_HNSW_QDRANT_BACKLINK").is_some())
}

fn select_backlink_preserving_existing_order<F>(
    existing: &[(f32, u32)],
    new_item: (f32, u32),
    m: usize,
    out: &mut Vec<u32>,
    out_is_new: &mut Vec<bool>,
    mut distance_between: F,
)
where
    F: FnMut(u32, u32) -> f32,
{
    #[inline]
    fn try_push<F>(
        cand_dist: f32,
        cand: u32,
        cand_is_new: bool,
        out: &mut Vec<u32>,
        out_is_new: &mut Vec<bool>,
        distance_between: &mut F,
    )
    where
        F: FnMut(u32, u32) -> f32,
    {
        for (idx, &selected) in out.iter().enumerate() {
            // Existing links have already passed the heuristic in a previous
            // backlink update. Match Qdrant's incremental path by preserving
            // that old-old relationship and only testing pairs involving the
            // candidate new link.
            if !cand_is_new && !out_is_new[idx] {
                continue;
            }
            if should_prune_neighbor(distance_between(cand, selected), cand_dist) {
                return;
            }
        }
        out.push(cand);
        out_is_new.push(cand_is_new);
    }

    out.clear();
    out_is_new.clear();
    out.reserve(m);
    out_is_new.reserve(m);

    let (new_dist, new_node) = new_item;
    let mut inserted_new = false;
    for &(old_dist, old_node) in existing {
        if !inserted_new && new_dist < old_dist {
            try_push(new_dist, new_node, true, out, out_is_new, &mut distance_between);
            inserted_new = true;
            if out.len() >= m {
                return;
            }
        }
        try_push(old_dist, old_node, false, out, out_is_new, &mut distance_between);
        if out.len() >= m {
            return;
        }
    }

    if !inserted_new && out.len() < m {
        try_push(new_dist, new_node, true, out, out_is_new, &mut distance_between);
    }
}

#[inline]
fn hnsw_distance(metric_type: MetricType, a: &[f32], b: &[f32]) -> f32 {
    match metric_type {
        MetricType::InnerProduct => -simd::ip_f32(a, b),
        MetricType::Cosine => 1.0 - simd::ip_f32(a, b),
        MetricType::MipsL2 => simd::mips_l2_f32(a, b),
        MetricType::L2 | MetricType::Undefined | MetricType::Hamming => simd::l2_f32(a, b),
    }
}

#[inline]
fn vec_slice_raw(vectors: &[f32], vec_stride_floats: usize, dim: usize, node_id: u32) -> &[f32] {
    let start = (node_id as usize) * vec_stride_floats;
    &vectors[start..start + dim]
}

#[inline]
fn hnsw_heuristic_distance(
    metric_type: MetricType,
    heuristic_dim: usize,
    dim: usize,
    a: &[f32],
    b: &[f32],
) -> f32 {
    if heuristic_dim >= dim {
        hnsw_distance(metric_type, a, b)
    } else {
        hnsw_distance(metric_type, &a[..heuristic_dim], &b[..heuristic_dim])
    }
}

/// Ordered pair for BinaryHeap (max-heap by distance)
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
        self.0.partial_cmp(&other.0).unwrap_or(std::cmp::Ordering::Equal)
    }
}

/// Min-heap variant (smallest distance first)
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
        other.0.partial_cmp(&self.0).unwrap_or(std::cmp::Ordering::Equal)
    }
}

/// Software prefetch for read access. Fires a non-blocking cache-line load.
#[inline(always)]
unsafe fn prefetch_read(ptr: *const u8) {
    #[cfg(target_arch = "x86_64")]
    {
        std::arch::x86_64::_mm_prefetch::<{ std::arch::x86_64::_MM_HINT_T0 }>(ptr as *const i8);
    }
    #[cfg(target_arch = "aarch64")]
    {
        // PRFM PLDL1KEEP: prefetch for read into L1 cache, temporal.
        std::arch::asm!("prfm pldl1keep, [{ptr}]", ptr = in(reg) ptr, options(nostack, preserves_flags));
    }
}

/// Generation-counter visited list.
///
/// Instead of zeroing the entire bitset on every search (~125KB for 1M vectors),
/// we store a generation stamp per node and bump the generation each search.
/// `contains` / `insert` are O(1) with no per-search clearing cost.
struct VisitedList {
    stamps: Vec<u32>,
    generation: u32,
}

impl VisitedList {
    fn new() -> Self {
        Self { stamps: Vec::new(), generation: 0 }
    }

    fn reset_for_len(&mut self, len: usize) {
        self.stamps.resize(len, 0);
        self.generation = self.generation.wrapping_add(1);
        // On the rare wrap-around (every ~4 billion searches), clear all stamps.
        if self.generation == 0 {
            self.stamps.fill(0);
            self.generation = 1;
        }
    }

    #[inline]
    fn insert(&mut self, node: u32) {
        if let Some(s) = self.stamps.get_mut(node as usize) {
            *s = self.generation;
        }
    }

    #[inline]
    fn insert_if_absent(&mut self, node: u32) -> bool {
        let Some(s) = self.stamps.get_mut(node as usize) else {
            return false;
        };
        if *s == self.generation {
            return false;
        }
        *s = self.generation;
        true
    }
}

thread_local! {
    static VISITED_LIST: RefCell<VisitedList> = RefCell::new(VisitedList::new());
    static HNSW_SEARCH_SCRATCH: RefCell<SearchScratch> = RefCell::new(SearchScratch::new());
    static HNSW_QUERY_BUF: RefCell<Vec<f32>> = const { RefCell::new(Vec::new()) };
}

struct SearchScratch {
    candidates: BinaryHeap<MinDistNode>,
    results: BinaryHeap<DistNode>,
    out: Vec<(f32, u32)>,
    unvisited: Vec<u32>,
    /// Reusable buffer for scatter-batch vector pointers.
    ptr_buf: Vec<*const f32>,
    /// Reusable buffer for scatter-batch distance results.
    dist_buf: Vec<f32>,
    /// Reusable top-k heap for final filtered result collection.
    topk_heap: TopkHeap,
    /// Entry candidates for optional multi-seed level-0 search.
    entry_seeds: Vec<u32>,
}

impl SearchScratch {
    fn new() -> Self {
        Self {
            candidates: BinaryHeap::new(),
            results: BinaryHeap::new(),
            out: Vec::new(),
            unvisited: Vec::new(),
            ptr_buf: Vec::new(),
            dist_buf: Vec::new(),
            topk_heap: TopkHeap::new(0),
            entry_seeds: Vec::new(),
        }
    }

    #[inline]
    fn reset(&mut self, _ef: usize) {
        self.candidates.clear();
        self.results.clear();
        self.out.clear();
    }
}

pub struct HnswBuilder {
    params: HnswIndexParams,
    dim: usize,
    heuristic_dim: usize,
    vec_stride_floats: usize,
    normalize_cosine: bool,
    normalize_buf: Vec<f32>,
    // Flat row-major vector storage: node_id -> vectors[(node_id*dim)..((node_id+1)*dim)]
    vectors: Vec<f32>,
    keys: Vec<u64>,
    levels: Vec<u32>,
    // L0: flat [count × (2*m)]
    l0_neighbors: Vec<u32>,
    // Upper levels (level>=1): sparse-per-level chunks, aligned by node_id via offsets.
    // lv_idx = level-1. Each present node has exactly `m` neighbors in `neighbors` (filled with u32::MAX).
    upper_neighbors: Vec<UpperLevelNeighbors>,
    entry_point: u32,
    max_level: usize,
    metric_type: MetricType,
    // Scratch space to avoid per-insert allocations during beam search.
    beam_candidates: BinaryHeap<MinDistNode>,
    beam_results: BinaryHeap<DistNode>,
    beam_out: Vec<(f32, u32)>,
    // Scratch space to avoid per-backlink allocations during pruning.
    backlink_scored: Vec<(f32, u32)>,
    backlink_selected: Vec<u32>,
    backlink_selected_is_new: Vec<bool>,
}

struct UpperLevelNeighbors {
    // offsets[node_id] = start index into `neighbors` (in u32 units), or u32::MAX when node has no slot at this level.
    offsets: Vec<u32>,
    // Concatenated fixed-size chunks (m entries per present node).
    neighbors: Vec<u32>,
}

impl HnswBuilder {
    pub fn new(dim: usize, params: HnswIndexParams) -> Self {
        let metric_type = params.metric;
        let heuristic_dim = std::env::var("FINCH_HNSW_HEURISTIC_DIM")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .unwrap_or(dim)
            .min(dim);
        // align the in-memory vector stride and avoid 1024-byte
        // multiples which can cause severe cache conflict slowdowns (notably at
        // 1536-dim f32 = 6144 bytes).
        let vec_stride_floats = aligned_vector_stride_floats(dim);
        HnswBuilder {
            params,
            dim,
            // Heuristic neighbor selection can be very expensive at high dims
            // (it requires many distance computations between candidates).
            // Use a prefix of dimensions to approximate those pairwise distances.
            // This preserves exact search-time distances while dramatically
            // reducing build cost for large embeddings.
            heuristic_dim,
            vec_stride_floats,
            normalize_cosine: metric_type == MetricType::Cosine,
            normalize_buf: Vec::new(),
            vectors: Vec::new(),
            keys: Vec::new(),
            levels: Vec::new(),
            l0_neighbors: Vec::new(),
            upper_neighbors: Vec::new(),
            entry_point: u32::MAX,
            max_level: 0,
            metric_type,
            beam_candidates: BinaryHeap::new(),
            beam_results: BinaryHeap::new(),
            beam_out: Vec::new(),
            backlink_scored: Vec::new(),
            backlink_selected: Vec::new(),
            backlink_selected_is_new: Vec::new(),
        }
    }

    #[inline]
    fn distance(&self, a: &[f32], b: &[f32]) -> f32 {
        match self.metric_type {
            MetricType::InnerProduct => -simd::ip_f32(a, b),
            // cosine uses normalized vectors + inner product.
            MetricType::Cosine => 1.0 - simd::ip_f32(a, b),
            MetricType::MipsL2 => simd::mips_l2_f32(a, b),
            MetricType::L2 | MetricType::Undefined | MetricType::Hamming => {
                // Hamming doesn't make sense for dense f32; treat as L2 for parity with quantized path.
                simd::l2_f32(a, b)
            }
        }
    }

    /// Assign a random level to a new node
    fn random_level(&self) -> usize {
        let mut rng = rand::thread_rng();
        random_level_with_scaling(&mut rng, self.params.scaling_factor)
    }

    #[inline]
    fn vec_slice<'a>(&self, vectors: &'a [f32], node_id: u32) -> &'a [f32] {
        let start = (node_id as usize) * self.vec_stride_floats;
        &vectors[start..start + self.dim]
    }

    #[inline]
    fn heuristic_distance(&self, a: &[f32], b: &[f32]) -> f32 {
        let d = self.heuristic_dim;
        if d == self.dim {
            self.distance(a, b)
        } else {
            self.distance(&a[..d], &b[..d])
        }
    }

    pub fn add(&mut self, key: u64, vector: &[f32]) -> ZResult<()> {
        if vector.len() != self.dim {
            return Err(Status::invalid_argument(format!(
                "dim mismatch: expected {}, got {}", self.dim, vector.len()
            )));
        }

        let level = self.random_level();
        let node_id = (self.vectors.len() / self.vec_stride_floats) as u32;
        let mut maybe_normalized_query = None;
        let res = {
            let query_local: &[f32] = if self.normalize_cosine {
                let mut buf = std::mem::take(&mut self.normalize_buf);
                buf.clear();
                buf.extend_from_slice(vector);
                normalize_l2(&mut buf);
                self.vectors.extend_from_slice(&buf);
                maybe_normalized_query = Some(buf);
                maybe_normalized_query.as_deref().unwrap_or(vector)
            } else {
                self.vectors.extend_from_slice(vector);
                vector
            };
        if self.vec_stride_floats > self.dim {
            self.vectors
                .resize(self.vectors.len() + (self.vec_stride_floats - self.dim), 0.0);
        }
        self.keys.push(key);
        self.levels.push(level as u32);

        // Initialize L0 neighbors (2*m slots, initialized to u32::MAX = invalid)
        let l0_m = self.params.m * 2;
        self.l0_neighbors
            .resize(self.l0_neighbors.len() + l0_m, u32::MAX);

        // Initialize upper-level neighbors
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
            // First node
            self.entry_point = node_id;
            self.max_level = level;
            return Ok(());
        }

        let current_max_level = self.max_level;

        // Phase 1: Greedy descent from max_level to level+1
        let mut ep = entry;
        {
            let vecs = &self.vectors;
            let upper = &self.upper_neighbors;
            let mut ep_dist = self.distance(query_local, self.vec_slice(vecs, ep));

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
                        let d = self.distance(query_local, self.vec_slice(vecs, nb));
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
        let mut selected: Vec<u32> = Vec::with_capacity(m * 2);

        for lv in (0..=level.min(current_max_level)).rev() {
            self.beam_search_into(query_local, ep, ef, lv);
            let next_ep = self.beam_out.first().map(|(_, id)| *id);
            // Select best M neighbors
            selected.clear();
            self.select_neighbors_into(
                &self.beam_out,
                if lv == 0 { m * 2 } else { m },
                query_local,
                &mut selected,
            );

            // Connect new node to selected neighbors
            let new_node = node_id;
            self.set_neighbors(new_node, lv, &selected);

            // Update reverse links (backlinks)
            for &nb in &selected {
                if nb == u32::MAX { continue; }
                let max_m = if lv == 0 { m * 2 } else { m };
                self.add_backlink(nb, lv, new_node, max_m);
            }

            if let Some(next_ep) = next_ep {
                ep = next_ep;
            }
        }

        // Update entry point if new node has higher level
        if level > current_max_level {
            self.entry_point = node_id;
            self.max_level = level;
        }

            Ok(())
        };
        if let Some(buf) = maybe_normalized_query {
            self.normalize_buf = buf;
        }
        res
    }

    fn beam_search_into(&mut self, query: &[f32], entry: u32, ef: usize, level: usize) {
        let entry_dist = self.distance(query, self.vec_slice(&self.vectors, entry));
        let count = self.vectors.len() / self.vec_stride_floats;
        let l0_m = self.params.m * 2;

        VISITED_LIST.with(|visited_cell| {
            let mut visited = visited_cell.borrow_mut();
            visited.reset_for_len(count);

            self.beam_candidates.clear();
            self.beam_results.clear();
            // Ensure capacity for typical ef sizes without reallocating on every call.
            self.beam_candidates.reserve(ef + 8);
            self.beam_results.reserve(ef + 8);

            self.beam_candidates.push(MinDistNode(entry_dist, entry));
            self.beam_results.push(DistNode(entry_dist, entry));
            visited.insert(entry);

            while let Some(MinDistNode(dist, node)) = self.beam_candidates.pop() {
                if let Some(DistNode(worst, _)) = self.beam_results.peek() {
                    if dist > *worst && self.beam_results.len() >= ef {
                        break;
                    }
                }

                let neighbors: &[u32] = if level == 0 {
                    let start = (node as usize) * l0_m;
                    &self.l0_neighbors[start..start + l0_m]
                } else {
                    let lv_idx = level - 1;
                    if lv_idx < self.upper_neighbors.len() {
                        let off = self.upper_neighbors[lv_idx]
                            .offsets
                            .get(node as usize)
                            .copied()
                            .unwrap_or(u32::MAX);
                        if off == u32::MAX {
                            &[]
                        } else {
                            let off = off as usize;
                            &self.upper_neighbors[lv_idx].neighbors[off..off + self.params.m]
                        }
                    } else {
                        &[]
                    }
                };
                for &nb in neighbors {
                    if nb == u32::MAX || !visited.insert_if_absent(nb) {
                        continue;
                    }
                    let nb_dist = self.distance(query, self.vec_slice(&self.vectors, nb));

                    let worst = self
                        .beam_results
                        .peek()
                        .map(|d| d.0)
                        .unwrap_or(f32::INFINITY);
                    if nb_dist < worst || self.beam_results.len() < ef {
                        self.beam_candidates.push(MinDistNode(nb_dist, nb));
                        self.beam_results.push(DistNode(nb_dist, nb));
                        if self.beam_results.len() > ef {
                            self.beam_results.pop();
                        }
                    }
                }
            }

            self.beam_out.clear();
            self.beam_out.reserve(self.beam_results.len());
            while let Some(d) = self.beam_results.pop() {
                self.beam_out.push((d.0, d.1));
            }
            self.beam_out.sort_unstable_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));
        })
    }

    #[allow(dead_code)]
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
                if should_prune_neighbor(d, dist_to_query) {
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

    fn select_neighbors_into(
        &self,
        candidates: &[(f32, u32)],
        m: usize,
        query: &[f32],
        out: &mut Vec<u32>,
    ) {
        // See comment on `heuristic_dim`: use approximate distances for the
        // heuristic's pairwise comparisons, and also compute dist-to-query
        // using the same approximation so the shadowing condition remains
        // comparable.
        let vecs = &self.vectors;
        out.reserve(m);
        if simple_neighbor_select_enabled() {
            for &(_, cand) in candidates.iter() {
                if cand == u32::MAX {
                    continue;
                }
                out.push(cand);
                if out.len() >= m {
                    break;
                }
            }
            return;
        }
        let mut pruned: Vec<usize> = Vec::new();
        for (idx, &(_, cand)) in candidates.iter().enumerate() {
            if cand == u32::MAX {
                continue;
            }
            let cand_vec = self.vec_slice(vecs, cand);
            let dist_to_query = self.heuristic_distance(cand_vec, query);

            let mut ok = true;
            for &s in out.iter() {
                let s_vec = self.vec_slice(vecs, s);
                let d = self.heuristic_distance(cand_vec, s_vec);
                if should_prune_neighbor(d, dist_to_query) {
                    ok = false;
                    break;
                }
            }
            if ok {
                out.push(cand);
                if out.len() >= m {
                    break;
                }
            } else {
                pruned.push(idx);
            }
        }
        // keepPrunedConnections backfill.
        if keep_pruned_connections_enabled() && out.len() < m {
            for &idx in &pruned {
                let (_, cand) = candidates[idx];
                if cand != u32::MAX {
                    out.push(cand);
                    if out.len() >= m {
                        break;
                    }
                }
            }
        }
    }

    /// Add a backlink to `node` at `level`, pruning to `max_m` when full.
    fn add_backlink(&mut self, node: u32, level: usize, new_node: u32, max_m: usize) {
        if level == 0 {
            let l0_m = self.params.m * 2;
            let start = (node as usize) * l0_m;
            if self.l0_neighbors[start..start + l0_m].contains(&new_node) {
                return;
            }
            if let Some(pos) = self.l0_neighbors[start..start + l0_m]
                .iter()
                .position(|&x| x == u32::MAX)
            {
                self.l0_neighbors[start + pos] = new_node;
                return;
            }

            let vecs = &self.vectors;
            let node_vec = self.vec_slice(vecs, node);
            self.backlink_scored.clear();
            self.backlink_scored.reserve(max_m + 1);

            // Existing neighbors (full).
            let slot = &self.l0_neighbors[start..start + l0_m];
            for &nb in slot.iter().take(max_m) {
                if nb == u32::MAX {
                    continue;
                }
                let d = self.heuristic_distance(node_vec, self.vec_slice(vecs, nb));
                self.backlink_scored.push((d, nb));
            }
            // Candidate new node.
            let d_new = self.heuristic_distance(node_vec, self.vec_slice(vecs, new_node));

            self.backlink_selected.clear();
            if qdrant_backlink_heuristic_enabled() {
                let metric_type = self.metric_type;
                let vec_stride_floats = self.vec_stride_floats;
                let dim = self.dim;
                let heuristic_dim = self.heuristic_dim;
                let vectors = &self.vectors;
                select_backlink_preserving_existing_order(
                    &self.backlink_scored,
                    (d_new, new_node),
                    max_m,
                    &mut self.backlink_selected,
                    &mut self.backlink_selected_is_new,
                    |a, b| {
                        hnsw_heuristic_distance(
                            metric_type,
                            heuristic_dim,
                            dim,
                            vec_slice_raw(vectors, vec_stride_floats, dim, a),
                            vec_slice_raw(vectors, vec_stride_floats, dim, b),
                        )
                    },
                );
            } else {
                self.backlink_scored.push((d_new, new_node));
                self.backlink_scored
                    .sort_unstable_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));

                select_neighbors_precomputed_into(
                    self.metric_type,
                    &self.vectors,
                    self.vec_stride_floats,
                    self.dim,
                    self.heuristic_dim,
                    &self.backlink_scored,
                    max_m,
                    &mut self.backlink_selected,
                );
            }

            {
                let slot = &mut self.l0_neighbors[start..start + l0_m];
                slot.fill(u32::MAX);
                for (i, &nb) in self.backlink_selected.iter().enumerate().take(max_m) {
                    slot[i] = nb;
                }
            }
            return;
        }

        let lv_idx = level - 1;
        let m = self.params.m;
        if lv_idx >= self.upper_neighbors.len()
            || (node as usize) >= self.upper_neighbors[lv_idx].offsets.len()
        {
            return;
        }
        let off = self.upper_neighbors[lv_idx].offsets[node as usize];
        if off == u32::MAX {
            return;
        }
        let off = off as usize;
        let slot_range = off..off + m;

        if self.upper_neighbors[lv_idx].neighbors[slot_range.clone()].contains(&new_node) {
            return;
        }
        if let Some(pos) = self.upper_neighbors[lv_idx].neighbors[slot_range.clone()]
            .iter()
            .position(|&x| x == u32::MAX)
        {
            self.upper_neighbors[lv_idx].neighbors[slot_range.start + pos] = new_node;
            return;
        }

        let vecs = &self.vectors;
        let node_vec = self.vec_slice(vecs, node);
        self.backlink_scored.clear();
        self.backlink_scored.reserve(max_m + 1);

        let slot = &self.upper_neighbors[lv_idx].neighbors[slot_range.clone()];
        for &nb in slot.iter().take(max_m) {
            if nb == u32::MAX {
                continue;
            }
            let d = self.heuristic_distance(node_vec, self.vec_slice(vecs, nb));
            self.backlink_scored.push((d, nb));
        }
        let d_new = self.heuristic_distance(node_vec, self.vec_slice(vecs, new_node));

        self.backlink_selected.clear();
        if qdrant_backlink_heuristic_enabled() {
            let metric_type = self.metric_type;
            let vec_stride_floats = self.vec_stride_floats;
            let dim = self.dim;
            let heuristic_dim = self.heuristic_dim;
            let vectors = &self.vectors;
            select_backlink_preserving_existing_order(
                &self.backlink_scored,
                (d_new, new_node),
                max_m,
                &mut self.backlink_selected,
                &mut self.backlink_selected_is_new,
                |a, b| {
                    hnsw_heuristic_distance(
                        metric_type,
                        heuristic_dim,
                        dim,
                        vec_slice_raw(vectors, vec_stride_floats, dim, a),
                        vec_slice_raw(vectors, vec_stride_floats, dim, b),
                    )
                },
            );
        } else {
            self.backlink_scored.push((d_new, new_node));
            self.backlink_scored
                .sort_unstable_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));

            select_neighbors_precomputed_into(
                self.metric_type,
                &self.vectors,
                self.vec_stride_floats,
                self.dim,
                self.heuristic_dim,
                &self.backlink_scored,
                max_m,
                &mut self.backlink_selected,
            );
        }

        {
            let slot = &mut self.upper_neighbors[lv_idx].neighbors[slot_range];
            slot.fill(u32::MAX);
            for (i, &nb) in self.backlink_selected.iter().enumerate().take(m.min(max_m)) {
                slot[i] = nb;
            }
        }
    }

    fn set_neighbors(&mut self, node: u32, level: usize, neighbors: &[u32]) {
        if level == 0 {
            let max_m = self.params.m * 2;
            let start = (node as usize) * max_m;
            let slot = &mut self.l0_neighbors[start..start + max_m];
            slot.iter_mut().for_each(|x| *x = u32::MAX);
            for (i, &nb) in neighbors.iter().enumerate().take(max_m) {
                slot[i] = nb;
            }
        } else {
            let lv_idx = level - 1;
            if lv_idx >= self.upper_neighbors.len()
                || (node as usize) >= self.upper_neighbors[lv_idx].offsets.len()
            {
                return;
            }
            let off = self.upper_neighbors[lv_idx].offsets[node as usize];
            if off == u32::MAX {
                return;
            }
            let off = off as usize;
            let m = self.params.m;
            let slot = &mut self.upper_neighbors[lv_idx].neighbors[off..off + m];
            slot.iter_mut().for_each(|x| *x = u32::MAX);
            for (i, &nb) in neighbors.iter().enumerate().take(m) {
                slot[i] = nb;
            }
        }
    }

    fn refine_l0_neighbors(&mut self) {
        let Some(candidate_cap) = l0_refinement_candidate_cap() else {
            return;
        };
        let n = self.keys.len();
        if n <= 1 {
            return;
        }
        let l0_m = self.params.m * 2;
        let original = self.l0_neighbors.clone();
        let mut candidates: Vec<u32> = Vec::with_capacity(candidate_cap.min(l0_m * l0_m));
        let mut scored: Vec<(f32, u32)> = Vec::with_capacity(candidate_cap.min(l0_m * l0_m));
        let mut selected: Vec<u32> = Vec::with_capacity(l0_m);

        for node in 0..n {
            let node_id = node as u32;
            candidates.clear();
            let base = node * l0_m;

            for &nb in &original[base..base + l0_m] {
                if nb != u32::MAX && nb != node_id && !candidates.contains(&nb) {
                    candidates.push(nb);
                }
            }

            let direct_len = candidates.len();
            for i in 0..direct_len {
                if candidates.len() >= candidate_cap {
                    break;
                }
                let nb = candidates[i] as usize;
                let nb_base = nb * l0_m;
                for &hop2 in &original[nb_base..nb_base + l0_m] {
                    if hop2 == u32::MAX || hop2 == node_id || candidates.contains(&hop2) {
                        continue;
                    }
                    candidates.push(hop2);
                    if candidates.len() >= candidate_cap {
                        break;
                    }
                }
            }

            let node_vec = self.vec_slice(&self.vectors, node_id);
            scored.clear();
            for &cand in &candidates {
                let d = self.heuristic_distance(node_vec, self.vec_slice(&self.vectors, cand));
                scored.push((d, cand));
            }
            scored.sort_unstable_by(|a, b| {
                a.0.partial_cmp(&b.0)
                    .unwrap_or(std::cmp::Ordering::Equal)
            });

            selected.clear();
            select_neighbors_precomputed_into(
                self.metric_type,
                &self.vectors,
                self.vec_stride_floats,
                self.dim,
                self.heuristic_dim,
                &scored,
                l0_m,
                &mut selected,
            );

            let slot = &mut self.l0_neighbors[base..base + l0_m];
            slot.fill(u32::MAX);
            for (i, &nb) in selected.iter().enumerate().take(l0_m) {
                slot[i] = nb;
            }
        }
    }

    fn repair_l0_entry_for_query(&self, query: &[f32]) -> u32 {
        let mut ep = self.entry_point;
        if ep == u32::MAX {
            return ep;
        }

        let mut ep_dist = self.distance(query, self.vec_slice(&self.vectors, ep));
        for lv in (1..=self.max_level).rev() {
            let lv_idx = lv - 1;
            let mut changed = true;
            while changed {
                changed = false;
                if lv_idx >= self.upper_neighbors.len() {
                    continue;
                }
                let off = self.upper_neighbors[lv_idx]
                    .offsets
                    .get(ep as usize)
                    .copied()
                    .unwrap_or(u32::MAX);
                if off == u32::MAX {
                    continue;
                }
                let off = off as usize;
                for &nb in &self.upper_neighbors[lv_idx].neighbors[off..off + self.params.m] {
                    if nb == u32::MAX {
                        continue;
                    }
                    let d = self.distance(query, self.vec_slice(&self.vectors, nb));
                    if d < ep_dist {
                        ep_dist = d;
                        ep = nb;
                        changed = true;
                    }
                }
            }
        }
        ep
    }

    fn collect_l0_repair_search_candidates(
        &self,
        current: &[u32],
        query: &[f32],
        entry: u32,
        self_node: u32,
        ef: usize,
        candidates: &mut Vec<u32>,
        marks: &mut [u32],
        mark: u32,
        cap: usize,
        visited: &mut VisitedList,
        search_candidates: &mut BinaryHeap<MinDistNode>,
        search_results: &mut BinaryHeap<DistNode>,
    ) {
        let n = self.keys.len();
        if entry == u32::MAX || entry as usize >= n || ef == 0 || candidates.len() >= cap {
            return;
        }

        let l0_m = self.params.m * 2;
        visited.reset_for_len(n);
        search_candidates.clear();
        search_results.clear();
        search_candidates.reserve(ef + 8);
        search_results.reserve(ef + 8);

        let entry_dist = self.distance(query, self.vec_slice(&self.vectors, entry));
        search_candidates.push(MinDistNode(entry_dist, entry));
        search_results.push(DistNode(entry_dist, entry));
        visited.insert(entry);

        while let Some(MinDistNode(dist, node)) = search_candidates.pop() {
            if let Some(DistNode(worst, _)) = search_results.peek() {
                if dist > *worst && search_results.len() >= ef {
                    break;
                }
            }

            let base = node as usize * l0_m;
            if base + l0_m > current.len() {
                continue;
            }
            for &nb in &current[base..base + l0_m] {
                if nb == u32::MAX || nb as usize >= n || !visited.insert_if_absent(nb) {
                    continue;
                }
                let nb_dist = self.distance(query, self.vec_slice(&self.vectors, nb));
                let worst = search_results.peek().map(|d| d.0).unwrap_or(f32::INFINITY);
                if nb_dist < worst || search_results.len() < ef {
                    search_candidates.push(MinDistNode(nb_dist, nb));
                    search_results.push(DistNode(nb_dist, nb));
                    if search_results.len() > ef {
                        search_results.pop();
                    }
                }
            }
        }

        while let Some(DistNode(_, node)) = search_results.pop() {
            if push_l0_repair_candidate(candidates, marks, mark, self_node, node, cap) {
                break;
            }
        }
    }

    fn repair_l0_neighbors(&mut self) {
        let n = self.keys.len();
        if n <= 1 || L0_REPAIR_PASSES == 0 {
            return;
        }

        let l0_m = self.params.m * 2;
        let candidate_cap = L0_REPAIR_CANDIDATE_CAP.max(l0_m);
        let mut current = self.l0_neighbors.clone();
        let mut next = vec![u32::MAX; current.len()];
        let mut incoming: Vec<Vec<u32>> = (0..n).map(|_| Vec::new()).collect();
        let mut marks = vec![0u32; n];
        let mut mark = 1u32;
        let mut candidates: Vec<u32> = Vec::with_capacity(candidate_cap);
        let mut scored: Vec<(f32, u32)> = Vec::with_capacity(candidate_cap);
        let mut selected: Vec<u32> = Vec::with_capacity(l0_m);
        let mut search_visited = VisitedList::new();
        let mut search_candidates: BinaryHeap<MinDistNode> = BinaryHeap::new();
        let mut search_results: BinaryHeap<DistNode> = BinaryHeap::new();

        for pass in 0..L0_REPAIR_PASSES {
            for links in incoming.iter_mut() {
                links.clear();
            }
            for (node, links) in current.chunks_exact(l0_m).enumerate().take(n) {
                for &nb in links {
                    if nb == u32::MAX || nb as usize >= n {
                        continue;
                    }
                    incoming[nb as usize].push(node as u32);
                }
            }

            next.fill(u32::MAX);
            for (node, incoming_links) in incoming.iter().enumerate().take(n) {
                mark = mark.wrapping_add(1);
                if mark == 0 {
                    marks.fill(0);
                    mark = 1;
                }

                let node_id = node as u32;
                candidates.clear();
                let base = node * l0_m;
                let node_vec = self.vec_slice(&self.vectors, node_id);

                for &nb in &current[base..base + l0_m] {
                    if push_l0_repair_candidate(
                        &mut candidates,
                        &mut marks,
                        mark,
                        node_id,
                        nb,
                        candidate_cap,
                    ) {
                        break;
                    }
                }
                if candidates.len() < candidate_cap {
                    for &nb in incoming_links {
                        if push_l0_repair_candidate(
                            &mut candidates,
                            &mut marks,
                            mark,
                            node_id,
                            nb,
                            candidate_cap,
                        ) {
                            break;
                        }
                    }
                }

                let direct_len = candidates.len();
                for idx in 0..direct_len {
                    if candidates.len() >= candidate_cap {
                        break;
                    }
                    let nb = candidates[idx] as usize;
                    if nb >= n {
                        continue;
                    }
                    let nb_base = nb * l0_m;
                    for &hop2 in &current[nb_base..nb_base + l0_m] {
                        if push_l0_repair_candidate(
                            &mut candidates,
                            &mut marks,
                            mark,
                            node_id,
                            hop2,
                            candidate_cap,
                        ) {
                            break;
                        }
                    }
                }

                if pass + L0_REPAIR_SEARCH_PASSES >= L0_REPAIR_PASSES
                    && candidates.len() < candidate_cap
                {
                    let entry = self.repair_l0_entry_for_query(node_vec);
                    self.collect_l0_repair_search_candidates(
                        &current,
                        node_vec,
                        entry,
                        node_id,
                        self.params.ef_construction,
                        &mut candidates,
                        &mut marks,
                        mark,
                        candidate_cap,
                        &mut search_visited,
                        &mut search_candidates,
                        &mut search_results,
                    );
                }

                scored.clear();
                for &cand in &candidates {
                    let d = self.heuristic_distance(node_vec, self.vec_slice(&self.vectors, cand));
                    scored.push((d, cand));
                }
                scored.sort_unstable_by(|a, b| {
                    a.0.partial_cmp(&b.0)
                        .unwrap_or(std::cmp::Ordering::Equal)
                });

                selected.clear();
                select_neighbors_precomputed_into(
                    self.metric_type,
                    &self.vectors,
                    self.vec_stride_floats,
                    self.dim,
                    self.heuristic_dim,
                    &scored,
                    l0_m,
                    &mut selected,
                );

                let out = &mut next[base..base + l0_m];
                out.fill(u32::MAX);
                for (i, &nb) in selected.iter().enumerate().take(l0_m) {
                    out[i] = nb;
                }
            }

            std::mem::swap(&mut current, &mut next);
        }

        self.l0_neighbors = current;
    }

    pub fn dump(&self, storage: &mut dyn StorageWriter) -> ZResult<()> {
        let keys = &self.keys;
        let vectors = &self.vectors;
        let levels = &self.levels;
        let l0 = &self.l0_neighbors;
        let upper = &self.upper_neighbors;

        let n = keys.len();

        // Write keys
        let mut keys_buf = Vec::with_capacity(n * 8);
        for &k in keys.iter() {
            keys_buf.write_u64::<LittleEndian>(k).unwrap();
        }
        storage.write_segment(SEG_KEYS, &keys_buf)?;

        // Write vectors (either raw f32 or quantized bytes)
        let raw_vec_bytes = bytes_per_vector(self.params.quantize, self.dim);
        let vec_stride_bytes = aligned_vector_stride_bytes(raw_vec_bytes);
        let mut vec_buf: Vec<u8> = Vec::with_capacity(n * vec_stride_bytes);
        for i in 0..n {
            let start = i * self.vec_stride_floats;
            let v = &vectors[start..start + self.dim];
            quantize_append(self.params.quantize, v, &mut vec_buf);
            if vec_stride_bytes > raw_vec_bytes {
                vec_buf.resize(vec_buf.len() + (vec_stride_bytes - raw_vec_bytes), 0u8);
            }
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
        let max_level = self.max_level;
        let mut upper_buf: Vec<u8> = Vec::new();
        let mut upper_idx_buf: Vec<u8> = Vec::new();
        upper_buf.write_u32::<LittleEndian>(max_level as u32).unwrap();
        upper_idx_buf.write_u32::<LittleEndian>(max_level as u32).unwrap();
        for level in upper {
            upper_buf.write_u32::<LittleEndian>(level.offsets.len() as u32).unwrap();
            upper_idx_buf.write_u32::<LittleEndian>(level.offsets.len() as u32).unwrap();
            upper_idx_buf.write_u32::<LittleEndian>(self.params.m as u32).unwrap();
            for &off in &level.offsets {
                if off == u32::MAX {
                    upper_buf.write_u32::<LittleEndian>(0).unwrap();
                    upper_idx_buf.write_u32::<LittleEndian>(u32::MAX).unwrap();
                    continue;
                }
                upper_buf.write_u32::<LittleEndian>(self.params.m as u32).unwrap();
                upper_idx_buf.write_u32::<LittleEndian>(upper_buf.len() as u32).unwrap();
                let off = off as usize;
                for &nb in level.neighbors[off..off + self.params.m].iter() {
                    upper_buf.write_u32::<LittleEndian>(nb).unwrap();
                }
            }
        }
        storage.write_segment(SEG_UPPER_NEIGHBORS, &upper_buf)?;
        storage.write_segment(SEG_UPPER_INDEX, &upper_idx_buf)?;

        // Write meta
        let ep = self.entry_point;
        let mut meta_buf = Vec::new();
        meta_buf.write_u64::<LittleEndian>(n as u64).unwrap();
        meta_buf.write_u64::<LittleEndian>(self.dim as u64).unwrap();
        meta_buf.write_u32::<LittleEndian>(ep).unwrap();
        meta_buf.write_u32::<LittleEndian>(max_level as u32).unwrap();
        meta_buf.write_u32::<LittleEndian>(self.params.m as u32).unwrap();
        meta_buf.write_u32::<LittleEndian>(self.params.ef_construction as u32).unwrap();
        meta_buf.write_u32::<LittleEndian>(self.params.quantize as u32).unwrap();
        meta_buf.write_u32::<LittleEndian>(vec_stride_bytes as u32).unwrap();
        meta_buf
            .write_u32::<LittleEndian>(if self.normalize_cosine { 1 } else { 0 })
            .unwrap();
        storage.write_segment(SEG_META, &meta_buf)?;

        Ok(())
    }

    /// Build an HNSW index in parallel using multiple threads.
    ///
    /// All vectors must be provided upfront. The build uses a sequential seed
    /// phase for the first batch of nodes, then inserts the remainder in
    /// parallel using rayon.
    pub fn build_parallel(
        keys: &[u64],
        vectors: &[f32],
        dim: usize,
        params: HnswIndexParams,
        concurrency: usize,
    ) -> ZResult<Self> {
        let n = keys.len();
        if n == 0 {
            return Ok(HnswBuilder::new(dim, params));
        }
        if vectors.len() != n * dim {
            return Err(Status::invalid_argument(format!(
                "vectors length {} != keys.len() {} * dim {}",
                vectors.len(), n, dim,
            )));
        }

        // For small inputs or single-threaded, fall back to sequential.
        if concurrency <= 1 || n <= 1 {
            let mut builder = HnswBuilder::new(dim, params);
            for i in 0..n {
                builder.add(keys[i], &vectors[i * dim..(i + 1) * dim])?;
            }
            builder.repair_l0_neighbors();
            builder.refine_l0_neighbors();
            return Ok(builder);
        }

        let metric_type = params.metric;
        let normalize_cosine = metric_type == MetricType::Cosine;
        let vec_stride_floats = aligned_vector_stride_floats(dim);
        let heuristic_dim = std::env::var("FINCH_HNSW_HEURISTIC_DIM")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .unwrap_or(dim)
            .min(dim);
        let m = params.m;
        let ef_construction = params.ef_construction;
        let l0_m = m * 2;

        // Pre-roll random levels for all nodes (deterministic per build).
        let mut levels: Vec<u32> = Vec::with_capacity(n);
        {
            let mut rng = rand::thread_rng();
            for _ in 0..n {
                levels.push(random_level_with_scaling(&mut rng, params.scaling_factor) as u32);
            }
        }
        let global_max_level = levels.iter().copied().max().unwrap_or(0) as usize;

        // Pre-allocate and copy/normalize vectors into strided storage.
        let mut graph_vectors = vec![0.0f32; n * vec_stride_floats];
        if normalize_cosine {
            for i in 0..n {
                let src = &vectors[i * dim..(i + 1) * dim];
                let dst_start = i * vec_stride_floats;
                graph_vectors[dst_start..dst_start + dim].copy_from_slice(src);
                normalize_l2(&mut graph_vectors[dst_start..dst_start + dim]);
            }
        } else {
            for i in 0..n {
                let src = &vectors[i * dim..(i + 1) * dim];
                let dst_start = i * vec_stride_floats;
                graph_vectors[dst_start..dst_start + dim].copy_from_slice(src);
            }
        }

        // Build the shared graph structure.
        let l0_neighbors = vec![u32::MAX; n * l0_m];
        let mut upper_neighbors: Vec<SharedUpperLevel> = Vec::with_capacity(global_max_level);
        for lv_idx in 0..global_max_level {
            let level = lv_idx + 1;
            let mut offsets = vec![u32::MAX; n];
            let mut neighbor_count = 0usize;
            for node in 0..n {
                if (levels[node] as usize) > lv_idx {
                    offsets[node] = (neighbor_count * m) as u32;
                    neighbor_count += 1;
                }
            }
            let neighbors = vec![u32::MAX; neighbor_count * m];
            upper_neighbors.push(SharedUpperLevel {
                offsets,
                neighbors: neighbors.into_iter().map(|_| AtomicU32::new(u32::MAX)).collect(),
                locks: (0..n).map(|_| Mutex::new(())).collect(),
            });
            let _ = level; // suppress unused
        }

        let graph = SharedGraph {
            vectors: graph_vectors,
            keys: keys.to_vec(),
            levels,
            l0_neighbors: l0_neighbors.into_iter().map(AtomicU32::new).collect(),
            l0_locks: (0..n).map(|_| Mutex::new(())).collect(),
            upper_neighbors,
            ready: (0..n).map(|_| AtomicBool::new(false)).collect(),
            entry_point: AtomicU32::new(u32::MAX),
            max_level: AtomicUsize::new(0),
            promotion_lock: Mutex::new(()),
            dim,
            vec_stride_floats,
            heuristic_dim,
            m,
            ef_construction,
            l0_m,
            metric_type,
        };

        // Sequential seed phase: insert the first few points to bootstrap the graph.
        // Qdrant uses a small fixed single-threaded prefix in release builds to
        // avoid disconnected components, then lets the remaining points build in
        // their natural iteration order. Keeping insertion order stable matters:
        // level-sorting the whole build over-emphasizes upper-layer points early
        // and changes the bottom-layer graph shape under the same HNSW params.
        let seed_count = n.min(256);

        // Insert first node.
        graph.entry_point.store(0, Ordering::Release);
        graph.max_level.store(graph.levels[0] as usize, Ordering::Release);
        graph.ready[0].store(true, Ordering::Release);

        {
            let mut scratch = BuildScratch::new();
            for node_id in 1..seed_count {
                par_insert_node(&graph, node_id as u32, &mut scratch);
            }
        }

        // Parallel phase.
        if seed_count < n {
            let parallel_nodes: Vec<u32> = (seed_count as u32..n as u32).collect();

            let pool = rayon::ThreadPoolBuilder::new()
                .num_threads(concurrency)
                .build()
                .map_err(|e| Status::internal(format!("failed to create thread pool: {}", e)))?;

            pool.install(|| {
                parallel_nodes.into_par_iter().for_each_init(
                    BuildScratch::new,
                    |scratch, node_id| {
                        par_insert_node(&graph, node_id, scratch);
                    },
                );
            });
        }

        // Convert SharedGraph back to HnswBuilder.
        let final_l0: Vec<u32> = graph.l0_neighbors.iter().map(|a| a.load(Ordering::Relaxed)).collect();
        let final_upper: Vec<UpperLevelNeighbors> = graph.upper_neighbors.iter().map(|ul| {
            UpperLevelNeighbors {
                offsets: ul.offsets.clone(),
                neighbors: ul.neighbors.iter().map(|a| a.load(Ordering::Relaxed)).collect(),
            }
        }).collect();

        let mut builder = HnswBuilder {
            params,
            dim,
            heuristic_dim,
            vec_stride_floats,
            normalize_cosine,
            normalize_buf: Vec::new(),
            vectors: graph.vectors,
            keys: graph.keys,
            levels: graph.levels,
            l0_neighbors: final_l0,
            upper_neighbors: final_upper,
            entry_point: graph.entry_point.load(Ordering::Relaxed),
            max_level: graph.max_level.load(Ordering::Relaxed),
            metric_type,
            beam_candidates: BinaryHeap::new(),
            beam_results: BinaryHeap::new(),
            beam_out: Vec::new(),
            backlink_scored: Vec::new(),
            backlink_selected: Vec::new(),
            backlink_selected_is_new: Vec::new(),
        };
        builder.repair_l0_neighbors();
        builder.refine_l0_neighbors();
        Ok(builder)
    }
}

// ---------------------------------------------------------------------------
// Parallel build infrastructure
// ---------------------------------------------------------------------------

/// Per-thread scratch buffers for parallel HNSW insertion.
struct BuildScratch {
    candidates: BinaryHeap<MinDistNode>,
    results: BinaryHeap<DistNode>,
    out: Vec<(f32, u32)>,
    visited: VisitedList,
    backlink_scored: Vec<(f32, u32)>,
    backlink_selected: Vec<u32>,
    backlink_selected_is_new: Vec<bool>,
    selected: Vec<u32>,
    unvisited: Vec<u32>,
}

impl BuildScratch {
    fn new() -> Self {
        Self {
            candidates: BinaryHeap::new(),
            results: BinaryHeap::new(),
            out: Vec::new(),
            visited: VisitedList::new(),
            backlink_scored: Vec::new(),
            backlink_selected: Vec::new(),
            backlink_selected_is_new: Vec::new(),
            selected: Vec::new(),
            unvisited: Vec::new(),
        }
    }
}

/// Upper-level neighbor data for one level, shared across threads.
struct SharedUpperLevel {
    /// offsets[node_id] = start index into `neighbors` (in AtomicU32 units),
    /// or u32::MAX when node has no slot at this level.
    offsets: Vec<u32>,
    /// Concatenated fixed-size chunks (m entries per present node).
    neighbors: Vec<AtomicU32>,
    /// Per-node locks for backlink pruning at this level.
    locks: Vec<Mutex<()>>,
}

/// Thread-safe graph structure for parallel HNSW construction.
struct SharedGraph {
    vectors: Vec<f32>,
    keys: Vec<u64>,
    levels: Vec<u32>,
    l0_neighbors: Vec<AtomicU32>,
    l0_locks: Vec<Mutex<()>>,
    upper_neighbors: Vec<SharedUpperLevel>,
    ready: Vec<AtomicBool>,
    entry_point: AtomicU32,
    max_level: AtomicUsize,
    promotion_lock: Mutex<()>,
    // Immutable params
    dim: usize,
    vec_stride_floats: usize,
    heuristic_dim: usize,
    m: usize,
    ef_construction: usize,
    l0_m: usize,
    metric_type: MetricType,
}

// SAFETY: SharedGraph is safe to share across threads.
// - `vectors`, `keys`, `levels` are read-only after construction.
// - `l0_neighbors` uses AtomicU32 for concurrent access.
// - `l0_locks` and upper level `locks` use parking_lot::Mutex for backlink writes.
// - `entry_point` and `max_level` use atomics.
unsafe impl Sync for SharedGraph {}

impl SharedGraph {
    #[inline]
    fn distance(&self, a: &[f32], b: &[f32]) -> f32 {
        match self.metric_type {
            MetricType::InnerProduct => -simd::ip_f32(a, b),
            MetricType::Cosine => 1.0 - simd::ip_f32(a, b),
            MetricType::MipsL2 => simd::mips_l2_f32(a, b),
            MetricType::L2 | MetricType::Undefined | MetricType::Hamming => simd::l2_f32(a, b),
        }
    }

    #[inline]
    fn heuristic_distance(&self, a: &[f32], b: &[f32]) -> f32 {
        let d = self.heuristic_dim;
        if d == self.dim {
            self.distance(a, b)
        } else {
            self.distance(&a[..d], &b[..d])
        }
    }

    #[inline]
    fn vec_slice(&self, node_id: u32) -> &[f32] {
        let start = (node_id as usize) * self.vec_stride_floats;
        &self.vectors[start..start + self.dim]
    }

    /// Raw pointer to the start of a node's vector data, for prefetching.
    #[inline]
    fn vec_ptr(&self, node_id: u32) -> *const u8 {
        let start = (node_id as usize) * self.vec_stride_floats;
        unsafe { (self.vectors.as_ptr() as *const u8).add(start * std::mem::size_of::<f32>()) }
    }

    fn node_count(&self) -> usize {
        self.keys.len()
    }

    #[inline]
    fn is_ready(&self, node: u32) -> bool {
        self.ready
            .get(node as usize)
            .is_some_and(|ready| ready.load(Ordering::Acquire))
    }

    /// Read L0 neighbors for a node (relaxed atomic loads — may see partial updates from
    /// concurrent writers, but each individual u32 is always valid).
    fn read_l0_neighbors(&self, node: u32, buf: &mut Vec<u32>) {
        buf.clear();
        let start = (node as usize) * self.l0_m;
        for i in 0..self.l0_m {
            let v = self.l0_neighbors[start + i].load(Ordering::Relaxed);
            if v != u32::MAX && self.is_ready(v) {
                buf.push(v);
            }
        }
    }

    /// Read upper-level neighbors for a node.
    fn read_upper_neighbors(&self, node: u32, level: usize, buf: &mut Vec<u32>) {
        buf.clear();
        let lv_idx = level - 1;
        if lv_idx >= self.upper_neighbors.len() { return; }
        let ul = &self.upper_neighbors[lv_idx];
        let off = ul.offsets.get(node as usize).copied().unwrap_or(u32::MAX);
        if off == u32::MAX { return; }
        let off = off as usize;
        for i in 0..self.m {
            let v = ul.neighbors[off + i].load(Ordering::Relaxed);
            if v != u32::MAX && self.is_ready(v) {
                buf.push(v);
            }
        }
    }

    /// Set neighbors for a newly inserted node (only the inserting thread writes to its own slots).
    fn set_neighbors(&self, node: u32, level: usize, neighbors: &[u32]) {
        if level == 0 {
            let start = (node as usize) * self.l0_m;
            for i in 0..self.l0_m {
                let val = neighbors.get(i).copied().unwrap_or(u32::MAX);
                self.l0_neighbors[start + i].store(val, Ordering::Relaxed);
            }
        } else {
            let lv_idx = level - 1;
            if lv_idx >= self.upper_neighbors.len() { return; }
            let ul = &self.upper_neighbors[lv_idx];
            let off = ul.offsets.get(node as usize).copied().unwrap_or(u32::MAX);
            if off == u32::MAX { return; }
            let off = off as usize;
            for i in 0..self.m {
                let val = neighbors.get(i).copied().unwrap_or(u32::MAX);
                ul.neighbors[off + i].store(val, Ordering::Relaxed);
            }
        }
    }
}

/// Insert a single node into the shared graph (used by both sequential seed and parallel phases).
fn par_insert_node(graph: &SharedGraph, node_id: u32, scratch: &mut BuildScratch) {
    let level = graph.levels[node_id as usize] as usize;
    let query = graph.vec_slice(node_id);
    let m = graph.m;
    let ef = graph.ef_construction;

    let (ep_id, current_max_level) = loop {
        let max_level_before = graph.max_level.load(Ordering::Acquire);
        let ep_id = graph.entry_point.load(Ordering::Acquire);
        let max_level_after = graph.max_level.load(Ordering::Acquire);
        if max_level_before == max_level_after {
            break (ep_id, max_level_after);
        }
    };
    if ep_id == u32::MAX {
        // Should not happen in normal flow (first node handled separately).
        return;
    }

    // Phase 1: Greedy descent from max_level to level+1
    let mut ep = ep_id;
    let mut ep_dist = graph.distance(query, graph.vec_slice(ep));

    let mut nb_buf: Vec<u32> = Vec::with_capacity(m * 2);

    for lv in (level + 1..=current_max_level).rev() {
        let mut changed = true;
        while changed {
            changed = false;
            if lv == 0 {
                graph.read_l0_neighbors(ep, &mut nb_buf);
            } else {
                graph.read_upper_neighbors(ep, lv, &mut nb_buf);
            }
            // Prefetch all valid neighbor vectors before computing distances.
            for &nb in &nb_buf {
                if nb != u32::MAX {
                    unsafe { prefetch_read(graph.vec_ptr(nb)); }
                }
            }
            for &nb in &nb_buf {
                if nb == u32::MAX { continue; }
                let d = graph.distance(query, graph.vec_slice(nb));
                if d < ep_dist {
                    ep_dist = d;
                    ep = nb;
                    changed = true;
                }
            }
        }
    }

    // Phase 2: Beam search + connect at each level from min(level, max_level) down to 0.
    // Defer backlink publication until all levels of the new node are connected so
    // concurrent inserts do not route through a partially constructed node.
    scratch.selected.clear();
    let mut pending_backlinks: Vec<(usize, usize, Vec<u32>)> =
        Vec::with_capacity(level.min(current_max_level) + 1);

    for lv in (0..=level.min(current_max_level)).rev() {
        par_beam_search(graph, query, ep, ef, lv, scratch);

        let next_ep = scratch.out.first().map(|(_, id)| *id);

        // Select best M neighbors using heuristic
        let max_m = if lv == 0 { m * 2 } else { m };
        scratch.selected.clear();
        par_select_neighbors(graph, &scratch.out, max_m, query, &mut scratch.selected);

        // Connect new node to selected neighbors
        graph.set_neighbors(node_id, lv, &scratch.selected);
        pending_backlinks.push((lv, max_m, scratch.selected.clone()));

        if let Some(next_ep) = next_ep {
            ep = next_ep;
        }
    }

    // Publish reverse links only after the new node has all of its levels connected.
    for (lv, max_m, selected) in pending_backlinks.into_iter().rev() {
        for nb in selected {
            if nb == u32::MAX { continue; }
            par_add_backlink(graph, nb, lv, node_id, max_m, scratch);
        }
    }

    graph.ready[node_id as usize].store(true, Ordering::Release);

    if level > current_max_level {
        let _lock = graph.promotion_lock.lock();
        let cur = graph.max_level.load(Ordering::Acquire);
        if level > cur {
            graph.entry_point.store(node_id, Ordering::Release);
            graph.max_level.store(level, Ordering::Release);
        }
    }
}

/// Beam search on the shared graph, writing results into scratch.out (sorted by ascending distance).
fn par_beam_search(
    graph: &SharedGraph,
    query: &[f32],
    entry: u32,
    ef: usize,
    level: usize,
    scratch: &mut BuildScratch,
) {
    let entry_dist = graph.distance(query, graph.vec_slice(entry));
    let count = graph.node_count();

    scratch.visited.reset_for_len(count);
    scratch.candidates.clear();
    scratch.results.clear();
    scratch.candidates.reserve(ef + 8);
    scratch.results.reserve(ef + 8);

    scratch.candidates.push(MinDistNode(entry_dist, entry));
    scratch.results.push(DistNode(entry_dist, entry));
    scratch.visited.insert(entry);

    let mut nb_buf: Vec<u32> = Vec::with_capacity(graph.l0_m);

    while let Some(MinDistNode(dist, node)) = scratch.candidates.pop() {
        if let Some(DistNode(worst, _)) = scratch.results.peek() {
            if dist > *worst && scratch.results.len() >= ef {
                break;
            }
        }

        if level == 0 {
            graph.read_l0_neighbors(node, &mut nb_buf);
        } else {
            graph.read_upper_neighbors(node, level, &mut nb_buf);
        }

        // Phase 1: filter unvisited neighbors and issue prefetches.
        scratch.unvisited.clear();
        for &nb in &nb_buf {
            if nb != u32::MAX && scratch.visited.insert_if_absent(nb) {
                scratch.unvisited.push(nb);
                unsafe { prefetch_read(graph.vec_ptr(nb)); }
            }
        }

        // Phase 2: compute distances (data should now be in cache).
        for &nb in &scratch.unvisited {
            let nb_dist = graph.distance(query, graph.vec_slice(nb));

            let worst = scratch.results.peek().map(|d| d.0).unwrap_or(f32::INFINITY);
            if nb_dist < worst || scratch.results.len() < ef {
                scratch.candidates.push(MinDistNode(nb_dist, nb));
                scratch.results.push(DistNode(nb_dist, nb));
                if scratch.results.len() > ef {
                    scratch.results.pop();
                }
            }
        }
    }

    scratch.out.clear();
    scratch.out.reserve(scratch.results.len());
    while let Some(d) = scratch.results.pop() {
        scratch.out.push((d.0, d.1));
    }
    scratch.out.sort_unstable_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));
}

/// Select neighbors using the HNSW heuristic (diversification), reading from shared graph.
fn par_select_neighbors(
    graph: &SharedGraph,
    candidates: &[(f32, u32)],
    m: usize,
    query: &[f32],
    out: &mut Vec<u32>,
) {
    out.reserve(m);
    if simple_neighbor_select_enabled() {
        for &(_, cand) in candidates.iter() {
            if cand == u32::MAX {
                continue;
            }
            out.push(cand);
            if out.len() >= m { break; }
        }
        return;
    }
    let mut pruned: Vec<u32> = Vec::new();
    for &(_, cand) in candidates.iter() {
        if cand == u32::MAX { continue; }
        let cand_vec = graph.vec_slice(cand);
        let dist_to_query = graph.heuristic_distance(cand_vec, query);

        let mut ok = true;
        for &s in out.iter() {
            let s_vec = graph.vec_slice(s);
            let d = graph.heuristic_distance(cand_vec, s_vec);
            if should_prune_neighbor(d, dist_to_query) {
                ok = false;
                break;
            }
        }
        if ok {
            out.push(cand);
            if out.len() >= m { break; }
        } else {
            pruned.push(cand);
        }
    }
    if keep_pruned_connections_enabled() && out.len() < m {
        for &cand in &pruned {
            out.push(cand);
            if out.len() >= m { break; }
        }
    }
}

/// Add a backlink from `node` to `new_node` at `level`, pruning if full. Holds per-node lock.
fn par_add_backlink(
    graph: &SharedGraph,
    node: u32,
    level: usize,
    new_node: u32,
    max_m: usize,
    scratch: &mut BuildScratch,
) {
    if level == 0 {
        let _lock = graph.l0_locks[node as usize].lock();
        let start = (node as usize) * graph.l0_m;

        // Check if already linked.
        for i in 0..graph.l0_m {
            if graph.l0_neighbors[start + i].load(Ordering::Relaxed) == new_node {
                return;
            }
        }

        // Try to find an empty slot.
        for i in 0..graph.l0_m {
            if graph.l0_neighbors[start + i].load(Ordering::Relaxed) == u32::MAX {
                graph.l0_neighbors[start + i].store(new_node, Ordering::Relaxed);
                return;
            }
        }

        // Slot is full — prune using heuristic.
        let node_vec = graph.vec_slice(node);
        scratch.backlink_scored.clear();
        scratch.backlink_scored.reserve(max_m + 1);

        // Prefetch neighbor vectors before scoring.
        for i in 0..graph.l0_m.min(max_m) {
            let nb = graph.l0_neighbors[start + i].load(Ordering::Relaxed);
            if nb != u32::MAX {
                unsafe { prefetch_read(graph.vec_ptr(nb)); }
            }
        }
        for i in 0..graph.l0_m.min(max_m) {
            let nb = graph.l0_neighbors[start + i].load(Ordering::Relaxed);
            if nb == u32::MAX { continue; }
            let d = graph.heuristic_distance(node_vec, graph.vec_slice(nb));
            scratch.backlink_scored.push((d, nb));
        }
        let d_new = graph.heuristic_distance(node_vec, graph.vec_slice(new_node));

        scratch.backlink_selected.clear();
        if qdrant_backlink_heuristic_enabled() {
            select_backlink_preserving_existing_order(
                &scratch.backlink_scored,
                (d_new, new_node),
                max_m,
                &mut scratch.backlink_selected,
                &mut scratch.backlink_selected_is_new,
                |a, b| graph.heuristic_distance(graph.vec_slice(a), graph.vec_slice(b)),
            );
        } else {
            scratch.backlink_scored.push((d_new, new_node));
            scratch.backlink_scored
                .sort_unstable_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));

            par_select_neighbors_precomputed(
                graph,
                &scratch.backlink_scored,
                max_m,
                &mut scratch.backlink_selected,
            );
        }

        // Write back.
        for i in 0..graph.l0_m {
            let val = scratch.backlink_selected.get(i).copied().unwrap_or(u32::MAX);
            graph.l0_neighbors[start + i].store(val, Ordering::Relaxed);
        }
    } else {
        let lv_idx = level - 1;
        if lv_idx >= graph.upper_neighbors.len() { return; }
        let ul = &graph.upper_neighbors[lv_idx];
        let off = ul.offsets.get(node as usize).copied().unwrap_or(u32::MAX);
        if off == u32::MAX { return; }
        let off = off as usize;

        let _lock = ul.locks[node as usize].lock();

        // Check duplicate.
        for i in 0..graph.m {
            if ul.neighbors[off + i].load(Ordering::Relaxed) == new_node {
                return;
            }
        }

        // Try empty slot.
        for i in 0..graph.m {
            if ul.neighbors[off + i].load(Ordering::Relaxed) == u32::MAX {
                ul.neighbors[off + i].store(new_node, Ordering::Relaxed);
                return;
            }
        }

        // Full — prune.
        let node_vec = graph.vec_slice(node);
        scratch.backlink_scored.clear();
        scratch.backlink_scored.reserve(graph.m + 1);

        // Prefetch neighbor vectors before scoring.
        for i in 0..graph.m {
            let nb = ul.neighbors[off + i].load(Ordering::Relaxed);
            if nb != u32::MAX {
                unsafe { prefetch_read(graph.vec_ptr(nb)); }
            }
        }
        for i in 0..graph.m {
            let nb = ul.neighbors[off + i].load(Ordering::Relaxed);
            if nb == u32::MAX { continue; }
            let d = graph.heuristic_distance(node_vec, graph.vec_slice(nb));
            scratch.backlink_scored.push((d, nb));
        }
        let d_new = graph.heuristic_distance(node_vec, graph.vec_slice(new_node));

        scratch.backlink_selected.clear();
        if qdrant_backlink_heuristic_enabled() {
            select_backlink_preserving_existing_order(
                &scratch.backlink_scored,
                (d_new, new_node),
                graph.m,
                &mut scratch.backlink_selected,
                &mut scratch.backlink_selected_is_new,
                |a, b| graph.heuristic_distance(graph.vec_slice(a), graph.vec_slice(b)),
            );
        } else {
            scratch.backlink_scored.push((d_new, new_node));
            scratch.backlink_scored
                .sort_unstable_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));

            par_select_neighbors_precomputed(graph, &scratch.backlink_scored, graph.m, &mut scratch.backlink_selected);
        }

        for i in 0..graph.m {
            let val = scratch.backlink_selected.get(i).copied().unwrap_or(u32::MAX);
            ul.neighbors[off + i].store(val, Ordering::Relaxed);
        }
    }
}

/// Heuristic neighbor selection for backlink pruning (parallel variant).
fn par_select_neighbors_precomputed(
    graph: &SharedGraph,
    candidates: &[(f32, u32)],
    m: usize,
    out: &mut Vec<u32>,
) {
    out.reserve(m);
    if simple_neighbor_select_enabled() {
        for &(_, cand) in candidates.iter() {
            if cand == u32::MAX { continue; }
            out.push(cand);
            if out.len() >= m { break; }
        }
        return;
    }
    let mut pruned: Vec<usize> = Vec::new();
    for (idx, &(dist_to_query, cand)) in candidates.iter().enumerate() {
        if cand == u32::MAX { continue; }
        let cand_vec = graph.vec_slice(cand);
        let mut ok = true;
        for &s in out.iter() {
            let s_vec = graph.vec_slice(s);
            let d = graph.heuristic_distance(cand_vec, s_vec);
            if should_prune_neighbor(d, dist_to_query) {
                ok = false;
                break;
            }
        }
        if ok {
            out.push(cand);
            if out.len() >= m { break; }
        } else {
            pruned.push(idx);
        }
    }
    if keep_pruned_connections_enabled() && out.len() < m {
        for &idx in &pruned {
            let (_, cand) = candidates[idx];
            if cand == u32::MAX {
                continue;
            }
            out.push(cand);
            if out.len() >= m { break; }
        }
    }
}

#[inline]
fn align32(bytes: usize) -> usize {
    (bytes + 31) & !31usize
}

#[inline]
fn aligned_vector_stride_bytes(raw_bytes: usize) -> usize {
    let mut stride = align32(raw_bytes);
    if stride.is_multiple_of(1024) {
        stride = align32(stride + 1);
    }
    stride
}

#[inline]
fn aligned_vector_stride_floats(dim: usize) -> usize {
    let raw_bytes = dim * 4;
    let stride_bytes = aligned_vector_stride_bytes(raw_bytes);
    stride_bytes / 4
}

/// Candidate selection for backlink pruning.
///
/// `candidates` must be sorted by ascending precomputed distance-to-query,
/// which is stored in `candidates[i].0` (computed using `heuristic_dim`).
fn select_neighbors_precomputed_into(
    metric_type: MetricType,
    vectors: &[f32],
    vec_stride_floats: usize,
    dim: usize,
    heuristic_dim: usize,
    candidates: &[(f32, u32)],
    m: usize,
    out: &mut Vec<u32>,
) {
    #[inline]
    fn distance(metric_type: MetricType, a: &[f32], b: &[f32]) -> f32 {
        match metric_type {
            MetricType::InnerProduct => -simd::ip_f32(a, b),
            // Builder-time cosine uses normalized vectors + inner product.
            MetricType::Cosine => 1.0 - simd::ip_f32(a, b),
            MetricType::MipsL2 => simd::mips_l2_f32(a, b),
            MetricType::L2 | MetricType::Undefined | MetricType::Hamming => simd::l2_f32(a, b),
        }
    }

    #[inline]
    fn vec_slice(vectors: &[f32], vec_stride_floats: usize, dim: usize, node_id: u32) -> &[f32] {
        let start = (node_id as usize) * vec_stride_floats;
        &vectors[start..start + dim]
    }

    #[inline]
    fn heuristic_distance(
        metric_type: MetricType,
        heuristic_dim: usize,
        dim: usize,
        a: &[f32],
        b: &[f32],
    ) -> f32 {
        if heuristic_dim >= dim {
            distance(metric_type, a, b)
        } else {
            distance(metric_type, &a[..heuristic_dim], &b[..heuristic_dim])
        }
    }

    out.reserve(m);
    if simple_neighbor_select_enabled() {
        for &(_, cand) in candidates.iter() {
            if cand == u32::MAX {
                continue;
            }
            out.push(cand);
            if out.len() >= m {
                break;
            }
        }
        return;
    }
    // Track pruned candidates (by index into `candidates`) for keepPrunedConnections backfill.
    let mut pruned: Vec<usize> = Vec::new();
    for (idx, &(dist_to_query, cand)) in candidates.iter().enumerate() {
        if cand == u32::MAX {
            continue;
        }
        let cand_vec = vec_slice(vectors, vec_stride_floats, dim, cand);
        let mut ok = true;
        for &s in out.iter() {
            let s_vec = vec_slice(vectors, vec_stride_floats, dim, s);
            let d = heuristic_distance(metric_type, heuristic_dim, dim, cand_vec, s_vec);
            if should_prune_neighbor(d, dist_to_query) {
                ok = false;
                break;
            }
        }
        if ok {
            out.push(cand);
            if out.len() >= m {
                break;
            }
        } else {
            pruned.push(idx);
        }
    }
    // keepPrunedConnections: backfill with closest pruned candidates when
    // the heuristic didn't fill all M slots (common in high dimensions).
    // Candidates are already sorted by ascending distance, so pruned indices
    // are in distance order — just take them in order.
    if keep_pruned_connections_enabled() && out.len() < m {
        for &idx in &pruned {
            let (_, cand) = candidates[idx];
            if cand != u32::MAX {
                out.push(cand);
                if out.len() >= m {
                    break;
                }
            }
        }
    }
}

struct UpperLevelIndex {
    node_offsets: Vec<u32>,
    fixed_len: u32,
}

pub struct HnswSearcher {
    keys: SegmentArray<u64>,
    vectors: HnswVectorStorage,
    l0_neighbors: SegmentArray<u32>, // flat: count × (2*m)
    upper_bytes: SegmentBytes,
    upper_index: Vec<UpperLevelIndex>,
    entry_point: u32,
    max_level: usize,
    dim: usize,
    count: usize,
    m: usize,
    metric_type: MetricType,
    cosine_normalized: bool,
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
            cur.read_u32::<LittleEndian>()
                .map_err(|e| Status::io_error(e.to_string()))? as usize
        } else {
            bytes_per_vector(QuantizeType::Undefined, dim)
        };
        let cosine_normalized = if (cur.position() as usize) + 4 <= meta_data.as_slice().len() {
            cur.read_u32::<LittleEndian>()
                .map_err(|e| Status::io_error(e.to_string()))?
                != 0
        } else {
            false
        };

        if quantize != params.quantize {
            return Err(Status::invalid_argument("HNSW quantize mismatch between index and params"));
        }
        if m != params.m {
            return Err(Status::invalid_argument("HNSW m mismatch between index and params"));
        }
        if ef_construction != params.ef_construction {
            return Err(Status::invalid_argument(
                "HNSW ef_construction mismatch between index and params",
            ));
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
            if vec_stride % 4 != 0 {
                return Err(Status::io_error("HNSW f32 vector stride is not 4-byte aligned"));
            }
            let stride_floats = vec_stride / 4;
            let vectors = segment_array_f32(vec_data)?;
            if vectors.len() != count * stride_floats {
                return Err(Status::io_error("HNSW vectors length mismatch (stride)"));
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
        // Load levels (persisted for compatibility; used only for validation).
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
        let upper_index = if storage.exists(SEG_UPPER_INDEX) {
            let idx_data = storage.read_segment(SEG_UPPER_INDEX)?;
            let raw = idx_data.as_slice();
            let mut pos = 0usize;
            let read_u32_at = |raw: &[u8], pos: &mut usize| -> ZResult<u32> {
                if pos.checked_add(4).is_none_or(|end| end > raw.len()) {
                    return Err(Status::io_error("HNSW upper index segment truncated"));
                }
                let v = u32::from_le_bytes(raw[*pos..*pos + 4].try_into().unwrap());
                *pos += 4;
                Ok(v)
            };
            let num_levels = read_u32_at(raw, &mut pos)? as usize;
            let mut out: Vec<UpperLevelIndex> = Vec::with_capacity(num_levels);
            for _ in 0..num_levels {
                let node_count = read_u32_at(raw, &mut pos)? as usize;
                let fixed_len = read_u32_at(raw, &mut pos)?;
                let byte_len = node_count
                    .checked_mul(4)
                    .ok_or_else(|| Status::io_error("HNSW upper index segment overflow"))?;
                let end = pos
                    .checked_add(byte_len)
                    .ok_or_else(|| Status::io_error("HNSW upper index segment overflow"))?;
                if end > raw.len() {
                    return Err(Status::io_error("HNSW upper index segment truncated"));
                }
                let mut offsets = Vec::with_capacity(node_count);
                for chunk in raw[pos..end].chunks_exact(4) {
                    let off = u32::from_le_bytes(chunk.try_into().unwrap());
                    if off != u32::MAX {
                        let end = (off as usize)
                            .checked_add(fixed_len as usize * 4)
                            .ok_or_else(|| Status::io_error("HNSW upper index offset overflow"))?;
                        if end > upper_bytes.as_slice().len() {
                            return Err(Status::io_error("HNSW upper index offset out of bounds"));
                        }
                    }
                    offsets.push(off);
                }
                pos = end;
                out.push(UpperLevelIndex { node_offsets: offsets, fixed_len });
            }
            out
        } else {
            let mut ucur = Cursor::new(upper_bytes.as_slice());
            let num_levels = ucur.read_u32::<LittleEndian>().map_err(|e| Status::io_error(e.to_string()))? as usize;
            let mut out: Vec<UpperLevelIndex> = Vec::with_capacity(num_levels);
            for _ in 0..num_levels {
                let node_count = ucur.read_u32::<LittleEndian>().map_err(|e| Status::io_error(e.to_string()))? as usize;
                let mut offsets: Vec<u32> = Vec::with_capacity(node_count);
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
                    offsets.push(if nb_count == 0 { u32::MAX } else { start as u32 });
                    ucur.set_position(end as u64);
                }
                out.push(UpperLevelIndex { node_offsets: offsets, fixed_len: m as u32 });
            }
            out
        };

        Ok(HnswSearcher {
            keys,
            vectors,
            l0_neighbors,
            upper_bytes,
            upper_index,
            entry_point: ep,
            max_level,
            dim,
            count,
            m,
            metric_type: params.metric,
            cosine_normalized,
            vec_stride,
            // default ef_search is 300 (independent of ef_construction).
            default_ef: 300,
            bruteforce_threshold: 100,
        })
    }

    #[inline]
    fn distance(&self, a: &[f32], b: &[f32]) -> f32 {
        match self.metric_type {
            MetricType::InnerProduct => -simd::ip_f32(a, b),
            MetricType::Cosine => {
                if self.cosine_normalized {
                    1.0 - simd::ip_f32(a, b)
                } else {
                    simd::cosine_f32(a, b)
                }
            }
            MetricType::MipsL2 => simd::mips_l2_f32(a, b),
            MetricType::L2 | MetricType::Undefined | MetricType::Hamming => simd::l2_f32(a, b),
        }
    }

    #[inline]
    fn distance_to_with_query_sq_norm(&self, query: &[f32], query_sq_norm: f32, node: u32) -> f32 {
        match &self.vectors {
            HnswVectorStorage::F32(vectors) => {
                let stride_floats = self.vec_stride / 4;
                let start = node as usize * stride_floats;
                self.distance(query, &vectors.as_slice()[start..start + self.dim])
            }
            HnswVectorStorage::Quantized { bytes, quantize, stride } => {
                let off = (node as usize) * (*stride);
                distance_to_quantized_with_query_sq_norm(
                    self.metric_type,
                    query,
                    query_sq_norm,
                    &bytes.as_slice()[off..off + *stride],
                    self.dim,
                    *quantize,
                )
            }
        }
    }

    #[inline]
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
        let Some(&off) = self.upper_index[lv_idx].node_offsets.get(node as usize) else {
            return &[];
        };
        if off == u32::MAX {
            return &[];
        }
        let off = off as usize;
        let len = self.upper_index[lv_idx].fixed_len as usize;
        let byte_len = len * 4;
        let bytes = self.upper_bytes.as_slice();
        if off + byte_len > bytes.len() {
            return &[];
        }
        let ptr = unsafe { bytes.as_ptr().add(off) };
        if !(ptr as usize).is_multiple_of(std::mem::align_of::<u32>()) {
            return &[];
        }
        unsafe { std::slice::from_raw_parts(ptr as *const u32, len) }
    }

    fn beam_search_into(
        &self,
        query: &[f32],
        query_sq_norm: f32,
        entry: u32,
        ef: usize,
        scratch: &mut SearchScratch,
    ) {
        scratch.entry_seeds.clear();
        scratch.entry_seeds.push(entry);
        self.beam_search_seeded_into(query, query_sq_norm, ef, scratch);
    }

    fn beam_search_seeded_into(
        &self,
        query: &[f32],
        query_sq_norm: f32,
        ef: usize,
        scratch: &mut SearchScratch,
    ) {
        let seed_count = scratch.entry_seeds.len();
        VISITED_LIST.with(|visited_cell| {
            let mut visited = visited_cell.borrow_mut();
            visited.reset_for_len(self.count);

            scratch.reset(ef);

            for i in 0..seed_count {
                let entry = scratch.entry_seeds[i];
                if !visited.insert_if_absent(entry) {
                    continue;
                }
                let entry_dist = self.distance_to_with_query_sq_norm(query, query_sq_norm, entry);
                scratch.candidates.push(MinDistNode(entry_dist, entry));
                scratch.results.push(DistNode(entry_dist, entry));
            }

            while let Some(MinDistNode(dist, node)) = scratch.candidates.pop() {
                // Search-time beam search only traverses level 0. Read the L0
                // neighbor slice directly instead of going through the generic
                // get_neighbors path used by upper-layer greedy descent.
                let l0_m = self.m * 2;
                let nb_start = node as usize * l0_m;
                let nb_ptr = unsafe {
                    self.l0_neighbors.as_slice().as_ptr().add(nb_start) as *const u8
                };
                unsafe {
                    prefetch_read(nb_ptr);
                    prefetch_read(nb_ptr.add(64));
                    prefetch_read(nb_ptr.add(128));
                }

                let worst = scratch.results.peek().map(|d| d.0).unwrap_or(f32::INFINITY);
                if dist > worst && scratch.results.len() >= ef {
                    break;
                }

                let neighbors = &self.l0_neighbors.as_slice()[nb_start..nb_start + l0_m];

                // Phase 1: filter unvisited neighbors and prefetch their vectors.
                scratch.unvisited.clear();
                for &nb in neighbors {
                    if nb != u32::MAX && visited.insert_if_absent(nb) {
                        scratch.unvisited.push(nb);
                    }
                }

                let n_unvisited = scratch.unvisited.len();
                if n_unvisited == 0 {
                    continue;
                }

                // Phase 2: compute distances via scatter-batch (F32) or one-at-a-time (Quantized).
                match &self.vectors {
                    HnswVectorStorage::F32(ref vectors) => {
                        let stride_floats = self.vec_stride / 4;
                        let base_ptr = vectors.as_slice().as_ptr();

                        // Gather pointers and prefetch.
                        scratch.ptr_buf.clear();
                        for &nb in &scratch.unvisited {
                            let ptr = unsafe { base_ptr.add(nb as usize * stride_floats) };
                            scratch.ptr_buf.push(ptr);
                            unsafe {
                                prefetch_read(ptr as *const u8);
                                prefetch_read((ptr as *const u8).add(64));
                                prefetch_read((ptr as *const u8).add(128));
                                prefetch_read((ptr as *const u8).add(256));
                            }
                        }

                        // Batch distance computation.
                        scratch.dist_buf.resize(n_unvisited, 0.0);
                        match self.metric_type {
                            MetricType::L2 | MetricType::Undefined | MetricType::Hamming => {
                                unsafe {
                                    simd::l2_scatter_f32(
                                        &scratch.ptr_buf, query, self.dim, &mut scratch.dist_buf,
                                    );
                                }
                            }
                            MetricType::InnerProduct => {
                                unsafe {
                                    simd::ip_scatter_f32(
                                        &scratch.ptr_buf, query, self.dim, &mut scratch.dist_buf,
                                    );
                                }
                                // Negate for min-heap (smaller = better for IP).
                                for d in scratch.dist_buf.iter_mut().take(n_unvisited) {
                                    *d = -*d;
                                }
                            }
                            MetricType::Cosine if self.cosine_normalized => {
                                unsafe {
                                    simd::ip_scatter_f32(
                                        &scratch.ptr_buf, query, self.dim, &mut scratch.dist_buf,
                                    );
                                }
                                for d in scratch.dist_buf.iter_mut().take(n_unvisited) {
                                    *d = 1.0 - *d;
                                }
                            }
                            // MipsL2 and unnormalized Cosine: fall back to per-vector.
                            _ => {
                                for (i, &nb) in scratch.unvisited.iter().enumerate() {
                                    scratch.dist_buf[i] =
                                        self.distance_to_with_query_sq_norm(query, query_sq_norm, nb);
                                }
                            }
                        }

                        // Insert results (worst distance cached across loop to avoid
                        // repeated heap peeks — saves thousands of pointer chases per search).
                        let mut worst = scratch.results.peek().map(|d| d.0).unwrap_or(f32::INFINITY);
                        for i in 0..n_unvisited {
                            let nb = scratch.unvisited[i];
                            let nb_dist = scratch.dist_buf[i];
                            if scratch.results.len() < ef {
                                scratch.candidates.push(MinDistNode(nb_dist, nb));
                                scratch.results.push(DistNode(nb_dist, nb));
                                if scratch.results.len() == ef {
                                    worst = scratch.results.peek().map(|d| d.0).unwrap_or(f32::INFINITY);
                                }
                            } else if nb_dist < worst {
                                scratch.candidates.push(MinDistNode(nb_dist, nb));
                                if let Some(mut top) = scratch.results.peek_mut() {
                                    *top = DistNode(nb_dist, nb);
                                }
                                worst = scratch.results.peek().map(|d| d.0).unwrap_or(f32::INFINITY);
                            }
                        }
                    }
                    HnswVectorStorage::Quantized { bytes, stride, .. } => {
                        // Quantized: prefetch + one-at-a-time (no scatter batch for quantized).
                        let base_ptr = bytes.as_slice().as_ptr();
                        for &nb in &scratch.unvisited {
                            let ptr = unsafe { base_ptr.add(nb as usize * *stride) };
                            unsafe {
                                prefetch_read(ptr);
                                prefetch_read(ptr.add(64));
                            }
                        }
                        let mut worst = scratch.results.peek().map(|d| d.0).unwrap_or(f32::INFINITY);
                        for &nb in &scratch.unvisited {
                            let nb_dist = self.distance_to_with_query_sq_norm(query, query_sq_norm, nb);
                            if scratch.results.len() < ef {
                                scratch.candidates.push(MinDistNode(nb_dist, nb));
                                scratch.results.push(DistNode(nb_dist, nb));
                                if scratch.results.len() == ef {
                                    worst = scratch.results.peek().map(|d| d.0).unwrap_or(f32::INFINITY);
                                }
                            } else if nb_dist < worst {
                                scratch.candidates.push(MinDistNode(nb_dist, nb));
                                if let Some(mut top) = scratch.results.peek_mut() {
                                    *top = DistNode(nb_dist, nb);
                                }
                                worst = scratch.results.peek().map(|d| d.0).unwrap_or(f32::INFINITY);
                            }
                        }
                    }
                }

                // Cross-iteration prefetch: warm up the next candidate's neighbor
                // list so it's in cache when we read it at the top of the next
                // iteration.  Issued here (after results insertion) to maximise the
                // time window between the prefetch and the actual read.
                if let Some(&MinDistNode(_, next_node)) = scratch.candidates.peek() {
                    let nb_ptr = unsafe {
                        self.l0_neighbors.as_slice().as_ptr()
                            .add(next_node as usize * l0_m) as *const u8
                    };
                    unsafe {
                        prefetch_read(nb_ptr);
                        prefetch_read(nb_ptr.add(64));
                        prefetch_read(nb_ptr.add(128));
                    }
                }
            }

            scratch.out.clear();
            scratch.out.reserve(scratch.results.len());
            while let Some(d) = scratch.results.pop() {
                scratch.out.push((d.0, d.1));
            }
            // Heap pop gives largest-first; reverse to get smallest-first.
            scratch.out.reverse();
        })
    }

    fn beam_search_layer_into(
        &self,
        query: &[f32],
        query_sq_norm: f32,
        entry: u32,
        ef: usize,
        level: usize,
        scratch: &mut SearchScratch,
    ) {
        let entry_dist = self.distance_to_with_query_sq_norm(query, query_sq_norm, entry);

        VISITED_LIST.with(|visited_cell| {
            let mut visited = visited_cell.borrow_mut();
            visited.reset_for_len(self.count);
            scratch.reset(ef);

            scratch.candidates.push(MinDistNode(entry_dist, entry));
            scratch.results.push(DistNode(entry_dist, entry));
            visited.insert(entry);

            while let Some(MinDistNode(dist, node)) = scratch.candidates.pop() {
                let worst = scratch.results.peek().map(|d| d.0).unwrap_or(f32::INFINITY);
                if dist > worst && scratch.results.len() >= ef {
                    break;
                }

                let neighbors = self.get_neighbors(node, level);
                for &nb in neighbors {
                    if nb == u32::MAX || !visited.insert_if_absent(nb) {
                        continue;
                    }
                    let nb_dist = self.distance_to_with_query_sq_norm(query, query_sq_norm, nb);
                    let worst = scratch.results.peek().map(|d| d.0).unwrap_or(f32::INFINITY);
                    if scratch.results.len() < ef {
                        scratch.candidates.push(MinDistNode(nb_dist, nb));
                        scratch.results.push(DistNode(nb_dist, nb));
                    } else if nb_dist < worst {
                        scratch.candidates.push(MinDistNode(nb_dist, nb));
                        if let Some(mut top) = scratch.results.peek_mut() {
                            *top = DistNode(nb_dist, nb);
                        }
                    }
                }
            }

            scratch.out.clear();
            scratch.out.reserve(scratch.results.len());
            while let Some(d) = scratch.results.pop() {
                scratch.out.push((d.0, d.1));
            }
            scratch.out.reverse();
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
        let mut result = Vec::new();
        HNSW_SEARCH_SCRATCH.with(|scratch_cell| -> ZResult<()> {
            let mut scratch = scratch_cell.borrow_mut();
            let mut run = |q: &[f32], scratch: &mut SearchScratch| -> ZResult<()> {
                let q2 = if matches!(&self.vectors, HnswVectorStorage::Quantized { .. })
                    && matches!(self.metric_type, MetricType::Cosine | MetricType::MipsL2)
                {
                    q.iter().take(self.dim).map(|v| v * v).sum::<f32>()
                } else {
                    0.0
                };
                let mut ep = self.entry_point;
                let mut ep_dist = self.distance_to_with_query_sq_norm(q, q2, ep);

                // Greedy descent to level 1
                if let Some(upper_ef) = upper_layer_beam_width() {
                    for lv in (1..=self.max_level).rev() {
                        self.beam_search_layer_into(q, q2, ep, upper_ef, lv, scratch);
                        if let Some(&(_, node)) = scratch.out.first() {
                            ep = node;
                        }
                    }
                } else {
                    for lv in (1..=self.max_level).rev() {
                        let mut changed = true;
                        while changed {
                            changed = false;
                            let neighbors = self.get_neighbors(ep, lv);
                            // Prefetch vector data for all neighbors before computing distances.
                            if let HnswVectorStorage::F32(ref vectors) = self.vectors {
                                let stride_floats = self.vec_stride / 4;
                                let base = vectors.as_slice().as_ptr();
                                for &nb in neighbors {
                                    if nb != u32::MAX {
                                        let ptr = unsafe { base.add(nb as usize * stride_floats) };
                                        unsafe {
                                            prefetch_read(ptr as *const u8);
                                            prefetch_read((ptr as *const u8).add(64));
                                        }
                                    }
                                }
                            }
                            for &nb in neighbors {
                                if nb == u32::MAX { continue; }
                                let d = self.distance_to_with_query_sq_norm(q, q2, nb);
                                if d < ep_dist {
                                    ep_dist = d;
                                    ep = nb;
                                    changed = true;
                                }
                            }
                        }
                    }
                }

                // Beam search at level 0. Seed L0 with several best level-1
                // routing points without changing the level-0 ef width.
                let l0_seeds = l0_seed_count().min(ef);
                if l0_seeds > 1 && self.max_level >= 1 {
                    self.beam_search_layer_into(q, q2, ep, l0_seeds, 1, scratch);
                    scratch.entry_seeds.clear();
                    for &(_, node) in scratch.out.iter().take(l0_seeds) {
                        if !scratch.entry_seeds.contains(&node) {
                            scratch.entry_seeds.push(node);
                        }
                    }
                    if scratch.entry_seeds.is_empty() {
                        scratch.entry_seeds.push(ep);
                    }
                    self.beam_search_seeded_into(q, q2, ef, scratch);
                } else {
                    self.beam_search_into(q, q2, ep, ef, scratch);
                }
                if let Some(filter) = filter {
                    for (dist, node) in scratch.out.iter().copied() {
                        let key = self.keys.as_slice()[node as usize];
                        if doc_filter_allows(Some(filter), key)? {
                            scratch.topk_heap.push(dist, key);
                        }
                    }
                } else {
                    result.clear();
                    result.reserve(topk);
                    for &(dist, node) in scratch.out.iter().take(topk) {
                        let key = self.keys.as_slice()[node as usize];
                        result.push((key, dist));
                    }
                }
                Ok(())
            };

            if filter.is_some() {
                scratch.topk_heap.reset(topk);
            }

            if self.metric_type == MetricType::Cosine && self.cosine_normalized {
                HNSW_QUERY_BUF.with(|buf_cell| {
                    let mut buf = buf_cell.borrow_mut();
                    buf.clear();
                    buf.extend_from_slice(&query[..self.dim]);
                    normalize_l2(&mut buf);
                    run(&buf, &mut scratch)
                })?;
            } else {
                run(query, &mut scratch)?;
            }
            if filter.is_some() {
                result = scratch.topk_heap.drain_sorted();
            }
            Ok(())
        })?;

        Ok(result)
    }

    pub fn len(&self) -> usize {
        self.count
    }

    pub fn is_empty(&self) -> bool {
        self.count == 0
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
        let mut builder = HnswBuilder::new(dim, params.clone());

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
        let mut builder = HnswBuilder::new(dim, params.clone());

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
        let mut builder = HnswBuilder::new(dim, params);

        for i in 0..256u64 {
            let mut v = vec![0.0f32; dim];
            v[(i as usize) % dim] = 1.0;
            builder.add(i, &v).unwrap();
        }

        let node_count = builder.keys.len();
        let levels = &builder.levels;
        let upper = &builder.upper_neighbors;

        for level_nodes in upper.iter() {
            assert_eq!(
                level_nodes.offsets.len(),
                node_count,
                "each upper level must have one slot per node id",
            );
        }

        for (node_id, &node_level) in levels.iter().enumerate().take(node_count) {
            let node_level = node_level as usize;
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

    #[test]
    fn test_build_parallel_basic() {
        let params = HnswIndexParams::new(MetricType::L2);
        let dim = 4;
        let keys: Vec<u64> = vec![1, 2, 3, 4, 5];
        let vectors: Vec<f32> = vec![
            1.0, 0.0, 0.0, 0.0,
            0.0, 1.0, 0.0, 0.0,
            0.0, 0.0, 1.0, 0.0,
            0.0, 0.0, 0.0, 1.0,
            0.5, 0.5, 0.0, 0.0,
        ];

        let builder = HnswBuilder::build_parallel(&keys, &vectors, dim, params.clone(), 2).unwrap();

        let mut storage = MemoryStorage::new();
        builder.dump(&mut storage).unwrap();

        let searcher = HnswSearcher::load(&storage, &params).unwrap();
        let results = searcher.search(&[1.0, 0.0, 0.0, 0.0], 2, 10, None).unwrap();

        assert!(!results.is_empty());
        assert_eq!(results[0].0, 1);
    }

    #[test]
    fn test_build_parallel_self_recall() {
        // Build 1K vectors and verify 100% recall@1 (each vector finds itself).
        let dim: usize = 128;
        let n: usize = 1000;
        let params = HnswIndexParams::new(MetricType::L2);
        let keys: Vec<u64> = (0..n as u64).collect();
        let mut rng = rand::thread_rng();
        let vectors: Vec<f32> = (0..n * dim).map(|_| rng.gen::<f32>()).collect();

        let builder = HnswBuilder::build_parallel(&keys, &vectors, dim, params.clone(), 4).unwrap();

        let mut storage = MemoryStorage::new();
        builder.dump(&mut storage).unwrap();

        let searcher = HnswSearcher::load(&storage, &params).unwrap();

        let mut miss = 0;
        for i in 0..n {
            let query = &vectors[i * dim..(i + 1) * dim];
            let results = searcher.search(query, 1, 100, None).unwrap();
            if results.is_empty() || results[0].0 != i as u64 {
                miss += 1;
            }
        }
        assert_eq!(miss, 0, "parallel build should have 100% recall@1 for self-lookup");
    }

    #[test]
    fn test_build_parallel_edge_cases() {
        let params = HnswIndexParams::new(MetricType::L2);
        let dim = 4;

        // N=0
        let builder = HnswBuilder::build_parallel(&[], &[], dim, params.clone(), 4).unwrap();
        assert_eq!(builder.keys.len(), 0);

        // N=1
        let builder = HnswBuilder::build_parallel(&[1], &[1.0, 0.0, 0.0, 0.0], dim, params.clone(), 4).unwrap();
        assert_eq!(builder.keys.len(), 1);

        // N=2
        let builder = HnswBuilder::build_parallel(
            &[1, 2], &[1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0], dim, params.clone(), 4,
        ).unwrap();
        assert_eq!(builder.keys.len(), 2);

        // concurrency > N
        let builder = HnswBuilder::build_parallel(
            &[1, 2, 3],
            &[1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0],
            dim, params.clone(), 100,
        ).unwrap();
        assert_eq!(builder.keys.len(), 3);
    }

    #[test]
    fn test_build_parallel_sequential_fallback() {
        // concurrency=1 should use sequential fallback and produce valid results.
        let params = HnswIndexParams::new(MetricType::L2);
        let dim = 4;
        let keys: Vec<u64> = vec![1, 2, 3, 4, 5];
        let vectors: Vec<f32> = vec![
            1.0, 0.0, 0.0, 0.0,
            0.0, 1.0, 0.0, 0.0,
            0.0, 0.0, 1.0, 0.0,
            0.0, 0.0, 0.0, 1.0,
            0.5, 0.5, 0.0, 0.0,
        ];

        let builder = HnswBuilder::build_parallel(&keys, &vectors, dim, params.clone(), 1).unwrap();

        let mut storage = MemoryStorage::new();
        builder.dump(&mut storage).unwrap();

        let searcher = HnswSearcher::load(&storage, &params).unwrap();
        let results = searcher.search(&[1.0, 0.0, 0.0, 0.0], 2, 10, None).unwrap();

        assert!(!results.is_empty());
        assert_eq!(results[0].0, 1);
    }

    #[test]
    fn test_build_parallel_cosine() {
        let params = HnswIndexParams::new(MetricType::Cosine);
        let dim = 4;
        let keys: Vec<u64> = vec![1, 2, 3, 4, 5];
        let vectors: Vec<f32> = vec![
            1.0, 0.0, 0.0, 0.0,
            0.0, 1.0, 0.0, 0.0,
            0.0, 0.0, 1.0, 0.0,
            0.0, 0.0, 0.0, 1.0,
            0.5, 0.5, 0.0, 0.0,
        ];

        let builder = HnswBuilder::build_parallel(&keys, &vectors, dim, params.clone(), 2).unwrap();

        let mut storage = MemoryStorage::new();
        builder.dump(&mut storage).unwrap();

        let searcher = HnswSearcher::load(&storage, &params).unwrap();
        let results = searcher.search(&[1.0, 0.0, 0.0, 0.0], 2, 10, None).unwrap();

        assert!(!results.is_empty());
        assert_eq!(results[0].0, 1);
    }

    #[test]
    fn test_build_parallel_inner_product() {
        let params = HnswIndexParams::new(MetricType::InnerProduct);
        let dim = 4;
        let keys: Vec<u64> = vec![1, 2, 3, 4, 5];
        let vectors: Vec<f32> = vec![
            1.0, 0.0, 0.0, 0.0,
            0.0, 1.0, 0.0, 0.0,
            0.0, 0.0, 1.0, 0.0,
            0.0, 0.0, 0.0, 1.0,
            0.5, 0.5, 0.0, 0.0,
        ];

        let builder = HnswBuilder::build_parallel(&keys, &vectors, dim, params.clone(), 2).unwrap();

        let mut storage = MemoryStorage::new();
        builder.dump(&mut storage).unwrap();

        let searcher = HnswSearcher::load(&storage, &params).unwrap();
        let results = searcher.search(&[1.0, 0.0, 0.0, 0.0], 2, 10, None).unwrap();

        assert!(!results.is_empty());
        assert_eq!(results[0].0, 1);
    }
}
