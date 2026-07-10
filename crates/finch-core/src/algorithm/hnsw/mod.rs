//! HNSW (Hierarchical Navigable Small World) dense vector index

use super::flat::{
    segment_array_f32, segment_array_u32, segment_array_u64, SegmentArray, SegmentBytes,
    StorageReader, StorageWriter,
};
use super::{doc_filter_allows, DocFilter, TopkHeap};
use crate::metric::normalize_l2;
use crate::quantizer::{
    bytes_per_vector, distance_to_quantized_with_query_sq_norm, quantize_append,
    quantize_type_from_u32,
};
use crate::simd;
use byteorder::{LittleEndian, ReadBytesExt, WriteBytesExt};
use finch_types::{HnswIndexParams, MetricType, QuantizeType, Status, ZResult};
use parking_lot::Mutex;
use rand::Rng;
use rayon::prelude::*;
use std::cell::RefCell;
use std::collections::BinaryHeap;
use std::io::Cursor;
use std::sync::{
    atomic::{AtomicBool, AtomicU32, AtomicUsize, Ordering},
    OnceLock,
};

mod build_parallel;
mod builder;
mod parallel;
mod persistence;
mod searcher;

pub use builder::HnswBuilder;
use builder::UpperLevelNeighbors;
use parallel::*;
pub use searcher::HnswSearcher;
use searcher::*;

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
) where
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
    ) where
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
            try_push(
                new_dist,
                new_node,
                true,
                out,
                out_is_new,
                &mut distance_between,
            );
            inserted_new = true;
            if out.len() >= m {
                return;
            }
        }
        try_push(
            old_dist,
            old_node,
            false,
            out,
            out_is_new,
            &mut distance_between,
        );
        if out.len() >= m {
            return;
        }
    }

    if !inserted_new && out.len() < m {
        try_push(
            new_dist,
            new_node,
            true,
            out,
            out_is_new,
            &mut distance_between,
        );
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
        self.0
            .partial_cmp(&other.0)
            .unwrap_or(std::cmp::Ordering::Equal)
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
        other
            .0
            .partial_cmp(&self.0)
            .unwrap_or(std::cmp::Ordering::Equal)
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
        Self {
            stamps: Vec::new(),
            generation: 0,
        }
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

#[cfg(test)]
mod tests;
