use super::*;

/// Per-thread scratch buffers for parallel HNSW insertion.
pub(super) struct BuildScratch {
    pub(super) candidates: BinaryHeap<MinDistNode>,
    pub(super) results: BinaryHeap<DistNode>,
    pub(super) out: Vec<(f32, u32)>,
    pub(super) visited: VisitedList,
    pub(super) backlink_scored: Vec<(f32, u32)>,
    pub(super) backlink_selected: Vec<u32>,
    pub(super) backlink_selected_is_new: Vec<bool>,
    pub(super) selected: Vec<u32>,
    pub(super) unvisited: Vec<u32>,
}

impl BuildScratch {
    pub(super) fn new() -> Self {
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
pub(super) struct SharedUpperLevel {
    /// offsets[node_id] = start index into `neighbors` (in AtomicU32 units),
    /// or u32::MAX when node has no slot at this level.
    pub(super) offsets: Vec<u32>,
    /// Concatenated fixed-size chunks (m entries per present node).
    pub(super) neighbors: Vec<AtomicU32>,
    /// Per-node locks for backlink pruning at this level.
    pub(super) locks: Vec<Mutex<()>>,
}

/// Thread-safe graph structure for parallel HNSW construction.
pub(super) struct SharedGraph {
    pub(super) vectors: Vec<f32>,
    pub(super) keys: Vec<u64>,
    pub(super) levels: Vec<u32>,
    pub(super) l0_neighbors: Vec<AtomicU32>,
    pub(super) l0_locks: Vec<Mutex<()>>,
    pub(super) upper_neighbors: Vec<SharedUpperLevel>,
    pub(super) ready: Vec<AtomicBool>,
    pub(super) entry_point: AtomicU32,
    pub(super) max_level: AtomicUsize,
    pub(super) promotion_lock: Mutex<()>,
    // Immutable params
    pub(super) dim: usize,
    pub(super) vec_stride_floats: usize,
    pub(super) heuristic_dim: usize,
    pub(super) m: usize,
    pub(super) ef_construction: usize,
    pub(super) l0_m: usize,
    pub(super) metric_type: MetricType,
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
        if lv_idx >= self.upper_neighbors.len() {
            return;
        }
        let ul = &self.upper_neighbors[lv_idx];
        let off = ul.offsets.get(node as usize).copied().unwrap_or(u32::MAX);
        if off == u32::MAX {
            return;
        }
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
            if lv_idx >= self.upper_neighbors.len() {
                return;
            }
            let ul = &self.upper_neighbors[lv_idx];
            let off = ul.offsets.get(node as usize).copied().unwrap_or(u32::MAX);
            if off == u32::MAX {
                return;
            }
            let off = off as usize;
            for i in 0..self.m {
                let val = neighbors.get(i).copied().unwrap_or(u32::MAX);
                ul.neighbors[off + i].store(val, Ordering::Relaxed);
            }
        }
    }
}

/// Insert a single node into the shared graph (used by both sequential seed and parallel phases).
pub(super) fn par_insert_node(graph: &SharedGraph, node_id: u32, scratch: &mut BuildScratch) {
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
                    unsafe {
                        prefetch_read(graph.vec_ptr(nb));
                    }
                }
            }
            for &nb in &nb_buf {
                if nb == u32::MAX {
                    continue;
                }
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
            if nb == u32::MAX {
                continue;
            }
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
pub(super) fn par_beam_search(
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
                unsafe {
                    prefetch_read(graph.vec_ptr(nb));
                }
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
    scratch
        .out
        .sort_unstable_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));
}

/// Select neighbors using the HNSW heuristic (diversification), reading from shared graph.
pub(super) fn par_select_neighbors(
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
            if out.len() >= m {
                break;
            }
        }
        return;
    }
    let mut pruned: Vec<u32> = Vec::new();
    for &(_, cand) in candidates.iter() {
        if cand == u32::MAX {
            continue;
        }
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
            if out.len() >= m {
                break;
            }
        } else {
            pruned.push(cand);
        }
    }
    if keep_pruned_connections_enabled() && out.len() < m {
        for &cand in &pruned {
            out.push(cand);
            if out.len() >= m {
                break;
            }
        }
    }
}

/// Add a backlink from `node` to `new_node` at `level`, pruning if full. Holds per-node lock.
pub(super) fn par_add_backlink(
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
                unsafe {
                    prefetch_read(graph.vec_ptr(nb));
                }
            }
        }
        for i in 0..graph.l0_m.min(max_m) {
            let nb = graph.l0_neighbors[start + i].load(Ordering::Relaxed);
            if nb == u32::MAX {
                continue;
            }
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
            scratch.backlink_scored.sort_unstable_by(|a, b| {
                a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal)
            });

            par_select_neighbors_precomputed(
                graph,
                &scratch.backlink_scored,
                max_m,
                &mut scratch.backlink_selected,
            );
        }

        // Write back.
        for i in 0..graph.l0_m {
            let val = scratch
                .backlink_selected
                .get(i)
                .copied()
                .unwrap_or(u32::MAX);
            graph.l0_neighbors[start + i].store(val, Ordering::Relaxed);
        }
    } else {
        let lv_idx = level - 1;
        if lv_idx >= graph.upper_neighbors.len() {
            return;
        }
        let ul = &graph.upper_neighbors[lv_idx];
        let off = ul.offsets.get(node as usize).copied().unwrap_or(u32::MAX);
        if off == u32::MAX {
            return;
        }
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
                unsafe {
                    prefetch_read(graph.vec_ptr(nb));
                }
            }
        }
        for i in 0..graph.m {
            let nb = ul.neighbors[off + i].load(Ordering::Relaxed);
            if nb == u32::MAX {
                continue;
            }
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
            scratch.backlink_scored.sort_unstable_by(|a, b| {
                a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal)
            });

            par_select_neighbors_precomputed(
                graph,
                &scratch.backlink_scored,
                graph.m,
                &mut scratch.backlink_selected,
            );
        }

        for i in 0..graph.m {
            let val = scratch
                .backlink_selected
                .get(i)
                .copied()
                .unwrap_or(u32::MAX);
            ul.neighbors[off + i].store(val, Ordering::Relaxed);
        }
    }
}

/// Heuristic neighbor selection for backlink pruning (parallel variant).
pub(super) fn par_select_neighbors_precomputed(
    graph: &SharedGraph,
    candidates: &[(f32, u32)],
    m: usize,
    out: &mut Vec<u32>,
) {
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
    for (idx, &(dist_to_query, cand)) in candidates.iter().enumerate() {
        if cand == u32::MAX {
            continue;
        }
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
            if out.len() >= m {
                break;
            }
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
            if out.len() >= m {
                break;
            }
        }
    }
}
