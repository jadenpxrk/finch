use super::*;

pub struct HnswBuilder {
    pub(super) params: HnswIndexParams,
    pub(super) dim: usize,
    pub(super) heuristic_dim: usize,
    pub(super) vec_stride_floats: usize,
    pub(super) normalize_cosine: bool,
    pub(super) normalize_buf: Vec<f32>,
    // Flat row-major vector storage: node_id -> vectors[(node_id*dim)..((node_id+1)*dim)]
    pub(super) vectors: Vec<f32>,
    pub(super) keys: Vec<u64>,
    pub(super) levels: Vec<u32>,
    // L0: flat [count × (2*m)]
    pub(super) l0_neighbors: Vec<u32>,
    // Upper levels (level>=1): sparse-per-level chunks, aligned by node_id via offsets.
    // lv_idx = level-1. Each present node has exactly `m` neighbors in `neighbors` (filled with u32::MAX).
    pub(super) upper_neighbors: Vec<UpperLevelNeighbors>,
    pub(super) entry_point: u32,
    pub(super) max_level: usize,
    pub(super) metric_type: MetricType,
    // Scratch space to avoid per-insert allocations during beam search.
    pub(super) beam_candidates: BinaryHeap<MinDistNode>,
    pub(super) beam_results: BinaryHeap<DistNode>,
    pub(super) beam_out: Vec<(f32, u32)>,
    // Scratch space to avoid per-backlink allocations during pruning.
    pub(super) backlink_scored: Vec<(f32, u32)>,
    pub(super) backlink_selected: Vec<u32>,
    pub(super) backlink_selected_is_new: Vec<bool>,
}

pub(super) struct UpperLevelNeighbors {
    // offsets[node_id] = start index into `neighbors` (in u32 units), or u32::MAX when node has no slot at this level.
    pub(super) offsets: Vec<u32>,
    // Concatenated fixed-size chunks (m entries per present node).
    pub(super) neighbors: Vec<u32>,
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
                "dim mismatch: expected {}, got {}",
                self.dim,
                vector.len()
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
                self.vectors.resize(
                    self.vectors.len() + (self.vec_stride_floats - self.dim),
                    0.0,
                );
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
                            let off = upper[lv_idx]
                                .offsets
                                .get(ep as usize)
                                .copied()
                                .unwrap_or(u32::MAX);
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
                            if nb == u32::MAX {
                                continue;
                            }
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
                    if nb == u32::MAX {
                        continue;
                    }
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
            self.beam_out.sort_unstable_by(|a, b| {
                a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal)
            });
        })
    }

    #[allow(dead_code)]
    pub(super) fn select_neighbors_heuristic<F>(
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
                self.backlink_scored.sort_unstable_by(|a, b| {
                    a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal)
                });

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
            self.backlink_scored.sort_unstable_by(|a, b| {
                a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal)
            });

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

    pub(super) fn refine_l0_neighbors(&mut self) {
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
                a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal)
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

    pub(super) fn repair_l0_neighbors(&mut self) {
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
                    a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal)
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
}
