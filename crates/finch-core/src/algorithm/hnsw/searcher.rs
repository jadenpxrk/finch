use super::*;

#[inline]
pub(super) fn align32(bytes: usize) -> usize {
    (bytes + 31) & !31usize
}

#[inline]
pub(super) fn aligned_vector_stride_bytes(raw_bytes: usize) -> usize {
    let mut stride = align32(raw_bytes);
    if stride.is_multiple_of(1024) {
        stride = align32(stride + 1);
    }
    stride
}

#[inline]
pub(super) fn aligned_vector_stride_floats(dim: usize) -> usize {
    let raw_bytes = dim * 4;
    let stride_bytes = aligned_vector_stride_bytes(raw_bytes);
    stride_bytes / 4
}

/// Candidate selection for backlink pruning.
///
/// `candidates` must be sorted by ascending precomputed distance-to-query,
/// which is stored in `candidates[i].0` (computed using `heuristic_dim`).
pub(super) fn select_neighbors_precomputed_into(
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
    Quantized {
        bytes: SegmentBytes,
        quantize: QuantizeType,
        stride: usize,
    },
}

impl HnswSearcher {
    pub fn load(storage: &dyn StorageReader, params: &HnswIndexParams) -> ZResult<Self> {
        let meta_data = storage.read_segment(SEG_META)?;
        let mut cur = Cursor::new(meta_data.as_slice());
        let count = cur
            .read_u64::<LittleEndian>()
            .map_err(|e| Status::io_error(e.to_string()))? as usize;
        let dim = cur
            .read_u64::<LittleEndian>()
            .map_err(|e| Status::io_error(e.to_string()))? as usize;
        let ep = cur
            .read_u32::<LittleEndian>()
            .map_err(|e| Status::io_error(e.to_string()))?;
        let max_level = cur
            .read_u32::<LittleEndian>()
            .map_err(|e| Status::io_error(e.to_string()))? as usize;
        let m = cur
            .read_u32::<LittleEndian>()
            .map_err(|e| Status::io_error(e.to_string()))? as usize;
        let ef_construction = cur
            .read_u32::<LittleEndian>()
            .map_err(|e| Status::io_error(e.to_string()))? as usize;
        let quantize = if (cur.position() as usize) + 4 <= meta_data.as_slice().len() {
            let raw = cur
                .read_u32::<LittleEndian>()
                .map_err(|e| Status::io_error(e.to_string()))?;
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
            return Err(Status::invalid_argument(
                "HNSW quantize mismatch between index and params",
            ));
        }
        if m != params.m {
            return Err(Status::invalid_argument(
                "HNSW m mismatch between index and params",
            ));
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
                return Err(Status::io_error(
                    "HNSW f32 vector stride is not 4-byte aligned",
                ));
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
            HnswVectorStorage::Quantized {
                bytes: vec_data,
                quantize,
                stride: vec_stride,
            }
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
            return Err(Status::unimplemented(
                "HNSW mmap load not supported on big-endian targets",
            ));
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
                out.push(UpperLevelIndex {
                    node_offsets: offsets,
                    fixed_len,
                });
            }
            out
        } else {
            let mut ucur = Cursor::new(upper_bytes.as_slice());
            let num_levels =
                ucur.read_u32::<LittleEndian>()
                    .map_err(|e| Status::io_error(e.to_string()))? as usize;
            let mut out: Vec<UpperLevelIndex> = Vec::with_capacity(num_levels);
            for _ in 0..num_levels {
                let node_count =
                    ucur.read_u32::<LittleEndian>()
                        .map_err(|e| Status::io_error(e.to_string()))? as usize;
                let mut offsets: Vec<u32> = Vec::with_capacity(node_count);
                for _ in 0..node_count {
                    let nb_count = ucur
                        .read_u32::<LittleEndian>()
                        .map_err(|e| Status::io_error(e.to_string()))?
                        as usize;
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
                    offsets.push(if nb_count == 0 {
                        u32::MAX
                    } else {
                        start as u32
                    });
                    ucur.set_position(end as u64);
                }
                out.push(UpperLevelIndex {
                    node_offsets: offsets,
                    fixed_len: m as u32,
                });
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
            HnswVectorStorage::Quantized {
                bytes,
                quantize,
                stride,
            } => {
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
                let nb_ptr =
                    unsafe { self.l0_neighbors.as_slice().as_ptr().add(nb_start) as *const u8 };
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
                            MetricType::L2 | MetricType::Undefined | MetricType::Hamming => unsafe {
                                simd::l2_scatter_f32(
                                    &scratch.ptr_buf,
                                    query,
                                    self.dim,
                                    &mut scratch.dist_buf,
                                );
                            },
                            MetricType::InnerProduct => {
                                unsafe {
                                    simd::ip_scatter_f32(
                                        &scratch.ptr_buf,
                                        query,
                                        self.dim,
                                        &mut scratch.dist_buf,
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
                                        &scratch.ptr_buf,
                                        query,
                                        self.dim,
                                        &mut scratch.dist_buf,
                                    );
                                }
                                for d in scratch.dist_buf.iter_mut().take(n_unvisited) {
                                    *d = 1.0 - *d;
                                }
                            }
                            // MipsL2 and unnormalized Cosine: fall back to per-vector.
                            _ => {
                                for (i, &nb) in scratch.unvisited.iter().enumerate() {
                                    scratch.dist_buf[i] = self.distance_to_with_query_sq_norm(
                                        query,
                                        query_sq_norm,
                                        nb,
                                    );
                                }
                            }
                        }

                        // Insert results (worst distance cached across loop to avoid
                        // repeated heap peeks — saves thousands of pointer chases per search).
                        let mut worst =
                            scratch.results.peek().map(|d| d.0).unwrap_or(f32::INFINITY);
                        for i in 0..n_unvisited {
                            let nb = scratch.unvisited[i];
                            let nb_dist = scratch.dist_buf[i];
                            if scratch.results.len() < ef {
                                scratch.candidates.push(MinDistNode(nb_dist, nb));
                                scratch.results.push(DistNode(nb_dist, nb));
                                if scratch.results.len() == ef {
                                    worst = scratch
                                        .results
                                        .peek()
                                        .map(|d| d.0)
                                        .unwrap_or(f32::INFINITY);
                                }
                            } else if nb_dist < worst {
                                scratch.candidates.push(MinDistNode(nb_dist, nb));
                                if let Some(mut top) = scratch.results.peek_mut() {
                                    *top = DistNode(nb_dist, nb);
                                }
                                worst =
                                    scratch.results.peek().map(|d| d.0).unwrap_or(f32::INFINITY);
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
                        let mut worst =
                            scratch.results.peek().map(|d| d.0).unwrap_or(f32::INFINITY);
                        for &nb in &scratch.unvisited {
                            let nb_dist =
                                self.distance_to_with_query_sq_norm(query, query_sq_norm, nb);
                            if scratch.results.len() < ef {
                                scratch.candidates.push(MinDistNode(nb_dist, nb));
                                scratch.results.push(DistNode(nb_dist, nb));
                                if scratch.results.len() == ef {
                                    worst = scratch
                                        .results
                                        .peek()
                                        .map(|d| d.0)
                                        .unwrap_or(f32::INFINITY);
                                }
                            } else if nb_dist < worst {
                                scratch.candidates.push(MinDistNode(nb_dist, nb));
                                if let Some(mut top) = scratch.results.peek_mut() {
                                    *top = DistNode(nb_dist, nb);
                                }
                                worst =
                                    scratch.results.peek().map(|d| d.0).unwrap_or(f32::INFINITY);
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
                        self.l0_neighbors
                            .as_slice()
                            .as_ptr()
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
                "query dim {} != index dim {}",
                query.len(),
                self.dim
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
                                if nb == u32::MAX {
                                    continue;
                                }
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
