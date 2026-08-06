use super::*;

impl HnswBuilder {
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
                vectors.len(),
                n,
                dim,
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
                neighbors: neighbors
                    .into_iter()
                    .map(|_| AtomicU32::new(u32::MAX))
                    .collect(),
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
        graph
            .max_level
            .store(graph.levels[0] as usize, Ordering::Release);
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
        let final_l0: Vec<u32> = graph
            .l0_neighbors
            .iter()
            .map(|a| a.load(Ordering::Relaxed))
            .collect();
        let final_upper: Vec<UpperLevelNeighbors> = graph
            .upper_neighbors
            .iter()
            .map(|ul| UpperLevelNeighbors {
                offsets: ul.offsets.clone(),
                neighbors: ul
                    .neighbors
                    .iter()
                    .map(|a| a.load(Ordering::Relaxed))
                    .collect(),
            })
            .collect();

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
