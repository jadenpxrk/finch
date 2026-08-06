use super::*;

pub struct HnswSparseSearcher {
    keys: SegmentArray<u64>,
    vec_bytes: SegmentBytes,
    offsets: SegmentArray<u64>,      // count + 1
    l0_neighbors: SegmentArray<u32>, // flat: count × (2*m)
    upper_bytes: Option<SegmentBytes>,
    upper_index: Vec<UpperLevelIndex>,
    entry_point: u32,
    max_level: usize,
    count: usize,
    m: usize,
    quantize: QuantizeType,
}

impl HnswSparseSearcher {
    #[inline]
    fn vector_slice(&self, node: u32) -> &[u8] {
        let offs = self.offsets.as_slice();
        let start = offs[node as usize] as usize;
        let end = offs[node as usize + 1] as usize;
        &self.vec_bytes.as_slice()[start..end]
    }

    fn validate_vector_encoding(
        n: usize,
        vec_bytes: &[u8],
        offsets: &[u64],
        quantize: QuantizeType,
    ) -> ZResult<()> {
        if offsets.len() != n + 1 {
            return Err(Status::io_error("HNSW_SPARSE offsets length mismatch"));
        }
        let total = vec_bytes.len() as u64;
        for i in 0..n {
            let start = offsets[i];
            let end = offsets[i + 1];
            if start > end || end > total {
                return Err(Status::io_error("HNSW_SPARSE vector offsets out of range"));
            }
            let len = (end - start) as usize;
            if len < 4 {
                return Err(Status::io_error("HNSW_SPARSE vector entry truncated"));
            }
            let base = start as usize;
            let cnt = u32::from_le_bytes([
                vec_bytes[base],
                vec_bytes[base + 1],
                vec_bytes[base + 2],
                vec_bytes[base + 3],
            ]) as usize;
            let expected = match quantize {
                QuantizeType::Fp16 => 4usize.saturating_add(cnt.saturating_mul(6)),
                _ => 4usize.saturating_add(cnt.saturating_mul(8)),
            };
            if expected != len {
                return Err(Status::io_error("HNSW_SPARSE vector entry length mismatch"));
            }
        }
        Ok(())
    }

    pub fn load_with_params(
        storage: &dyn StorageReader,
        params: &HnswIndexParams,
    ) -> ZResult<Self> {
        let meta = storage.read_segment(SEG_META)?;
        let mut cur = Cursor::new(meta.as_slice());
        let n = cur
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
        let quantize = if (cur.position() as usize) + 4 <= meta.as_slice().len() {
            let raw = cur
                .read_u32::<LittleEndian>()
                .map_err(|e| Status::io_error(e.to_string()))?;
            match raw {
                1 => QuantizeType::Fp16,
                2 => QuantizeType::Int8,
                3 => QuantizeType::Int4,
                _ => QuantizeType::Undefined,
            }
        } else {
            QuantizeType::Undefined
        };
        let ef_construction = if (cur.position() as usize) + 4 <= meta.as_slice().len() {
            cur.read_u32::<LittleEndian>()
                .map_err(|e| Status::io_error(e.to_string()))? as usize
        } else {
            params.ef_construction
        };
        let scaling_factor = if (cur.position() as usize) + 4 <= meta.as_slice().len() {
            cur.read_u32::<LittleEndian>()
                .map_err(|e| Status::io_error(e.to_string()))? as usize
        } else {
            params.scaling_factor
        };

        if quantize != params.quantize {
            return Err(Status::invalid_argument(
                "sparse quantize mismatch between index and params",
            ));
        }
        if m != params.m {
            return Err(Status::invalid_argument(
                "sparse HNSW m mismatch between index and params",
            ));
        }
        if ef_construction != params.ef_construction {
            return Err(Status::invalid_argument(
                "sparse HNSW ef_construction mismatch between index and params",
            ));
        }
        if scaling_factor != params.scaling_factor {
            return Err(Status::invalid_argument(
                "sparse HNSW scaling_factor mismatch between index and params",
            ));
        }

        // Keys
        let keys_data = storage.read_segment(SEG_KEYS)?;
        let keys = segment_array_u64(keys_data)?;
        if keys.len() != n {
            return Err(Status::io_error("HNSW_SPARSE keys length mismatch"));
        }

        // Vectors
        let vec_data = storage.read_segment(SEG_VECTORS)?;
        let off_data = storage.read_segment(SEG_OFFSETS)?;
        let offsets = segment_array_u64(off_data)?;
        let vec_bytes = vec_data.as_slice();
        Self::validate_vector_encoding(n, vec_bytes, offsets.as_slice(), quantize)?;

        // Levels (optional for backward-compat)
        if storage.exists(SEG_LEVELS) {
            let lev_data = storage.read_segment(SEG_LEVELS)?;
            let levels = segment_array_u32(lev_data)?;
            if levels.len() != n {
                return Err(Status::io_error("HNSW_SPARSE levels length mismatch"));
            }
        }

        // L0 neighbors
        let l0_data = storage.read_segment(SEG_L0_NEIGHBORS)?;
        let l0_neighbors = segment_array_u32(l0_data)?;
        let l0_m = m * 2;
        if l0_neighbors.len() != n * l0_m {
            return Err(Status::io_error("HNSW_SPARSE L0 neighbor length mismatch"));
        }

        // Upper neighbors (optional for backward-compat)
        let (upper_bytes, upper_index, max_level_loaded) = if storage.exists(SEG_UPPER_NEIGHBORS) {
            if !cfg!(target_endian = "little") {
                return Err(Status::unimplemented(
                    "HNSW sparse mmap load not supported on big-endian targets",
                ));
            }
            let upper_bytes = storage.read_segment(SEG_UPPER_NEIGHBORS)?;
            let mut ucur = Cursor::new(upper_bytes.as_slice());
            let num_levels =
                ucur.read_u32::<LittleEndian>()
                    .map_err(|e| Status::io_error(e.to_string()))? as usize;
            let mut upper_index: Vec<UpperLevelIndex> = Vec::with_capacity(num_levels);
            for _ in 0..num_levels {
                let node_count =
                    ucur.read_u32::<LittleEndian>()
                        .map_err(|e| Status::io_error(e.to_string()))? as usize;
                let mut offsets: Vec<(u32, u32)> = Vec::with_capacity(node_count);
                for _ in 0..node_count {
                    let nb_count = ucur
                        .read_u32::<LittleEndian>()
                        .map_err(|e| Status::io_error(e.to_string()))?
                        as usize;
                    let start = ucur.position() as usize;
                    let skip = nb_count
                        .checked_mul(4)
                        .ok_or_else(|| Status::io_error("HNSW_SPARSE upper neighbor overflow"))?;
                    let end = start
                        .checked_add(skip)
                        .ok_or_else(|| Status::io_error("HNSW_SPARSE upper neighbor overflow"))?;
                    if end > upper_bytes.as_slice().len() {
                        return Err(Status::io_error(
                            "HNSW_SPARSE upper neighbor segment truncated",
                        ));
                    }
                    offsets.push((start as u32, nb_count as u32));
                    ucur.set_position(end as u64);
                }
                upper_index.push(UpperLevelIndex {
                    node_offsets: offsets,
                });
            }
            (Some(upper_bytes), upper_index, num_levels)
        } else {
            (None, Vec::new(), 0)
        };

        if max_level_loaded != 0 && max_level_loaded != max_level {
            return Err(Status::io_error("HNSW_SPARSE upper level count mismatch"));
        }

        Ok(Self {
            keys,
            vec_bytes: vec_data,
            offsets,
            l0_neighbors,
            upper_bytes,
            upper_index,
            entry_point: ep,
            max_level,
            count: n,
            m,
            quantize,
        })
    }

    pub fn load(storage: &dyn StorageReader) -> ZResult<Self> {
        // Backward-compatible load: trusts whatever encoding the index stored.
        let meta = storage.read_segment(SEG_META)?;
        let mut cur = Cursor::new(meta.as_slice());
        let n = cur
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
        let quantize = if (cur.position() as usize) + 4 <= meta.as_slice().len() {
            let raw = cur
                .read_u32::<LittleEndian>()
                .map_err(|e| Status::io_error(e.to_string()))?;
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
        let keys = segment_array_u64(keys_data)?;
        if keys.len() != n {
            return Err(Status::io_error("HNSW_SPARSE keys length mismatch"));
        }

        let vec_data = storage.read_segment(SEG_VECTORS)?;
        let off_data = storage.read_segment(SEG_OFFSETS)?;
        let offsets = segment_array_u64(off_data)?;
        let vec_bytes = vec_data.as_slice();
        Self::validate_vector_encoding(n, vec_bytes, offsets.as_slice(), quantize)?;

        let l0_data = storage.read_segment(SEG_L0_NEIGHBORS)?;
        let l0_neighbors = segment_array_u32(l0_data)?;
        let l0_m = m * 2;
        if l0_neighbors.len() != n * l0_m {
            return Err(Status::io_error("HNSW_SPARSE L0 neighbor length mismatch"));
        }

        let (upper_bytes, upper_index, max_level_loaded) = if storage.exists(SEG_UPPER_NEIGHBORS) {
            if !cfg!(target_endian = "little") {
                return Err(Status::unimplemented(
                    "HNSW sparse mmap load not supported on big-endian targets",
                ));
            }
            let upper_bytes = storage.read_segment(SEG_UPPER_NEIGHBORS)?;
            let mut ucur = Cursor::new(upper_bytes.as_slice());
            let num_levels =
                ucur.read_u32::<LittleEndian>()
                    .map_err(|e| Status::io_error(e.to_string()))? as usize;
            let mut upper_index: Vec<UpperLevelIndex> = Vec::with_capacity(num_levels);
            for _ in 0..num_levels {
                let node_count =
                    ucur.read_u32::<LittleEndian>()
                        .map_err(|e| Status::io_error(e.to_string()))? as usize;
                let mut offsets: Vec<(u32, u32)> = Vec::with_capacity(node_count);
                for _ in 0..node_count {
                    let nb_count = ucur
                        .read_u32::<LittleEndian>()
                        .map_err(|e| Status::io_error(e.to_string()))?
                        as usize;
                    let start = ucur.position() as usize;
                    let skip = nb_count
                        .checked_mul(4)
                        .ok_or_else(|| Status::io_error("HNSW_SPARSE upper neighbor overflow"))?;
                    let end = start
                        .checked_add(skip)
                        .ok_or_else(|| Status::io_error("HNSW_SPARSE upper neighbor overflow"))?;
                    if end > upper_bytes.as_slice().len() {
                        return Err(Status::io_error(
                            "HNSW_SPARSE upper neighbor segment truncated",
                        ));
                    }
                    offsets.push((start as u32, nb_count as u32));
                    ucur.set_position(end as u64);
                }
                upper_index.push(UpperLevelIndex {
                    node_offsets: offsets,
                });
            }
            (Some(upper_bytes), upper_index, num_levels)
        } else {
            (None, Vec::new(), 0)
        };

        if max_level_loaded != 0 && max_level_loaded != max_level {
            return Err(Status::io_error("HNSW_SPARSE upper level count mismatch"));
        }

        Ok(Self {
            keys,
            vec_bytes: vec_data,
            offsets,
            l0_neighbors,
            upper_bytes,
            upper_index,
            entry_point: ep,
            max_level,
            count: n,
            m,
            quantize,
        })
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
        let Some((off, len)) = self.upper_index[lv_idx].node_offsets.get(node as usize) else {
            return &[];
        };
        if *len == 0 {
            return &[];
        }
        let Some(bytes) = self.upper_bytes.as_ref() else {
            return &[];
        };
        let off = *off as usize;
        let len = *len as usize;
        let byte_len = len * 4;
        let raw = bytes.as_slice();
        if off + byte_len > raw.len() {
            return &[];
        }
        let ptr = unsafe { raw.as_ptr().add(off) };
        if !(ptr as usize).is_multiple_of(std::mem::align_of::<u32>()) {
            return &[];
        }
        unsafe { std::slice::from_raw_parts(ptr as *const u32, len) }
    }

    fn beam_search_into(
        &self,
        query: &SparseVector,
        entry: u32,
        ef: usize,
        level: usize,
        scratch: &mut SearchScratch,
    ) {
        let entry_dist = sparse_neg_ip_encoded(query, self.vector_slice(entry), self.quantize);

        VISITED_LIST.with(|visited_cell| {
            let mut visited = visited_cell.borrow_mut();
            visited.reset_for_len(self.count);

            scratch.reset(ef);
            scratch.candidates.push(MinDistNode(entry_dist, entry));
            scratch.results.push(DistNode(entry_dist, entry));
            visited.insert(entry);

            while let Some(MinDistNode(dist, node)) = scratch.candidates.pop() {
                if let Some(DistNode(worst, _)) = scratch.results.peek() {
                    if dist > *worst && scratch.results.len() >= ef {
                        break;
                    }
                }

                for &nb in self.get_neighbors(node, level) {
                    if nb == u32::MAX || visited.contains(nb) {
                        continue;
                    }
                    visited.insert(nb);
                    let d = sparse_neg_ip_encoded(query, self.vector_slice(nb), self.quantize);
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

            scratch.out.clear();
            scratch.out.reserve(scratch.results.len());
            while let Some(d) = scratch.results.pop() {
                scratch.out.push((d.0, d.1));
            }
            scratch
                .out
                .sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));
        });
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

        let mut heap = TopkHeap::new(topk);
        HNSW_SPARSE_SEARCH_SCRATCH.with(|scratch_cell| -> ZResult<()> {
            let mut scratch = scratch_cell.borrow_mut();

            // Greedy descent to level 1.
            let mut ep = self.entry_point;
            let mut ep_dist = sparse_neg_ip_encoded(query, self.vector_slice(ep), self.quantize);
            for lv in (1..=self.max_level).rev() {
                let mut changed = true;
                while changed {
                    changed = false;
                    for &nb in self.get_neighbors(ep, lv) {
                        if nb == u32::MAX {
                            continue;
                        }
                        let d = sparse_neg_ip_encoded(query, self.vector_slice(nb), self.quantize);
                        if d < ep_dist {
                            ep_dist = d;
                            ep = nb;
                            changed = true;
                        }
                    }
                }
            }

            // Beam search at level 0.
            self.beam_search_into(query, ep, ef, 0, &mut scratch);

            for (dist, node) in scratch.out.iter().copied() {
                let key = self.keys.as_slice()[node as usize];
                if doc_filter_allows(filter, key)? {
                    // return distance-like scores (negative inner product).
                    heap.push(dist, key);
                }
            }
            Ok(())
        })?;

        Ok(heap.into_sorted())
    }
}
