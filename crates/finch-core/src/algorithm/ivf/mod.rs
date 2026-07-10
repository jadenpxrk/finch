//! IVF (Inverted File) dense vector index

use super::cluster::KmeansCluster;
use super::flat::{
    segment_array_f32, segment_array_u32, segment_array_u64, SegmentArray, SegmentBytes,
    StorageReader, StorageWriter,
};
use super::{doc_filter_allows, DocFilter, TopkHeap};
use crate::metric::{make_metric, Metric};
use crate::quantizer::{
    bytes_per_vector, distance_to_quantized_with_query_sq_norm, quantize_append,
    quantize_type_from_u32,
};
use byteorder::{LittleEndian, ReadBytesExt, WriteBytesExt};
use finch_types::{IndexParams, IvfIndexParams, QuantizeType, Status, ZResult};
use std::io::Cursor;

const SEG_CENTROIDS: &str = "IVF_CENTROIDS";
const SEG_LISTS: &str = "IVF_LISTS";
const SEG_VECTORS: &str = "IVF_VECTORS";
const SEG_KEYS: &str = "IVF_KEYS";
const SEG_META: &str = "IVF_META";
const SEG_L1_CENTROIDS: &str = "IVF_L1_CENTROIDS";
const SEG_L1_OFFSETS: &str = "IVF_L1_OFFSETS";

pub struct IvfBuilder {
    params: IvfIndexParams,
    dim: usize,
    keys: Vec<u64>,
    /// Flat row-major vector storage: keys.len() × dim contiguous f32s
    vectors: Vec<f32>,
    cluster: Option<KmeansCluster>,
}

impl IvfBuilder {
    pub fn new(dim: usize, params: IvfIndexParams) -> Self {
        IvfBuilder {
            params,
            dim,
            keys: Vec::new(),
            vectors: Vec::new(),
            cluster: None,
        }
    }

    fn get_vector(&self, i: usize) -> &[f32] {
        &self.vectors[i * self.dim..(i + 1) * self.dim]
    }

    pub fn add_batch(&mut self, keys: &[u64], vectors: &[&[f32]]) -> ZResult<()> {
        if keys.len() != vectors.len() {
            return Err(Status::invalid_argument(
                "keys and vectors must have same length",
            ));
        }
        for (&key, &vec) in keys.iter().zip(vectors.iter()) {
            if vec.len() != self.dim {
                return Err(Status::invalid_argument(format!(
                    "dim mismatch: expected {}, got {}",
                    self.dim,
                    vec.len()
                )));
            }
            self.keys.push(key);
            self.vectors.extend_from_slice(vec);
        }
        Ok(())
    }

    pub fn train(&mut self) -> ZResult<()> {
        let n = self.keys.len();
        if n == 0 {
            return Err(Status::invalid_argument("no vectors to train on"));
        }
        let cluster = KmeansCluster::train(&self.vectors, n, self.dim, &self.params)?;
        self.cluster = Some(cluster);
        Ok(())
    }

    pub fn dump(&self, storage: &mut dyn StorageWriter) -> ZResult<()> {
        let cluster = self
            .cluster
            .as_ref()
            .ok_or_else(|| Status::internal("IVF index not trained; call train() first"))?;

        let n_list = cluster.n_list;
        let dim = self.dim;
        let n = self.keys.len();
        let metric = make_metric(self.params.metric);

        // Assign vectors to lists
        let mut lists: Vec<Vec<u32>> = vec![Vec::new(); n_list];
        for i in 0..n {
            let c = cluster.find_nearest(self.get_vector(i), metric.as_ref());
            lists[c].push(i as u32);
        }

        // Optional composite L1 IVF: reorder within each outer list by an inner
        // clustering and persist per-cell inner centroids + offsets.
        //
        // Current implementation supports only the SOAR packed layout. This
        // packed storage for SCANN layout.
        let mut l1_centroids_buf: Vec<u8> = Vec::new();
        let mut l1_offsets_abs: Vec<u64> = Vec::new();
        let mut l1_n_list: usize = 0;
        let mut per_cell_rel_offsets: Vec<Vec<u64>> = Vec::new();

        let l1_params = match self.params.l1_index.as_deref() {
            None => None,
            Some(IndexParams::Flat(_)) => None, // flat is the implicit base scan
            Some(IndexParams::Ivf(p)) => Some(p.clone()),
            Some(_) => {
                return Err(Status::invalid_argument(
                    "composite IVF only supports nested IVF (l1_index=IVF)",
                ));
            }
        };

        let has_l1 = l1_params.is_some();
        if let Some(inner) = l1_params.as_ref() {
            if !self.params.use_soar {
                return Err(Status::invalid_argument(
                    "composite IVF requires use_soar=true (packed layout)",
                ));
            }
            if inner.metric != self.params.metric {
                return Err(Status::invalid_argument(
                    "composite IVF requires inner.metric == outer.metric",
                ));
            }

            l1_n_list = inner.n_list.max(1);
            per_cell_rel_offsets = Vec::with_capacity(n_list);

            // Reserve: outer_n_list * inner_n_list * dim f32
            l1_centroids_buf.reserve(n_list * l1_n_list * dim * 4);

            for list in lists.iter_mut().take(n_list) {
                if list.is_empty() {
                    // Pad centroids with zeros and offsets with 0s.
                    for _ in 0..(l1_n_list * dim) {
                        l1_centroids_buf.write_f32::<LittleEndian>(0.0).unwrap();
                    }
                    per_cell_rel_offsets.push(vec![0u64; l1_n_list + 1]);
                    continue;
                }

                // Collect vectors for this outer cell into a flat buffer (no per-vector alloc)
                let mut cell_vecs: Vec<f32> = Vec::with_capacity(list.len() * dim);
                for &idx in list.iter() {
                    cell_vecs.extend_from_slice(self.get_vector(idx as usize));
                }

                // Train inner kmeans
                let mut cfg = inner.clone();
                cfg.l1_index = None;
                cfg.n_list = l1_n_list;
                let n_inner = list.len();
                let inner_cluster = KmeansCluster::train(&cell_vecs, n_inner, dim, &cfg)?;

                // Persist centroids (pad to l1_n_list)
                for j in 0..l1_n_list {
                    if j < inner_cluster.n_list {
                        let c = inner_cluster.centroid(j);
                        let bytes: &[u8] =
                            unsafe { std::slice::from_raw_parts(c.as_ptr() as *const u8, dim * 4) };
                        l1_centroids_buf.extend_from_slice(bytes);
                    } else {
                        for _ in 0..dim {
                            l1_centroids_buf.write_f32::<LittleEndian>(0.0).unwrap();
                        }
                    }
                }

                // Assign each vector in this outer cell to an inner cell
                let mut inner_lists: Vec<Vec<u32>> = vec![Vec::new(); l1_n_list];
                for pos in 0..n_inner {
                    let v = &cell_vecs[pos * dim..(pos + 1) * dim];
                    let inner_id = inner_cluster.find_nearest(v, metric.as_ref());
                    inner_lists[inner_id].push(list[pos]);
                }

                let mut rel_off: Vec<u64> = Vec::with_capacity(l1_n_list + 1);
                rel_off.push(0);
                let mut running: u64 = 0;
                let mut new_list: Vec<u32> = Vec::with_capacity(list.len());
                for bucket in inner_lists {
                    running += bucket.len() as u64;
                    new_list.extend_from_slice(&bucket);
                    rel_off.push(running);
                }
                *list = new_list;
                per_cell_rel_offsets.push(rel_off);
            }
        }

        // Write centroids: n_list × dim f32 (flat, zero-copy on LE)
        let centroid_bytes: &[u8] = unsafe {
            std::slice::from_raw_parts(
                cluster.centroids.as_ptr() as *const u8,
                cluster.centroids.len() * 4,
            )
        };
        storage.write_segment(SEG_CENTROIDS, centroid_bytes)?;

        // Write inverted lists (flat, with offsets).
        //
        // If `use_soar` is enabled, we store keys/vectors already packed in list order, so we
        // don't need to persist the explicit per-element indices. Offsets are still written and
        // interpreted as ranges in the packed layout.
        let mut list_buf: Vec<u8> = Vec::new();
        let mut list_offsets: Vec<u64> = Vec::with_capacity(n_list + 1);
        list_offsets.push(0);
        if !self.params.use_soar {
            for list in &lists {
                for &idx in list {
                    list_buf.write_u32::<LittleEndian>(idx).unwrap();
                }
                list_offsets.push(list_buf.len() as u64);
            }
            storage.write_segment(SEG_LISTS, &list_buf)?;
        } else {
            let mut bytes = 0u64;
            for list in &lists {
                bytes = bytes
                    .checked_add((list.len() as u64) * 4)
                    .ok_or_else(|| Status::io_error("IVF list offsets overflow"))?;
                list_offsets.push(bytes);
            }
        }

        let mut off_buf = Vec::with_capacity((n_list + 1) * 8);
        for &o in &list_offsets {
            off_buf.write_u64::<LittleEndian>(o).unwrap();
        }

        // Write keys + vectors.
        let vec_bytes = bytes_per_vector(self.params.quantize, dim);
        let mut keys_buf = Vec::with_capacity(n * 8);
        let mut vec_buf: Vec<u8> = Vec::with_capacity(n * vec_bytes);

        if self.params.use_soar {
            let mut global_pos: u64 = 0;
            for list in &lists {
                let outer_start = global_pos;
                if has_l1 {
                    // Convert per-cell rel offsets to absolute positions.
                    let cell = l1_offsets_abs.len() / (l1_n_list + 1);
                    let rel = &per_cell_rel_offsets[cell];
                    for &r in rel {
                        l1_offsets_abs.push(outer_start + r);
                    }
                }
                for &idx in list {
                    let i = idx as usize;
                    keys_buf.write_u64::<LittleEndian>(self.keys[i]).unwrap();
                    quantize_append(self.params.quantize, self.get_vector(i), &mut vec_buf);
                    global_pos += 1;
                }
            }
        } else {
            for (i, &k) in self.keys.iter().enumerate() {
                keys_buf.write_u64::<LittleEndian>(k).unwrap();
                quantize_append(self.params.quantize, self.get_vector(i), &mut vec_buf);
            }
        }

        storage.write_segment(SEG_KEYS, &keys_buf)?;
        storage.write_segment(SEG_VECTORS, &vec_buf)?;

        // Meta
        let mut meta = Vec::new();
        meta.write_u64::<LittleEndian>(n as u64).unwrap();
        meta.write_u64::<LittleEndian>(dim as u64).unwrap();
        meta.write_u64::<LittleEndian>(n_list as u64).unwrap();
        meta.write_u32::<LittleEndian>(self.params.metric as u32)
            .unwrap();
        meta.extend_from_slice(&off_buf);
        meta.write_u8(self.params.use_soar as u8).unwrap();
        meta.write_u32::<LittleEndian>(self.params.quantize as u32)
            .unwrap();
        meta.write_u32::<LittleEndian>(vec_bytes as u32).unwrap();
        meta.write_u8(has_l1 as u8).unwrap();
        if has_l1 {
            meta.write_u64::<LittleEndian>(l1_n_list as u64).unwrap();
        }
        storage.write_segment(SEG_META, &meta)?;

        if has_l1 {
            // Persist per-cell inner centroids and absolute offsets (packed positions).
            storage.write_segment(SEG_L1_CENTROIDS, &l1_centroids_buf)?;
            let mut buf = Vec::with_capacity(l1_offsets_abs.len() * 8);
            for &o in &l1_offsets_abs {
                buf.write_u64::<LittleEndian>(o).unwrap();
            }
            storage.write_segment(SEG_L1_OFFSETS, &buf)?;
        }

        Ok(())
    }
}

struct IvfList {
    start: usize,
    end: usize,
}

pub struct IvfSearcher {
    centroids: SegmentArray<f32>, // flat: n_list × dim
    n_list: usize,
    dim: usize,
    keys: SegmentArray<u64>,
    vectors: IvfVectorStorage,
    list_data: Option<SegmentArray<u32>>,
    lists: Vec<IvfList>,
    metric: Box<dyn Metric>,
    count: usize,
    use_soar: bool,
    l1_centroids: Option<SegmentArray<f32>>,
    l1_offsets: Option<SegmentArray<u64>>,
    l1_n_list: usize,
}

enum IvfVectorStorage {
    F32(SegmentArray<f32>),
    Quantized {
        bytes: SegmentBytes,
        quantize: QuantizeType,
        stride: usize,
    },
}

impl IvfSearcher {
    pub fn load(storage: &dyn StorageReader, params: &IvfIndexParams) -> ZResult<Self> {
        let meta_data = storage.read_segment(SEG_META)?;
        let mut cur = Cursor::new(meta_data.as_slice());
        let meta_len = meta_data.as_slice().len();
        let has_remaining = |cur: &Cursor<&[u8]>, bytes: usize| {
            meta_len.saturating_sub(cur.position() as usize) >= bytes
        };
        let n = cur
            .read_u64::<LittleEndian>()
            .map_err(|e| Status::io_error(e.to_string()))? as usize;
        let dim = cur
            .read_u64::<LittleEndian>()
            .map_err(|e| Status::io_error(e.to_string()))? as usize;
        let n_list = cur
            .read_u64::<LittleEndian>()
            .map_err(|e| Status::io_error(e.to_string()))? as usize;
        let _metric_raw = cur
            .read_u32::<LittleEndian>()
            .map_err(|e| Status::io_error(e.to_string()))?;

        // Read list offsets (n_list + 1 entries)
        let mut offsets: Vec<u64> = Vec::with_capacity(n_list + 1);
        for _ in 0..=(n_list) {
            offsets.push(
                cur.read_u64::<LittleEndian>()
                    .map_err(|e| Status::io_error(e.to_string()))?,
            );
        }

        // Optional footer (backward compatible)
        let use_soar = if has_remaining(&cur, 1) {
            cur.read_u8().map_err(|e| Status::io_error(e.to_string()))? != 0
        } else {
            false
        };
        let quantize = if has_remaining(&cur, 4) {
            let raw = cur
                .read_u32::<LittleEndian>()
                .map_err(|e| Status::io_error(e.to_string()))?;
            quantize_type_from_u32(raw)
        } else {
            QuantizeType::Undefined
        };
        let vec_bytes = if has_remaining(&cur, 4) {
            cur.read_u32::<LittleEndian>()
                .map_err(|e| Status::io_error(e.to_string()))? as usize
        } else {
            bytes_per_vector(QuantizeType::Undefined, dim)
        };

        let has_l1 = if has_remaining(&cur, 1) {
            cur.read_u8().map_err(|e| Status::io_error(e.to_string()))? != 0
        } else {
            false
        };
        let l1_n_list = if has_l1 {
            if !has_remaining(&cur, 8) {
                return Err(Status::io_error("IVF meta missing l1_n_list"));
            }
            cur.read_u64::<LittleEndian>()
                .map_err(|e| Status::io_error(e.to_string()))? as usize
        } else {
            0
        };

        if use_soar != params.use_soar {
            return Err(Status::invalid_argument(
                "IVF use_soar mismatch between index and params",
            ));
        }
        if quantize != params.quantize {
            return Err(Status::invalid_argument(
                "IVF quantize mismatch between index and params",
            ));
        }

        let expected_l1 = matches!(params.l1_index.as_deref(), Some(IndexParams::Ivf(_)));
        if has_l1 != expected_l1 {
            return Err(Status::invalid_argument(
                "IVF l1_index mismatch between index and params",
            ));
        }
        if has_l1 {
            let Some(IndexParams::Ivf(inner)) = params.l1_index.as_deref() else {
                return Err(Status::invalid_argument(
                    "IVF l1_index must be IVF when present",
                ));
            };
            if inner.n_list.max(1) != l1_n_list {
                return Err(Status::invalid_argument(
                    "IVF l1_n_list mismatch between index and params",
                ));
            }
        }

        let centroid_data = storage.read_segment(SEG_CENTROIDS)?;
        let centroids = segment_array_f32(centroid_data)?;
        if centroids.len() != n_list * dim {
            return Err(Status::io_error("IVF centroids length mismatch"));
        }

        let mut lists = Vec::with_capacity(n_list);
        for i in 0..n_list {
            let start = (offsets[i] / 4) as usize;
            let end = (offsets[i + 1] / 4) as usize;
            lists.push(IvfList { start, end });
        }

        let list_data = if use_soar {
            None
        } else {
            let list_data = storage.read_segment(SEG_LISTS)?;
            Some(segment_array_u32(list_data)?)
        };

        let keys_data = storage.read_segment(SEG_KEYS)?;
        let keys = segment_array_u64(keys_data)?;
        if keys.len() != n {
            return Err(Status::io_error("IVF keys length mismatch"));
        }

        let vec_data = storage.read_segment(SEG_VECTORS)?;
        let vectors = if quantize == QuantizeType::Undefined {
            let vectors = segment_array_f32(vec_data)?;
            if vectors.len() != n * dim {
                return Err(Status::io_error("IVF vectors length mismatch"));
            }
            IvfVectorStorage::F32(vectors)
        } else {
            let expected = n
                .checked_mul(vec_bytes)
                .ok_or_else(|| Status::io_error("IVF vector segment overflow"))?;
            if vec_data.as_slice().len() != expected {
                return Err(Status::io_error("IVF quantized vector length mismatch"));
            }
            IvfVectorStorage::Quantized {
                bytes: vec_data,
                quantize,
                stride: vec_bytes,
            }
        };

        Ok(IvfSearcher {
            centroids,
            n_list,
            dim,
            keys,
            vectors,
            list_data,
            lists,
            metric: make_metric(params.metric),
            count: n,
            use_soar,
            l1_centroids: if has_l1 {
                Some(segment_array_f32(storage.read_segment(SEG_L1_CENTROIDS)?)?)
            } else {
                None
            },
            l1_offsets: if has_l1 {
                Some(segment_array_u64(storage.read_segment(SEG_L1_OFFSETS)?)?)
            } else {
                None
            },
            l1_n_list,
        })
    }

    fn get_centroid(&self, i: usize) -> &[f32] {
        &self.centroids.as_slice()[i * self.dim..(i + 1) * self.dim]
    }

    fn distance_to_vector(&self, query: &[f32], query_sq_norm: f32, i: usize) -> f32 {
        match &self.vectors {
            IvfVectorStorage::F32(vectors) => {
                let start = i * self.dim;
                self.metric
                    .distance(query, &vectors.as_slice()[start..start + self.dim])
            }
            IvfVectorStorage::Quantized {
                bytes,
                quantize,
                stride,
            } => {
                let mt = self.metric.metric_type();
                let off = i * (*stride);
                distance_to_quantized_with_query_sq_norm(
                    mt,
                    query,
                    query_sq_norm,
                    &bytes.as_slice()[off..off + *stride],
                    self.dim,
                    *quantize,
                )
            }
        }
    }

    fn topk_by_distance(mut dists: Vec<(usize, f32)>, k: usize) -> Vec<usize> {
        let k = k.min(dists.len());
        if k == 0 {
            return Vec::new();
        }
        if k == dists.len() {
            dists.sort_by(|a, b| a.1.partial_cmp(&b.1).unwrap_or(std::cmp::Ordering::Equal));
            return dists.into_iter().map(|(i, _)| i).collect();
        }

        // Partition so the smallest k elements are in the first k positions (unordered),
        // then sort that prefix for stable probe ordering.
        let nth = k - 1;
        dists.select_nth_unstable_by(nth, |a, b| {
            a.1.partial_cmp(&b.1).unwrap_or(std::cmp::Ordering::Equal)
        });
        dists.truncate(k);
        dists.sort_by(|a, b| a.1.partial_cmp(&b.1).unwrap_or(std::cmp::Ordering::Equal));
        dists.into_iter().map(|(i, _)| i).collect()
    }

    /// Find n_probe nearest centroids
    fn nearest_centroids(&self, query: &[f32], n_probe: usize) -> Vec<usize> {
        let dists: Vec<(usize, f32)> = (0..self.n_list)
            .map(|i| (i, self.metric.distance(query, self.get_centroid(i))))
            .collect();
        Self::topk_by_distance(dists, n_probe)
    }

    pub fn search(
        &self,
        query: &[f32],
        topk: usize,
        n_probe: usize,
        filter: Option<&dyn DocFilter>,
    ) -> ZResult<Vec<(u64, f32)>> {
        if query.len() != self.dim {
            return Err(Status::invalid_argument(format!(
                "query dim {} != index dim {}",
                query.len(),
                self.dim
            )));
        }

        let mt = self.metric.metric_type();
        let q2 = if matches!(
            mt,
            finch_types::MetricType::Cosine | finch_types::MetricType::MipsL2
        ) {
            query.iter().take(self.dim).map(|v| v * v).sum::<f32>()
        } else {
            0.0
        };

        let probe_cells = self.nearest_centroids(query, n_probe);
        let mut heap = TopkHeap::new(topk);
        let keys = self.keys.as_slice();

        for cell_idx in probe_cells {
            let list = &self.lists[cell_idx];
            if let (Some(l1_centroids), Some(l1_offsets)) = (&self.l1_centroids, &self.l1_offsets) {
                let inner_probe = (n_probe / 3).max(1).min(self.l1_n_list);
                let base = cell_idx * self.l1_n_list * self.dim;
                let off_base = cell_idx * (self.l1_n_list + 1);
                let l1_c = l1_centroids.as_slice();
                let l1_o = l1_offsets.as_slice();
                let dists: Vec<(usize, f32)> = (0..self.l1_n_list)
                    .filter_map(|j| {
                        let start = l1_o[off_base + j] as usize;
                        let end = l1_o[off_base + j + 1] as usize;
                        if start >= end {
                            return None;
                        }
                        let c = &l1_c[base + j * self.dim..base + (j + 1) * self.dim];
                        Some((j, self.metric.distance(query, c)))
                    })
                    .collect();
                let inner_cells = Self::topk_by_distance(dists, inner_probe);

                for j in inner_cells {
                    let mut start = l1_o[off_base + j] as usize;
                    let mut end = l1_o[off_base + j + 1] as usize;
                    start = start.max(list.start).min(list.end);
                    end = end.max(list.start).min(list.end);
                    if start >= end {
                        continue;
                    }
                    for (node_idx, &key) in keys.iter().enumerate().take(end).skip(start) {
                        let allowed = doc_filter_allows(filter, key)?;
                        if !allowed {
                            continue;
                        }
                        let d = self.distance_to_vector(query, q2, node_idx);
                        heap.push(d, key);
                    }
                }
            } else if self.use_soar {
                for (node_idx, &key) in keys.iter().enumerate().take(list.end).skip(list.start) {
                    let allowed = doc_filter_allows(filter, key)?;
                    if !allowed {
                        continue;
                    }
                    let d = self.distance_to_vector(query, q2, node_idx);
                    heap.push(d, key);
                }
            } else {
                let Some(list_data) = &self.list_data else {
                    return Err(Status::internal("IVF missing list_data"));
                };
                let ld = list_data.as_slice();
                for &node_idx in &ld[list.start..list.end] {
                    let key = keys[node_idx as usize];
                    let allowed = doc_filter_allows(filter, key)?;
                    if !allowed {
                        continue;
                    }
                    let d = self.distance_to_vector(query, q2, node_idx as usize);
                    heap.push(d, key);
                }
            }
        }

        Ok(heap.into_sorted())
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
    use super::super::flat::MemoryStorage;
    use super::*;
    use finch_types::{MetricType, QuantizeType};

    #[test]
    fn test_topk_by_distance_matches_full_sort() {
        let dists = vec![
            (0usize, 3.0f32),
            (1usize, 1.0f32),
            (2usize, 2.0f32),
            (3usize, 0.5f32),
            (4usize, 4.0f32),
        ];
        let k = 3;
        let got = IvfSearcher::topk_by_distance(dists.clone(), k);
        let mut full = dists.clone();
        full.sort_by(|a, b| a.1.partial_cmp(&b.1).unwrap_or(std::cmp::Ordering::Equal));
        let want: Vec<usize> = full.into_iter().take(k).map(|(i, _)| i).collect();
        assert_eq!(got, want);
    }

    #[test]
    fn test_ivf_build_search() {
        let params = IvfIndexParams {
            n_list: 2,
            n_iters: 5,
            use_soar: false,
            l1_index: None,
            metric: MetricType::L2,
            quantize: finch_types::QuantizeType::Undefined,
        };
        let dim = 4;
        let mut builder = IvfBuilder::new(dim, params.clone());

        let keys: Vec<u64> = (1..=10).collect();
        let vecs: Vec<Vec<f32>> = (0..10).map(|i| vec![i as f32, 0.0, 0.0, 0.0]).collect();
        let vec_refs: Vec<&[f32]> = vecs.iter().map(|v| v.as_slice()).collect();
        builder.add_batch(&keys, &vec_refs).unwrap();
        builder.train().unwrap();

        let mut storage = MemoryStorage::new();
        builder.dump(&mut storage).unwrap();

        let searcher = IvfSearcher::load(&storage, &params).unwrap();
        let results = searcher.search(&[5.0, 0.0, 0.0, 0.0], 3, 2, None).unwrap();
        assert!(!results.is_empty());
    }

    #[test]
    fn test_ivf_build_search_soar_quantized_int8() {
        let params = IvfIndexParams {
            n_list: 2,
            n_iters: 5,
            use_soar: true,
            l1_index: None,
            metric: MetricType::L2,
            quantize: QuantizeType::Int8,
        };
        let dim = 4;
        let mut builder = IvfBuilder::new(dim, params.clone());

        let keys: Vec<u64> = (1..=10).collect();
        let vecs: Vec<Vec<f32>> = (0..10).map(|i| vec![i as f32, 0.0, 0.0, 0.0]).collect();
        let vec_refs: Vec<&[f32]> = vecs.iter().map(|v| v.as_slice()).collect();
        builder.add_batch(&keys, &vec_refs).unwrap();
        builder.train().unwrap();

        let mut storage = MemoryStorage::new();
        builder.dump(&mut storage).unwrap();

        let searcher = IvfSearcher::load(&storage, &params).unwrap();
        let results = searcher.search(&[5.0, 0.0, 0.0, 0.0], 3, 2, None).unwrap();
        assert!(!results.is_empty());
    }

    #[test]
    fn test_ivf_composite_l1_build_search() {
        let inner = IvfIndexParams {
            n_list: 2,
            n_iters: 3,
            use_soar: true,
            l1_index: None,
            metric: MetricType::L2,
            quantize: QuantizeType::Undefined,
        };
        let params = IvfIndexParams {
            n_list: 2,
            n_iters: 3,
            use_soar: true,
            l1_index: Some(Box::new(IndexParams::Ivf(inner))),
            metric: MetricType::L2,
            quantize: QuantizeType::Undefined,
        };
        let dim = 4;
        let mut builder = IvfBuilder::new(dim, params.clone());

        let keys: Vec<u64> = (1..=50).collect();
        let vecs: Vec<Vec<f32>> = (0..50)
            .map(|i| vec![(i % 10) as f32, 0.0, 0.0, 0.0])
            .collect();
        let vec_refs: Vec<&[f32]> = vecs.iter().map(|v| v.as_slice()).collect();
        builder.add_batch(&keys, &vec_refs).unwrap();
        builder.train().unwrap();

        let mut storage = MemoryStorage::new();
        builder.dump(&mut storage).unwrap();

        let searcher = IvfSearcher::load(&storage, &params).unwrap();
        let results = searcher.search(&[5.0, 0.0, 0.0, 0.0], 5, 2, None).unwrap();
        assert!(!results.is_empty());
    }
}
