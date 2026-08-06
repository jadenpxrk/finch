use super::*;

impl PersistedSegment {
    pub fn compute_dense_distances_by_doc_ids(
        &self,
        field: &str,
        query: &[f32],
        metric: MetricType,
        doc_ids: &[u64],
    ) -> ZResult<Vec<Option<f32>>> {
        self.forward_store
            .read()
            .compute_dense_distance_by_doc_ids(field, query, metric, doc_ids)
    }

    /// Search dense vector field with optional delete + expr filter.
    /// Falls back to brute-force scan when no vector index exists.
    pub fn search_vectors(
        &self,
        field: &str,
        query: &[f32],
        topk: usize,
        ef_or_nprobe: Option<u32>,
        force_linear: bool,
        delete_bitmap: Arc<roaring::RoaringTreemap>,
        filter_expr: Option<&FilterExpr>,
        metric: MetricType,
    ) -> ZResult<Vec<(u64, f32)>> {
        let index = self.vector_indexes.read().get(field).cloned();

        match index {
            Some(index) if !force_linear => {
                if let Some(expr) = filter_expr {
                    let plan = self.invert_prefilter_plan(expr)?;

                    // if the inverted allowlist is very small, bypass the
                    // ANN index and brute-force only over those doc IDs.
                    let cfg = crate::config::global_config();
                    // use logical row count (doc_count), not doc_id span.
                    let bf_threshold =
                        (self.doc_count as f64 * cfg.brute_force_by_keys_ratio as f64) as u64;
                    if plan.exact {
                        if let Some(al) = plan.allowlist.as_ref() {
                            if al.len() <= bf_threshold {
                                let ids: Vec<u64> = al
                                    .iter()
                                    .filter(|id| !delete_bitmap.contains(*id))
                                    .collect();
                                if !ids.is_empty() {
                                    let dists = self.compute_dense_distances_by_doc_ids(
                                        field, query, metric, &ids,
                                    )?;
                                    let mut out: Vec<(u64, f32)> = Vec::new();
                                    for (id, d) in ids.into_iter().zip(dists.into_iter()) {
                                        if let Some(d) = d {
                                            out.push((id, d));
                                        }
                                    }
                                    out.sort_by(|a, b| {
                                        a.1.partial_cmp(&b.1).unwrap_or(std::cmp::Ordering::Equal)
                                    });
                                    out.truncate(topk);
                                    return Ok(out);
                                }
                            }
                        }
                    }

                    let forward = self.forward_store.read().clone();
                    let delete_clone = delete_bitmap.clone();
                    let expr_clone = expr.clone();
                    let needs_row_id = filter_expr_uses_local_row_id(expr);
                    let forward_for_row_id = forward.clone();
                    let row_id_for_doc_id: Option<RowIdFn> = if needs_row_id {
                        Some(Arc::new(move |id: u64| {
                            forward_for_row_id.row_index_of_doc_id(id)
                        }))
                    } else {
                        None
                    };
                    let doc_fetch = Arc::new(move |id: u64| {
                        Ok(forward.get_by_doc_ids(&[id])?.into_iter().next().flatten())
                    });
                    if let Some(bm) = plan.allowlist {
                        let bm = Arc::new(bm);
                        if plan.exact {
                            let filter = BitmapDocFilter::new(bm, delete_clone);
                            index.search(query, topk, ef_or_nprobe, Some(&filter))
                        } else {
                            let filter = BitmapExprDocFilter::new(
                                bm,
                                expr_clone,
                                doc_fetch,
                                delete_clone,
                                row_id_for_doc_id.clone(),
                            );
                            index.search(query, topk, ef_or_nprobe, Some(&filter))
                        }
                    } else {
                        let filter = ExprDocFilter::new(
                            expr_clone,
                            doc_fetch,
                            delete_clone,
                            row_id_for_doc_id,
                        );
                        index.search(query, topk, ef_or_nprobe, Some(&filter))
                    }
                } else {
                    if delete_bitmap.is_empty() {
                        index.search(query, topk, ef_or_nprobe, None)
                    } else {
                        let filter = DeletedDocFilter::new(delete_bitmap, None);
                        index.search(query, topk, ef_or_nprobe, Some(&filter))
                    }
                }
            }
            None => self.search_brute_force(field, query, topk, delete_bitmap, filter_expr, metric),
            Some(_) => {
                self.search_brute_force(field, query, topk, delete_bitmap, filter_expr, metric)
            }
        }
    }

    /// Search binary vector field (u32 words) using Hamming distance.
    pub fn search_binary_vectors_u32(
        &self,
        field: &str,
        query: &[u32],
        topk: usize,
        force_linear: bool,
        delete_bitmap: Arc<roaring::RoaringTreemap>,
        filter_expr: Option<&FilterExpr>,
    ) -> ZResult<Vec<(u64, f32)>> {
        let index = self.vector_indexes.read().get(field).cloned();
        match index {
            Some(index) if !force_linear => {
                let VectorIndex::FlatBinary32(index) = index.as_ref() else {
                    return Err(Status::invalid_argument(
                        "binary32 field indexed with non-binary index",
                    ));
                };
                if let Some(expr) = filter_expr {
                    let plan = self.invert_prefilter_plan(expr)?;

                    let cfg = crate::config::global_config();
                    // use logical row count (doc_count), not doc_id span.
                    let bf_threshold =
                        (self.doc_count as f64 * cfg.brute_force_by_keys_ratio as f64) as u64;
                    if plan.exact {
                        if let Some(al) = plan.allowlist.as_ref() {
                            if al.len() <= bf_threshold {
                                let ids: Vec<u64> = al
                                    .iter()
                                    .filter(|id| !delete_bitmap.contains(*id))
                                    .collect();
                                if !ids.is_empty() {
                                    let docs = self.forward_store.read().get_by_doc_ids(&ids)?;
                                    let mut candidates: Vec<(u64, f32)> = Vec::new();
                                    for (id, maybe_doc) in ids.iter().zip(docs.iter()) {
                                        let Some(doc) = maybe_doc else {
                                            continue;
                                        };
                                        if let Some(vec) = doc.get_vec_u32(field) {
                                            let dist = compute_hamming_u32(vec, query);
                                            candidates.push((*id, dist));
                                        }
                                    }
                                    candidates.sort_by(|a, b| {
                                        a.1.partial_cmp(&b.1).unwrap_or(std::cmp::Ordering::Equal)
                                    });
                                    candidates.truncate(topk);
                                    return Ok(candidates);
                                }
                            }
                        }
                    }

                    let forward = self.forward_store.read().clone();
                    let delete_clone = delete_bitmap.clone();
                    let expr_clone = expr.clone();
                    let needs_row_id = filter_expr_uses_local_row_id(expr);
                    let forward_for_row_id = forward.clone();
                    let row_id_for_doc_id: Option<RowIdFn> = if needs_row_id {
                        Some(Arc::new(move |id: u64| {
                            forward_for_row_id.row_index_of_doc_id(id)
                        }))
                    } else {
                        None
                    };
                    let doc_fetch = Arc::new(move |id: u64| {
                        Ok(forward.get_by_doc_ids(&[id])?.into_iter().next().flatten())
                    });
                    if let Some(bm) = plan.allowlist {
                        let bm = Arc::new(bm);
                        if plan.exact {
                            let filter = BitmapDocFilter::new(bm, delete_clone);
                            index.search(query, topk, Some(&filter))
                        } else {
                            let filter = BitmapExprDocFilter::new(
                                bm,
                                expr_clone,
                                doc_fetch,
                                delete_clone,
                                row_id_for_doc_id.clone(),
                            );
                            index.search(query, topk, Some(&filter))
                        }
                    } else {
                        let filter = ExprDocFilter::new(
                            expr_clone,
                            doc_fetch,
                            delete_clone,
                            row_id_for_doc_id,
                        );
                        index.search(query, topk, Some(&filter))
                    }
                } else {
                    if delete_bitmap.is_empty() {
                        index.search(query, topk, None)
                    } else {
                        let filter = DeletedDocFilter::new(delete_bitmap, None);
                        index.search(query, topk, Some(&filter))
                    }
                }
            }
            _ => self.search_binary_u32_brute_force(field, query, topk, delete_bitmap, filter_expr),
        }
    }

    /// Search binary vector field (u64 words) using Hamming distance.
    pub fn search_binary_vectors_u64(
        &self,
        field: &str,
        query: &[u64],
        topk: usize,
        force_linear: bool,
        delete_bitmap: Arc<roaring::RoaringTreemap>,
        filter_expr: Option<&FilterExpr>,
    ) -> ZResult<Vec<(u64, f32)>> {
        let index = self.vector_indexes.read().get(field).cloned();
        match index {
            Some(index) if !force_linear => {
                let VectorIndex::FlatBinary64(index) = index.as_ref() else {
                    return Err(Status::invalid_argument(
                        "binary64 field indexed with non-binary index",
                    ));
                };
                if let Some(expr) = filter_expr {
                    let plan = self.invert_prefilter_plan(expr)?;

                    let cfg = crate::config::global_config();
                    // use logical row count (doc_count), not doc_id span.
                    let bf_threshold =
                        (self.doc_count as f64 * cfg.brute_force_by_keys_ratio as f64) as u64;
                    if plan.exact {
                        if let Some(al) = plan.allowlist.as_ref() {
                            if al.len() <= bf_threshold {
                                let ids: Vec<u64> = al
                                    .iter()
                                    .filter(|id| !delete_bitmap.contains(*id))
                                    .collect();
                                if !ids.is_empty() {
                                    let docs = self.forward_store.read().get_by_doc_ids(&ids)?;
                                    let mut candidates: Vec<(u64, f32)> = Vec::new();
                                    for (id, maybe_doc) in ids.iter().zip(docs.iter()) {
                                        let Some(doc) = maybe_doc else {
                                            continue;
                                        };
                                        if let Some(vec) = doc.get_vec_u64(field) {
                                            let dist = compute_hamming_u64(vec, query);
                                            candidates.push((*id, dist));
                                        }
                                    }
                                    candidates.sort_by(|a, b| {
                                        a.1.partial_cmp(&b.1).unwrap_or(std::cmp::Ordering::Equal)
                                    });
                                    candidates.truncate(topk);
                                    return Ok(candidates);
                                }
                            }
                        }
                    }

                    let forward = self.forward_store.read().clone();
                    let delete_clone = delete_bitmap.clone();
                    let expr_clone = expr.clone();
                    let needs_row_id = filter_expr_uses_local_row_id(expr);
                    let forward_for_row_id = forward.clone();
                    let row_id_for_doc_id: Option<RowIdFn> = if needs_row_id {
                        Some(Arc::new(move |id: u64| {
                            forward_for_row_id.row_index_of_doc_id(id)
                        }))
                    } else {
                        None
                    };
                    let doc_fetch = Arc::new(move |id: u64| {
                        Ok(forward.get_by_doc_ids(&[id])?.into_iter().next().flatten())
                    });
                    if let Some(bm) = plan.allowlist {
                        let bm = Arc::new(bm);
                        if plan.exact {
                            let filter = BitmapDocFilter::new(bm, delete_clone);
                            index.search(query, topk, Some(&filter))
                        } else {
                            let filter = BitmapExprDocFilter::new(
                                bm,
                                expr_clone,
                                doc_fetch,
                                delete_clone,
                                row_id_for_doc_id.clone(),
                            );
                            index.search(query, topk, Some(&filter))
                        }
                    } else {
                        let filter = ExprDocFilter::new(
                            expr_clone,
                            doc_fetch,
                            delete_clone,
                            row_id_for_doc_id,
                        );
                        index.search(query, topk, Some(&filter))
                    }
                } else {
                    if delete_bitmap.is_empty() {
                        index.search(query, topk, None)
                    } else {
                        let filter = DeletedDocFilter::new(delete_bitmap, None);
                        index.search(query, topk, Some(&filter))
                    }
                }
            }
            _ => self.search_binary_u64_brute_force(field, query, topk, delete_bitmap, filter_expr),
        }
    }

    fn search_binary_u32_brute_force(
        &self,
        field: &str,
        query: &[u32],
        topk: usize,
        delete_bitmap: Arc<roaring::RoaringTreemap>,
        filter_expr: Option<&FilterExpr>,
    ) -> ZResult<Vec<(u64, f32)>> {
        let cfg = crate::config::global_config();
        let bf_threshold = (self.doc_count as f64 * cfg.brute_force_by_keys_ratio as f64) as u64;
        let all_doc_ids = self.forward_store.read().all_doc_ids();

        let (ids, skip_expr_eval) = if let Some(expr) = filter_expr {
            let plan = self.invert_prefilter_plan(expr)?;
            if plan.exact {
                if let Some(al) = plan.allowlist {
                    if al.len() <= bf_threshold {
                        (al.iter().collect::<Vec<u64>>(), true)
                    } else {
                        (all_doc_ids, false)
                    }
                } else {
                    (all_doc_ids, false)
                }
            } else {
                (all_doc_ids, false)
            }
        } else {
            (all_doc_ids, false)
        };

        let docs = self.forward_store.read().get_by_doc_ids(&ids)?;
        let needs_row_id = filter_expr.is_some_and(filter_expr_uses_local_row_id);
        let forward_for_row_id = self.forward_store.read().clone();

        let mut candidates: Vec<(u64, f32)> = Vec::new();
        for (id, maybe_doc) in ids.iter().zip(docs.iter()) {
            if delete_bitmap.contains(*id) {
                continue;
            }
            if let Some(doc) = maybe_doc {
                if !skip_expr_eval {
                    if let Some(expr) = filter_expr {
                        let row_id = if needs_row_id {
                            forward_for_row_id.row_index_of_doc_id(*id)
                        } else {
                            None
                        };
                        if !DocFilterEvaluator::passes(expr, doc, None, row_id) {
                            continue;
                        }
                    }
                }
                if let Some(vec) = doc.get_vec_u32(field) {
                    let dist = compute_hamming_u32(vec, query);
                    candidates.push((*id, dist));
                }
            }
        }

        candidates.sort_by(|a, b| a.1.partial_cmp(&b.1).unwrap_or(std::cmp::Ordering::Equal));
        candidates.truncate(topk);
        Ok(candidates)
    }

    fn search_binary_u64_brute_force(
        &self,
        field: &str,
        query: &[u64],
        topk: usize,
        delete_bitmap: Arc<roaring::RoaringTreemap>,
        filter_expr: Option<&FilterExpr>,
    ) -> ZResult<Vec<(u64, f32)>> {
        let cfg = crate::config::global_config();
        let bf_threshold = (self.doc_count as f64 * cfg.brute_force_by_keys_ratio as f64) as u64;
        let all_doc_ids = self.forward_store.read().all_doc_ids();

        let (ids, skip_expr_eval) = if let Some(expr) = filter_expr {
            let plan = self.invert_prefilter_plan(expr)?;
            if plan.exact {
                if let Some(al) = plan.allowlist {
                    if al.len() <= bf_threshold {
                        (al.iter().collect::<Vec<u64>>(), true)
                    } else {
                        (all_doc_ids, false)
                    }
                } else {
                    (all_doc_ids, false)
                }
            } else {
                (all_doc_ids, false)
            }
        } else {
            (all_doc_ids, false)
        };

        let docs = self.forward_store.read().get_by_doc_ids(&ids)?;
        let needs_row_id = filter_expr.is_some_and(filter_expr_uses_local_row_id);
        let forward_for_row_id = self.forward_store.read().clone();

        let mut candidates: Vec<(u64, f32)> = Vec::new();
        for (id, maybe_doc) in ids.iter().zip(docs.iter()) {
            if delete_bitmap.contains(*id) {
                continue;
            }
            if let Some(doc) = maybe_doc {
                if !skip_expr_eval {
                    if let Some(expr) = filter_expr {
                        let row_id = if needs_row_id {
                            forward_for_row_id.row_index_of_doc_id(*id)
                        } else {
                            None
                        };
                        if !DocFilterEvaluator::passes(expr, doc, None, row_id) {
                            continue;
                        }
                    }
                }
                if let Some(vec) = doc.get_vec_u64(field) {
                    let dist = compute_hamming_u64(vec, query);
                    candidates.push((*id, dist));
                }
            }
        }

        candidates.sort_by(|a, b| a.1.partial_cmp(&b.1).unwrap_or(std::cmp::Ordering::Equal));
        candidates.truncate(topk);
        Ok(candidates)
    }

    /// Search sparse vector field; falls back to brute-force scan when no index.
    pub fn search_sparse_vectors(
        &self,
        field: &str,
        query: &SparseVector,
        topk: usize,
        ef_or_nprobe: Option<u32>,
        force_linear: bool,
        delete_bitmap: Arc<roaring::RoaringTreemap>,
        filter_expr: Option<&FilterExpr>,
    ) -> ZResult<Vec<(u64, f32)>> {
        let index = self.vector_indexes.read().get(field).cloned();

        match index {
            Some(index) if !force_linear => {
                if let Some(expr) = filter_expr {
                    let plan = self.invert_prefilter_plan(expr)?;

                    let cfg = crate::config::global_config();
                    let bf_threshold =
                        (self.doc_count as f64 * cfg.brute_force_by_keys_ratio as f64) as u64;
                    if plan.exact {
                        if let Some(al) = plan.allowlist.as_ref() {
                            if al.len() <= bf_threshold {
                                let ids: Vec<u64> = al
                                    .iter()
                                    .filter(|id| !delete_bitmap.contains(*id))
                                    .collect();
                                if !ids.is_empty() {
                                    let docs = self.forward_store.read().get_by_doc_ids(&ids)?;
                                    let mut candidates: Vec<(u64, f32)> = Vec::new();
                                    for (id, maybe_doc) in ids.iter().zip(docs.iter()) {
                                        let Some(doc) = maybe_doc else {
                                            continue;
                                        };
                                        if let Some((indices, values)) = doc.get_sparse_f32(field) {
                                            let sv = SparseVector::new(
                                                indices.to_vec(),
                                                values.to_vec(),
                                            );
                                            let score = -query.dot(&sv);
                                            candidates.push((*id, score));
                                        }
                                    }
                                    candidates.sort_by(|a, b| {
                                        a.1.partial_cmp(&b.1).unwrap_or(std::cmp::Ordering::Equal)
                                    });
                                    candidates.truncate(topk);
                                    return Ok(candidates);
                                }
                            }
                        }
                    }

                    let forward = self.forward_store.read().clone();
                    let delete_clone = delete_bitmap.clone();
                    let expr_clone = expr.clone();
                    let needs_row_id = filter_expr_uses_local_row_id(expr);
                    let forward_for_row_id = forward.clone();
                    let row_id_for_doc_id: Option<RowIdFn> = if needs_row_id {
                        Some(Arc::new(move |id: u64| {
                            forward_for_row_id.row_index_of_doc_id(id)
                        }))
                    } else {
                        None
                    };
                    let doc_fetch = Arc::new(move |id: u64| {
                        Ok(forward.get_by_doc_ids(&[id])?.into_iter().next().flatten())
                    });
                    if let Some(bm) = plan.allowlist {
                        let bm = Arc::new(bm);
                        if plan.exact {
                            let filter = BitmapDocFilter::new(bm, delete_clone);
                            index.search_sparse(query, topk, ef_or_nprobe, Some(&filter))
                        } else {
                            let filter = BitmapExprDocFilter::new(
                                bm,
                                expr_clone,
                                doc_fetch,
                                delete_clone,
                                row_id_for_doc_id.clone(),
                            );
                            index.search_sparse(query, topk, ef_or_nprobe, Some(&filter))
                        }
                    } else {
                        let filter = ExprDocFilter::new(
                            expr_clone,
                            doc_fetch,
                            delete_clone,
                            row_id_for_doc_id,
                        );
                        index.search_sparse(query, topk, ef_or_nprobe, Some(&filter))
                    }
                } else {
                    if delete_bitmap.is_empty() {
                        index.search_sparse(query, topk, ef_or_nprobe, None)
                    } else {
                        let filter = DeletedDocFilter::new(delete_bitmap, None);
                        index.search_sparse(query, topk, ef_or_nprobe, Some(&filter))
                    }
                }
            }
            None => self.search_sparse_brute_force(field, query, topk, delete_bitmap, filter_expr),
            Some(_) => {
                self.search_sparse_brute_force(field, query, topk, delete_bitmap, filter_expr)
            }
        }
    }

    /// Brute-force dense scan over the forward store using the field's metric.
    fn search_brute_force(
        &self,
        field: &str,
        query: &[f32],
        topk: usize,
        delete_bitmap: Arc<roaring::RoaringTreemap>,
        filter_expr: Option<&FilterExpr>,
        metric: MetricType,
    ) -> ZResult<Vec<(u64, f32)>> {
        let cfg = crate::config::global_config();
        let bf_threshold = (self.doc_count as f64 * cfg.brute_force_by_keys_ratio as f64) as u64;
        let all_doc_ids = self.forward_store.read().all_doc_ids();

        let (ids, skip_expr_eval) = if let Some(expr) = filter_expr {
            let plan = self.invert_prefilter_plan(expr)?;
            if plan.exact {
                if let Some(al) = plan.allowlist {
                    if al.len() <= bf_threshold {
                        (al.iter().collect::<Vec<u64>>(), true)
                    } else {
                        (all_doc_ids, false)
                    }
                } else {
                    (all_doc_ids, false)
                }
            } else {
                (all_doc_ids, false)
            }
        } else {
            (all_doc_ids, false)
        };

        let docs = self.forward_store.read().get_by_doc_ids(&ids)?;
        let needs_row_id = filter_expr.is_some_and(filter_expr_uses_local_row_id);
        let forward_for_row_id = self.forward_store.read().clone();

        let mut candidates: Vec<(u64, f32)> = Vec::new();
        for (id, maybe_doc) in ids.iter().zip(docs.iter()) {
            if delete_bitmap.contains(*id) {
                continue;
            }
            if let Some(doc) = maybe_doc {
                if !skip_expr_eval {
                    if let Some(expr) = filter_expr {
                        let row_id = if needs_row_id {
                            forward_for_row_id.row_index_of_doc_id(*id)
                        } else {
                            None
                        };
                        if !DocFilterEvaluator::passes(expr, doc, None, row_id) {
                            continue;
                        }
                    }
                }
                if let Some(vec) = doc.get_vec_f32(field) {
                    let dist = compute_distance(vec, query, metric);
                    candidates.push((*id, dist));
                }
            }
        }

        candidates.sort_by(|a, b| a.1.partial_cmp(&b.1).unwrap_or(std::cmp::Ordering::Equal));
        candidates.truncate(topk);
        Ok(candidates)
    }

    /// Brute-force sparse scan over the forward store (neg inner product).
    fn search_sparse_brute_force(
        &self,
        field: &str,
        query: &SparseVector,
        topk: usize,
        delete_bitmap: Arc<roaring::RoaringTreemap>,
        filter_expr: Option<&FilterExpr>,
    ) -> ZResult<Vec<(u64, f32)>> {
        let cfg = crate::config::global_config();
        let bf_threshold = (self.doc_count as f64 * cfg.brute_force_by_keys_ratio as f64) as u64;
        let all_doc_ids = self.forward_store.read().all_doc_ids();

        let (ids, skip_expr_eval) = if let Some(expr) = filter_expr {
            let plan = self.invert_prefilter_plan(expr)?;
            if plan.exact {
                if let Some(al) = plan.allowlist {
                    if al.len() <= bf_threshold {
                        (al.iter().collect::<Vec<u64>>(), true)
                    } else {
                        (all_doc_ids, false)
                    }
                } else {
                    (all_doc_ids, false)
                }
            } else {
                (all_doc_ids, false)
            }
        } else {
            (all_doc_ids, false)
        };

        let docs = self.forward_store.read().get_by_doc_ids(&ids)?;
        let needs_row_id = filter_expr.is_some_and(filter_expr_uses_local_row_id);
        let forward_for_row_id = self.forward_store.read().clone();

        let mut candidates: Vec<(u64, f32)> = Vec::new();
        for (id, maybe_doc) in ids.iter().zip(docs.iter()) {
            if delete_bitmap.contains(*id) {
                continue;
            }
            if let Some(doc) = maybe_doc {
                if !skip_expr_eval {
                    if let Some(expr) = filter_expr {
                        let row_id = if needs_row_id {
                            forward_for_row_id.row_index_of_doc_id(*id)
                        } else {
                            None
                        };
                        if !DocFilterEvaluator::passes(expr, doc, None, row_id) {
                            continue;
                        }
                    }
                }
                if let Some((indices, values)) = doc.get_sparse_f32(field) {
                    let sv = SparseVector::new(indices.to_vec(), values.to_vec());
                    // Neg inner product: smaller = more similar
                    let score = -query.dot(&sv);
                    candidates.push((*id, score));
                }
            }
        }

        candidates.sort_by(|a, b| a.1.partial_cmp(&b.1).unwrap_or(std::cmp::Ordering::Equal));
        candidates.truncate(topk);
        Ok(candidates)
    }

    /// Fetch docs by doc_ids
    pub fn fetch_docs(&self, doc_ids: &[u64]) -> ZResult<Vec<Option<Doc>>> {
        self.forward_store.read().get_by_doc_ids(doc_ids)
    }
}

/// Compute distance between two dense vectors according to the given metric.
/// Lower is better (more similar) in all cases.
pub fn compute_distance(a: &[f32], b: &[f32], metric: MetricType) -> f32 {
    match metric {
        MetricType::InnerProduct => {
            // Neg inner product so smaller = more similar
            -a.iter().zip(b.iter()).map(|(x, y)| x * y).sum::<f32>()
        }
        MetricType::MipsL2 => {
            // localized spherical injection (e2=0.0)
            //   dist = 2 - 2 * ip(a,b) / max(||a||^2, ||b||^2)
            let mut ip = 0.0f32;
            let mut u2 = 0.0f32;
            let mut v2 = 0.0f32;
            for (x, y) in a.iter().zip(b.iter()) {
                ip += x * y;
                u2 += x * x;
                v2 += y * y;
            }
            let denom = u2.max(v2);
            2.0 - 2.0 * ip / denom
        }
        MetricType::Cosine => {
            let dot: f32 = a.iter().zip(b.iter()).map(|(x, y)| x * y).sum();
            let na: f32 = a.iter().map(|x| x * x).sum::<f32>().sqrt();
            let nb: f32 = b.iter().map(|x| x * x).sum::<f32>().sqrt();
            let denom = na * nb;
            if denom == 0.0 {
                0.0
            } else {
                1.0 - dot / denom
            }
        }
        MetricType::Hamming => {
            // Interpret the f32 payloads as raw bytes (finch-core metric parity).
            let a_bytes: &[u8] =
                unsafe { std::slice::from_raw_parts(a.as_ptr() as *const u8, a.len() * 4) };
            let b_bytes: &[u8] =
                unsafe { std::slice::from_raw_parts(b.as_ptr() as *const u8, b.len() * 4) };
            let n = a_bytes.len().min(b_bytes.len());
            let mut acc: u32 = 0;
            for i in 0..n {
                acc = acc.wrapping_add((a_bytes[i] ^ b_bytes[i]).count_ones());
            }
            acc as f32
        }
        // L2 (default) and Undefined fall back to squared Euclidean.
        _ => a.iter().zip(b.iter()).map(|(x, y)| (x - y) * (x - y)).sum(),
    }
}

/// Hamming distance between two u32-word binary vectors (smaller is more similar).
pub fn compute_hamming_u32(a: &[u32], b: &[u32]) -> f32 {
    let n = a.len().min(b.len());
    let mut acc: u32 = 0;
    for i in 0..n {
        acc = acc.wrapping_add((a[i] ^ b[i]).count_ones());
    }
    acc as f32
}

/// Hamming distance between two u64-word binary vectors (smaller is more similar).
pub fn compute_hamming_u64(a: &[u64], b: &[u64]) -> f32 {
    let n = a.len().min(b.len());
    let mut acc: u32 = 0;
    for i in 0..n {
        acc = acc.wrapping_add((a[i] ^ b[i]).count_ones());
    }
    acc as f32
}
