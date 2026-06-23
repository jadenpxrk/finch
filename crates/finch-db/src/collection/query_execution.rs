use std::collections::HashMap;
use std::sync::Arc;

use rayon::prelude::*;

use finch_types::{Doc, MetricType, Status, VectorQuery, ZResult};

use crate::profile::QueryProfile;
use crate::query_filter::prepare_filter_expr;
use crate::query_output::QueryOutputSelection;
use crate::sqlengine::executor::DocFilterEvaluator;
use crate::sqlengine::parser::FilterExpr;
use crate::vector_normalization::{has_query_vector_payload, validate_and_normalize_query_payload};
use crate::vector_search_field::{resolve_vector_search_field, VectorSearchField};

use super::{Collection, MAX_OUTPUT_FIELDS, MAX_QUERY_TOPK};

impl Collection {
    fn append_query_results(
        &self,
        results: &mut Vec<(u64, f32)>,
        query: &VectorQuery,
        vector_field: &VectorSearchField<'_>,
        segment_topk: usize,
        ef_or_nprobe: Option<u32>,
        is_linear: bool,
        bf_pks: Option<&[String]>,
        filter_expr: Option<&FilterExpr>,
        delete_bitmap: &Arc<roaring::RoaringTreemap>,
        query_pool: &rayon::ThreadPool,
    ) -> ZResult<()> {
        use finch_core::algorithm::flat_sparse::SparseVector;

        if let Some(pks) = bf_pks {
            if vector_field.is_sparse {
                return Err(Status::invalid_argument(
                    "bf_pks is only supported for dense vector queries",
                ));
            }
            return self.append_dense_bf_pk_results(
                results,
                pks,
                vector_field.name,
                query,
                vector_field.metric,
                vector_field.is_binary32,
                vector_field.is_binary64,
                filter_expr,
                delete_bitmap.as_ref(),
            );
        }

        if vector_field.is_sparse {
            let q_sparse =
                SparseVector::new(query.sparse_indices.clone(), query.sparse_values.clone());

            return self.append_sparse_query_results(
                results,
                vector_field.name,
                &q_sparse,
                segment_topk,
                ef_or_nprobe,
                is_linear,
                filter_expr,
                delete_bitmap,
                query_pool,
            );
        }

        if vector_field.is_binary32 {
            self.append_binary_u32_query_results(
                results,
                vector_field.name,
                &query.query_vector_u32,
                segment_topk,
                is_linear,
                filter_expr,
                delete_bitmap,
                query_pool,
            )
        } else if vector_field.is_binary64 {
            self.append_binary_u64_query_results(
                results,
                vector_field.name,
                &query.query_vector_u64,
                segment_topk,
                is_linear,
                filter_expr,
                delete_bitmap,
                query_pool,
            )
        } else {
            self.append_dense_query_results(
                results,
                vector_field.name,
                &query.query_vector,
                segment_topk,
                ef_or_nprobe,
                is_linear,
                filter_expr,
                vector_field.metric,
                delete_bitmap,
                query_pool,
            )
        }
    }

    fn append_dense_bf_pk_results(
        &self,
        results: &mut Vec<(u64, f32)>,
        pks: &[String],
        field: &str,
        query: &VectorQuery,
        metric: MetricType,
        is_binary32: bool,
        is_binary64: bool,
        filter_expr: Option<&FilterExpr>,
        delete_bitmap: &roaring::RoaringTreemap,
    ) -> ZResult<()> {
        use crate::segment::persisted::{
            compute_distance, compute_hamming_u32, compute_hamming_u64,
        };

        if pks.len() > 1_000_000 {
            return Err(Status::invalid_argument("bf_pks is too large"));
        }

        let mut ids: Vec<u64> = Vec::with_capacity(pks.len());
        for pk in pks {
            if let Ok(Some(id)) = self.id_map.get(pk) {
                if !delete_bitmap.contains(id) {
                    ids.push(id);
                }
            }
        }
        ids.sort_unstable();
        ids.dedup();

        if ids.is_empty() {
            return Ok(());
        }

        let docs = self.fetch_by_ids(&ids)?;
        let row_locator = self.row_locator();
        for id in ids {
            let Some(doc) = docs.get(&id) else {
                continue;
            };
            if let Some(expr) = filter_expr {
                let row_id = row_locator.row_id(id);
                if !DocFilterEvaluator::passes(expr, doc, Some(delete_bitmap), row_id) {
                    continue;
                }
            }
            if is_binary32 {
                if let Some(vec) = doc.get_vec_u32(field) {
                    let dist = compute_hamming_u32(vec, &query.query_vector_u32);
                    results.push((id, dist));
                }
            } else if is_binary64 {
                if let Some(vec) = doc.get_vec_u64(field) {
                    let dist = compute_hamming_u64(vec, &query.query_vector_u64);
                    results.push((id, dist));
                }
            } else if let Some(vec) = doc.get_vec_f32(field) {
                let dist = compute_distance(vec, &query.query_vector, metric);
                results.push((id, dist));
            }
        }

        Ok(())
    }

    fn append_sparse_query_results(
        &self,
        results: &mut Vec<(u64, f32)>,
        field: &str,
        query_vector: &finch_core::algorithm::flat_sparse::SparseVector,
        segment_topk: usize,
        ef_or_nprobe: Option<u32>,
        is_linear: bool,
        filter_expr: Option<&FilterExpr>,
        delete_bitmap: &Arc<roaring::RoaringTreemap>,
        query_pool: &rayon::ThreadPool,
    ) -> ZResult<()> {
        {
            let segs = self.persisted_segments.read();
            let segment_results: Vec<ZResult<Vec<(u64, f32)>>> = query_pool.install(|| {
                segs.par_iter()
                    .map(|seg| {
                        seg.search_sparse_vectors(
                            field,
                            query_vector,
                            segment_topk,
                            ef_or_nprobe,
                            is_linear,
                            delete_bitmap.clone(),
                            filter_expr,
                        )
                    })
                    .collect()
            });
            for res in segment_results {
                results.extend(res?);
            }
        }

        {
            let writing = self.writing_segment.read();
            results.extend(writing.search_sparse_vectors(
                field,
                query_vector,
                segment_topk,
                delete_bitmap.as_ref(),
                filter_expr,
            )?);
        }

        Ok(())
    }

    fn append_binary_u32_query_results(
        &self,
        results: &mut Vec<(u64, f32)>,
        field: &str,
        query_vector: &[u32],
        segment_topk: usize,
        is_linear: bool,
        filter_expr: Option<&FilterExpr>,
        delete_bitmap: &Arc<roaring::RoaringTreemap>,
        query_pool: &rayon::ThreadPool,
    ) -> ZResult<()> {
        {
            let segs = self.persisted_segments.read();
            let segment_results: Vec<ZResult<Vec<(u64, f32)>>> = query_pool.install(|| {
                segs.par_iter()
                    .map(|seg| {
                        seg.search_binary_vectors_u32(
                            field,
                            query_vector,
                            segment_topk,
                            is_linear,
                            delete_bitmap.clone(),
                            filter_expr,
                        )
                    })
                    .collect()
            });
            for res in segment_results {
                results.extend(res?);
            }
        }

        {
            let writing = self.writing_segment.read();
            results.extend(writing.search_binary_u32(
                field,
                query_vector,
                segment_topk,
                delete_bitmap.as_ref(),
                filter_expr,
            )?);
        }

        Ok(())
    }

    fn append_binary_u64_query_results(
        &self,
        results: &mut Vec<(u64, f32)>,
        field: &str,
        query_vector: &[u64],
        segment_topk: usize,
        is_linear: bool,
        filter_expr: Option<&FilterExpr>,
        delete_bitmap: &Arc<roaring::RoaringTreemap>,
        query_pool: &rayon::ThreadPool,
    ) -> ZResult<()> {
        {
            let segs = self.persisted_segments.read();
            let segment_results: Vec<ZResult<Vec<(u64, f32)>>> = query_pool.install(|| {
                segs.par_iter()
                    .map(|seg| {
                        seg.search_binary_vectors_u64(
                            field,
                            query_vector,
                            segment_topk,
                            is_linear,
                            delete_bitmap.clone(),
                            filter_expr,
                        )
                    })
                    .collect()
            });
            for res in segment_results {
                results.extend(res?);
            }
        }

        {
            let writing = self.writing_segment.read();
            results.extend(writing.search_binary_u64(
                field,
                query_vector,
                segment_topk,
                delete_bitmap.as_ref(),
                filter_expr,
            )?);
        }

        Ok(())
    }

    fn append_dense_query_results(
        &self,
        results: &mut Vec<(u64, f32)>,
        field: &str,
        query_vector: &[f32],
        segment_topk: usize,
        ef_or_nprobe: Option<u32>,
        is_linear: bool,
        filter_expr: Option<&FilterExpr>,
        metric: MetricType,
        delete_bitmap: &Arc<roaring::RoaringTreemap>,
        query_pool: &rayon::ThreadPool,
    ) -> ZResult<()> {
        {
            let segs = self.persisted_segments.read();
            let segment_results: Vec<ZResult<Vec<(u64, f32)>>> = if segs.len() <= 1 {
                segs.iter()
                    .map(|seg| {
                        seg.search_vectors(
                            field,
                            query_vector,
                            segment_topk,
                            ef_or_nprobe,
                            is_linear,
                            delete_bitmap.clone(),
                            filter_expr,
                            metric,
                        )
                    })
                    .collect()
            } else {
                query_pool.install(|| {
                    segs.par_iter()
                        .map(|seg| {
                            seg.search_vectors(
                                field,
                                query_vector,
                                segment_topk,
                                ef_or_nprobe,
                                is_linear,
                                delete_bitmap.clone(),
                                filter_expr,
                                metric,
                            )
                        })
                        .collect()
                })
            };
            for res in segment_results {
                results.extend(res?);
            }
        }

        {
            let writing = self.writing_segment.read();
            results.extend(writing.search_dense_vectors(
                field,
                query_vector,
                segment_topk,
                delete_bitmap.as_ref(),
                filter_expr,
            )?);
        }

        Ok(())
    }

    fn refine_dense_results(
        &self,
        results: &mut Vec<(u64, f32)>,
        field: &str,
        query_vector: &[f32],
        metric: MetricType,
        refiner_k: u32,
    ) -> ZResult<()> {
        use crate::segment::persisted::compute_distance;

        results.truncate(refiner_k as usize);
        let candidate_ids: Vec<u64> = results.iter().map(|(id, _)| *id).collect();

        let mut refined: HashMap<u64, f32> = HashMap::with_capacity(candidate_ids.len());

        {
            let segs = self.persisted_segments.read();
            for seg in segs.iter() {
                let ids: Vec<u64> = candidate_ids
                    .iter()
                    .cloned()
                    .filter(|&id| id >= seg.min_doc_id && id <= seg.max_doc_id)
                    .collect();
                if ids.is_empty() {
                    continue;
                }
                let dists =
                    seg.compute_dense_distances_by_doc_ids(field, query_vector, metric, &ids)?;
                for (id, dist) in ids.into_iter().zip(dists.into_iter()) {
                    if let Some(dist) = dist {
                        refined.insert(id, dist);
                    }
                }
            }
        }

        {
            let writing = self.writing_segment.read();
            for &id in &candidate_ids {
                if refined.contains_key(&id) {
                    continue;
                }
                if let Some(doc) = writing.get_doc(id) {
                    if let Some(vector) = doc.get_vec_f32(field) {
                        refined.insert(id, compute_distance(vector, query_vector, metric));
                    }
                }
            }
        }

        for (id, dist) in results.iter_mut() {
            if let Some(refined_dist) = refined.get(id) {
                *dist = *refined_dist;
            }
        }
        results.sort_by(|a, b| a.1.partial_cmp(&b.1).unwrap_or(std::cmp::Ordering::Equal));

        Ok(())
    }

    fn segment_search_topk(
        topk: usize,
        refiner_k: u32,
        use_refiner: bool,
        radius: Option<f32>,
    ) -> usize {
        let mut segment_topk = if use_refiner {
            // Pull a larger candidate set per segment before global refine.
            refiner_k as usize
        } else {
            topk
        };
        if radius.is_some() {
            // Radius is a post-filter; expand the candidate set to avoid
            // trivially returning < topk results when some of the top-k are
            // outside the radius.
            segment_topk =
                segment_topk.max(((topk as u32).saturating_mul(10)).min(10_000) as usize);
        }

        segment_topk
    }

    fn finalize_vector_results(
        &self,
        results: &mut Vec<(u64, f32)>,
        field: &str,
        query_vector: &[f32],
        metric: MetricType,
        use_refiner: bool,
        refiner_k: u32,
        radius: Option<f32>,
        topk: usize,
    ) -> ZResult<(usize, Option<std::time::Duration>)> {
        // Global topk merge
        results.sort_by(|a, b| a.1.partial_cmp(&b.1).unwrap_or(std::cmp::Ordering::Equal));

        let mut refine_duration = None;
        if use_refiner && !results.is_empty() {
            let refine_start = std::time::Instant::now();
            self.refine_dense_results(results, field, query_vector, metric, refiner_k)?;
            refine_duration = Some(refine_start.elapsed());
        }

        if let Some(r) = radius {
            results.retain(|(_, d)| *d <= r);
        }
        let candidate_count = results.len();
        results.truncate(topk);

        Ok((candidate_count, refine_duration))
    }

    pub(super) fn query_impl(
        &self,
        query: VectorQuery,
        mut profile: Option<&mut QueryProfile>,
    ) -> ZResult<Vec<Arc<Doc>>> {
        let mut query = query;
        let prepare_start = std::time::Instant::now();

        if query.topk > MAX_QUERY_TOPK {
            return Err(Status::invalid_argument(format!(
                "query validate failed: topk[{}] is too large, max is {}",
                query.topk, MAX_QUERY_TOPK
            )));
        }

        let version = self.cur_version();
        let output_selection =
            QueryOutputSelection::prepare(&version.schema, &mut query, MAX_OUTPUT_FIELDS)?;

        let filter_expr = prepare_filter_expr(&version.schema, query.filter.as_deref())?;
        let delete_bitmap = self.delete_store.read().bitmap();

        if let Some(p) = profile.as_deref_mut() {
            p.prepare = prepare_start.elapsed();
            // Vector queries always consider the writing segment plus any persisted segments.
            p.segments_searched = self.persisted_segments.read().len().saturating_add(1);
        }

        let topk = query.topk;

        if query.id.is_some() {
            let resolve_start = std::time::Instant::now();
            self.resolve_query_id_payload(&mut query, &version.schema)?;
            if let Some(p) = profile.as_deref_mut() {
                p.resolve_id = resolve_start.elapsed();
            }
        }

        let field = query.field_name.trim();

        // Treat the query as filter-only unless it includes an actual query-vector
        // payload. This preserves behavior that allows field_name to be set while
        // query_vector is empty.
        if !has_query_vector_payload(&query) {
            if let Some(p) = profile.as_deref_mut() {
                let t = std::time::Instant::now();
                let out = self.query_filter_only(
                    &version.schema,
                    query,
                    filter_expr.as_ref(),
                    delete_bitmap.as_ref(),
                )?;
                p.filter_only = t.elapsed();
                p.result_count = out.len();
                return Ok(out);
            }
            return self.query_filter_only(
                &version.schema,
                query,
                filter_expr.as_ref(),
                delete_bitmap.as_ref(),
            );
        }
        if field.is_empty() {
            return Err(Status::invalid_argument(format!(
                "query validate failed: vector_field[{}] not defined in the collection schema",
                query.field_name
            )));
        }

        let ef_or_nprobe = query.query_params.ef.or(query.query_params.n_probe);
        let bf_pks = query.query_params.bf_pks.clone();
        let use_refiner_requested = query.query_params.use_refiner && bf_pks.is_none();
        let is_linear = query.query_params.effective_is_linear();
        let radius = query.query_params.effective_radius();
        let refiner_k = query.query_params.effective_refiner_k(topk);

        let vector_field = resolve_vector_search_field(&version.schema, field)?;
        let is_binary = vector_field.is_binary32 || vector_field.is_binary64;
        let metric = vector_field.metric;

        // Refinement is only meaningful for indexed dense f32-family vectors.
        let use_refiner = use_refiner_requested && !is_binary && !vector_field.is_sparse;
        let segment_topk = Self::segment_search_topk(topk, refiner_k, use_refiner, radius);

        let mut all_results: Vec<(u64, f32)> = Vec::new();
        let search_start = std::time::Instant::now();
        let maybe_query_pool = Self::build_thread_pool(query.query_params.concurrency)?;
        let query_pool = maybe_query_pool
            .as_ref()
            .unwrap_or_else(|| crate::config::query_pool());

        validate_and_normalize_query_payload(
            vector_field.schema,
            vector_field.is_sparse,
            vector_field.is_binary32,
            vector_field.is_binary64,
            &mut query.query_vector,
            &query.query_vector_u32,
            &query.query_vector_u64,
            &mut query.sparse_indices,
            &mut query.sparse_values,
        )?;

        self.append_query_results(
            &mut all_results,
            &query,
            &vector_field,
            segment_topk,
            ef_or_nprobe,
            is_linear,
            bf_pks.as_deref(),
            filter_expr.as_ref(),
            &delete_bitmap,
            query_pool,
        )?;

        let (candidate_count, refine_duration) = self.finalize_vector_results(
            &mut all_results,
            vector_field.name,
            &query.query_vector,
            metric,
            use_refiner,
            refiner_k,
            radius,
            topk,
        )?;

        if let Some(p) = profile.as_deref_mut() {
            if let Some(refine_duration) = refine_duration {
                p.refine = refine_duration;
            }
            p.search = search_start.elapsed();
            p.candidate_count = candidate_count;
        }

        let materialize_start = std::time::Instant::now();
        let output =
            self.materialize_vector_query_results(&all_results, &query, metric, &output_selection)?;

        if let Some(p) = profile.as_deref_mut() {
            p.materialize = materialize_start.elapsed();
        }

        Ok(output)
    }
}
