use std::sync::{Arc, OnceLock};

use finch_types::{DataType, Status, VectorQuery, ZResult};
use rayon::prelude::*;

use crate::segment::persisted::PersistedSegment;

use super::Collection;

impl Collection {
    pub fn query_int_ids(&self, query: VectorQuery) -> ZResult<Vec<i64>> {
        if let Some(ids) = self.try_query_int_ids_fast(&query)? {
            return Ok(ids);
        }

        let mut query = query;
        query.include_vector = false;
        query.include_doc_id = false;
        query.output_fields = Some(Vec::new());
        self.query(query)?
            .into_iter()
            .map(|doc| {
                doc.pk.parse::<i64>().map_err(|e| {
                    Status::invalid_argument(format!("query result pk is not an integer: {}", e))
                })
            })
            .collect()
    }

    fn try_query_int_ids_fast(&self, query: &VectorQuery) -> ZResult<Option<Vec<i64>>> {
        const MAX_QUERY_TOPK: usize = 1024;

        if query.topk > MAX_QUERY_TOPK {
            return Err(Status::invalid_argument(format!(
                "query validate failed: topk[{}] is too large, max is {}",
                query.topk, MAX_QUERY_TOPK
            )));
        }
        if query.id.is_some()
            || query.query_vector.is_empty()
            || !query.query_vector_u32.is_empty()
            || !query.query_vector_u64.is_empty()
            || !query.sparse_indices.is_empty()
            || !query.sparse_values.is_empty()
            || query
                .filter
                .as_deref()
                .is_some_and(|f| !f.trim().is_empty())
            || query.query_params.bf_pks.is_some()
            || query.query_params.effective_is_linear()
            || query.query_params.use_refiner
            || query.query_params.effective_radius().is_some()
        {
            return Ok(None);
        }

        let version = self.cur_version();
        let field = query.field_name.trim();
        if field.is_empty() {
            return Err(Status::invalid_argument(format!(
                "query validate failed: vector_field[{}] not defined in the collection schema",
                query.field_name
            )));
        }

        let field_schema = version.schema.get_field(field).ok_or_else(|| {
            Status::invalid_argument(format!(
                "query validate failed: vector_field[{}] not defined in the collection schema",
                field
            ))
        })?;
        if field_schema.data_type != DataType::VectorFp32 {
            return Ok(None);
        }
        let dim = field_schema.dimension.unwrap_or(0);
        if dim == 0 || query.query_vector.len() != dim {
            return Err(Status::invalid_argument(
                "query validate failed: dimension is invalid",
            ));
        }

        let metric = field_schema
            .index_params
            .as_ref()
            .and_then(|p| p.metric())
            .unwrap_or(finch_types::MetricType::InnerProduct);
        let ef_or_nprobe = query.query_params.ef.or(query.query_params.n_probe);
        let delete_bitmap = self.delete_store.read().bitmap();
        let topk = query.topk;
        let mut all_results: Vec<(u64, f32)> = Vec::new();

        {
            let segs = self.persisted_segments.read();
            all_results.reserve(topk.saturating_mul(segs.len().saturating_add(1)));

            let search_segment = |seg: &Arc<PersistedSegment>| {
                seg.search_vectors(
                    field,
                    &query.query_vector,
                    topk,
                    ef_or_nprobe,
                    false,
                    delete_bitmap.clone(),
                    None,
                    metric,
                )
            };

            let segment_results: Vec<ZResult<Vec<(u64, f32)>>> = if segs.len() <= 1 {
                segs.iter().map(search_segment).collect()
            } else if query.query_params.concurrency.is_none() {
                static FAST_QUERY_SEGMENT_POOL: OnceLock<rayon::ThreadPool> = OnceLock::new();
                let query_pool = FAST_QUERY_SEGMENT_POOL.get_or_init(|| {
                    rayon::ThreadPoolBuilder::new()
                        .num_threads(2)
                        .build()
                        .expect("failed to build finch fast query segment pool")
                });
                query_pool.install(|| segs.par_iter().map(search_segment).collect())
            } else {
                let maybe_query_pool = Self::build_thread_pool(query.query_params.concurrency)?;
                let query_pool = maybe_query_pool
                    .as_ref()
                    .unwrap_or_else(|| crate::config::query_pool());
                query_pool.install(|| segs.par_iter().map(search_segment).collect())
            };
            for res in segment_results {
                all_results.extend(res?);
            }
        }

        {
            let writing = self.writing_segment.read();
            all_results.extend(writing.search_dense_vectors(
                field,
                &query.query_vector,
                topk,
                delete_bitmap.as_ref(),
                None,
            )?);
        }

        all_results.sort_by(|a, b| a.1.partial_cmp(&b.1).unwrap_or(std::cmp::Ordering::Equal));
        all_results.truncate(topk);
        let doc_ids: Vec<u64> = all_results.iter().map(|(id, _)| *id).collect();
        self.fetch_i64_pks_by_ids_ordered(&doc_ids).map(Some)
    }
}
