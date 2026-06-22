use std::sync::Arc;

use finch_types::{CollectionSchema, Doc, Status, VectorQuery, ZResult};

use crate::query_output::QueryOutputSelection;
use crate::sqlengine::parser::FilterExpr;
use crate::vector_normalization::has_query_vector_payload;

use super::{Collection, MAX_OUTPUT_FIELDS};

impl Collection {
    fn collect_filter_only_doc_ids(
        &self,
        filter_expr: Option<&FilterExpr>,
        delete_bitmap: &roaring::RoaringTreemap,
        topk: usize,
    ) -> ZResult<Vec<u64>> {
        let mut matched_ids: Vec<u64> = Vec::new();

        // Scan persisted segments first (older doc_ids), then the writing segment.
        {
            let segs = self.persisted_segments.read();
            for seg in segs.iter() {
                if matched_ids.len() >= topk {
                    break;
                }
                let remain = topk - matched_ids.len();
                let mut ids = seg.scan_filter_ids_limit(filter_expr, delete_bitmap, remain)?;
                matched_ids.append(&mut ids);
            }
        }

        if matched_ids.len() < topk {
            let writing = self.writing_segment.read();
            let limit = topk - matched_ids.len();
            let mut ids = writing.scan_filter_ids_limit(filter_expr, delete_bitmap, limit);
            matched_ids.append(&mut ids);
        }

        matched_ids.sort_unstable();
        matched_ids.dedup();
        matched_ids.truncate(topk);

        Ok(matched_ids)
    }

    pub(super) fn query_filter_only(
        &self,
        schema: &CollectionSchema,
        query: VectorQuery,
        filter_expr: Option<&FilterExpr>,
        delete_bitmap: &roaring::RoaringTreemap,
    ) -> ZResult<Vec<Arc<Doc>>> {
        let mut query = query;
        let output_selection =
            QueryOutputSelection::prepare(schema, &mut query, MAX_OUTPUT_FIELDS)?;

        if has_query_vector_payload(&query) {
            return Err(Status::invalid_argument(
                "query validate failed: filter-only query must not include query vectors",
            ));
        }

        if query.topk == 0 {
            return Ok(Vec::new());
        }

        let matched_ids =
            self.collect_filter_only_doc_ids(filter_expr, delete_bitmap, query.topk)?;

        self.materialize_filter_only_results(&matched_ids, &query, &output_selection)
    }
}
