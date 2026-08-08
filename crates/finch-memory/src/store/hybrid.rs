use super::*;

impl MemoryStore {
    pub fn keyword_search_spans(
        &self,
        scope: &MemoryScope,
        query_text: &str,
        k: usize,
        scan_limit: usize,
        at_ms: Option<i64>,
    ) -> ZResult<Vec<SpanSearchHit>> {
        let mut hits = self.keyword_search_spans_with_corrections(
            scope,
            query_text,
            k.saturating_mul(8).max(k),
            scan_limit,
            at_ms,
            &[],
        )?;
        let corrections = self.scan_span_corrections_for_hits(scope, &hits, at_ms)?;
        hits = apply_corrections_to_span_hits_at(&hits, &corrections, at_ms);
        hits.truncate(k);
        Ok(hits)
    }

    pub fn keyword_search_spans_with_corrections(
        &self,
        scope: &MemoryScope,
        query_text: &str,
        k: usize,
        scan_limit: usize,
        at_ms: Option<i64>,
        corrections: &[CorrectionRecord],
    ) -> ZResult<Vec<SpanSearchHit>> {
        if query_text.trim().is_empty() || k == 0 {
            return Ok(Vec::new());
        }
        let hits = self.keyword_candidates_from_terms(scope, query_text, k, scan_limit, at_ms)?;
        Ok(apply_corrections_to_span_hits_at(&hits, corrections, at_ms))
    }

    fn keyword_candidates_from_terms(
        &self,
        scope: &MemoryScope,
        query_text: &str,
        k: usize,
        scan_limit: usize,
        at_ms: Option<i64>,
    ) -> ZResult<Vec<SpanSearchHit>> {
        let query_terms = unique_strings(lexical_terms(query_text));
        if query_terms.is_empty() {
            return Ok(Vec::new());
        }
        let postings = self.term_postings(scope, &query_terms, scan_limit.max(k))?;
        if postings.is_empty() {
            return Ok(Vec::new());
        }
        let scores = bm25_posting_scores(&query_terms, &postings);
        let mut span_ids = scores.keys().cloned().collect::<Vec<_>>();
        span_ids.sort();
        let spans = self.fetch_spans_by_ids(scope, &span_ids, at_ms)?;
        let by_id = spans
            .into_iter()
            .map(|span| (span.id.clone(), span))
            .collect::<HashMap<_, _>>();
        let mut hits = scores
            .into_iter()
            .filter_map(|(span_id, score)| {
                by_id
                    .get(&span_id)
                    .cloned()
                    .map(|span| SpanSearchHit { span, score })
            })
            .collect::<Vec<_>>();
        hits.sort_by(|a, b| {
            b.score
                .partial_cmp(&a.score)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then_with(|| a.span.id.cmp(&b.span.id))
        });
        hits.truncate(k);
        Ok(hits)
    }

    fn term_postings(
        &self,
        scope: &MemoryScope,
        terms: &[String],
        limit: usize,
    ) -> ZResult<Vec<TermPosting>> {
        if limit == 0 || terms.is_empty() {
            return Ok(Vec::new());
        }
        let mut postings = Vec::new();
        for chunk in terms.chunks(MAX_CONTAINS_FILTER_VALUES) {
            let filter = format!(
                "{} AND ({})",
                scope_filter(scope),
                sql_or_eq_list("term", chunk.iter().map(String::as_str))
            );
            let query = VectorQuery::new("", Vec::new(), limit)
                .with_filter(filter)
                .with_output_fields(
                    TERM_OUTPUT_FIELDS
                        .iter()
                        .map(|field| (*field).to_string())
                        .collect(),
                );
            postings.extend(
                self.terms
                    .query(query)?
                    .into_iter()
                    .map(|doc| {
                        Ok(TermPosting {
                            term: required_doc_string(&doc, "term")?,
                            span_id: required_doc_string(&doc, "span_id")?,
                            tf: required_doc_i64(&doc, "tf")? as f32,
                            doc_len: required_doc_i64(&doc, "doc_len")? as f32,
                        })
                    })
                    .collect::<ZResult<Vec<_>>>()?,
            );
        }
        Ok(postings)
    }

    pub fn fetch_spans_by_ids(
        &self,
        scope: &MemoryScope,
        span_ids: &[String],
        at_ms: Option<i64>,
    ) -> ZResult<Vec<SpanRecord>> {
        if span_ids.is_empty() {
            return Ok(Vec::new());
        }
        let mut spans = Vec::with_capacity(span_ids.len());
        for ids in span_ids.chunks(1024) {
            spans.extend(
                self.spans
                    .fetch(ids.to_vec())?
                    .values()
                    .map(|doc| span_from_doc(doc))
                    .collect::<ZResult<Vec<_>>>()?,
            );
        }
        spans.retain(|span| span.scope.matches_filter(scope) && span_active_at(span, at_ms));
        Ok(spans)
    }

    pub fn hybrid_search_spans(
        &self,
        scope: &MemoryScope,
        query_embedding: Vec<f32>,
        query_text: &str,
        k: usize,
        scan_limit: usize,
        at_ms: Option<i64>,
    ) -> ZResult<Vec<SpanSearchHit>> {
        if k == 0 {
            return Ok(Vec::new());
        }
        let vector_hits = self.query_spans(scope, query_embedding, k, at_ms)?;
        let keyword_hits = self.keyword_search_spans(scope, query_text, k, scan_limit, at_ms)?;
        Ok(hybrid_fuse_rrf(&vector_hits, &keyword_hits, k))
    }

    pub fn hybrid_search_spans_debug(
        &self,
        scope: &MemoryScope,
        query_embedding: Vec<f32>,
        query_text: &str,
        k: usize,
        scan_limit: usize,
        at_ms: Option<i64>,
    ) -> ZResult<HybridSearchDebug> {
        if k == 0 {
            return Ok(HybridSearchDebug {
                vector_hits: Vec::new(),
                keyword_hits: Vec::new(),
                fused_hits: Vec::new(),
            });
        }
        let vector_hits = self.query_spans(scope, query_embedding, k, at_ms)?;
        let keyword_hits = self.keyword_search_spans(scope, query_text, k, scan_limit, at_ms)?;
        let fused_hits = hybrid_fuse_rrf(&vector_hits, &keyword_hits, k);
        Ok(HybridSearchDebug {
            vector_hits,
            keyword_hits,
            fused_hits,
        })
    }

    pub fn hybrid_search_spans_with_corrections(
        &self,
        scope: &MemoryScope,
        query_embedding: Vec<f32>,
        query_text: &str,
        k: usize,
        scan_limit: usize,
        at_ms: Option<i64>,
        corrections: &[CorrectionRecord],
    ) -> ZResult<Vec<SpanSearchHit>> {
        if k == 0 {
            return Ok(Vec::new());
        }
        let vector_hits =
            self.query_spans_with_corrections(scope, query_embedding, k, at_ms, corrections)?;
        let keyword_hits = self.keyword_search_spans_with_corrections(
            scope,
            query_text,
            k,
            scan_limit,
            at_ms,
            corrections,
        )?;
        Ok(hybrid_fuse_rrf(&vector_hits, &keyword_hits, k))
    }

    pub(super) fn scan_span_corrections_for_hits(
        &self,
        scope: &MemoryScope,
        hits: &[SpanSearchHit],
        at_ms: Option<i64>,
    ) -> ZResult<Vec<CorrectionRecord>> {
        let mut ids = hits
            .iter()
            .map(|hit| hit.span.id.as_str())
            .collect::<Vec<_>>();
        ids.sort_unstable();
        ids.dedup();
        if ids.is_empty() {
            return Ok(Vec::new());
        }
        let mut corrections = HashMap::<String, CorrectionRecord>::new();
        for chunk in ids.chunks(MAX_CONTAINS_FILTER_VALUES) {
            let active_filter = at_ms
                .map(|at| format!("status = 'active' AND effective_at_ms <= {at}"))
                .unwrap_or_else(|| "status = 'active'".to_string());
            let filter = format!(
                "{} AND {active_filter} AND target_type = 'span' AND target_ids contain_any ({})",
                scope_filter(scope),
                sql_string_list(chunk.iter().copied())
            );
            let query = VectorQuery::new("", Vec::new(), DEFAULT_CORRECTION_SCAN_LIMIT)
                .with_filter(filter)
                .with_output_fields(
                    CORRECTION_OUTPUT_FIELDS
                        .iter()
                        .map(|field| (*field).to_string())
                        .collect(),
                );
            for record in self
                .corrections
                .query(query)?
                .into_iter()
                .map(|doc| correction_from_doc(&doc))
                .filter(|record| {
                    record
                        .as_ref()
                        .map_or(true, |correction| correction.scope.matches_filter(scope))
                })
            {
                let record = record?;
                corrections.insert(record.id.clone(), record);
            }
        }
        let selector_filter = at_ms
            .map(|at| {
                format!(
                    "status = 'active' AND effective_at_ms <= {at} AND target_type = 'span' AND target_selector IS NOT NULL"
                )
            })
            .unwrap_or_else(|| {
                "status = 'active' AND target_type = 'span' AND target_selector IS NOT NULL"
                    .to_string()
            });
        for correction in self.scan_corrections_with_filter(
            scope,
            DEFAULT_CORRECTION_SCAN_LIMIT,
            Some(selector_filter),
        )? {
            if correction.target_type == "span" && correction.target_selector.is_some() {
                corrections.insert(correction.id.clone(), correction);
            }
        }
        let mut corrections = corrections.into_values().collect::<Vec<_>>();
        corrections.sort_by(|a, b| {
            a.effective_at_ms
                .cmp(&b.effective_at_ms)
                .then_with(|| a.id.cmp(&b.id))
        });
        Ok(corrections)
    }
}
