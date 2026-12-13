use super::*;

impl MemoryStore {
    /// Returns the top `k` spans that match the query terms, ranked by Postgres term rarity and
    /// BM25. `scan_limit` sets the candidate row budget past hidden spans.
    pub fn keyword_search_spans(
        &self,
        scope: &MemoryScope,
        query_text: &str,
        k: usize,
        scan_limit: usize,
        at_ms: Option<i64>,
    ) -> ZResult<Vec<SpanSearchHit>> {
        let _state_guard = self.lock_state_read(scope)?;
        if query_text.trim().is_empty() || k == 0 {
            return Ok(Vec::new());
        }
        let mut hits =
            self.keyword_candidates_from_terms(scope, query_text, k, scan_limit, at_ms)?;
        hits.truncate(k);
        self.mask_forgotten(scope, hits, at_ms)
    }

    /// Top active spans that hold query terms, ranked by BM25.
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
        let spans = self.live_lexical_spans(scope, &query_terms, k, scan_limit, at_ms)?;
        if spans.is_empty() {
            return Ok(Vec::new());
        }
        let mut by_id = BTreeMap::new();
        let mut postings = Vec::new();
        for span in spans {
            let (counts, doc_len) = span_term_counts(&span);
            for (term, tf) in counts {
                if query_terms.contains(&term) {
                    postings.push(TermPosting {
                        term,
                        span_id: span.id.clone(),
                        tf: tf as f32,
                        doc_len: doc_len as f32,
                    });
                }
            }
            by_id.insert(span.id.clone(), span);
        }
        if postings.is_empty() {
            return Ok(Vec::new());
        }
        let scores = bm25_posting_scores(&query_terms, &postings);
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
        Ok(hits)
    }

    /// Active, uncorrected candidate spans for `query_terms`. Postgres ranks candidates by term
    /// rarity and returns a compact window; the window doubles when corrections hide early hits,
    /// stopping at `max_rows` so corrected spans cannot trigger an unbounded scan.
    fn live_lexical_spans(
        &self,
        scope: &MemoryScope,
        query_terms: &[String],
        k: usize,
        scan_limit: usize,
        at_ms: Option<i64>,
    ) -> ZResult<Vec<SpanRecord>> {
        let filter = format!(
            "{} AND status = 'active'{}",
            scope_filter(scope),
            interval_filter_clause(at_ms)
        );
        let max_rows = scan_limit
            .max(k.saturating_mul(8))
            .saturating_mul(2)
            .max(MAX_VECTOR_QUERY_TOPK);
        let initial_window = scan_limit.max(k.saturating_mul(8)).min(max_rows);
        let initial_min = k.saturating_mul(4).clamp(32, 96).min(initial_window);
        let mut window = initial_window;
        loop {
            let min_results = if window == initial_window {
                initial_min
            } else {
                window
            };
            let query = VectorQuery::new("", Vec::new(), usize::MAX)
                .with_filter(filter.clone())
                .with_output_fields(output_fields(SPAN_OUTPUT_FIELDS));
            let spans = self
                .spans
                .search_lexical(query, query_terms, min_results, window)?
                .iter()
                .map(|doc| span_from_doc(doc))
                .collect::<ZResult<Vec<_>>>()?;
            let exhausted = spans.len() < min_results;
            let active = spans
                .into_iter()
                .filter(|span| span.scope.matches_filter(scope) && span_active_at(span, at_ms))
                .map(|span| SpanSearchHit { span, score: 0.0 })
                .collect::<Vec<_>>();
            let corrections = self.scan_span_corrections_for_hits(scope, &active, at_ms)?;
            let live = apply_corrections_to_span_hits_at(&active, &corrections, at_ms)
                .into_iter()
                .map(|hit| hit.span)
                .collect::<Vec<_>>();
            if live.len() >= k || exhausted || window >= max_rows {
                return Ok(live);
            }
            window = window.saturating_mul(2).min(max_rows);
        }
    }

    /// Returns the spans with the given ids that are active at `at_ms`, in id order.
    pub fn fetch_spans_by_ids(
        &self,
        scope: &MemoryScope,
        span_ids: &[String],
        at_ms: Option<i64>,
    ) -> ZResult<Vec<SpanRecord>> {
        let _state_guard = self.lock_state_read(scope)?;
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
        spans.sort_by(|a, b| a.id.cmp(&b.id));
        spans.dedup_by(|a, b| a.id == b.id);
        Ok(spans)
    }

    /// Returns the stored embedding vector of an active span, if present in `scope`.
    pub fn span_embedding(
        &self,
        scope: &MemoryScope,
        span_id: &str,
        at_ms: Option<i64>,
    ) -> ZResult<Option<Vec<f32>>> {
        let _state_guard = self.lock_state_read(scope)?;
        let docs = self.spans.fetch(vec![span_id.to_string()])?;
        let Some(doc) = docs.get(span_id) else {
            return Ok(None);
        };
        let span = span_from_doc(doc)?;
        if !span.scope.matches_filter(scope) || !span_active_at(&span, at_ms) {
            return Ok(None);
        }
        Ok(doc.get_vec_f32("embedding").map(<[f32]>::to_vec))
    }

    /// Spans by id that are also not hidden by a span correction effective at `at_ms`.
    pub(super) fn fetch_uncorrected_spans_by_ids(
        &self,
        scope: &MemoryScope,
        span_ids: &[String],
        at_ms: Option<i64>,
    ) -> ZResult<Vec<SpanRecord>> {
        let hits = self
            .fetch_spans_by_ids(scope, span_ids, at_ms)?
            .into_iter()
            .map(|span| SpanSearchHit { span, score: 0.0 })
            .collect::<Vec<_>>();
        let corrections = self.scan_span_corrections_for_hits(scope, &hits, at_ms)?;
        Ok(
            apply_corrections_to_span_hits_at(&hits, &corrections, at_ms)
                .into_iter()
                .map(|hit| hit.span)
                .collect(),
        )
    }

    /// Runs vector and keyword search and fuses the two rankings.
    pub fn hybrid_search_spans(
        &self,
        scope: &MemoryScope,
        search: HybridSpanSearch<'_>,
    ) -> ZResult<HybridSearchDebug> {
        let _state_guard = self.lock_state_read(scope)?;
        let HybridSpanSearch {
            query_embedding,
            query_text,
            k,
            scan_limit,
            at_ms,
        } = search;
        if k == 0 {
            return Ok(HybridSearchDebug {
                vector_hits: Vec::new(),
                keyword_hits: Vec::new(),
                fused_hits: Vec::new(),
            });
        }
        let (keyword_hits, vector_hits) =
            if !query_embedding.is_empty() && !query_text.trim().is_empty() {
                self.session.parallel_read_pair(
                    || self.keyword_search_spans(scope, query_text, k, scan_limit, at_ms),
                    || {
                        self.query_spans(scope, query_embedding, k, at_ms, None)
                            .map(|res| res.hits)
                    },
                )?
            } else {
                let vector_hits = self
                    .query_spans(scope, query_embedding, k, at_ms, None)?
                    .hits;
                let keyword_hits =
                    self.keyword_search_spans(scope, query_text, k, scan_limit, at_ms)?;
                (keyword_hits, vector_hits)
            };
        let fused_hits = hybrid_fuse_rrf(&vector_hits, &keyword_hits, k);
        Ok(HybridSearchDebug {
            vector_hits,
            keyword_hits,
            fused_hits,
        })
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
        let mut corrections = BTreeMap::<String, CorrectionRecord>::new();
        let active_filter = active_correction_filter(at_ms);
        for chunk in ids.chunks(MAX_CONTAINS_FILTER_VALUES) {
            let filter = format!(
                "{} AND {active_filter} AND target_type = 'span' AND target_ids contain_any ({})",
                scope_filter(scope),
                sql_string_list(chunk.iter().copied())
            );
            let query = VectorQuery::new("", Vec::new(), usize::MAX)
                .with_filter(filter)
                .with_output_fields(output_fields(CORRECTION_OUTPUT_FIELDS));
            for doc in self.corrections.scan_filter_only(query)? {
                insert_scoped_correction(&mut corrections, scope, correction_from_doc(&doc)?);
            }
        }
        let selector_filter =
            format!("{active_filter} AND target_type = 'span' AND target_selector IS NOT NULL");
        for correction in
            self.scan_corrections_with_filter(scope, usize::MAX, Some(selector_filter))?
        {
            if correction.target_type == "span" && correction.target_selector.is_some() {
                corrections.insert(correction.id.clone(), correction);
            }
        }
        let mut corrections = corrections.into_values().collect::<Vec<_>>();
        sort_corrections_by_effect(&mut corrections);
        Ok(corrections)
    }
}
