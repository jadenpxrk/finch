use super::*;

impl MemoryStore {
    /// Returns the top `k` spans that match the query terms, from at most `scan_limit` candidates.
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
        let mut hits = self.keyword_candidates_from_terms(
            scope,
            query_text,
            scan_limit.max(k.saturating_mul(8)),
            at_ms,
        )?;
        hits.truncate(k);
        self.mask_forgotten(scope, hits, at_ms)
    }

    /// Every span the scan reaches that holds a query term, best BM25 score first.
    fn keyword_candidates_from_terms(
        &self,
        scope: &MemoryScope,
        query_text: &str,
        scan_limit: usize,
        at_ms: Option<i64>,
    ) -> ZResult<Vec<SpanSearchHit>> {
        let query_terms = unique_strings(lexical_terms(query_text));
        if query_terms.is_empty() {
            return Ok(Vec::new());
        }
        let mut by_id = BTreeMap::new();
        let mut postings = Vec::new();
        for terms in query_terms.chunks(MAX_CONTAINS_FILTER_VALUES) {
            postings.extend(self.live_term_postings(scope, terms, scan_limit, at_ms, &mut by_id)?);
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

    /// The shortest storage-order prefix of `terms`' postings that holds the postings of `limit`
    /// live spans. A live span is active at `at_ms` and no span correction hides it. A span's postings
    /// follow its storage order, by term. Spans are read in doubling pages, so a common term does
    /// not load every span; the live ones go into `live`. The pages stop at the larger of
    /// `MAX_VECTOR_QUERY_TOPK` rows and the first page, so the prefix can hold fewer live postings.
    fn live_term_postings(
        &self,
        scope: &MemoryScope,
        terms: &[String],
        limit: usize,
        at_ms: Option<i64>,
        live: &mut BTreeMap<String, SpanRecord>,
    ) -> ZResult<Vec<TermPosting>> {
        let filter = format!(
            "{} AND lexical_terms contain_any ({})",
            scope_filter(scope),
            sql_string_list(terms.iter().map(String::as_str))
        );
        let mut rows = limit.saturating_mul(2).max(64);
        // Expired and corrected spans can fill any number of pages, so the read stops at a cap.
        let max_rows = rows.max(MAX_VECTOR_QUERY_TOPK);
        loop {
            let query = VectorQuery::new("", Vec::new(), usize::MAX)
                .with_filter(filter.clone())
                .with_output_fields(output_fields(SPAN_OUTPUT_FIELDS));
            let spans = self
                .spans
                .scan_prefix(query, rows)?
                .iter()
                .map(|doc| span_from_doc(doc))
                .collect::<ZResult<Vec<_>>>()?;
            let exhausted = spans.len() < rows;
            let active = spans
                .iter()
                .filter(|span| span.scope.matches_filter(scope) && span_active_at(span, at_ms))
                .map(|span| SpanSearchHit {
                    span: span.clone(),
                    score: 0.0,
                })
                .collect::<Vec<_>>();
            let corrections = self.scan_span_corrections_for_hits(scope, &active, at_ms)?;
            for hit in apply_corrections_to_span_hits_at(&active, &corrections, at_ms) {
                live.insert(hit.span.id.clone(), hit.span);
            }
            let mut postings = Vec::new();
            for span in spans {
                let (counts, doc_len) = span_term_counts(&span);
                postings.extend(
                    counts
                        .into_iter()
                        .filter(|(term, _)| terms.contains(term))
                        .map(|(term, tf)| TermPosting {
                            term,
                            span_id: span.id.clone(),
                            tf: tf as f32,
                            doc_len: doc_len as f32,
                        }),
                );
            }
            let prefix = live_posting_prefix(postings, live, limit);
            let live_count = prefix
                .iter()
                .filter(|posting| live.contains_key(&posting.span_id))
                .map(|posting| &posting.span_id)
                .collect::<BTreeSet<_>>()
                .len();
            if live_count >= limit || exhausted || rows >= max_rows {
                return Ok(prefix);
            }
            rows = rows.saturating_mul(2).min(max_rows);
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
        let vector_hits = self.query_spans(scope, query_embedding, k, at_ms)?;
        let keyword_hits = self.keyword_search_spans(scope, query_text, k, scan_limit, at_ms)?;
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

/// The shortest prefix of `postings` that holds all postings of `limit` live spans.
// Postings carry no status or validity; dead ones inside the prefix still feed BM25 as before.
fn live_posting_prefix(
    postings: Vec<TermPosting>,
    live: &BTreeMap<String, SpanRecord>,
    limit: usize,
) -> Vec<TermPosting> {
    let mut counted = BTreeSet::new();
    postings
        .into_iter()
        .take_while(|posting| {
            if counted.contains(&posting.span_id) {
                return true;
            }
            if counted.len() == limit {
                return false;
            }
            if live.contains_key(&posting.span_id) {
                counted.insert(posting.span_id.clone());
            }
            true
        })
        .collect()
}
