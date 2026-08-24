use super::*;

use crate::CurrentStateSlotRankings;

impl MemoryStore {
    pub(super) fn index_span_terms(&self, span: &SpanRecord) -> ZResult<()> {
        insert_many(&self.terms, term_docs_for_span(span))
    }

    pub fn ingest_episode(
        &self,
        input: EpisodeInput,
        ingested_at_ms: i64,
        chunk_options: &ChunkOptions,
    ) -> ZResult<IngestedEpisode> {
        let ingested = ingest_episode(input, ingested_at_ms, chunk_options);
        self.append_episode(&ingested.episode)?;
        for span in &ingested.spans {
            self.append_span(span, None)?;
        }
        Ok(ingested)
    }

    pub fn query_spans(
        &self,
        scope: &MemoryScope,
        query_embedding: Vec<f32>,
        k: usize,
        at_ms: Option<i64>,
    ) -> ZResult<Vec<SpanSearchHit>> {
        let fetch_k = expanded_span_vector_fetch_k(k);
        let mut hits = self.query_span_candidates_with_corrections(
            scope,
            query_embedding,
            fetch_k,
            fetch_k,
            at_ms,
            &[],
        )?;
        let corrections = self.scan_span_corrections_for_hits(scope, &hits, at_ms)?;
        hits = apply_corrections_to_span_hits_at(&hits, &corrections, at_ms);
        hits.truncate(k);
        Ok(hits)
    }

    pub fn query_claim_slot_ids(
        &self,
        scope: &MemoryScope,
        query_embedding: Vec<f32>,
        k: usize,
        at_ms: Option<i64>,
    ) -> ZResult<Vec<MemoryId>> {
        self.ranked_claim_vector_slot_ids(scope, query_embedding, k, at_ms)
    }

    pub fn query_current_state_slot_ids(
        &self,
        scope: &MemoryScope,
        query_embedding: Vec<f32>,
        query_text: &str,
        k: usize,
        at_ms: Option<i64>,
    ) -> ZResult<Vec<MemoryId>> {
        Ok(self
            .query_current_state_slot_rankings(scope, query_embedding, query_text, k, at_ms)?
            .fused)
    }

    /// Per-modality slot rankings plus their fusion. The separate lists let a caller apply an
    /// agreement gate (both modalities naming the same top slot) before spending a model call on
    /// slot selection.
    pub fn query_current_state_slot_rankings(
        &self,
        scope: &MemoryScope,
        query_embedding: Vec<f32>,
        query_text: &str,
        k: usize,
        at_ms: Option<i64>,
    ) -> ZResult<CurrentStateSlotRankings> {
        let vector = self.ranked_claim_vector_slot_ids(scope, query_embedding, k, at_ms)?;
        let lexical = self.ranked_current_state_lexical_slot_ids(scope, query_text, k, at_ms)?;
        let fused = if lexical.is_empty() {
            vector.clone()
        } else {
            fuse_ranked_slot_ids(&vector, &lexical, k)
        };
        Ok(CurrentStateSlotRankings {
            vector,
            lexical,
            fused,
        })
    }

    fn ranked_claim_vector_slot_ids(
        &self,
        scope: &MemoryScope,
        query_embedding: Vec<f32>,
        k: usize,
        at_ms: Option<i64>,
    ) -> ZResult<Vec<MemoryId>> {
        if query_embedding.is_empty() || k == 0 {
            return Ok(Vec::new());
        }
        let query = VectorQuery::new(
            "embedding",
            query_embedding,
            expanded_claim_slot_vector_fetch_k(k),
        )
        .with_filter(scope_filter(scope))
        .with_output_fields(
            CLAIM_OUTPUT_FIELDS
                .iter()
                .map(|field| (*field).to_string())
                .collect(),
        );
        let hits = self
            .claims
            .query(query)?
            .into_iter()
            .map(|doc| claim_from_doc(&doc))
            .collect::<ZResult<Vec<_>>>()?
            .into_iter()
            .filter(|claim| claim.scope.matches_filter(scope))
            .filter(|claim| {
                at_ms.is_none_or(|at| claim.valid_from_ms.is_none_or(|from| from <= at))
            })
            .collect::<Vec<_>>();
        let corrections = self.scan_claim_corrections_for_claims(scope, &hits, at_ms)?;
        let hits = apply_corrections_to_claims(hits, &corrections, at_ms);
        let mut seen = HashSet::new();
        Ok(hits
            .into_iter()
            .filter_map(|claim| claim.slot_id)
            .filter(|slot_id| seen.insert(slot_id.clone()))
            .take(k)
            .collect())
    }

    fn ranked_current_state_lexical_slot_ids(
        &self,
        scope: &MemoryScope,
        query_text: &str,
        k: usize,
        at_ms: Option<i64>,
    ) -> ZResult<Vec<MemoryId>> {
        let normalized_query = canonical_slot_part(query_text);
        if normalized_query.is_empty() || k == 0 {
            return Ok(Vec::new());
        }
        let fetch_k = expanded_claim_slot_vector_fetch_k(k);
        let mut scored = self
            .scan_state_records(scope, usize::MAX, at_ms)?
            .into_iter()
            .filter_map(|record| {
                let slot_id = record.slot_id.clone()?;
                let mut fields = vec![
                    record.subject.as_deref().unwrap_or(""),
                    record.predicate.as_deref().unwrap_or(""),
                ];
                if !matches!(
                    record.state_kind,
                    StateRecordKind::Tombstone | StateRecordKind::Unsupported
                ) {
                    fields.push(record.object_value.as_deref().unwrap_or(""));
                    fields.push(record.state_text.as_str());
                }
                let score = current_state_query_overlap(query_text, &fields);
                (score > 0).then_some((score, slot_id, record.id))
            })
            .collect::<Vec<_>>();
        scored.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| a.2.cmp(&b.2)));
        let mut seen = HashSet::new();
        Ok(scored
            .into_iter()
            .filter_map(|(_, slot_id, _)| seen.insert(slot_id.clone()).then_some(slot_id))
            .take(fetch_k)
            .collect())
    }

    pub fn query_spans_with_corrections(
        &self,
        scope: &MemoryScope,
        query_embedding: Vec<f32>,
        k: usize,
        at_ms: Option<i64>,
        corrections: &[CorrectionRecord],
    ) -> ZResult<Vec<SpanSearchHit>> {
        let fetch_k = expanded_span_vector_fetch_k(k);
        self.query_span_candidates_with_corrections(
            scope,
            query_embedding,
            fetch_k,
            k,
            at_ms,
            corrections,
        )
    }

    fn query_span_candidates_with_corrections(
        &self,
        scope: &MemoryScope,
        query_embedding: Vec<f32>,
        fetch_k: usize,
        output_k: usize,
        at_ms: Option<i64>,
        corrections: &[CorrectionRecord],
    ) -> ZResult<Vec<SpanSearchHit>> {
        if query_embedding.is_empty() || fetch_k == 0 || output_k == 0 {
            return Ok(Vec::new());
        }
        let query = VectorQuery::new("embedding", query_embedding, fetch_k)
            .with_filter(scope_filter(scope))
            .with_output_fields(
                SPAN_OUTPUT_FIELDS
                    .iter()
                    .map(|field| (*field).to_string())
                    .collect(),
            );
        let mut hits = self
            .spans
            .query(query)?
            .into_iter()
            .map(|doc| {
                let span = span_from_doc(&doc)?;
                Ok(SpanSearchHit {
                    span,
                    score: doc.score,
                })
            })
            .collect::<ZResult<Vec<_>>>()?;
        hits.retain(|hit| hit.span.scope.matches_filter(scope) && span_active_at(&hit.span, at_ms));
        hits = apply_corrections_to_span_hits_at(&hits, corrections, at_ms);
        hits.truncate(output_k);
        Ok(hits)
    }

    pub fn scan_spans(
        &self,
        scope: &MemoryScope,
        limit: usize,
        at_ms: Option<i64>,
    ) -> ZResult<Vec<SpanRecord>> {
        if limit == 0 {
            return Ok(Vec::new());
        }
        let query = VectorQuery::new("", Vec::new(), limit)
            .with_filter(scope_filter(scope))
            .with_output_fields(
                SPAN_OUTPUT_FIELDS
                    .iter()
                    .map(|field| (*field).to_string())
                    .collect(),
            );
        let mut spans = self
            .spans
            .scan_filter_only(query)?
            .into_iter()
            .map(|doc| span_from_doc(&doc))
            .collect::<ZResult<Vec<_>>>()?;
        spans.retain(|span| span.scope.matches_filter(scope) && span_active_at(span, at_ms));
        Ok(spans)
    }

    pub fn complete_span_evidence(
        &self,
        scope: &MemoryScope,
        hits: &[SpanSearchHit],
        before: usize,
        after: usize,
        scan_limit: usize,
        at_ms: Option<i64>,
    ) -> ZResult<Vec<SpanSearchHit>> {
        if hits.is_empty() || (before == 0 && after == 0) {
            return Ok(hits.to_vec());
        }
        let mut spans_by_source = HashMap::<String, Vec<SpanRecord>>::new();
        for span in self.scan_spans(scope, scan_limit, at_ms)? {
            spans_by_source
                .entry(span.source_id.clone())
                .or_default()
                .push(span);
        }
        for hit in hits {
            spans_by_source
                .entry(hit.span.source_id.clone())
                .or_default()
                .push(hit.span.clone());
        }
        for spans in spans_by_source.values_mut() {
            spans.sort_by(|a, b| {
                a.span_index
                    .cmp(&b.span_index)
                    .then_with(|| a.id.cmp(&b.id))
            });
            spans.dedup_by(|a, b| a.id == b.id);
        }

        let mut out = Vec::new();
        let mut seen = HashSet::new();
        for hit in hits {
            let start = hit.span.span_index.saturating_sub(before as i64);
            let end = hit.span.span_index.saturating_add(after as i64);
            if let Some(spans) = spans_by_source.get(&hit.span.source_id) {
                for span in spans {
                    if span.span_index < start || span.span_index > end {
                        continue;
                    }
                    if !seen.insert(span.id.clone()) {
                        continue;
                    }
                    let distance = (span.span_index - hit.span.span_index).abs() as f32;
                    let score = if span.id == hit.span.id {
                        hit.score
                    } else {
                        hit.score / (1.0 + distance)
                    };
                    out.push(SpanSearchHit {
                        span: span.clone(),
                        score,
                    });
                }
            }
        }
        Ok(out)
    }

    pub fn scan_corrections(
        &self,
        scope: &MemoryScope,
        limit: usize,
    ) -> ZResult<Vec<CorrectionRecord>> {
        self.scan_corrections_with_filter(scope, limit, None)
    }

    pub fn scan_active_corrections(
        &self,
        scope: &MemoryScope,
        limit: usize,
        at_ms: Option<i64>,
    ) -> ZResult<Vec<CorrectionRecord>> {
        let extra_filter = at_ms
            .map(|at| format!("status = 'active' AND effective_at_ms <= {at}"))
            .unwrap_or_else(|| "status = 'active'".to_string());
        self.scan_corrections_with_filter(scope, limit, Some(extra_filter))
    }

    pub(super) fn scan_claim_corrections_for_claims(
        &self,
        scope: &MemoryScope,
        claims: &[ClaimRecord],
        at_ms: Option<i64>,
    ) -> ZResult<Vec<CorrectionRecord>> {
        let mut ids = claims
            .iter()
            .map(|claim| claim.id.as_str())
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
                "{} AND {active_filter} AND target_type = 'claim' AND target_ids contain_any ({})",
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
                .scan_filter_only(query)?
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
        let mut slot_ids = claims
            .iter()
            .filter_map(|claim| claim.slot_id.as_deref())
            .collect::<Vec<_>>();
        slot_ids.sort_unstable();
        slot_ids.dedup();
        for chunk in slot_ids.chunks(MAX_CONTAINS_FILTER_VALUES) {
            let active_filter = at_ms
                .map(|at| format!("status = 'active' AND effective_at_ms <= {at}"))
                .unwrap_or_else(|| "status = 'active'".to_string());
            let filter = format!(
                "{} AND {active_filter} AND target_type = 'claim' AND ({})",
                scope_filter(scope),
                sql_or_eq_list("target_slot_id", chunk.iter().copied()),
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
            {
                let record = record?;
                if record.scope.matches_filter(scope) {
                    corrections.insert(record.id.clone(), record);
                }
            }
        }
        let selector_filter = at_ms
            .map(|at| {
                format!(
                    "status = 'active' AND effective_at_ms <= {at} AND target_type = 'claim' AND target_selector IS NOT NULL"
                )
            })
            .unwrap_or_else(|| {
                "status = 'active' AND target_type = 'claim' AND target_selector IS NOT NULL"
                    .to_string()
            });
        for correction in self.scan_corrections_with_filter(
            scope,
            DEFAULT_CORRECTION_SCAN_LIMIT,
            Some(selector_filter),
        )? {
            if correction.target_type == "claim" && correction.target_selector.is_some() {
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

    pub fn scan_context_corrections(
        &self,
        scope: &MemoryScope,
        claims: &[ClaimRecord],
        hits: &[SpanSearchHit],
        at_ms: Option<i64>,
    ) -> ZResult<Vec<CorrectionRecord>> {
        let mut corrections = HashMap::<String, CorrectionRecord>::new();
        for correction in self.scan_claim_corrections_for_claims(scope, claims, at_ms)? {
            corrections.insert(correction.id.clone(), correction);
        }
        for correction in self.scan_span_corrections_for_hits(scope, hits, at_ms)? {
            corrections.insert(correction.id.clone(), correction);
        }
        let mut corrections = corrections.into_values().collect::<Vec<_>>();
        corrections.sort_by(|a, b| {
            a.effective_at_ms
                .cmp(&b.effective_at_ms)
                .then_with(|| a.id.cmp(&b.id))
        });
        corrections.truncate(DEFAULT_CORRECTION_SCAN_LIMIT);
        Ok(corrections)
    }

    pub(super) fn scan_corrections_with_filter(
        &self,
        scope: &MemoryScope,
        limit: usize,
        extra_filter: Option<String>,
    ) -> ZResult<Vec<CorrectionRecord>> {
        if limit == 0 {
            return Ok(Vec::new());
        }
        let filter = extra_filter
            .map(|extra| format!("{} AND {extra}", scope_filter(scope)))
            .unwrap_or_else(|| scope_filter(scope));
        let query = VectorQuery::new("", Vec::new(), limit)
            .with_filter(filter)
            .with_output_fields(
                CORRECTION_OUTPUT_FIELDS
                    .iter()
                    .map(|field| (*field).to_string())
                    .collect(),
            );
        self.corrections
            .query(query)?
            .into_iter()
            .map(|doc| correction_from_doc(&doc))
            .filter(|record| {
                record
                    .as_ref()
                    .map_or(true, |correction| correction.scope.matches_filter(scope))
            })
            .collect()
    }

    pub fn scan_artifacts(
        &self,
        scope: &MemoryScope,
        limit: usize,
        at_ms: Option<i64>,
    ) -> ZResult<Vec<ArtifactRecord>> {
        if limit == 0 {
            return Ok(Vec::new());
        }
        let query = VectorQuery::new("", Vec::new(), limit)
            .with_filter(scope_filter(scope))
            .with_output_fields(
                ARTIFACT_OUTPUT_FIELDS
                    .iter()
                    .map(|field| (*field).to_string())
                    .collect(),
            );
        let mut artifacts = self
            .artifacts
            .query(query)?
            .into_iter()
            .map(|doc| artifact_from_doc(&doc))
            .collect::<ZResult<Vec<_>>>()?;
        artifacts.retain(|artifact| {
            matches!(artifact.status, MemoryStatus::Active)
                && artifact.scope.matches_filter(scope)
                && at_ms.map_or(true, |at| {
                    artifact.valid_from_ms.map_or(true, |from| from <= at)
                        && artifact.valid_to_ms.map_or(true, |to| at < to)
                })
        });
        Ok(artifacts)
    }

    pub fn scan_claims(
        &self,
        scope: &MemoryScope,
        limit: usize,
        at_ms: Option<i64>,
    ) -> ZResult<Vec<ClaimRecord>> {
        if limit == 0 {
            return Ok(Vec::new());
        }
        let query = VectorQuery::new("", Vec::new(), limit)
            .with_filter(scope_filter(scope))
            .with_output_fields(
                CLAIM_OUTPUT_FIELDS
                    .iter()
                    .map(|field| (*field).to_string())
                    .collect(),
            );
        let mut claims = self
            .claims
            .scan_filter_only(query)?
            .into_iter()
            .map(|doc| claim_from_doc(&doc))
            .collect::<ZResult<Vec<_>>>()?;
        claims.retain(|claim| {
            matches!(claim.status, MemoryStatus::Active)
                && claim.scope.matches_filter(scope)
                && at_ms.map_or(true, |at| {
                    claim.valid_from_ms.map_or(true, |from| from <= at)
                        && claim.valid_to_ms.map_or(true, |to| at < to)
                })
        });
        claims.truncate(limit);
        Ok(claims)
    }

    pub(crate) fn claim_slot_ids_for_evidence(
        &self,
        scope: &MemoryScope,
        source_span_ids: &HashSet<&str>,
        source_episode_ids: &HashSet<&str>,
    ) -> ZResult<HashSet<MemoryId>> {
        if source_span_ids.is_empty() && source_episode_ids.is_empty() {
            return Ok(HashSet::new());
        }
        Ok(self
            .scan_claims(scope, usize::MAX, None)?
            .into_iter()
            .filter(|claim| {
                claim
                    .source_span_ids
                    .iter()
                    .any(|span_id| source_span_ids.contains(span_id.as_str()))
                    || claim
                        .source_episode_ids
                        .iter()
                        .any(|episode_id| source_episode_ids.contains(episode_id.as_str()))
            })
            .filter_map(|claim| claim.slot_id)
            .collect())
    }

    pub fn scan_current_claims(
        &self,
        scope: &MemoryScope,
        limit: usize,
        at_ms: Option<i64>,
    ) -> ZResult<Vec<ClaimRecord>> {
        if limit == 0 {
            return Ok(Vec::new());
        }
        let claims = self.scan_claims(scope, limit.saturating_mul(4).max(limit), at_ms)?;
        let corrections = self.scan_claim_corrections_for_claims(scope, &claims, at_ms)?;
        let claims = apply_corrections_to_claims(claims, &corrections, at_ms);
        Ok(resolve_current_claims(claims, limit))
    }

    pub(crate) fn scan_current_claims_for_slot_ids(
        &self,
        scope: &MemoryScope,
        slot_ids: &HashSet<MemoryId>,
        limit: usize,
        at_ms: Option<i64>,
    ) -> ZResult<Vec<ClaimRecord>> {
        let claims = self.scan_claim_versions_for_slot_ids(scope, slot_ids, limit, at_ms)?;
        let corrections = self.scan_claim_corrections_for_claims(scope, &claims, at_ms)?;
        Ok(resolve_current_claims(
            apply_corrections_to_claims(claims, &corrections, at_ms),
            limit,
        ))
    }

    pub(crate) fn scan_claim_versions_for_slot_ids(
        &self,
        scope: &MemoryScope,
        slot_ids: &HashSet<MemoryId>,
        limit: usize,
        at_ms: Option<i64>,
    ) -> ZResult<Vec<ClaimRecord>> {
        if slot_ids.is_empty() || limit == 0 {
            return Ok(Vec::new());
        }
        let mut by_id = HashMap::<MemoryId, ClaimRecord>::new();
        let mut slot_ids = slot_ids.iter().cloned().collect::<Vec<_>>();
        slot_ids.sort_unstable();
        for chunk in slot_ids.chunks(MAX_CONTAINS_FILTER_VALUES) {
            let filter = format!(
                "{} AND ({})",
                scope_filter(scope),
                sql_or_eq_list("slot_id", chunk.iter().map(String::as_str)),
            );
            let query = VectorQuery::new("", Vec::new(), limit)
                .with_filter(filter)
                .with_output_fields(
                    CLAIM_OUTPUT_FIELDS
                        .iter()
                        .map(|field| (*field).to_string())
                        .collect(),
                );
            for claim in self
                .claims
                .scan_filter_only(query)?
                .into_iter()
                .map(|doc| claim_from_doc(&doc))
                .filter_map(Result::ok)
            {
                if claim.scope.matches_filter(scope)
                    && claim
                        .slot_id
                        .as_ref()
                        .is_some_and(|slot_id| slot_ids.contains(slot_id))
                    && at_ms.is_none_or(|at| {
                        claim.valid_from_ms.is_none_or(|from| from <= at)
                            && claim.valid_to_ms.is_none_or(|to| at < to)
                    })
                {
                    by_id.insert(claim.id.clone(), claim);
                }
            }
        }
        Ok(by_id.into_values().collect())
    }

    pub(crate) fn scan_current_claims_for_subjects(
        &self,
        scope: &MemoryScope,
        subjects: &HashSet<(Option<MemoryId>, String)>,
        limit: usize,
        at_ms: Option<i64>,
    ) -> ZResult<Vec<ClaimRecord>> {
        if subjects.is_empty() || limit == 0 {
            return Ok(Vec::new());
        }
        let mut clauses = subjects
            .iter()
            .map(|(entity_id, subject_key)| match entity_id {
                Some(entity_id) => {
                    format!("subject_entity_id = '{}'", sql_escape(entity_id))
                }
                None => format!("subject_key = '{}'", sql_escape(subject_key)),
            })
            .collect::<Vec<_>>();
        clauses.sort_unstable();
        let mut by_id = HashMap::<MemoryId, ClaimRecord>::new();
        for chunk in clauses.chunks(MAX_CONTAINS_FILTER_VALUES) {
            let query = VectorQuery::new("", Vec::new(), limit)
                .with_filter(format!(
                    "{} AND ({})",
                    scope_filter(scope),
                    chunk.join(" OR "),
                ))
                .with_output_fields(
                    CLAIM_OUTPUT_FIELDS
                        .iter()
                        .map(|field| (*field).to_string())
                        .collect(),
                );
            for claim in self
                .claims
                .scan_filter_only(query)?
                .into_iter()
                .map(|doc| claim_from_doc(&doc))
                .filter_map(Result::ok)
            {
                let matches_subject = subjects.iter().any(|(entity_id, subject_key)| {
                    entity_id.is_some() && entity_id == &claim.subject_entity_id
                        || entity_id.is_none()
                            && canonical_slot_part(claim.subject.as_deref().unwrap_or_default())
                                == *subject_key
                });
                if claim.scope.matches_filter(scope)
                    && matches_subject
                    && at_ms.map_or(true, |at| {
                        claim.valid_from_ms.map_or(true, |from| from <= at)
                            && claim.valid_to_ms.map_or(true, |to| at < to)
                    })
                {
                    by_id.insert(claim.id.clone(), claim);
                }
            }
        }
        let claims = by_id.into_values().collect::<Vec<_>>();
        let corrections = self.scan_claim_corrections_for_claims(scope, &claims, at_ms)?;
        Ok(resolve_current_claims(
            apply_corrections_to_claims(claims, &corrections, at_ms),
            limit,
        ))
    }

    pub(crate) fn claims_by_ids(
        &self,
        scope: &MemoryScope,
        claim_ids: &[MemoryId],
    ) -> ZResult<Vec<ClaimRecord>> {
        let mut claim_ids = claim_ids.to_vec();
        claim_ids.sort();
        claim_ids.dedup();
        let mut by_id = HashMap::new();
        for chunk in claim_ids.chunks(MAX_CONTAINS_FILTER_VALUES) {
            let query = VectorQuery::new("", Vec::new(), MAX_VECTOR_QUERY_TOPK)
                .with_filter(format!(
                    "{} AND ({})",
                    scope_filter(scope),
                    sql_or_eq_list("id", chunk.iter().map(String::as_str)),
                ))
                .with_output_fields(
                    CLAIM_OUTPUT_FIELDS
                        .iter()
                        .map(|field| (*field).to_string())
                        .collect(),
                );
            for claim in self
                .claims
                .query(query)?
                .into_iter()
                .map(|doc| claim_from_doc(&doc))
                .collect::<ZResult<Vec<_>>>()?
            {
                by_id.insert(claim.id.clone(), claim);
            }
        }
        let mut claims = by_id.into_values().collect::<Vec<_>>();
        claims.sort_by(|a, b| a.id.cmp(&b.id));
        Ok(claims)
    }

    pub(super) fn current_claims_for_rule_targets(
        &self,
        scope: &MemoryScope,
        rules: &[RuleRecord],
        generated_claims: &[ClaimRecord],
        at_ms: Option<i64>,
    ) -> ZResult<Vec<ClaimRecord>> {
        let mut slot_ids = rules
            .iter()
            .filter_map(|rule| rule.target_slot_id.clone())
            .collect::<HashSet<_>>();
        let generic_subjects = rules
            .iter()
            .filter(|rule| matches!(rule.target_match, RuleTargetMatch::AnyActiveSlotForSubject))
            .map(|rule| {
                (
                    rule.target_subject_entity_id.clone(),
                    rule.target_subject_key.clone(),
                )
            })
            .collect::<HashSet<_>>();
        if !generic_subjects.is_empty() {
            for slot in self.scan_slots(scope, usize::MAX, at_ms)? {
                if generic_subjects
                    .contains(&(slot.subject_entity_id.clone(), slot.subject_key.clone()))
                {
                    slot_ids.insert(slot.slot_key);
                }
            }
        }
        let mut claims =
            self.scan_current_claims_for_slot_ids(scope, &slot_ids, usize::MAX, at_ms)?;
        if !generic_subjects.is_empty() {
            claims.extend(self.scan_current_claims_for_subjects(
                scope,
                &generic_subjects,
                usize::MAX,
                at_ms,
            )?);
        }
        claims.extend(
            generated_claims
                .iter()
                .filter(|claim| {
                    rules.iter().any(|rule| {
                        rule.target_slot_id.as_ref() == claim.slot_id.as_ref()
                            || (matches!(rule.target_match, RuleTargetMatch::ExactSlot)
                                && canonical_slot_part(
                                    claim.subject.as_deref().unwrap_or_default(),
                                ) == rule.target_subject_key
                                && canonical_slot_part(
                                    claim.predicate.as_deref().unwrap_or_default(),
                                ) == rule.target_predicate_key)
                            || (matches!(
                                rule.target_match,
                                RuleTargetMatch::AnyActiveSlotForSubject
                            ) && (rule.target_subject_entity_id.is_some()
                                && rule.target_subject_entity_id == claim.subject_entity_id
                                || rule.target_subject_entity_id.is_none()
                                    && canonical_slot_part(
                                        claim.subject.as_deref().unwrap_or_default(),
                                    ) == rule.target_subject_key))
                    })
                })
                .cloned(),
        );
        dedupe_claims_by_id(&mut claims);
        Ok(claims)
    }

    pub(super) fn current_claims_for_rule_triggers(
        &self,
        scope: &MemoryScope,
        rules: &[RuleRecord],
        at_ms: Option<i64>,
    ) -> ZResult<Vec<ClaimRecord>> {
        let slot_ids = rules
            .iter()
            .filter_map(|rule| rule.trigger_slot_id.clone())
            .collect::<HashSet<_>>();
        let mut claims =
            self.scan_current_claims_for_slot_ids(scope, &slot_ids, usize::MAX, at_ms)?;
        let resolved_slot_ids = claims
            .iter()
            .map(claim_slot_lifecycle_key)
            .collect::<HashSet<_>>();
        if rules.iter().all(|rule| {
            rule.trigger_slot_id
                .as_ref()
                .is_some_and(|slot_id| resolved_slot_ids.contains(slot_id))
                || claims
                    .iter()
                    .any(|claim| rule_trigger_matches_claim(rule, claim))
        }) {
            return Ok(claims);
        }

        let broad_claims = self.scan_current_claims(scope, usize::MAX, at_ms)?;
        claims.extend(broad_claims.into_iter().filter(|claim| {
            rules
                .iter()
                .any(|rule| rule_trigger_matches_claim(rule, claim))
        }));
        dedupe_claims_by_id(&mut claims);
        Ok(claims)
    }

    pub fn scan_profiles(
        &self,
        scope: &MemoryScope,
        limit: usize,
        at_ms: Option<i64>,
    ) -> ZResult<Vec<ProfileRecord>> {
        if limit == 0 {
            return Ok(Vec::new());
        }
        let query = VectorQuery::new("", Vec::new(), limit)
            .with_filter(scope_filter(scope))
            .with_output_fields(
                PROFILE_OUTPUT_FIELDS
                    .iter()
                    .map(|field| (*field).to_string())
                    .collect(),
            );
        let mut profiles = self
            .profiles
            .query(query)?
            .into_iter()
            .map(|doc| profile_from_doc(&doc))
            .collect::<ZResult<Vec<_>>>()?;
        profiles.retain(|profile| {
            matches!(profile.status, MemoryStatus::Active)
                && profile.scope.matches_filter(scope)
                && at_ms.map_or(true, |at| {
                    profile.valid_from_ms.map_or(true, |from| from <= at)
                        && profile.valid_to_ms.map_or(true, |to| at < to)
                })
        });
        Ok(profiles)
    }
}

fn fuse_ranked_slot_ids(vector: &[MemoryId], lexical: &[MemoryId], k: usize) -> Vec<MemoryId> {
    const RRF_K: f32 = 60.0;
    if k == 0 {
        return Vec::new();
    }
    let mut scores = HashMap::<MemoryId, f32>::new();
    for (rank, slot_id) in vector.iter().enumerate() {
        *scores.entry(slot_id.clone()).or_default() += 1.0 / (RRF_K + rank as f32 + 1.0);
    }
    for (rank, slot_id) in lexical.iter().enumerate() {
        *scores.entry(slot_id.clone()).or_default() += 1.0 / (RRF_K + rank as f32 + 1.0);
    }
    let mut ranked = scores.into_iter().collect::<Vec<_>>();
    ranked.sort_by(|a, b| {
        b.1.partial_cmp(&a.1)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| a.0.cmp(&b.0))
    });
    ranked
        .into_iter()
        .map(|(slot_id, _)| slot_id)
        .take(k)
        .collect()
}
