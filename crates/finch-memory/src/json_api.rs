use crate::{
    add_correction, build_answer_ready_state_context, build_context, build_query_state_context,
    date_day_words, evaluate_retrieval_baseline, evaluate_span_hits_with_admission, lexical_terms,
    AnswerEmission, AnswerReadyStateRequest, AnswerSupportContract, ArtifactRecord,
    BiTemporalQuery, ChunkOptions, ContextInput, ContextOptions, CorrectionInput, EdgeInput,
    EntityInput, EpisodeInput, ExtractionFailure, ExtractionLeaseRequest, HybridSpanSearch,
    ManualClaimInput, MemoryId, MemoryScope, MemoryStore, ProfileInput, SlotAliasInput,
    SpanSearchHit, StateMutationBatch, StateReadRole, StateReadSelection, StateReadView,
};
use finch_types::{Status, ZResult};
use serde::Deserialize;
use std::collections::HashSet;

impl MemoryStore {
    /// Validates a JSON answer emission against a JSON support contract. Returns the result as
    /// JSON.
    pub fn validate_answer_emission_json(
        &self,
        scope_json: &str,
        support_json: &str,
        emission_json: &str,
    ) -> ZResult<String> {
        let scope = serde_json::from_str::<MemoryScope>(scope_json).map_err(json_status)?;
        let support =
            serde_json::from_str::<AnswerSupportContract>(support_json).map_err(json_status)?;
        let emission =
            serde_json::from_str::<AnswerEmission>(emission_json).map_err(json_status)?;
        let validated = self.validate_answer_emission(&scope, &support, emission)?;
        serde_json::to_string(&validated).map_err(json_status)
    }

    /// Validates a JSON answer emission against a JSON context packet. Returns the result as JSON.
    pub fn validate_answer_context_json(
        &self,
        scope_json: &str,
        context_json: &str,
        emission_json: &str,
    ) -> ZResult<String> {
        let scope = serde_json::from_str::<MemoryScope>(scope_json).map_err(json_status)?;
        let context = serde_json::from_str::<crate::CompiledMemoryContext>(context_json)
            .map_err(json_status)?;
        let emission =
            serde_json::from_str::<AnswerEmission>(emission_json).map_err(json_status)?;
        let validated = self.validate_answer_context(&scope, &context, emission)?;
        serde_json::to_string(&validated).map_err(json_status)
    }

    /// Validates a JSON answer emission against a JSON context packet. Returns the grounded answer
    /// as JSON.
    pub fn finalize_answer_context_json(
        &self,
        scope_json: &str,
        context_json: &str,
        emission_json: &str,
    ) -> ZResult<String> {
        let scope = serde_json::from_str::<MemoryScope>(scope_json).map_err(json_status)?;
        let context = serde_json::from_str::<crate::CompiledMemoryContext>(context_json)
            .map_err(json_status)?;
        let emission =
            serde_json::from_str::<AnswerEmission>(emission_json).map_err(json_status)?;
        let grounded = self.finalize_answer_context(&scope, &context, emission)?;
        serde_json::to_string(&grounded).map_err(json_status)
    }

    /// Applies a JSON state mutation batch. Returns the result as JSON.
    pub fn apply_state_mutation_batch_json(&self, batch_json: &str) -> ZResult<String> {
        let batch = serde_json::from_str::<StateMutationBatch>(batch_json).map_err(json_status)?;
        let result = self.apply_state_mutation_batch(batch)?;
        serde_json::to_string(&result).map_err(json_status)
    }

    /// Projects answer-ready state for a JSON request. Returns the projection as JSON.
    pub fn project_answer_ready_state_json(&self, request_json: &str) -> ZResult<String> {
        let request = serde_json::from_str::<AnswerReadyStateJsonRequest>(request_json)
            .map_err(json_status)?;
        let projection = self.project_answer_ready_state(
            &request.scope,
            &AnswerReadyStateRequest {
                projection_seed: &request.projection_seed,
                query_text: &request.query_text,
                evidence_hits: &request.evidence_hits,
                selections: &request.selections,
                target_selections: request.target_selections.as_deref(),
                claim_limit: request.claim_limit,
                entity_limit: request.entity_limit,
                temporal: request.temporal,
            },
        )?;
        serde_json::to_string(&projection).map_err(json_status)
    }

    /// Ingests a JSON episode and writes it. Returns the episode and its spans as JSON.
    pub fn ingest_episode_json(
        &self,
        input_json: &str,
        ingested_at_ms: i64,
        chunk_options_json: Option<&str>,
    ) -> ZResult<String> {
        let input = serde_json::from_str::<EpisodeInput>(input_json).map_err(json_status)?;
        let options = match chunk_options_json {
            Some(json) => serde_json::from_str::<ChunkOptions>(json).map_err(json_status)?,
            None => ChunkOptions::default(),
        };
        let ingested = self.ingest_episode(input, ingested_at_ms, &options)?;
        serde_json::to_string(&ingested).map_err(json_status)
    }

    /// Writes a JSON artifact record. Returns the record as JSON.
    pub fn append_artifact_json(&self, record_json: &str) -> ZResult<String> {
        let artifact = serde_json::from_str::<ArtifactRecord>(record_json).map_err(json_status)?;
        self.append_artifact(&artifact)?;
        serde_json::to_string(&artifact).map_err(json_status)
    }

    /// Cuts artifact text into spans and writes the artifact and spans. Returns them as JSON.
    pub fn ingest_artifact_text_json(
        &self,
        record_json: &str,
        text: &str,
        chunk_options_json: Option<&str>,
    ) -> ZResult<String> {
        let artifact = serde_json::from_str::<ArtifactRecord>(record_json).map_err(json_status)?;
        let options = match chunk_options_json {
            Some(json) => serde_json::from_str::<ChunkOptions>(json).map_err(json_status)?,
            None => ChunkOptions::default(),
        };
        let ingested = self.ingest_artifact_text(artifact, text, &options)?;
        serde_json::to_string(&ingested).map_err(json_status)
    }

    /// Writes a correction from JSON input. Returns the record as JSON.
    pub fn add_correction_json(&self, input_json: &str, created_at_ms: i64) -> ZResult<String> {
        let input = serde_json::from_str::<CorrectionInput>(input_json).map_err(json_status)?;
        let correction = add_correction(input, created_at_ms);
        self.add_correction(&correction)?;
        serde_json::to_string(&correction).map_err(json_status)
    }

    /// Deletes every record of a JSON scope and of each scope inside it. Returns the report as
    /// JSON.
    pub fn erase_scope_json(&self, scope_json: &str) -> ZResult<String> {
        let scope = serde_json::from_str::<MemoryScope>(scope_json).map_err(json_status)?;
        let report = self.erase_scope(&scope)?;
        serde_json::to_string(&report).map_err(json_status)
    }

    /// Deletes episodes of a JSON scope and every record derived from them. Returns the report as
    /// JSON.
    pub fn erase_episodes_json(
        &self,
        scope_json: &str,
        episode_ids: Vec<String>,
    ) -> ZResult<String> {
        let scope = serde_json::from_str::<MemoryScope>(scope_json).map_err(json_status)?;
        let report = self.erase_episodes(&scope, &episode_ids)?;
        serde_json::to_string(&report).map_err(json_status)
    }

    /// Deletes what the forgets of a JSON scope hide, for forgets that took effect before
    /// `before_ms`. Returns the report as JSON.
    pub fn purge_forgotten_json(&self, scope_json: &str, before_ms: i64) -> ZResult<String> {
        let scope = serde_json::from_str::<MemoryScope>(scope_json).map_err(json_status)?;
        let report = self.purge_forgotten(&scope, before_ms)?;
        serde_json::to_string(&report).map_err(json_status)
    }

    /// Writes a claim from JSON input with an optional embedding. Returns the record as JSON.
    pub fn add_manual_claim_json(
        &self,
        input_json: &str,
        embedding: Option<Vec<f32>>,
    ) -> ZResult<String> {
        let input = serde_json::from_str::<ManualClaimInput>(input_json).map_err(json_status)?;
        let claim = self.add_manual_claim(input, embedding.as_deref())?;
        serde_json::to_string(&claim).map_err(json_status)
    }

    /// Writes a profile from JSON input. Returns the record as JSON.
    pub fn add_profile_json(&self, input_json: &str) -> ZResult<String> {
        let input = serde_json::from_str::<ProfileInput>(input_json).map_err(json_status)?;
        let profile = self.add_profile(input)?;
        serde_json::to_string(&profile).map_err(json_status)
    }

    /// Writes an entity from JSON input with an optional embedding. Returns the record as JSON.
    pub fn add_entity_json(
        &self,
        input_json: &str,
        embedding: Option<Vec<f32>>,
    ) -> ZResult<String> {
        let input = serde_json::from_str::<EntityInput>(input_json).map_err(json_status)?;
        let entity = self.add_entity(input, embedding.as_deref())?;
        serde_json::to_string(&entity).map_err(json_status)
    }

    /// Writes an entity edge from JSON input. Returns the record as JSON.
    pub fn add_edge_json(&self, input_json: &str) -> ZResult<String> {
        let input = serde_json::from_str::<EdgeInput>(input_json).map_err(json_status)?;
        let edge = self.add_edge(input)?;
        serde_json::to_string(&edge).map_err(json_status)
    }

    /// Writes a slot alias from JSON input. Returns the record as JSON.
    pub fn add_slot_alias_json(&self, input_json: &str, recorded_at_ms: i64) -> ZResult<String> {
        let input = serde_json::from_str::<SlotAliasInput>(input_json).map_err(json_status)?;
        let alias = self.add_slot_alias(input, recorded_at_ms)?;
        serde_json::to_string(&alias).map_err(json_status)
    }

    /// Returns up to `limit` slot aliases valid at `at_ms`, as JSON.
    pub fn scan_slot_aliases_json(
        &self,
        scope_json: &str,
        limit: usize,
        at_ms: Option<i64>,
    ) -> ZResult<String> {
        let scope = serde_json::from_str::<MemoryScope>(scope_json).map_err(json_status)?;
        let aliases = self.scan_slot_aliases(&scope, limit, at_ms)?;
        serde_json::to_string(&aliases).map_err(json_status)
    }

    /// Returns the `k` spans nearest to the embedding, as JSON.
    pub fn query_spans_json(
        &self,
        scope_json: &str,
        query_embedding: Vec<f32>,
        k: usize,
        at_ms: Option<i64>,
    ) -> ZResult<String> {
        let scope = serde_json::from_str::<MemoryScope>(scope_json).map_err(json_status)?;
        let hits = self
            .query_spans(&scope, query_embedding, k, at_ms, None)?
            .hits;
        serde_json::to_string(&hits).map_err(json_status)
    }

    /// Returns the top `k` spans that match the query terms, as JSON.
    pub fn keyword_search_spans_json(
        &self,
        scope_json: &str,
        query_text: &str,
        k: usize,
        scan_limit: usize,
        at_ms: Option<i64>,
    ) -> ZResult<String> {
        let scope = serde_json::from_str::<MemoryScope>(scope_json).map_err(json_status)?;
        let hits = self.keyword_search_spans(&scope, query_text, k, scan_limit, at_ms)?;
        serde_json::to_string(&hits).map_err(json_status)
    }

    /// Returns the top `k` fused hits of vector and keyword search, as JSON.
    pub fn hybrid_search_spans_json(
        &self,
        scope_json: &str,
        query_embedding: Vec<f32>,
        query_text: &str,
        k: usize,
        scan_limit: usize,
        at_ms: Option<i64>,
    ) -> ZResult<String> {
        let scope = serde_json::from_str::<MemoryScope>(scope_json).map_err(json_status)?;
        let hits = self
            .hybrid_search_spans(
                &scope,
                HybridSpanSearch {
                    query_embedding,
                    query_text,
                    k,
                    scan_limit,
                    at_ms,
                },
            )?
            .fused_hits;
        serde_json::to_string(&hits).map_err(json_status)
    }

    /// Returns the vector, keyword, and fused hits of a hybrid search, as JSON.
    pub fn hybrid_search_spans_debug_json(
        &self,
        scope_json: &str,
        query_embedding: Vec<f32>,
        query_text: &str,
        k: usize,
        scan_limit: usize,
        at_ms: Option<i64>,
    ) -> ZResult<String> {
        let scope = serde_json::from_str::<MemoryScope>(scope_json).map_err(json_status)?;
        let debug = self.hybrid_search_spans(
            &scope,
            HybridSpanSearch {
                query_embedding,
                query_text,
                k,
                scan_limit,
                at_ms,
            },
        )?;
        serde_json::to_string(&debug).map_err(json_status)
    }

    /// Adds neighbor spans around each JSON hit. Returns the hits as JSON.
    pub fn complete_span_evidence_json(
        &self,
        scope_json: &str,
        hits_json: &str,
        before: usize,
        after: usize,
        scan_limit: usize,
        at_ms: Option<i64>,
    ) -> ZResult<String> {
        let scope = serde_json::from_str::<MemoryScope>(scope_json).map_err(json_status)?;
        let hits = serde_json::from_str::<Vec<SpanSearchHit>>(hits_json).map_err(json_status)?;
        let completed =
            self.complete_span_evidence(&scope, &hits, before, after, scan_limit, at_ms)?;
        serde_json::to_string(&completed).map_err(json_status)
    }

    /// Scores JSON hits against JSON span and token lists. Returns the metrics as JSON.
    pub fn evaluate_span_hits_json(
        &self,
        hits_json: &str,
        relevant_span_ids_json: &str,
        required_exact_tokens_json: &str,
        stale_or_inadmissible_span_ids_json: &str,
        k: usize,
    ) -> ZResult<String> {
        let hits = serde_json::from_str::<Vec<SpanSearchHit>>(hits_json).map_err(json_status)?;
        let relevant =
            serde_json::from_str::<Vec<String>>(relevant_span_ids_json).map_err(json_status)?;
        let exact_tokens =
            serde_json::from_str::<Vec<String>>(required_exact_tokens_json).map_err(json_status)?;
        let stale = serde_json::from_str::<Vec<String>>(stale_or_inadmissible_span_ids_json)
            .map_err(json_status)?;
        let metrics = evaluate_span_hits_with_admission(&hits, &relevant, &exact_tokens, &stale, k);
        serde_json::to_string(&metrics).map_err(json_status)
    }

    /// Compares vector, keyword, and hybrid hits from a JSON request. Returns the report as JSON.
    pub fn evaluate_retrieval_baseline_json(&self, request_json: &str) -> ZResult<String> {
        let request = serde_json::from_str::<RetrievalBaselineJsonRequest>(request_json)
            .map_err(json_status)?;
        let report = evaluate_retrieval_baseline(
            &crate::RetrievalBaselineHits {
                vector: &request.vector_hits,
                keyword: &request.keyword_hits,
                hybrid: &request.hybrid_hits,
            },
            &request.relevant_span_ids,
            &request.required_exact_tokens,
            &request.stale_or_inadmissible_span_ids,
            request.k,
        );
        serde_json::to_string(&report).map_err(json_status)
    }

    /// Returns up to `limit` corrections, as JSON.
    pub fn scan_corrections_json(&self, scope_json: &str, limit: usize) -> ZResult<String> {
        let scope = serde_json::from_str::<MemoryScope>(scope_json).map_err(json_status)?;
        let records = self.scan_corrections(&scope, limit)?;
        serde_json::to_string(&records).map_err(json_status)
    }

    /// Leases extraction jobs for a JSON `ExtractionLeaseRequest`. Returns the jobs as JSON.
    pub fn lease_extraction_jobs_json(&self, request_json: &str) -> ZResult<String> {
        let request =
            serde_json::from_str::<ExtractionLeaseRequest>(request_json).map_err(json_status)?;
        let jobs = self.lease_extraction_jobs(&request)?;
        serde_json::to_string(&jobs).map_err(json_status)
    }

    /// Marks a leased extraction job done. Returns the job as JSON.
    pub fn complete_extraction_job_json(
        &self,
        job_id: &str,
        worker_id: &str,
        tenant_id: Option<&str>,
    ) -> ZResult<String> {
        let job = self.complete_extraction_job(job_id, worker_id, tenant_id)?;
        serde_json::to_string(&job).map_err(json_status)
    }

    /// Records a JSON `ExtractionFailure`. Returns the job as JSON.
    pub fn fail_extraction_job_json(&self, failure_json: &str) -> ZResult<String> {
        let failure =
            serde_json::from_str::<ExtractionFailure>(failure_json).map_err(json_status)?;
        let job = self.fail_extraction_job(&failure)?;
        serde_json::to_string(&job).map_err(json_status)
    }

    /// Returns a failed extraction job to pending. Returns the job as JSON.
    pub fn retry_extraction_job_json(
        &self,
        job_id: &str,
        tenant_id: Option<&str>,
    ) -> ZResult<String> {
        let job = self.retry_extraction_job(job_id, tenant_id)?;
        serde_json::to_string(&job).map_err(json_status)
    }

    /// Marks a failed extraction job skipped. Returns the job as JSON.
    pub fn skip_extraction_job_json(
        &self,
        job_id: &str,
        tenant_id: Option<&str>,
    ) -> ZResult<String> {
        let job = self.skip_extraction_job(job_id, tenant_id)?;
        serde_json::to_string(&job).map_err(json_status)
    }

    /// Returns the extraction backlog of a JSON scope, as JSON.
    pub fn extraction_backlog_json(&self, scope_json: &str) -> ZResult<String> {
        let scope = serde_json::from_str::<MemoryScope>(scope_json).map_err(json_status)?;
        let backlog = self.extraction_backlog(&scope)?;
        serde_json::to_string(&backlog).map_err(json_status)
    }

    /// Returns up to `limit` active claim versions valid at `at_ms`, as JSON.
    pub fn scan_claims_json(
        &self,
        scope_json: &str,
        limit: usize,
        at_ms: Option<i64>,
    ) -> ZResult<String> {
        let scope = serde_json::from_str::<MemoryScope>(scope_json).map_err(json_status)?;
        let records = self.scan_claims(&scope, limit, at_ms)?;
        serde_json::to_string(&records).map_err(json_status)
    }

    /// Returns the active claim `id` of the scope that is valid at `at_ms`, as JSON, or `null`.
    pub fn get_claim_json(
        &self,
        scope_json: &str,
        id: &str,
        at_ms: Option<i64>,
    ) -> ZResult<String> {
        let scope = serde_json::from_str::<MemoryScope>(scope_json).map_err(json_status)?;
        let claim = self.get_claim(&scope, id, at_ms)?;
        serde_json::to_string(&claim).map_err(json_status)
    }

    /// Returns up to `limit` current claims valid at `at_ms`, as JSON.
    pub fn scan_current_claims_json(
        &self,
        scope_json: &str,
        limit: usize,
        at_ms: Option<i64>,
    ) -> ZResult<String> {
        let scope = serde_json::from_str::<MemoryScope>(scope_json).map_err(json_status)?;
        let records = self.scan_current_claims(&scope, limit, at_ms)?;
        serde_json::to_string(&records).map_err(json_status)
    }

    /// Returns up to `limit` artifacts valid at `at_ms`, as JSON.
    pub fn scan_artifacts_json(
        &self,
        scope_json: &str,
        limit: usize,
        at_ms: Option<i64>,
    ) -> ZResult<String> {
        let scope = serde_json::from_str::<MemoryScope>(scope_json).map_err(json_status)?;
        let records = self.scan_artifacts(&scope, limit, at_ms)?;
        serde_json::to_string(&records).map_err(json_status)
    }

    /// Returns up to `limit` profiles valid at `at_ms`, as JSON.
    pub fn scan_profiles_json(
        &self,
        scope_json: &str,
        limit: usize,
        at_ms: Option<i64>,
    ) -> ZResult<String> {
        let scope = serde_json::from_str::<MemoryScope>(scope_json).map_err(json_status)?;
        let records = self.scan_profiles(&scope, limit, at_ms)?;
        serde_json::to_string(&records).map_err(json_status)
    }

    /// Returns up to `limit` active entities, as JSON.
    pub fn scan_entities_json(&self, scope_json: &str, limit: usize) -> ZResult<String> {
        let scope = serde_json::from_str::<MemoryScope>(scope_json).map_err(json_status)?;
        let records = self.scan_entities(&scope, limit)?;
        serde_json::to_string(&records).map_err(json_status)
    }

    /// Follows entity edges from the seed entities up to `max_depth` hops. Returns the ranked edges
    /// as JSON.
    pub fn expand_edges_json(
        &self,
        scope_json: &str,
        seed_entity_ids_json: &str,
        max_depth: usize,
        limit: usize,
        at_ms: Option<i64>,
    ) -> ZResult<String> {
        let scope = serde_json::from_str::<MemoryScope>(scope_json).map_err(json_status)?;
        let seed_entity_ids =
            serde_json::from_str::<Vec<String>>(seed_entity_ids_json).map_err(json_status)?;
        let hits = self.expand_edges_ranked(&scope, &seed_entity_ids, max_depth, limit, at_ms)?;
        serde_json::to_string(&hits).map_err(json_status)
    }

    /// Builds a context packet from JSON hits. Returns the packet as JSON.
    pub fn build_context_json(
        &self,
        hits_json: &str,
        token_budget: usize,
        include_provenance: bool,
    ) -> ZResult<String> {
        let hits = serde_json::from_str::<Vec<SpanSearchHit>>(hits_json).map_err(json_status)?;
        let context = build_context(
            &hits,
            ContextOptions {
                token_budget,
                include_provenance,
            },
        );
        serde_json::to_string(&context).map_err(json_status)
    }

    /// Builds a context packet from profiles, current claims, artifacts, and the JSON hits. Returns
    /// it as JSON.
    pub fn build_memory_context_json(&self, request_json: &str) -> ZResult<String> {
        let request =
            serde_json::from_str::<MemoryContextJsonRequest>(request_json).map_err(json_status)?;
        let scope = &request.scope;
        let _state_guard = self.lock_state_read(scope)?;
        let limits = &request.limits;
        let profiles = self.scan_profiles(scope, limits.profile_limit, limits.at_ms)?;
        let claims = self.scan_current_claims(scope, limits.claim_limit, limits.at_ms)?;
        let corrections =
            self.scan_context_corrections(scope, &claims, &request.hits, limits.at_ms)?;
        let artifacts = self.scan_artifacts(scope, limits.artifact_limit, limits.at_ms)?;
        let hits = if limits.date_day_words {
            date_day_words(&request.hits, limits.day_words_utc_offset_minutes)
        } else {
            request.hits
        };
        let context = build_query_state_context(
            &ContextInput {
                profiles: &profiles,
                claims: &claims,
                corrections: &corrections,
                artifacts: &artifacts,
                hits: &hits,
                ..Default::default()
            },
            limits.context_options(),
        );
        serde_json::to_string(&context).map_err(json_status)
    }

    /// Evidence hits and answer-target selections a searched context request retrieves.
    fn searched_answer_evidence(
        &self,
        scope: &MemoryScope,
        query_text: &str,
        search: AnswerContextSearchJson,
        explicit_selections: Vec<StateReadSelection>,
        at_ms: Option<i64>,
    ) -> ZResult<(Vec<SpanSearchHit>, Vec<StateReadSelection>)> {
        let AnswerContextSearchJson {
            query_embedding,
            k,
            scan_limit,
            default_view,
            max_answer_targets,
        } = search;
        let slot_emb = query_embedding.clone();
        let (fused_hits, preferred_slot_ids) = self.session.parallel_read_pair(
            || {
                self.hybrid_search_spans(
                    scope,
                    HybridSpanSearch {
                        query_embedding,
                        query_text,
                        k,
                        scan_limit,
                        at_ms,
                    },
                )
                .map(|debug| debug.fused_hits)
            },
            || self.query_current_state_slot_ids(scope, slot_emb, query_text, k, at_ms),
        )?;
        let hits = self.complete_span_evidence(scope, &fused_hits, 2, 2, scan_limit, at_ms)?;
        let hits = self.complete_small_thread_updates(scope, hits, at_ms)?;
        let target_cap = max_answer_targets
            .unwrap_or(MAX_SEARCHED_ANSWER_TARGETS)
            .max(1);
        let selections = merge_searched_selections(
            explicit_selections,
            &preferred_slot_ids,
            default_view,
            target_cap,
        );
        Ok((hits, selections))
    }

    /// Answer-ready context for one request. With `search` set, the evidence and the answer
    /// target slots are retrieved for the query and merged after any explicit `selections`;
    /// otherwise `hits` and `selections` are used as given.
    pub fn build_answer_ready_context_json(&self, request_json: &str) -> ZResult<String> {
        let request =
            serde_json::from_str::<AnswerContextJsonRequest>(request_json).map_err(json_status)?;
        let scope = &request.scope;
        let _state_guard = self.lock_state_read(scope)?;
        let limits = &request.limits;
        let query_text = request.query_text.as_str();
        let (hits, selections) = match request.search {
            Some(search) => self.searched_answer_evidence(
                scope,
                query_text,
                search,
                request.selections,
                limits.at_ms,
            )?,
            None => (request.hits, request.selections),
        };
        let state_projection = self.project_answer_ready_state(
            scope,
            &AnswerReadyStateRequest {
                projection_seed: "json_api",
                query_text,
                evidence_hits: &hits,
                selections: &selections,
                target_selections: None,
                claim_limit: limits.claim_limit,
                entity_limit: limits.claim_limit,
                temporal: BiTemporalQuery {
                    valid_at_ms: limits.at_ms,
                    transaction_at_ms: None,
                },
            },
        )?;
        let mut context_hits =
            self.hydrate_answer_ready_state_evidence(scope, &state_projection, &hits)?;
        if limits.date_day_words {
            context_hits = date_day_words(&context_hits, limits.day_words_utc_offset_minutes);
        }
        let profiles = self.scan_profiles(scope, limits.profile_limit, limits.at_ms)?;
        let terms = unique_terms(lexical_terms(query_text));
        let artifacts = filter_artifacts_by_query(
            self.scan_artifacts(scope, expanded_limit(limits.artifact_limit), limits.at_ms)?,
            &terms,
            limits.artifact_limit,
        );
        let context = build_answer_ready_state_context(
            &profiles,
            &state_projection,
            &artifacts,
            &context_hits,
            limits.context_options(),
        );
        serde_json::to_string(&context).map_err(json_status)
    }
}

/// Request of `project_answer_ready_state_json`: the JSON form of `AnswerReadyStateRequest`.
#[derive(Debug, Deserialize)]
pub struct AnswerReadyStateJsonRequest {
    pub projection_seed: String,
    pub scope: MemoryScope,
    pub query_text: String,
    #[serde(default)]
    pub evidence_hits: Vec<SpanSearchHit>,
    #[serde(default)]
    pub selections: Vec<StateReadSelection>,
    #[serde(default)]
    pub target_selections: Option<Vec<StateReadSelection>>,
    #[serde(default = "default_state_limit")]
    pub claim_limit: usize,
    #[serde(default = "default_state_limit")]
    pub entity_limit: usize,
    #[serde(default)]
    pub temporal: BiTemporalQuery,
}

fn default_state_limit() -> usize {
    256
}

/// Record limits, valid time, and packing budget shared by the context requests.
#[derive(Debug, Deserialize)]
pub(crate) struct ContextLimitsJson {
    pub profile_limit: usize,
    pub claim_limit: usize,
    pub artifact_limit: usize,
    #[serde(default)]
    pub at_ms: Option<i64>,
    #[serde(default = "default_token_budget")]
    pub token_budget: usize,
    pub include_provenance: bool,
    /// Whether the packed spans carry the date after each day word (`date_day_words`).
    #[serde(default)]
    pub date_day_words: bool,
    /// Minutes from UTC of the speakers' time zone, for the day of a message.
    #[serde(default)]
    pub day_words_utc_offset_minutes: i32,
}

impl ContextLimitsJson {
    fn context_options(&self) -> ContextOptions {
        ContextOptions {
            token_budget: self.token_budget,
            include_provenance: self.include_provenance,
        }
    }
}

#[derive(Debug, Deserialize)]
pub struct MemoryContextJsonRequest {
    pub scope: MemoryScope,
    #[serde(default)]
    pub hits: Vec<SpanSearchHit>,
    #[serde(flatten)]
    pub limits: ContextLimitsJson,
}

/// Evidence retrieval for an answer context: hybrid span search plus answer-target slots.
#[derive(Debug, Deserialize)]
pub(crate) struct AnswerContextSearchJson {
    pub query_embedding: Vec<f32>,
    pub k: usize,
    pub scan_limit: usize,
    #[serde(default)]
    pub default_view: StateReadView,
    #[serde(default)]
    pub max_answer_targets: Option<usize>,
}

#[derive(Debug, Deserialize)]
pub struct AnswerContextJsonRequest {
    pub scope: MemoryScope,
    pub query_text: String,
    #[serde(default)]
    pub hits: Vec<SpanSearchHit>,
    #[serde(default)]
    pub selections: Vec<StateReadSelection>,
    #[serde(default)]
    pub search: Option<AnswerContextSearchJson>,
    #[serde(flatten)]
    pub limits: ContextLimitsJson,
}

#[derive(Debug, Deserialize)]
pub struct RetrievalBaselineJsonRequest {
    pub vector_hits: Vec<SpanSearchHit>,
    pub keyword_hits: Vec<SpanSearchHit>,
    pub hybrid_hits: Vec<SpanSearchHit>,
    #[serde(default)]
    pub relevant_span_ids: Vec<String>,
    #[serde(default)]
    pub required_exact_tokens: Vec<String>,
    #[serde(default)]
    pub stale_or_inadmissible_span_ids: Vec<String>,
    pub k: usize,
}

fn default_token_budget() -> usize {
    ContextOptions::default().token_budget
}

const MAX_SEARCHED_ANSWER_TARGETS: usize = 2;

/// Preserves caller selections with their views and roles, then appends searched slots up to
/// `max_answer_targets` total targets so tail slots stay in capped supporting coverage.
fn merge_searched_selections(
    explicit: Vec<StateReadSelection>,
    searched_slot_ids: &[MemoryId],
    default_view: StateReadView,
    max_answer_targets: usize,
) -> Vec<StateReadSelection> {
    let mut seen = std::collections::BTreeSet::new();
    let mut target_count = 0usize;
    let mut merged = Vec::with_capacity(explicit.len() + searched_slot_ids.len());
    for selection in explicit {
        if matches!(selection.role, StateReadRole::AnswerTarget) {
            target_count += 1;
        }
        seen.insert(selection.slot_id.clone());
        merged.push(selection);
    }
    for slot_id in searched_slot_ids {
        if !seen.insert(slot_id.clone()) {
            continue;
        }
        let role = if target_count < max_answer_targets {
            target_count += 1;
            StateReadRole::AnswerTarget
        } else {
            StateReadRole::Supporting
        };
        merged.push(StateReadSelection {
            slot_id: slot_id.clone(),
            view: default_view,
            role,
        });
    }
    merged
}

fn json_status(err: serde_json::Error) -> Status {
    Status::invalid_argument(format!("memory JSON API error: {err}"))
}

fn expanded_limit(limit: usize) -> usize {
    limit.saturating_mul(8).max(limit)
}

fn filter_artifacts_by_query(
    artifacts: Vec<ArtifactRecord>,
    terms: &[String],
    limit: usize,
) -> Vec<ArtifactRecord> {
    rank_and_filter(artifacts, terms, limit, |artifact| {
        format!(
            "{} {} {} {}",
            artifact.title,
            artifact.uri.as_deref().unwrap_or(""),
            artifact.blob_ref.as_deref().unwrap_or(""),
            artifact.metadata_json.as_deref().unwrap_or("")
        )
    })
}

fn rank_and_filter<T>(
    records: Vec<T>,
    terms: &[String],
    limit: usize,
    text: impl Fn(&T) -> String,
) -> Vec<T> {
    if limit == 0 {
        return Vec::new();
    }
    if terms.is_empty() {
        return records.into_iter().take(limit).collect();
    }
    let mut scored = records
        .into_iter()
        .filter_map(|record| {
            let haystack = text(&record).to_lowercase();
            let score = terms
                .iter()
                .filter(|term| haystack.contains(term.as_str()))
                .count();
            (score > 0).then_some((record, score))
        })
        .collect::<Vec<_>>();
    scored.sort_by(|(_, a), (_, b)| b.cmp(a));
    scored
        .into_iter()
        .take(limit)
        .map(|(record, _)| record)
        .collect()
}

fn unique_terms(terms: Vec<String>) -> Vec<String> {
    let mut seen = HashSet::new();
    let mut unique = Vec::new();
    for term in terms {
        if seen.insert(term.clone()) {
            unique.push(term);
        }
    }
    unique
}

#[cfg(test)]
#[allow(
    clippy::too_many_lines,
    reason = "JSON API round-trip tests build multi-step fixtures inline"
)]
mod tests {
    use super::*;
    use crate::{
        ActorKind, ClaimKind, ClaimPolarity, CorrectionAuthority, CorrectionOperation, EdgeInput,
        EntityInput, ManualClaimInput, ProfileInput, SourceKind, Visibility,
    };
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicU64, Ordering};

    fn temp_dir() -> PathBuf {
        static COUNTER: AtomicU64 = AtomicU64::new(0);
        let n = COUNTER.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "finch_memory_json_api_{}_{}",
            std::process::id(),
            n
        ));
        let _ = std::fs::remove_dir_all(&dir);
        dir
    }

    #[test]
    fn json_api_ingests_and_searches_spans() {
        let _guard = crate::TEST_STORE_MUTEX.lock().unwrap();
        let dir = temp_dir();
        let store = crate::test_store(&dir, 3).unwrap();
        let scope = MemoryScope::new("json");
        let input = EpisodeInput {
            id: Some("ep_json_api".to_string()),
            scope: scope.clone(),
            visibility: Visibility::Private,
            policy_tags: Vec::new(),
            source_kind: SourceKind::UserMessage,
            actor: ActorKind::User,
            sequence_no: 1,
            event_time_ms: Some(10),
            valid_from_ms: Some(10),
            valid_to_ms: None,
            raw_text: "Remember ticket JSON-42 for bindings.".to_string(),
            blob_ref: None,
            mime_type: Some("text/plain".to_string()),
            causal_parent_ids: Vec::new(),
            metadata_json: None,
        };
        store
            .ingest_episode_json(&serde_json::to_string(&input).unwrap(), 10, None)
            .unwrap();
        let hits = store
            .keyword_search_spans_json(
                &serde_json::to_string(&scope).unwrap(),
                "JSON-42",
                10,
                100,
                Some(20),
            )
            .unwrap();
        assert!(hits.contains("JSON-42"));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn json_api_semantic_claim_hit_projects_current_canonical_slot_state() {
        let _guard = crate::TEST_STORE_MUTEX.lock().unwrap();
        let dir = temp_dir();
        let store = crate::test_store(&dir, 3).unwrap();
        let scope = MemoryScope::new("json_state_projection");
        for (id, value, observed_at_ms, embedding) in [
            ("owner_previous", "Ana", 10, vec![1.0, 0.0, 0.0]),
            ("owner_current", "Bea", 20, vec![0.0, 1.0, 0.0]),
        ] {
            let episode_id = format!("episode_{id}");
            let episode = EpisodeInput {
                id: Some(episode_id.clone()),
                scope: scope.clone(),
                visibility: Visibility::Private,
                policy_tags: Vec::new(),
                source_kind: SourceKind::UserMessage,
                actor: ActorKind::User,
                sequence_no: observed_at_ms,
                event_time_ms: Some(observed_at_ms),
                valid_from_ms: Some(observed_at_ms),
                valid_to_ms: None,
                raw_text: format!("Responsable: {value}"),
                blob_ref: None,
                mime_type: Some("text/plain".to_string()),
                causal_parent_ids: Vec::new(),
                metadata_json: None,
            };
            let ingested = store
                .ingest_episode_json(
                    &serde_json::to_string(&episode).unwrap(),
                    observed_at_ms,
                    None,
                )
                .unwrap();
            let ingested = serde_json::from_str::<crate::IngestedEpisode>(&ingested).unwrap();
            let claim = ManualClaimInput {
                id: Some(id.to_string()),
                scope: scope.clone(),
                visibility: Visibility::Private,
                policy_tags: Vec::new(),
                claim_text: format!("Responsable: {value}"),
                subject: Some("proyecto".to_string()),
                predicate: Some("responsable".to_string()),
                object_value: Some(value.to_string()),
                claim_kind: ClaimKind::Fact,
                cardinality: None,
                polarity: ClaimPolarity::Affirmative,
                source_span_ids: ingested.spans.iter().map(|span| span.id.clone()).collect(),
                source_episode_ids: vec![episode_id],
                asserted_by: "user".to_string(),
                confidence: Some(1.0),
                observed_at_ms,
                valid_from_ms: Some(observed_at_ms),
                valid_to_ms: None,
            };
            store
                .add_manual_claim_json(&serde_json::to_string(&claim).unwrap(), Some(embedding))
                .unwrap();
        }

        let context = store
            .build_answer_ready_context_json(
                &serde_json::json!({
                    "scope": scope,
                    "query_text": "誰ですか？",
                    "search": {"query_embedding": [1.0, 0.0, 0.0], "k": 1, "scan_limit": 20},
                    "profile_limit": 0,
                    "claim_limit": 10,
                    "artifact_limit": 0,
                    "at_ms": 30,
                    "token_budget": 256,
                    "include_provenance": true,
                })
                .to_string(),
            )
            .unwrap();

        assert!(context.contains("value: Bea"));
        assert!(!context.contains("value: Ana"));

        let owner_slot = store
            .scan_slots(&scope, 10, Some(30))
            .unwrap()
            .iter()
            .find(|slot| slot.predicate.as_deref() == Some("responsable"))
            .map(|slot| slot.slot_key.clone())
            .unwrap();
        let selections = serde_json::json!([{
            "slot_id": owner_slot,
            "view": "timeline"
        }]);
        let timeline_context = store
            .build_answer_ready_context_json(
                &serde_json::json!({
                    "scope": scope,
                    "query_text": "誰が担当していましたか？",
                    "selections": selections,
                    "profile_limit": 0,
                    "claim_limit": 10,
                    "artifact_limit": 0,
                    "at_ms": 30,
                    "token_budget": 4_096,
                    "include_provenance": true,
                })
                .to_string(),
            )
            .unwrap();
        assert!(
            timeline_context.contains("### SlotHistory"),
            "{timeline_context}"
        );
        assert!(timeline_context.contains("Ana"));
        assert!(timeline_context.contains("Bea"));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn json_api_exposes_active_records_and_context() {
        let _guard = crate::TEST_STORE_MUTEX.lock().unwrap();
        let dir = temp_dir();
        let store = crate::test_store(&dir, 3).unwrap();
        let scope = MemoryScope::new("json_records");
        let scope_json = serde_json::to_string(&scope).unwrap();

        let claim = ManualClaimInput {
            id: Some("claim_json_api".to_string()),
            scope: scope.clone(),
            visibility: Visibility::Private,
            policy_tags: Vec::new(),
            claim_text: "User prefers exact ticket IDs.".to_string(),
            subject: Some("user".to_string()),
            predicate: Some("prefers".to_string()),
            object_value: Some("exact ticket IDs".to_string()),
            claim_kind: ClaimKind::Preference,
            cardinality: None,
            polarity: ClaimPolarity::Affirmative,
            source_span_ids: Vec::new(),
            source_episode_ids: Vec::new(),
            asserted_by: "user".to_string(),
            confidence: Some(1.0),
            observed_at_ms: 10,
            valid_from_ms: Some(10),
            valid_to_ms: None,
        };
        store
            .add_manual_claim_json(&serde_json::to_string(&claim).unwrap(), None)
            .unwrap();
        assert!(store
            .scan_claims_json(&scope_json, 10, Some(20))
            .unwrap()
            .contains("exact ticket IDs"));

        let profile = ProfileInput {
            id: Some("profile_json_api".to_string()),
            scope: scope.clone(),
            visibility: Visibility::Private,
            policy_tags: Vec::new(),
            subject_id: Some("user".to_string()),
            profile_key: "style".to_string(),
            profile_text: "Use exact identifiers.".to_string(),
            value_json: None,
            evidence_claim_ids: vec!["claim_json_api".to_string()],
            source_span_ids: Vec::new(),
            generated_at_ms: 20,
            generator_version: "manual".to_string(),
            valid_from_ms: Some(20),
            valid_to_ms: None,
            correction_watermark: 0,
        };
        store
            .add_profile_json(&serde_json::to_string(&profile).unwrap())
            .unwrap();
        assert!(store
            .scan_profiles_json(&scope_json, 10, Some(20))
            .unwrap()
            .contains("Use exact identifiers"));

        let artifact = ArtifactRecord {
            id: "artifact_json_api".to_string(),
            scope: scope.clone(),
            status: crate::MemoryStatus::Active,
            visibility: Visibility::Private,
            policy_tags: Vec::new(),
            artifact_kind: crate::ArtifactKind::File,
            title: "bindings-runbook.md".to_string(),
            uri: Some("file:///bindings-runbook.md".to_string()),
            blob_ref: None,
            mime_type: Some("text/markdown".to_string()),
            content_hash: "artifact_hash".to_string(),
            source_created_at_ms: None,
            source_modified_at_ms: None,
            created_at_ms: 25,
            ingested_at_ms: 25,
            valid_from_ms: Some(25),
            valid_to_ms: None,
            extracted_text_ref: None,
            metadata_json: None,
        };
        store
            .ingest_artifact_text_json(
                &serde_json::to_string(&artifact).unwrap(),
                "Artifact text includes BINDINGS-RUNBOOK.",
                None,
            )
            .unwrap();
        assert!(store
            .scan_artifacts_json(&scope_json, 10, Some(30))
            .unwrap()
            .contains("bindings-runbook.md"));
        assert!(store
            .keyword_search_spans_json(&scope_json, "BINDINGS-RUNBOOK", 10, 100, Some(30))
            .unwrap()
            .contains("BINDINGS-RUNBOOK"));

        let entity_a = EntityInput {
            id: Some("entity_user".to_string()),
            scope: scope.clone(),
            visibility: Visibility::Private,
            policy_tags: Vec::new(),
            entity_type: "person".to_string(),
            canonical_name: "User".to_string(),
            aliases: Vec::new(),
            source_claim_ids: Vec::new(),
            merge_parent_ids: Vec::new(),
            split_from_id: None,
            confidence: Some(1.0),
        };
        let entity_b = EntityInput {
            id: Some("entity_ticket".to_string()),
            canonical_name: "Ticket JSON-42".to_string(),
            ..entity_a.clone()
        };
        store
            .add_entity_json(&serde_json::to_string(&entity_a).unwrap(), None)
            .unwrap();
        store
            .add_entity_json(&serde_json::to_string(&entity_b).unwrap(), None)
            .unwrap();
        let edge = EdgeInput {
            id: Some("edge_json_api".to_string()),
            scope: scope.clone(),
            visibility: Visibility::Private,
            policy_tags: Vec::new(),
            src_entity_id: "entity_user".to_string(),
            dst_entity_id: "entity_ticket".to_string(),
            relation_type: "mentions".to_string(),
            claim_id: None,
            source_span_ids: Vec::new(),
            valid_from_ms: Some(20),
            valid_to_ms: None,
            confidence: Some(0.8),
        };
        store
            .add_edge_json(&serde_json::to_string(&edge).unwrap())
            .unwrap();
        assert!(store
            .expand_edges_json(
                &scope_json,
                &serde_json::to_string(&vec!["entity_user".to_string()]).unwrap(),
                2,
                10,
                Some(30),
            )
            .unwrap()
            .contains("edge_json_api"));

        let input = EpisodeInput {
            id: Some("ep_json_context".to_string()),
            scope: scope.clone(),
            visibility: Visibility::Private,
            policy_tags: Vec::new(),
            source_kind: SourceKind::UserMessage,
            actor: ActorKind::User,
            sequence_no: 2,
            event_time_ms: Some(30),
            valid_from_ms: Some(30),
            valid_to_ms: None,
            raw_text: "The useful exact identifier is JSON-42.".to_string(),
            blob_ref: None,
            mime_type: Some("text/plain".to_string()),
            causal_parent_ids: Vec::new(),
            metadata_json: None,
        };
        store
            .ingest_episode_json(&serde_json::to_string(&input).unwrap(), 30, None)
            .unwrap();
        let hits = store
            .keyword_search_spans_json(&scope_json, "JSON-42", 10, 100, Some(30))
            .unwrap();
        let hit_records = serde_json::from_str::<Vec<SpanSearchHit>>(&hits).unwrap();
        let hit_values = serde_json::from_str::<serde_json::Value>(&hits).unwrap();
        let relevant_ids = vec![hit_records[0].span.id.clone()];
        let metrics = store
            .evaluate_span_hits_json(
                &hits,
                &serde_json::to_string(&relevant_ids).unwrap(),
                &serde_json::to_string(&vec!["JSON-42".to_string()]).unwrap(),
                "[]",
                10,
            )
            .unwrap();
        assert!(metrics.contains("\"recall_at_k\":1.0"));
        assert!(metrics.contains("\"exact_token_miss_rate\":0.0"));
        let report = store
            .evaluate_retrieval_baseline_json(
                &serde_json::json!({
                    "vector_hits": hit_values,
                    "keyword_hits": hit_values,
                    "hybrid_hits": hit_values,
                    "relevant_span_ids": relevant_ids,
                    "required_exact_tokens": ["JSON-42"],
                    "k": 10,
                })
                .to_string(),
            )
            .unwrap();
        assert!(report.contains("\"hybrid_vs_vector\""));
        let packed = store
            .build_memory_context_json(
                &serde_json::json!({
                    "scope": scope,
                    "hits": hit_values,
                    "profile_limit": 10,
                    "claim_limit": 10,
                    "artifact_limit": 10,
                    "at_ms": 30,
                    "token_budget": 256,
                    "include_provenance": true,
                })
                .to_string(),
            )
            .unwrap();
        assert!(packed.contains("Use exact identifiers"));
        assert!(packed.contains("exact ticket IDs"));
        assert!(packed.contains("bindings-runbook.md"));
        assert!(packed.contains("JSON-42"));
        let mut day_word_hits = hit_values.clone();
        day_word_hits[0]["span"]["text"] = serde_json::json!("Send JSON-42 by Friday.");
        let pack_day_word_hits = |date_day_words: bool| {
            store
                .build_memory_context_json(
                    &serde_json::json!({
                        "scope": scope,
                        "hits": day_word_hits,
                        "profile_limit": 10,
                        "claim_limit": 10,
                        "artifact_limit": 10,
                        "at_ms": 30,
                        "token_budget": 256,
                        "include_provenance": true,
                        "date_day_words": date_day_words,
                    })
                    .to_string(),
                )
                .unwrap()
        };
        assert!(pack_day_word_hits(true).contains("by Friday [1970-01-02]."));
        assert!(pack_day_word_hits(false).contains("by Friday."));
        let one_shot = store
            .build_answer_ready_context_json(
                &serde_json::json!({
                    "scope": scope,
                    "query_text": "JSON-42",
                    "search": {"query_embedding": [0.0, 0.0, 0.0], "k": 10, "scan_limit": 100},
                    "profile_limit": 10,
                    "claim_limit": 10,
                    "artifact_limit": 10,
                    "at_ms": 30,
                    "token_budget": 256,
                    "include_provenance": true,
                })
                .to_string(),
            )
            .unwrap();
        assert!(one_shot.contains("JSON-42"));
        assert!(one_shot.contains("Use exact identifiers"));
        assert!(!one_shot.contains("exact ticket IDs"));
        assert!(!one_shot.contains("bindings-runbook.md"));
        let debug = store
            .hybrid_search_spans_debug_json(
                &scope_json,
                vec![0.0, 0.0, 0.0],
                "JSON-42",
                10,
                100,
                Some(30),
            )
            .unwrap();
        assert!(debug.contains("vector_hits"));
        assert!(debug.contains("keyword_hits"));
        assert!(debug.contains("fused_hits"));
        assert!(store
            .build_context_json(&hits, 128, true)
            .unwrap()
            .contains("JSON-42"));
        let answer_ready = store
            .build_answer_ready_context_json(
                &serde_json::json!({
                    "scope": scope,
                    "query_text": "exact ticket IDs",
                    "hits": hit_values,
                    "profile_limit": 10,
                    "claim_limit": 10,
                    "artifact_limit": 10,
                    "at_ms": 30,
                    "token_budget": 256,
                    "include_provenance": true,
                })
                .to_string(),
            )
            .unwrap();
        let answer_ready = serde_json::from_str::<serde_json::Value>(&answer_ready).unwrap();
        assert_eq!(answer_ready["support"]["state"], "no_evidence");
        assert_eq!(
            answer_ready["support"]["source_claim_ids"],
            serde_json::json!([])
        );

        let correction = CorrectionInput {
            id: Some("corr_json_api".to_string()),
            scope,
            visibility: Visibility::Private,
            policy_tags: Vec::new(),
            operation: CorrectionOperation::Tombstone,
            target_type: "span".to_string(),
            target_ids: vec!["span_missing".to_string()],
            target_selector: None,
            new_value: None,
            reason: Some("test".to_string()),
            actor: ActorKind::User,
            authority: CorrectionAuthority::User,
            effective_at_ms: None,
            applies_valid_from_ms: None,
            applies_valid_to_ms: None,
            cascade_policy: None,
            metadata_json: None,
        };
        store
            .add_correction_json(&serde_json::to_string(&correction).unwrap(), 40)
            .unwrap();
        assert!(store
            .scan_corrections_json(&scope_json, 10)
            .unwrap()
            .contains("corr_json_api"));

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn merge_searched_selections_preserves_explicit_views_and_target_cap() {
        let explicit = vec![StateReadSelection {
            slot_id: "slot_books".to_string(),
            view: StateReadView::Set,
            role: StateReadRole::AnswerTarget,
        }];
        let searched = vec![
            "slot_books".to_string(),
            "slot_movies".to_string(),
            "slot_games".to_string(),
            "slot_extra".to_string(),
        ];
        let merged = merge_searched_selections(explicit, &searched, StateReadView::Set, 3);
        assert_eq!(merged.len(), 4);
        assert_eq!(merged[0].slot_id, "slot_books");
        assert_eq!(merged[0].view, StateReadView::Set);
        assert_eq!(merged[0].role, StateReadRole::AnswerTarget);
        assert_eq!(merged[1].slot_id, "slot_movies");
        assert_eq!(merged[1].view, StateReadView::Set);
        assert_eq!(merged[1].role, StateReadRole::AnswerTarget);
        assert_eq!(merged[2].slot_id, "slot_games");
        assert_eq!(merged[2].role, StateReadRole::AnswerTarget);
        assert_eq!(merged[3].slot_id, "slot_extra");
        assert_eq!(merged[3].role, StateReadRole::Supporting);

        // Existing JSON payloads without default_view or max_answer_targets remain valid.
        let req = serde_json::from_value::<AnswerContextJsonRequest>(serde_json::json!({
            "scope": {"space_id": "s"},
            "query_text": "hobbies",
            "search": {"query_embedding": [1.0, 0.0], "k": 4, "scan_limit": 20},
            "selections": [{"slot_id": "slot_books", "view": "set", "role": "answer_target"}],
            "profile_limit": 10,
            "claim_limit": 10,
            "artifact_limit": 10,
            "include_provenance": true
        }))
        .unwrap();
        let search = req.search.unwrap();
        assert_eq!(search.default_view, StateReadView::Current);
        assert_eq!(search.max_answer_targets, None);
        assert_eq!(req.selections.len(), 1);
    }
}
