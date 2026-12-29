use crate::{to_py_err, PyResult};
use finch_memory::{MemoryStore, PostgresStore};
use pyo3::prelude::*;

#[pyclass(module = "finch._finch")]
pub struct PyMemoryStore {
    inner: MemoryStore,
}

impl PyMemoryStore {
    /// Runs `op` with the GIL released so other Python threads keep running.
    fn without_gil<T: Send>(
        &self,
        py: Python<'_>,
        op: impl FnOnce(&MemoryStore) -> finch_types::ZResult<T> + Send,
    ) -> PyResult<T> {
        let inner = &self.inner;
        py.allow_threads(|| op(inner)).map_err(to_py_err)
    }
}

#[pymethods]
impl PyMemoryStore {
    #[staticmethod]
    #[pyo3(signature = (
        url, name, embedding_dim, vector_index=false, max_connections=8, tenant_isolation=false
    ))]
    fn create(
        py: Python<'_>,
        url: &str,
        name: &str,
        embedding_dim: usize,
        vector_index: bool,
        max_connections: usize,
        tenant_isolation: bool,
    ) -> PyResult<Self> {
        let store = PostgresStore {
            max_connections,
            tenant_isolation,
            ..PostgresStore::new(url, name)
        };
        let inner = py
            .allow_threads(|| MemoryStore::create(&store, embedding_dim, vector_index))
            .map_err(to_py_err)?;
        Ok(Self { inner })
    }

    #[staticmethod]
    #[pyo3(signature = (url, name, max_connections=8, tenant_isolation=false))]
    fn open(
        py: Python<'_>,
        url: &str,
        name: &str,
        max_connections: usize,
        tenant_isolation: bool,
    ) -> PyResult<Self> {
        let store = PostgresStore {
            max_connections,
            tenant_isolation,
            ..PostgresStore::new(url, name)
        };
        let inner = py
            .allow_threads(|| MemoryStore::open(&store))
            .map_err(to_py_err)?;
        Ok(Self { inner })
    }

    #[pyo3(signature = (batch_json))]
    fn apply_state_mutation_batch_json(
        &self,
        py: Python<'_>,
        batch_json: &str,
    ) -> PyResult<String> {
        self.without_gil(py, |m| m.apply_state_mutation_batch_json(batch_json))
    }

    fn project_answer_ready_state_json(
        &self,
        py: Python<'_>,
        request_json: &str,
    ) -> PyResult<String> {
        self.without_gil(py, |m| m.project_answer_ready_state_json(request_json))
    }

    #[pyo3(signature = (input_json, ingested_at_ms, chunk_options_json=None))]
    fn ingest_episode_json(
        &self,
        py: Python<'_>,
        input_json: &str,
        ingested_at_ms: i64,
        chunk_options_json: Option<&str>,
    ) -> PyResult<String> {
        self.without_gil(py, |m| {
            m.ingest_episode_json(input_json, ingested_at_ms, chunk_options_json)
        })
    }

    fn append_artifact_json(&self, py: Python<'_>, record_json: &str) -> PyResult<String> {
        self.without_gil(py, |m| m.append_artifact_json(record_json))
    }

    #[pyo3(signature = (record_json, text, chunk_options_json=None))]
    fn ingest_artifact_text_json(
        &self,
        py: Python<'_>,
        record_json: &str,
        text: &str,
        chunk_options_json: Option<&str>,
    ) -> PyResult<String> {
        self.without_gil(py, |m| {
            m.ingest_artifact_text_json(record_json, text, chunk_options_json)
        })
    }

    fn lease_extraction_jobs_json(&self, py: Python<'_>, request_json: &str) -> PyResult<String> {
        self.without_gil(py, |m| m.lease_extraction_jobs_json(request_json))
    }

    #[pyo3(signature = (job_id, worker_id, tenant_id=None))]
    fn complete_extraction_job_json(
        &self,
        py: Python<'_>,
        job_id: &str,
        worker_id: &str,
        tenant_id: Option<&str>,
    ) -> PyResult<String> {
        self.without_gil(py, |m| {
            m.complete_extraction_job_json(job_id, worker_id, tenant_id)
        })
    }

    fn fail_extraction_job_json(&self, py: Python<'_>, failure_json: &str) -> PyResult<String> {
        self.without_gil(py, |m| m.fail_extraction_job_json(failure_json))
    }

    #[pyo3(signature = (job_id, tenant_id=None))]
    fn retry_extraction_job_json(
        &self,
        py: Python<'_>,
        job_id: &str,
        tenant_id: Option<&str>,
    ) -> PyResult<String> {
        self.without_gil(py, |m| m.retry_extraction_job_json(job_id, tenant_id))
    }

    #[pyo3(signature = (job_id, tenant_id=None))]
    fn skip_extraction_job_json(
        &self,
        py: Python<'_>,
        job_id: &str,
        tenant_id: Option<&str>,
    ) -> PyResult<String> {
        self.without_gil(py, |m| m.skip_extraction_job_json(job_id, tenant_id))
    }

    fn extraction_backlog_json(&self, py: Python<'_>, scope_json: &str) -> PyResult<String> {
        self.without_gil(py, |m| m.extraction_backlog_json(scope_json))
    }

    fn add_correction_json(
        &self,
        py: Python<'_>,
        input_json: &str,
        created_at_ms: i64,
    ) -> PyResult<String> {
        self.without_gil(py, |m| m.add_correction_json(input_json, created_at_ms))
    }

    fn erase_scope_json(&self, py: Python<'_>, scope_json: &str) -> PyResult<String> {
        self.without_gil(py, |m| m.erase_scope_json(scope_json))
    }

    fn erase_episodes_json(
        &self,
        py: Python<'_>,
        scope_json: &str,
        episode_ids: Vec<String>,
    ) -> PyResult<String> {
        self.without_gil(py, |m| m.erase_episodes_json(scope_json, episode_ids))
    }

    fn purge_forgotten_json(
        &self,
        py: Python<'_>,
        scope_json: &str,
        before_ms: i64,
    ) -> PyResult<String> {
        self.without_gil(py, |m| m.purge_forgotten_json(scope_json, before_ms))
    }

    #[pyo3(signature = (input_json, embedding=None))]
    fn add_manual_claim_json(
        &self,
        py: Python<'_>,
        input_json: &str,
        embedding: Option<Vec<f32>>,
    ) -> PyResult<String> {
        self.without_gil(py, |m| m.add_manual_claim_json(input_json, embedding))
    }

    fn add_profile_json(&self, py: Python<'_>, input_json: &str) -> PyResult<String> {
        self.without_gil(py, |m| m.add_profile_json(input_json))
    }

    #[pyo3(signature = (input_json, embedding=None))]
    fn add_entity_json(
        &self,
        py: Python<'_>,
        input_json: &str,
        embedding: Option<Vec<f32>>,
    ) -> PyResult<String> {
        self.without_gil(py, |m| m.add_entity_json(input_json, embedding))
    }

    fn add_edge_json(&self, py: Python<'_>, input_json: &str) -> PyResult<String> {
        self.without_gil(py, |m| m.add_edge_json(input_json))
    }

    fn add_slot_alias_json(
        &self,
        py: Python<'_>,
        input_json: &str,
        recorded_at_ms: i64,
    ) -> PyResult<String> {
        self.without_gil(py, |m| m.add_slot_alias_json(input_json, recorded_at_ms))
    }

    #[pyo3(signature = (scope_json, limit=100, at_ms=None))]
    fn scan_slot_aliases_json(
        &self,
        py: Python<'_>,
        scope_json: &str,
        limit: usize,
        at_ms: Option<i64>,
    ) -> PyResult<String> {
        self.without_gil(py, |m| m.scan_slot_aliases_json(scope_json, limit, at_ms))
    }

    #[pyo3(signature = (scope_json, query_embedding, k=10, at_ms=None))]
    fn query_spans_json(
        &self,
        py: Python<'_>,
        scope_json: &str,
        query_embedding: Vec<f32>,
        k: usize,
        at_ms: Option<i64>,
    ) -> PyResult<String> {
        self.without_gil(py, |m| {
            m.query_spans_json(scope_json, query_embedding, k, at_ms)
        })
    }

    #[pyo3(signature = (scope_json, query_text, k=10, scan_limit=1000, at_ms=None))]
    fn keyword_search_spans_json(
        &self,
        py: Python<'_>,
        scope_json: &str,
        query_text: &str,
        k: usize,
        scan_limit: usize,
        at_ms: Option<i64>,
    ) -> PyResult<String> {
        self.without_gil(py, |m| {
            m.keyword_search_spans_json(scope_json, query_text, k, scan_limit, at_ms)
        })
    }

    #[pyo3(signature = (scope_json, query_embedding, query_text, k=10, scan_limit=1000, at_ms=None))]
    fn hybrid_search_spans_json(
        &self,
        py: Python<'_>,
        scope_json: &str,
        query_embedding: Vec<f32>,
        query_text: &str,
        k: usize,
        scan_limit: usize,
        at_ms: Option<i64>,
    ) -> PyResult<String> {
        self.without_gil(py, |m| {
            m.hybrid_search_spans_json(
                scope_json,
                query_embedding,
                query_text,
                k,
                scan_limit,
                at_ms,
            )
        })
    }

    #[pyo3(signature = (scope_json, query_embedding, query_text, k=10, scan_limit=1000, at_ms=None))]
    fn hybrid_search_spans_debug_json(
        &self,
        py: Python<'_>,
        scope_json: &str,
        query_embedding: Vec<f32>,
        query_text: &str,
        k: usize,
        scan_limit: usize,
        at_ms: Option<i64>,
    ) -> PyResult<String> {
        self.without_gil(py, |m| {
            m.hybrid_search_spans_debug_json(
                scope_json,
                query_embedding,
                query_text,
                k,
                scan_limit,
                at_ms,
            )
        })
    }

    #[pyo3(signature = (scope_json, hits_json, before=1, after=1, scan_limit=1000, at_ms=None))]
    fn complete_span_evidence_json(
        &self,
        py: Python<'_>,
        scope_json: &str,
        hits_json: &str,
        before: usize,
        after: usize,
        scan_limit: usize,
        at_ms: Option<i64>,
    ) -> PyResult<String> {
        self.without_gil(py, |m| {
            m.complete_span_evidence_json(scope_json, hits_json, before, after, scan_limit, at_ms)
        })
    }

    fn evaluate_span_hits_json(
        &self,
        py: Python<'_>,
        hits_json: &str,
        relevant_span_ids_json: &str,
        required_exact_tokens_json: &str,
        stale_or_inadmissible_span_ids_json: &str,
        k: usize,
    ) -> PyResult<String> {
        self.without_gil(py, |m| {
            m.evaluate_span_hits_json(
                hits_json,
                relevant_span_ids_json,
                required_exact_tokens_json,
                stale_or_inadmissible_span_ids_json,
                k,
            )
        })
    }

    fn evaluate_retrieval_baseline_json(
        &self,
        py: Python<'_>,
        request_json: &str,
    ) -> PyResult<String> {
        self.without_gil(py, |m| m.evaluate_retrieval_baseline_json(request_json))
    }

    fn scan_corrections_json(
        &self,
        py: Python<'_>,
        scope_json: &str,
        limit: usize,
    ) -> PyResult<String> {
        self.without_gil(py, |m| m.scan_corrections_json(scope_json, limit))
    }

    #[pyo3(signature = (scope_json, limit=1000, at_ms=None))]
    fn scan_claims_json(
        &self,
        py: Python<'_>,
        scope_json: &str,
        limit: usize,
        at_ms: Option<i64>,
    ) -> PyResult<String> {
        self.without_gil(py, |m| m.scan_claims_json(scope_json, limit, at_ms))
    }

    #[pyo3(signature = (scope_json, id, at_ms=None))]
    fn get_claim_json(
        &self,
        py: Python<'_>,
        scope_json: &str,
        id: &str,
        at_ms: Option<i64>,
    ) -> PyResult<String> {
        self.without_gil(py, |m| m.get_claim_json(scope_json, id, at_ms))
    }

    #[pyo3(signature = (scope_json, limit=1000, at_ms=None))]
    fn scan_current_claims_json(
        &self,
        py: Python<'_>,
        scope_json: &str,
        limit: usize,
        at_ms: Option<i64>,
    ) -> PyResult<String> {
        self.without_gil(py, |m| m.scan_current_claims_json(scope_json, limit, at_ms))
    }

    #[pyo3(signature = (scope_json, limit=1000, at_ms=None))]
    fn scan_artifacts_json(
        &self,
        py: Python<'_>,
        scope_json: &str,
        limit: usize,
        at_ms: Option<i64>,
    ) -> PyResult<String> {
        self.without_gil(py, |m| m.scan_artifacts_json(scope_json, limit, at_ms))
    }

    #[pyo3(signature = (scope_json, limit=1000, at_ms=None))]
    fn scan_profiles_json(
        &self,
        py: Python<'_>,
        scope_json: &str,
        limit: usize,
        at_ms: Option<i64>,
    ) -> PyResult<String> {
        self.without_gil(py, |m| m.scan_profiles_json(scope_json, limit, at_ms))
    }

    fn scan_entities_json(
        &self,
        py: Python<'_>,
        scope_json: &str,
        limit: usize,
    ) -> PyResult<String> {
        self.without_gil(py, |m| m.scan_entities_json(scope_json, limit))
    }

    #[pyo3(signature = (scope_json, seed_entity_ids_json, max_depth=1, limit=100, at_ms=None))]
    fn expand_edges_json(
        &self,
        py: Python<'_>,
        scope_json: &str,
        seed_entity_ids_json: &str,
        max_depth: usize,
        limit: usize,
        at_ms: Option<i64>,
    ) -> PyResult<String> {
        self.without_gil(py, |m| {
            m.expand_edges_json(scope_json, seed_entity_ids_json, max_depth, limit, at_ms)
        })
    }

    #[pyo3(signature = (hits_json, token_budget=16384, include_provenance=true))]
    fn build_context_json(
        &self,
        py: Python<'_>,
        hits_json: &str,
        token_budget: usize,
        include_provenance: bool,
    ) -> PyResult<String> {
        self.without_gil(py, |m| {
            m.build_context_json(hits_json, token_budget, include_provenance)
        })
    }

    fn build_memory_context_json(&self, py: Python<'_>, request_json: &str) -> PyResult<String> {
        self.without_gil(py, |m| m.build_memory_context_json(request_json))
    }

    fn build_answer_ready_context_json(
        &self,
        py: Python<'_>,
        request_json: &str,
    ) -> PyResult<String> {
        self.without_gil(py, |m| m.build_answer_ready_context_json(request_json))
    }

    fn validate_answer_emission_json(
        &self,
        py: Python<'_>,
        scope_json: &str,
        support_json: &str,
        emission_json: &str,
    ) -> PyResult<String> {
        self.without_gil(py, |m| {
            m.validate_answer_emission_json(scope_json, support_json, emission_json)
        })
    }

    fn validate_answer_context_json(
        &self,
        py: Python<'_>,
        scope_json: &str,
        context_json: &str,
        emission_json: &str,
    ) -> PyResult<String> {
        self.without_gil(py, |m| {
            m.validate_answer_context_json(scope_json, context_json, emission_json)
        })
    }

    fn finalize_answer_context_json(
        &self,
        py: Python<'_>,
        scope_json: &str,
        context_json: &str,
        emission_json: &str,
    ) -> PyResult<String> {
        self.without_gil(py, |m| {
            m.finalize_answer_context_json(scope_json, context_json, emission_json)
        })
    }
}
