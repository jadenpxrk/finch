use finch_memory::{
    build_answer_ready_state_context, build_context, evaluate_retrieval_baseline,
    evaluate_span_hits_with_admission, ingest_episode, ActorKind, AnswerReadyStateProjectionTrace,
    AnswerSupportContract, BaselineDelta, CanonicalSlotBindingContext, CanonicalSlotRecord,
    ChunkOptions, ClaimKind, ClaimPolarity, CompiledMemoryContext, ContextOptions,
    CorrectionAuthority, CorrectionInput, CorrectionOperation, CorrectionTargetMatch, EntityInput,
    EpisodeInput, ManualClaimInput, MemoryId, MemoryScope, MemoryStatus, MemoryStore,
    RetrievalMetrics, RuleAction, SourceKind, SpanSearchHit, StateMutationBatch, StateReadRole,
    StateReadSelection, StateReadView, Visibility,
};
use finch_types::{CollectionOptions, Status, ZResult};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::fs::{self, File};
use std::io::{BufReader, BufWriter, Read, Write};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::{Instant, SystemTime, UNIX_EPOCH};

const READER_PROMPT_VERSION: &str = "reader-v7-uniform-official-prompt";
const JUDGE_PROMPT_VERSION: &str = "judge-v1";
const RERANK_PROMPT_VERSION: &str = "rerank-v1";
const EXTRACTOR_PROMPT_VERSION: &str = "extractor-v32-assistant-facts";
/// Extraction under an installed ontology: a different prompt, schema, and cache namespace.
const EXTRACTOR_ONTOLOGY_PROMPT_VERSION: &str = "extractor-v31-schema";
const LIFECYCLE_REPAIR_PROMPT_VERSION: &str = "lifecycle-repair-v3-source-surface-candidates";
const LIFECYCLE_REPAIR_BINDER_PROMPT_VERSION: &str =
    "lifecycle-repair-slot-binder-v1-repairable-trigger-slots";
const LIFECYCLE_REPAIR_VERIFIER_PROMPT_VERSION: &str =
    "lifecycle-repair-verifier-v3-bound-slot-grounding";
const LIFECYCLE_REPAIR_GROUNDED_RECOVERY_PROMPT_VERSION: &str =
    "lifecycle-repair-grounded-recovery-v4-typed-relation";
const LIFECYCLE_REPAIR_SLOT_CONFIRMER_PROMPT_VERSION: &str =
    "lifecycle-repair-slot-confirmer-v3-state-text-authority";
const DEPENDENCY_RULE_REPAIR_PROMPT_VERSION: &str =
    "dependency-rule-repair-v1-rule-uncovered-evidence";
const DEPENDENCY_RULE_REPAIR_VERIFIER_PROMPT_VERSION: &str =
    "dependency-rule-repair-verifier-v1-explicit-grounding";
const IDENTITY_EXTRACTOR_PROMPT_VERSION: &str = "identity-extractor-v1-evidence-aliases";
const SLOT_BINDER_PROMPT_VERSION: &str = "slot-binder-v2-identity-context";
const CORRECTION_TARGET_RESOLVER_PROMPT_VERSION: &str =
    "correction-target-resolver-v1-unbound-destructive-corrections";
const STATE_SELECTOR_PROMPT_VERSION: &str = "state-selector-v4-output-role";
const STATE_SELECTOR_CANDIDATE_MULTIPLIER: usize = 8;
const MAX_RULE_MATERIALIZATION_HOPS: usize = 3;
const MAX_EXTRACTOR_EVENTS_PER_BATCH: usize = 32;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BenchmarkKind {
    LongMemEval,
    Memora,
    Meme,
    MemoryStress,
}

impl BenchmarkKind {
    pub fn parse(value: &str) -> ZResult<Self> {
        match value {
            "longmemeval" | "long_mem_eval" => Ok(Self::LongMemEval),
            "memora" => Ok(Self::Memora),
            "meme" => Ok(Self::Meme),
            "memorystress" | "memory_stress" => Ok(Self::MemoryStress),
            other => Err(Status::invalid_argument(format!(
                "unknown benchmark: {other}"
            ))),
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::LongMemEval => "longmemeval",
            Self::Memora => "memora",
            Self::Meme => "meme",
            Self::MemoryStress => "memorystress",
        }
    }
}

#[derive(Debug, Clone)]
pub struct BenchmarkRunConfig {
    pub benchmark: BenchmarkKind,
    pub input_path: PathBuf,
    pub work_dir: PathBuf,
    pub output_path: PathBuf,
    pub budgets: Vec<usize>,
    pub k: usize,
    pub scan_limit: usize,
    pub embedding_dim: usize,
    pub embedding_cache_path: Option<PathBuf>,
    pub write_policy: String,
    pub rerank_command: Option<String>,
    pub rerank_cache_dir: Option<PathBuf>,
    pub state_selector_command: Option<String>,
    pub extractor_command: Option<String>,
    pub extractor_cache_dir: Option<PathBuf>,
    pub lifecycle_repair: bool,
    pub lifecycle_repair_command: Option<String>,
    pub hybrid_source: bool,
    pub limit: Option<usize>,
}

#[derive(Default)]
struct IngestCaseOutput {
    span_ids_by_event_id: BTreeMap<String, Vec<String>>,
}

#[derive(Debug, Clone, Default, Deserialize)]
struct ExtractorResponse {
    #[serde(default)]
    entities: Vec<ExtractorEntity>,
    #[serde(default)]
    claims: Vec<ExtractorClaim>,
    #[serde(default)]
    rules: Vec<ExtractorRule>,
    #[serde(default)]
    slot_aliases: Vec<ExtractorSlotAlias>,
    #[serde(default)]
    corrections: Vec<ExtractorCorrection>,
}

#[derive(Debug, Clone, Deserialize)]
struct ExtractorSlotAlias {
    id: Option<String>,
    alias_subject: String,
    alias_predicate: String,
    source_claim_id: Option<String>,
    target_claim_id: Option<String>,
    target_slot_id: Option<String>,
    #[serde(default)]
    source_event_ids: Vec<String>,
    valid_from_ms: Option<i64>,
    valid_to_ms: Option<i64>,
}

#[derive(Debug, Clone, Default, Deserialize)]
struct StateSelectorResponse {
    #[serde(default)]
    selections: Vec<StateReadSelection>,
    #[serde(default)]
    selected_slot_ids: Vec<String>,
}

#[derive(Debug, Clone, Deserialize)]
struct ExtractorEntity {
    id: Option<String>,
    entity_type: String,
    canonical_name: String,
    #[serde(default)]
    aliases: Vec<String>,
    #[serde(default)]
    source_event_ids: Vec<String>,
    confidence: Option<f32>,
}

#[derive(Debug, Clone, Deserialize)]
struct ExtractorClaim {
    id: Option<String>,
    text: String,
    activation: Option<String>,
    subject: Option<String>,
    entity_type: Option<String>,
    predicate: Option<String>,
    /// Schema-constrained extraction only: the attribute surface for a claim the ontology has no
    /// predicate for. Used as the predicate so the store tags and counts it as open.
    open_predicate: Option<String>,
    slot_id: Option<String>,
    object_value: Option<String>,
    claim_kind: Option<String>,
    polarity: Option<String>,
    derived: Option<bool>,
    #[serde(default)]
    source_event_ids: Vec<String>,
    #[serde(default)]
    source_rule_ids: Vec<String>,
    valid_from_ms: Option<i64>,
    valid_to_ms: Option<i64>,
    confidence: Option<f32>,
}

#[derive(Debug, Clone, Deserialize)]
struct ExtractorCorrection {
    id: Option<String>,
    operation: String,
    #[serde(default = "default_correction_target_type")]
    target_type: String,
    #[serde(default)]
    target_ids: Vec<String>,
    target_selector: Option<String>,
    target_subject: Option<String>,
    target_predicate: Option<String>,
    target_slot_id: Option<String>,
    new_value: Option<String>,
    #[serde(default)]
    source_event_ids: Vec<String>,
    effective_at_ms: Option<i64>,
    reason: Option<String>,
}

#[derive(Debug, Clone, Deserialize)]
struct ExtractorRule {
    id: Option<String>,
    trigger_claim_id: Option<String>,
    trigger_subject: String,
    trigger_predicate: String,
    trigger_slot_id: Option<String>,
    target_subject: String,
    target_predicate: String,
    target_slot_id: Option<String>,
    target_claim_id: Option<String>,
    target_match: Option<String>,
    activation: Option<String>,
    action: Option<String>,
    value_template: Option<String>,
    value: Option<String>,
    #[serde(default)]
    source_event_ids: Vec<String>,
    valid_from_ms: Option<i64>,
    confidence: Option<f32>,
}

pub struct EmbeddingLookup {
    dim: usize,
    vectors: Option<BTreeMap<String, Vec<f32>>>,
    /// Service pipeline only: fills cache misses by running a command. `None` keeps the benchmark
    /// behaviour of failing closed on a miss.
    command: Option<String>,
    cache_path: Option<PathBuf>,
    fetched: std::sync::Mutex<BTreeMap<String, Vec<f32>>>,
}

impl EmbeddingLookup {
    fn load(config: &BenchmarkRunConfig) -> ZResult<Self> {
        if let Some(path) = &config.embedding_cache_path {
            let (dim, vectors) = read_embedding_cache(path)?;
            Ok(Self {
                dim,
                vectors: Some(vectors),
                command: None,
                cache_path: None,
                fetched: std::sync::Mutex::new(BTreeMap::new()),
            })
        } else {
            Ok(Self {
                dim: config.embedding_dim,
                vectors: None,
                command: None,
                cache_path: None,
                fetched: std::sync::Mutex::new(BTreeMap::new()),
            })
        }
    }

    #[cfg(test)]
    fn fixed(dim: usize, vectors: BTreeMap<String, Vec<f32>>) -> Self {
        Self {
            dim,
            vectors: Some(vectors),
            command: None,
            cache_path: None,
            fetched: std::sync::Mutex::new(BTreeMap::new()),
        }
    }

    /// A lookup backed by an on-disk cache that a command refills on demand.
    pub fn command_backed(
        dim: usize,
        cache_path: PathBuf,
        command: Option<String>,
    ) -> ZResult<Self> {
        let vectors = if cache_path.exists() {
            let (cached_dim, vectors) = read_embedding_cache(&cache_path)?;
            if cached_dim != dim {
                return Err(Status::invalid_argument(format!(
                    "embedding cache {} holds {cached_dim}-d vectors but the store is configured \
                     for {dim}; pass --embedding-dim {cached_dim} or start from an empty cache",
                    cache_path.display()
                )));
            }
            vectors
        } else {
            BTreeMap::new()
        };
        Ok(Self {
            dim,
            vectors: Some(vectors),
            command,
            cache_path: Some(cache_path),
            fetched: std::sync::Mutex::new(BTreeMap::new()),
        })
    }

    fn embed(&self, text: &str) -> ZResult<Vec<f32>> {
        match &self.vectors {
            Some(vectors) => match vectors.get(&text_hash(text)) {
                Some(vector) => Ok(vector.clone()),
                None => self.fetch_embedding(text),
            },
            None => Ok(hash_embedding(text, self.dim)),
        }
    }

    fn cached_embedding(&self, text: &str) -> Option<Vec<f32>> {
        let vectors = self.vectors.as_ref()?;
        match vectors.get(&text_hash(text)) {
            Some(vector) => Some(vector.clone()),
            None if self.command.is_some() => self.fetch_embedding(text).ok(),
            None => None,
        }
    }

    fn fetch_embedding(&self, text: &str) -> ZResult<Vec<f32>> {
        let key = text_hash(text);
        let missing = || {
            Status::invalid_argument(format!(
                "missing embedding for text hash {}",
                text_hash(text)
            ))
        };
        {
            let fetched = self
                .fetched
                .lock()
                .map_err(|_| Status::internal("embedding cache lock poisoned"))?;
            if let Some(vector) = fetched.get(&key) {
                return Ok(vector.clone());
            }
        }
        let command = self.command.as_deref().ok_or_else(missing)?;
        let response = run_json_command(command, &json!({ "texts": [text], "dim": self.dim }))?;
        let vector = response
            .get("vectors")
            .and_then(Value::as_array)
            .and_then(|vectors| vectors.first())
            .and_then(Value::as_array)
            .map(|values| {
                values
                    .iter()
                    .filter_map(Value::as_f64)
                    .map(|value| value as f32)
                    .collect::<Vec<_>>()
            })
            .ok_or_else(|| Status::internal("embedding command returned no vectors"))?;
        if vector.len() != self.dim {
            return Err(Status::invalid_argument(format!(
                "embedding command returned dimension {}, expected {}",
                vector.len(),
                self.dim
            )));
        }
        if let Some(path) = &self.cache_path {
            if let Some(parent) = path.parent() {
                fs::create_dir_all(parent).map_err(Status::from)?;
            }
            let mut file = fs::OpenOptions::new()
                .create(true)
                .append(true)
                .open(path)
                .map_err(Status::from)?;
            writeln!(file, "{}", json!({ "text_hash": &key, "vector": &vector }))
                .map_err(Status::from)?;
        }
        self.fetched
            .lock()
            .map_err(|_| Status::internal("embedding cache lock poisoned"))?
            .insert(key, vector.clone());
        Ok(vector)
    }
}

fn default_correction_target_type() -> String {
    "claim".to_string()
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BenchCase {
    pub benchmark: String,
    pub case_id: String,
    pub memory_stream_id: String,
    pub checkpoint_sequence: usize,
    pub task_type: String,
    pub question: String,
    pub answer: Option<String>,
    pub question_time_ms: Option<i64>,
    pub events: Vec<BenchEvent>,
    pub gold_event_ids: Vec<String>,
    pub required_exact_tokens: Vec<String>,
    pub positive_evidence_terms: Vec<String>,
    pub negative_evidence_terms: Vec<String>,
    pub eval_questions: Vec<BenchEvalQuestion>,
    pub metadata: Value,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BenchEvalQuestion {
    pub id: String,
    pub question: String,
    pub expected_answer: String,
    pub evaluation_type: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BenchEvent {
    pub event_id: String,
    pub session_id: String,
    pub actor: String,
    pub text: String,
    pub event_time_ms: Option<i64>,
    pub metadata: Value,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BenchJsonlRow {
    pub benchmark: String,
    pub case_id: String,
    pub task_type: String,
    pub mode: String,
    pub budget_tokens: usize,
    pub span_count: usize,
    pub gold_span_count: usize,
    pub retrieval: RetrievalMetrics,
    pub hybrid_vs_vector: Option<BaselineDelta>,
    pub hybrid_vs_keyword: Option<BaselineDelta>,
    pub context: ContextBenchMetrics,
    pub latency: LatencyMetrics,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BenchPackedContextRow {
    pub benchmark: String,
    pub case_id: String,
    pub mode: String,
    pub budget_tokens: usize,
    pub question: String,
    pub question_time_ms: Option<i64>,
    pub context: CompiledMemoryContext,
    #[serde(default)]
    pub support: AnswerSupportContract,
    /// Per-modality slot rankings at query time (diagnostics for the selector fast-path gate).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub slot_rankings: Option<serde_json::Value>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BenchProjectionTraceRow {
    pub benchmark: String,
    pub case_id: String,
    pub mode: String,
    pub budget_tokens: usize,
    pub question_time_ms: Option<i64>,
    pub projection: AnswerReadyStateProjectionTrace,
    pub packed_item_ids: Vec<String>,
    pub packed_slot_ids: Vec<String>,
    pub omitted_projected_item_ids: Vec<String>,
}

#[derive(Debug, Clone)]
struct BenchCaseOutput {
    rows: Vec<BenchJsonlRow>,
    contexts: Vec<BenchPackedContextRow>,
    projection_traces: Vec<BenchProjectionTraceRow>,
    extraction_rows: Vec<Value>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BenchReaderOutputRow {
    pub benchmark: String,
    pub case_id: String,
    pub mode: String,
    pub budget_tokens: usize,
    pub reader_profile: String,
    pub prompt_version: String,
    pub cache_key: String,
    pub cache_hit: bool,
    pub latency_ms: u128,
    pub answer: String,
    pub citations: Vec<String>,
    pub invalid_citations: Vec<String>,
    pub citation_id_valid_rate: f32,
    pub confidence: Option<String>,
    #[serde(default)]
    pub support: AnswerSupportContract,
    pub raw_response: Value,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BenchJudgeOutputRow {
    pub benchmark: String,
    pub case_id: String,
    pub task_type: String,
    pub mode: String,
    pub budget_tokens: usize,
    pub eval_question_id: Option<String>,
    pub evaluation_type: Option<String>,
    pub expected_answer: Option<String>,
    pub judge_profile: String,
    pub prompt_version: String,
    pub cache_key: String,
    pub cache_hit: bool,
    pub latency_ms: u128,
    pub judge_answer: Option<String>,
    pub correct: bool,
    pub raw_response: Value,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct ContextBenchMetrics {
    pub packed_tokens: usize,
    pub included_items: usize,
    pub truncated: bool,
    pub positive_context_recall: f32,
    pub negative_context_pass_rate: f32,
    pub stale_context_hit_count: usize,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct LatencyMetrics {
    pub ingest_ms: u128,
    pub query_ms: u128,
    pub pack_ms: u128,
}

mod adapters;
mod artifacts;
pub mod pipeline;
mod runner;
mod util;

pub use runner::{
    answer_benchmark_artifact_dir, diff_benchmark_artifact_dirs, judge_benchmark_artifact_dir,
    load_benchmark_cases, prepare_benchmark_artifact_dir, retrieve_benchmark_artifact_dir,
    run_bench_case, run_benchmark_artifact_dir, run_benchmark_jsonl, score_benchmark_artifact_dir,
};

pub(crate) use adapters::*;
pub(crate) use artifacts::*;
pub(crate) use util::*;

#[cfg(test)]
mod tests;
